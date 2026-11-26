# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Two end users on one adapter through the REAL ContextAuth token exchange.

Unlike the rest of the suite (which fakes ``get_token``), both auths here run
core's two-leg JWT → CDP exchange against respx-mocked Salesforce endpoints:
leg 1 (``/services/oauth2/token``) is shared, leg 2 (``/services/a360/token``)
returns a distinct CDP token per ``xid``. Every Beacon request must carry the
token and owner of the user whose call made it.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

import httpx
import pytest
from agentic_context import ContextAuth, Record

from agentic_context_langgraph import LangGraphAdapter

from .conftest import _build_graph

LOGIN = "login.test.salesforce.com"
CORE = "https://core.test.salesforce.com"
BEACON = "https://beacon.test.salesforce.com"  # leg 2 only accepts *.salesforce.com
CONVS = rf"^{re.escape(BEACON)}/api/v1/agentic/conversations"


def _mount_beacon(respx_mock) -> dict:
    ok = httpx.Response(200, json={})
    return {
        "create_conv": respx_mock.post(url__regex=rf"{CONVS}$").mock(return_value=ok),
        "create_sess": respx_mock.post(url__regex=rf"{CONVS}/[^/]+/sessions$").mock(
            return_value=ok),
        "add_participants": respx_mock.post(
            url__regex=rf"{CONVS}/[^/]+/sessions/[^/]+/participants$").mock(return_value=ok),
        "add_entries": respx_mock.post(url__regex=rf"{CONVS}/[^/]+/entries$").mock(
            return_value=httpx.Response(200, json={"accepted": 1, "rejected": 0, "errors": []})),
    }


def _leg2(request: httpx.Request) -> httpx.Response:
    form = dict(x.split("=", 1) for x in request.content.decode().split("&"))
    return httpx.Response(200, json={
        "access_token": f"cdp-{form['xid']}",
        "instance_url": BEACON,
        "expires_in": 3600,
    })


def _auth(xid: str) -> ContextAuth:
    return ContextAuth(
        private_key="not-a-real-key", consumer_key="3MVG.test", subject="svc@org.com",
        login_url=LOGIN, aid="bot", xid=xid,
    )


async def test_two_users_post_with_their_own_exchanged_token_and_owner(
    monkeypatch, respx_mock,
) -> None:
    monkeypatch.setattr("agentic_context.auth._sign_jwt", lambda claims, key: "fake.jwt")
    leg1 = respx_mock.post(f"https://{LOGIN}/services/oauth2/token").mock(
        return_value=httpx.Response(200, json={"access_token": "core", "instance_url": CORE})
    )
    leg2 = respx_mock.post(f"{CORE}/services/a360/token").mock(side_effect=_leg2)
    routes = _mount_beacon(respx_mock)
    context = respx_mock.post(f"{BEACON}/api/v1/agentic/context").mock(
        return_value=httpx.Response(200, json={"userContext": []})
    )
    respx_mock.get(url__regex=rf"^{re.escape(BEACON)}/.*").mock(
        return_value=httpx.Response(404)
    )

    alice, bob = _auth("alice"), _auth("bob")
    async with LangGraphAdapter(graph=_build_graph(), agent_id="bot") as adapter:
        await adapter.run("hi from alice", session_id="ses-a", auth=alice)
        await adapter.ingest([Record(
            event_id="e-1", session_id="ses-b", agent_id="bot", event_type="user_message",
            content="hi from bob", timestamp=datetime.now(timezone.utc),
        )], auth=bob)
        await adapter.run("again from alice", session_id="ses-a", auth=alice)
        # One session serves one owner: Bob can't post into Alice's session.
        with pytest.raises(ValueError, match="belongs to another owner"):
            await adapter.run("sneaky", session_id="ses-a", auth=bob)

    assert leg1.call_count == 1 and leg2.call_count == 2

    def token(call) -> str:
        return call.request.headers["authorization"].removeprefix("Bearer cdp-")

    for name, calls in ((n, r.calls) for n, r in routes.items()):
        assert {token(c) for c in calls} == {"alice", "bob"}, name
        for c in calls:
            body = json.loads(c.request.content)
            if name != "add_participants":  # that body lists only the agent
                assert body["conversationOwnerId"] == token(c), name
    for c in context.calls:
        assert json.loads(c.request.content)["owner_id"] == token(c) == "alice"

    texts: dict[str, list[tuple[str, str]]] = {}
    for c in routes["add_entries"].calls:
        for e in json.loads(c.request.content)["entries"]:
            if e.get("content", "").startswith(("hi", "again", "sneaky")):
                texts.setdefault(token(c), []).append((e["content"], e["participantId"]))
    assert texts == {
        "alice": [("hi from alice", "alice"), ("again from alice", "alice")],
        "bob": [("hi from bob", "bob")],
    }
