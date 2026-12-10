# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""AgentforceAdapter against a scripted Agent API (httpx MockTransport), Beacon clients mocked.

Response shapes are copied from a live Agent API run (ace-agentforce-lab runtime smoke).
"""
from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from agentic_context_agentforce import CONTEXT_VARIABLE, AgentforceAdapter

from agentic_context import ContextSource

from ._auth import ctx_auth

CONTEXT = {"userContext": [{"sourceType": "ProfileFact", "entry": "Prefers jasmine tea"}]}
SESSION = "01a15da1-e4f4-7734-b4dd-d2da269fad5a"


def inform(text: str, mid: str, safe: bool = True) -> dict[str, Any]:
    return {"type": "Inform", "feedbackId": "", "isContentSafe": safe, "message": text, "id": mid,
            "metrics": {}, "planId": "", "result": [], "citedReferences": []}


class AgentApi:
    def __init__(self, *replies: list[dict[str, Any]]) -> None:
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if request.method == "POST" and path.endswith("/sessions"):
            return httpx.Response(200, json={"sessionId": SESSION, "messages": [inform("How can I help?", "g-1")]})
        if request.method == "POST" and path.endswith("/messages"):
            return httpx.Response(200, json={"messages": self.replies.pop(0)})
        if request.method == "DELETE":
            return httpx.Response(200, json={"messages": [{"type": "SessionEnded", "reason": "ClientRequest"}]})
        return httpx.Response(404)

    def body(self, n: int) -> dict[str, Any]:
        return json.loads(self.requests[n].content)


def _adapter(api: AgentApi, **kw: Any) -> AgentforceAdapter:
    return AgentforceAdapter("bot", agentforce_agent_id="0Xxao000000q03xCAA",
                             instance_url="https://acme.my.salesforce.com",
                             client=httpx.AsyncClient(transport=httpx.MockTransport(api)), **kw)


def _entries(mocks) -> list[dict]:
    return [e for call in mocks["ingestion"].add_entries.await_args_list for e in call.args[2]]


def test_is_a_context_source() -> None:
    assert isinstance(_adapter(AgentApi()), ContextSource)


async def test_send_opens_session_with_context_and_posts_turn(mock_async_clients) -> None:
    mock_async_clients["retrieval"].get_context.return_value = CONTEXT
    api = AgentApi([inform("You prefer jasmine tea.", "m-1")], [inform("Done.", "m-2")])
    adapter = _adapter(api)
    auth = ctx_auth("alice", aid="bot")

    turn = await adapter.send("What do I like?", session_id="conv-1", auth=auth, agentforce_token="tok")
    second = await adapter.send("Thanks", session_id="conv-1", auth=auth, agentforce_token="tok")
    await adapter.end("conv-1", auth=auth, agentforce_token="tok")
    await adapter.close()

    assert turn.text == "You prefer jasmine tea." and turn.agentforce_session_id == SESSION
    assert second.text == "Done."
    start = api.body(0)
    assert api.requests[0].url.path == "/einstein/ai-agent/v1/agents/0Xxao000000q03xCAA/sessions"
    assert start["instanceConfig"] == {"endpoint": "https://acme.my.salesforce.com"}
    assert start["bypassUser"] is True and start["externalSessionKey"]
    [variable] = start["variables"]
    assert variable["name"] == CONTEXT_VARIABLE and variable["type"] == "Text"
    assert "Prefers jasmine tea" in variable["value"]
    assert api.body(1)["message"] == {"sequenceId": 1, "type": "Text", "text": "What do I like?"}
    assert api.body(2)["message"]["sequenceId"] == 2
    assert api.requests[1].headers["authorization"] == "Bearer tok"
    assert api.requests[3].method == "DELETE" and api.requests[3].headers["x-session-end-reason"] == "UserRequest"
    entries = _entries(mock_async_clients)
    assert [(e["type"], e.get("content")) for e in entries] == [
        ("agent_response", "How can I help?"),
        ("user_message", "What do I like?"),
        ("agent_response", "You prefer jasmine tea."),
        ("user_message", "Thanks"),
        ("agent_response", "Done."),
    ]
    assert entries[1]["participantId"] == "alice"


async def test_manual_mode_sends_no_variable_and_unsafe_text_is_dropped(mock_async_clients) -> None:
    api = AgentApi([inform("blocked", "m-1", safe=False), inform("Safe reply.", "m-2")])
    adapter = _adapter(api, context_mode="manual")
    turn = await adapter.send("hi", session_id="conv-2", auth=ctx_auth("bob", aid="bot"), agentforce_token="t")
    await adapter.close()
    assert "variables" not in api.body(0)
    assert turn.text == "Safe reply."
    assert [e.get("content") for e in _entries(mock_async_clients)] == ["How can I help?", "hi", "Safe reply."]


async def test_users_get_their_own_agent_api_sessions(mock_async_clients) -> None:
    api = AgentApi([inform("a", "1")], [inform("b", "2")])
    adapter = _adapter(api, context_mode="manual")
    alice, bob = ctx_auth("alice", aid="bot"), ctx_auth("bob", aid="bot")
    await adapter.send("x", session_id="conv-a", auth=alice, agentforce_token="t")
    await adapter.send("y", session_id="conv-b", auth=bob, agentforce_token="t")
    assert sum(r.url.path.endswith("/sessions") for r in api.requests) == 2
    await adapter.release(alice)
    assert adapter.agentforce_session_id("conv-a", auth=alice) is None
    assert adapter.agentforce_session_id("conv-b", auth=bob) == SESSION
    await adapter.close()


async def test_agent_api_errors_raise_and_turn_needs_token(mock_async_clients) -> None:
    adapter = AgentforceAdapter("bot", agentforce_agent_id="0Xx", context_mode="manual",
                                client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(401))))
    auth = ctx_auth("carol", aid="bot")
    with pytest.raises(ValueError, match="agentforce_token"):
        await adapter.send("hi", session_id="c", auth=auth)
    with pytest.raises(RuntimeError, match="HTTP 401"):
        await adapter.send("hi", session_id="c", auth=auth, agentforce_token="t")
    with pytest.raises(ValueError, match="auth"):
        await adapter.send("hi", session_id="c", agentforce_token="t")
    await adapter.close()


def test_snapshot_maps_messages() -> None:
    adapter = AgentforceAdapter("bot", context_mode="manual")
    records = adapter.snapshot("conv-9", [inform("Hello", "m-9")], user_text="Hi", owner_id="dave")
    assert [(r.event_type, r.content) for r in records] == [("user_message", "Hi"), ("agent_response", "Hello")]
