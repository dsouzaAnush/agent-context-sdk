# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""One session serves one owner; one turn at a time.

Plus a real two-leg ``ContextAuth`` exchange (only the HTTP is mocked) driving
two end users through one adapter.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock
from urllib.parse import parse_qs

import httpx
import pytest
import respx
from agent_framework import AgentSession, Content, Message, SessionContext

from agentic_context import CONTEXT_PACK_INSTRUCTION, ContextAuth
from agentic_context._connections import owner_of_request
from agentic_context_foundry.adapter import FoundryAdapter

from ._auth import api_key_auth, ctx_auth, rc, signed_in
from .test_per_user_auth import _Agent, _ProviderAgent, _Stream

ALICE = "005000000000001AAA"
BOB = "005000000000002AAA"
BASE = "https://tse.example.com"


def user_auth(user_id: str) -> Any:
    return signed_in(user_id, base_url=BASE)


def cust(xid: str) -> Any:
    return ctx_auth(xid, base_url=BASE)


@pytest.fixture
def beacon():
    with respx.mock(assert_all_called=False) as mock:
        mock.route().mock(return_value=httpx.Response(200, json={"userContext": []}))
        yield mock


@pytest.fixture
async def adapter():
    a = FoundryAdapter("bot")
    yield a
    await a.close()


async def _run(adapter: FoundryAdapter, sid: str, agent: Any = None, **kw: Any) -> list:
    return await adapter.run(agent or _Agent(), "hello", session=AgentSession(session_id=sid), **kw)


def _pack_payload(pack_id: str) -> dict:
    return {"contextPacks": [{"contextPackId": pack_id, "description": "d", "dataNeeds": []}]}


# ── one session, one owner ────────────────────────────────────────────────


async def test_bind_auth_refuses_a_second_owner_on_a_session(adapter, beacon) -> None:
    alice = user_auth(ALICE)
    await adapter.bind_auth("s", alice)
    with pytest.raises(ValueError, match="belongs to another owner"):
        await adapter.bind_auth("s", user_auth(BOB))
    with pytest.raises(ValueError, match="belongs to another owner"):
        await adapter.bind_auth("s", cust(BOB))
    assert adapter._session_auths["s"] is alice
    # Same owner, new auth object (a re-sign-in): a rebind.
    again = user_auth(ALICE)
    await adapter.bind_auth("s", again)
    assert adapter._session_auths["s"] is again


async def test_run_refuses_a_second_owner_on_a_session(adapter, beacon) -> None:
    await _run(adapter, "s", auth=cust(ALICE))
    posted = len(beacon.calls)
    with pytest.raises(ValueError, match="belongs to another owner"):
        await _run(adapter, "s", auth=cust(BOB))
    assert len(beacon.calls) == posted  # refused before any call
    with pytest.raises(ValueError, match="belongs to another owner"):
        await adapter.get_context("s", auth=cust(BOB))
    # end_session frees the id for another owner.
    await adapter.end_session("s")
    await _run(adapter, "s", auth=cust(BOB))


async def test_a_rejected_stream_leaves_no_binding(adapter, beacon) -> None:
    alice = user_auth(ALICE)
    with pytest.raises(ValueError, match="doesn't match the signed-in user"):
        await _run(adapter, "s", owner_id=BOB, auth=alice)
    assert "s" not in adapter._session_auths
    assert "s" not in adapter._session_owners
    await _run(adapter, "s", auth=alice)
    with pytest.raises(ValueError, match="belongs to another owner"):
        await _run(adapter, "s", auth=user_auth(BOB))
    assert adapter._session_auths["s"] is alice
    assert adapter._turn_auths == {} and adapter._turn_owner_ids == {}
    assert not adapter._streaming


async def test_stream_owner_id_is_not_persisted_in_session_state(adapter, beacon) -> None:
    session = AgentSession(session_id="s")
    agent = _ProviderAgent([adapter.context_provider()])
    alice = user_auth(ALICE)
    await adapter.run(agent, "hi", session=session, owner_id=ALICE, auth=alice)
    state = session.state.get(adapter.context_provider().source_id, {})
    assert "owner_override" not in state
    assert adapter._turn_owner_ids == {}
    # A legacy key left in state is scrubbed, never applied.
    state["owner_override"] = BOB
    await adapter.run(agent, "again", session=session, auth=alice)
    assert "owner_override" not in state


async def test_snapshot_checks_the_sessions_owner(adapter, beacon) -> None:
    session = AgentSession(session_id="s")
    await adapter.run(_Agent(), "hello", session=session, auth=cust(ALICE))
    session.state["messages"] = [Message("user", [Content.from_text("hello")])]
    records = adapter.snapshot("s", session=session, auth=cust(ALICE))
    assert {r.participant_id for r in records if r.event_type == "user_message"} == {ALICE}
    with pytest.raises(ValueError, match="belongs to another owner"):
        adapter.snapshot("s", session=session, auth=cust(BOB))


# ── one turn at a time ────────────────────────────────────────────────────


async def test_a_second_concurrent_stream_on_a_session_is_refused(adapter, beacon) -> None:
    gate = asyncio.Event()
    entered = asyncio.Event()

    class _Slow(_Stream):
        async def __anext__(self) -> Any:
            entered.set()
            await gate.wait()
            raise StopAsyncIteration

    class _SlowAgent(_Agent):
        def run(self, *_a: Any, **_k: Any) -> _Stream:
            return _Slow()

    alice = user_auth(ALICE)
    first = asyncio.create_task(_run(adapter, "s", _SlowAgent(), auth=alice))
    await entered.wait()
    with pytest.raises(RuntimeError, match="already running"):
        await _run(adapter, "s", auth=alice)
    gate.set()
    records = await first
    assert [r.event_type for r in records] == ["user_message", "agent_response"]
    assert not adapter._streaming


async def test_a_concurrent_turn_from_another_task_doesnt_take_the_capture(
    adapter, beacon,
) -> None:
    alice = user_auth(ALICE)
    await adapter.bind_auth("s", alice)
    provider = adapter.context_provider()
    session = AgentSession(session_id="s")
    ctx = lambda: SessionContext(session_id="s", input_messages=[])  # noqa: E731
    started, done = asyncio.Event(), asyncio.Event()

    async def turn() -> None:
        await provider.before_run(agent=None, session=session, context=ctx(), state={})
        started.set()
        await done.wait()

    task = asyncio.create_task(turn())
    await started.wait()
    capture = adapter._captures["s"]
    with pytest.raises(RuntimeError, match="already running"):
        await provider.before_run(agent=None, session=session, context=ctx(), state={})
    assert adapter._captures["s"] is capture
    done.set()
    await task
    # Its task finished without after_run: the next turn ends it and runs.
    await provider.before_run(agent=None, session=session, context=ctx(), state={})
    assert adapter._captures["s"] is not capture


# ── context-pack catalog: per agent ───────────────────────────────────────


async def test_catalog_is_per_agent(adapter, beacon) -> None:
    """One catalog per adapter: fetched on a session open on that user's
    connection, served to every user; a failed fetch keeps the cached one."""
    alice, bob = cust(ALICE), cust(BOB)
    (await rc(adapter, alice)).get_context_pack_list = AsyncMock(
        return_value=_pack_payload("AgentPack"),
    )
    (await rc(adapter, bob)).get_context_pack_list = AsyncMock(side_effect=RuntimeError("down"))
    agent = _ProviderAgent([adapter.context_provider()])
    await _run(adapter, "sa", agent, auth=alice)
    await _run(adapter, "sb", agent, auth=bob)
    assert adapter._pack_catalog.pack_ids == {"AgentPack"}
    (await rc(adapter, bob)).get_context_pack = AsyncMock(return_value={"x": 1})
    hit = await adapter.get_context_pack("AgentPack", session_id="sb", auth=bob)
    assert hit["status"] == "ok"
    # release doesn't drop the agent's catalog.
    await adapter.release(alice)
    assert adapter._pack_catalog.pack_ids == {"AgentPack"}


async def test_get_context_pack_on_another_owners_session_reads_nothing(adapter, beacon) -> None:
    await _run(adapter, "sa", auth=cust(ALICE))
    before = len(beacon.calls)
    out = await adapter.get_context_pack("p", session_id="sa", auth=cust(BOB))
    assert out["status"] == "not_ready"
    assert len(beacon.calls) == before


# ── auth kinds and the bundled instruction ────────────────────────────────


async def test_no_auth_instruction_is_the_bundled_one_without_patching(adapter, beacon) -> None:
    """No ``offline_prompt`` here: the no-auth path never reaches the server."""
    assert await adapter.get_context_pack_instruction("s") == CONTEXT_PACK_INSTRUCTION
    assert not beacon.calls


async def test_api_key_auth_as_auth(adapter, beacon) -> None:
    key = api_key_auth("cust-k", base_url=BASE)
    records = await _run(adapter, "sk", owner_id="ignored", auth=key)
    assert records[0].participant_id == "cust-k"
    tokens = {c.request.headers.get("Authorization") for c in beacon.calls}
    assert tokens == {"Bearer tok-cust-k"}
    owners = {
        json.loads(c.request.content).get("conversationOwnerId")
        for c in beacon.calls if c.request.content
    } - {None}
    assert owners == {"cust-k"}
    with pytest.raises(ValueError, match="belongs to another owner"):
        await _run(adapter, "sk", auth=api_key_auth("cust-j", base_url=BASE))


# ── real ContextAuth exchange, two end users ──────────────────────────────


def _real_ctx(xid: str) -> ContextAuth:
    return ContextAuth(
        private_key="-----BEGIN PRIVATE KEY-----\nMIIfake\n-----END PRIVATE KEY-----",
        consumer_key="3MVG.test", subject="svc@org.com", login_url="login.salesforce.com",
        aid="bot", xid=xid,
    )


async def test_real_exchange_routes_each_user_on_their_own_token(adapter, monkeypatch) -> None:
    monkeypatch.setattr("agentic_context.auth._sign_jwt", lambda claims, key: "fake.jwt.token")

    def a360(request: httpx.Request) -> httpx.Response:
        form = parse_qs(request.content.decode())
        assert form["aid"] == ["bot"]
        (xid,) = form["xid"]
        return httpx.Response(200, json={
            "access_token": f"cdp-{xid}",
            "instance_url": "https://beacon.test.salesforce.com",
            "expires_in": 3600,
        })

    with respx.mock(assert_all_called=True) as mock:
        leg1 = mock.post("https://login.salesforce.com/services/oauth2/token").mock(
            return_value=httpx.Response(200, json={
                "access_token": "core-tok",
                "instance_url": "https://core.test.salesforce.com",
            }),
        )
        leg2 = mock.post("https://core.test.salesforce.com/services/a360/token").mock(
            side_effect=a360,
        )
        beacon = mock.route(host="beacon.test.salesforce.com").mock(
            return_value=httpx.Response(200, json={"userContext": []}),
        )
        alice, bob = _real_ctx("cust-alice"), _real_ctx("cust-bob")
        agent = _ProviderAgent([adapter.context_provider()])
        ra = await _run(adapter, "sa", agent, auth=alice)
        rb = await _run(adapter, "sb", agent, auth=bob)
        await _run(adapter, "sa", agent, auth=alice)
        with pytest.raises(ValueError, match="belongs to another owner"):
            await _run(adapter, "sa", agent, auth=bob)

    assert leg1.call_count == 1  # leg 1 shared by the two end users
    assert leg2.call_count == 2  # one a360 exchange per end user
    assert ra[0].participant_id == "cust-alice" and rb[0].participant_id == "cust-bob"
    assert beacon.calls
    for call in beacon.calls:
        req = call.request
        owner = owner_of_request(req)
        assert owner in {"cust-alice", "cust-bob"}
        assert req.headers["Authorization"] == f"Bearer cdp-{owner}"
        if req.content:
            body = json.loads(req.content)
            if "conversationOwnerId" in body:
                assert body["conversationOwnerId"] == owner
    assert {owner_of_request(c.request) for c in beacon.calls} == {"cust-alice", "cust-bob"}
