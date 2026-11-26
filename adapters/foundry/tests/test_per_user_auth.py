# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""One ``FoundryAdapter`` serving many users via per-call ``auth=``.

The adapter holds no credentials. Each call (or the session it is bound to)
runs on its auth's own connection: a ``UserContextAuth`` (owner =
``auth.user_id``) or one end user's ``ContextAuth`` (owner = ``auth.xid``),
all sharing one HTTP pool.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
import respx
from agent_framework import AgentSession, Content, Message, SessionContext

from agentic_context import CONTEXT_PACK_INSTRUCTION
from agentic_context.auth import UserContextAuth
from agentic_context_foundry.adapter import FoundryAdapter, _PackCatalog

from ._auth import ctx_auth, signed_in

ALICE = "005000000000001AAA"
BOB = "005000000000002AAA"
SERVICE = "svc-owner"
BASE = "https://tse.example.com"


def user_auth(user_id: str) -> UserContextAuth:
    """A signed-in user's UserContextAuth; token ``tok-<user_id>``."""
    return signed_in(user_id, token=f"tok-{user_id}", base_url=BASE)


def cust(xid: str) -> Any:
    """One end user's ContextAuth (owner = ``xid``); token ``tok-<xid>``."""
    return ctx_auth(xid, token=f"tok-{xid}", base_url=BASE)


class _Stream:
    def __aiter__(self) -> _Stream:
        return self

    async def __anext__(self) -> Any:
        raise StopAsyncIteration

    async def get_final_response(self) -> Any:
        return type("_Final", (), {"messages": [
            Message("assistant", [Content.from_text("hi back")]),
        ]})()


class _Agent:
    def __init__(self, providers: list | None = None) -> None:
        self.context_providers = providers or []

    def run(self, *_a: Any, **_k: Any) -> _Stream:
        return _Stream()


class _ProviderStream(_Stream):
    """Runs the attached providers around the turn, as MAF's agent.run does."""

    def __init__(self, agent: _ProviderAgent, messages: Any, session: Any) -> None:
        self._agent, self._session = agent, session
        self._context = SessionContext(session_id=session.session_id, input_messages=messages)
        self._started = False

    async def __anext__(self) -> Any:
        if not self._started:
            self._started = True
            for p in self._agent.context_providers:
                state = self._session.state.setdefault(p.source_id, {})
                await p.before_run(
                    agent=self._agent, session=self._session, context=self._context,
                    state=state,
                )
        raise StopAsyncIteration

    async def get_final_response(self) -> Any:
        for p in self._agent.context_providers:
            await p.after_run(
                agent=self._agent, session=self._session, context=self._context,
                state=self._session.state.setdefault(p.source_id, {}),
            )
        return await super().get_final_response()


class _ProviderAgent(_Agent):
    def run(self, messages: Any, **k: Any) -> _Stream:
        return _ProviderStream(self, messages, k["session"])


@pytest.fixture
def beacon():
    with respx.mock(assert_all_called=False) as mock:
        mock.route().mock(return_value=httpx.Response(200, json={"userContext": []}))
        yield mock


@pytest.fixture
async def users():
    """An adapter with no credentials: every call passes (or is bound to) auth=."""
    adapter = FoundryAdapter("bot")
    yield adapter
    await adapter.close()


def _calls_for(mock, token: str) -> list[httpx.Request]:
    return [
        c.request for c in mock.calls
        if c.request.headers.get("Authorization") == f"Bearer {token}"
    ]


def _owners_posted(mock, token: str) -> set[str]:
    bodies = [json.loads(r.content) for r in _calls_for(mock, token) if r.content]
    return {b["conversationOwnerId"] for b in bodies if "conversationOwnerId" in b}


async def _run(adapter: FoundryAdapter, sid: str, **kw: Any) -> list:
    return await adapter.run(_Agent(), "hello", session=AgentSession(session_id=sid), **kw)


# ── routing ───────────────────────────────────────────────────────────────


async def test_two_users_post_with_their_own_token_and_owner(users, beacon) -> None:
    alice, bob = user_auth(ALICE), user_auth(BOB)
    await _run(users, "sa", auth=alice)
    await _run(users, "sb", auth=bob)
    await _run(users, "sa", auth=alice)
    assert len(users._users.live()) == 2
    assert _owners_posted(beacon, f"tok-{ALICE}") == {ALICE}
    assert _owners_posted(beacon, f"tok-{BOB}") == {BOB}
    entries = [
        r for r in _calls_for(beacon, f"tok-{ALICE}")
        if r.method == "POST" and r.url.path.endswith("/entries")
    ]
    assert len(entries) == 2


async def test_context_and_user_auths_coexist(users, beacon) -> None:
    await _run(users, "s-svc", owner_id="ignored", auth=cust(SERVICE))
    await _run(users, "s-alice", auth=user_auth(ALICE))
    assert _owners_posted(beacon, f"tok-{SERVICE}") == {SERVICE}
    assert _owners_posted(beacon, f"tok-{ALICE}") == {ALICE}


async def test_stream_user_record_carries_signed_in_user(users, beacon) -> None:
    records = await _run(users, "s", auth=user_auth(ALICE))
    assert [r.event_type for r in records] == ["user_message", "agent_response"]
    assert records[0].participant_id == ALICE


async def test_every_call_needs_auth(users, beacon) -> None:
    with pytest.raises(ValueError, match="auth= is required"):
        await _run(users, "s")
    with pytest.raises(ValueError, match="auth= is required"):
        await users.get_context("s")
    with pytest.raises(ValueError, match="auth= is required"):
        await users.start_session("s")
    with pytest.raises(ValueError, match="auth= is required"):
        users.default_tools("s")
    # Best-effort reads degrade instead of raising.
    assert await users.get_context_pack_list() is None
    assert await users.get_context_pack_instruction("s") == CONTEXT_PACK_INSTRUCTION
    assert await users.recall_customer_context(session_id="s") == {"userContext": []}
    assert not beacon.calls


async def test_auth_must_be_a_per_call_auth(users) -> None:
    bad: Any = object()
    with pytest.raises(ValueError, match="auth= takes a UserContextAuth"):
        await users.get_context("s", auth=bad)
    with pytest.raises(ValueError, match="auth= takes a UserContextAuth"):
        await _run(users, "s", auth=bad)
    with pytest.raises(ValueError, match="auth= takes a UserContextAuth"):
        await users.bind_auth("s", bad)
    with pytest.raises(ValueError, match="auth= takes a UserContextAuth"):
        users.default_tools("s", auth=bad)


async def test_owner_id_with_auth_must_be_the_users_own(users, beacon) -> None:
    alice = user_auth(ALICE)
    for owner_id in (BOB, ALICE[:15], ""):
        with pytest.raises(ValueError, match="doesn't match the signed-in user"):
            await users.get_context("s", owner_id=owner_id, auth=alice)
        with pytest.raises(ValueError, match="doesn't match the signed-in user"):
            await _run(users, "s", owner_id=owner_id, auth=alice)
    assert not beacon.calls  # refused before any write
    records = await _run(users, "s", owner_id=ALICE, auth=alice)
    assert records[0].participant_id == ALICE


async def test_context_pack_reads_use_the_users_connection(users, beacon) -> None:
    alice = user_auth(ALICE)
    text = await users.get_context_pack_instruction("s", auth=alice)
    assert isinstance(text, str) and text
    await users.get_context_pack_list(auth=alice)
    assert len(users._users.live()) == 1
    assert {c.request.headers["Authorization"] for c in beacon.calls} == {f"Bearer tok-{ALICE}"}


# ── tools ─────────────────────────────────────────────────────────────────


async def test_tools_follow_their_auth(users, beacon) -> None:
    alice, svc = user_auth(ALICE), cust(SERVICE)
    await _run(users, "sa", auth=alice)
    users._pack_catalog = _PackCatalog(pack_ids={"p"})

    recall, pack = users.default_tools("sa", auth=alice)
    assert await recall.func() == {"userContext": []}
    assert (await pack.func("p"))["status"] == "ok"
    assert _calls_for(beacon, f"tok-{SERVICE}") == []

    recall, pack = users.default_tools("s-svc", auth=svc)
    await recall.func()
    assert _calls_for(beacon, f"tok-{SERVICE}") != []
    # Another owner's auth on Alice's session reads nothing (recall never raises).
    before = len(beacon.calls)
    recall, _ = users.default_tools("sa", auth=cust("cust-x"))
    assert await recall.func() == {"userContext": []}
    assert len(beacon.calls) == before


# ── context provider ──────────────────────────────────────────────────────


async def test_provider_without_a_bound_auth_uses_no_one_elses(users, beacon) -> None:
    """An unrouted turn without auth is refused, never run as Bob."""
    await users.bind_auth("s-b", user_auth(BOB))
    users._session_auths.pop("s-b")  # the routing is gone (as after end_session)
    provider = users.context_provider()
    with pytest.raises(ValueError, match="auth= is required"):
        await provider.before_run(
            agent=None, session=AgentSession(session_id="s-b"), context=None, state={},
        )
    assert "s-b" not in users._captures


async def test_one_provider_attached_at_build_serves_two_users(users, beacon) -> None:
    """One agent + one provider built at startup; each run passes its user."""
    agent = _ProviderAgent([users.context_provider()])
    alice, bob = user_auth(ALICE), user_auth(BOB)
    ra = await users.run(agent, "hello", session=AgentSession(session_id="sa"), auth=alice)
    rb = await users.run(agent, "hello", session=AgentSession(session_id="sb"), auth=bob)
    await users.run(agent, "again", session=AgentSession(session_id="sa"), auth=alice)
    assert ra[0].participant_id == ALICE and rb[0].participant_id == BOB
    assert _owners_posted(beacon, f"tok-{ALICE}") == {ALICE}
    assert _owners_posted(beacon, f"tok-{BOB}") == {BOB}
    assert len(users._users.live()) == 2


async def test_direct_agent_run_after_bind_auth_uses_that_user(users, beacon) -> None:
    agent = _ProviderAgent([users.context_provider()])
    session = AgentSession(session_id="sa")
    alice = user_auth(ALICE)
    await users.bind_auth("sa", alice)
    await users.bind_auth("sa", alice)  # repeat is cheap
    stream = agent.run([Message("user", [Content.from_text("hi")])], session=session)
    async for _ in stream:
        pass
    await stream.get_final_response()
    assert _owners_posted(beacon, f"tok-{ALICE}") == {ALICE}
    assert {c.request.headers["Authorization"] for c in beacon.calls} == {f"Bearer tok-{ALICE}"}
    # The auth never lands in the (serializable) session state.
    dumped = json.dumps(session.to_dict(), default=repr)
    assert "UserContextAuth" not in dumped and "tok-" not in dumped
    assert all(
        not isinstance(v, UserContextAuth)
        for bag in session.state.values() if isinstance(bag, dict)
        for v in bag.values()
    )


async def test_bind_auth_refuses_none_and_released(users, beacon) -> None:
    alice = user_auth(ALICE)
    await users.bind_auth("sa", alice)
    with pytest.raises(ValueError, match="auth= is required"):
        await users.bind_auth("sa", None)  # type: ignore[arg-type]
    await users.release(alice)
    assert "sa" not in users._session_auths
    with pytest.raises(RuntimeError, match="was released"):
        await users.bind_auth("sa", alice)
    again = user_auth(ALICE)
    await users.bind_auth("sa", again)
    assert users._session_auths["sa"] is again


async def test_end_session_closes_and_forgets_the_session(users, beacon) -> None:
    alice, bob = user_auth(ALICE), user_auth(BOB)
    agent = _ProviderAgent([users.context_provider()])
    await users.run(agent, "hi", session=AgentSession(session_id="s1"), auth=alice)
    await users.run(agent, "hi", session=AgentSession(session_id="s2"), auth=bob)
    managers = [m for k, m in users._sessions.items() if k[0] == "s1"]
    assert managers
    await users.end_session("s1")
    assert all(m._closed for m in managers)
    assert [k[0] for k in users._sessions] == ["s2"]
    assert "s1" not in users._session_auths and "s2" in users._session_auths
    assert "s1" not in users._agent_sessions
    assert all(k[0] != "s1" for k in users._seeded)
    await users.end_session("never-seen")  # no-op
    before = {e.get("interactionId") for e in _entries_posted(beacon, f"tok-{ALICE}")}
    await users.run(agent, "again", session=AgentSession(session_id="s1"), auth=alice)
    after = {e.get("interactionId") for e in _entries_posted(beacon, f"tok-{ALICE}")}
    # The resumed session's turn gets a new interaction id, never an earlier one.
    resumed = after - before
    assert len(resumed) == 1 and next(iter(resumed)).startswith("turn-s1-")
    assert len(before) == 1


def _entries_posted(mock, token: str) -> list[dict]:
    return [
        e for r in _calls_for(mock, token)
        if r.url.path.endswith("/entries") and r.content
        for e in json.loads(r.content).get("entries", [])
    ]


async def test_release_mid_turn_delivers_the_turn_then_refuses_the_auth(users, beacon) -> None:
    alice = user_auth(ALICE)
    await users.bind_auth("sa", alice)
    provider = users.context_provider()
    session = AgentSession(session_id="sa")
    context = SessionContext(
        session_id="sa", input_messages=[Message("user", [Content.from_text("hi")])],
    )
    await provider.before_run(agent=None, session=session, context=context, state={})
    await users.release(alice)
    assert users._users.live() == []
    # The turn finishes after the release: its records still go out, as Alice.
    context._response = type("_R", (), {"messages": [  # type: ignore[attr-defined]
        Message("assistant", [Content.from_text("hi back")]),
    ]})()
    await provider.after_run(agent=None, session=session, context=context, state={})
    texts = [e.get("content") or e.get("text") for e in _entries_posted(beacon, f"tok-{ALICE}")]
    assert "hi" in json.dumps(texts) and "hi back" in json.dumps(texts)
    assert users._close_after_turn == set() and users._captures == {}
    # The released auth is refused afterwards, with no new connection.
    with pytest.raises(RuntimeError, match="was released"):
        await users.run(_Agent(), "again", session=session, auth=alice)
    assert users._users.live() == []


# ── lifecycle ─────────────────────────────────────────────────────────────


async def test_release_closes_one_user_and_detaches(users, beacon) -> None:
    alice, bob = user_auth(ALICE), user_auth(BOB)
    await _run(users, "sa", auth=alice)
    await _run(users, "sb", auth=bob)
    assert len(alice._attached) == 2 and len(bob._attached) == 2
    await users.release(alice)
    await users.release(alice)  # repeat is a no-op
    assert alice._attached == []
    assert len(bob._attached) == 2
    assert not any(k[1] == ALICE for k in users._sessions)
    assert not users._users._http.is_closed  # shared, still serving Bob
    await _run(users, "sb", auth=bob)
    with pytest.raises(RuntimeError, match="was released"):
        await _run(users, "sa", auth=alice)
    alice_again = user_auth(ALICE)  # signed in again: a new auth
    await _run(users, "sa", auth=alice_again)  # fresh connection
    assert len(alice_again._attached) == 2 and alice._attached == []


async def test_tools_built_with_auth_refuse_after_release(users, beacon) -> None:
    alice = user_auth(ALICE)
    await _run(users, "sa", auth=alice)
    users._pack_catalog = _PackCatalog(pack_ids={"p"})
    recall, pack = users.default_tools("sa", auth=alice)
    await users.release(alice)
    calls = len(beacon.calls)
    assert await recall.func() == {"userContext": []}
    assert (await pack.func("p"))["status"] == "not_ready"
    assert users._users.live() == [] and len(beacon.calls) == calls


async def test_close_closes_all_and_later_calls_raise(beacon) -> None:
    adapter = FoundryAdapter("bot")
    alice, bob, svc = user_auth(ALICE), user_auth(BOB), cust(SERVICE)
    await _run(adapter, "sa", auth=alice)
    await _run(adapter, "sb", auth=bob)
    await _run(adapter, "svc", auth=svc)
    http = adapter._users._http
    await adapter.close()
    await adapter.close()  # idempotent
    assert http.is_closed
    assert alice._attached == [] and bob._attached == [] and svc._attached == []
    assert adapter._sessions == {}
    with pytest.raises(RuntimeError, match="closed"):
        await adapter.get_context("sa", auth=alice)
    with pytest.raises(RuntimeError, match="closed"):
        await _run(adapter, "svc", auth=svc)
    with pytest.raises(RuntimeError, match="closed"):
        adapter.default_tools("sa", auth=alice)


async def test_users_share_one_cookie_free_http_client(users, beacon) -> None:
    alice, bob = user_auth(ALICE), user_auth(BOB)
    await _run(users, "sa", auth=alice)
    await _run(users, "sb", auth=bob)
    http = users._users._http
    clients = [c for _, conn in users._users.live() for c in (conn.ingest, conn.retrieval)]
    assert len(clients) == 4
    assert all(c._client._http is http for c in clients)
    http.cookies.set("sid", "leak", domain="tse.example.com")
    assert len(http.cookies.jar) == 0


async def test_snapshot_labels_the_owner_of_its_auth(users, beacon) -> None:
    """snapshot() takes the owner from auth=, never from the session."""
    adapter = users
    session = AgentSession(session_id="sa")
    alice = user_auth(ALICE)
    await adapter.run(_Agent(), "hello", session=session, auth=alice)  # exchanges alice's token
    session.state["messages"] = [Message("user", [Content.from_text("hello")])]

    def users_of(**kw: Any) -> set[str]:
        records = adapter.snapshot("sa", session=session, **kw)
        return {r.participant_id for r in records if r.event_type == "user_message"}

    assert users_of(auth=alice) == {ALICE}
    # One session, one owner: another owner's auth can't snapshot Alice's session.
    with pytest.raises(ValueError, match="belongs to another owner"):
        users_of(auth=cust("cust-b"), owner_id="ignored")
    other = AgentSession(session_id="sb")
    other.state["messages"] = session.state["messages"]
    records = adapter.snapshot("sb", session=other, auth=cust("cust-b"), owner_id="ignored")
    assert {r.participant_id for r in records if r.event_type == "user_message"} == {"cust-b"}
    with pytest.raises(ValueError, match="auth= is required"):
        users_of(owner_id="cust-b")
    with pytest.raises(ValueError, match="doesn't match"):
        adapter.snapshot("sa", session=session, auth=alice, owner_id="cust-b")
    with pytest.raises(ValueError, match="isn't known"):
        adapter.snapshot("sa", session=session, auth=user_auth(BOB))
    await adapter.release(alice)
    with pytest.raises(RuntimeError):
        adapter.snapshot("sa", session=session, auth=alice)


async def test_streamed_turn_runs_on_its_auth_even_if_the_binding_drops(
    users, beacon,
) -> None:
    """stream(auth=) carries its auth into the turn: if the session's binding
    is dropped (end_session, another stream) before before_run, the turn still
    runs as that user (and doesn't fail for want of a binding)."""
    adapter = users

    class _UnbindingAgent(_ProviderAgent):
        def run(self, messages: Any, **k: Any) -> _Stream:
            adapter._session_auths.pop(k["session"].session_id, None)
            return super().run(messages, **k)

    agent = _UnbindingAgent([adapter.context_provider()])
    await adapter.run(agent, "hello", session=AgentSession(session_id="sa"), auth=user_auth(ALICE))
    assert _owners_posted(beacon, f"tok-{ALICE}") == {ALICE}
    assert adapter._turn_auths == {}


def test_constructor_takes_no_auth() -> None:
    """No auth on the constructor: every auth goes per call."""
    for kw in ({"auth": user_auth(ALICE)}, {"auth": cust(ALICE)}, {"owner_id": ALICE}):
        with pytest.raises(TypeError):
            FoundryAdapter(agent_id="bot", **kw)


def counting_auth(user_id: str) -> UserContextAuth:
    auth = user_auth(user_id)
    auth.exchanges = 0  # type: ignore[attr-defined]
    inner = auth.aget_token

    async def afetch() -> tuple[str, str]:
        auth.exchanges += 1  # type: ignore[attr-defined]
        return await inner()

    auth.aget_token = afetch  # type: ignore[method-assign]
    return auth


async def test_a_read_on_an_unbound_session_keeps_no_manager(users, beacon) -> None:
    await users.get_context("sa", auth=user_auth(ALICE))
    assert users._sessions == {}


async def test_an_unfinished_turn_is_ended_by_the_next_and_a_failed_start_ends_its_own(
    users, beacon,
) -> None:
    alice = user_auth(ALICE)
    await users.bind_auth("sa", alice)
    provider = users.context_provider()
    session = AgentSession(session_id="sa")
    ctx = lambda: SessionContext(session_id="sa", input_messages=[])  # noqa: E731
    await provider.before_run(agent=None, session=session, context=ctx(), state={})
    # agent.run failed: after_run never ran. The next turn ends the old one.
    await provider.before_run(agent=None, session=session, context=ctx(), state={})
    assert list(users._captures) == ["sa"]

    async def boom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("boom")

    users._manager = boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="boom"):
        await provider.before_run(agent=None, session=session, context=ctx(), state={})
    assert users._captures == {}


async def test_owner_ids_are_not_normalised(users, beacon) -> None:
    """The 15- and 18-char forms of one id are two owners: the second can't
    take over the first's session."""
    await _run(users, "s", auth=cust(ALICE[:15]))
    with pytest.raises(ValueError, match="belongs to another owner"):
        await _run(users, "s", auth=cust(ALICE))
    await _run(users, "s2", auth=cust(ALICE))
    assert [k[:2] for k in users._sessions] == [("s", ALICE[:15]), ("s2", ALICE)]
    assert users._seeded == {("s", ALICE[:15]), ("s2", ALICE)}


async def test_a_read_alone_keeps_no_manager(users, beacon) -> None:
    await users.get_context("s", auth=cust(ALICE))
    assert users._sessions == {}


async def test_one_context_auth_serves_its_sessions_until_released(users, beacon) -> None:
    """The app owns the lifecycle: end_session leaves the auth open; release is final."""
    svc = cust(SERVICE)
    await _run(users, "s1", auth=svc)
    await _run(users, "s2", auth=svc)
    assert len(users._users.live()) == 1 and svc.exchanges == 1
    await users.end_session("s1")
    assert len(users._users.live()) == 1 and len(svc._attached) == 2
    await _run(users, "s1", auth=svc)
    await users.release(svc)
    assert users._users.live() == [] and svc._attached == []
    assert "s1" not in users._session_auths and "s2" not in users._session_auths
    with pytest.raises(RuntimeError, match="was released"):
        await _run(users, "s2", auth=svc)


async def test_a_released_auth_is_refused_without_a_token_exchange(users, beacon) -> None:
    """#8: every entry point refuses a released auth before exchanging a token."""
    alice = counting_auth(ALICE)
    await _run(users, "sa", auth=alice)
    await users.release(alice)
    exchanges, calls = alice.exchanges, len(beacon.calls)
    for call in (
        lambda: users.get_context("sa", auth=alice),
        lambda: users.get_context_pack_instruction("sa", auth=alice),
        lambda: users.get_context_pack_list(auth=alice),
        lambda: users.start_session("sa", auth=alice),
        lambda: users.bind_auth("sa", alice),
        lambda: _run(users, "sa", auth=alice),
    ):
        with pytest.raises(RuntimeError, match="was released"):
            await call()
    assert alice.exchanges == exchanges and len(beacon.calls) == calls


async def test_manager_refuses_a_connection_released_while_waiting_for_the_lock(
    users, beacon,
) -> None:
    """#12: a manager is never built on a connection released meanwhile."""
    alice = user_auth(ALICE)
    owner, conn = await users._resolve_call("sa", None, alice)
    lock = users._ensure_lock()
    await lock.acquire()
    building = asyncio.ensure_future(users._manager("sa", owner, conn))
    await asyncio.sleep(0)
    releasing = asyncio.ensure_future(users.release(alice))
    for _ in range(5):
        await asyncio.sleep(0)
    lock.release()
    with pytest.raises(RuntimeError, match="released"):
        await building
    await releasing
    assert users._sessions == {}


async def test_provider_tools_read_as_the_bound_user(users, beacon) -> None:
    """The provider hands its tools the resolved owner with the auth: both reads go out as Alice."""
    alice = user_auth(ALICE)
    await users.bind_auth("s", alice)
    await users.recall_customer_context(session_id="s", owner_id=ALICE, auth=alice)
    pack = await users.get_context_pack(
        "p", session_id="s", owner_id=ALICE, auth=alice, valid_pack_ids=["p"],
    )
    assert pack.get("status") != "not_ready", pack
    paths = [r.url.path for r in _calls_for(beacon, f"tok-{ALICE}")]
    assert paths == ["/api/v1/agentic/context"] * 2, paths  # recall + pack, both as Alice


async def test_stream_owner_id_is_checked_against_a_bound_user(users, beacon) -> None:
    """Without auth= the session's bound auth runs the turn; owner_id= still
    must match a UserContextAuth (and is ignored for a ContextAuth)."""
    await users.bind_auth("sa", user_auth(ALICE))
    with pytest.raises(ValueError, match="doesn't match the signed-in user"):
        await _run(users, "sa", owner_id=BOB)
    assert users._captures == {}
    await users.bind_auth("sc", cust("cust-1"))
    records = await _run(users, "sc", owner_id="ignored")
    assert records[0].participant_id == "cust-1"
