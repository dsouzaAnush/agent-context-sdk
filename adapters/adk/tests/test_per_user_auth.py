# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""One ``GoogleAdkAdapter``, many end users, via ``bind_auth``.

The adapter holds no credentials. A session bound with
``await adapter.bind_auth(session_id, auth)`` runs on that auth's own
connection: a signed-in ``UserContextAuth`` (owner = ``auth.user_id``) or a
``ContextAuth`` acting for one end user (owner = ``xid``). Every connection
shares one HTTP pool; an unbound session records and reads nothing.
"""
from __future__ import annotations

import asyncio
import json
import logging
import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
import respx
from agentic_context import ContextAuth
from agentic_context.auth import UserContextAuth

from agentic_context_adk import GoogleAdkAdapter
from agentic_context_adk.adapter import _current_session_id

ALICE = "005000000000001AAA"
BOB = "005000000000002AAA"
SERVICE = "005000000000009AAA"
BASE = "https://tse.example.com"
CREDS = {
    "private_key": "-----BEGIN PRIVATE KEY-----\nMIIfake\n-----END PRIVATE KEY-----",
    "consumer_key": "3MVG.test",
    "subject": "user@org.com",
    "login_url": "login.salesforce.com",
}

_ADK_WARNINGS = (
    ("ignore", ".*_UnionGenericAlias.*", DeprecationWarning),
    ("ignore", ".*BaseAgentConfig.*", DeprecationWarning),
)


def _faked(auth, owner: str, *, user: bool):
    auth.exchanges = 0  # type: ignore[attr-defined]

    def fetch() -> tuple[str, str]:
        if user:
            auth._user_id = owner
        auth.exchanges += 1  # type: ignore[attr-defined]
        return f"tok-{owner}", BASE

    async def afetch() -> tuple[str, str]:
        await asyncio.sleep(0)
        return fetch()

    auth.get_token = fetch  # type: ignore[method-assign]
    auth.aget_token = afetch  # type: ignore[method-assign]
    return auth


def user_auth(user_id: str) -> UserContextAuth:
    """A signed-in user (owner = user_id)."""
    auth = UserContextAuth(
        refresh_token="rt", consumer_key="ck", login_url="login.example.com", aid="agent-1",
    )
    return _faked(auth, user_id, user=True)


def cust(xid: str) -> ContextAuth:
    """A service account acting for one end user (owner = xid)."""
    return _faked(ContextAuth(**CREDS, aid="agent-1", xid=xid), xid, user=False)


def user_only(**kw) -> GoogleAdkAdapter:
    """A credential-free adapter: only bound sessions record."""
    kw.setdefault("context_mode", "manual")
    return GoogleAdkAdapter("bot", **kw)


@pytest.fixture
def beacon():
    with respx.mock(assert_all_called=False) as mock:
        mock.route().mock(return_value=httpx.Response(200, json={"userContext": []}))
        yield mock


def ctx(session_id: str, user_id: str = "user") -> SimpleNamespace:
    return SimpleNamespace(session=SimpleNamespace(id=session_id, user_id=user_id))


def llm_request(text: str = "hi") -> MagicMock:
    part = MagicMock()
    part.text = text
    block = MagicMock()
    block.role = "user"
    block.parts = [part]
    req = MagicMock()
    req.contents = [block]
    return req


def llm_response(text: str = "ok") -> MagicMock:
    resp = MagicMock()
    resp.usage_metadata = None
    part = MagicMock()
    part.text = text
    part.function_call = None
    resp.content.parts = [part]
    return resp


async def turn(adapter: GoogleAdkAdapter, session_id: str, user_id: str = "user") -> None:
    """One model turn, run in its own task like ADK does."""

    async def run() -> None:
        cbs = adapter.callback_kwargs()
        c = ctx(session_id, user_id)
        await cbs["before_model_callback"](c, llm_request())
        await cbs["after_model_callback"](c, llm_response())

    await asyncio.ensure_future(run())


async def in_turn(session_id: str, coro_fn):
    """Run ``coro_fn()`` with ``session_id`` as the current turn's session."""

    async def run():
        _current_session_id.set(session_id)
        return await coro_fn()

    return await asyncio.ensure_future(run())


def token_of(request: httpx.Request) -> str:
    return request.headers.get("authorization", "").removeprefix("Bearer ")


def entries_by_token(mock) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for call in mock.calls:
        if call.request.url.path.endswith("/entries"):
            out.setdefault(token_of(call.request), []).append(json.loads(call.request.content))
    return out


def owners_by_token(mock) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for call in mock.calls:
        req = call.request
        if req.method != "POST" or not req.content:
            continue
        body = json.loads(req.content)
        owner = body.get("conversationOwnerId") or body.get("ownerId")
        if owner:
            out.setdefault(token_of(req), set()).add(owner)
    return out


# ── construction ──────────────────────────────────────────────────────────


def test_constructor_opens_no_connection() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        adapter = GoogleAdkAdapter("bot")
    assert adapter._users.live() == [] and adapter._session_keys == {}


@pytest.mark.parametrize("kwarg", ["session_manager", "retrieval_client"])
def test_injection_kwargs_are_gone(kwarg) -> None:
    with pytest.raises(TypeError, match=kwarg):
        GoogleAdkAdapter("bot", **{kwarg: object()})


# ── routing ───────────────────────────────────────────────────────────────


async def test_two_users_post_with_their_own_token_and_owner(beacon) -> None:
    a = user_only()
    alice, bob = user_auth(ALICE), user_auth(BOB)
    await a.bind_auth("s-alice", alice)
    await a.bind_auth("s-bob", bob)
    # session.user_id must not change a signed-in user's owner
    await turn(a, "s-alice", "mallory@evil.com")
    await turn(a, "s-bob", "mallory@evil.com")
    await turn(a, "s-alice")
    assert owners_by_token(beacon) == {f"tok-{ALICE}": {ALICE}, f"tok-{BOB}": {BOB}}
    by_tok = entries_by_token(beacon)
    assert len(by_tok[f"tok-{ALICE}"]) == 2 and len(by_tok[f"tok-{BOB}"]) == 1
    assert len(a._users.live()) == 2
    assert {k[1] for k in a._managers} == {ALICE, BOB}
    await a.close()


async def test_interleaved_turns_for_two_users_stay_apart(beacon) -> None:
    a = user_only()
    await a.bind_auth("s-alice", user_auth(ALICE))
    await a.bind_auth("s-bob", user_auth(BOB))
    await asyncio.gather(*(turn(a, sid) for sid in ("s-alice", "s-bob") * 3))
    assert owners_by_token(beacon) == {f"tok-{ALICE}": {ALICE}, f"tok-{BOB}": {BOB}}
    await a.close()


async def test_context_auth_and_user_connections_coexist(beacon) -> None:
    a = user_only()
    await a.bind_auth("s-alice", user_auth(ALICE))
    await a.bind_auth("s-svc", cust(SERVICE))
    await turn(a, "s-svc")
    await turn(a, "s-alice")
    assert owners_by_token(beacon) == {f"tok-{SERVICE}": {SERVICE}, f"tok-{ALICE}": {ALICE}}
    assert {k[2] for k in a._managers} == {
        a._session_keys["s-alice"][0], a._session_keys["s-svc"][0],
    }
    await a.close()


async def test_unbound_sessions_record_nothing(beacon) -> None:
    a = user_only()
    await turn(a, "s")
    assert beacon.calls.call_count == 0
    assert a._managers == {}
    await a.close()


async def test_bind_auth_requires_a_per_call_auth() -> None:
    a = user_only()
    with pytest.raises(ValueError, match="auth= takes a UserContextAuth"):
        await a.bind_auth("s", object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="auth= is required"):
        await a.bind_auth("s", None)  # type: ignore[arg-type]
    await a.close()


async def test_rebind_same_user_is_a_no_op(beacon) -> None:
    a = user_only()
    alice = user_auth(ALICE)
    await a.bind_auth("s", alice)
    await turn(a, "s")
    before = dict(a._managers)
    await a.bind_auth("s", alice)
    assert a._managers == before and "s" in a._sessions_initialised
    await a.close()


async def test_bind_auth_routes_the_session_until_end_session(beacon) -> None:
    """bind_auth routes a session to its user's connection until end_session;
    a released user's session records nothing."""
    a = user_only()
    alice, bob = user_auth(ALICE), user_auth(BOB)
    await a.bind_auth("s", alice)
    await turn(a, "s")
    await a.release(alice)
    await turn(a, "s")  # released: not recorded
    alice = user_auth(ALICE)  # Alice signs in again: a new auth
    await a.bind_auth("s", alice)
    await turn(a, "s")
    await a.end_session("s")
    assert "s" not in a._session_keys
    assert not any(k[0] == "s" for k in a._managers)
    await a.bind_auth("s", bob)  # no session memory: Beacon decides
    await turn(a, "s")
    by_token = entries_by_token(beacon)
    assert set(by_token) == {f"tok-{ALICE}", f"tok-{BOB}"}
    assert len(by_token[f"tok-{ALICE}"]) == 2 and len(by_token[f"tok-{BOB}"]) == 1
    await a.close()


async def test_first_bind_drops_records_buffered_before_any_auth(beacon, caplog) -> None:
    """A turn recorded while the session had no auth is dropped on the first
    bind_auth, never posted under the auth being bound."""
    a = user_only()

    async def unbound_turn_start() -> None:
        c = ctx("s")
        await a.callback_kwargs()["before_model_callback"](c, llm_request("before-auth"))

    await asyncio.ensure_future(unbound_turn_start())  # no turn-end: left buffered
    assert a._buffers.get("s")
    with caplog.at_level(logging.WARNING):
        await a.bind_auth("s", user_auth(ALICE))
    assert not a._buffers.get("s")
    assert "buffered before any auth was bound" in caplog.text
    await turn(a, "s")
    posted = json.dumps(entries_by_token(beacon))
    assert "before-auth" not in posted and f"tok-{ALICE}" in posted
    await a.close()


# ── owner rules for signed-in sessions ────────────────────────────────────


async def test_apply_owner_id_on_a_signed_in_session_must_be_the_users_own() -> None:
    a = user_only()
    await a.bind_auth("s", user_auth(ALICE))
    for owner_id in (BOB, ALICE[:15]):
        with pytest.raises(ValueError, match="doesn't match the signed-in user"):
            a.apply("s", owner_id=owner_id)
    assert a.apply("s", owner_id=ALICE) is a  # the user's own id: accepted, ignored
    assert "owner_id" not in a._session_configs.get("s", {})
    assert a.apply("s", system_prompt_override="p") is a
    assert a._session_configs["s"] == {"system_prompt_override": "p"}
    assert a._owner_for_session("s") == ALICE
    await a.close()


async def test_hook_owner_for_another_user_is_dropped(beacon, caplog) -> None:
    seen: list[str | None] = []

    def on_start(session_id, c):
        seen.append(c["current_owner"])
        return {"owner_id": "other@corp.com", "system_prompt_override": "persona"}

    a = user_only().hooks(on_conversation_start=on_start)
    await a.bind_auth("s", user_auth(ALICE))
    with caplog.at_level(logging.WARNING):
        await turn(a, "s")
    assert seen == [ALICE]
    assert a._session_configs["s"] == {"system_prompt_override": "persona"}
    assert "signed-in user" in caplog.text
    assert owners_by_token(beacon) == {f"tok-{ALICE}": {ALICE}}
    await a.close()


async def test_hook_owner_id_on_a_context_auth_session_is_ignored(beacon) -> None:
    def on_start(session_id, c):
        return {"owner_id": "other@corp.com", "system_prompt_override": "persona"}

    a = user_only().hooks(on_conversation_start=on_start)
    await a.bind_auth("s", cust(SERVICE))
    await turn(a, "s")
    assert a._session_configs["s"] == {"system_prompt_override": "persona"}
    assert owners_by_token(beacon) == {f"tok-{SERVICE}": {SERVICE}}
    await a.close()


# ── direct reads / writes with auth= ──────────────────────────────────────


async def test_get_context_and_add_participant_use_the_users_token(beacon) -> None:
    a = user_only()
    alice = user_auth(ALICE)
    await a.bind_auth("s", alice)
    await turn(a, "s")
    beacon.reset()

    async def calls():
        await a.get_context(auth=alice)
        await a.add_participant("helper", auth=alice)
        await a.get_context()  # no auth: the turn's own (Alice's) connection

    await in_turn("s", calls)
    assert {token_of(c.request) for c in beacon.calls} == {f"tok-{ALICE}"}
    assert beacon.calls.call_count >= 3
    await a.close()


async def test_auth_for_another_user_on_a_bound_session_raises(beacon) -> None:
    """One session serves one owner: Bob's auth= can't read Alice's session."""
    a = user_only()
    await a.bind_auth("s", user_auth(ALICE))
    await turn(a, "s")
    before = beacon.calls.call_count
    bob = user_auth(BOB)
    with pytest.raises(ValueError, match="belongs to another owner"):
        await in_turn("s", lambda: a.get_context(auth=bob))
    with pytest.raises(ValueError, match="belongs to another owner"):
        await in_turn("s", lambda: a.add_participant("helper", auth=bob))
    assert beacon.calls.call_count == before
    assert a._session_keys["s"][1] == ALICE  # still Alice's route
    # The pack instruction is an owner-less read: it runs on Bob's connection.
    await a.get_context_pack_instruction("s", auth=bob)
    assert any(c.ingest in bob._attached for _, c in a._users.live())
    await a.close()


async def test_context_pack_instruction_reads_on_the_users_connection(beacon) -> None:
    a = user_only()
    text = await a.get_context_pack_instruction("s", auth=user_auth(ALICE))
    assert isinstance(text, str) and text
    assert {token_of(c.request) for c in beacon.calls} == {f"tok-{ALICE}"}
    assert len(a._users.live()) == 1
    await a.close()


async def test_pack_tool_on_a_released_session_is_not_ready(beacon) -> None:
    pytest.importorskip("google.adk")
    a = user_only()
    alice = user_auth(ALICE)
    await a.bind_auth("s", alice)
    await turn(a, "s")
    await a.release(alice)
    with warnings.catch_warnings():
        for f in _ADK_WARNINGS:
            warnings.filterwarnings(*f)
        tool = a.make_get_context_pack_tool(["p"])
    result = await in_turn("s", lambda: tool.func(context_pack_id="p"))
    assert result["status"] == "not_ready"
    assert result["detail"] == "no open connection for this turn"
    assert not any(c.request.url.path.endswith("/context-packs/p") for c in beacon.calls)
    await a.close()


async def test_connection_lookup_has_no_fallback(beacon) -> None:
    a = user_only()
    alice = user_auth(ALICE)
    await a.bind_auth("s", alice)
    await turn(a, "unbound")
    [(key, conn)] = a._users.live()
    assert a._conn_for_session("s") is conn
    assert a._conn_for_session("unbound") is None
    await a.release(alice)
    assert a._conn_for_session("s") is None
    assert a._manager_for("s") is None
    await a.close()


# ── lifecycle ─────────────────────────────────────────────────────────────


async def test_release_closes_one_user_and_detaches(beacon) -> None:
    a = user_only()
    alice, bob = user_auth(ALICE), user_auth(BOB)
    await a.bind_auth("sa", alice)
    await a.bind_auth("sb", bob)
    await turn(a, "sa")
    await turn(a, "sb")
    assert len(alice._attached) == 2 and len(bob._attached) == 2
    await a.release(alice)
    await a.release(alice)  # repeat is a no-op
    assert alice._attached == [] and len(bob._attached) == 2
    assert not any(k[1] == ALICE for k in a._managers)
    assert not a._users._http.is_closed  # shared, still serving Bob
    await turn(a, "sb")
    with pytest.raises(RuntimeError, match="was released"):
        await a.bind_auth("sa", alice)  # release is final for this auth
    alice = user_auth(ALICE)  # Alice signs in again: a new auth
    await a.bind_auth("sa", alice)  # fresh connection
    await turn(a, "sa")
    assert len(alice._attached) == 2
    assert len(entries_by_token(beacon)[f"tok-{ALICE}"]) == 2
    await a.close()


async def test_release_flushes_an_unfinished_turn(beacon) -> None:
    a = user_only()
    alice = user_auth(ALICE)
    await a.bind_auth("s", alice)

    async def half_turn():
        await a.callback_kwargs()["before_model_callback"](ctx("s"), llm_request())

    await asyncio.ensure_future(half_turn())
    assert a._buffers.get("s")
    assert entries_by_token(beacon) == {}
    await a.release(alice)
    assert not a._buffers.get("s")
    assert list(entries_by_token(beacon)) == [f"tok-{ALICE}"]
    assert a._managers == {}
    await a.close()


async def test_close_closes_all_and_later_binds_raise(beacon) -> None:
    a = user_only()
    alice, bob, svc = user_auth(ALICE), user_auth(BOB), cust(SERVICE)
    await a.bind_auth("sa", alice)
    await a.bind_auth("sb", bob)
    await a.bind_auth("svc", svc)
    await turn(a, "sa")
    await turn(a, "sb")
    await turn(a, "svc")
    http = a._users._http
    await a.close()
    await a.close()  # idempotent
    assert http.is_closed
    assert alice._attached == [] and bob._attached == [] and svc._attached == []
    assert a._managers == {}
    with pytest.raises(RuntimeError, match="closed"):
        await a.bind_auth("sc", user_auth(BOB))
    beacon.reset()
    await turn(a, "svc")  # after close: records nothing
    assert beacon.calls.call_count == 0


async def test_users_share_one_cookie_free_http_client(beacon) -> None:
    a = user_only()
    await a.bind_auth("sa", user_auth(ALICE))
    await a.bind_auth("sb", user_auth(BOB))
    http = a._users._http
    clients = [c for _, conn in a._users.live() for c in (conn.ingest, conn.retrieval)]
    assert len(clients) == 4
    assert all(c._client._http is http for c in clients)
    http.cookies.set("sid", "leak", domain="tse.example.com")
    assert len(http.cookies.jar) == 0
    await a.close()


async def test_observer_events_name_the_user_each_call_was_for(beacon) -> None:
    events: list[dict] = []
    a = user_only(http_observer=events.append)
    await a.bind_auth("sa", user_auth(ALICE))
    await a.bind_auth("sb", user_auth(BOB))
    await a.bind_auth("svc", cust(SERVICE))
    await turn(a, "sa")
    assert events and {e["ownerId"] for e in events} == {ALICE}
    events.clear()
    await turn(a, "sb")
    assert events and {e["ownerId"] for e in events} == {BOB}
    events.clear()
    await turn(a, "svc")
    assert events and {e["ownerId"] for e in events} == {SERVICE}
    assert a._users._http.event_hooks["request"]  # the observer is on the shared client
    await a.close()


def test_constructor_takes_no_auth() -> None:
    """No auth on the constructor: every auth goes through bind_auth / auth=."""
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        GoogleAdkAdapter(agent_id="bot", auth=user_auth(ALICE))  # type: ignore[call-arg]


# ── rebinding, release is final ───────────────────────────────────────────


async def test_released_auth_cant_bind_or_call(beacon) -> None:
    a = user_only()
    alice = user_auth(ALICE)
    await a.release(alice)  # released before it was ever used
    with pytest.raises(RuntimeError, match="was released"):
        await a.bind_auth("s", alice)
    with pytest.raises(RuntimeError, match="was released"):
        await in_turn("s", lambda: a.get_context(auth=alice))
    assert a._users.live() == []
    await a.close()


async def test_a_session_can_be_rebound_to_its_owners_new_auth(beacon) -> None:
    """Re-sign-in: a new auth object for the same owner takes the session over."""
    a = user_only()
    first = cust(SERVICE)
    await a.bind_auth("s", first)
    await turn(a, "s")
    await a.bind_auth("s", cust(SERVICE))  # same owner, new auth (still live)
    await turn(a, "s")
    await a.release(first)
    again = cust(SERVICE)
    await a.bind_auth("s", again)  # same owner, after release
    await turn(a, "s")
    assert len(entries_by_token(beacon)[f"tok-{SERVICE}"]) == 3
    assert owners_by_token(beacon) == {f"tok-{SERVICE}": {SERVICE}}
    assert a._session_auths["s"] is again
    await a.close()


async def test_a_session_cannot_be_rebound_to_another_owner(beacon) -> None:
    a = user_only()
    service = cust(SERVICE)
    await a.bind_auth("s", service)
    await turn(a, "s")
    with pytest.raises(ValueError, match="belongs to another owner"):
        await a.bind_auth("s", user_auth(ALICE))
    # ...not even once the first owner's auth is released.
    await a.release(service)
    with pytest.raises(ValueError, match="belongs to another owner"):
        await a.bind_auth("s", cust(BOB))
    # end_session frees the id for a new owner.
    await a.end_session("s")
    await a.bind_auth("s", user_auth(ALICE))
    await turn(a, "s")
    assert set(entries_by_token(beacon)) == {f"tok-{SERVICE}", f"tok-{ALICE}"}
    await a.close()


async def test_a_released_session_falls_back_to_nothing(beacon) -> None:
    a = user_only()
    alice = user_auth(ALICE)
    await a.bind_auth("s", alice)
    await turn(a, "s")
    await a.release(alice)
    await turn(a, "s")  # released: dropped
    assert not any(k[0] == "s" for k in a._managers)
    assert set(entries_by_token(beacon)) == {f"tok-{ALICE}"}
    assert len(entries_by_token(beacon)[f"tok-{ALICE}"]) == 1
    await a.close()


async def test_close_waits_for_pending_flushes(beacon) -> None:
    a = user_only()
    await a.bind_auth("s1", user_auth(ALICE))
    done = asyncio.Event()

    async def slow_flush() -> None:
        await asyncio.sleep(0.01)
        done.set()

    task = asyncio.get_running_loop().create_task(slow_flush())
    a._flush_tasks.add(task)
    task.add_done_callback(a._flush_tasks.discard)
    await a.close()
    assert done.is_set()


async def test_release_waits_for_pending_flushes(beacon) -> None:
    a = user_only()
    alice = user_auth(ALICE)
    await a.bind_auth("s1", alice)
    done = asyncio.Event()

    async def slow_flush() -> None:
        await asyncio.sleep(0.01)
        done.set()

    task = asyncio.get_running_loop().create_task(slow_flush())
    a._flush_tasks.add(task)
    task.add_done_callback(a._flush_tasks.discard)
    await a.release(alice)
    assert done.is_set()
    await a.close()


async def test_get_context_without_auth_does_not_claim_a_fresh_session(beacon) -> None:
    a = user_only()
    assert await in_turn("fresh", lambda: a.get_context()) is None  # unbound: no read
    await a.bind_auth("fresh", user_auth(ALICE))  # the user's first write is not blocked
    await turn(a, "fresh")
    assert set(entries_by_token(beacon)) == {f"tok-{ALICE}"}
    await a.close()


async def test_released_auth_is_refused_before_any_token_exchange() -> None:
    a = user_only()
    alice = user_auth(ALICE)
    calls = 0
    real = alice.aget_token

    async def counting() -> tuple[str, str]:
        nonlocal calls
        calls += 1
        return await real()

    alice.aget_token = counting  # type: ignore[method-assign]
    await a.release(alice)
    with pytest.raises(RuntimeError, match="was released"):
        await a.bind_auth("s", alice)
    with pytest.raises(RuntimeError, match="was released"):
        await in_turn("s", lambda: a.get_context(auth=alice))
    assert calls == 0
    await a.close()


# ── Eviction cleanup ─────────────────────────────────────────────────────


# ── Eviction: what a dropped session keeps ──────────────────────────────


# ── review fixes ──────────────────────────────────────────────────────────


def _context_reads(mock) -> list[tuple[str, dict]]:
    """``(token, body)`` of every POST /context (get_context) call."""
    return [
        (token_of(c.request), json.loads(c.request.content))
        for c in mock.calls
        if c.request.url.path == "/api/v1/agentic/context"
    ]


async def test_bind_auth_requires_a_session_id() -> None:
    a = user_only()
    with pytest.raises(ValueError, match="session_id is required"):
        await a.bind_auth("", cust(SERVICE))
    assert a._users.live() == []
    await a.close()


async def test_the_turns_session_does_not_outlive_the_turn(beacon) -> None:
    """The final after_model ends the turn: later code in the same task no
    longer resolves to the session (owner, auth-less reads)."""
    a = user_only()
    await a.bind_auth("s", user_auth(ALICE))

    async def same_task() -> None:
        cbs = a.callback_kwargs()
        c = ctx("s")
        await cbs["before_model_callback"](c, llm_request())
        tool_call = llm_response("thinking")
        tool_call.content.parts[0].function_call = MagicMock()
        await cbs["after_model_callback"](c, tool_call)
        assert a.owner_id == ALICE  # mid-turn: still the turn's session
        await cbs["after_model_callback"](c, llm_response())
        assert _current_session_id.get() is None
        assert a.owner_id is None
        with pytest.raises(ValueError, match="auth= is required"):
            await a.get_context()

    await asyncio.ensure_future(same_task())
    await a.close()


async def test_release_drops_the_sessions_bindings(beacon) -> None:
    a = user_only()
    alice = user_auth(ALICE)
    await a.bind_auth("s1", alice)
    await a.bind_auth("s2", alice)
    await a.bind_auth("s-bob", user_auth(BOB))
    await turn(a, "s1")
    await a.release(alice)
    assert all(auth is not alice for auth in a._session_auths.values())
    assert set(a._session_keys) == {"s-bob"}
    assert "s1" not in a._sessions_initialised
    # The one-owner claim stays: s1 is still Alice's.
    assert a._session_owners["s1"] == ALICE
    await a.close()


async def test_unbound_turn_does_not_consume_the_conversation_open(beacon) -> None:
    """A turn before bind_auth records nothing and leaves the open for the
    first bound turn: on_conversation_start fires then, and the lifecycle runs."""
    a = user_only()
    opened: list[str] = []
    a.hooks(on_conversation_start=lambda sid, _ctx: opened.append(sid) or None)
    await a._ensure_conversation("s")
    await turn(a, "s")
    assert "s" not in a._sessions_initialised and opened == []
    assert beacon.calls.call_count == 0
    await a.bind_auth("s", user_auth(ALICE))
    await turn(a, "s")
    assert opened == ["s"] and "s" in a._sessions_initialised
    assert len(entries_by_token(beacon)[f"tok-{ALICE}"]) == 1
    await a.close()


async def test_apply_owner_id_before_bind_is_checked_at_bind() -> None:
    a = user_only()
    a.apply("s", owner_id=BOB)
    with pytest.raises(ValueError, match="doesn't match the signed-in user"):
        await a.bind_auth("s", user_auth(ALICE))
    assert "s" not in a._session_keys and "s" not in a._session_owners
    # The user's own id is fine.
    a.apply("s2", owner_id=ALICE)
    await a.bind_auth("s2", user_auth(ALICE))
    # A ContextAuth session ignores it (the owner is the xid).
    a.apply("s3", owner_id=BOB)
    await a.bind_auth("s3", cust(SERVICE))
    assert a._owner_for_session("s3") == SERVICE
    assert a._pending_owner_ids == {"s": BOB}  # the refused bind keeps it
    await a.close()


async def test_evicted_manager_does_not_reopen_the_conversation(beacon) -> None:
    """LRU eviction drops a manager, not the session: a returning session
    keeps recording without re-injecting or re-firing the open hook."""
    a = user_only()
    a._MGR_CAP = 1
    opened: list[str] = []
    a.hooks(on_conversation_start=lambda sid, _ctx: opened.append(sid) or None)
    await a.bind_auth("s1", cust(SERVICE))
    await a.bind_auth("s2", cust(SERVICE))
    await turn(a, "s1")
    await turn(a, "s2")  # evicts s1's manager
    await asyncio.sleep(0)
    assert [k[0] for k in a._managers] == ["s2"]
    await turn(a, "s1")  # rebuilt manager
    assert opened == ["s1", "s2"]
    posted = [
        c.request.url.path for c in beacon.calls if c.request.url.path.endswith("/entries")
    ]
    assert posted.count("/api/v1/agentic/conversations/s1/entries") == 2
    await a.close()


async def test_fallback_finds_the_owners_session_after_re_sign_in(beacon) -> None:
    """A session_id-less read with the owner's NEW auth still lands on the
    session that owner's previous auth wrote."""
    a = user_only()
    first = cust(SERVICE)
    await a.bind_auth("s", first)
    await turn(a, "s")
    await a.release(first)
    again = cust(SERVICE)
    await a.get_context(auth=again)
    reads = _context_reads(beacon)
    assert reads and reads[-1][1]["conversation_id"] == "s"
    assert reads[-1][1]["owner_id"] == SERVICE
    # Another owner has no last session: nothing is read for them.
    before = len(reads)
    assert await a.get_context(auth=cust(BOB)) is None
    assert len(_context_reads(beacon)) == before
    await a.close()


async def test_api_key_auth_works_as_a_per_call_auth(beacon) -> None:
    from agentic_context.auth import ApiKeyAuth

    a = user_only()
    auth = _faked(
        ApiKeyAuth("key", aid="agent-1", xid="cust-7", secret_server_url="https://secret.example.com"),
        "cust-7", user=False,
    )
    await a.bind_auth("s", auth)
    await turn(a, "s")
    assert owners_by_token(beacon) == {"tok-cust-7": {"cust-7"}}
    await a.get_context(auth=auth)
    assert _context_reads(beacon)[-1] == ("tok-cust-7", _context_reads(beacon)[-1][1])
    assert _context_reads(beacon)[-1][1]["owner_id"] == "cust-7"
    await a.release(auth)
    await a.close()


async def test_context_pack_catalog_is_per_agent() -> None:
    """One catalog per adapter, shared by every user: whichever session opens
    fetches it, and every user's turns and tool allowlist read the same one."""
    from unittest.mock import AsyncMock

    from .conftest import register_auth

    pytest.importorskip("google.adk")
    a = user_only()
    alice, bob = cust(ALICE), cust(BOB)
    alice_rc, bob_rc = AsyncMock(), AsyncMock()
    alice_rc.get_context_pack_list = AsyncMock(
        return_value={"contextPacks": [{"contextPackId": "Claims", "description": "c"}]},
    )
    bob_rc.get_context_pack_list = AsyncMock(side_effect=RuntimeError("down"))
    for rc in (alice_rc, bob_rc):
        rc.get_system_prompt = AsyncMock(return_value=None)
        rc.get_context_pack = AsyncMock(return_value={"userContext": []})
    register_auth(a, alice, AsyncMock(), alice_rc)
    register_auth(a, bob, AsyncMock(), bob_rc)
    await a.bind_auth("s-a", alice)
    await a.bind_auth("s-b", bob)

    def req() -> SimpleNamespace:
        return SimpleNamespace(config=SimpleNamespace(system_instruction="BASE"))

    ra, rb = req(), req()
    await a._inject_context_pack_list(ra, True, "s-a")
    # Bob's fetch fails: the agent's catalog is kept, not cleared.
    await a._inject_context_pack_list(rb, True, "s-b")
    alice_rc.get_context_pack_list.assert_awaited_once()
    bob_rc.get_context_pack_list.assert_awaited_once()
    assert "Claims" in ra.config.system_instruction
    assert "Claims" in rb.config.system_instruction
    assert a._pack_catalog.ids == {"Claims"}

    with warnings.catch_warnings():
        for w in _ADK_WARNINGS:
            warnings.filterwarnings(*w)
        tool = a.make_get_context_pack_tool(["PlanRules"])
    a._new_manager = lambda sid, owner, conn: SimpleNamespace(_session_id=sid)
    bob_claims = await in_turn("s-b", lambda: tool.func(context_pack_id="Claims"))
    assert bob_claims["status"] == "ok"

    # Ending a session leaves the agent's catalog in place.
    await a.end_session("s-a")
    assert a._pack_catalog.ids == {"Claims"}
    await a.close()


async def test_two_real_context_auths_exchange_and_post_as_themselves(monkeypatch) -> None:
    """Two ContextAuths through the real JWT → a360 exchange (HTTP mocked, the
    exchange code real): each user's Beacon calls carry their own CDP token
    and owner, and never the other's."""
    monkeypatch.setattr("agentic_context.auth._sign_jwt", lambda claims, key: "fake.jwt")
    login, core, tse = (
        "login.test.salesforce.com", "https://core.test.salesforce.com",
        "https://tse.test.salesforce.com",
    )

    def a360(request: httpx.Request) -> httpx.Response:
        xid = dict(httpx.QueryParams(request.content.decode()))["xid"]
        return httpx.Response(200, json={
            "access_token": f"cdp-{xid}", "instance_url": tse, "expires_in": 3600,
        })

    def users(x: str) -> ContextAuth:
        return ContextAuth(
            private_key="-----BEGIN PRIVATE KEY-----\nMIIfake\n-----END PRIVATE KEY-----",
            consumer_key="3MVG.test", subject="svc@org.com", login_url=login,
            aid="agent-1", xid=x,
        )

    with respx.mock(assert_all_called=True) as mock:
        mock.post(f"https://{login}/services/oauth2/token").mock(
            return_value=httpx.Response(200, json={"access_token": "core", "instance_url": core}),
        )
        mock.post(f"{core}/services/a360/token").mock(side_effect=a360)
        beacon_route = mock.route(host="tse.test.salesforce.com").mock(
            return_value=httpx.Response(200, json={"userContext": []}),
        )
        a = user_only()
        alice, bob = users(ALICE), users(BOB)
        await a.bind_auth("s-alice", alice)
        await a.bind_auth("s-bob", bob)
        await turn(a, "s-alice")
        await turn(a, "s-bob")
        await turn(a, "s-alice")
        await in_turn("s-bob", lambda: a.get_context())
        await a.get_context(auth=alice)

        calls = list(beacon_route.calls)
        assert calls
        seen: dict[str, set[str]] = {}
        for c in calls:
            tok = token_of(c.request)
            assert tok in {f"cdp-{ALICE}", f"cdp-{BOB}"}
            owner = None
            if c.request.content:
                body = json.loads(c.request.content)
                owner = (
                    body.get("conversationOwnerId") or body.get("ownerId")
                    or body.get("owner_id")
                )
            if owner:
                seen.setdefault(tok, set()).add(owner)
        assert seen == {f"cdp-{ALICE}": {ALICE}, f"cdp-{BOB}": {BOB}}
        assert {token_of(c.request) for c in calls if "s-alice" in str(c.request.url)} == {
            f"cdp-{ALICE}"
        }
        assert {token_of(c.request) for c in calls if "s-bob" in str(c.request.url)} == {
            f"cdp-{BOB}"
        }
        await a.close()
