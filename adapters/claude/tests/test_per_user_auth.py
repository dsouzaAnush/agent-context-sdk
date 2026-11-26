# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""One ClaudeAdapter, many end users: every call takes the user's ``auth=``
(a signed-in ``UserContextAuth``, or a ``ContextAuth`` with the user's xid)."""
from __future__ import annotations

import asyncio
import importlib
import json
import sys
from datetime import datetime, timezone
from unittest.mock import MagicMock

import httpx
import pytest
import respx

# The tool/options tests need the real claude_agent_sdk (@tool, create_sdk_mcp_server,
# ClaudeAgentOptions): evict a MagicMock stub other modules may have installed.
_stub = sys.modules.get("claude_agent_sdk")
if _stub is not None and isinstance(_stub, MagicMock):
    del sys.modules["claude_agent_sdk"]
try:
    import claude_agent_sdk  # noqa: F401
    importlib.reload(claude_agent_sdk)
    _HAS_REAL_SDK = not isinstance(sys.modules["claude_agent_sdk"], MagicMock)
except ImportError:
    _HAS_REAL_SDK = False

needs_sdk = pytest.mark.skipif(not _HAS_REAL_SDK, reason="claude_agent_sdk not installed")

from agentic_context import ContextAuth  # noqa: E402
from agentic_context.auth import UserContextAuth  # noqa: E402
from agentic_context_claude import ClaudeAdapter  # noqa: E402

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


def transcript(tmp_path, user_msg: str, agent_msg: str) -> str:
    now = datetime.now(timezone.utc).isoformat()
    entries = [
        {"type": "human", "uuid": "u1", "message": {"role": "user",
         "content": [{"type": "text", "text": user_msg}]}, "timestamp": now},
        {"type": "assistant", "uuid": "a1", "message": {"role": "assistant",
         "content": [{"type": "text", "text": agent_msg}]}, "timestamp": now},
    ]
    path = tmp_path / f"t-{abs(hash(user_msg))}.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n")
    return str(path)


def stop_input(tmp_path, user_msg: str, agent_msg: str) -> dict:
    return {"transcript_path": transcript(tmp_path, user_msg, agent_msg),
            "session_id": "sdk", "last_assistant_message": agent_msg}


@pytest.fixture
def beacon():
    with respx.mock(assert_all_called=False) as router:
        router.route(host="tse.example.com").mock(return_value=httpx.Response(200, json={}))
        yield router


def user_only(**kw) -> ClaudeAdapter:
    return ClaudeAdapter("agent-1", **kw)


def calls_for(router, token: str):
    return [c for c in router.calls if c.request.headers.get("authorization") == f"Bearer {token}"]


def bodies(calls) -> str:
    return " ".join(c.request.content.decode() for c in calls)


async def invoke(tool_obj, args: dict) -> dict:
    return await tool_obj.handler(args)


# ── Constructor ───────────────────────────────────────────────────────────


def test_user_only_constructor_builds_nothing(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("no connection without credentials")

    monkeypatch.setattr("agentic_context._connections.AsyncIngestionClient", boom)
    monkeypatch.setattr("agentic_context._connections.AsyncRetrievalClient", boom)
    adapter = user_only()
    assert adapter._sessions == {}
    assert not hasattr(adapter, "session_id")  # no adapter-wide "current session"


async def test_every_call_needs_auth():
    adapter = user_only()
    with pytest.raises(ValueError, match="auth= is required"):
        await adapter.get_context("s", owner_id=ALICE)
    with pytest.raises(ValueError, match="auth= is required"):
        await adapter.list_sessions(ALICE)
    with pytest.raises(ValueError, match="auth= is required"):
        adapter.hooks("s", ALICE)
    await adapter.close()


async def test_auth_must_be_a_per_call_auth():
    adapter = user_only()
    with pytest.raises(ValueError, match="auth= takes a UserContextAuth"):
        await adapter.get_context("s", auth=object())
    with pytest.raises(ValueError, match="auth= takes a UserContextAuth"):
        adapter.hooks("s", auth="token")
    await adapter.close()


# ── Routing ───────────────────────────────────────────────────────────────


async def test_two_users_post_with_their_own_token_and_owner(beacon, tmp_path):
    adapter = user_only()
    a, b = user_auth(ALICE), user_auth(BOB)
    stop_a = adapter.hooks("sa", auth=a)["Stop"][0].hooks[0]
    stop_b = adapter.hooks("sb", auth=b)["Stop"][0].hooks[0]
    assert adapter._sessions == {}  # with auth=, managers open on the first callback
    await stop_a(stop_input(tmp_path, "hi from alice", "yo"), None, None)
    await stop_b(stop_input(tmp_path, "hi from bob", "sup"), None, None)
    owners = {owner for _, owner, _ in adapter._sessions}
    assert owners == {ALICE, BOB}
    await adapter.close()  # drains the background deliveries

    for token, user, other in ((f"tok-{ALICE}", ALICE, BOB), (f"tok-{BOB}", BOB, ALICE)):
        calls = calls_for(beacon, token)
        assert calls
        assert user in bodies(calls) and other not in bodies(calls)
    assert '"content":"yo"' in bodies(calls_for(beacon, f"tok-{ALICE}"))
    assert '"content":"sup"' in bodies(calls_for(beacon, f"tok-{BOB}"))


async def test_public_calls_hit_beacon_with_the_users_token(beacon):
    adapter = user_only()
    a, b = user_auth(ALICE), user_auth(BOB)
    await adapter.get_context("sa", auth=a)
    await adapter.get_session("sb", auth=b)
    await adapter.list_sessions(auth=a)
    await adapter.start_session("sa", auth=a)
    assert calls_for(beacon, f"tok-{ALICE}") and calls_for(beacon, f"tok-{BOB}")
    assert {c.request.headers["authorization"] for c in beacon.calls} == {
        f"Bearer tok-{ALICE}", f"Bearer tok-{BOB}",
    }
    await adapter.close()


async def test_session_id_none_falls_back_to_that_users_last_session(beacon):
    adapter = user_only()
    a, b = user_auth(ALICE), user_auth(BOB)
    await adapter.start_session("sa", auth=a)
    await adapter.start_session("sb", auth=b)
    before = len(beacon.calls)
    await adapter.get_context(auth=a)
    new = list(beacon.calls)[before:]
    assert new and all(
        c.request.headers["authorization"] == f"Bearer tok-{ALICE}" for c in new
    )
    assert '"sa"' in bodies(new) and '"sb"' not in bodies(new)
    await adapter.close()


async def test_context_and_user_auths_coexist(beacon):
    adapter = user_only()
    a, svc = user_auth(ALICE), cust(SERVICE)
    await adapter.start_session("svc", owner_id="ignored", auth=svc)
    await adapter.start_session("sa", auth=a)
    keys = {sid: key for sid, _, key in adapter._sessions}
    assert keys["svc"].startswith("user-") and keys["sa"].startswith("user-")
    assert keys["svc"] != keys["sa"]
    assert SERVICE in bodies(calls_for(beacon, f"tok-{SERVICE}"))
    assert "ignored" not in bodies(beacon.calls)
    assert ALICE not in bodies(calls_for(beacon, f"tok-{SERVICE}"))
    assert ALICE in bodies(calls_for(beacon, f"tok-{ALICE}"))
    # session_id=None means the caller's own last session.
    assert adapter._last_session_of(SERVICE) == "svc"
    assert adapter._last_session_of(ALICE) == "sa"
    assert adapter._last_session_of(BOB) is None
    await adapter.close()


async def test_session_fallback_never_crosses_owners(beacon):
    """Customer B with no session_id never lands in customer A's session."""
    adapter = user_only()
    a, b = cust("cust-a"), cust("cust-b")
    await adapter.start_session("s-a", auth=a)
    sid, owner, _ = await adapter._conns.resolve(None, None, b)
    assert (sid, owner) == (None, "cust-b")
    sid, owner, _ = await adapter._conns.resolve(None, None, a)
    assert (sid, owner) == ("s-a", "cust-a")
    await adapter.close()


async def test_owner_id_with_auth_must_be_the_users_own(beacon):
    adapter = user_only()
    a = user_auth(ALICE)
    for owner_id in (BOB, ALICE[:15], ""):
        with pytest.raises(ValueError, match="doesn't match the signed-in user"):
            await adapter.get_context("s", owner_id=owner_id, auth=a)
        with pytest.raises(ValueError, match="doesn't match the signed-in user"):
            await adapter.start_session("s", owner_id=owner_id, auth=a)
    assert not beacon.calls  # refused before any write
    await adapter.get_context("s", owner_id=ALICE, auth=a)
    await adapter.get_context("s", auth=a)
    await adapter.close()


@needs_sdk
async def test_tools_built_with_auth_read_on_the_users_connection(beacon):
    adapter = user_only()
    a = user_auth(ALICE)
    recall = adapter.make_context_retrieval_tool("sa", auth=a)
    await invoke(recall, {"topic": "plan"})
    assert calls_for(beacon, f"tok-{ALICE}")
    assert adapter._sessions == {}  # a read on an unbound session keeps no manager
    # Release is final: the tool reads nothing and runs no token exchange.
    await adapter.release(a)
    before, exchanges = len(calls_for(beacon, f"tok-{ALICE}")), a.exchanges
    result = await invoke(recall, {"topic": "plan"})
    assert json.loads(result["content"][0]["text"]) == {"userContext": []}
    assert len(calls_for(beacon, f"tok-{ALICE}")) == before
    assert a.exchanges == exchanges and not adapter._users.live()
    await adapter.close()


@needs_sdk
async def test_pack_tool_built_with_a_released_auth_stays_closed(beacon):
    adapter = user_only()
    a = user_auth(ALICE)
    pack = adapter.make_get_context_pack_tool("sa", auth=a)
    adapter._pack_catalog.pack_ids = {"x"}
    await adapter.start_session("sa", auth=a)
    await adapter.release(a)
    before, exchanges = len(beacon.calls), a.exchanges
    result = await invoke(pack, {"context_pack_id": "x"})
    assert "not_ready" in result["content"][0]["text"]
    assert len(beacon.calls) == before and a.exchanges == exchanges
    assert not adapter._users.live()
    await adapter.close()


@needs_sdk
async def test_hooks_built_with_a_released_auth_skip_without_reopening(beacon, tmp_path):
    adapter = user_only()
    a = user_auth(ALICE)
    hooks = adapter.hooks("sa", auth=a)
    submit = hooks["UserPromptSubmit"][0].hooks[0]
    stop = hooks["Stop"][0].hooks[0]
    await stop(stop_input(tmp_path, "hi", "hello"), None, None)
    await adapter.release(a)  # drains the turn's background delivery
    assert calls_for(beacon, f"tok-{ALICE}")
    before, exchanges = len(beacon.calls), a.exchanges
    # Skips its context read (and the catalog: nothing resolves).
    out = await submit({"prompt": "again", "session_id": "sdk"}, None, None)
    assert "userContext" not in json.dumps(out)
    assert await stop(stop_input(tmp_path, "again", "back"), None, None) == {}
    assert len(beacon.calls) == before and a.exchanges == exchanges
    assert not adapter._users.live()
    await adapter.close()


# ── release / close ───────────────────────────────────────────────────────


async def test_release_closes_one_users_connection_and_detaches(beacon):
    adapter = user_only()
    a, b = user_auth(ALICE), user_auth(BOB)
    await adapter.start_session("sa", auth=a)
    await adapter.start_session("sb", auth=b)
    assert len(a._attached) == 2 and len(b._attached) == 2
    await adapter.release(a)
    await adapter.release(a)  # no-op
    assert a._attached == [] and len(b._attached) == 2
    assert len(adapter._users.live()) == 1
    assert {owner for _, owner, _ in adapter._sessions} == {BOB}
    assert not adapter._users._http.is_closed
    await adapter.get_context("sb", auth=b)
    await adapter.close()


async def test_no_manager_is_built_on_a_connection_released_mid_call(beacon):
    """A call that resolved before a release can't add a manager release missed."""
    adapter = user_only()
    a = user_auth(ALICE)
    sid, owner, conn = await adapter._conns.resolve("sa", None, a)
    await adapter.release(a)
    with pytest.raises(RuntimeError, match="released or the adapter closed"):
        adapter._get_or_create_manager(sid, owner, conn)
    assert adapter._sessions == {}
    await adapter.close()


async def test_close_closes_everything_and_later_calls_raise(beacon):
    adapter = user_only()
    a, b, svc = user_auth(ALICE), user_auth(BOB), cust(SERVICE)
    await adapter.get_context("sa", auth=a)
    await adapter.get_context("sb", auth=b)
    await adapter.start_session("svc", auth=svc)
    http = adapter._users._http
    await adapter.close()
    await adapter.close()  # idempotent
    assert a._attached == [] and b._attached == [] and svc._attached == []
    assert not adapter._users.live() and adapter._sessions == {}
    assert http.is_closed
    with pytest.raises(RuntimeError, match="closed"):
        await adapter.get_context("sa", auth=a)
    with pytest.raises(RuntimeError, match="closed"):
        await adapter.get_context("svc", auth=svc)
    with pytest.raises(RuntimeError, match="closed"):
        adapter.hooks("sa", auth=a)


# ── Shared HTTP client + observer ─────────────────────────────────────────


async def test_users_share_one_cookie_free_http_client(beacon):
    adapter = user_only(http_observer=lambda event: None)
    a, b = user_auth(ALICE), user_auth(BOB)
    await adapter.get_context("sa", auth=a)
    await adapter.get_context("sb", auth=b)
    http = adapter._users._http
    clients = [c for _, conn in adapter._users.live() for c in (conn.ingest, conn.retrieval)]
    assert len(clients) == 4 and all(c._client._http is http for c in clients)
    assert all(conn.owned_http == [] for _, conn in adapter._users.live())
    assert http.event_hooks["request"]  # the observer is wired on the shared client
    assert len(http.cookies.jar) == 0
    await adapter.close()


async def test_observer_events_name_the_user_each_call_was_for(beacon):
    events: list[dict] = []
    adapter = user_only(http_observer=events.append)
    a, b = user_auth(ALICE), user_auth(BOB)
    await adapter.get_context("sa", auth=a)
    assert events and {e["ownerId"] for e in events} == {ALICE}
    events.clear()
    await adapter.get_context("sb", auth=b)
    assert events and {e["ownerId"] for e in events} == {BOB}
    events.clear()
    await adapter.get_context("svc", auth=cust(SERVICE))
    assert events and {e["ownerId"] for e in events} == {SERVICE}
    await adapter.close()


# ── Sync mode ─────────────────────────────────────────────────────────────


@pytest.fixture
def sync_beacon(monkeypatch):
    """Sync clients send through requests, not httpx: record each request."""
    import requests

    sent: list[dict] = []

    def request(self, method, url, **kw):
        sent.append({"url": url, "auth": (kw.get("headers") or {}).get("Authorization"),
                     "body": json.dumps(kw.get("json"))})
        resp = requests.Response()
        resp.status_code, resp._content, resp.url = 200, b"{}", url
        return resp

    monkeypatch.setattr(requests.Session, "request", request)
    return sent


async def test_sync_mode_per_user_connections(sync_beacon, tmp_path):
    adapter = user_only(use_async=False)
    a, b = user_auth(ALICE), user_auth(BOB)
    await adapter.get_context("sa", auth=a)
    stop_b = adapter.hooks("sb", auth=b)["Stop"][0].hooks[0]
    stop_b(stop_input(tmp_path, "hi from bob", "sup"), None, None)
    live = dict(adapter._users.live())
    assert len(live) == 2
    # Sync connections own their HTTP sessions (never the shared async client).
    sessions = [c._session for conn in live.values() for c in (conn.ingest, conn.retrieval)]
    assert len({id(x) for x in sessions}) == 4
    alice = [r for r in sync_beacon if r["auth"] == f"Bearer tok-{ALICE}"]
    bob = [r for r in sync_beacon if r["auth"] == f"Bearer tok-{BOB}"]
    assert alice and bob and len(alice) + len(bob) == len(sync_beacon)
    bob_bodies = " ".join(r["body"] for r in bob)
    assert BOB in bob_bodies and ALICE not in bob_bodies and '"content": "sup"' in bob_bodies
    adapter.release_sync(a)
    assert a._attached == [] and len(adapter._users.live()) == 1
    await adapter.release(b)
    assert b._attached == [] and not adapter._users.live()
    # Release is final in sync mode too: Bob's hook skips, no new exchange.
    before, exchanges = len(sync_beacon), b.exchanges
    assert stop_b(stop_input(tmp_path, "again", "back"), None, None) == {}
    assert len(sync_beacon) == before and b.exchanges == exchanges
    assert not adapter._users.live()
    with pytest.raises(RuntimeError, match="was released"):
        await adapter.get_context("sa", auth=a)
    await adapter.close()
    with pytest.raises(RuntimeError, match="closed"):
        await adapter.get_context("sa", auth=a)


async def test_release_sync_on_async_adapter_raises():
    adapter = user_only()
    with pytest.raises(RuntimeError, match="use_async=False"):
        adapter.release_sync(user_auth(ALICE))
    await adapter.close()


# ── Reusing hooks / options across users ──────────────────────────────────


async def test_reused_hooks_replace_the_previous_users_hooks(beacon):
    adapter = user_only()
    a, b = user_auth(ALICE), user_auth(BOB)
    app_matcher = type("M", (), {"hooks": [lambda *args: {}]})()
    alice_hooks = adapter.hooks("sa", existing_hooks={"Stop": [app_matcher]}, auth=a)
    bob_hooks = adapter.hooks("sb", existing_hooks=alice_hooks, auth=b)
    for event, matchers in bob_hooks.items():
        ours = [cb for m in matchers for cb in m.hooks
                if getattr(cb, "_agentic_context_adapter", None) is adapter]
        assert len(ours) == 1, event
    assert app_matcher in bob_hooks["Stop"]
    await adapter.close()


@needs_sdk
async def test_reused_options_drop_the_previous_users_server(beacon):
    from claude_agent_sdk import ClaudeAgentOptions

    adapter = user_only()
    a, b = user_auth(ALICE), user_auth(BOB)
    app_server = {"type": "stdio", "command": "app"}
    base = ClaudeAgentOptions(mcp_servers={"app": app_server}, allowed_tools=["Read"])
    alice_opts = adapter.apply_to(base, "sa", server_name="alice", auth=a)
    bob_opts = adapter.apply_to(alice_opts, "sb", server_name="bob", auth=b)
    assert set(bob_opts.mcp_servers) == {"app", "bob"}
    assert bob_opts.mcp_servers["app"] is app_server
    assert not [t for t in bob_opts.allowed_tools if t.startswith("mcp__alice__")]
    assert "Read" in bob_opts.allowed_tools
    assert "mcp__bob__recall_customer_context" in bob_opts.allowed_tools
    await adapter.close()


def test_constructor_takes_no_auth() -> None:
    """No adapter holds credentials: every auth goes per call."""
    with pytest.raises(TypeError, match="unexpected keyword argument 'auth'"):
        ClaudeAdapter(agent_id="bot", auth=user_auth(ALICE))


# ── Review fixes: reads never bind, released auth, turns, dropped sessions ──


@needs_sdk
async def test_a_released_auth_is_refused_everywhere_with_no_token_exchange(beacon, tmp_path):
    adapter = user_only()
    a = user_auth(ALICE)
    await adapter.start_session("sa", auth=a)
    await adapter.release(a)
    exchanges, calls = a.exchanges, len(beacon.calls)
    for call in (
        lambda: adapter.get_context("sa", auth=a),
        lambda: adapter.get_session("sa", auth=a),
        lambda: adapter.start_session("sa", auth=a),
        lambda: adapter.push("sa", stop_input(tmp_path, "hi", "yo"), auth=a),
        lambda: adapter.ingest("sa", [object()], auth=a),  # refused before records are read
        lambda: adapter.list_sessions(auth=a),
        lambda: adapter.get_context_pack_instruction("sa", auth=a),
    ):
        with pytest.raises(RuntimeError, match="was released"):
            await call()
    with pytest.raises(RuntimeError, match="was released"):
        adapter.hooks("sa", auth=a)
    assert a.exchanges == exchanges and len(beacon.calls) == calls
    await adapter.close()


@needs_sdk
async def test_a_read_on_an_unbound_session_keeps_no_manager(beacon):
    adapter = user_only()
    await adapter.get_session("sa", auth=user_auth(ALICE))
    assert adapter._sessions == {}
    await adapter.close()


# ── Sessions: no SDK-side ownership, end_session ─────────────────────────


async def test_one_session_one_owner(beacon):
    """A session belongs to the first owner that uses it; another owner is refused
    before any call, the same owner with a new auth is fine."""
    adapter = user_only()
    await adapter.start_session("s", auth=user_auth(ALICE))
    sent = len(beacon.calls)
    for other in (user_auth(BOB), cust(SERVICE)):
        with pytest.raises(ValueError, match="another owner"):
            await adapter.start_session("s", auth=other)
        with pytest.raises(ValueError, match="another owner"):
            await adapter.get_context("s", auth=other)
    assert len(beacon.calls) == sent
    await adapter.get_context("s", auth=user_auth(ALICE))  # same owner, new auth
    await adapter.close()


async def test_each_owner_sends_with_their_own_token(beacon):
    adapter = user_only()
    await adapter.start_session("sa", auth=user_auth(ALICE))
    await adapter.start_session("sb", auth=user_auth(BOB))
    await adapter.start_session("sc", auth=cust(SERVICE))
    for token, owner in ((f"tok-{ALICE}", ALICE), (f"tok-{BOB}", BOB), (f"tok-{SERVICE}", SERVICE)):
        sent = bodies(calls_for(beacon, token))
        assert owner in sent
    assert ALICE not in bodies(calls_for(beacon, f"tok-{BOB}"))
    await adapter.close()


async def test_owner_ids_are_not_normalised(beacon):
    adapter = user_only()
    await adapter.start_session("s", auth=cust(ALICE[:15]))
    with pytest.raises(ValueError, match="another owner"):  # 15- vs 18-char ids differ
        await adapter.start_session("s", auth=cust(ALICE))
    await adapter.close()


async def test_a_read_alone_keeps_no_manager(beacon):
    adapter = user_only()
    svc = cust(SERVICE)
    await adapter.get_context("fresh", auth=svc)
    await adapter.get_session("fresh", auth=svc)
    assert adapter._sessions == {}
    await adapter.close()


async def test_end_session_closes_and_forgets_the_session(beacon):
    adapter = user_only()
    svc = cust(SERVICE)
    await adapter.start_session("s", auth=svc)
    await adapter.start_session("s", auth=cust(SERVICE))  # same owner, second auth
    await adapter.start_session("other", auth=svc)
    adapter._sessions_opened.add("s")
    managers = [m for k, m in adapter._sessions.items() if k[0] == "s"]
    await adapter.end_session("s")
    assert [k[0] for k in adapter._sessions] == ["other"]
    assert "s" not in adapter._sessions_opened
    assert all(m._closed for m in managers)
    await adapter.end_session("never-seen")  # no-op
    # The ownership claim went with it: another owner may now use "s".
    alice = user_auth(ALICE)
    await adapter.start_session("s", auth=alice)
    await adapter.end_session("s")
    # The auth stays open (the app releases it): same connection, no new exchange.
    await adapter.start_session("s", auth=svc)  # starts fresh
    assert ("s", SERVICE) in {k[:2] for k in adapter._sessions}
    assert svc.exchanges == 1
    await adapter.close()


async def test_end_session_sync_mode(sync_beacon):
    adapter = ClaudeAdapter("agent-1", use_async=False)
    svc = cust(SERVICE)
    await adapter.start_session("s", auth=svc)
    assert [k[0] for k in adapter._sessions] == ["s"]
    adapter.end_session_sync("s")
    assert adapter._sessions == {}
    await adapter.start_session("s", auth=svc)
    await adapter.end_session("s")  # the awaitable form works in sync mode too
    assert adapter._sessions == {}
    await adapter.close()
    with pytest.raises(RuntimeError, match="use_async=False"):
        user_only().end_session_sync("s")


# ── One session, one owner: hooks / push / tools ─────────────────────────


@needs_sdk
async def test_hooks_for_another_owners_session(beacon, tmp_path):
    adapter = user_only()
    await adapter.start_session("s", auth=cust(ALICE))
    # Owner known up front (xid): refused at build time.
    with pytest.raises(ValueError, match="another owner"):
        adapter.hooks("s", auth=cust(BOB))
    with pytest.raises(ValueError, match="another owner"):
        await adapter.push("s", stop_input(tmp_path, "hi", "yo"), auth=cust(BOB))
    # Owner known only after the exchange (signed-in user): refused when fired.
    bob = user_auth(BOB)
    hooks = adapter.hooks("s", auth=bob)
    submit, stop = hooks["UserPromptSubmit"][0].hooks[0], hooks["Stop"][0].hooks[0]
    assert await submit({"prompt": "hi", "session_id": "sdk"}, None, None) == {}
    assert await stop(stop_input(tmp_path, "hi", "yo"), None, None) == {}
    assert calls_for(beacon, f"tok-{BOB}") == []
    assert "s" not in adapter._sessions_opened
    # The tools refuse it too, without raising into the model.
    pack = adapter.make_get_context_pack_tool("s", auth=bob)
    assert "not_ready" in (await invoke(pack, {"context_pack_id": "x"}))["content"][0]["text"]
    assert calls_for(beacon, f"tok-{BOB}") == []
    # The owner itself, on a fresh auth, is fine.
    adapter.hooks("s", auth=cust(ALICE))
    await adapter.close()


@needs_sdk
async def test_tool_builders_refuse_a_released_auth(beacon):
    adapter = user_only()
    a = user_auth(ALICE)
    await adapter.start_session("sa", auth=a)
    await adapter.release(a)
    with pytest.raises(RuntimeError, match="was released"):
        adapter.make_context_retrieval_tool("sa", auth=a)
    with pytest.raises(RuntimeError, match="was released"):
        adapter.make_get_context_pack_tool("sa", auth=a)
    await adapter.close()


# ── Per-owner catalog / instruction ───────────────────────────────────────


def _owner_of(request) -> str:
    return request.headers["authorization"].removeprefix("Bearer tok-")


@pytest.fixture
def catalog_beacon():
    """Beacon whose pack list / system prompt answer per owner (by token).

    ``packs[owner]`` is a list of packs or an error status; ``prompts[owner]``
    is the prompt text or an error status. Anything else answers ``200 {}``.
    """
    packs: dict[str, object] = {}
    prompts: dict[str, object] = {}

    def pack_list(request):
        got = packs.get(_owner_of(request), [])
        if isinstance(got, int):
            return httpx.Response(got, json={"error": "nope"})
        return httpx.Response(200, json={"contextPacks": got})

    def prompt(request):
        got = prompts.get(_owner_of(request), 404)
        if isinstance(got, int):
            return httpx.Response(got, json={"error": "nope"})
        return httpx.Response(200, text=got, headers={"content-type": "text/plain"})

    with respx.mock(assert_all_called=False) as router:
        router.get(host="tse.example.com", path="/api/v1/agentic/runtime-context-packs").mock(
            side_effect=pack_list)
        router.get(host="tse.example.com",
                   path__startswith="/api/v1/agentic/prompts/system/").mock(side_effect=prompt)
        router.route(host="tse.example.com").mock(return_value=httpx.Response(200, json={}))
        yield router, packs, prompts


def _pack(pid: str) -> dict:
    return {"contextPackId": pid, "description": f"{pid} pack", "version": 1}


async def _turn(adapter, sid, auth) -> str:
    submit = adapter.hooks(sid, auth=auth)["UserPromptSubmit"][0].hooks[0]
    return json.dumps(await submit({"prompt": "hi", "session_id": "sdk"}, None, None))


async def _pack_status(adapter, sid, auth, pid) -> str:
    tool = adapter.make_get_context_pack_tool(sid, auth=auth)
    return json.loads((await invoke(tool, {"context_pack_id": pid}))["content"][0]["text"])["status"]


@needs_sdk
async def test_the_catalog_is_per_agent_and_fetched_on_the_callers_connection(catalog_beacon):
    """One catalog per adapter, shared by every user; each fetch still runs on
    the calling user's own connection, and a failed fetch keeps the last one."""
    router, packs, _ = catalog_beacon
    packs[ALICE], packs[BOB] = [_pack("SharedPack")], 400
    adapter = user_only()
    a, b = user_auth(ALICE), user_auth(BOB)
    assert "SharedPack" in await _turn(adapter, "sa", a)
    assert "SharedPack" in await _turn(adapter, "sb", b)  # Bob's fetch failed: kept
    assert await _pack_status(adapter, "sb", b, "SharedPack") != "invalid_pack"
    pack_calls = [c for c in router.calls if c.request.url.path.endswith("/runtime-context-packs")]
    assert [_owner_of(c.request) for c in pack_calls] == [ALICE, BOB]
    await adapter.close()


# ── Fallback: writes only, per owner ──────────────────────────────────────


@needs_sdk
async def test_a_read_only_turn_is_not_a_fallback(beacon, tmp_path):
    adapter = user_only()
    a = user_auth(ALICE)
    hooks = adapter.hooks("sa", auth=a)
    await hooks["UserPromptSubmit"][0].hooks[0]({"prompt": "hi", "session_id": "sdk"}, None, None)
    assert await adapter.get_context(auth=a) is None  # submit only reads
    await hooks["Stop"][0].hooks[0](stop_input(tmp_path, "hi", "yo"), None, None)
    await adapter.get_context(auth=a)
    ctx = [c for c in beacon.calls if c.request.url.path == "/api/v1/agentic/context"]
    assert json.loads(ctx[-1].request.content)["conversation_id"] == "sa"
    await adapter.close()


@needs_sdk
async def test_a_failed_resolve_does_not_use_up_the_first_turn(catalog_beacon):
    _, packs, _ = catalog_beacon
    packs[ALICE] = [_pack("AlicePack")]
    adapter = user_only()
    a = user_auth(ALICE)
    real, failed = a.aget_token, []

    async def flaky():
        if not failed:
            failed.append(True)
            raise RuntimeError("exchange down")
        return await real()

    a.aget_token = flaky  # type: ignore[method-assign]
    assert await _turn(adapter, "sa", a) == "{}"
    assert "sa" not in adapter._sessions_opened
    assert "AlicePack" in await _turn(adapter, "sa", a)  # the open still seeds
    await adapter.close()


# ── Real token exchange, two users ────────────────────────────────────────


async def test_real_exchange_each_user_reaches_beacon_with_their_own_token(monkeypatch, tmp_path):
    """Two ContextAuths through the real two-leg exchange (only the JWT signing
    and HTTP are faked): every Beacon request carries the token minted for the
    xid whose conversation it is, and leg 1 is shared."""
    monkeypatch.setattr("agentic_context.auth._sign_jwt", lambda claims, key: "signed.jwt")
    xa, xb = "xid-alice", "xid-bob"
    tse = "tse.c360a.salesforce.com"

    def a360(request):
        form = dict(httpx.QueryParams(request.content.decode()))
        assert form["aid"] == "agent-1"
        return httpx.Response(200, json={
            "access_token": f"cdp-{form['xid']}", "instance_url": f"https://{tse}",
            "expires_in": 3600,
        })

    with respx.mock(assert_all_called=False) as router:
        leg1 = router.post("https://login.salesforce.com/services/oauth2/token").mock(
            return_value=httpx.Response(200, json={
                "access_token": "core-tok", "instance_url": "https://org.my.salesforce.com",
            }))
        leg2 = router.post("https://org.my.salesforce.com/services/a360/token").mock(
            side_effect=a360)
        router.route(host=tse).mock(return_value=httpx.Response(200, json={}))

        creds = dict(CREDS, login_url="login.salesforce.com")
        alice = ContextAuth(**creds, aid="agent-1", xid=xa)
        bob = ContextAuth(**creds, aid="agent-1", xid=xb)
        adapter = user_only()
        for sid, auth in (("sa", alice), ("sb", bob)):
            await adapter.start_session(sid, auth=auth)
            await adapter.push(sid, stop_input(tmp_path, f"hi {sid}", "yo"), auth=auth)
            await adapter.get_context(sid, auth=auth)
        with pytest.raises(ValueError, match="another owner"):
            await adapter.get_context("sa", auth=bob)
        await adapter.close()

        assert leg1.call_count == 1 and leg2.call_count == 2
        seen = {xa: 0, xb: 0}
        for call in (c for c in router.calls if c.request.url.host == tse):
            token = call.request.headers["authorization"]
            body = json.loads(call.request.content or b"{}")
            parts = call.request.url.path.split("/")
            sid = (body.get("conversation_id") or body.get("conversationId")
                   or next((p for p in ("sa", "sb") if p in parts), None))
            assert sid in ("sa", "sb"), call.request.url
            owner = xa if sid == "sa" else xb
            assert token == f"Bearer cdp-{owner}", (call.request.url, token)
            sent = call.request.content.decode()
            other = xb if owner == xa else xa
            assert other not in sent
            for key in ("conversationOwnerId", "ownerId", "owner_id"):
                if key in body:
                    assert body[key] == owner
            seen[owner] += 1
        assert seen[xa] >= 3 and seen[xb] >= 3
