# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Internal per-user connection registry (``agentic_context._connections``)."""
from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from agentic_context import ApiKeyAuth, ContextAuth
from agentic_context._connections import (
    UserConnections,
    owner_of_request,
    require_auth,
    shared_http_client,
    user_auth,
    user_owner,
    user_owner_sync,
)
from agentic_context.auth import UserContextAuth

ALICE = "005000000000001AAA"
BOB = "005000000000002AAA"


def make_auth(user_id: str, *, gate: asyncio.Event | None = None) -> UserContextAuth:
    auth = UserContextAuth(refresh_token="rt", consumer_key="ck", login_url="login.example.com", aid="agent-1")
    auth.exchanges = 0  # type: ignore[attr-defined]

    def fetch() -> tuple[str, str]:
        auth._user_id = user_id
        auth.exchanges += 1  # type: ignore[attr-defined]
        return f"tok-{user_id}", "https://beacon.example.com"

    async def afetch() -> tuple[str, str]:
        if gate is not None:
            await gate.wait()
        await asyncio.sleep(0)
        return fetch()

    auth.get_token = fetch  # type: ignore[method-assign]
    auth.aget_token = afetch  # type: ignore[method-assign]
    return auth


class Conn:
    def __init__(self, auth: UserContextAuth, token: str, http: Any) -> None:
        self.auth, self.token, self.http = auth, token, http
        self.client = object()
        auth.attach(self.client)
        self.closed = False


def registry(*, sync_close: bool = False) -> tuple[UserConnections[Conn], list[Conn]]:
    built: list[Conn] = []

    def build(key, auth, token, base_url, http):
        conn = Conn(auth, token, http)
        conn.key = key
        built.append(conn)
        return conn

    async def aclose(conn):
        conn.closed = True

    def sclose(conn):
        conn.closed = True

    reg = UserConnections(
        "TestAdapter",
        build=build,
        close=sclose if sync_close else aclose,
        clients=lambda c: (c.client,),
    )
    return reg, built


# ── helpers ───────────────────────────────────────────────────────────────


def _fake_exchange(auth: Any, xid: str, gate: asyncio.Event | None) -> Any:
    auth.exchanges = 0  # type: ignore[attr-defined]

    def fetch() -> tuple[str, str]:
        auth.exchanges += 1  # type: ignore[attr-defined]
        return f"tok-{xid}", "https://beacon.example.com"

    async def afetch() -> tuple[str, str]:
        if gate is not None:
            await gate.wait()
        await asyncio.sleep(0)
        return fetch()

    auth.get_token = fetch  # type: ignore[method-assign]
    auth.aget_token = afetch  # type: ignore[method-assign]
    return auth


def make_ctx_auth(xid: str, *, gate: asyncio.Event | None = None) -> ContextAuth:
    """An end user's ContextAuth whose token exchange is faked."""
    auth = ContextAuth(
        private_key="k", consumer_key="ck", subject="svc@x", login_url="l", aid="agent-1", xid=xid,
    )
    return _fake_exchange(auth, xid, gate)


def make_api_key_auth(xid: str) -> ApiKeyAuth:
    """An end user's ApiKeyAuth whose token exchange is faked."""
    return _fake_exchange(ApiKeyAuth("key", aid="agent-1", xid=xid), xid, None)


def test_user_auth_accepts_every_per_call_auth_and_none() -> None:
    assert user_auth(None, "A") is None
    for auth in (make_auth(ALICE), make_ctx_auth("cust-1"), make_api_key_auth("cust-2")):
        assert user_auth(auth, "A") is auth
        assert require_auth(auth, "A") is auth
    with pytest.raises(ValueError, match="auth= takes a UserContextAuth.*got object"):
        user_auth(object(), "A")
    with pytest.raises(ValueError, match="A: auth= is required"):
        require_auth(None, "A")


def test_context_auth_and_api_key_auth_require_aid_and_xid() -> None:
    creds = {"private_key": "k", "consumer_key": "ck", "subject": "s", "login_url": "l"}
    for aid, xid, missing in (("", "x", "aid="), ("a", "", "xid=")):
        with pytest.raises(ValueError, match=missing):
            ContextAuth(**creds, aid=aid, xid=xid)
        with pytest.raises(ValueError, match=missing):
            ApiKeyAuth("key", aid=aid, xid=xid)
    with pytest.raises(ValueError, match="aid="):
        UserContextAuth(refresh_token="rt", consumer_key="ck", login_url="l", aid="")


async def test_user_owner_accepts_the_users_own_id_and_refuses_any_other() -> None:
    auth = make_auth(ALICE)
    assert await user_owner(auth, None, "A") == ALICE
    assert await user_owner(auth, ALICE, "A") == ALICE
    assert user_owner_sync(make_auth(BOB), None, "A") == BOB
    assert user_owner_sync(auth, ALICE, "A") == ALICE
    for owner_id in (BOB, ALICE[:15], ""):  # exact match only; "" is not "omitted"
        with pytest.raises(ValueError, match="doesn't match the signed-in user"):
            await user_owner(auth, owner_id, "A")
        with pytest.raises(ValueError, match="doesn't match the signed-in user"):
            user_owner_sync(auth, owner_id, "A")


async def test_user_owner_without_user_id_raises() -> None:
    auth = make_auth("")
    with pytest.raises(ValueError, match="no user id"):
        await user_owner(auth, None, "A")


# ── UserConnections ───────────────────────────────────────────────────────


async def test_acquire_opens_once_and_reuses() -> None:
    reg, built = registry()
    alice = make_auth(ALICE)
    key, conn = await reg.acquire(alice)
    assert key.startswith("user-") and conn.token == f"tok-{ALICE}"
    assert await reg.acquire(alice) == (key, conn)
    assert reg.lookup(key) is conn and reg.lookup("nope") is None and reg.lookup(None) is None
    assert len(built) == 1
    await reg.aclose()


async def test_concurrent_first_acquires_share_one_opening() -> None:
    reg, built = registry()
    gate = asyncio.Event()
    alice = make_auth(ALICE, gate=gate)
    tasks = [asyncio.ensure_future(reg.acquire(alice)) for _ in range(3)]
    await asyncio.sleep(0)
    gate.set()
    results = await asyncio.gather(*tasks)
    assert len({id(c) for _, c in results}) == 1
    assert len(built) == 1 and alice.exchanges == 1  # type: ignore[attr-defined]
    await reg.aclose()


async def test_users_get_distinct_keys_and_one_shared_http() -> None:
    reg, _ = registry()
    ka, ca = await reg.acquire(make_auth(ALICE))
    kb, cb = await reg.acquire(make_auth(BOB))
    assert ka != kb
    assert ca.http._http is cb.http._http
    assert {k for k, _ in reg.live()} == {ka, kb}
    await reg.aclose()


async def test_release_closes_detaches_and_reopens_fresh() -> None:
    reg, _ = registry()
    alice = make_auth(ALICE)
    key, conn = await reg.acquire(alice)
    assert alice._attached == [conn.client]
    await reg.release(alice)
    await reg.release(alice)  # no-op
    await reg.release(make_auth(BOB))  # unknown: no-op
    await reg.release(object())  # not a user auth: no-op
    assert conn.closed and alice._attached == []
    assert reg.lookup(key) is None and not reg.is_live(key, conn)
    assert reg.released(alice) and not reg.released(make_auth(BOB))
    with pytest.raises(RuntimeError, match="was released"):
        await reg.acquire(alice)  # release is final for this auth object
    again = make_auth(ALICE)  # the user signs in again: a new auth
    key2, conn2 = await reg.acquire(again)
    assert key2 != key and conn2 is not conn and reg.is_live(key2, conn2)
    await reg.aclose()
    assert not reg.is_live(key2, conn2)


async def test_release_before_first_use_still_refuses_the_auth() -> None:
    reg, built = registry()
    alice = make_auth(ALICE)
    await reg.release(alice)
    with pytest.raises(RuntimeError, match="was released"):
        await reg.acquire(alice)
    assert built == []
    await reg.aclose()


async def test_release_during_opening_closes_what_was_built() -> None:
    reg, built = registry()
    gate = asyncio.Event()
    alice = make_auth(ALICE, gate=gate)
    pending = asyncio.ensure_future(reg.acquire(alice))
    await asyncio.sleep(0)
    releasing = asyncio.ensure_future(reg.release(alice))
    await asyncio.sleep(0)
    gate.set()
    await releasing
    with pytest.raises(RuntimeError, match="released while the call was in flight"):
        await pending
    assert built[0].closed and alice._attached == []
    await reg.aclose()


async def test_failed_opening_is_forgotten() -> None:
    reg, _ = registry()
    alice = make_auth(ALICE)

    async def boom():
        raise RuntimeError("exchange failed")

    alice.aget_token = boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="exchange failed"):
        await reg.acquire(alice)
    assert reg.live() == [] and reg._slots == {}
    await reg.aclose()


async def test_aclose_closes_everything_then_http_and_rejects_new() -> None:
    reg, built = registry()
    alice, bob = make_auth(ALICE), make_auth(BOB)
    await reg.acquire(alice)
    await reg.acquire(bob)
    http = reg._http
    await reg.aclose()
    await reg.aclose()  # idempotent
    assert all(c.closed for c in built) and http.is_closed and reg.closed
    assert alice._attached == [] and bob._attached == []
    with pytest.raises(RuntimeError, match="closed"):
        await reg.acquire(alice)


async def test_close_failure_is_logged_and_still_detaches(caplog) -> None:
    async def bad_close(conn):
        raise RuntimeError("nope")

    reg = UserConnections(
        "TestAdapter",
        build=lambda k, a, t, b, h: Conn(a, t, h),
        close=bad_close,
        clients=lambda c: (c.client,),
    )
    alice = make_auth(ALICE)
    await reg.acquire(alice)
    await reg.release(alice)
    assert alice._attached == []
    assert "closing a user's connection failed" in caplog.text
    await reg.aclose()


def test_sync_acquire_release_close() -> None:
    reg, built = registry(sync_close=True)
    alice, bob = make_auth(ALICE), make_auth(BOB)
    key, conn = reg.acquire_sync(alice)
    assert conn.http is None  # sync connections own their HTTP sessions
    assert reg.acquire_sync(alice) == (key, conn)
    reg.release_sync(alice)
    assert conn.closed and alice._attached == []
    with pytest.raises(RuntimeError, match="was released"):
        reg.acquire_sync(alice)
    reg.acquire_sync(bob)
    reg.close_sync()
    reg.close_sync()
    assert all(c.closed for c in built) and reg.closed
    with pytest.raises(RuntimeError, match="closed"):
        reg.acquire_sync(alice)


# ── shared HTTP client ────────────────────────────────────────────────────


async def test_shared_http_keeps_no_cookies_and_tags_owner() -> None:
    seen: list[str | None] = []

    async def hook(request: httpx.Request) -> None:
        seen.append(owner_of_request(request))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"set-cookie": "sid=abc; Path=/"})

    reg = UserConnections(
        "TestAdapter",
        build=lambda k, a, t, b, h: Conn(a, t, h),
        close=lambda c: None,
        clients=lambda c: (c.client,),
        http_factory=lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            event_hooks={"request": [hook]},
            cookies=shared_http_client().cookies.jar,
        ),
    )
    _, ca = await reg.acquire(make_auth(ALICE))
    _, cb = await reg.acquire(make_auth(BOB))
    await ca.http.get("https://beacon.example.com/x")
    await cb.http.post("https://beacon.example.com/y")
    assert seen == [ALICE, BOB]
    # Every other send path is tagged too.
    seen.clear()
    await ca.http.put("https://beacon.example.com/z")
    await ca.http.request("DELETE", "https://beacon.example.com/z")
    async with cb.http.stream("GET", "https://beacon.example.com/s") as resp:
        await resp.aread()
    await ca.http.send(reg._http.build_request("GET", "https://beacon.example.com/b"))
    await cb.http.send(cb.http.build_request("GET", "https://beacon.example.com/b"))
    assert seen == [ALICE, ALICE, BOB, ALICE, BOB]
    assert len(reg._http.cookies.jar) == 0
    await ca.http.aclose()  # a user's view never closes the shared client
    assert not reg._http.is_closed
    await reg.aclose()


def test_owner_of_request_ignores_missing_or_bad_tags() -> None:
    assert owner_of_request(object()) is None
    assert owner_of_request(httpx.Request("GET", "https://x", extensions={"ace_owner_id": 1})) is None


async def test_owner_refuses_a_released_auth_without_a_token_exchange() -> None:
    reg, _ = registry()
    auth = make_auth(ALICE)
    await reg.release(auth)
    with pytest.raises(RuntimeError, match="was released"):
        await reg.owner(auth)
    with pytest.raises(RuntimeError, match="was released"):
        reg.owner_sync(auth)
    with pytest.raises(RuntimeError, match="was released"):
        reg.check_usable(auth)
    assert auth.exchanges == 0
    reg.check_usable(None)
    await reg.aclose()
    with pytest.raises(RuntimeError, match="is closed"):
        reg.check_usable(None)


async def test_build_gets_the_registry_key() -> None:
    reg, built = registry()
    key, conn = await reg.acquire(make_auth(ALICE))
    assert conn.key == key and reg.lookup(key) is conn


# ── AdapterConnections: the shared per-call step ─────────────────────────────


class _FakeClient:
    def __init__(self, **kw: Any) -> None:
        self.kw = kw
        self.closed = False


class _FakeAsyncClient(_FakeClient):
    async def close(self) -> None:
        self.closed = True


class _FakeSyncClient(_FakeClient):
    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_clients(monkeypatch):
    import agentic_context._connections as mod

    for name in ("AsyncIngestionClient", "AsyncRetrievalClient"):
        monkeypatch.setattr(mod, name, _FakeAsyncClient)
    for name in ("IngestionClient", "RetrievalClient"):
        monkeypatch.setattr(mod, name, _FakeSyncClient)


def conns(*, use_async: bool = True, **kw: Any):
    from agentic_context._connections import AdapterConnections

    closed: list[str] = []

    async def on_close(conn):
        closed.append(conn.key)

    def on_close_sync(conn):
        closed.append(conn.key)

    c = AdapterConnections(
        "TestAdapter",
        use_async=use_async,
        dataspace="default",
        on_close=on_close if use_async else on_close_sync,
        **kw,
    )
    return c, closed


async def test_every_call_needs_auth(fake_clients) -> None:
    c, _ = conns()
    with pytest.raises(ValueError, match="auth= is required"):
        await c.resolve("s", "cust", None)
    assert await c.read_connection(None) is None
    s, _ = conns(use_async=False)
    with pytest.raises(ValueError, match="auth= is required"):
        s.resolve_sync("s", "cust", None)
    assert s.read_connection_sync(None) is None
    await c.aclose()
    s.close_sync()


async def test_no_session_memory_every_call_resolves_on_its_own(fake_clients) -> None:
    """Who may use a session is Beacon's call: nothing is remembered or refused."""
    c, _ = conns()
    a, b, x = make_auth(ALICE), make_auth(BOB), make_ctx_auth("cust-1")
    sid, owner, conn_a = await c.resolve("s", None, a)
    assert (sid, owner) == ("s", ALICE)
    _, owner, conn_b = await c.resolve("s", None, b)
    assert owner == BOB and conn_b is not conn_a
    _, owner, conn_x = await c.resolve("s", None, x)
    assert owner == "cust-1" and conn_x not in (conn_a, conn_b)
    assert await c.read_connection(a) is conn_a
    assert (await c.resolve("s", ALICE, a))[1] == ALICE
    with pytest.raises(ValueError, match="doesn't match the signed-in user"):
        await c.resolve("s", BOB, a)
    await c.aclose()


async def test_user_connection_shares_http_and_takes_owner_type(fake_clients) -> None:
    c, _ = conns(owner_type="employee-override")
    a = make_auth(ALICE)
    _, _, conn = await c.resolve("sa", None, a)
    assert conn.owner_type == "employee-override"
    assert conn.ingest.kw["client"] is conn.retrieval.kw["client"] is not None
    assert a._attached == [conn.ingest, conn.retrieval]
    assert c.lookup(conn.key) is conn
    await c.release(a)
    assert c.lookup(conn.key) is None and conn.closed
    assert a._attached == [] and conn.ingest.closed
    with pytest.raises(RuntimeError, match="this UserContextAuth was released"):
        await c.resolve("sa", None, a)
    await c.aclose()


async def test_last_session_fallback(fake_clients) -> None:
    picks: list[Any] = []

    def last(owner):
        picks.append(owner)
        return f"{owner}-last"

    c, _ = conns(last_session=last)
    a, x = make_auth(ALICE), make_ctx_auth("cust")
    assert (await c.resolve(None, None, a))[0] == f"{ALICE}-last"
    assert (await c.resolve(None, "ignored", x))[0] == "cust-last"  # per owner
    assert (await c.resolve(None, None, x, last_session=False))[0] is None
    assert (await c.resolve("given", None, x))[0] == "given"
    assert picks == [ALICE, "cust"]
    await c.aclose()


async def test_aclose_runs_on_close_and_rejects_calls(fake_clients) -> None:
    c, closed = conns()
    _, _, user_conn = await c.resolve("sa", None, make_auth(ALICE))
    _, _, ctx_conn = await c.resolve("sb", None, make_ctx_auth("cust"))
    await c.aclose()
    await c.aclose()  # idempotent
    assert sorted(closed) == sorted([user_conn.key, ctx_conn.key])
    assert user_conn.ingest.closed and ctx_conn.retrieval.closed
    with pytest.raises(RuntimeError, match="is closed"):
        await c.resolve("s", None, make_ctx_auth("cust"))


async def test_overlapping_aclose_runs_once_and_waits_for_the_first(fake_clients) -> None:
    gate = asyncio.Event()
    steps: list[str] = []

    async def on_close(conn):
        steps.append("on_close")
        await gate.wait()

    from agentic_context._connections import AdapterConnections

    c = AdapterConnections("TestAdapter", use_async=True, dataspace="default", on_close=on_close)
    _, _, conn = await c.resolve("s", None, make_ctx_auth("cust"))

    async def prepare():
        steps.append("prepare")

    async def finish():
        steps.append(f"finish:clients_closed={conn.ingest.closed}")

    first = asyncio.ensure_future(c.aclose(prepare=prepare, finish=finish))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert c.closed and c.close_started
    with pytest.raises(RuntimeError, match="is closed"):
        await c.resolve("s", None, make_ctx_auth("cust"))
    second = asyncio.ensure_future(c.aclose(prepare=prepare, finish=finish))
    await asyncio.sleep(0)
    # The second call neither re-runs the steps nor finishes early.
    assert not second.done() and not conn.ingest.closed
    gate.set()
    await asyncio.gather(first, second)
    assert steps == ["prepare", "on_close", "finish:clients_closed=True"]


async def test_calls_still_run_during_prepare(fake_clients) -> None:
    c, _ = conns()
    seen: list[str] = []
    x = make_ctx_auth("cust")

    async def prepare():
        # e.g. posting buffered turns: the adapter is still open here.
        _, owner, _ = await c.resolve("s", None, x)
        seen.append(owner)

    await c.aclose(prepare=prepare)
    assert seen == ["cust"] and c.closed


async def test_a_failing_prepare_still_closes_everything(fake_clients) -> None:
    c, closed = conns()
    _, _, conn = await c.resolve("s", None, make_ctx_auth("cust"))

    def prepare():
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        await c.aclose(prepare=prepare)
    assert c.closed and closed == [conn.key] and conn.ingest.closed


def test_sync_adapter_resolves_users_and_async_adapter_refuses_sync_calls(fake_clients) -> None:
    c, closed = conns(use_async=False)
    a = make_auth(ALICE)
    _, owner, conn = c.resolve_sync("sa", None, a)
    assert owner == ALICE and isinstance(conn.ingest, _FakeSyncClient)
    assert "client" not in conn.ingest.kw
    assert c.read_connection_sync(a) is conn
    c.release_sync(a)
    assert conn.ingest.closed and closed == [conn.key]
    _, _, other = c.resolve_sync("sb", None, make_ctx_auth("cust"))
    c.close_sync()
    assert closed == [conn.key, other.key]

    ac, _ = conns()
    with pytest.raises(RuntimeError, match="awaited call"):
        ac.resolve_sync("sa", None, make_auth(ALICE))
    with pytest.raises(RuntimeError, match="awaited call"):
        ac.read_connection_sync(make_auth(ALICE))
    with pytest.raises(RuntimeError, match="use_async=False"):
        ac.release_sync(a)
    with pytest.raises(RuntimeError, match="use_async=False"):
        ac.close_sync()
    assert not ac.closed


def test_retrieval_false_builds_no_retrieval_client(fake_clients) -> None:
    c, _ = conns(use_async=False, retrieval=False)
    _, _, conn = c.resolve_sync("s", None, make_ctx_auth("cust"))
    assert conn.retrieval is None and conn.clients == (conn.ingest,)
    c.close_sync()
    assert conn.ingest.closed


async def test_a_failing_on_close_still_closes_the_clients(fake_clients, caplog) -> None:
    from agentic_context._connections import AdapterConnections

    async def boom(conn):
        raise RuntimeError("boom")

    c = AdapterConnections("TestAdapter", use_async=True, dataspace="d", on_close=boom)
    _, _, conn = await c.resolve("s", None, make_ctx_auth("cust"))
    await c.aclose()
    assert conn.ingest.closed and "closing a connection's sessions failed" in caplog.text


def test_lookup_knows_only_open_user_keys(fake_clients) -> None:
    c, _ = conns(use_async=False)
    x = make_ctx_auth("cust")
    _, _, conn = c.resolve_sync("s", None, x)
    assert c.lookup(conn.key) is conn
    assert c.lookup("default") is None and c.lookup("user-unknown") is None and c.lookup(None) is None
    c.release_sync(x)
    assert c.lookup(conn.key) is None


# ── ContextAuth / ApiKeyAuth per call (one end user, by xid) ─────────────────


async def test_xid_auth_owner_is_xid_and_owner_id_is_ignored() -> None:
    for auth in (make_ctx_auth("cust-1"), make_api_key_auth("cust-1")):
        assert await user_owner(auth, None, "A") == "cust-1"
        assert await user_owner(auth, "someone-else", "A") == "cust-1"
        assert user_owner_sync(auth, "", "A") == "cust-1"
        assert auth.exchanges == 0  # the owner is known up front


@pytest.mark.parametrize("make", [make_ctx_auth, make_api_key_auth], ids=["context", "api-key"])
async def test_xid_auth_gets_its_own_connection_until_released(fake_clients, make) -> None:
    c, closed = conns()
    one, two = make("cust-1"), make("cust-2")
    sid, owner, conn = await c.resolve("s1", "ignored", one)
    assert (sid, owner) == ("s1", "cust-1")
    assert conn.ingest.kw["api_key"] == "tok-cust-1" and conn.owner_type == "individual"
    # Shares the tagged HTTP client, tagged with the xid.
    assert conn.ingest.kw["client"]._owner_id == "cust-1"
    # One auth serves all of its owner's conversations on one connection.
    assert (await c.resolve("s2", None, one))[2] is conn
    _, owner2, conn2 = await c.resolve("s1", None, two)
    assert owner2 == "cust-2" and conn2 is not conn
    assert await c.read_connection(one) is conn
    assert one.exchanges == 1
    await c.release(one)
    assert conn.closed and closed == [conn.key] and not conn2.closed
    with pytest.raises(RuntimeError, match=f"this {type(one).__name__} was released"):
        await c.resolve("s3", None, one)
    await c.release(one)  # repeat: no-op
    await c.aclose()
    assert conn2.closed


def test_sync_adapter_xid_auth_release(fake_clients) -> None:
    c, closed = conns(use_async=False)
    x = make_ctx_auth("cust-1")
    sid, owner, conn = c.resolve_sync("s1", None, x)
    assert (sid, owner) == ("s1", "cust-1") and "client" not in conn.ingest.kw
    assert c.resolve_sync("s2", None, x)[2] is conn
    c.release_sync(x)
    assert conn.closed and closed == [conn.key] and x._attached == []
    with pytest.raises(RuntimeError, match="released"):
        c.resolve_sync("s2", None, x)
    c.close_sync()


def test_xid_auths_expose_aid_xid_and_detach() -> None:
    auth = make_ctx_auth("cust-1")
    assert (auth.aid, auth.xid) == ("agent-1", "cust-1")
    client = object()
    auth.attach(client)
    auth.detach(client)
    auth.detach(object())  # unknown: ignored
    assert auth._attached == []
    api = ApiKeyAuth("key", aid="agent-1", xid="cust-2")
    assert (api.aid, api.xid) == ("agent-1", "cust-2")
    api.attach(client)  # before the bundle resolves: buffered
    api.detach(client)
    assert api._pending_attached == []


def test_check_session_owner() -> None:
    from agentic_context._connections import check_session_owner

    check_session_owner("s", None, "alice", "A")
    check_session_owner("s", "alice", "alice", "A")
    with pytest.raises(ValueError, match="session 's' belongs to another owner"):
        check_session_owner("s", "alice", "bob", "A")
