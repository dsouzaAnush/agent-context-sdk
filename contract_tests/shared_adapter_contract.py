# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Shared contract: ONE adapter instance serves MANY users.

Each adapter's test suite subclasses :class:`SharedAdapterContract` and
supplies a ``shared_harness`` fixture implementing :class:`SharedHarness`.
The inherited tests then drive that adapter's real public API for
:data:`N_USERS` end users, once with service-account ``ContextAuth``s
(one per ``xid``) and once with signed-in ``UserContextAuth``s.

Both auths run core's REAL token exchange: only the JWT signature and the
HTTP endpoints (Salesforce login, a360, Beacon) are mocked. The contract
proves, for each auth kind:

- the SDK never constructs a second adapter: ``__init__`` runs once;
- the adapter opens exactly one connection per auth object, and every
  connection rides one shared HTTP pool;
- tokens are minted once per user, not per call: ``ContextAuth``s that share
  service-account credentials share one leg-1 login and run one leg-2
  exchange each; ``UserContextAuth``s run one refresh + one exchange each;
- every Beacon request carries the token and ``conversationOwnerId`` of the
  user whose call made it;
- ``release(auth)`` closes only that user's connection: the rest keep
  working on the same pool, and a released auth sends nothing (no Beacon
  call, no token exchange).

This directory is test-only: it is on each suite's ``pythonpath`` and is
never packaged.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
from typing import Any, Protocol

import httpx
import pytest
import respx

from agentic_context import ContextAuth
from agentic_context.auth import UserContextAuth

N_USERS = 50
AGENT_ID = "bot"
LOGIN = "login.salesforce.com"  # ContextAuth / UserContextAuth only accept *.salesforce.com
CORE = "https://org.my.salesforce.com"
TSE = "tse.c360a.salesforce.com"
LEG1_URL = f"https://{LOGIN}/services/oauth2/token"
LEG2_URL = f"{CORE}/services/a360/token"
_SA_CREDS = {
    "private_key": "-----BEGIN PRIVATE KEY-----\nMIIfake\n-----END PRIVATE KEY-----",
    "consumer_key": "3MVG.shared",
    "subject": "svc@org.com",
    "login_url": LOGIN,
}


class SharedHarness(Protocol):
    """What an adapter's ``shared_harness`` fixture must provide.

    ``adapter_cls`` is the adapter class (its ``__init__`` is counted).
    ``make_adapter`` builds one credential-free adapter; ``open`` / ``close``
    bracket its lifetime (``async with`` for adapters that need it).
    ``turn`` runs one user turn on ``session_id`` with ``auth`` through the
    adapter's public API, and must post at least one ``/entries`` batch.
    ``live`` returns ``adapter``'s open ``(key, connection)`` pairs and
    ``shared_http`` its one shared HTTP client.
    """

    adapter_cls: type

    def make_adapter(self) -> Any: ...

    async def open(self, adapter: Any) -> None: ...

    async def close(self, adapter: Any) -> None: ...

    async def turn(self, adapter: Any, session_id: str, auth: Any) -> None: ...

    def live(self, adapter: Any) -> list[tuple[str, Any]]: ...

    def shared_http(self, adapter: Any) -> Any: ...


# ── Mocked Salesforce + Beacon ───────────────────────────────────────────


def _user_id(i: int) -> str:
    return f"005{i:015d}"  # 18-char 005… id, as Salesforce returns


def _xid(i: int) -> str:
    return f"cust-{i:03d}"


def _form(request: httpx.Request) -> dict[str, str]:
    return dict(httpx.QueryParams(request.content.decode()))


def _leg1(request: httpx.Request) -> httpx.Response:
    form = _form(request)
    if form["grant_type"] == "refresh_token":  # UserContextAuth: one per user
        user = form["refresh_token"].removeprefix("rt-")
        return httpx.Response(200, json={
            "access_token": f"core-{user}", "instance_url": CORE,
            "id": f"https://{LOGIN}/id/00D000000000001AAA/{user}",
        })
    return httpx.Response(200, json={"access_token": "core-svc", "instance_url": CORE})


def _leg2(request: httpx.Request) -> httpx.Response:
    form = _form(request)
    assert form["aid"] == AGENT_ID
    owner = form.get("xid") or form["subject_token"].removeprefix("core-")
    return httpx.Response(200, json={
        "access_token": f"cdp-{owner}", "instance_url": f"https://{TSE}", "expires_in": 3600,
    })


def _owner_of(request: httpx.Request) -> str:
    return request.headers.get("authorization", "").removeprefix("Bearer cdp-")


async def _settle(timeout: float = 10.0) -> None:
    """Wait for background deliveries (async managers post off the caller)."""
    me = asyncio.current_task()
    for _ in range(5):  # a finished delivery can schedule the next one
        pending = [t for t in asyncio.all_tasks() if t is not me and not t.done()]
        if not pending:
            return
        await asyncio.wait(pending, timeout=timeout / 5)


def _make_auths(kind: str) -> list[tuple[str, Any]]:
    if kind == "context_auth":
        return [
            (_xid(i), ContextAuth(**_SA_CREDS, aid=AGENT_ID, xid=_xid(i)))
            for i in range(N_USERS)
        ]
    return [
        (_user_id(i), UserContextAuth(
            refresh_token=f"rt-{_user_id(i)}", consumer_key="ck", login_url=LOGIN,
            aid=AGENT_ID,
        ))
        for i in range(N_USERS)
    ]


class SharedAdapterContract:
    """Inherit and provide a ``shared_harness`` fixture."""

    @pytest.fixture
    def salesforce(self, monkeypatch):
        monkeypatch.setattr("agentic_context.auth._sign_jwt", lambda claims, key: "signed.jwt")
        with respx.mock(assert_all_called=False) as router:
            leg1 = router.post(LEG1_URL).mock(side_effect=_leg1)
            leg2 = router.post(LEG2_URL).mock(side_effect=_leg2)
            router.route(host=TSE).mock(
                return_value=httpx.Response(200, json={"userContext": []}))
            yield router, leg1, leg2

    @pytest.fixture
    def init_count(self, shared_harness, monkeypatch) -> list[int]:
        """Counts every construction of the adapter class."""
        cls = shared_harness.adapter_cls
        original = cls.__init__
        count = [0]

        def counting(self, *a, **kw):
            count[0] += 1
            original(self, *a, **kw)

        monkeypatch.setattr(cls, "__init__", counting)
        return count

    @pytest.mark.parametrize("kind", ["context_auth", "user_context_auth"])
    async def test_one_adapter_serves_many_users(
        self, kind, shared_harness, salesforce, init_count,
    ) -> None:
        h = shared_harness
        router, leg1, leg2 = salesforce
        users = _make_auths(kind)

        adapter = h.make_adapter()
        await h.open(adapter)
        try:
            # Round 1: every user's first turn, concurrently.
            await asyncio.gather(*(h.turn(adapter, f"ses-{o}", a) for o, a in users))
            # Round 2: a second turn each — reuses the connection and token.
            for owner, auth in users:
                await h.turn(adapter, f"ses-{owner}", auth)
            await _settle()

            # One adapter, one connection per user, one shared HTTP pool.
            assert init_count[0] == 1
            live = h.live(adapter)
            assert len(live) == N_USERS
            assert len({key for key, _ in live}) == N_USERS  # distinct per user
            assert len({id(conn) for _, conn in live}) == N_USERS
            http = h.shared_http(adapter)
            assert http is not None
            clients = [c for _, conn in live for c in (conn.ingest, conn.retrieval)]
            assert {id(c._client._http) for c in clients} == {id(http)}

            # Tokens minted once per user, not per call.
            if kind == "context_auth":
                assert leg1.call_count == 1  # shared service-account login
            else:
                assert leg1.call_count == N_USERS  # each user's own refresh token
            assert leg2.call_count == N_USERS

            # Every Beacon call carries its own user's token and owner.
            beacon = [c.request for c in router.calls if c.request.url.host == TSE]
            entries: dict[str, int] = {}
            for req in beacon:
                owner = _owner_of(req)
                assert owner in dict(users), req.url
                if not req.url.path.endswith("/runtime-context-packs"):  # per agent, not session
                    assert f"ses-{owner}" in str(req.url) or f"ses-{owner}" in req.content.decode()
                body = json.loads(req.content) if req.content else {}
                for key in ("conversationOwnerId", "ownerId", "owner_id"):
                    if key in body:
                        assert body[key] == owner, (req.url, key)
                if req.url.path.endswith("/entries"):
                    entries[owner] = entries.get(owner, 0) + 1
            assert set(entries) == set(dict(users))  # every user posted

            # Release half: only theirs close; the rest keep the same pool.
            gone, kept = users[::2], users[1::2]
            await _settle()
            before_release = len(router.calls)
            for _, auth in gone:
                await adapter.release(auth)
            assert len(router.calls) == before_release  # release is local only
            kept_live = h.live(adapter)
            assert len(kept_live) == len(kept)
            assert {id(c) for _, c in kept_live} <= {id(c) for _, c in live}  # same conns
            assert h.shared_http(adapter) is http

            before = len(router.calls)
            exchanges = (leg1.call_count, leg2.call_count)
            for owner, auth in gone[:3]:
                with contextlib.suppress(RuntimeError):  # refused outright — also fine
                    await h.turn(adapter, f"ses-{owner}", auth)
            await _settle()
            assert len(router.calls) == before  # a released auth sends nothing
            assert (leg1.call_count, leg2.call_count) == exchanges

            owner, auth = kept[0]
            await h.turn(adapter, f"ses-{owner}", auth)  # the others still work
            await _settle()
            assert len(router.calls) > before
            assert all(_owner_of(c.request) == owner for c in router.calls[before:])
        finally:
            await h.close(adapter)
        assert h.live(adapter) == []
        assert init_count[0] == 1
