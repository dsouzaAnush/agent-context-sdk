# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Per-call connections inside one adapter.

Internal (not exported, not semver-committed).

One adapter instance serves every user, and it holds no credentials: every
Beacon call passes its own ``auth=``, and the adapter sends that call through
that auth's own connection. The call's owner comes from the auth:

- a signed-in user's ``UserContextAuth``: ``auth.user_id`` (an ``owner_id=``
  passed alongside must equal it);
- a ``ContextAuth`` / ``ApiKeyAuth`` acting for one end user: ``auth.xid``
  (an ``owner_id=`` passed alongside is ignored).

:class:`UserConnections` keeps those connections (the adapter's own small
client objects holding that auth's token), keyed by the auth object. The async
ones all send through one shared ``httpx.AsyncClient``, so connections and TLS
sessions are reused across users; each request is tagged with its owner for
observers (:func:`owner_of_request`).

The app owns each auth's lifetime. :class:`UserConnections` remembers released
auths: once ``release(auth)`` ran, that auth object is done for the adapter
(hooks and tools built with it included); the user's next visit brings a new
auth object.

One session serves one owner: each adapter binds a ``session_id`` to the
owner of its first call and refuses another owner on it
(:func:`check_session_owner`); ``end_session`` frees the id. Every call also
carries its owner's token, and the backend checks it.

Neither class is thread-safe: use an adapter from its event-loop thread (or,
for a sync adapter, one thread at a time).
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import uuid
import weakref
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from http.cookiejar import CookieJar
from typing import Any, Generic, TypeVar

import httpx

from .auth import ApiKeyAuth, ContextAuth, UserContextAuth
from .client import IngestionClient
from .client_async import AsyncIngestionClient
from .retrieval import AsyncRetrievalClient, RetrievalClient

logger = logging.getLogger(__name__)

C = TypeVar("C")

# ── Per-call auth ────────────────────────────────────────────────────────────


# A per-call auth= is one of these (see user_auth).
PerCallAuth = UserContextAuth | ContextAuth | ApiKeyAuth


def is_per_call_auth(auth: Any) -> bool:
    """True for an auth type a call may pass as ``auth=``."""
    return isinstance(auth, (UserContextAuth, ContextAuth, ApiKeyAuth))


def user_auth(auth: Any, adapter: str) -> PerCallAuth | None:
    """Validate a per-call ``auth=``: ``None`` or a :data:`PerCallAuth`."""
    if auth is None or is_per_call_auth(auth):
        return auth
    raise ValueError(
        f"{adapter}: auth= takes a UserContextAuth (a signed-in user), or a "
        f"ContextAuth / ApiKeyAuth for one end user, got {type(auth).__name__}."
    )


def require_auth(auth: Any, adapter: str) -> PerCallAuth:
    """:func:`user_auth`, but ``auth=`` is required (``ValueError`` when missing)."""
    checked = user_auth(auth, adapter)
    if checked is None:
        raise ValueError(
            f"{adapter}: auth= is required: pass the signed-in user's "
            "UserContextAuth, or a ContextAuth / ApiKeyAuth with the end "
            "user's xid=, on this call."
        )
    return checked


def known_owner(auth: PerCallAuth) -> str | None:
    """A per-call auth's owner without any network call.

    ``xid`` for a ``ContextAuth`` / ``ApiKeyAuth``; ``UserContextAuth.user_id``
    (``None`` until its first token exchange).
    """
    if isinstance(auth, UserContextAuth):
        return auth.user_id or None
    return auth.xid


async def user_owner(auth: PerCallAuth, owner_id: str | None, adapter: str) -> str:
    """The owner for a call made with ``auth``.

    A ``ContextAuth`` / ``ApiKeyAuth``: its ``xid`` (no network); ``owner_id``
    is ignored. A ``UserContextAuth``: the signed-in user; runs the token
    exchange if needed (cached afterwards), since that is what resolves
    ``auth.user_id``, and a per-call ``owner_id`` must equal it
    (:func:`check_owner_id`).
    """
    if not isinstance(auth, UserContextAuth):
        return owner_of(auth, adapter)
    await auth.aget_token()
    owner = owner_of(auth, adapter)
    check_owner_id(owner_id, owner, adapter)
    return owner


def user_owner_sync(auth: PerCallAuth, owner_id: str | None, adapter: str) -> str:
    """Synchronous :func:`user_owner`: the first call blocks on the token exchange."""
    if not isinstance(auth, UserContextAuth):
        return owner_of(auth, adapter)
    auth.get_token()
    owner = owner_of(auth, adapter)
    check_owner_id(owner_id, owner, adapter)
    return owner


def owner_of(auth: PerCallAuth, adapter: str) -> str:
    """:func:`known_owner`, or ``ValueError`` while a user's is still unknown."""
    owner = known_owner(auth)
    if not owner:
        raise ValueError(f"{adapter}: the token exchange returned no user id")
    return owner


def check_owner_id(owner_id: str | None, user_id: str, adapter: str) -> None:
    """A call with a ``UserContextAuth`` posts as the signed-in user.

    ``owner_id=`` may be omitted or repeat the user's id; anything else
    (including ``""``) raises ``ValueError``. Ids are compared exactly.
    """
    if owner_id is not None and owner_id != user_id:
        raise ValueError(
            f"{adapter}: owner_id= doesn't match the signed-in user: with a "
            "UserContextAuth the owner is auth.user_id; drop owner_id= or pass that exact id"
        )


def check_session_owner(
    session_id: str, bound_owner: str | None, owner: str, adapter: str
) -> None:
    """One session belongs to one owner.

    ``bound_owner`` is the owner the adapter already recorded for
    ``session_id`` (``None`` if the session is new). A different owner raises
    ``ValueError``; the same owner with a new auth object (re-sign-in) is fine.
    """
    if bound_owner is not None and bound_owner != owner:
        raise ValueError(
            f"{adapter}: session {session_id!r} belongs to another owner: "
            "one session serves one owner; use a new session_id for this user"
        )


def check_live(conn: Connection, adapter: str) -> None:
    """Raise ``RuntimeError`` if ``conn`` was released or closed.

    Guards building a session manager on a connection whose ``on_close``
    already started, which would leave that manager unclosed.
    """
    if conn.closed:
        raise RuntimeError(f"{adapter}: this connection was released or the adapter closed")


# ── Shared HTTP client ───────────────────────────────────────────────────────


class _NoCookies(CookieJar):
    """A cookie jar that never stores a cookie."""

    def extract_cookies(self, response: Any, request: Any) -> None:
        return None

    def set_cookie(self, cookie: Any) -> None:
        return None


def shared_http_client(event_hooks: dict[str, list[Any]] | None = None) -> httpx.AsyncClient:
    """The HTTP client every user's connection in one adapter sends through.

    It keeps no cookies: with one client for every user, a cookie Beacon set
    on one user's response would otherwise go out on the next user's requests.
    Auth is a per-request ``Authorization`` header, so nothing needs them.
    """
    return httpx.AsyncClient(timeout=10.0, event_hooks=event_hooks, cookies=_NoCookies())


# Request extension naming the user a request was sent for. Event hooks on the
# shared client read it (``owner_of_request``) to tell users apart.
OWNER_EXTENSION = "ace_owner_id"


def owner_of_request(request: Any) -> str | None:
    """The owner a per-user connection's request was sent for, or ``None``."""
    extensions = getattr(request, "extensions", None) or {}
    owner = extensions.get(OWNER_EXTENSION)
    return owner if isinstance(owner, str) else None


class _OwnerTaggedHttp:
    """One user's view of the shared HTTP client.

    Sends through the shared client (same connection pool) and tags every
    request with the user's owner id, so the shared client's event hooks know
    whose request it is. Closing is :class:`UserConnections`' job, so
    ``aclose`` does nothing.
    """

    def __init__(self, http: Any, owner_id: str) -> None:
        self._http = http
        self._owner_id = owner_id

    def _tag(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        kwargs["extensions"] = {**(kwargs.get("extensions") or {}), OWNER_EXTENSION: self._owner_id}
        return kwargs

    # Every way to send a request goes through the tagging below: the verbs
    # through ``request``, ``stream`` / ``build_request`` tag their kwargs, and
    # ``send`` tags the already-built request. Anything else falls through
    # ``__getattr__`` and sends nothing.

    async def request(self, method: str, url: Any, **kwargs: Any) -> Any:
        return await self._http.request(method, url, **self._tag(kwargs))

    async def get(self, url: Any, **kwargs: Any) -> Any:
        return await self.request("GET", url, **kwargs)

    async def head(self, url: Any, **kwargs: Any) -> Any:
        return await self.request("HEAD", url, **kwargs)

    async def options(self, url: Any, **kwargs: Any) -> Any:
        return await self.request("OPTIONS", url, **kwargs)

    async def post(self, url: Any, **kwargs: Any) -> Any:
        return await self.request("POST", url, **kwargs)

    async def put(self, url: Any, **kwargs: Any) -> Any:
        return await self.request("PUT", url, **kwargs)

    async def patch(self, url: Any, **kwargs: Any) -> Any:
        return await self.request("PATCH", url, **kwargs)

    async def delete(self, url: Any, **kwargs: Any) -> Any:
        return await self.request("DELETE", url, **kwargs)

    def stream(self, method: str, url: Any, **kwargs: Any) -> Any:
        return self._http.stream(method, url, **self._tag(kwargs))

    def build_request(self, method: str, url: Any, **kwargs: Any) -> Any:
        return self._http.build_request(method, url, **self._tag(kwargs))

    async def send(self, request: Any, **kwargs: Any) -> Any:
        request.extensions = {**(request.extensions or {}), OWNER_EXTENSION: self._owner_id}
        return await self._http.send(request, **kwargs)

    async def aclose(self) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._http, name)


# ── Per-user connections ─────────────────────────────────────────────────────


@dataclass(eq=False)
class _Slot(Generic[C]):
    auth: Any  # PerCallAuth
    key: str
    conn: C | None = None
    opening: asyncio.Future[C] | None = None


class UserConnections(Generic[C]):
    """One adapter's per-call connections, keyed by the per-call auth object.

    Args:
        name: The adapter class name, for error messages.
        build: ``build(key, auth, token, base_url, http)`` builds one user's
            connection (its clients, ``auth.attach()``-ed). Runs after the
            token exchange. ``key`` is the connection's registry key (what
            :meth:`lookup` / :meth:`is_live` take). ``http`` is the user's
            tagged view of the shared HTTP client for async connections,
            ``None`` for sync ones (which own their HTTP sessions).
        close: Closes one connection; may be async (``release`` / ``aclose``)
            or sync (``release_sync`` / ``close_sync``). The adapter's close
            also ends what it built on the connection (session managers).
        clients: The clients ``build`` attached to the auth; detached once
            the connection is closed.
        http_factory: Builds the shared ``httpx.AsyncClient``.
    """

    def __init__(
        self,
        name: str,
        *,
        build: Callable[[str, Any, str, str, Any], C],
        close: Callable[[C], Awaitable[None] | None],
        clients: Callable[[C], Iterable[Any]],
        http_factory: Callable[[], Any] = shared_http_client,
    ) -> None:
        self.name = name
        self._build = build
        self._close = close
        self._clients = clients
        self._http_factory = http_factory
        self._slots: dict[int, _Slot[C]] = {}
        self._by_key: dict[str, _Slot[C]] = {}
        self._http: Any = None
        self._closed = False
        # release() calls still closing a connection: aclose() waits for them
        # before closing the HTTP client they drain through.
        self._closing: set[asyncio.Future[None]] = set()
        # Auths passed to release(): never reopened (see _check_usable).
        self._released: weakref.WeakSet[Any] = weakref.WeakSet()

    # ── Lookup ────────────────────────────────────────────────────────────

    async def acquire(self, auth: PerCallAuth) -> tuple[str, C]:
        """``(key, connection)`` for ``auth``, opening it on first use.

        Concurrent first calls share one opening. Raises ``RuntimeError`` once
        closed, for an auth already released, or when ``auth`` is released
        while this call waits.
        """
        self._check_usable(auth)
        slot = self._slot(auth)
        if slot is not None and slot.conn is not None:
            return slot.key, slot.conn
        if slot is None:
            slot = _Slot(auth, f"user-{uuid.uuid4().hex}")
            self._register(slot)
        if slot.opening is None:
            slot.opening = asyncio.ensure_future(self._open(slot))
        conn = await asyncio.shield(slot.opening)
        if self._closed or self._slot(auth) is not slot:
            raise RuntimeError(f"{self.name}: this user was released while the call was in flight")
        return slot.key, conn

    async def owner(self, auth: PerCallAuth, owner_id: str | None = None) -> str:
        """The owner for a call made with ``auth`` (see :func:`user_owner`).

        Refuses a released auth (``RuntimeError``) before any token exchange.
        """
        self._check_usable(auth)
        return await user_owner(auth, owner_id, self.name)

    def owner_sync(self, auth: PerCallAuth, owner_id: str | None = None) -> str:
        """Synchronous :meth:`owner`: the first call blocks on the token exchange."""
        self._check_usable(auth)
        return user_owner_sync(auth, owner_id, self.name)

    def check_usable(self, auth: Any) -> None:
        """Raise ``RuntimeError`` if closed or ``auth`` was released; no network."""
        self._check_usable(auth)

    def acquire_sync(self, auth: PerCallAuth) -> tuple[str, C]:
        """Synchronous :meth:`acquire`: the first call blocks on the token exchange."""
        self._check_usable(auth)
        slot = self._slot(auth)
        if slot is not None and slot.conn is not None:
            return slot.key, slot.conn
        if slot is not None:
            raise RuntimeError(f"{self.name}: this user's connection is opening on another call")
        token, base_url = auth.get_token()
        slot = _Slot(auth, f"user-{uuid.uuid4().hex}")
        slot.conn = self._build(slot.key, auth, token, base_url, None)
        self._register(slot)
        return slot.key, slot.conn

    def lookup(self, key: str | None) -> C | None:
        """The open connection behind ``key``, or ``None`` (unknown, released)."""
        slot = self._by_key.get(key) if key is not None else None
        return slot.conn if slot is not None else None

    def live(self) -> list[tuple[str, C]]:
        """``(key, connection)`` for every open connection."""
        return [(s.key, s.conn) for s in self._slots.values() if s.conn is not None]

    def is_live(self, key: str | None, conn: Any) -> bool:
        """True while ``conn`` is still the open connection behind ``key``."""
        return not self._closed and conn is not None and self.lookup(key) is conn

    def released(self, auth: Any) -> bool:
        """True once ``auth`` was passed to :meth:`release` / :meth:`release_sync`."""
        return is_per_call_auth(auth) and auth in self._released

    @property
    def closed(self) -> bool:
        return self._closed

    # ── Lifecycle ─────────────────────────────────────────────────────────

    async def release(self, auth: Any) -> None:
        """Close ``auth``'s connection; ``auth`` can't be used again here.

        Repeat calls are no-ops, as are non-per-call auths. An auth released
        before it ever opened a connection is still refused afterwards.
        """
        self._mark_released(auth)
        slot = self._unregister(auth)
        if slot is None:
            return
        closing = asyncio.ensure_future(self._finish(slot))
        self._closing.add(closing)
        closing.add_done_callback(self._closing.discard)
        # Shielded: a cancelled release() still finishes closing, and aclose() waits for it.
        await asyncio.shield(closing)

    def release_sync(self, auth: Any) -> None:
        """Synchronous :meth:`release`, for sync connections."""
        self._mark_released(auth)
        slot = self._unregister(auth)
        if slot is not None and slot.conn is not None:
            self._close_sync(slot.auth, slot.conn)

    async def aclose(self) -> None:
        """Close every connection, then the shared HTTP client. Idempotent."""
        if self._closed:
            return
        self._closed = True
        slots = list(self._slots.values())
        self._slots.clear()
        self._by_key.clear()
        await asyncio.gather(*(self._finish(s) for s in slots))
        if self._closing:
            await asyncio.wait(list(self._closing))
        # Last: every connection has drained its deliveries through it.
        if self._http is not None:
            http, self._http = self._http, None
            try:
                await http.aclose()
            except Exception:
                logger.exception("[%s] closing the shared HTTP client failed", self.name)

    def close_sync(self) -> None:
        """Synchronous :meth:`aclose`, for sync connections. Idempotent."""
        if self._closed:
            return
        self._closed = True
        slots = list(self._slots.values())
        self._slots.clear()
        self._by_key.clear()
        for slot in slots:
            if slot.conn is not None:
                self._close_sync(slot.auth, slot.conn)

    # ── Internal ──────────────────────────────────────────────────────────

    def _slot(self, auth: Any) -> _Slot[C] | None:
        slot = self._slots.get(id(auth))
        # The slot holds a strong reference, so id() can't be reused while it
        # exists; the identity check is belt and braces.
        return slot if slot is not None and slot.auth is auth else None

    def _register(self, slot: _Slot[C]) -> None:
        self._slots[id(slot.auth)] = slot
        self._by_key[slot.key] = slot

    def _unregister(self, auth: Any) -> _Slot[C] | None:
        if not is_per_call_auth(auth):
            return None
        slot = self._slot(auth)
        if slot is None:
            return None
        del self._slots[id(auth)]
        self._by_key.pop(slot.key, None)
        return slot

    def _shared_http(self, owner_id: str) -> Any:
        if self._http is None:
            self._http = self._http_factory()
        return _OwnerTaggedHttp(self._http, owner_id)

    async def _open(self, slot: _Slot[C]) -> C:
        try:
            token, base_url = await slot.auth.aget_token()
            self._check_open()
            conn = self._build(slot.key, slot.auth, token, base_url, self._shared_http(owner_of(slot.auth, self.name)))
        except BaseException:
            slot.opening = None
            if self._slot(slot.auth) is slot:
                self._unregister(slot.auth)
            raise
        slot.opening = None
        if self._closed or self._slot(slot.auth) is not slot:
            # Released (or the adapter closed) while the token exchange ran.
            await self._close_async(slot.auth, conn)
            return conn
        slot.conn = conn
        return conn

    async def _finish(self, slot: _Slot[C]) -> None:
        opening = slot.opening
        if opening is not None:
            # _open sees the slot gone and closes what it built.
            await asyncio.wait([opening])
            return
        if slot.conn is not None:
            await self._close_async(slot.auth, slot.conn)

    async def _close_async(self, auth: Any, conn: C) -> None:
        try:
            result = self._close(conn)
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.exception("[%s] closing a user's connection failed", self.name)
        finally:
            self._detach(auth, conn)

    def _close_sync(self, auth: Any, conn: C) -> None:
        try:
            result = self._close(conn)
            if inspect.isawaitable(result):
                if inspect.iscoroutine(result):
                    result.close()  # never awaited: don't leave it dangling
                raise TypeError(f"{self.name}: a sync connection's close returned an awaitable")
        except Exception:
            logger.exception("[%s] closing a user's connection failed", self.name)
        finally:
            self._detach(auth, conn)

    def _detach(self, auth: Any, conn: C) -> None:
        for client in self._clients(conn):
            if client is not None:
                auth.detach(client)

    def _mark_released(self, auth: Any) -> None:
        if is_per_call_auth(auth):
            self._released.add(auth)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError(f"{self.name} is closed")

    def _check_usable(self, auth: Any) -> None:
        self._check_open()
        if is_per_call_auth(auth) and auth in self._released:
            kind = type(auth).__name__
            raise RuntimeError(
                f"{self.name}: this {kind} was released; the user's next "
                f"visit needs a new {kind}"
            )


async def _maybe_await(result: Any) -> None:
    if inspect.isawaitable(result):
        await result


# ── Connections ──────────────────────────────────────────────────────────────


@dataclass(eq=False)
class Connection:
    """The clients one per-call auth's connection sends through.

    ``key`` is its registry key (``user-<uuid>``). ``retrieval`` is ``None``
    for an adapter that never reads. ``owned_http`` lists httpx clients built
    for this connection alone (closed with it); a connection that sends
    through the shared client owns none.
    ``closed`` turns True once the adapter's ``on_close`` ran for it (release
    or close), just before its clients close. An ``on_close`` sets it itself
    as soon as no new session manager may be built on the connection (before
    closing the existing ones), so a concurrent call can't add one it misses.
    """

    ingest: Any
    retrieval: Any
    owner_type: str
    key: str
    owned_http: list[Any] = field(default_factory=list)
    closed: bool = False

    @property
    def clients(self) -> tuple[Any, ...]:
        return tuple(c for c in (self.ingest, self.retrieval) if c is not None)


def open_connection(
    auth: Any,
    token: str,
    base_url: str,
    *,
    dataspace: str,
    use_async: bool,
    owner_type: str,
    key: str,
    http: Any = None,
    owned_http: Iterable[Any] = (),
    retrieval: bool = True,
) -> Connection:
    """Build one connection's clients and ``auth.attach()`` them.

    Async clients send through ``http`` when given (a user's tagged view of
    the shared client); sync clients and ``http=None`` own their HTTP sessions.
    ``retrieval=False`` skips the retrieval client.
    """
    common: dict[str, Any] = {
        "base_url": base_url, "api_key": token, "dataspace": dataspace, "auth": auth,
    }
    if use_async:
        ingest: Any = AsyncIngestionClient(client=http, **common)
        reader: Any = AsyncRetrievalClient(client=http, **common) if retrieval else None
    else:
        ingest = IngestionClient(**common)
        reader = RetrievalClient(**common) if retrieval else None
    conn = Connection(ingest, reader, owner_type, key, list(owned_http))
    if auth is not None:
        for client in conn.clients:
            auth.attach(client)
    return conn


async def close_connection(conn: Connection, name: str) -> None:
    """Close a connection's clients, then the httpx clients it owns. Never raises."""
    for client in (conn.retrieval, conn.ingest):
        if client is None:
            continue
        try:
            await _maybe_await(client.close())
        except Exception:
            logger.exception("[%s] closing a client failed; continuing", name)
    owned, conn.owned_http = conn.owned_http, []
    for http in owned:
        try:
            await http.aclose()
        except Exception:
            logger.exception("[%s] closing an HTTP client failed; continuing", name)


def close_connection_sync(conn: Connection, name: str) -> None:
    """Synchronous :func:`close_connection`, for sync clients (which own no httpx clients)."""
    for client in (conn.retrieval, conn.ingest):
        if client is None:
            continue
        try:
            client.close()
        except Exception:
            logger.exception("[%s] closing a client failed; continuing", name)


class AdapterConnections:
    """Everything an adapter needs to route a call, in one place.

    Holds the per-call auths' connections (:class:`UserConnections`, as
    ``users``). One per-call step for every adapter, :meth:`resolve`:

    - No ``auth=``: ``ValueError``; the adapter holds no credentials.
    - A ``UserContextAuth``: that user's connection (opened on first use);
      owner = ``auth.user_id``; an ``owner_id=`` must equal it.
    - A ``ContextAuth`` / ``ApiKeyAuth``: its own connection, the same way;
      owner = ``auth.xid``; an ``owner_id=`` is ignored.

    A connection stays open until the app calls :meth:`release` with its
    auth (or the adapter closes). Nothing about a session is remembered: the
    backend decides who may use it.

    Args:
        name: The adapter class name, for error messages.
        use_async: Async clients (and awaited user connections) or sync ones.
        dataspace: Passed to every client.
        owner_type: An explicit ``owner_type=`` override; otherwise each
            auth's ``default_owner_type``.
        on_close: ``on_close(conn)`` ends what the adapter built on a
            connection (its session managers, buffered turns) before the
            clients close; may be async. Runs on release and on close.
        last_session: ``last_session(owner)`` picks the session a
            ``session_id=None`` call falls back to (``owner`` is the call's
            resolved owner, so one owner never lands in another's session).
            Unset: no fallback.
        retrieval: ``False`` for an adapter that never reads.
        http_factory: Builds the shared ``httpx.AsyncClient``.
    """

    def __init__(
        self,
        name: str,
        *,
        use_async: bool,
        dataspace: str,
        owner_type: str | None = None,
        on_close: Callable[[Connection], Awaitable[None] | None] | None = None,
        last_session: Callable[[str], str | None] | None = None,
        retrieval: bool = True,
        http_factory: Callable[[], Any] = shared_http_client,
    ) -> None:
        self.name = name
        self.use_async = use_async
        self.dataspace = dataspace
        self.owner_type_override = owner_type
        self._on_close = on_close
        self._last_session = last_session
        # aclose() runs once (_close_task; overlapping calls await it), and
        # calls are refused from the end of its ``prepare`` step (_closing).
        self._closing = False
        self._close_task: asyncio.Future[None] | None = None
        self._retrieval = retrieval
        self.users: UserConnections[Connection] = UserConnections(
            name,
            build=self._build_user,
            close=self._close_user if use_async else self._close_user_sync,
            clients=lambda conn: conn.clients,
            http_factory=http_factory,
        )

    # ── Per call ──────────────────────────────────────────────────────────

    def check_open(self) -> None:
        if self.closed:
            raise RuntimeError(f"{self.name} is closed")

    @property
    def closed(self) -> bool:
        """True once :meth:`aclose` is past ``prepare`` (or after :meth:`close_sync`)."""
        return self._closing or self.users.closed

    @property
    def close_started(self) -> bool:
        """True once :meth:`aclose` was called (or :meth:`close_sync` ran)."""
        return self._close_task is not None or self.closed

    def resolve_sync(
        self,
        session_id: str | None,
        owner_id: str | None,
        auth: Any,
        *,
        last_session: bool = True,
    ) -> tuple[str | None, str, Connection]:
        """``(session_id, owner, connection)`` for one call (see the class doc).

        Needs a sync adapter: an async adapter opens connections on an
        awaited call (``RuntimeError``).
        """
        self.check_open()
        user = require_auth(auth, self.name)
        if self.use_async:
            raise RuntimeError(
                f"{self.name}: an async adapter opens a user's connection on an awaited call"
            )
        owner = self.users.owner_sync(user, owner_id)
        sid = self._fallback(session_id, owner, last_session)
        _, conn = self.users.acquire_sync(user)
        return sid, owner, conn

    async def resolve(
        self,
        session_id: str | None,
        owner_id: str | None,
        auth: Any,
        *,
        last_session: bool = True,
    ) -> tuple[str | None, str, Connection]:
        """Awaitable :meth:`resolve_sync` (async or sync connections)."""
        if not self.use_async:
            return self.resolve_sync(session_id, owner_id, auth, last_session=last_session)
        self.check_open()
        user = require_auth(auth, self.name)
        owner = await self.users.owner(user, owner_id)
        sid = self._fallback(session_id, owner, last_session)
        _, conn = await self.users.acquire(user)
        return sid, owner, conn

    async def read_connection(self, auth: Any) -> Connection | None:
        """The connection an owner-less read runs on; ``None`` without ``auth=``."""
        self.check_open()
        user = user_auth(auth, self.name)
        if user is None:
            return None
        if not self.use_async:
            return self.read_connection_sync(user)
        _, conn = await self.users.acquire(user)
        return conn

    def read_connection_sync(self, auth: Any) -> Connection | None:
        """Synchronous :meth:`read_connection` (needs a sync adapter)."""
        self.check_open()
        user = user_auth(auth, self.name)
        if user is None:
            return None
        if self.use_async:
            raise RuntimeError(
                f"{self.name}: an async adapter opens a user's connection on an awaited call"
            )
        _, conn = self.users.acquire_sync(user)
        return conn

    def lookup(self, key: str | None) -> Connection | None:
        """The open connection behind a connection key, or ``None`` (unknown,
        released, closed). For a key stamped on a run, so a tool on a released
        user's run never reopens their connection."""
        conn = self.users.lookup(key)
        return None if conn is None or conn.closed else conn

    def _fallback(self, session_id: str | None, owner: str, last_session: bool) -> str | None:
        if session_id is None and last_session and self._last_session is not None:
            return self._last_session(owner)
        return session_id

    # ── User connections ──────────────────────────────────────────────────

    def _build_user(
        self, key: str, auth: Any, token: str, base_url: str, http: Any,
    ) -> Connection:
        return open_connection(
            auth, token, base_url,
            dataspace=self.dataspace, use_async=self.use_async,
            owner_type=self.owner_type_override or auth.default_owner_type,
            key=key, http=http, retrieval=self._retrieval,
        )

    async def _close_user(self, conn: Connection) -> None:
        await self._run_on_close(conn)
        conn.closed = True
        await close_connection(conn, self.name)

    def _close_user_sync(self, conn: Connection) -> None:
        self._run_on_close_sync(conn)
        conn.closed = True
        close_connection_sync(conn, self.name)

    async def _run_on_close(self, conn: Connection) -> None:
        if self._on_close is None:
            return
        try:
            await _maybe_await(self._on_close(conn))
        except Exception:
            logger.exception("[%s] closing a connection's sessions failed; continuing", self.name)

    def _run_on_close_sync(self, conn: Connection) -> None:
        if self._on_close is None:
            return
        try:
            result = self._on_close(conn)
            if inspect.isawaitable(result):
                raise TypeError(f"{self.name}: a sync adapter's on_close returned an awaitable")
        except Exception:
            logger.exception("[%s] closing a connection's sessions failed; continuing", self.name)

    # ── Lifecycle ─────────────────────────────────────────────────────────

    async def release(self, auth: Any) -> None:
        """Close a per-call auth's connection; ``auth`` is done for this adapter.

        The app calls this when the auth's user is done (not per
        conversation). Non-per-call auths are ignored.
        """
        if self.use_async:
            await self.users.release(auth)
        else:
            self.users.release_sync(auth)

    def release_sync(self, auth: Any) -> None:
        """Synchronous :meth:`release`, for a sync adapter."""
        if self.use_async:
            raise RuntimeError(
                f"{self.name}.release_sync() is for use_async=False adapters; "
                "use `await adapter.release(auth)`."
            )
        self.users.release_sync(auth)

    async def aclose(
        self,
        *,
        prepare: Callable[[], Awaitable[None] | None] | None = None,
        finish: Callable[[], Awaitable[None] | None] | None = None,
    ) -> None:
        """Close every connection. Idempotent.

        Runs once, in this order: ``prepare`` (the adapter's work that still
        needs the adapter open, e.g. posting buffered turns); then calls are
        refused; each connection runs ``on_close`` (the adapter's managers and
        unfinished turns) and closes; ``finish`` (the adapter's sweep of
        anything left over) runs last. A failing ``prepare`` still closes
        everything, then raises.

        An overlapping call waits for the first one, and the close carries on
        even if an awaiting caller is cancelled.
        """
        if self._close_task is None:
            if self.closed:  # close_sync() already ran
                return
            self._close_task = asyncio.ensure_future(self._aclose(prepare, finish))
        await asyncio.shield(self._close_task)

    async def _aclose(
        self,
        prepare: Callable[[], Awaitable[None] | None] | None,
        finish: Callable[[], Awaitable[None] | None] | None,
    ) -> None:
        try:
            if prepare is not None:
                await _maybe_await(prepare())
        finally:
            self._closing = True
            try:
                if self.use_async:
                    await self.users.aclose()
                else:
                    self.users.close_sync()
            finally:
                if finish is not None:
                    await _maybe_await(finish())

    def close_sync(self) -> None:
        """Synchronous :meth:`aclose`, for a sync adapter."""
        if self.use_async:
            # An async adapter's closes are coroutines: run synchronously they'd
            # never be awaited and the connections would leak.
            raise RuntimeError(
                f"{self.name}.close_sync() is for use_async=False adapters; "
                "use `await adapter.close()`."
            )
        if self.closed:
            return
        self.users.close_sync()
