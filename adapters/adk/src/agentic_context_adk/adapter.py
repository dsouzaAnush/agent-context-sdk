# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Google ADK adapter — builds Records from ADK callbacks and ships via AsyncSessionManager.

Buffers all records for a turn and flushes the full batch at turn end
(after_model with is_tool_call=False) via an inline ``await`` on the same
turn task, so records are guaranteed delivered before the turn returns.

Multi-user safety: one adapter instance is typically shared across all users
(a module-level singleton in the host app). Per-turn owner identity is therefore
scoped to the running asyncio task via a ContextVar, and each ADK session gets its
own AsyncSessionManager (managers share the two HTTP clients but never share the
mutable owner/session state). Concurrent interleaved turns for different users
cannot stomp each other's identity. See ``_current_session_id`` and ``_manager_for``.

The adapter holds no credentials. ADK invokes its callbacks and tools with
only the session in hand, so the app binds each session to the auth of the
end user it serves before that session's turns:
``await adapter.bind_auth(session_id, auth)``. Every Beacon call those turns
make (conversation open, ingest, recall, context packs) then runs on that
auth's own connection, and the owner comes from the auth: ``auth.xid`` for a
``ContextAuth`` / ``ApiKeyAuth``, ``auth.user_id`` for a ``UserContextAuth``.
All connections share one HTTP pool. A session with no bound auth records and
reads nothing.

Usage:
    adapter = GoogleAdkAdapter(agent_id="my-agent")
    adapter.register_shutdown()  # wire SIGINT/SIGTERM in one line

    agent = LlmAgent(
        ...
        **adapter.callback_kwargs(),  # all 4 callbacks in one call
    )

    # Per end user (the app owns this auth's lifetime):
    auth = ContextAuth(private_key=..., consumer_key=..., subject=...,
                       login_url=..., aid="my-agent", xid=customer_id)
    await adapter.bind_auth(session_id, auth)
    async for event in runner.run_async(..., session_id=session_id):
        pass
    await adapter.release(auth)  # when that user is done (not per session)

    await adapter.close()  # on shutdown
"""
from __future__ import annotations

import asyncio
import contextvars
import importlib
import importlib.util
import inspect
import json
import logging
import os
import signal
import warnings
from collections import OrderedDict
from datetime import datetime, timezone
from time import monotonic, time
from typing import Any, Callable, Literal
from uuid import uuid4

from agentic_context import (
    CONTEXT_PACK_INSTRUCTION,
    CONTEXT_PACK_TIMEOUT_S,
    CONTEXT_PACK_LIST_MARKER,
    AsyncSessionManager,
    Capabilities,
    Record,
)
from agentic_context.retrieval import (
    CONTEXT_PACK_VERSION_GUIDANCE,
    SessionPrompt,
    context_pack_params,
    patch_pack_version_in_catalog,
    version_mismatch_entry,
)
from agentic_context._connections import (
    AdapterConnections,
    Connection,
    PerCallAuth,
    check_owner_id,
    check_session_owner,
    owner_of_request,
    require_auth,
    shared_http_client,
)
from agentic_context.auth import UserContextAuth

logger = logging.getLogger(__name__)

# An HTTP observer is an opt-in callback invoked for every Beacon HTTP call the
# adapter makes (ingest + retrieve). It receives one event dict per phase
# (request / response) and is used to surface live Beacon traffic in a demo UI's
# API console. Sync or async; it must never raise (exceptions are swallowed at
# DEBUG). Mirrors the ClaudeAdapter's http_observer surface so all adapters
# expose the same observability contract.
HttpObserver = Callable[[dict], Any]

# The framework SDK this adapter drives. It is NOT a dependency of
# agentic-context (you already run Google ADK); it is imported lazily inside the
# methods that touch it (the tool factories), so constructing the adapter and
# using the pure-ingest path work without it. This is the one place the install
# hint lives.
_SDK_MODULE = "google.adk"
_SDK_INSTALL_HINT = "pip install google-adk"


# Beacon ``AiAgentParticipant`` label for this runtime. Without it
# every agent lands under the SDK
# default "Custom" and analytics can't tell the frameworks apart.
_AGENT_PARTICIPANT_VARIABLE = {
    "AiAgentType": "GoogleADK",
    "AiAgentVersionApiName": "v1",
    "AiAgentTemplateApiName": "default",
}


def _require_sdk(method: str) -> None:
    """Fail with a single, actionable message if ``google.adk`` is absent.

    Call at the top of every method that imports the SDK. Turns the raw
    ``ModuleNotFoundError`` (which otherwise surfaces mid-conversation with no
    remediation) into a consistent ImportError that names the exact package to
    install — matching the top-level façade's behaviour for LangGraph. The
    original error is chained as ``__cause__`` for debuggability.
    """
    try:
        importlib.import_module(_SDK_MODULE)
    except ImportError as exc:
        raise ImportError(
            f"GoogleAdkAdapter.{method}() requires the Google ADK, which is not "
            f"installed. Install it with:\n\n    {_SDK_INSTALL_HINT}\n"
        ) from exc


# The ADK session id of the turn running in the current asyncio task.
#
# One GoogleAdkAdapter instance is usually shared across every user (a
# module-level singleton in the host app), and ADK runs each turn as its own
# asyncio task on a single event loop, interleaving them at await points. A
# ContextVar is task-local and is inherited (as a snapshot) by the child tasks
# ADK spawns to run tools, so it lets every read of "who is this turn for" bind
# to the right session without one turn stomping another's identity on shared
# adapter state. It carries only the session id (not adapter-specific data), so
# a single module-level var is safe; per-adapter isolation comes from the
# per-instance owner maps that this id keys into.
_current_session_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "agentic_context_adk_session_id", default=None
)

# The get_context_pack(context_pack_id) agent guidance and the pack-POST timeout default
# are shared, framework-neutral constants that live in the core package
# (agentic_context.retrieval) so every adapter — Claude / ADK / LangGraph — and
# raw QUICKSTART users all reference the SAME text. Imported above and re-exported
# from this package's __init__ for backward compatibility; the local alias keeps
# the method default (``timeout=_CONTEXT_PACK_TIMEOUT_S``) unchanged.
_CONTEXT_PACK_TIMEOUT_S = CONTEXT_PACK_TIMEOUT_S
_CONTEXT_PACK_LIST_MARKER = CONTEXT_PACK_LIST_MARKER


def _resolve_context_mode(mode: str) -> bool:
    """Facade ``context_mode`` → the ``inject_at_open`` injection flag.

    Returns whether this mode seeds owner-scoped profile context at
    conversation-open. The recall tool is installed in every mode.

    - ``"auto"``     → seed context once at open; the agent drives further
                       reads via the recall tool.
    - ``"manual"``   → no auto-injection at all; the recall tool is still
                       registered, the customer owns their own prompting.
    """
    if mode == "auto":
        return True
    if mode == "manual":
        return False
    raise ValueError(
        f"context_mode must be one of 'auto' or 'manual'; got {mode!r}."
    )


class _PackCatalog:
    """The agent's fetched context-pack catalog.

    ``ids`` are the authorized ``contextPackId``s, ``block`` is the formatted
    catalog appended to the system instruction (the empty marker block until
    a fetch succeeds), and ``versions`` maps pack id -> catalog version (ints
    only) so the pack tool can fill in an omitted ``context_pack_version``.
    """

    __slots__ = ("block", "ids", "versions")

    def __init__(
        self,
        ids: set[str] | None = None,
        block: str | None = None,
        versions: dict[str, int] | None = None,
    ) -> None:
        self.ids: set[str] = ids or set()
        self.block: str = block or f"{_CONTEXT_PACK_LIST_MARKER}\n{{}}"
        self.versions: dict[str, int] = versions or {}


# Adapter name used in the shared connection registry's error messages.
_NAME = "GoogleAdkAdapter"


class GoogleAdkAdapter:
    """Google ADK adapter.

    Converts ADK callbacks to Record objects and ships them to Beacon
    via AsyncSessionManager at the end of each turn.

    Holds no credentials. Each session runs on the auth the app binds to it
    with :meth:`bind_auth` (a ``ContextAuth`` / ``ApiKeyAuth`` with the end
    user's ``xid=``, or a signed-in user's ``UserContextAuth``); the owner comes
    from that auth. Direct calls (:meth:`get_context`, :meth:`add_participant`,
    :meth:`get_context_pack_instruction`) take ``auth=`` or use the current
    turn's bound auth. ``owner_type=`` overrides each auth's
    ``default_owner_type``.
    """

    capabilities = Capabilities(working=True, persistent=True)

    def __init__(
        self,
        agent_id: str,
        *,
        # No credentials here: each session runs on the auth bound to it with
        # bind_auth(session_id, auth), and its owner comes from that auth.
        dataspace: str | None = None,
        owner_type: str | None = None,
        # The one context-behaviour selector. One value picks a whole behaviour;
        # internally it expands into a single ``inject_at_open`` flag, which is a
        # private implementation detail — context_mode is the whole public
        # surface (runtime-switchable via set_context_mode).
        #   "auto"     — seed context once at conversation-open, then the agent
        #                decides each turn whether it needs more and calls the
        #                recall tool. Default.
        #   "manual"   — no auto-injection; the recall tool is still registered,
        #                but the customer owns their own prompting.
        context_mode: Literal["auto", "manual"] = "auto",
        # Optional callable invoked for every Beacon HTTP call (ingest +
        # retrieve). It receives two event dicts per call (a "request" then a
        # "response" phase, correlated by a shared callId) carrying method,
        # path-only url, status, latencyMs, and decoded+capped request/response
        # bodies — but NEVER headers, so the bearer token can't leak to a UI.
        # Sync or async; it must never raise (exceptions are swallowed at DEBUG).
        # When set, the adapter builds its own httpx clients pre-wired with
        # observability hooks and injects them via the core clients' `client=`
        # seam; when None (default) the adapter behaves exactly as before. This
        # is the demo-observability surface that lets a downstream shell render
        # live Beacon traffic (Get Context / Add Entries / token exchange) in an
        # API console. Mirrors ClaudeAdapter.http_observer. Unlike Claude, ADK
        # has no sync mode, so http_observer is always honoured (no warning).
        http_observer: HttpObserver | None = None,
        # Full-override for Beacon's AiAgentParticipant block.
        # None = AiAgentType="GoogleADK" + agent_id.
        agent_participant_variable: dict[str, Any] | None = None,
    ) -> None:
        self.agent_id = agent_id
        # Full-override for Beacon's AiAgentParticipant block; None = this
        # runtime's label (see _resolve_agent_participant_variable).
        self._agent_participant_variable = (
            dict(agent_participant_variable) if agent_participant_variable is not None else None
        )
        # Soft, non-fatal nudge: the Google ADK is imported lazily inside the
        # tool factories (make_context_retrieval_tool / make_get_context_pack_tool), so
        # construction and the pure-ingest/callback path work without it. But if
        # it is missing, warn HERE — at a predictable point — rather than letting
        # the failure surface mid-turn deep inside a tool factory. find_spec does
        # not import the module, so this is cheap and side-effect-free. Non-fatal
        # by design: partial use (callbacks/ingest, no tools) is supported.
        if importlib.util.find_spec(_SDK_MODULE) is None:
            warnings.warn(
                f"{_SDK_MODULE} is not installed. GoogleAdkAdapter's "
                f"make_context_retrieval_tool() and make_get_context_pack_tool() will fail "
                f"until you install it:\n\n    {_SDK_INSTALL_HINT}\n\n"
                "The per-turn callbacks and ingestion path work without it.",
                stacklevel=2,
            )
        # The agent's fetched context-pack catalog (see _PackCatalog), shared
        # by every user of this adapter: the catalog is per agent. Refetched
        # at each conversation-open on that session's connection; a failed
        # fetch keeps the previous catalog. Versions are patched on
        # status=version_expired so later calls pin to the new revision
        # without a refetch. Until a fetch succeeds it is the empty marker block.
        self._pack_catalog = _PackCatalog()
        # W2b — per-conversation config surface. `on_conversation_start` (set via
        # `hooks()`) is the customer-supplied callback invoked once at each
        # conversation-open; whatever mapping it returns is stashed per session
        # in `_session_configs`. Recognised keys: dataspace,
        # system_prompt_override, and a per-conversation context_mode (expanded
        # into the private injection flags at merge — see
        # _merge_session_config). The owner is never config: it comes from the
        # session's bound auth. Empty until a hook is registered, so this is a
        # pure no-op for callers that never touch hooks().
        self._on_conversation_start: Callable[[str, dict[str, Any]], dict[str, Any] | None] | None = None
        self._session_configs: dict[str, dict[str, Any]] = {}
        # Opt-in HTTP observability. When set, every connection sends through
        # the one shared httpx client _make_shared_http wires to the observer.
        self._http_observer = http_observer

        # context_mode is the whole public surface; _resolve_construction_mode
        # expands it into the private ``_inject_at_open`` flag the rest of the
        # adapter reads (_should_inject_fast_context, wrap_before_model). See
        # that helper for the auto/manual truth table.
        self._context_mode, self._inject_at_open = (
            self._resolve_construction_mode(context_mode)
        )
        self._agent_participant_id = agent_id
        # Mirror LangGraphAdapter: explicit kwarg wins, else CDP_DATASPACE
        # env var, else "default". Treats empty strings as missing — an
        # empty `dataspace` header is a silent footgun at the wire level.
        dataspace = dataspace or os.environ.get("CDP_DATASPACE") or "default"
        self._dataspace = dataspace

        # Per-(session, owner, connection) AsyncSessionManager instances.
        # Managers share their connection's clients but each owns its own
        # owner/session state, so concurrent turns for different users never
        # stomp one another; keying by owner and connection keeps one owner's
        # records on the connection (token) that owner's turn runs on.
        # LRU-capped to bound memory for long-lived servers.
        self._managers: OrderedDict[tuple[str, str, str], AsyncSessionManager] = OrderedDict()
        self._MGR_CAP = 1024
        # Strong refs to in-flight manager.close() tasks scheduled on eviction,
        # so the event loop can't GC them mid-drain (bare create_task is only
        # weakly referenced). Discarded via done-callback when each completes.
        self._eviction_tasks: set[Any] = set()

        # One connection per bound auth (bind_auth / auth=), opened on first
        # use, all sending through one shared cookie-free HTTP client.
        # owner_type defaults to each auth's advertised value. Who may use a
        # session is Beacon's call; the adapter only routes a bound session to
        # its auth's connection. The app owns each auth's lifetime (release).
        self._conns = AdapterConnections(
            _NAME,
            use_async=True,
            dataspace=dataspace,
            owner_type=owner_type,
            on_close=self._close_connection,
            last_session=self._last_session_of,
            http_factory=self._make_shared_http,
        )
        self._users = self._conns.users
        # Session id -> (connection key, owner) for sessions bound with
        # bind_auth(), and the auth each is bound to. Callbacks and tools only
        # see the session id, so this is how they find the turn's connection.
        # A released auth's key no longer resolves, which blocks the session
        # until it is bound again. Entries go with end_session().
        self._session_keys: dict[str, tuple[str, str]] = {}
        self._session_auths: dict[str, PerCallAuth] = {}
        # One session serves one owner: the owner a session was first bound
        # to. It outlives release() (a re-signed-in user gets the session
        # back; another owner is refused) and goes with end_session().
        self._session_owners: dict[str, str] = {}
        # Sessions in the order they were last written (oldest first): the
        # owner's most recent one is a session_id-less call's fallback, even
        # after the owner signs in again with a new auth.
        self._written: OrderedDict[str, None] = OrderedDict()
        # owner_id= passed to apply() before the session was bound; checked
        # by bind_auth against a UserContextAuth's user (ignored otherwise).
        self._pending_owner_ids: dict[str, str] = {}

        # Server-side context_pack_instruction prompt, fetched on
        # a session's first model call and pinned for that session.
        self._context_pack_prompt = SessionPrompt(CONTEXT_PACK_INSTRUCTION)

        # Tracks which ADK session IDs have had their Beacon lifecycle set up
        self._sessions_initialised: set[str] = set()

        # Per-session turn buffers and interaction IDs
        self._buffers: dict[str, list[Record]] = {}
        self._interaction_ids: dict[str, str] = {}
        self._tool_start_times: dict[str, float] = {}
        # Per-session monotonic event counter → deterministic, collision-free
        # event_ids (f"{prefix}-{session_id}-{seq}"). ADK is a live streaming
        # adapter: a "re-read" of the source means re-running the agent over
        # the same conversation (crash recovery / replay), which re-fires the
        # same callback sequence. A fresh adapter restarts this counter at 0 and
        # reproduces the exact local ids (event_id is not sent, so nothing is deduped). The old
        # `uuid4().hex[:8]` ids were both non-deterministic (every replay
        # duplicated) and only 32-bit (birthday collisions in long sessions).
        # Never reset per turn — monotonic across the whole session so ids never
        # collide between turns; cleaned up with the rest of the session state.
        self._event_seq: dict[str, int] = {}
        # Per-session ADK invocation id of the turn currently in flight. ADK
        # assigns one invocation_id per turn and reuses it for every re-entrant
        # before_model call within that turn (after each tool result), so a
        # change signals a genuinely new turn — the authoritative boundary the
        # bare `session in _interaction_ids` guard couldn't detect.
        self._invocation_ids: dict[str, str] = {}
        # Strong refs to fire-and-forget flush tasks (salvaging an aborted
        # turn's buffer when the next turn starts). A bare create_task can be
        # GC'd mid-flight, truncating the flush; hold the ref until done.
        self._flush_tasks: set[asyncio.Task] = set()

    # ── Owner identity (task-scoped) ──────────────────────────────────────────

    @property
    def owner_id(self) -> str | None:
        """The owner of the turn running in the current asyncio task (read-only).

        Resolves via the ``_current_session_id`` ContextVar to the owner of the
        auth bound to that session (:meth:`bind_auth`): ``auth.xid`` for a
        ``ContextAuth`` / ``ApiKeyAuth``, ``auth.user_id`` for a
        ``UserContextAuth``. Concurrent turns for different users each see
        their own owner.

        ``None`` outside a turn, or for a session with no bound auth; such a
        session records and reads nothing (``_manager_for`` refuses to build a
        manager without an owner and connection), so ``None`` never reaches
        Beacon as an owner.

        A plain dict read — it never creates or evicts a session manager, so
        it is safe from the sync thread-pool contexts ADK runs tools on.
        """
        return self._owner_for_session(_current_session_id.get())

    @property
    def _owner_participant_id(self) -> str | None:
        """Beacon participant id for the current owner — always derived, never stored."""
        return self.owner_id

    def _owner_for_session(self, session_id: str | None) -> str | None:
        """The owner ``session_id``'s turns run for (``None``: no bound auth)."""
        binding = self._user_binding(session_id)
        return binding[1] if binding is not None else None

    # ── Connections (one per bound auth) ──────────────────────────────────────

    def _user_binding(self, session_id: str | None) -> tuple[str, str] | None:
        """``(connection key, owner)`` if :meth:`bind_auth` routed ``session_id`` to an auth.

        A plain dict read: safe from the sync tool threads ADK runs tools on.
        """
        return self._session_keys.get(session_id) if session_id else None

    def _conn_for_session(self, session_id: str | None) -> Connection | None:
        """The connection ``session_id``'s calls run on, without opening one.

        The bound auth's connection; ``None`` for a session with no bound
        auth, or once that auth was released.
        """
        binding = self._user_binding(session_id)
        return self._conns.lookup(binding[0]) if binding is not None else None

    def _last_session_of(self, owner: str) -> str | None:
        """The session ``owner`` last wrote through (a ``session_id``-less call's fallback).

        Keyed on the session's owner, not on a connection, so it survives a
        re-sign-in (a new auth object for the same owner) and manager eviction.
        """
        for sid in reversed(self._written):
            if self._session_owners.get(sid) == owner:
                return sid
        return None

    def _mark_written(self, session_id: str) -> None:
        self._written[session_id] = None
        self._written.move_to_end(session_id)

    def _make_shared_http(self) -> Any:
        """The one httpx client every connection sends through (observer-wired if set)."""
        event_hooks = self._make_event_hooks() if self._http_observer is not None else None
        return shared_http_client(event_hooks)

    async def _close_connection(self, conn: Connection) -> None:
        """on_close: flush the connection's unfinished turns, then close its managers."""
        await self._drain_flush_tasks()
        for sid, (key, _owner) in list(self._session_keys.items()):
            if key == conn.key and self._buffers.get(sid):
                records = self._take_turn(sid)
                await self._async_ingest(sid, records, conn=conn)
        keys = [k for k in self._managers if k[2] == conn.key]
        await self._close_managers([self._managers.pop(k) for k in keys])

    async def _drain_eviction_tasks(self) -> None:
        """Wait for manager closes the manager-cache LRU scheduled."""
        if self._eviction_tasks:
            await asyncio.gather(*list(self._eviction_tasks), return_exceptions=True)

    async def _drain_flush_tasks(self) -> None:
        """Wait for background flushes (aborted-turn salvage) before closing what they use."""
        while self._flush_tasks:
            await asyncio.gather(*list(self._flush_tasks), return_exceptions=True)

    async def _close_managers(self, managers: list[AsyncSessionManager]) -> None:
        for mgr in managers:
            try:
                await mgr.close()
            except Exception:
                logger.exception("[ADK] session manager close failed; continuing")

    # ── Per-session manager resolution ────────────────────────────────────────

    def _manager_key(
        self, session_id: str | None, conn: Connection | None = None
    ) -> tuple[str, str, str] | None:
        """``(session, owner, connection key)`` of ``session_id``'s manager."""
        if session_id is None:
            return None
        if conn is None:
            conn = self._conn_for_session(session_id)
            owner = self._owner_for_session(session_id)
        else:
            owner = self._session_owners.get(session_id)
        if conn is None or owner is None:
            return None
        return (session_id, owner, conn.key)

    def _peek_manager(self, session_id: str | None) -> AsyncSessionManager | None:
        """Return the manager already bound to ``session_id`` without creating one.

        Read-only and loop-free — safe from any context. Returns the existing
        manager for the session's current owner and connection, or ``None``
        when nothing is bound yet.
        """
        key = self._manager_key(session_id)
        return self._managers.get(key) if key is not None else None

    def _resolve_agent_participant_variable(self) -> dict[str, Any]:
        """Beacon ``AiAgentParticipant`` block for a new manager: the caller's
        full-override if given, else this runtime's label + ``agent_id``.
        Resolved per manager, not at construction, so a late-bound
        ``agent_id`` is picked up."""
        if self._agent_participant_variable is not None:
            return dict(self._agent_participant_variable)
        return {**_AGENT_PARTICIPANT_VARIABLE, "AiAgentApiName": self.agent_id}

    def _manager_for(
        self, session_id: str, *, conn: Connection | None = None
    ) -> AsyncSessionManager | None:
        """Resolve (or lazily build) the AsyncSessionManager for ``session_id``.

        One manager per ``(session, owner, connection)``: the session's
        connection is its bound auth's (:meth:`bind_auth`). ``conn`` overrides
        it (a connection being closed flushes through it). Returns ``None``
        when the session has no connection or no owner — the SINGLE upstream
        gate that keeps an unbound session (or a released auth's) from ever
        reaching Beacon (see the ``owner_id`` property docstring).

        Only called from async turn paths (ensure-conversation, ingest,
        get_context), which always run on the event loop — so LRU eviction can
        safely schedule ``close()`` on the loop. Never call this from a sync,
        loop-free context; use ``_peek_manager`` there.
        """
        if conn is None and self._conns.closed:
            # A turn that outlived close() must not open a manager.
            return None
        key = self._manager_key(session_id, conn)
        if key is None:
            # No bound auth, or its auth was released. Refuse to build a
            # manager: ingest / get_context / _ensure_conversation then no-op
            # best-effort, and the next turn builds the manager once the
            # session is bound (again).
            return None
        existing = self._managers.get(key)
        if existing is not None:
            self._managers.move_to_end(key)
            return existing
        if conn is None:
            conn = self._conn_for_session(session_id)
        assert conn is not None  # _manager_key returned a key
        mgr = self._new_manager(session_id, key[1], conn)
        self._managers[key] = mgr
        self._evict_managers_if_needed()
        return mgr

    def _new_manager(
        self, session_id: str, owner: str, conn: Connection
    ) -> AsyncSessionManager:
        # session_id= lets a manager rebuilt after LRU eviction re-run the
        # Beacon lifecycle lazily on its first ingest (409 = success).
        return AsyncSessionManager(
            conn.ingest,
            agent_id=self.agent_id,
            owner_id=owner,
            session_id=session_id,
            owner_type=conn.owner_type,
            retrieval_client=conn.retrieval,
            agent_participant_variable=self._resolve_agent_participant_variable(),
        )

    def _current_manager(self) -> AsyncSessionManager | None:
        """The current turn's session manager (built if needed), or ``None``.

        ``None`` outside a turn and for a session with no bound auth.
        """
        sid = _current_session_id.get()
        return self._manager_for(sid) if sid is not None else None

    def _evict_managers_if_needed(self) -> None:
        """Bound the per-session manager map (LRU). Runs only on the event loop.

        Evicts the oldest *idle* manager (no pending deliveries) so an
        in-flight flush is never cut off. Skips managers with pending tasks by
        moving them to the front and trying the next oldest.
        """
        while len(self._managers) > self._MGR_CAP:
            evicted_key = None
            for key, mgr in self._managers.items():
                if not getattr(mgr, "_pending_tasks", None):
                    evicted_key = key
                    break
            if evicted_key is None:
                # Every manager is busy — don't cut off in-flight deliveries.
                logger.warning(
                    "[ADK] manager cache at %d (cap %d) but all managers have "
                    "pending deliveries; not evicting this round.",
                    len(self._managers), self._MGR_CAP,
                )
                return
            mgr = self._managers.pop(evicted_key)
            # Keep the session's auth binding: it's cheap, and the app bound it
            # (dropping it would silently stop a merely-idle user's session
            # from recording). The manager is expensive and rebuildable. Keep
            # the session's opened flag too: the conversation is already open,
            # so a returning session must not re-inject context or re-fire
            # on_conversation_start. The rebuilt manager knows its session_id
            # and re-runs the Beacon lifecycle lazily on its first ingest.
            try:
                loop = asyncio.get_running_loop()
                task = loop.create_task(mgr.close())
                # Hold a strong ref until done — a bare create_task can be GC'd
                # mid-drain, truncating close() and losing in-flight records.
                self._eviction_tasks.add(task)
                task.add_done_callback(self._eviction_tasks.discard)
            except RuntimeError:
                # No running loop — close() only drains already-delivered
                # per-turn records, so dropping it here is acceptable.
                pass

    # ── Public API ────────────────────────────────────────────────────────────

    def make_context_retrieval_tool(self) -> Any:
        """Return an ADK FunctionTool that runs an owner-scoped memory read.

        Pass it into LlmAgent's tools list — or use :meth:`default_tools` to get
        all SDK-provided tools at once::

            agent = LlmAgent(..., tools=[*adapter.default_tools(), *my_tools])

        The tool's docstring is the LLM-visible description, so it drives *when*
        the model reaches for memory. It reads with the auth bound to the
        turn's session (:meth:`bind_auth`), whose owner it is, so the LLM never
        supplies a customer ID. A session with no bound auth gets an empty
        result.
        """
        _require_sdk("make_context_retrieval_tool")
        from google.adk.tools import FunctionTool

        adapter = self

        async def recall_customer_context(topic: str = "") -> dict[str, Any]:
            """Look up what we already know about this customer from past
            conversations (cross-session memory).

            Call this when answering would benefit from memory the current
            conversation hasn't covered yet — the customer's plan or account
            details, issues raised before, stated preferences, or anything they'd
            expect you to remember. You do NOT need to call it for small talk or
            when the current conversation already holds the answer.

            Args:
                topic: Optional focus hint (e.g. "billing history"). A soft hint,
                    not a hard filter — Beacon returns owner-scoped context.

            Returns:
                A dict with a ``userContext`` list of memory entries. An empty
                list means we have no stored memory for this customer yet.
            """
            sid = _current_session_id.get()
            # No bound auth: nothing to read with (get_context would raise).
            context = (
                await adapter.get_context()
                if adapter._user_binding(sid) is not None else None
            )
            logger.info(
                "[ADK] recall_customer_context: owner=%r session_id=%r topic=%r → has_context=%s",
                adapter.owner_id,
                sid,
                topic,
                bool(context and context.get("userContext")),
            )
            return context or {"userContext": []}

        return FunctionTool(recall_customer_context)

    def make_get_context_pack_tool(
        self,
        valid_pack_ids: list[str],
        *,
        param_defaults: dict[str, Any] | None = None,
        timeout: float | None = _CONTEXT_PACK_TIMEOUT_S,
    ) -> Any:
        """Return an ADK FunctionTool that retrieves a named CONTEXT PACK.

        This is the pack-scoped read (POST GetContext): the
        agent asks for one server-advertised ``context_pack`` of structured detail
        instead of the owner-scoped profile read the recall tool does. The
        ``before_model`` callback from :meth:`callback_kwargs` adds the
        context-pack instruction and pack catalog to the system instruction,
        so no prompt changes are needed::

            agent = LlmAgent(
                instruction=my_prompt,
                tools=[adapter.make_get_context_pack_tool(["PlanRules", "Claims"])],
                **adapter.callback_kwargs(),
            )

        It resolves this turn's conversation id / owner / owner_type / agent id
        from the adapter (like the recall tool), so the LLM never supplies an
        owner. ``owner_id`` is bound server-side and is never taken from the model.

        Args:
            valid_pack_ids: the pack ids this agent advertises. If agent
                has no fetched catalog for this turn's owner, an id outside
                this set is rejected with ``{"status": "invalid_pack"}`` without a call.
            param_defaults: fixed pack ``params`` merged into every call. The
                model's ``params`` override those keys. A non-empty ``query`` is
                added as ``params["query"]`` only when ``params`` did not already
                set it. Blank values are omitted.
            timeout: per-call HTTP timeout for the pack POST; defaults to
                :data:`_CONTEXT_PACK_TIMEOUT_S`, independent of the fast-read
                client timeout.

        The tool is best-effort: it NEVER raises. Beyond ``invalid_pack`` it
        returns ``{"status": "ok", "context": {...}}`` on success, or
        ``{"status": "not_ready", "detail": ...}`` on any failure (endpoint not
        deployed, auth/init failure, timeout) — matching the PREVIEW contract in
        :data:`CONTEXT_PACK_INSTRUCTION` so the agent degrades instead of failing.
        """
        _require_sdk("make_get_context_pack_tool")
        from google.adk.tools import FunctionTool

        adapter = self
        defaults = dict(param_defaults or {})

        async def get_context_pack(
            context_pack_id: str,
            params: dict[str, str] | None = None,
            query: str = "",
            context_pack_version: int | None = None,
        ) -> dict[str, Any]:
            """Retrieve one named context pack for this subject.

            This is the same read as getContext(contextPack). The available-packs
            block lists each pack's description and its data needs. If a pack or
            one of its data needs would help answer the user's question, call this
            with that pack id.

            Read the parameters on those data needs. Pass values you can determine
            in ``params``, keyed by parameter name. If you cannot determine a
            value, ask the user, or omit that key. Do not invent a value and do
            not send an empty string. A data need that declares an omitted
            parameter may be absent from the result.

            __VERSION_GUIDANCE_PLACEHOLDER__

            Args:
                context_pack_id: the pack to retrieve (one advertised id).
                params: parameter name to value, from the pack's data needs.
                    Omit a key you cannot determine.
                query: optional free-text question, sent as ``params["query"]``
                    only when ``params`` did not already set that key.
                context_pack_version: pack revision from the catalog block.
                    Pass the integer from the entry's ``version`` field when
                    present; omit when the catalog entry has no ``version``.

            Returns:
                ``{"status": "ok", "context_pack_id", "context": {...}}`` on
                success, ``{"status": "not_ready", ...}`` when the read failed or
                the endpoint is unavailable, ``{"status": "invalid_pack", ...}``
                when the id is not advertised by this agent, or
                ``{"status": "version_expired", "latest_version", "latest"}``
                when the pack has been republished since the catalog was read.
            """
            # Reject non-integer context_pack_version at the SDK boundary so a
            # bad value never masquerades as "omitted" (which would silently
            # bypass versioning). Gemini can emit integer args as floats
            # (``3.0``) and ADK does not coerce them, so accept whole-number
            # floats and normalise to int.
            if (
                isinstance(context_pack_version, float)
                and context_pack_version.is_integer()
            ):
                context_pack_version = int(context_pack_version)
            if context_pack_version is not None and (
                isinstance(context_pack_version, bool)
                or not isinstance(context_pack_version, int)
            ):
                logger.warning(
                    "[ADK] get_context_pack: %r rejected non-integer "
                    "context_pack_version=%r",
                    context_pack_id, context_pack_version,
                )
                return {
                    "status": "invalid_version",
                    "context_pack_id": context_pack_id,
                    "message": (
                        "`context_pack_version` must be an integer from the "
                        "catalog's `version` field. Re-call with the integer "
                        "value, or omit it if the catalog entry has no version."
                    ),
                }

            # Enforce CONTEXT_PACK_VERSION_GUIDANCE at the SDK boundary: when the
            # model omits ``context_pack_version`` and the cached catalog has
            # one for this pack, fill it in.
            catalog = adapter._pack_catalog
            if context_pack_version is None:
                context_pack_version = catalog.versions.get(context_pack_id)

            allowed = catalog.ids or set(valid_pack_ids)
            if context_pack_id not in allowed:
                logger.info("[ADK] get_context_pack: invalid pack id %r", context_pack_id)
                return {
                    "status": "invalid_pack",
                    "context_pack_id": context_pack_id,
                    "valid_pack_ids": sorted(allowed),
                    "message": (
                        f"'{context_pack_id}' is not an available context pack. "
                        f"Valid pack ids: {', '.join(sorted(allowed))}."
                    ),
                }

            def not_ready(reason: str) -> dict[str, Any]:
                logger.info("[ADK] get_context_pack: %r → not_ready (%s)", context_pack_id, reason)
                return {
                    "status": "not_ready",
                    "context_pack_id": context_pack_id,
                    "message": (
                        "Context pack retrieval is a preview capability and is not "
                        "available in this environment yet. Fall back to the context "
                        "you already have."
                    ),
                    "detail": reason,
                }

            # Resolve the live client + this turn's conversation/owner the same way
            # the recall tool does. Any missing piece → best-effort not_ready.
            # The session reads only on its bound auth's connection.
            conn = adapter._conn_for_session(_current_session_id.get())
            if conn is None:
                return not_ready("no open connection for this turn")

            rc = conn.retrieval
            if rc is None:
                return not_ready("no retrieval client")

            mgr = adapter._current_manager()
            conversation_id = getattr(mgr, "_session_id", None)
            owner_id = adapter.owner_id
            if not conversation_id or not owner_id:
                return not_ready("no active conversation/owner for this turn")

            # owner_id is bound server-side from the resolved owner (above) — never
            # taken from the model. Blank parameter values are omitted so a data
            # need that requires them is skipped rather than queried empty.
            sent = context_pack_params(params, query, defaults)

            logger.info(
                "[ADK] get_context_pack: %r params=%s version=%s",
                context_pack_id, sorted(sent), context_pack_version,
            )
            try:
                payload = await rc.get_context_pack(
                    conversation_id,
                    owner_id,
                    adapter.agent_id,
                    context_pack_id,
                    params=sent,
                    owner_type=conn.owner_type,
                    context_pack_version=context_pack_version,
                    timeout=timeout,
                )
            except Exception as e:
                # Log the full exception server-side; return only its TYPE. A bare
                # httpx timeout stringifies to "", so the type keeps the not_ready
                # detail diagnosable, while repr(e) — which can carry request URLs,
                # tokens, or upstream error text — never reaches the model.
                logger.warning(
                    "[ADK] get_context_pack: %r request failed",
                    context_pack_id, exc_info=True,
                )
                return not_ready(f"request failed: {type(e).__name__}")

            mismatch = version_mismatch_entry(payload)
            if mismatch is not None:
                logger.info(
                    "[ADK] get_context_pack: %r → version_expired "
                    "(requested=%s, latest=%s)",
                    context_pack_id,
                    context_pack_version,
                    mismatch["version"],
                )
                # Patch cached catalog state so the next call (and the next
                # catalog-block render) sees the fresh version. When ``latest``
                # is ``None`` (Beacon reports no current revision), drop the
                # pin from the cache and the catalog so the retry goes
                # unpinned instead of re-sending the stale version.
                latest = mismatch["version"]
                owned = adapter._pack_catalog
                if isinstance(latest, int) and not isinstance(latest, bool):
                    owned.versions[context_pack_id] = latest
                else:
                    owned.versions.pop(context_pack_id, None)
                owned.block = patch_pack_version_in_catalog(
                    owned.block, context_pack_id, latest,
                )
                return {
                    "status": "version_expired",
                    "context_pack_id": context_pack_id,
                    "requested_version": context_pack_version,
                    "latest_version": mismatch["version"],
                    "latest": mismatch["entry"],
                    "message": (
                        "The pack has been republished since this agent saw "
                        "the catalog. Review the `latest` description, then "
                        "retry get_context_pack with "
                        "context_pack_version=latest_version if the new data "
                        "needs still cover your plan."
                    ),
                }

            logger.info("[ADK] get_context_pack: %r → ok", context_pack_id)
            return {"status": "ok", "context_pack_id": context_pack_id, "context": payload}

        # Splice the shared versioning guidance into the docstring that ADK
        # surfaces to the LLM as the tool description. Done post-def because a
        # Python docstring has to be a string literal — we can't use ``+`` or
        # an f-string inline without losing the docstring slot.
        if get_context_pack.__doc__ is not None:
            get_context_pack.__doc__ = get_context_pack.__doc__.replace(
                "__VERSION_GUIDANCE_PLACEHOLDER__", CONTEXT_PACK_VERSION_GUIDANCE,
            )
        return FunctionTool(get_context_pack)

    async def get_context_pack_instruction(
        self, session_id: str, *, auth: PerCallAuth | None = None
    ) -> str:
        """Return the context-pack instruction pinned for ``session_id``.

        The ``before_model`` callback from :meth:`callback_kwargs` already
        adds this to the system instruction on every model call, so most
        integrations never call it. The first call for a session fetches
        the server-published prompt
        (``GET /api/v1/agentic/prompts/system/context_pack_instruction``);
        a miss or failure pins the bundled
        :data:`agentic_context.CONTEXT_PACK_INSTRUCTION` for that session.
        A session with no retrieval client yet gets the bundled text without
        pinning it, so a later call with a client still fetches.

        Pass ``auth=`` to read on that auth's connection. Without it the
        session's bound auth's connection is used; a session with no bound
        auth gets the bundled text.
        """
        if auth is not None:
            conn = await self._conns.read_connection(auth)
        else:
            conn = self._conn_for_session(session_id)
        retrieval = conn.retrieval if conn is not None else None
        return await self._context_pack_prompt.get(session_id, retrieval)

    def default_tools(self) -> list[Any]:
        """SDK-provided tools to spread into ``LlmAgent(tools=[...])``.

        These are the tools the SDK auto-installs when a customer wires the
        adapter into their agent. Spread them alongside the customer's own
        tools::

            agent = LlmAgent(
                ...,
                tools=[*adapter.default_tools(), *my_tools],
                **adapter.callback_kwargs(),
            )

        Returns two tools:

        - ``recall_customer_context`` — the owner-scoped memory read over the
          customer's full profile / cross-session history.
        - ``get_context_pack`` — the pack-scoped POST read keyed by a server-
          advertised ``context_pack_id``. Call it to fetch structured detail
          (enrollments, dependents, handbook passages, etc.) that the recall
          read doesn't surface. The valid pack ids are populated at session
          start from the ``runtime-context-packs`` fetch and the tool rejects
          an un-advertised id without a round trip.

        Kept separate from :meth:`callback_kwargs` because ADK treats ``tools``
        and the ``*_callback`` kwargs as distinct ``LlmAgent`` parameters.
        """
        return [
            self.make_context_retrieval_tool(),
            self.make_get_context_pack_tool([]),
        ]

    def callback_kwargs(
        self,
        *,
        before_model: Callable | None = None,
        after_model: Callable | None = None,
        before_tool: Callable | None = None,
        after_tool: Callable | None = None,
    ) -> dict[str, Callable]:
        """Return all four ADK callback kwargs ready to unpack into LlmAgent.

        Usage::

            agent = LlmAgent(..., **adapter.callback_kwargs())

        Pass existing callbacks to compose them::

            agent = LlmAgent(..., **adapter.callback_kwargs(before_model=my_metrics_cb))
        """
        return {
            "before_model_callback": self.wrap_before_model(existing=before_model),
            "after_model_callback": self.wrap_after_model(existing=after_model),
            "before_tool_callback": self.wrap_before_tool(existing=before_tool),
            "after_tool_callback": self.wrap_after_tool(existing=after_tool),
        }

    # ── Per-conversation configuration (W2b — adapter.hooks / adapter.apply) ────

    # Config keys recognised in a hook return value / apply() call. Anything else
    # is stored verbatim (forward-compatible) but ignored by the adapter today.
    _CONFIG_KEYS = (
        "owner_id",               # never stored: the owner is the bound auth's (see _merge_session_config)
        "dataspace",             # stored; NOT yet honored per-conversation (see note)
        "system_prompt_override", # W2c — replaces the injected system instruction
        "context_mode",            # per-conversation context_mode; expanded at merge
        # The INTERNAL expansion of a per-conversation context_mode (see
        # _merge_session_config) — the private flag _config_flag reads. Not a
        # public per-conversation surface: set context_mode= and it fans out
        # into this; a caller passing it directly is undocumented.
        "inject_at_open",
    )

    def hooks(
        self,
        *,
        on_conversation_start: Callable[[str, dict[str, Any]], dict[str, Any] | None] | None = None,
    ) -> GoogleAdkAdapter:
        """Register per-conversation lifecycle hooks. Chainable; returns ``self``.

        The per-conversation configuration surface. The app registers ONE
        adapter and supplies per-conversation config at conversation-open (the
        owner is not config: it comes from the auth bound with
        :meth:`bind_auth`)::

            adapter = GoogleAdkAdapter(agent_id="my-agent")

            def on_start(session_id: str, ctx: dict) -> dict:
                # ctx carries {"session_id", "user_id" (ADK's session.user_id,
                # informational only), "current_owner" (the bound auth's owner)}.
                return {"system_prompt_override": persona_for(session_id)}

            adapter.hooks(on_conversation_start=on_start)

        ``on_conversation_start`` is invoked exactly once per conversation, at
        conversation-open (the first model call of an ADK session after
        :meth:`bind_auth`, and again after the session's owner signs in anew,
        i.e. the session is bound to a new auth for the same owner). It receives
        ``(session_id, ctx)`` and returns a mapping of config for that
        conversation (see ``_CONFIG_KEYS``); return ``None`` / ``{}`` to leave
        everything at the adapter defaults. It runs before the Beacon
        conversation is created. An ``owner_id`` it returns is ignored (the
        bound auth's owner wins); for a ``UserContextAuth`` session, one naming
        anyone else is logged and dropped.

        Best-effort: an exception in the hook is logged and swallowed — a
        misbehaving hook never breaks the turn (the conversation falls back to
        the adapter's default config).

        Note on ``dataspace``: it is accepted and stored per conversation, but
        NOT yet re-routed per conversation — the Beacon HTTP clients are built
        once with the construction-time dataspace and shared across sessions, so
        honoring a per-conversation dataspace needs a shared-client change out of
        this adapter's scope. Left forward-compatible on purpose.
        """
        if on_conversation_start is not None:
            self._on_conversation_start = on_conversation_start
        return self

    def apply(
        self,
        session_id: str,
        *,
        dataspace: str | None = None,
        system_prompt_override: str | None = None,
        **overrides: Any,
    ) -> GoogleAdkAdapter:
        """Imperatively set per-conversation config for a known session. Chainable.

        The push counterpart to :meth:`hooks` (pull). Use it when the app already
        knows the config at the moment it creates the ADK session::

            adapter.apply(session_id, system_prompt_override=persona)

        Merges into the same per-session config store the hook writes to, so a
        later turn picks it up at conversation-open identically. Safe to call
        before the first turn or during a live session. Only the keys you pass
        are touched; unknown ``overrides`` are stored verbatim.

        The owner is not config: it is the auth bound with :meth:`bind_auth`.
        An ``owner_id`` override is ignored; for a ``UserContextAuth`` session,
        one naming anyone else raises ``ValueError`` (here if the session is
        already bound, else at :meth:`bind_auth`).
        """
        config: dict[str, Any] = dict(overrides)
        if dataspace is not None:
            config["dataspace"] = dataspace
        if system_prompt_override is not None:
            config["system_prompt_override"] = system_prompt_override
        self._merge_session_config(session_id, config, strict=True)
        return self

    def _merge_session_config(
        self, session_id: str, config: dict[str, Any] | None, *, strict: bool = False
    ) -> dict[str, Any]:
        """Merge ``config`` into the per-session store. Returns the merged config.

        Shared by the declarative hook path (:meth:`hooks`) and the imperative
        push path (:meth:`apply`). ``owner_id`` is never stored: the owner is
        the bound auth's (a ``ContextAuth``'s xid, a ``UserContextAuth``'s
        user). For a ``UserContextAuth`` session, an ``owner_id`` naming anyone
        else raises ``ValueError`` when ``strict`` (:meth:`apply`) and is
        otherwise logged and dropped (a hook's return).
        """
        if not config:
            return self._session_configs.get(session_id, {})
        if "owner_id" in config:
            config = dict(config)
            owner_id = config.pop("owner_id")
            binding = self._session_keys.get(session_id)
            if (
                owner_id is not None
                and binding is not None
                and isinstance(self._session_auths.get(session_id), UserContextAuth)
                and owner_id != binding[1]
            ):
                if strict:
                    check_owner_id(owner_id, binding[1], _NAME)
                logger.warning(
                    "[ADK] ignoring owner_id=%r for session %r: it belongs to a "
                    "signed-in user", owner_id, session_id,
                )
            elif owner_id is not None and binding is None:
                # Not bound yet: bind_auth checks it against a
                # UserContextAuth's user (and drops it otherwise).
                self._pending_owner_ids[session_id] = owner_id
            elif owner_id is not None:
                logger.debug(
                    "[ADK] ignoring owner_id=%r for session %r: the owner is the "
                    "bound auth's", owner_id, session_id,
                )
        # A per-conversation context_mode expands into the private bool flag
        # _config_flag reads, so the auto/manual override works through the same
        # turn-local lookup for this session. (The internal key can still be
        # supplied directly and win over the expansion via dict-merge order
        # below, but that's undocumented — context_mode= is the surface.)
        if "context_mode" in config:
            mode = config["context_mode"]
            _, iao = self._resolve_construction_mode(mode)
            config = {"inject_at_open": iao, **config}
        merged = {**self._session_configs.get(session_id, {}), **config}
        self._session_configs[session_id] = merged
        return merged

    def _open_conversation_config(self, session_id: str, callback_context: Any) -> dict[str, Any]:
        """Invoke the conversation-start hook (if any) and return the session config.

        Called once per conversation-open from ``wrap_before_model``, before the
        Beacon conversation is created. Fires ``on_conversation_start`` — passing
        the session id and a small ctx dict — and merges whatever it returns into
        the per-session config (which may also have been pre-seeded via
        :meth:`apply`). Best-effort: a raising or non-dict-returning hook is
        logged and ignored so it can never break the turn.
        """
        if self._on_conversation_start is not None:
            session = getattr(callback_context, "session", None)
            ctx = {
                "session_id": session_id,
                "user_id": getattr(session, "user_id", None),
                "current_owner": self.owner_id,
            }
            try:
                result = self._on_conversation_start(session_id, ctx)
            except Exception:
                logger.exception("[ADK] on_conversation_start hook raised — ignoring (best-effort)")
                result = None
            if isinstance(result, dict):
                self._merge_session_config(session_id, result)
            elif result is not None:
                logger.warning(
                    "[ADK] on_conversation_start returned %s, expected dict/None — ignoring",
                    type(result).__name__,
                )
        return self._session_configs.get(session_id, {})

    def register_shutdown(self, timeout: float = 10.0) -> None:
        """Wire SIGINT and SIGTERM to close the adapter cleanly.

        Designed for uvicorn-based servers (``adk web``), where the event loop
        is already running when the signal fires.  Calls ``adapter.close()``
        via ``run_coroutine_threadsafe`` so the coroutine runs on the live loop
        without blocking the signal thread.

        Usage::

            adapter.register_shutdown()   # call once after constructing the adapter

        Args:
            timeout: Seconds to wait for ``close()`` to finish before giving up.
        """
        _shutdown_called = False

        def _handler(signum: int, _frame: Any) -> None:
            nonlocal _shutdown_called
            if _shutdown_called:
                return
            _shutdown_called = True
            try:
                loop = asyncio.get_running_loop()
                future = asyncio.run_coroutine_threadsafe(self.close(), loop)
                future.result(timeout=timeout)
            except Exception:
                pass
            signal.signal(signum, signal.SIG_DFL)
            signal.raise_signal(signum)

        signal.signal(signal.SIGINT, _handler)
        signal.signal(signal.SIGTERM, _handler)

    async def close(self) -> None:
        """Close every auth's connection.

        Each connection's unfinished turns are flushed and its managers closed
        before its clients and the shared HTTP client close. Idempotent; later
        turns record nothing and :meth:`bind_auth` raises.
        """
        async def prepare() -> None:
            await self._drain_flush_tasks()
            await self._drain_eviction_tasks()

        async def leftovers() -> None:
            # Flushes and manager-cache closes the connections' on_close
            # started, and any manager left over, finished.
            await self._drain_flush_tasks()
            managers = list(self._managers.values())
            self._managers.clear()
            await self._close_managers(managers)
            await self._drain_eviction_tasks()

        # Each connection flushes its unfinished turns and closes its
        # managers (on_close) before its clients (and the shared httpx
        # client) close. Runs once; an overlapping close() waits for it.
        await self._conns.aclose(prepare=prepare, finish=leftovers)
        self._context_pack_prompt.clear()

    # ── Per-call auth (one connection per auth) ────────────────────────────────

    async def bind_auth(self, session_id: str, auth: PerCallAuth) -> None:
        """Run ``session_id``'s turns on ``auth``'s connection.

        ADK invokes the adapter's callbacks and tools itself, with only the
        session in hand, so the auth can't ride along on each call. This is
        where it is supplied instead (the ADK counterpart of the Claude
        adapter's ``hooks(session_id, auth=)``). Call it before the session's
        turn (e.g. right before ``runner.run_async(..., session_id=...)``).
        Every Beacon call the turn makes — conversation open, ingest, recall,
        context packs — then uses ``auth``'s token, and the owner is ``auth``'s
        (a ``ContextAuth``'s ``xid``, a ``UserContextAuth``'s user id). Auths
        share one HTTP pool; each keeps its own token. Repeat calls with the
        same auth are cheap.

        One session serves one owner, until :meth:`end_session`. Binding it
        to a new auth object for the same owner (the user signed in again,
        e.g. after :meth:`release`) re-routes it to that auth's connection and
        re-opens the conversation there; an auth for a different owner raises
        ``ValueError`` (use a new ``session_id`` for that user). An
        ``owner_id`` passed to :meth:`apply` before binding must match a
        ``UserContextAuth``'s user. ``session_id`` is required. A session with
        no bound auth records and reads nothing. An auth passed to
        :meth:`release` raises ``RuntimeError``.
        """
        if not session_id:
            raise ValueError(f"{_NAME}.bind_auth: session_id is required")
        user = require_auth(auth, f"{_NAME}.bind_auth")
        _, owner, conn = await self._conns.resolve(session_id, None, user, last_session=False)
        check_session_owner(session_id, self._session_owners.get(session_id), owner, _NAME)
        if isinstance(user, UserContextAuth) and session_id in self._pending_owner_ids:
            check_owner_id(self._pending_owner_ids[session_id], owner, _NAME)
        self._pending_owner_ids.pop(session_id, None)
        self._session_owners[session_id] = owner
        bound = (conn.key, owner)
        if self._session_keys.get(session_id) == bound:
            self._session_auths[session_id] = user
            return
        if self._buffers.get(session_id):
            if session_id in self._session_keys:
                # Flush a lingering turn through the connection it was recorded on.
                await self._on_turn_end_async(session_id)
            else:
                # Recorded before any auth was bound: it has no owner, so it is
                # dropped (as its own turn-end would have) rather than posted
                # under the auth being bound now.
                dropped = self._take_turn(session_id)
                logger.warning(
                    "[ADK] dropped %d record(s) for session %s: buffered before "
                    "any auth was bound to it (call bind_auth before the turn)",
                    len(dropped), session_id,
                )
        self._session_keys[session_id] = bound
        self._session_auths[session_id] = user
        self._sessions_initialised.discard(session_id)

    async def release(self, auth: PerCallAuth) -> None:
        """Close ``auth``'s connection (e.g. on logout, or when the end user leaves).

        Flushes its unfinished turns, closes its managers and clients and
        detaches them from ``auth``. Release is final for this ``auth``
        object: a later :meth:`bind_auth` or ``auth=`` call with it raises.
        Sessions bound to it are unbound (the adapter drops its references to
        ``auth``) and record nothing until bound again with a new auth for the
        same owner. Unknown or repeat calls are no-ops.
        """
        await self._conns.release(auth)
        for sid in [s for s, a in self._session_auths.items() if a is auth]:
            del self._session_auths[sid]
            self._session_keys.pop(sid, None)
            self._sessions_initialised.discard(sid)

    async def end_session(self, session_id: str) -> None:
        """Flush ``session_id``'s unfinished turn and drop its state.

        Closes its managers and forgets its binding (:meth:`bind_auth`) and
        config. The bound auth stays open (other sessions may use it; close it
        with :meth:`release`). Local cleanup only — no Beacon call; a later
        turn on the same ``session_id`` needs :meth:`bind_auth` again. Call it
        from long-running servers so per-session state doesn't accumulate.
        """
        if self._buffers.get(session_id):
            await self._on_turn_end_async(session_id)
        keys = [k for k in self._managers if k[0] == session_id]
        await self._close_managers([self._managers.pop(k) for k in keys])
        self._sessions_initialised.discard(session_id)
        self._session_keys.pop(session_id, None)
        self._session_auths.pop(session_id, None)
        self._session_owners.pop(session_id, None)
        self._pending_owner_ids.pop(session_id, None)
        self._written.pop(session_id, None)
        self._session_configs.pop(session_id, None)
        self._invocation_ids.pop(session_id, None)
        prefix = f"{session_id}:"
        for key in [k for k in self._tool_start_times if k.startswith(prefix)]:
            del self._tool_start_times[key]
        self._context_pack_prompt.forget(session_id)

    # ── context_mode facade ────────────────────────────────────────────────────

    @staticmethod
    def _resolve_construction_mode(
        context_mode: Literal['auto', 'manual'],
    ) -> tuple[Literal['auto', 'manual'], bool]:
        """Expand ``context_mode`` into concrete injection state.

        Returns ``(resolved_mode, inject_at_open)``. The second is the private
        flag the injection logic reads; the first is the mode's own state.
        Raises ``ValueError`` on an unknown slug (via :func:`_resolve_context_mode`).
        """
        iao = _resolve_context_mode(context_mode)  # raises on bad slug
        return context_mode, iao

    @property
    def context_mode(self) -> Literal['auto', 'manual']:
        """The resolved ``context_mode`` — ``"auto"`` (default) or ``"manual"``.
        Runtime-switchable via :meth:`set_context_mode`."""
        return self._context_mode

    def set_context_mode(self, mode: Literal['auto', 'manual']) -> None:
        """Switch the memory mode at runtime — the developer's reversible knob.

        Re-expands the internal injection flag from the mode value, exactly as
        construction does, so the new mode takes effect on the next turn (the
        flag is re-read at the top of each model call). Operator/developer
        control only — never an end-user setting.

        Note: flipping to ``"auto"`` mid-process does not retroactively seed
        already-open sessions — their conversation-open signal is already
        consumed — so those fall to tool-only until they re-open.
        """
        previous = self._context_mode
        self._context_mode, self._inject_at_open = (
            self._resolve_construction_mode(mode)
        )
        if previous != self._context_mode:
            logger.info("[ADK] context_mode: %s → %s (runtime toggle)", previous, self._context_mode)

    def _config_flag(self, name: str, default: bool) -> bool:
        """Resolve a behaviour flag for the current turn's conversation (W2c).

        Per-conversation config (set via :meth:`hooks` / :meth:`apply`) overrides
        the instance-level default when the current turn's session carries that
        key; otherwise the instance flag (the construction-time / runtime-toggled
        value) applies. Keyed by the ``_current_session_id`` ContextVar, so the
        lookup is turn-local and concurrency-safe like every other owner read.
        Outside a turn, or with no per-session override, this is exactly the old
        ``self._<name>`` read — so the shipped default is unchanged.
        """
        sid = _current_session_id.get()
        if sid is not None:
            cfg = self._session_configs.get(sid)
            if cfg is not None and name in cfg:
                return bool(cfg[name])
        return default

    def _should_inject_fast_context(self, is_conversation_open: bool) -> bool:
        """Decide whether to inject owner-scoped profile context on this model call.

        Under ``context_mode="auto"`` the adapter seeds context once at
        conversation-open (the first model call of the session); afterwards the
        agent requests further reads itself via the recall tool. Under
        ``"manual"`` the adapter seeds nothing — the customer owns their own
        prompting. Resolved per-conversation (W2c): a hook/apply override for
        this session wins over the instance value, falling back to the instance
        flag when unset.
        """
        return is_conversation_open and self._config_flag(
            "inject_at_open", self._inject_at_open
        )

    async def add_participant(
        self,
        participant_id: str,
        participant_type: str = "agent",
        role: str = "participant",
        *,
        auth: PerCallAuth | None = None,
    ) -> None:
        """Add a participant to the current Beacon conversation.

        Call before handing off to another agent, or to register a human
        participant who will be sending messages directly.

        The participant ID convention mirrors how this adapter registers itself:
        agents use the plain ``agent_id``; humans use their identifier as-is
        (e.g. an email address). Pass the final ID directly — no suffix is added.

        Args:
            participant_id: Beacon participant ID. For agents: ``agent_id``.
                For humans: the user's identifier (e.g. ``"dana@company.com"``).
            participant_type: ``"agent"`` or ``"human"`` — defaults to ``"agent"``.
            role: Participant role — defaults to ``"participant"``.
            auth: The auth to post with. Optional inside a bound turn (the
                session's :meth:`bind_auth` auth is used); required outside
                one, where the owner's last session is used.

        Raises:
            ValueError: outside a turn without ``auth=``.
        """
        resolved = await self._call_target(auth, build=False)
        if resolved is None:
            logger.warning("add_participant: no connection for this session")
            return
        owner, conn, mgr = resolved
        # AsyncSessionManager unifies conversation and session under
        # _session_id, so it serves as both ids.
        session_id = getattr(mgr, "_session_id", None)
        if not session_id:
            logger.warning("add_participant: conversation not yet initialised — call after first turn")
            return
        try:
            await conn.ingest.add_participants(
                conversation_id=session_id,
                session_id=session_id,
                owner_id=owner,
                agent_id=self.agent_id,
                participants=[{"id": participant_id, "type": participant_type, "role": role}],
            )
            logger.debug("add_participant: added %r (%s) to conversation %s", participant_id, participant_type, session_id)
        except Exception as e:
            logger.warning("add_participant: failed to add %r: %s", participant_id, e)

    async def get_context(
        self, *, auth: PerCallAuth | None = None
    ) -> dict[str, Any] | None:
        """Retrieve context for the current owner from Beacon.

        Beacon keys context on owner_id — profile facts are returned regardless
        of which conversation_id is passed. The conversation_id only scopes the
        in-session summary for the current conversation. Resolves the manager
        for the current turn's session (via the ``_current_session_id``
        ContextVar), so concurrent turns never read one another's owner state.

        ``auth=`` is optional inside a bound turn (the session's
        :meth:`bind_auth` auth is used). Outside a turn it is required, and
        the read runs on the conversation that auth's owner last wrote
        (``None`` if there is none). Returns ``None`` for a session with no
        bound auth.

        Raises:
            ValueError: outside a turn without ``auth=``.
        """
        resolved = await self._call_target(auth, build=True)
        if resolved is None:
            return None
        return await resolved[2].get_context()

    async def _call_target(
        self, auth: PerCallAuth | None, *, build: bool
    ) -> tuple[str, Connection, AsyncSessionManager] | None:
        """``(owner, connection, manager)`` for a direct call, or ``None``.

        Without ``auth``: the current turn's session manager, for a session
        bound with :meth:`bind_auth`; outside a turn it raises ``ValueError``.
        With ``auth``: a manager on that auth's connection for the current
        turn's session or, outside a turn, for its owner's last session
        (whichever of that owner's auths wrote it). An ``auth`` whose owner
        isn't the session's raises ``ValueError``. ``build`` builds a missing
        manager; otherwise (``add_participant``) one is built only for a
        session whose conversation is already open.
        """
        sid = _current_session_id.get()
        if auth is None:
            if sid is None:
                require_auth(None, _NAME)  # raises: auth= is required
            binding = self._user_binding(sid)
            if binding is None:
                return None
            assert sid is not None  # bound
            if build or sid in self._sessions_initialised:
                mgr = self._manager_for(sid)
            else:
                mgr = self._peek_manager(sid)
            conn = self._conns.lookup(binding[0])
            if mgr is None or conn is None:
                return None
            return binding[1], conn, mgr
        sid_r, owner, conn = await self._conns.resolve(sid, None, auth)
        if sid_r is None:
            return None
        check_session_owner(sid_r, self._session_owners.get(sid_r), owner, _NAME)
        if build or sid_r in self._sessions_initialised:
            mgr = self._manager_for(sid_r, conn=conn)
        else:
            mgr = self._managers.get((sid_r, owner, conn.key))
        return (owner, conn, mgr) if mgr is not None else None

    # ─── Observability (HTTP event hooks) ─────────────────────────

    def _make_event_hooks(self) -> dict[str, list]:
        """Build httpx event_hooks that forward Beacon HTTP calls to the observer.

        Emits two events per call:
        - ``{"phase": "request",  callId, method, url, requestBody, timestamp}``
        - ``{"phase": "response", callId, method, url, status, latencyMs,
          responseBody, timestamp}`` (on transport error: ``{..., error}``)

        ``callId`` ties a request to its response. ``ownerId`` is the
        owner (xid / signed-in user) a call was made for. ``url`` is the path only
        (query string dropped) so tokens/ids in params don't leak to the UI.
        ``requestBody``/``responseBody`` are the decoded payloads, size-capped
        (see ``_BODY_CAP``). Headers (which carry the bearer token) are NEVER
        emitted — only bodies, which for Beacon are plain JSON payloads.
        """
        observer = self._http_observer

        async def _emit(event: dict) -> None:
            try:
                result = observer(event)
                if inspect.isawaitable(result):
                    await result
            except Exception as e:  # never let observability break delivery
                logger.debug("http_observer raised (ignored): %s", e)

        async def on_request(request: Any) -> None:
            request.extensions["am_call_id"] = uuid4().hex[:8]
            request.extensions["am_start"] = monotonic()
            await _emit({
                "phase": "request",
                "callId": request.extensions["am_call_id"],
                "ownerId": owner_of_request(request),
                "method": request.method,
                "url": str(request.url.copy_with(query=None)),
                "requestBody": self._decode_body(getattr(request, "content", None)),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

        async def on_response(response: Any) -> None:
            request = response.request
            call_id = request.extensions.get("am_call_id", "")
            start = request.extensions.get("am_start")
            latency_ms = int((monotonic() - start) * 1000) if start else None
            # Read the (non-streamed) Beacon response body so we can surface it.
            # httpx caches the bytes, so the adapter's later .json()/.text still works.
            body = None
            try:
                read = response.aread()
                if inspect.isawaitable(read):
                    await read
                body = self._decode_body(response.content)
            except Exception:
                body = None
            await _emit({
                "phase": "response",
                "callId": call_id,
                "ownerId": owner_of_request(request),
                "method": request.method,
                "url": str(request.url.copy_with(query=None)),
                "status": response.status_code,
                "latencyMs": latency_ms,
                "responseBody": body,
                # Server trace / correlation ids: let an operator pivot a failed
                # Beacon call into the Context Service's own logs. Response-side,
                # non-secret ids only — never auth/cookie headers.
                "traceId": self._trace_headers(getattr(response, "headers", None)),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

        return {"request": [on_request], "response": [on_response]}

    # Response headers that carry a server-side trace / correlation / request id.
    # Surfaced so a Beacon failure (e.g. a 400 "Failed to read request") can be
    # traced in the Context Service's own logs. These are the RESPONSE side —
    # the request Authorization/bearer is never read or emitted here.
    _TRACE_HEADER_NAMES = (
        "x-b3-traceid",
        "x-trace-id",
        "x-request-id",
        "x-correlation-id",
        "x-sfdc-request-id",
        "x-sfdc-trace-id",
        "traceparent",
        "request-id",
        "x-amzn-trace-id",
        "x-envoy-request-id",
    )

    @classmethod
    def _trace_headers(cls, headers: Any) -> dict[str, str] | None:
        """Extract server trace/correlation ids from a RESPONSE's headers.

        Returns a small ``{name: value}`` dict of any header that looks like a
        trace / request / correlation id, or ``None`` if none are present. Only
        these matched, non-secret ids are returned — never the full header set,
        and ``authorization``/``cookie``/``set-cookie`` are always skipped.
        """
        if not headers:
            return None
        try:
            items = list(headers.items())
        except Exception:
            return None
        found: dict[str, str] = {}
        for name, value in items:
            low = str(name).lower()
            if low in ("authorization", "cookie", "set-cookie"):
                continue
            if (
                low in cls._TRACE_HEADER_NAMES
                or "trace" in low
                or "request-id" in low
                or "correlation" in low
            ):
                found[low] = str(value)[:200]
        return found or None

    # Max characters of any single request/response body forwarded to the
    # observer. Beacon payloads are small, but get_context responses can be
    # large — cap so we never flood the SSE channel / browser.
    _BODY_CAP = 20_000

    @staticmethod
    def _decode_body(raw: Any) -> str | None:
        """Best-effort decode of an HTTP body (bytes/str) → capped text.

        Returns None for empty bodies. Never raises — observability must not
        break delivery. Pretty-prints JSON when the body parses as JSON.
        """
        if raw is None:
            return None
        try:
            if isinstance(raw, (bytes, bytearray)):
                text = raw.decode("utf-8", errors="replace")
            else:
                text = str(raw)
            if not text:
                return None
            # Pretty-print JSON for readability in the console.
            try:
                import json as _json
                text = _json.dumps(_json.loads(text), indent=2)
            except Exception:
                pass
            if len(text) > GoogleAdkAdapter._BODY_CAP:
                text = text[: GoogleAdkAdapter._BODY_CAP] + "\n… (truncated)"
            return text
        except Exception:
            return None

    # ── Callback wrappers ─────────────────────────────────────────────────────

    def wrap_before_model(self, existing: Callable | None = None) -> Callable:
        async def callback(callback_context: Any, llm_request: Any) -> Any:
            # Bind this turn's session id to the running task FIRST — before any
            # await. Everything downstream (get_context, the tools ADK spawns as
            # child tasks) resolves the session's bound auth and owner through
            # this ContextVar, so it must be set before the first suspension
            # point. See _current_session_id.
            session_id = self._get_session_id(callback_context)
            if session_id:
                _current_session_id.set(session_id)

            # The session runs on the auth bound to it (bind_auth); the owner
            # is that auth's. ADK's session.user_id is never used as an owner.
            logger.debug(
                "[ADK] before_model: session=%s owner=%r", session_id, self.owner_id,
            )

            # Snapshot conversation-open state BEFORE _ensure_conversation
            # consumes it (that call adds session_id to _sessions_initialised).
            # This is the "first turn of the session" signal the context cadence
            # gate below keys on — read it here or it is always False. It also
            # gates _ensure_conversation, so the lifecycle setup and the
            # open-turn injection share a single first-turn decision. An
            # unbound session never opens: it records and reads nothing, and
            # its first turn after bind_auth is the open.
            is_conversation_open = (
                bool(session_id)
                and self._user_binding(session_id) is not None
                and session_id not in self._sessions_initialised
            )

            if is_conversation_open:
                # W2b — per-conversation config. Fire the on_conversation_start
                # hook (or read apply()-seeded config) BEFORE _ensure_conversation
                # so per-conversation config applies from creation.
                # is_conversation_open was snapshotted above, so the cadence
                # gates below stay stable for this turn.
                if self._on_conversation_start is not None or session_id in self._session_configs:
                    self._open_conversation_config(session_id, callback_context)
                await self._ensure_conversation(session_id)

            # W2c — per-conversation system-prompt override. Applied BEFORE the
            # memory injections below so a persona swap becomes the base the
            # [Cross-session context] block layers on top of (an override
            # replaces the agent's base instruction, it does not disable
            # memory). Runs every turn — the persona persists for the whole
            # conversation — and is idempotent within a turn.
            self._apply_system_prompt_override(llm_request)

            await self._inject_context_pack_list(
                llm_request, is_conversation_open, session_id,
            )

            await self._inject_memory_context(llm_request, session_id, is_conversation_open)

            if existing is not None:
                if inspect.iscoroutinefunction(existing):
                    await existing(callback_context, llm_request)
                else:
                    existing(callback_context, llm_request)

            self._on_before_model(callback_context, llm_request)
        return callback

    def wrap_after_model(self, existing: Callable | None = None) -> Callable:
        async def callback(callback_context: Any, llm_response: Any) -> Any:
            result = existing(callback_context, llm_response) if existing else None
            await self._on_after_model_async(callback_context, llm_response)
            return result
        return callback

    def wrap_before_tool(self, existing: Callable | None = None) -> Callable:
        def callback(tool: Any, args: dict[str, Any], tool_context: Any) -> Any:
            result = existing(tool, args, tool_context) if existing else None
            self._on_before_tool(tool, args, tool_context)
            return result
        return callback

    def wrap_after_tool(self, existing: Callable | None = None) -> Callable:
        def callback(tool: Any, args: dict[str, Any], tool_context: Any, tool_response: Any) -> Any:
            result = existing(tool, args, tool_context, tool_response) if existing else None
            self._on_after_tool(tool, args, tool_context, tool_response)
            return result
        return callback

    # ── Internal callback handlers ────────────────────────────────────────────

    async def _inject_memory_context(
        self, llm_request: Any, session_id: str | None, is_conversation_open: bool
    ) -> None:
        """Dispatch this turn's memory injection according to the resolved mode.

        Under ``context_mode="auto"`` the adapter seeds owner-scoped profile
        context once at conversation-open; under ``"manual"`` it seeds nothing.
        Resolved per-conversation (W2c) via ``_config_flag`` on the
        ``inject_at_open`` flag.
        """
        if self._should_inject_fast_context(is_conversation_open):
            await self._inject_fast_context(llm_request, session_id)

    def _inject_context(self, llm_request: Any, context: Any) -> None:
        """Prepend Beacon context to the system instruction in the LLM request.

        No marker guard: this relies on the fast-context cadence being
        open-only, and re-entrant before_model calls (after a tool result)
        are never conversation-open, so `_should_inject_fast_context` gates
        them out. If a future change lets fast context inject on non-open
        turns, add a marker guard here to stay idempotent.
        """
        try:
            config = getattr(llm_request, "config", None)
            if config is None:
                return
            current = getattr(config, "system_instruction", None) or ""
            # Extract just the entry text from userContext — skip contextId and metadata
            entries = []
            for item in (context.get("userContext") or []):
                entry = item.get("entry") if isinstance(item, dict) else None
                if entry:
                    entries.append(entry.strip())
            context_text = "\n\n".join(entries) if entries else str(context)
            config.system_instruction = f"[Cross-session context from Data Cloud]\n{context_text}\n\n{current}"
        except Exception as e:
            logger.warning(
                "[ADK] _inject_context failed: llm_request=%s: %s",
                type(llm_request).__name__, e,
            )

    async def _inject_context_pack_list(
        self,
        llm_request: Any,
        is_conversation_open: bool = False,
        session_id: str | None = None,
    ) -> None:
        """Fetches and injects this agent's authorized  CONTEXT PACK list into system instructions.

           The context-pack instruction (pinned per session, see
           :meth:`get_context_pack_instruction`) goes right before the list,
           unless the agent's own instruction already contains it.

           Caches the fetched CONTEXT PACK list as the agent's catalog
           (``_pack_catalog``, shared by every user), reused on later turns to
           assemble system instructions. Refetched, on the session's
           connection, at each session-start.

           This is a deterministic (not LLM-decided) call for the SDK once
           to inject the list of authorized context packs a given agent can utilize.
        """
        # The session's bound auth's connection (None: unbound or released).
        conn = self._conn_for_session(session_id)
        retrieval = conn.retrieval if conn is not None else None
        if is_conversation_open and retrieval is not None:
                try:
                    new_context_pack_list = await retrieval.get_context_pack_list(agent_id=self.agent_id)
                    new_context_pack_id_map = {}
                    new_pack_versions: dict[str, int] = {}
                    if new_context_pack_list is not None:
                        for pack in new_context_pack_list["contextPacks"]:
                            pack_id = pack["contextPackId"]
                            entry = {
                                "description": pack["description"],
                                "dataNeeds": [
                                    {
                                        "name": need["name"],
                                        "dataNeedDescription": need.get("description") or "",
                                        "parameters": need.get("parameters") or [],
                                    }
                                    for need in pack.get("dataNeeds") or []
                                ],
                            }
                            # Surface `version` to the LLM when the server
                            # reports one so it can echo it back on the call as
                            # ``context_pack_version`` and recover from
                            # ``version_expired``. Only int values are surfaced;
                            # ``null`` means the server has no revision for
                            # this pack and bool is an int subclass so both are
                            # guarded out. Leaking null/bool into the catalog
                            # block would satisfy the "entry includes a
                            # `version`" condition in
                            # CONTEXT_PACK_VERSION_GUIDANCE and make the LLM
                            # echo a value the SDK would then reject.
                            version = pack.get("version")
                            if isinstance(version, int) and not isinstance(version, bool):
                                entry["version"] = version
                                new_pack_versions[pack_id] = version
                            new_context_pack_id_map[pack_id] = entry
                    # One catalog per agent. A None fetch replaces it with an
                    # empty one; a failed fetch (below) keeps the previous one.
                    self._pack_catalog = _PackCatalog(
                        set(new_context_pack_id_map),
                        f"{CONTEXT_PACK_LIST_MARKER}\n{json.dumps(new_context_pack_id_map)}",
                        new_pack_versions,
                    )
                except Exception as e:
                    logger.warning(
                        "[ADK] _inject_context_pack_list failed: %s: %s",
                        type(e).__name__, e,
                    )
        # The instruction explains the catalog; with no packs it is only cost.
        catalog = self._pack_catalog
        instruction = None
        if catalog.ids:
            instruction = (
                await self.get_context_pack_instruction(session_id)
                if session_id else CONTEXT_PACK_INSTRUCTION
            )
        try:
            config = getattr(llm_request, "config", None)
            if config is None:
                return
            current = getattr(config, "system_instruction", None) or ""
            # Match the block header, not the instruction's quoted mention
            # of the marker, so a prompt that already carries the
            # instruction still gets the catalog.
            if f"{_CONTEXT_PACK_LIST_MARKER}\n" in current:
                return
            parts = [current] if current else []
            if instruction and not self._context_pack_prompt.present_in(current, instruction):
                parts.append(instruction)
            parts.append(catalog.block)
            config.system_instruction = "\n\n".join(parts)
        except Exception as e:
            logger.warning(
                "[ADK] pack catalog not applied to llm_request: %s: %s",
                type(e).__name__, e,
            )

    async def _inject_fast_context(self, llm_request: Any, session_id: str | None) -> None:
        """Fetch fast (profile) context for the current owner and inject it.

        Extracted from ``wrap_before_model`` so the callback stays under the
        cognitive-complexity budget. Best-effort: any failure is swallowed so a
        memory read never blocks the turn. A session with no bound auth has
        no owner to read for, so nothing is injected.
        """
        if self._user_binding(session_id) is None:
            return
        try:
            context = await self.get_context()
            # Beacon registers the conversation/participant asynchronously (the
            # create/participants POSTs return 202), so the FIRST fast-context GET
            # at conversation-open can race that registration and come back empty
            # even when the owner does have profile context. Optionally retry with a
            # short backoff when we got nothing back, so a transient empty self-heals
            # before the model runs.
            #
            # DEFAULT 0 RETRIES (single call): an integrating app may wire its OWN
            # smarter empty-context fallback into get_context() (e.g. a GET-then-seed
            # fallback), which both catches the race AND covers owners that genuinely
            # lack profile context — so re-firing the SAME empty GET here would be
            # redundant and only add latency (each retry sleeps BACKOFF_S). An owner
            # with no context otherwise burns N+1 identical empty GETs. Set
            # FAST_CONTEXT_OPEN_RETRIES>0 to re-enable blind retries.
            _FAST_CONTEXT_OPEN_RETRIES = int(os.environ.get("FAST_CONTEXT_OPEN_RETRIES", "0"))
            _FAST_CONTEXT_OPEN_BACKOFF_S = float(os.environ.get("FAST_CONTEXT_OPEN_BACKOFF_S", "1.2"))
            attempts = 1
            while (
                not (context and context.get("userContext"))
                and attempts <= _FAST_CONTEXT_OPEN_RETRIES
            ):
                await asyncio.sleep(_FAST_CONTEXT_OPEN_BACKOFF_S)
                context = await self.get_context()
                attempts += 1
            logger.info(
                "[ADK] get_context: owner=%r session_id=%r → has_context=%s (attempts=%d)",
                self.owner_id,
                session_id,
                bool(context and context.get("userContext")),
                attempts,
            )
            if context:
                self._inject_context(llm_request, context)
        except Exception as e:
            logger.warning("[ADK] _inject_fast_context failed: %s", e)

    def _apply_system_prompt_override(self, llm_request: Any) -> None:
        """Replace the base system instruction with a per-conversation override (W2c).

        When the current turn's conversation config carries
        ``system_prompt_override`` (set via :meth:`hooks` / :meth:`apply`), swap
        the request's base system instruction for it. Applied before the memory
        injections in ``wrap_before_model``, so ``[Cross-session context]`` /
        ``[Context guidance]`` prepend on top of the override rather than the
        agent's original prompt — an override changes the persona, it does not
        turn memory off.

        Idempotent within a turn without polluting the prompt: after the memory
        block prepends, the override becomes a *suffix* of the instruction, so a
        re-entrant before_model (after a tool result on the same turn) detects
        the override is already present (``override in current``) and skips —
        preserving the memory block a prior before_model already layered on top,
        with no visible marker added to the persona. Best-effort: an unexpected
        request shape is left untouched. No-op when no override is configured for
        this conversation.
        """
        sid = _current_session_id.get()
        if sid is None:
            return
        cfg = self._session_configs.get(sid)
        if not cfg:
            return
        override = cfg.get("system_prompt_override")
        if not override:
            return
        try:
            config = getattr(llm_request, "config", None)
            if config is None:
                return
            current = getattr(config, "system_instruction", None) or ""
            if override in current:
                return  # already applied this turn — don't clobber memory blocks
            config.system_instruction = override
        except Exception as e:
            logger.warning(
                "[ADK] system_prompt_override not applied: llm_request=%s: %s",
                type(llm_request).__name__, e,
            )

    def _on_before_model(self, callback_context: Any, llm_request: Any) -> None:
        session_id = self._get_session_id(callback_context)
        if not session_id:
            return

        # Decide whether this is a genuinely new turn or a re-entrant
        # before_model call (ADK re-enters after each tool result within the
        # same turn). ADK stamps one invocation_id per turn and reuses it
        # across those re-entries, so it is the authoritative boundary.
        invocation_id = self._get_invocation_id(callback_context)
        current_inv = self._invocation_ids.get(session_id)

        if invocation_id is not None and invocation_id == current_inv:
            # Same invocation → genuine re-entry within this turn → skip.
            return
        if invocation_id is None and session_id in self._interaction_ids:
            # Legacy ADK without invocation_id: fall back to the original
            # "already mid-turn" heuristic. This path can't distinguish a
            # re-entry from a new turn after an aborted one — the modern
            # invocation_id path below is what fixes that.
            return

        # New turn. If prior per-turn state lingers, the previous turn aborted
        # before reaching turn-end (e.g. it raised after a tool call). Detach
        # and flush that buffer NOW — synchronously, before this turn re-seeds
        # the buffer — so its records are neither dropped nor appended-into and
        # cross-attributed to this new turn's interaction_id.
        if session_id in self._interaction_ids:
            self._salvage_aborted_turn(session_id)

        if invocation_id is not None:
            self._invocation_ids[session_id] = invocation_id

        self._interaction_ids[session_id] = str(uuid4())
        self._buffers.setdefault(session_id, [])

        user_text = self._extract_user_message(llm_request)
        if user_text:
            self._buffer(session_id, Record(
                event_id=self._next_event_id(session_id, "msg"),
                session_id=session_id,
                agent_id=self.agent_id,
                event_type="user_message",
                category="Message",
                interaction_id=self._interaction_ids[session_id],
                participant_id=self._owner_for_session(session_id),
                content=user_text,
                variable=None,
                metadata={"source": "before_model_callback"},
                timestamp=datetime.now(tz=timezone.utc),
            ))

    def _on_before_tool(self, tool: Any, args: dict, tool_context: Any) -> None:
        session_id = self._get_session_id_from_tool_context(tool_context)
        if not session_id:
            return

        self._tool_start_times[f"{session_id}:{tool.name}"] = time()
        self._buffer(session_id, Record(
            event_id=self._next_event_id(session_id, "step"),
            session_id=session_id,
            agent_id=self.agent_id,
            event_type="tool_call",
            category="Trace",
            interaction_id=self._interaction_ids.get(session_id, str(uuid4())),
            participant_id=self._agent_participant_id,
            content=None,
            variable={"Name": tool.name, "InputValueText": json.dumps(args, default=str)},
            metadata={"source": "before_tool_callback"},
            timestamp=datetime.now(tz=timezone.utc),
        ))

    def _on_after_tool(self, tool: Any, _args: dict[str, Any], tool_context: Any, tool_response: Any) -> None:
        session_id = self._get_session_id_from_tool_context(tool_context)
        if not session_id:
            return

        start = self._tool_start_times.pop(f"{session_id}:{tool.name}", None)
        duration_ms = int((time() - start) * 1000) if start else 0
        output = tool_response if isinstance(tool_response, str) else json.dumps(tool_response, default=str)

        self._buffer(session_id, Record(
            event_id=self._next_event_id(session_id, "step"),
            session_id=session_id,
            agent_id=self.agent_id,
            event_type="tool_result",
            category="Trace",
            interaction_id=self._interaction_ids.get(session_id, str(uuid4())),
            participant_id=self._agent_participant_id,
            content=None,
            variable={"Name": tool.name, "OutputValueText": output[:2000]},
            metadata={"source": "after_tool_callback", "duration_ms": duration_ms},
            timestamp=datetime.now(tz=timezone.utc),
        ))

    # ── Turn lifecycle ────────────────────────────────────────────────────────

    def _salvage_aborted_turn(self, session_id: str) -> None:
        """Flush a previous turn's buffer that never reached turn-end.

        The prior turn aborted (raised) after buffering records but before
        ``_on_turn_end`` fired, so its per-turn state lingered. Detach that
        state NOW — before the new turn re-seeds the buffer — so the aborted
        turn's records are neither silently dropped nor appended-into and
        cross-attributed to the new turn's ``interaction_id``.

        Best-effort: when a loop is running (the production path — this runs
        inside the async ``wrap_before_model`` callback) it schedules a tracked
        background flush of the salvaged records (which already carry the
        aborted turn's own ``interaction_id``); with no running loop (a direct
        sync/test call) it still clears the state so the new turn starts clean.
        ``_event_seq`` is deliberately NOT reset — it stays monotonic across the
        whole session so salvaged and new-turn event_ids never collide.
        """
        records = list(self._buffers.pop(session_id, []))
        self._interaction_ids.pop(session_id, None)
        self._invocation_ids.pop(session_id, None)
        if not records:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            task = loop.create_task(self._async_ingest(session_id, records))
            self._flush_tasks.add(task)
            task.add_done_callback(self._flush_tasks.discard)
        else:
            logger.warning(
                "[ADK] aborted turn for session %s left %d buffered record(s) "
                "with no running loop to flush them; dropping to keep them from "
                "cross-attributing to the next turn.",
                session_id, len(records),
            )

    def _take_turn(self, session_id: str) -> list[Record]:
        """Detach and return ``session_id``'s buffered turn."""
        records = list(self._buffers.pop(session_id, []))
        self._interaction_ids.pop(session_id, None)
        self._invocation_ids.pop(session_id, None)
        return records

    async def _on_turn_end_async(self, session_id: str) -> None:
        """Async path — awaits ingest so records are flushed before the turn returns."""
        records = self._take_turn(session_id)
        if not records:
            return
        await self._async_ingest(session_id, records)

    async def _on_after_model_async(self, callback_context: Any, llm_response: Any) -> None:
        """Buffer the model's response; on the final response, end the turn.

        Awaits the turn-end ingest directly so records are flushed before the
        turn returns.
        """
        session_id = self._get_session_id(callback_context)
        if not session_id:
            return

        # SSE streaming calls this for every partial chunk too; ADK follows
        # them with one complete response, so record (and end the turn) on that.
        if getattr(llm_response, "partial", None) is True:
            return

        text = self._extract_response_text(llm_response)
        thought = self._extract_response_text(llm_response, thoughts=True)
        is_tool_call = self._is_tool_call(llm_response)
        interaction_id = self._interaction_ids.get(session_id, str(uuid4()))

        # Thoughts, and any text sent with a tool call ("Let me look that
        # up…"), are agent_reasoning Traces. Only the final reply (no tool
        # call) is an agent_response Message.
        records: list[Record] = []

        def reasoning(step: str) -> Record:
            return Record(
                event_id=self._next_event_id(session_id, "step"),
                session_id=session_id,
                agent_id=self.agent_id,
                event_type="agent_reasoning",
                category="Trace",
                interaction_id=interaction_id,
                participant_id=self._agent_participant_id,
                content=None,
                variable={"OutputValueText": step},
                metadata={"source": "after_model_callback"},
                timestamp=datetime.now(tz=timezone.utc),
            )

        if thought:
            records.append(reasoning(thought))
        if text and is_tool_call:
            records.append(reasoning(text))
        elif text:
            records.append(Record(
                event_id=self._next_event_id(session_id, "msg"),
                session_id=session_id,
                agent_id=self.agent_id,
                event_type="agent_response",
                category="Message",
                interaction_id=interaction_id,
                participant_id=self._agent_participant_id,
                content=text,
                variable=None,
                metadata={"source": "after_model_callback"},
                timestamp=datetime.now(tz=timezone.utc),
            ))
        if records:
            # One model call's tokens, counted once: on its last record.
            last = records[-1]
            records[-1] = last.model_copy(update={
                "metadata": {**last.metadata, **self._extract_tokens(llm_response)},
            })
        for record in records:
            self._buffer(session_id, record)
        if not is_tool_call:
            await self._on_turn_end_async(session_id)
            # The turn is over: stop task-scoped reads (owner_id, get_context
            # without auth=, tools) from resolving to this session after it.
            # Not reset with a token in before_model, because the turn's tools
            # and this callback read it later in the same task.
            if _current_session_id.get() == session_id:
                _current_session_id.set(None)

    async def _async_ingest(
        self, session_id: str, records: list[Record], *, conn: Connection | None = None
    ) -> None:
        mgr = self._manager_for(session_id, conn=conn)
        if mgr is None:
            if self._user_binding(session_id) is None:
                logger.warning(
                    "[ADK] dropped %d record(s) for session %s: no auth is bound "
                    "to it (call bind_auth before the turn)",
                    len(records), session_id,
                )
            elif conn is None and self._conn_for_session(session_id) is None:
                logger.warning(
                    "[ADK] dropped %d record(s) for session %s: its auth's "
                    "connection is closed (bind_auth a new auth before the turn)",
                    len(records), session_id,
                )
            return
        self._mark_written(session_id)
        try:
            await mgr.ingest(records)
            # ingest() delivers on a fire-and-forget background task. An
            # environment that suspends the event loop the instant the HTTP
            # response returns (e.g. Cloud Run's request-scoped CPU) would never
            # let that task complete, so entries would never reach Beacon — the
            # conversation is created but stays empty (unlistable / 404 on
            # resume). Await the pending delivery NOW, while the turn's request
            # still holds CPU, so entries land.
            await mgr.flush()
        except Exception:
            logger.exception("Failed to ingest turn records to Beacon")

    # ── Multi-session lifecycle ───────────────────────────────────────────────

    async def _ensure_conversation(self, session_id: str) -> None:
        """Set up the Beacon conversation/session lifecycle for a new ADK session.

        Each ADK session gets a fresh conversation_id = session_id, matching the
        convention used by the LangGraph and Claude adapters. Cross-session memory
        will work once Beacon's owner-level context cache is fixed on the server side.

        Best-effort — never raises. A session with no bound auth (or a released
        one) is left unmarked, so its first turn after :meth:`bind_auth` still
        opens the conversation. Otherwise marks it initialised so this runs
        once per session (and connection).
        """
        mgr = self._manager_for(session_id)
        if mgr is None:
            return
        self._sessions_initialised.add(session_id)
        self._mark_written(session_id)
        try:
            await mgr.create_session(session_id)
            logger.debug("_ensure_conversation: conv=%s session=%s owner=%s",
                         session_id, session_id, self.owner_id)
        except Exception as e:
            logger.warning("[ADK] _ensure_conversation failed (best-effort): %s", e)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _buffer(self, session_id: str, record: Record) -> None:
        self._buffers.setdefault(session_id, []).append(record)

    def _next_event_id(self, session_id: str, prefix: str) -> str:
        """Mint a deterministic, per-session-monotonic event_id.

        ``f"{prefix}-{session_id}-{seq}"`` where ``seq`` increments per event
        within the session. Stable across a re-read of the same source (a fresh
        adapter restarts at 0 and reproduces the same ids) — the contract the
        previous ``uuid4().hex[:8]`` ids violated. Local only; not sent to Beacon.
        """
        seq = self._event_seq.get(session_id, 0)
        self._event_seq[session_id] = seq + 1
        return f"{prefix}-{session_id}-{seq}"

    def _get_invocation_id(self, callback_context: Any) -> str | None:
        """Best-effort read of ADK's per-turn invocation id.

        ADK stamps one ``invocation_id`` per turn and reuses it across the
        re-entrant before_model calls of that turn, so it is the authoritative
        new-turn signal. Returns ``None`` when the attribute is absent (older
        ADK), and callers fall back to the legacy heuristic.
        """
        return getattr(callback_context, "invocation_id", None)

    def _get_session_id(self, callback_context: Any) -> str | None:
        session = getattr(callback_context, "session", None)
        if session is not None:
            return getattr(session, "id", None)
        return getattr(callback_context, "session_id", None)

    def _get_session_id_from_tool_context(self, tool_context: Any) -> str | None:
        session = getattr(tool_context, "session", None)
        if session is not None:
            return getattr(session, "id", None)
        return getattr(tool_context, "session_id", None)

    def _extract_user_message(self, llm_request: Any) -> str:
        try:
            for content in reversed(llm_request.contents or []):
                if getattr(content, "role", None) == "user":
                    parts = getattr(content, "parts", None) or []
                    texts = [p.text for p in parts if getattr(p, "text", None)]
                    if texts:
                        return " ".join(texts)
        except (AttributeError, KeyError, TypeError) as e:
            logger.warning(
                "[ADK] _extract_user_message: %s on %s: %s",
                type(e).__name__, type(llm_request).__name__, e,
            )
            return ""
        return ""

    def _extract_response_text(self, llm_response: Any, *, thoughts: bool = False) -> str:
        """The response's visible text, or (``thoughts=True``) its thought parts.

        Gemini marks thinking parts with ``part.thought is True``; they are
        reasoning, not text shown to the user.
        """
        try:
            if llm_response.content and llm_response.content.parts:
                return "".join(
                    p.text for p in llm_response.content.parts
                    if getattr(p, "text", None)
                    and (getattr(p, "thought", None) is True) == thoughts
                )
        except (AttributeError, KeyError, TypeError) as e:
            logger.warning(
                "[ADK] _extract_response_text: %s on %s: %s",
                type(e).__name__, type(llm_response).__name__, e,
            )
            return ""
        return ""

    def _is_tool_call(self, llm_response: Any) -> bool:
        try:
            return bool(
                llm_response.content and llm_response.content.parts and
                any(
                    hasattr(p, "function_call") and p.function_call
                    for p in llm_response.content.parts
                )
            )
        except (AttributeError, KeyError, TypeError) as e:
            logger.warning(
                "[ADK] _is_tool_call: %s on %s: %s",
                type(e).__name__, type(llm_response).__name__, e,
            )
            return False

    def _extract_tokens(self, llm_response: Any) -> dict:
        try:
            if llm_response.usage_metadata:
                return {
                    "prompt_tokens": llm_response.usage_metadata.prompt_token_count or 0,
                    "output_tokens": llm_response.usage_metadata.candidates_token_count or 0,
                }
        except Exception as e:
            logger.warning(
                "[ADK] _extract_tokens failed on %s: %s",
                type(llm_response).__name__, e,
            )
        return {}
