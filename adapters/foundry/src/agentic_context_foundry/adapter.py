# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Microsoft Agent Framework adapter for the Agentic Context SDK.
"""
from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import logging
import warnings
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from agentic_context import (
    CONTEXT_PACK_INSTRUCTION,
    CONTEXT_PACK_LIST_MARKER,
    CONTEXT_PACK_TIMEOUT_S,
    AsyncSessionManager,
    Capabilities,
    Record,
)
from agentic_context._connections import (
    AdapterConnections,
    Connection,
    PerCallAuth,
    check_owner_id,
    check_session_owner,
    known_owner,
    owner_of,
    require_auth,
    user_auth,
)
from agentic_context.auth import UserContextAuth
from agentic_context.retrieval import (
    CONTEXT_PACK_VERSION_GUIDANCE,
    SessionPrompt,
    context_pack_params,
    patch_pack_version_in_catalog,
    version_mismatch_entry,
)

from .transformer import RecordTransformer

logger = logging.getLogger(__name__)

_SDK_MODULE = "agent_framework"
_NAME = "FoundryAdapter"


@dataclass
class _PackCatalog:
    """This agent's context-pack catalog (fetched on each session open).

    ``pack_ids`` is the authorized contextPackIds, ``block`` the rendered
    catalog appended to the instructions, ``versions`` pack-id → integer
    version from the last refresh (the pack tool pins it when the model omits
    ``context_pack_version``).
    """

    pack_ids: set[str] = field(default_factory=set)
    block: str = f"{CONTEXT_PACK_LIST_MARKER}\n{{}}"
    versions: dict[str, int] = field(default_factory=dict)


def session_messages(session: Any) -> list[Any]:
    """Read conversation history from MAF ``AgentSession.state``.

    Default ``InMemoryHistoryProvider`` stores messages at
    ``state['in_memory']['messages']`` (the provider ``source_id`` namespace).
    ``state['messages']`` is only a fallback for tests and manually populated
    sessions.
    """
    state = getattr(session, "state", None) or {}
    if not isinstance(state, dict):
        return []
    in_memory = state.get("in_memory")
    if isinstance(in_memory, dict) and "messages" in in_memory:
        return list(in_memory.get("messages") or [])
    top = state.get("messages")
    if top:
        return list(top)
    return []

_SDK_INSTALL_HINT = "pip install agent-framework-foundry"

# FoundryContextProvider.source_id (its AgentSession.state namespace).
_SOURCE_ID = "agentic_context"


# Beacon ``AiAgentParticipant`` label for this runtime. Without it
# every agent lands under the SDK
# default "Custom" and analytics can't tell the frameworks apart.
_AGENT_PARTICIPANT_VARIABLE = {
    "AiAgentType": "MicrosoftAgentFramework",
    "AiAgentVersionApiName": "v1",
    "AiAgentTemplateApiName": "default",
}

def _owner_or_none(auth: Any) -> str | None:
    """``auth``'s owner if it is a per-call auth whose owner is known; no network."""
    try:
        return known_owner(require_auth(auth, _NAME))
    except ValueError:
        return None


def _require_sdk(method: str) -> None:
    try:
        importlib.import_module(_SDK_MODULE)
    except ImportError as exc:
        raise ImportError(
            f"FoundryAdapter.{method}() requires the Microsoft Foundry SDK, which is "
            f"not installed. Install it with:\n\n    {_SDK_INSTALL_HINT}\n"
        ) from exc


class FoundryAdapter:
    """Microsoft Agent Framework adapter — Records in, Beacon out.

    Always seeds FAST context once per ``session_id`` (and owner) on the first
    ``stream`` / ``run``, always registers the two function tools
    (``recall_customer_context``, ``get_context_pack``), and always ingests at
    the end of the turn.

    One instance serves every user and holds no credentials. Every Beacon
    call takes a per-call ``auth=`` (directly, or through the session's
    binding, :meth:`bind_auth`):

    - a signed-in user's ``UserContextAuth``: owner = ``auth.user_id``; an
      ``owner_id=`` passed too must match;
    - one end user's ``ContextAuth(..., aid=, xid=)`` or ``ApiKeyAuth(...,
      aid=, xid=)``: owner = ``auth.xid``; an ``owner_id=`` passed too is
      ignored.

    Each auth gets its own connection, opened on its first call and kept
    until the app calls :meth:`release` with it (when that user is done, not
    per conversation). One session serves one owner: the first call on a
    session records its owner, and a call on it with another owner's auth
    raises ``ValueError`` (the same owner with a new auth, e.g. after signing
    in again, is fine). :meth:`end_session` forgets one session (auths stay
    open); :meth:`close` closes everything.

    The context-pack catalog is per agent: one catalog per adapter, shared by
    every user, refetched on each session open on that user's connection.

    ``owner_type`` overrides every auth's ``default_owner_type``.

    ``agent_participant_variable`` is a full-override for Beacon's
    ``AiAgentParticipant`` label. Defaults to
    ``AiAgentType="MicrosoftAgentFramework"`` + the adapter's ``agent_id``.
    """

    capabilities = Capabilities(working=True, persistent=False)

    def __init__(
        self,
        agent_id: str,
        *,
        dataspace: str = "default",
        owner_type: str | None = None,
        agent_participant_variable: dict[str, Any] | None = None,
    ) -> None:
        self.agent_id = agent_id
        # Full-override for Beacon's AiAgentParticipant block; None = this
        # runtime's label (see _resolve_agent_participant_variable).
        self._agent_participant_variable = (
            dict(agent_participant_variable) if agent_participant_variable is not None else None
        )
        if not agent_id:
            raise ValueError("FoundryAdapter requires agent_id")
        if importlib.util.find_spec(_SDK_MODULE) is None:
            warnings.warn(
                f"{_SDK_MODULE} is not installed. FoundryAdapter.stream(), run(), "
                f"snapshot(), and tools will fail until you install it:\n\n"
                f"    {_SDK_INSTALL_HINT}\n\n"
                "get_context / ingest still work without it.",
                stacklevel=2,
            )
        self._dataspace = dataspace
        self._closed = False
        self._lock: asyncio.Lock | None = None
        # One manager per (session_id, owner, connection key).
        self._sessions: dict[tuple[str, str, str], AsyncSessionManager] = {}
        self._agent_sessions: dict[str, Any] = {}
        # (session_id, owner) pairs whose first turn has seeded context.
        self._seeded: set[tuple[str, str]] = set()
        # This agent's context-pack catalog (see _PackCatalog). One per
        # adapter by design: the catalog depends only on agent_id, not on
        # which user's connection fetched it.
        self._pack_catalog = _PackCatalog()
        # Server-side context_pack_instruction prompt, fetched on
        # a session's first run and pinned for that session.
        self._context_pack_prompt = SessionPrompt(CONTEXT_PACK_INSTRUCTION)
        # Per-session turn capture (transformer + middleware). Kept off
        # AgentSession.state so to_dict()/durable stores stay JSON-native.
        self._captures: dict[str, dict[str, Any]] = {}
        # Managers of a released user's connection that an in-flight turn still
        # holds: closed once that turn has delivered its records.
        self._close_after_turn: set[AsyncSessionManager] = set()
        # Sessions whose turn :meth:`stream` drives: it ends the turn, after
        # the provider's after_run delivered it.
        self._streaming: set[str] = set()

        # session_id → the per-call auth it runs on (bind_auth, or run/stream
        # with auth=). Kept here, never in AgentSession.state, which Agent
        # Framework may serialize. Routing only: the app still owns the auth
        # (release(auth) drops its bindings; end_session drops the session's).
        self._session_auths: dict[str, PerCallAuth] = {}
        # session_id → the auth= passed to the stream() in flight for it. The
        # turn runs on this one even if the binding changes or is dropped
        # before the provider's before_run reads it.
        self._turn_auths: dict[str, PerCallAuth] = {}
        # session_id → the owner_id= passed to the stream() in flight for it
        # (checked against the turn's auth in before_run). Never written to
        # AgentSession.state, so it can't outlive the turn in a stored session.
        self._turn_owner_ids: dict[str, str] = {}
        # session_id → the one owner it serves (recorded on first use; see the
        # class doc). Survives release(auth): a signed-in-again user keeps
        # their sessions, another owner never takes them. end_session forgets.
        self._session_owners: dict[str, str] = {}

        # One connection per per-call auth, open until release(auth). The
        # adapter keeps no session → owner memory.
        self._conns = AdapterConnections(
            _NAME,
            use_async=True,
            dataspace=dataspace,
            owner_type=owner_type,
            on_close=self._close_connection_managers,
        )
        self._users = self._conns.users

    def _ensure_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    def _guard_open(self) -> None:
        if self._closed or self._conns.closed:
            raise RuntimeError(f"{_NAME} is closed")

    # ─── connections ─────────────────────────────────────────────────

    async def _resolve_call(
        self,
        session_id: str | None,
        owner_id: str | None,
        auth: PerCallAuth | None,
    ) -> tuple[str, Connection]:
        """``(owner, connection)`` for one call; see :meth:`AdapterConnections.resolve`.

        A call on a session records its owner on first use; another owner's
        call on it raises ``ValueError`` (one session, one owner).
        """
        self._guard_open()
        _, owner, conn = await self._conns.resolve(session_id, owner_id, auth)
        if session_id:
            # Check and record with no await in between: two first calls with
            # different owners can't both claim the session.
            check_session_owner(session_id, self._session_owners.get(session_id), owner, _NAME)
            self._session_owners[session_id] = owner
        return owner, conn

    async def _connection_for_call(self, auth: PerCallAuth | None) -> Connection | None:
        """The connection an owner-less read runs on (``None``: no ``auth=``)."""
        self._guard_open()
        return await self._conns.read_connection(auth)

    async def _close_connection_managers(self, conn: Connection) -> None:
        """on_close: close the session managers built on ``conn``.

        A turn in flight on it keeps its manager until the turn has delivered
        its records (:meth:`_end_turn`); the rest close now.
        """
        async with self._ensure_lock():
            keys = [k for k in self._sessions if k[2] == conn.key]
            managers = [self._sessions.pop(k) for k in keys]
        in_flight = {
            id(c["manager"]) for c in self._captures.values()
            if c.get("conn") is conn and c.get("manager") is not None
        }
        later = [m for m in managers if id(m) in in_flight]
        self._close_after_turn.update(later)
        await self._close_managers([m for m in managers if id(m) not in in_flight])

    async def end_session(self, session_id: str) -> None:
        """Forget ``session_id`` once its conversation is over.

        Closes the session's managers and drops its per-session state (its
        owner and auth binding — the auth itself stays open, see
        :meth:`release` —, stored ``AgentSession``, seed and prompt caches,
        turn counter), so a later turn on the session starts fresh. A turn
        still running on the session keeps its manager until it has delivered
        (:meth:`_end_turn` closes it then). Local cleanup only — no Beacon
        call; the conversation stays retrievable. Call it from long-running
        servers so per-session state doesn't accumulate. Unknown sessions are
        a no-op.
        """
        async with self._ensure_lock():
            managers = self._forget_session(session_id)
        await self._close_managers(managers)

    def _forget_session(self, session_id: str) -> list[AsyncSessionManager]:
        """Drop ``session_id``'s state; return the managers to close now."""
        self._session_auths.pop(session_id, None)
        self._session_owners.pop(session_id, None)
        self._agent_sessions.pop(session_id, None)
        # ``_streaming`` is left alone: stream() owns it (adds, and discards in
        # its finally), and may be mid-setup with no capture yet.
        capture = self._captures.get(session_id)
        self._seeded.difference_update([k for k in self._seeded if k[0] == session_id])
        self._context_pack_prompt.forget(session_id)
        keys = [k for k in self._sessions if k[0] == session_id]
        managers = [self._sessions.pop(k) for k in keys]
        in_turn = capture.get("manager") if capture is not None else None
        if in_turn is not None and any(m is in_turn for m in managers):
            self._close_after_turn.add(in_turn)
            managers = [m for m in managers if m is not in_turn]
        return managers

    async def _close_managers(self, managers: list[AsyncSessionManager]) -> None:
        for manager in managers:
            try:
                await manager.close()
            except Exception:
                logger.exception("[Foundry] manager.close failed")

    async def bind_auth(self, session_id: str, auth: PerCallAuth) -> None:
        """Run ``session_id`` on ``auth``'s connection.

        :meth:`run` / :meth:`stream` with ``auth=`` do this for you. Call it
        yourself before a direct ``agent.run(..., session=...)`` on an agent
        that has :meth:`context_provider` attached: the provider then runs
        that session's turns, recall and tools on ``auth``'s connection, with
        the owner = ``auth.user_id`` (``UserContextAuth``) or ``auth.xid``
        (``ContextAuth`` / ``ApiKeyAuth``). One agent and one provider serve
        every user. Repeat calls are cheap; a new auth of the session's owner
        (e.g. after signing in again) replaces the old one.

        Raises ``ValueError`` when ``session_id`` already belongs to another
        owner (one session, one owner; the binding is left as it was), and
        ``RuntimeError`` for an auth already passed to :meth:`release`.
        """
        await self._bind(session_id, auth, None)

    async def _bind(
        self, session_id: str, auth: Any, owner_id: str | None,
    ) -> PerCallAuth:
        """Validate ``auth`` (and ``owner_id``) for ``session_id``, then bind.

        Every check runs before the binding changes, so a refused call leaves
        the session's binding as it was.
        """
        user = require_auth(auth, _NAME)
        if not session_id:
            raise ValueError(f"{_NAME}: session_id is required")
        await self._resolve_call(session_id, owner_id, user)
        self._session_auths[session_id] = user
        return user

    def _bound_auth(self, session_id: str | None) -> PerCallAuth | None:
        """The auth ``session_id`` is bound to, if any."""
        return self._session_auths.get(session_id) if session_id else None

    async def release(self, auth: PerCallAuth) -> None:
        """Close ``auth``'s connection once its user is done (e.g. on sign-out).

        Final: the app calls this when the auth's end user is done, not per
        conversation. Closes the session managers built on it and drops the
        sessions bound to it. ``auth`` is done for this adapter: tools,
        providers and calls that still hold it raise; a user who comes back
        passes a new auth (or calls :meth:`bind_auth` with it).
        Unknown auths and repeat calls are no-ops.
        """
        for sid in [sid for sid, a in self._session_auths.items() if a is auth]:
            del self._session_auths[sid]
        await self._users.release(auth)

    def _resolve_agent_participant_variable(self) -> dict[str, Any]:
        """Beacon ``AiAgentParticipant`` block for a new manager: the caller's
        full-override if given, else this runtime's label + ``agent_id``.
        Resolved per manager, not at construction, so a late-bound
        ``agent_id`` is picked up."""
        if self._agent_participant_variable is not None:
            return dict(self._agent_participant_variable)
        return {**_AGENT_PARTICIPANT_VARIABLE, "AiAgentApiName": self.agent_id}

    async def _manager(
        self, session_id: str, owner: str, conn: Connection, *, read: bool = False,
    ) -> AsyncSessionManager:
        """The manager for ``(session_id, owner, conn)``, built on first use.

        A read (``read=True``) uses an existing manager, else gets one that
        isn't kept, so reads alone never grow the cache.
        Raises ``RuntimeError`` for a user connection released meanwhile (e.g.
        while this call waited for the lock): it is never reopened.
        """
        self._guard_open()
        async with self._ensure_lock():
            self._guard_open()
            if conn.closed or not self._users.is_live(conn.key, conn):
                raise RuntimeError(
                    f"{_NAME}: this connection was released or the adapter closed"
                )
            key = (session_id, owner, conn.key)
            existing = self._sessions.get(key)
            if existing is not None:
                return existing
            manager = AsyncSessionManager(
                conn.ingest,
                agent_id=self.agent_id,
                owner_id=owner,
                owner_type=conn.owner_type,
                session_id=session_id,
                retrieval_client=conn.retrieval,
                agent_participant_variable=self._resolve_agent_participant_variable(),
            )
            if not read:
                self._sessions[key] = manager
            return manager

    async def _claim_seed(self, session_id: str, owner: str) -> bool:
        async with self._ensure_lock():
            if (session_id, owner) in self._seeded:
                return False
            self._seeded.add((session_id, owner))
            return True

    def _check_no_turn_running(self, session_id: str) -> None:
        """Refuse a second turn on ``session_id`` while one is running.

        A session runs one turn at a time (it has one capture). A turn left by
        a run that never finished (its task is done, or it is this task's) is
        not running: the next turn ends it.
        """
        capture = self._captures.get(session_id)
        task = capture.get("task") if capture is not None else None
        if task is not None and task is not asyncio.current_task() and not task.done():
            raise RuntimeError(
                f"{_NAME}: a turn is already running on session {session_id!r}; "
                "a session runs one turn at a time"
            )

    def _begin_turn(self, session_id: str, capture: dict[str, Any]) -> None:
        """Record ``capture`` as ``session_id``'s turn in flight (this task's)."""
        capture["task"] = asyncio.current_task()
        self._captures[session_id] = capture

    async def _deliver_turn(self, capture: dict[str, Any], records: list[Record]) -> None:
        """Ingest a turn's records on the manager the turn started on."""
        manager: AsyncSessionManager | None = capture.get("manager")
        if records and manager is not None:
            await manager.ingest(records)
            await manager.flush()

    async def _end_turn(
        self, session_id: str, records: list[Record] | None = None,
    ) -> None:
        """End ``session_id``'s turn in flight: deliver ``records`` on its manager.

        The manager is the one the turn started on, so a user released
        mid-turn still gets that turn's records written; that manager is then
        closed. Delivery errors propagate after the turn is ended.
        """
        capture = self._captures.pop(session_id, None)
        if capture is None:
            return
        manager: AsyncSessionManager | None = capture.get("manager")
        try:
            await self._deliver_turn(capture, records or [])
        finally:
            if manager is not None and manager in self._close_after_turn:
                self._close_after_turn.discard(manager)
                await self._close_managers([manager])

    async def start_session(
        self,
        session_id: str,
        *,
        owner_id: str | None = None,
        title: str = "",
        auth: PerCallAuth | None = None,
    ) -> dict[str, str]:
        """Optional eager Beacon lifecycle. ``stream`` does not require it."""
        owner, conn = await self._resolve_call(session_id, owner_id, auth)
        manager = await self._manager(session_id, owner, conn)
        try:
            result = await manager.create_session(session_id, title=title)
        except Exception:
            logger.warning(
                "[Foundry] start_session: owner=%r session_id=%r outcome=denied",
                owner, session_id,
            )
            raise
        logger.info(
            "[Foundry] start_session: owner=%r session_id=%r outcome=success",
            owner, session_id,
        )
        return result

    async def get_context(
        self,
        session_id: str | None = None,
        *,
        owner_id: str | None = None,
        auth: PerCallAuth | None = None,
    ) -> dict[str, Any] | None:
        """FAST profile read. Best-effort — ``None`` when the read fails.

        Runs on ``auth``'s connection (required); the owner is the auth's
        (see the class doc). A misrouted call (no ``auth=``, a released auth,
        an ``owner_id=`` that doesn't match a ``UserContextAuth``) raises.
        """
        if not session_id:
            return None
        owner, conn = await self._resolve_call(session_id, owner_id, auth)
        try:
            manager = await self._manager(session_id, owner, conn, read=True)
            payload = await manager.get_context()
        except Exception as exc:
            logger.warning("[Foundry] get_context failed (best-effort): %s", exc)
            return None
        return payload

    async def recall_customer_context(
        self,
        *,
        session_id: str | None = None,
        owner_id: str | None = None,
        topic: str = "",
        auth: PerCallAuth | None = None,
    ) -> dict[str, Any]:
        """Tool body: FAST profile read only. Never raises."""
        payload: dict[str, Any] | None = None
        try:
            payload = await self.get_context(session_id, owner_id=owner_id, auth=auth)
        except Exception as exc:
            # A misrouted call (no auth=, released auth) reads nothing rather
            # than the wrong connection.
            logger.warning(
                "[Foundry] recall_customer_context: no connection for this "
                "call: %s: %s", type(exc).__name__, exc,
            )
        logger.info(
            "[Foundry] recall_customer_context: owner=%r session_id=%r "
            "topic=%r → has_context=%s",
            # The owner the read ran as (the auth's), not the owner_id= argument.
            _owner_or_none(auth),
            session_id,
            topic,
            bool(payload and payload.get("userContext")),
        )
        return payload or {"userContext": []}

    def make_get_context_tool(
        self,
        session_id: str,
        owner_id: str | None = None,
        *,
        auth: PerCallAuth | None = None,
    ) -> Any:
        """``recall_customer_context`` function tool for one session.

        ``auth=`` is required: the tool reads through its connection.
        """
        bound_auth = require_auth(auth, _NAME)
        self._guard_open()
        _require_sdk("make_get_context_tool")
        from agent_framework import tool

        adapter = self

        @tool(
            name="recall_customer_context",
            approval_mode="never_require",
            # LLM-visible description — drives *when* the model reaches for memory.
            description=(
                "Look up what we already know about this customer from past "
                "conversations (cross-session memory) — the customer's stored "
                "profile facts: plan or account details, issues raised before, "
                "stated preferences, or anything they'd expect you to remember. "
                "Call this when answering would benefit from memory the current "
                "conversation hasn't covered yet. You do NOT need to call it for "
                "small talk or when the current conversation already holds the "
                "answer."
            ),
        )
        async def recall_customer_context(topic: str = "") -> dict[str, Any]:
            return await adapter.recall_customer_context(
                session_id=session_id, owner_id=owner_id, topic=topic, auth=bound_auth,
            )

        return recall_customer_context

    async def get_context_pack_list(
        self, *, auth: PerCallAuth | None = None,
    ) -> dict[str, Any] | None:
        """Fetch this agent's available CONTEXT PACK list (get_context_pack_list).

        Runs on ``auth``'s connection. Best-effort — returns ``None`` when the
        runtime-context-packs read fails or there is no ``auth=``.
        Does not write the owner's cached catalog; session-start injection
        is the only writer of it.
        """
        conn = await self._connection_for_call(auth)
        if conn is None:
            return None
        try:
            return await conn.retrieval.get_context_pack_list(agent_id=self.agent_id)
        except Exception as e:
            logger.warning(
                "[Foundry] get_context_pack_list failed (best-effort); "
                "returning None: %s: %s", type(e).__name__, e,
            )
            return None

    def _update_context_pack_list(self, new_context_pack_list: dict[str, Any]) -> None:
        new_context_pack_id_map: dict[str, Any] = {}
        new_pack_versions: dict[str, int] = {}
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
            # Surface `version` to the LLM only when it is a usable int. Null
            # or non-int values from Beacon are dropped from both the rendered
            # block and the SDK-side default, so a malformed catalog entry
            # never fabricates a pin.
            version = pack.get("version")
            if isinstance(version, int) and not isinstance(version, bool):
                entry["version"] = version
                new_pack_versions[pack_id] = version
            new_context_pack_id_map[pack_id] = entry
        self._pack_catalog = _PackCatalog(
            pack_ids=set(new_context_pack_id_map),
            block=f"{CONTEXT_PACK_LIST_MARKER}\n{json.dumps(new_context_pack_id_map)}",
            versions=new_pack_versions,
        )

    async def _maybe_inject_context_pack_list(
        self, conn: Connection, *, is_open: bool = False,
    ) -> _PackCatalog:
        """Fetch and cache this agent's authorized CONTEXT PACK list; return it.

        Refetched on every session open (on that user's connection) and reused
        on the turns after it. On API failure the cached catalog is kept.
        """
        if not is_open:
            return self._pack_catalog
        try:
            fetched_context_pack_list = await conn.retrieval.get_context_pack_list(
                agent_id=self.agent_id,
            )
            self._update_context_pack_list(fetched_context_pack_list)
        except Exception as e:
            logger.warning(
                "[Foundry] context pack list fetch failed: %s: %s",
                type(e).__name__, e,
            )
        return self._pack_catalog

    async def get_context_pack(
        self,
        context_pack_id: str,
        *,
        session_id: str,
        owner_id: str | None = None,
        params: Any = None,
        param_defaults: dict[str, Any] | None = None,
        timeout: float | None = CONTEXT_PACK_TIMEOUT_S,
        valid_pack_ids: list[str] | None = None,
        context_pack_version: int | None = None,
        auth: PerCallAuth | None = None,
    ) -> dict[str, Any]:
        """Fetch one context pack. Never raises; misses come back as a status.

        Runs on ``auth``'s connection. A call that can't be routed (no
        ``auth=``, a released auth) is ``not_ready``.
        """
        def not_ready(reason: str) -> dict[str, Any]:
            logger.info(
                "[Foundry] get_context_pack: %r → not_ready (%s)",
                context_pack_id, reason,
            )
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

        owner: str | None = None
        conn: Connection | None = None
        route_error: Exception | None = None
        try:
            owner, conn = await self._resolve_call(session_id, owner_id, auth)
            await self._manager(session_id, owner, conn, read=True)
        except Exception as exc:
            route_error = exc
        if route_error is not None or owner is None or conn is None:
            # Unroutable (no auth=, a released auth, another owner's session):
            # no catalog to validate against, nothing read.
            logger.warning(
                "[Foundry] get_context_pack: no connection for this call: %s: %s",
                type(route_error).__name__, route_error,
            )
            return not_ready(f"session failed: {type(route_error).__name__}")
        catalog = self._pack_catalog
        allowed = set(valid_pack_ids) if valid_pack_ids is not None else catalog.pack_ids
        if context_pack_id not in allowed:
            logger.info("[Foundry] get_context_pack: invalid pack id %r", context_pack_id)
            return {
                "status": "invalid_pack",
                "context_pack_id": context_pack_id,
                "valid_pack_ids": sorted(allowed),
                "message": (
                    f"'{context_pack_id}' is not an available context pack. "
                    f"Valid pack ids: {', '.join(sorted(allowed))}."
                ),
            }

        resolved_params = context_pack_params(params, "", param_defaults or {})
        # Enforce CONTEXT_PACK_VERSION_GUIDANCE at the SDK boundary: when the
        # model omits ``context_pack_version`` and the cached catalog has one
        # for this pack, pin the request. The prompt still asks the model to
        # echo the version back, but the pin lands on the wire even when it
        # does not.
        if context_pack_version is None:
            context_pack_version = catalog.versions.get(context_pack_id)
        try:
            payload = await conn.retrieval.get_context_pack(
                session_id,
                owner,
                self.agent_id,
                context_pack_id,
                params=resolved_params,
                owner_type=conn.owner_type,
                context_pack_version=context_pack_version,
                timeout=timeout,
            )
        except Exception as exc:
            logger.warning(
                "[Foundry] get_context_pack: %r request failed",
                context_pack_id, exc_info=True,
            )
            return not_ready(f"request failed: {type(exc).__name__}")

        mismatch = version_mismatch_entry(payload)
        if mismatch is not None:
            latest = mismatch["version"]
            # Patch the cached catalog so a next turn reading its
            # ``block`` sees the fresh version and the
            # SDK-side default resolves to it instead of the stale pin. When
            # ``latest`` is ``None`` (Beacon reports no current revision),
            # drop the pin from both cache and catalog so the retry goes
            # unpinned instead of re-sending the stale version.
            if isinstance(latest, int) and not isinstance(latest, bool):
                catalog.versions[context_pack_id] = latest
            else:
                catalog.versions.pop(context_pack_id, None)
            catalog.block = patch_pack_version_in_catalog(
                catalog.block, context_pack_id, latest,
            )
            logger.info(
                "[Foundry] get_context_pack: %r → version_expired "
                "(requested=%s, latest=%s)",
                context_pack_id,
                context_pack_version,
                latest,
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

        logger.info("[Foundry] get_context_pack: %r → ok", context_pack_id)
        return {"status": "ok", "context_pack_id": context_pack_id, "context": payload}

    def make_get_context_pack_tool(
        self,
        session_id: str,
        owner_id: str | None = None,
        *,
        valid_pack_ids: list[str] | None = None,
        param_defaults: dict[str, Any] | None = None,
        timeout: float | None = CONTEXT_PACK_TIMEOUT_S,
        auth: PerCallAuth | None = None,
    ) -> Any:
        """``get_context_pack`` function tool for one session.

        ``auth=`` is required: the tool reads through its connection.
        """
        bound_auth = require_auth(auth, _NAME)
        self._guard_open()
        _require_sdk("make_get_context_pack_tool")
        from agent_framework import tool

        adapter = self

        @tool(
            name="get_context_pack",
            approval_mode="never_require",
            # LLM-visible description — drives *when* the model reaches for a pack
            # and how it fills parameters.
            description=(
                "Retrieve one named context pack for the current subject. This is the "
                "same read as getContext(contextPack).\n\n"
                "The \"[Available context packs]\" block lists each pack's description "
                "and its data needs. Each data need has a description and a parameters "
                "list. If a pack or one of its data needs would help answer the user's "
                "question, call this tool with that pack's id as `context_pack_id`.\n\n"
                "Pass parameter values in `params`, a JSON object whose keys are the "
                "parameter names from those data needs. Use a value you can determine "
                "from the conversation. If you cannot determine a value, ask the user, "
                "or omit that key. Do not invent a value and do not send an empty "
                "string. A data need that declares an omitted parameter may be absent "
                "from the result; answer from the data needs that did return.\n\n"
                + CONTEXT_PACK_VERSION_GUIDANCE
            ),
        )
        # Defaults + params: Any so a model call with {} or with params as a
        # JSON object (not a string) does not die in MAF pydantic validation
        # ("Argument parsing failed") before our handler runs.
        async def get_context_pack(
            context_pack_id: str = "",
            params: Any = "",
            context_pack_version: int | None = None,
        ) -> dict[str, Any]:
            return await adapter.get_context_pack(
                context_pack_id,
                session_id=session_id,
                owner_id=owner_id,
                params=params,
                param_defaults=param_defaults,
                timeout=timeout,
                valid_pack_ids=valid_pack_ids,
                context_pack_version=context_pack_version,
                auth=bound_auth,
            )

        return get_context_pack

    async def get_context_pack_instruction(
        self, session_id: str, *, auth: PerCallAuth | None = None,
    ) -> str:
        """Return the context-pack instruction pinned for ``session_id``.

        :meth:`run` / :meth:`stream` (via the context provider) already add
        this to the run's instructions every turn, so most integrations
        never call it. The first call for a session fetches the
        server-published prompt
        (``GET /api/v1/agentic/prompts/system/context_pack_instruction``);
        a miss or failure pins the bundled
        :data:`agentic_context.CONTEXT_PACK_INSTRUCTION` for that session.

        Fetches on ``auth``'s connection. Without ``auth=`` the bundled text
        is returned without pinning.
        """
        conn = await self._connection_for_call(auth)
        return await self._instruction(session_id, conn)

    async def _instruction(self, session_id: str, conn: Connection | None) -> str:
        return await self._context_pack_prompt.get(
            session_id, conn.retrieval if conn is not None else None,
        )

    def _agent_instructions_text(self, agent: Any) -> str:
        """The agent's own instructions as one string (for duplicate checks)."""
        existing = None
        options = getattr(agent, "default_options", None)
        if isinstance(options, dict):
            existing = options.get("instructions")
        if not existing:
            existing = getattr(agent, "instructions", None)
        if isinstance(existing, (list, tuple)):
            return "\n\n".join(str(item) for item in existing if item)
        return str(existing) if existing else ""

    def context_provider(self) -> Any:
        """
        FoundryContextProvider manages instructions/tools/middleware merging
        and calls ``after_run``.

        The provider holds no auth, so one agent built at startup serves
        everyone. Each turn runs on the session's auth (bound by :meth:`run` /
        :meth:`stream` with ``auth=``, or :meth:`bind_auth` before a direct
        ``agent.run()``); a turn on a session with no auth raises.
        """
        _require_sdk("context_provider")
        from .context_provider import FoundryContextProvider

        return FoundryContextProvider(self)

    def _provider_on_agent(self, agent: Any) -> Any | None:
        for provider in getattr(agent, "context_providers", None) or []:
            if getattr(provider, "_adapter", None) is self:
                return provider
        return None

    def _merged_run_instructions(self, agent: Any, extras: Any) -> str | None:
        extra_parts = [str(item) for item in (extras or []) if item]
        if not extra_parts:
            return None
        existing = self._agent_instructions_text(agent)
        return "\n\n".join([existing, *extra_parts] if existing else extra_parts)

    def default_tools(
        self,
        session_id: str,
        owner_id: str | None = None,
        *,
        valid_pack_ids: list[str] | None = None,
        auth: PerCallAuth | None = None,
    ) -> list[Any]:
        return [
            self.make_get_context_tool(session_id, owner_id, auth=auth),
            self.make_get_context_pack_tool(
                session_id, owner_id, valid_pack_ids=valid_pack_ids, auth=auth,
            ),
        ]

    def _format_context(self, context_data: dict[str, Any] | None) -> str:
        if not context_data:
            return ""
        entries: list[str] = []
        for item in context_data.get("userContext") or []:
            entry = item.get("entry") if isinstance(item, dict) else None
            if entry:
                entries.append(str(entry).strip())
        if not entries:
            return ""
        return "[Cross-session context]\n" + "\n".join(f"- {e}" for e in entries)

    def snapshot(
        self,
        session_id: str,
        *,
        session: Any = None,
        owner_id: str | None = None,
        auth: PerCallAuth | None = None,
    ) -> list[Record]:
        """Read stored conversation history in chronological order.

        User records are labelled with ``auth=``'s owner (required):
        ``auth.xid`` for a ``ContextAuth`` / ``ApiKeyAuth``, ``auth.user_id``
        for a ``UserContextAuth`` (its token must have been exchanged by an
        earlier call; an ``owner_id=`` must match it). No network call. The
        owner is never inferred from the session; a session that belongs to
        another owner raises ``ValueError``.
        """
        _require_sdk("snapshot")
        agent_session = session if session is not None else self._agent_sessions.get(session_id)
        if agent_session is None:
            raise KeyError(
                f"no AgentSession stored for {session_id!r}; pass session=... "
                "to snapshot a session rehydrated from persisted storage"
            )
        owner = self._snapshot_owner(owner_id, auth)
        check_session_owner(session_id, self._session_owners.get(session_id), owner, _NAME)
        messages = session_messages(agent_session)
        transformer = RecordTransformer(self.agent_id, owner)
        interaction_id = f"turn-{session_id}-snapshot"
        records: list[Record] = []
        for index, message in enumerate(messages):
            records.extend(
                transformer.from_message(message, session_id, interaction_id, index)
            )
        return records

    def _snapshot_owner(self, owner_id: str | None, auth: Any) -> str:
        """The owner :meth:`snapshot` labels user records with; no network."""
        user = require_auth(auth, _NAME)
        self._users.check_usable(user)
        if not isinstance(user, UserContextAuth):
            return owner_of(user, _NAME)
        if not user.user_id:
            raise ValueError(
                f"{_NAME}.snapshot: auth's user isn't known until a call "
                "with it ran (run/stream/bind_auth)"
            )
        check_owner_id(owner_id, user.user_id, _NAME)
        return user.user_id

    async def stream(
        self,
        agent: Any,
        messages: Any,
        *,
        session: Any,
        owner_id: str | None = None,
        auth: PerCallAuth | None = None,
    ) -> AsyncIterator[Record]:
        """Call ``agent.run(..., stream=True)`` and produce Records during each model turn.

        Pass ``auth=`` to run the turn on its connection (owner = the auth's,
        see the class doc); this binds the session to it (:meth:`bind_auth`),
        and the turn runs on that ``auth`` even if the binding changes
        meanwhile. Without ``auth=``, a session bound with :meth:`bind_auth`
        runs on its auth; any other raises. Works the same whether or not the
        agent has this adapter's provider attached.

        Every check (``owner_id=``, the session's owner) runs before the
        session is bound, so a refused stream leaves its binding as it was.
        A second turn on a session whose turn is still running raises
        ``RuntimeError``.
        """
        _require_sdk("stream")
        self._guard_open()
        user = user_auth(auth, _NAME)
        from agent_framework import SessionContext, normalize_messages

        session_id = getattr(session, "session_id", None)
        if not session_id:
            raise ValueError("AgentSession.session_id is required")
        if session_id in self._streaming:
            raise RuntimeError(
                f"{_NAME}: a turn is already running on session {session_id!r}; "
                "a session runs one turn at a time"
            )
        incoming = normalize_messages(messages)
        attached = self._provider_on_agent(agent)
        if user is not None:
            await self._bind(session_id, user, owner_id)

        kwargs: dict[str, Any] = {"stream": True, "session": session}
        if owner_id is not None:
            # before_run resolves it with the turn's auth (ignored for a
            # ContextAuth / ApiKeyAuth, must match a UserContextAuth).
            self._turn_owner_ids[session_id] = owner_id
        self._streaming.add(session_id)
        if user is not None:
            self._turn_auths[session_id] = user
        if attached is None:
            try:
                provider = self.context_provider()
                context = SessionContext(
                    session_id=session_id,
                    service_session_id=getattr(session, "service_session_id", None),
                    input_messages=incoming,
                )
                state = session.state.setdefault(provider.source_id, {})
                # On failure before_run ends the turn it began.
                await provider.before_run(
                    agent=agent, session=session, context=context, state=state,
                )
            except BaseException:
                self._streaming.discard(session_id)
                self._turn_auths.pop(session_id, None)
                self._turn_owner_ids.pop(session_id, None)
                raise
            capture = self._captures[session_id]
            capture["skip_after_run_ingest"] = True
            kwargs["tools"] = context.tools
            kwargs["middleware"] = context.get_middleware()
            merged = self._merged_run_instructions(agent, context.instructions)
            if merged:
                kwargs["options"] = {"instructions": merged}

        seen: set[str] = set()
        collected: list[Record] = []
        final_records: list[Record] = []
        yielded_inputs = False

        def take(records: list[Record]) -> list[Record]:
            fresh: list[Record] = []
            for record in records:
                if record.event_id in seen:
                    continue
                seen.add(record.event_id)
                collected.append(record)
                fresh.append(record)
            return fresh

        def capture_bag() -> dict[str, Any]:
            return self._captures.get(session_id) or {}

        stream_error: BaseException | None = None
        try:
            if attached is None:
                for record in take(capture_bag().get("input_records") or []):
                    yield record
                    yielded_inputs = True

            response_stream = agent.run(incoming, **kwargs)
            index = len(session_messages(session)) + len(incoming)
            async for update in response_stream:
                bag = capture_bag()
                if attached is not None and not yielded_inputs:
                    for record in take(bag.get("input_records") or []):
                        yield record
                    yielded_inputs = True
                transformer = bag.get("transformer")
                interaction_id = bag.get("interaction_id") or f"turn-{session_id}-0"
                if transformer is not None:
                    for record in take(
                        transformer.from_update(
                            update, session_id, interaction_id, index, tools_only=True,
                        )
                    ):
                        yield record
                index += 1

            bag = capture_bag()
            if not yielded_inputs:
                for record in take(bag.get("input_records") or []):
                    yield record
            transformer = bag.get("transformer")
            interaction_id = bag.get("interaction_id") or f"turn-{session_id}-0"
            get_final = getattr(response_stream, "get_final_response", None)
            if transformer is not None and callable(get_final):
                try:
                    final = await get_final()
                except Exception:
                    logger.exception("[Foundry] get_final_response failed")
                    final = None
                messages = getattr(final, "messages", None) or []
                for offset, message in enumerate(messages):
                    records = transformer.from_message(
                        message, session_id, interaction_id, index + offset,
                    )
                    final_records.extend(records)
                    for record in take(records):
                        yield record
            from .context_provider import middleware_records

            for record in take(middleware_records(bag)):
                yield record
        except BaseException as exc:
            stream_error = exc
            raise
        finally:
            self._streaming.discard(session_id)
            self._turn_auths.pop(session_id, None)
            self._turn_owner_ids.pop(session_id, None)
            try:
                await self._end_turn(
                    session_id,
                    _chronological(collected, final_records) if attached is None else None,
                )
            except Exception:
                logger.exception("[Foundry] ingest failed")
                if stream_error is None:
                    raise

    async def run(
        self,
        agent: Any,
        messages: Any,
        *,
        session: Any,
        owner_id: str | None = None,
        auth: PerCallAuth | None = None,
    ) -> list[Record]:
        """Closes 'stream' into a list."""
        _require_sdk("run")
        return [
            record
            async for record in self.stream(
                agent, messages, session=session, owner_id=owner_id, auth=auth,
            )
        ]

    async def close(self) -> None:
        """Close every auth's connection (the app's auths are done for this adapter).

        Idempotent; later calls raise ``RuntimeError``.
        """
        async def prepare() -> None:
            async with self._ensure_lock():
                self._closed = True
                self._context_pack_prompt.clear()
                self._session_auths.clear()
                self._session_owners.clear()
            # Turns still in flight end unfinished (their after_run won't deliver).
            for sid in list(self._captures):
                await self._end_turn(sid)

        async def leftovers() -> None:
            # Managers left over (incl. ones a turn kept open).
            async with self._ensure_lock():
                managers = list(self._sessions.values()) + list(self._close_after_turn)
                self._sessions.clear()
                self._close_after_turn.clear()
            await self._close_managers(managers)

        # Each connection closes its managers (on_close). Runs once; an
        # overlapping close() waits for it.
        await self._conns.aclose(prepare=prepare, finish=leftovers)


def _chronological(collected: list[Record], final: list[Record]) -> list[Record]:
    """The turn's records in the order they happened, for posting.

    ``stream()`` yields tool records live but text only once the stream
    ends, so ``collected`` has the pre-tool text after the tools. The final
    response holds the tool-calling messages in order (MAF prepends them),
    so post: input, the response's tool steps, everything else, the reply.
    """
    replies = [r for r in final if r.event_type == "agent_response"]
    reply_ids = {r.event_id for r in replies}
    steps = [r for r in final if r.event_id not in reply_ids]
    inputs = [r for r in collected if r.event_type == "user_message"]
    rest = [r for r in collected if r.event_id not in reply_ids]
    out: list[Record] = []
    seen: set[str] = set()
    for record in [*inputs, *steps, *rest, *replies]:
        if record.event_id not in seen:
            seen.add(record.event_id)
            out.append(record)
    return out
