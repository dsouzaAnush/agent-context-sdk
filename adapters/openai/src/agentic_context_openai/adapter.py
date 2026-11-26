# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""OpenAI adapter for agent-context-sdk.

Single adapter instance per agent, manages N sessions internally. Lifecycle is
lazy (triggered on first ingest). Mirrors ClaudeAdapter / GoogleAdkAdapter /
LangGraphAdapter so a team familiar with any of those can read this in minutes.

Primary runtime target: the OpenAI Agents SDK (``openai-agents``), the direct
analog of claude-agent-sdk / google-adk / langgraph. The adapter also accepts a
plain Chat Completions messages list — ``openai.chat.completions.create(messages
=...)`` — for the simple snapshot path, so teams that only use the raw API can
still ship transcripts without adopting the Agents SDK.

Two normalization inputs — both route through the same ``RecordTransformer``:

1. **Chat Completions messages** (dicts with ``role`` + ``content``):

       messages = [
           {"role": "user", "content": "What's the weather?"},
           {"role": "assistant", "tool_calls": [{"id": "call_1",
               "function": {"name": "get_weather", "arguments": "{\\"city\\":\\"SF\\"}"}}]},
           {"role": "tool", "tool_call_id": "call_1", "content": "72F"},
           {"role": "assistant", "content": "It's 72F in SF."},
       ]
       records = adapter.snapshot(session_id, messages=messages)

2. **Responses API items** (``RunResult.to_input_list()`` from the Agents SDK):

       result = await Runner.run(agent, "What's the weather?")
       records = adapter.snapshot(session_id, items=result.to_input_list())

Usage — the adapter holds no credentials; every Beacon call takes the end
user's auth::

    adapter = OpenAIAdapter(agent_id="my-agent")
    auth = ContextAuth(private_key=..., consumer_key=..., subject=...,
                       login_url=..., aid="my-agent", xid=end_user_id)
    await adapter.push(session_id, messages=my_messages, auth=auth)
    # … when the app is done with that user …
    await adapter.release(auth)
    # … at shutdown …
    await adapter.close()

One adapter serves every user. ``auth=`` is a ``ContextAuth`` / ``ApiKeyAuth``
for one end user (owner = ``xid``) or a signed-in user's ``UserContextAuth``
(owner = ``auth.user_id``). Each auth gets its own connection, opened on first
use and kept until :meth:`OpenAIAdapter.release`; ContextAuths with the same
service-account credentials share the JWT login.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import os
import warnings
from dataclasses import dataclass, field
from typing import Any

from agentic_context import (
    CONTEXT_PACK_INSTRUCTION,
    CONTEXT_PACK_LIST_MARKER,
    CONTEXT_PACK_TIMEOUT_S,
    AsyncSessionManager,
    Capabilities,
    Record,
    SessionManager,
    UserContextAuth,
)
from agentic_context._connections import (
    AdapterConnections,
    Connection,
    PerCallAuth,
    check_live,
    check_owner_id,
    check_session_owner,
    known_owner,
    require_auth,
)
from agentic_context.retrieval import (
    CONTEXT_PACK_VERSION_GUIDANCE,
    SessionPrompt,
    context_pack_params,
    patch_pack_version_in_catalog,
    version_mismatch_entry,
)

from .transformer import RecordTransformer

logger = logging.getLogger(__name__)

# The OpenAI Agents SDK (`pip install openai-agents`) is the primary runtime
# this adapter targets, but it is NOT a hard dependency: the pure-ingest path
# (push/snapshot/ingest with a messages list) works without it. The on-demand
# recall tool (make_context_retrieval_tool) is the one entry point that needs
# the SDK, so it imports lazily — mirroring ClaudeAdapter._require_sdk.
_SDK_MODULE = "agents"
_SDK_INSTALL_HINT = "pip install openai-agents"


def _require_sdk(method: str) -> None:
    """Fail with a single actionable message if ``openai-agents`` is absent."""
    try:
        importlib.import_module(_SDK_MODULE)
    except ImportError as exc:
        raise ImportError(
            f"OpenAIAdapter.{method}() requires the OpenAI Agents SDK, which is "
            f"not installed. Install it with:\n\n    {_SDK_INSTALL_HINT}\n"
        ) from exc


# Beacon ``AiAgentParticipant`` label for this runtime — picking "OpenAI" so
# analytics bucket this adapter's traffic apart from the default "Custom".
_AGENT_PARTICIPANT_VARIABLE = {
    "AiAgentType": "OpenAI",
    "AiAgentVersionApiName": "v1",
    "AiAgentTemplateApiName": "default",
}

_NAME = "OpenAIAdapter"


@dataclass
class _PackCatalog:
    """The adapter's context-pack catalog state: one per agent, shared by
    every user of the adapter.

    ``allowed_ids`` is authoritative for the ``get_context_pack`` tool;
    ``block`` is the ``[Available context packs]\\n<json>`` text the LLM sees.
    Both are written together, only by :meth:`OpenAIAdapter._publish_catalog`,
    so the LLM never sees an id the tool would reject and vice versa.
    ``versions`` maps pack id -> catalog version (ints only) so the pack tool
    can fill in an omitted ``context_pack_version``. ``prompt`` pins the
    server-published context-pack instruction per session. The fetch runs on
    the calling user's connection; the result serves every user.
    """

    allowed_ids: set[str] = field(default_factory=set)
    block: str = ""
    versions: dict[str, int] = field(default_factory=dict)
    prompt: SessionPrompt = field(
        default_factory=lambda: SessionPrompt(CONTEXT_PACK_INSTRUCTION),
    )


class OpenAIAdapter:
    """OpenAI adapter — one instance per process, serving N users and sessions.

    Internally caches a SessionManager per (session, owner, connection).
    Lifecycle (create conversation + session + participants) is lazy —
    triggered on first ingestion.

    The adapter holds no credentials. Every Beacon-facing method takes
    ``auth=`` (required) for the end user the call is for, and runs on that
    auth's own connection:

    - ``ContextAuth(..., aid=, xid=)`` / ``ApiKeyAuth(api_key, aid=, xid=)``:
      owner = ``xid``; an ``owner_id=`` passed too is ignored.
    - A signed-in user's ``UserContextAuth``: owner = ``auth.user_id``; an
      ``owner_id=`` passed too must match.

    The owner scopes both reads (recall) and writes (user_message
    participant_id). Connections share one cookie-free HTTP pool and stay
    open until the app calls :meth:`release` with the auth (when it is done
    with that user — not per conversation); :meth:`close` closes them all.

    Args:
        agent_id: Beacon registered agent ID.
        dataspace: Beacon dataspace name. Resolves from the ``CDP_DATASPACE``
            env var, then to ``"default"`` when unset.
        owner_type: Override the Beacon owner type. Defaults to each auth
            class's advertised value (``"individual"`` for ``ContextAuth`` /
            ``ApiKeyAuth``, ``"employee"`` for ``UserContextAuth``).
        use_async: Use async clients. Default True. The Agents SDK tool loop
            is async-native, so sync mode is only for the pure ingestion path.
        context_mode: ``"auto"`` seeds Beacon context at conversation-open
            (the next ``push``) and leaves subsequent reads to the agent via
            the recall tool. ``"manual"`` disables adapter-side injection —
            the tool is still registered. Runtime-reversible via
            :meth:`set_context_mode`.
        agent_participant_variable: Full-override for Beacon's
            ``AiAgentParticipant`` label. Defaults to
            ``AiAgentType="OpenAI"`` + the adapter's ``agent_id``.
    """

    capabilities = Capabilities(working=True, persistent=False)

    def __init__(
        self,
        agent_id: str,
        *,
        dataspace: str | None = None,
        owner_type: str | None = None,
        use_async: bool = True,
        context_mode: str = "auto",
        agent_participant_variable: dict[str, Any] | None = None,
    ) -> None:
        self.agent_id = agent_id
        # Soft nudge — the Agents SDK is only needed by the recall tool, so
        # construction stays non-fatal when it is missing. find_spec never
        # imports the module, so it is cheap and side-effect-free.
        if importlib.util.find_spec(_SDK_MODULE) is None:
            warnings.warn(
                f"{_SDK_MODULE} (openai-agents) is not installed. "
                f"OpenAIAdapter.make_context_retrieval_tool() will fail until "
                f"you install it:\n\n    {_SDK_INSTALL_HINT}\n\n"
                "The pure ingestion path (push/snapshot/ingest/get_context) "
                "works without it.",
                stacklevel=2,
            )
        self._use_async = use_async
        dataspace = dataspace or os.environ.get("CDP_DATASPACE") or "default"
        self._dataspace = dataspace
        self._context_mode = _normalize_context_mode(context_mode)
        # Two independent one-shot gates; must NOT share a set — ``push()``
        # and ``instructions_provider`` have different lifecycle semantics
        # and either-order wiring the two together loses whichever call
        # runs second.
        self._fast_context_seeded: set[str] = set()
        self._catalog_fetched_sessions: set[str] = set()
        # run_hooks turns with captured records not yet posted; close() flushes.
        self._unflushed_hooks: set[Any] = set()
        # The payload the auto-seed ``get_context`` read, so the turn's first
        # recall-tool call skips a second Beacon round-trip. Keyed by
        # (session_id, connection key): only the auth that read it is served,
        # once (the tool pops it, so later recalls read live), and it is
        # dropped when that connection is released or closed.
        self._seeded_contexts: dict[tuple[str, str], dict[str, Any]] = {}
        # Pack ids the integrator declared via ``make_get_context_pack_tool`` /
        # ``default_tools(valid_pack_ids=…)``: agent configuration, the same
        # for every user. The catalog degrades to exactly these ids when it
        # has no server catalog, so the block lists what the tool accepts.
        self._pinned_valid_pack_ids: list[str] = []
        # Context-pack catalog + server instruction prompt: per agent, shared
        # by every user of this adapter.
        self._catalog = _PackCatalog()
        # One session serves one owner: the owner each session was first used
        # for. A different owner on that session raises ``ValueError``.
        self._session_owners: dict[str, str] = {}

        # Beacon AiAgentParticipant label. If the caller didn't full-override,
        # splice the agent_id into the SDK default so analytics show this
        # agent, not "Custom".
        if agent_participant_variable is None:
            self._agent_participant_variable: dict[str, Any] = {
                **_AGENT_PARTICIPANT_VARIABLE,
                "AiAgentApiName": agent_id,
            }
        else:
            self._agent_participant_variable = dict(agent_participant_variable)

        # The owner is passed per call (transform(owner_id=...)).
        self._transformer = RecordTransformer(agent_id, "")
        # Session managers keyed by (session_id, owner, connection key), so a
        # user's managers close with that user's connection.
        self._managers: dict[tuple[str, str, str], Any] = {}
        # Each owner's most recently written session (owner -> session_id):
        # where a call without session_id goes. Never another owner's session.
        self._last_sessions: dict[str, str] = {}

        # One connection per per-call auth, opened on first use (the token
        # exchange discovers base_url).
        self._conns = AdapterConnections(
            _NAME,
            use_async=use_async,
            dataspace=dataspace,
            owner_type=owner_type,
            on_close=self._close_connection_managers,
            last_session=self._last_sessions.get,
        )
        self._users = self._conns.users

    # ─── Connections (internal) ───────────────────────────────────

    def _forget_session(self, session_id: str) -> Any:
        """Forget ``session_id``'s per-session state and close its managers.

        Clears the maps now, so a later turn on the session starts fresh (one
        new seed and catalog fetch); returns the close as a coroutine in async
        mode.
        """
        self._fast_context_seeded.discard(session_id)
        self._catalog_fetched_sessions.discard(session_id)
        for key in [k for k in self._seeded_contexts if k[0] == session_id]:
            del self._seeded_contexts[key]
        self._session_owners.pop(session_id, None)
        self._catalog.prompt.forget(session_id)
        return self._pop_and_close(lambda k: k[0] == session_id)

    def _close_connection_managers(self, conn: Connection) -> Any:
        """on_close: close the session managers built on ``conn``.

        Marks ``conn`` closed first, so no call builds a new manager on it
        while these close, and drops the seed payloads it read.
        """
        conn.closed = True
        for key in [k for k in self._seeded_contexts if k[1] == conn.key]:
            del self._seeded_contexts[key]
        return self._pop_and_close(lambda k: k[2] == conn.key)

    def _pop_and_close(self, match: Any) -> Any:
        managers = [self._managers.pop(k) for k in [k for k in self._managers if match(k)]]
        if self._use_async:
            return self._close_managers(managers)
        self._close_managers_sync(managers)
        return None

    async def _close_managers(self, managers: list[Any]) -> None:
        for mgr in managers:
            try:
                await mgr.close()
            except Exception as e:
                logger.warning("[OpenAI] error closing session manager: %s", e)

    @staticmethod
    def _close_managers_sync(managers: list[Any]) -> None:
        for mgr in managers:
            try:
                mgr.close()
            except Exception as e:
                logger.warning("[OpenAI] error closing session manager: %s", e)

    def _check_open(self) -> None:
        self._conns.check_open()

    def _gone(self, auth: Any) -> bool:
        """True if ``auth`` was released or the adapter closed (no network)."""
        try:
            self._users.check_usable(auth)
        except RuntimeError:
            return True
        return False

    def _check_session(self, session_id: str, owner: str) -> None:
        """Raise ``ValueError`` if ``session_id`` already belongs to another owner."""
        check_session_owner(session_id, self._session_owners.get(session_id), owner, _NAME)

    def _claim(self, session_id: str, owner: str) -> None:
        """Record ``owner`` as ``session_id``'s owner (see :meth:`_check_session`)."""
        self._check_session(session_id, owner)
        self._session_owners[session_id] = owner

    def _require_session(self, session_id: str | None, owner: str) -> str:
        if session_id is None:
            raise ValueError(
                f"{_NAME}: no session_id given and this owner has no session "
                "yet; pass session_id="
            )
        return session_id

    def _known_owner(self, auth: PerCallAuth, owner_id: str | None) -> str | None:
        """``auth``'s owner when known without a token exchange, else ``None``.

        ``xid`` for a ``ContextAuth`` / ``ApiKeyAuth`` (``owner_id`` ignored);
        a signed-in user's id once their token was exchanged. Never runs the
        exchange (so it can't block an event loop). A released ``auth`` raises
        ``RuntimeError``; an ``owner_id`` that differs from a known user id
        raises ``ValueError`` (an unknown one is checked when the call
        resolves).
        """
        self._users.check_usable(auth)
        owner = known_owner(auth)
        if owner is not None and isinstance(auth, UserContextAuth):
            check_owner_id(owner_id, owner, _NAME)
        return owner

    async def _resolve(
        self, session_id: str | None, owner_id: str | None, auth: Any,
        *, fallback: bool = True,
    ) -> tuple[str | None, str, Connection]:
        """``(session_id, owner, connection)`` for one call.

        Without ``session_id`` (and ``fallback``) the owner's most recently
        written session is used, never another owner's; ``None`` if it has
        none. A session that belongs to another owner raises ``ValueError``.
        See :meth:`AdapterConnections.resolve` for the auth rules.
        """
        sid, owner, conn = await self._conns.resolve(
            session_id, owner_id, auth, last_session=fallback,
        )
        if sid is not None:
            self._check_session(sid, owner)
        return sid, owner, conn

    def _mgr_for(
        self, session_id: str, owner: str, conn: Connection, *, keep: bool = True,
    ) -> Any:
        """Get or create the SessionManager for (session, owner, connection).

        ``keep=False`` (reads) returns the kept manager if a write made one,
        else a throwaway, so a read alone leaves nothing behind.
        """
        check_live(conn, _NAME)
        key = (session_id, owner, conn.key)
        manager = self._managers.get(key)
        if manager is None:
            manager_kwargs = dict(
                agent_id=self.agent_id,
                owner_id=owner,
                owner_type=conn.owner_type,
                session_id=session_id,
                retrieval_client=conn.retrieval,
                agent_participant_variable=self._agent_participant_variable,
            )
            if self._use_async:
                manager = AsyncSessionManager(conn.ingest, **manager_kwargs)
            else:
                manager = SessionManager(conn.ingest, **manager_kwargs)
            if not keep:
                return manager
            self._claim(session_id, owner)
            self._managers[key] = manager
            logger.debug("[OpenAI] created session manager for %s", session_id[:8])
        if keep:
            self._last_sessions.pop(owner, None)  # re-insert: newest last
            self._last_sessions[owner] = session_id
        return manager

    async def release(self, auth: PerCallAuth) -> None:
        """Close one end user's connection (e.g. on sign-out, or when the app
        is done with that user).

        Posts the auth's unflushed ``run_hooks`` turns, then closes its
        session managers and connection. The context-pack catalog is per
        agent and is kept. Unknown auths and
        repeat calls are no-ops. Release is final for this ``auth``:
        building a hook, provider or tool with it, or a direct call, raises
        ``RuntimeError``; hooks, providers and tools already built stop
        quietly (a warning; records are dropped, tools answer ``not_ready``,
        the provider returns ``base``). The user's next visit needs a new
        auth. Sessions stay this owner's.
        """
        for hooks in list(self._unflushed_hooks):
            if hooks._auth is auth:
                await hooks.flush()
        await self._conns.release(auth)
        for hooks in list(self._unflushed_hooks):
            if hooks._auth is auth:  # buffered while the flush awaited
                hooks._drop(RuntimeError("the auth was released"))

    async def end_session(self, session_id: str) -> None:
        """Forget ``session_id`` once its conversation is over.

        Posts the session's unflushed ``run_hooks`` turns, then closes its
        session managers and drops its per-session state (owner, seed,
        catalog gate and prompt pin). Local cleanup only — no Beacon call; the
        conversation stays retrievable, and a later call on the same
        ``session_id`` starts it again. Call it from long-running servers so
        per-session state doesn't accumulate. Unknown sessions are a no-op.
        Leaves the auths open: the app releases an auth (:meth:`release`)
        when that user is done.
        """
        for hooks in list(self._unflushed_hooks):
            if hooks._session_id == session_id:
                await hooks.flush()
        for owner, sid in list(self._last_sessions.items()):
            if sid == session_id:
                del self._last_sessions[owner]
        pending = self._forget_session(session_id)
        if pending is not None:
            await pending

    # ─── Public API: ContextSource contract ───────────────────────

    def snapshot(
        self,
        session_id: str,
        *,
        messages: list[dict] | None = None,
        items: list[dict] | None = None,
        owner_id: str | None = None,
        interaction_id: str | None = None,
    ) -> list[Record]:
        """Normalize a full conversation into Records (ContextSource contract).

        Accepts either a Chat Completions messages list OR a Responses API
        items list (from ``RunResult.to_input_list()``). Both route through the
        same transformer, so a mix is also fine — the transformer sniffs each
        entry.

        ``owner_id`` is stamped as ``participant_id`` on user_message records. ``interaction_id`` groups
        every emitted record under one Beacon turn (see
        :meth:`push` for the streaming callers that mint it).
        """
        entries = self._collect_entries(messages, items)
        return self._transformer.transform(
            entries, session_id,
            owner_id=owner_id, interaction_id=interaction_id,
        )

    # ─── Public API: Lifecycle ────────────────────────────────────

    async def start_session(
        self,
        session_id: str | None = None,
        *,
        owner_id: str | None = None,
        title: str = "",
        auth: PerCallAuth | None = None,
    ) -> dict[str, str]:
        """Optional — eagerly create session in Beacon.

        409 (already exists) is treated as success — returning users just work.
        Session fallback and ``auth=`` work as in :meth:`push`.
        """
        sid, owner, conn = await self._resolve(session_id, owner_id, auth)
        session_id = self._require_session(sid, owner)
        manager = self._mgr_for(session_id, owner, conn)
        if self._use_async:
            return await manager.create_session(session_id, title=title)
        return manager.create_session(session_id, title=title)

    # ─── Public API: Ingestion ────────────────────────────────────

    async def push(
        self,
        session_id: str | None = None,
        *,
        messages: list[dict] | None = None,
        items: list[dict] | None = None,
        owner_id: str | None = None,
        interaction_id: str | None = None,
        auth: PerCallAuth | None = None,
    ) -> None:
        """Push a conversation (full or incremental slice) to Beacon.

        Supply ``messages`` (Chat Completions) or ``items`` (Responses API) or
        both — both route through the transformer which sniffs each entry.
        Lifecycle is lazy; the first push triggers conversation + session
        creation.

        Snapshot mode: pass the full conversation. Do it once per session:
        ``event_id`` is not sent, so nothing is deduped and re-passing earlier
        entries on a later turn writes them again.

        Streaming mode: pass only the new entries this turn — the transformer
        emits one Record per logical event, and the manager POSTs one batch
        per call. One push per turn, never per node or token.

        Under ``context_mode="auto"`` the first push for a ``session_id``
        seeds Beacon fast context in the background (best-effort). This is a
        no-op under ``context_mode="manual"`` and on later pushes for the
        same session.

        ``auth`` (required) picks the owner and connection: ``xid`` for a
        ``ContextAuth`` / ``ApiKeyAuth`` (``owner_id`` ignored), the signed-in
        user for a ``UserContextAuth`` (``owner_id``, if given, must match).
        Without ``session_id`` the push goes to that owner's most recently
        written session (never another owner's); ``ValueError`` if it has
        none. One session serves one owner: a session first used for another
        owner raises ``ValueError``.
        """
        if not messages and not items:
            return
        sid, owner, conn = await self._resolve(session_id, owner_id, auth)
        session_id = self._require_session(sid, owner)
        records = self.snapshot(
            session_id, messages=messages, items=items,
            owner_id=owner, interaction_id=interaction_id,
        )
        # The write's manager first, so the seed's read runs on it.
        manager = self._mgr_for(session_id, owner, conn) if records else None
        await self._maybe_seed_fast_context(session_id, owner, auth)
        if manager is None:
            return
        check_live(conn, _NAME)  # released or closed while the seed ran
        if self._use_async:
            await manager.ingest(records)
        else:
            manager.ingest(records)

    async def ingest(
        self,
        session_id: str | None,
        records: list[Record],
        *,
        owner_id: str | None = None,
        auth: PerCallAuth | None = None,
    ) -> None:
        """Ingest pre-built Records directly — bypass the transformer.

        Records are posted as given (build them with :meth:`snapshot`
        ``owner_id=`` = the owner, so user messages are the owner's).
        Session fallback and ``auth=`` work as in :meth:`push`.
        """
        if not records:
            return
        sid, owner, conn = await self._resolve(session_id, owner_id, auth)
        session_id = self._require_session(sid, owner)
        manager = self._mgr_for(session_id, owner, conn)
        if self._use_async:
            await manager.ingest(records)
        else:
            manager.ingest(records)

    # ─── Public API: Retrieval ────────────────────────────────────

    async def get_context(
        self,
        session_id: str | None = None,
        *,
        owner_id: str | None = None,
        auth: PerCallAuth | None = None,
    ) -> dict[str, Any] | None:
        """Fast context read for ``session_id``.

        ``auth`` (required) picks the owner as in :meth:`push`. Without
        ``session_id`` that owner's most recently written session is used —
        never another owner's; ``None`` if it has none. A read keeps no
        session state. Beacon errors are best-effort (``None``); a missing
        ``auth=``, an ``owner_id=`` that isn't the signed-in user's, or a
        session that belongs to another owner raise ``ValueError``, a
        released auth or closed adapter ``RuntimeError``.
        """
        sid, owner, conn = await self._resolve(session_id, owner_id, auth)
        if not sid:
            return None
        manager = self._mgr_for(sid, owner, conn, keep=False)
        if self._use_async:
            return await manager.get_context()
        return manager.get_context()

    async def get_session(
        self,
        session_id: str | None = None,
        *,
        owner_id: str | None = None,
        auth: PerCallAuth | None = None,
    ) -> dict[str, Any] | None:
        """Fetch full session data (messages, metadata) for ``session_id``.

        Session fallback, ``auth=`` and errors work as in :meth:`get_context`.
        """
        sid, owner, conn = await self._resolve(session_id, owner_id, auth)
        if not sid:
            return None
        manager = self._mgr_for(sid, owner, conn, keep=False)
        if self._use_async:
            return await manager.get_session()
        return manager.get_session()

    async def list_sessions(
        self,
        owner_id: str | None = None,
        *,
        auth: PerCallAuth | None = None,
    ) -> list[dict[str, Any]]:
        """List conversations for an owner. Best-effort — returns [] on error.

        ``auth`` (required) picks the owner as in :meth:`push`. Connection
        and owner errors (no ``auth=``, an ``owner_id=`` that isn't the
        signed-in user's, a released auth, closed) still raise.
        """
        _, resolved_owner, conn = await self._resolve(None, owner_id, auth, fallback=False)
        try:
            if self._use_async:
                return await conn.retrieval.list_conversations(
                    resolved_owner, self.agent_id, owner_type=conn.owner_type,
                )
            return conn.retrieval.list_conversations(
                resolved_owner, self.agent_id, owner_type=conn.owner_type,
            )
        except Exception as e:
            logger.warning(
                "list_sessions failed for owner=%s (best-effort, returning []): %s",
                resolved_owner, e,
            )
            return []

    # ─── Public API: Context mode ─────────────────────────────────

    @property
    def context_mode(self) -> str:
        """Current context mode — ``"auto"`` or ``"manual"``."""
        return self._context_mode

    def set_context_mode(self, mode: str) -> None:
        """Switch context mode at runtime. Operator/developer knob — reversible."""
        previous = self._context_mode
        self._context_mode = _normalize_context_mode(mode)
        if previous != self._context_mode:
            logger.info(
                "[OpenAI] context_mode: %s → %s (runtime toggle)",
                previous,
                self._context_mode,
            )

    # ─── Public API: Server-side context_pack_instruction ─────────

    async def get_context_pack_instruction(
        self, session_id: str, *, auth: PerCallAuth | None = None,
    ) -> str:
        """Return the context-pack instruction pinned for ``session_id``.

        :meth:`instructions_provider` already adds this to the agent's
        instructions on every turn, so most integrations never call it.
        Use it only when building ``instructions`` yourself. The first call
        for a session fetches the server-published prompt
        (``GET /api/v1/agentic/prompts/system/context_pack_instruction``);
        a miss or failure pins the bundled
        :data:`agentic_context.CONTEXT_PACK_INSTRUCTION` for that session.

        Fetches through ``auth``'s connection and pins per session. With no
        ``auth=`` it returns the bundled text without pinning. A released
        auth raises ``RuntimeError``; a session that belongs to another owner
        ``ValueError``.
        """
        if auth is None:
            self._check_open()
            return CONTEXT_PACK_INSTRUCTION
        _, _, conn = await self._resolve(session_id, None, auth, fallback=False)
        return await self._catalog.prompt.get(session_id, conn.retrieval)

    def _should_inject_fast_context(self, session_id: str, *, is_open: bool) -> bool:
        """Mirror the cadence rule used by the other adapters."""
        if self._context_mode == "auto":
            return is_open
        return False

    def _update_context_pack_list(self, new_context_pack_list: dict) -> None:
        """Transform Beacon's pack catalog into the system-instruction block
        + populate the id allowlist used by the pack tool.

        Mirrors the Claude adapter's ``update_context_pack_list`` so the
        system-instruction block is byte-identical across adapters
        (``[Available context packs]\\n<json>``). An empty server response
        degrades to the pinned-catalog view so the block and the pack tool
        agree on which ids are usable this turn.
        """
        new_map: dict[str, dict] = {}
        new_pack_versions: dict[str, int] = {}
        for pack in new_context_pack_list.get("contextPacks", []):
            pack_id = pack["contextPackId"]
            entry: dict[str, Any] = {
                "description": pack.get("description") or "",
                "dataNeeds": [
                    {
                        "name": need["name"],
                        "dataNeedDescription": need.get("description") or "",
                        "parameters": need.get("parameters") or [],
                    }
                    for need in pack.get("dataNeeds") or []
                ],
            }
            # Surface `version` to the LLM when the server reports one so it
            # can echo it back on the call as ``context_pack_version`` and
            # recover from ``version_expired``. The pinned-fallback catalog
            # does not include a version — the integrator pinned by id, not
            # by revision.
            # Only int values are surfaced to the LLM and seed the SDK-side
            # default. ``null`` means the server has no revision for this
            # pack; bool is an int subclass so guard it explicitly. Leaking
            # null/bool into the catalog block would satisfy the "entry
            # includes a `version`" condition in CONTEXT_PACK_VERSION_GUIDANCE
            # and make the LLM echo a value the SDK would then reject.
            version = pack.get("version")
            if isinstance(version, int) and not isinstance(version, bool):
                entry["version"] = version
                new_pack_versions[pack_id] = version
            new_map[pack_id] = entry
        if not new_map:
            new_map = self._build_pinned_catalog()
        self._publish_catalog(new_map, new_pack_versions)

    def _build_pinned_catalog(self) -> dict[str, dict]:
        """Synthetic catalog from pinned ids — same shape as the server's,
        but with empty ``description``/``dataNeeds`` since those come from
        the server. Used when the server catalog is empty or unreachable so
        the LLM at least sees which pack ids it can call by name.
        """
        return {
            pid: {"description": "", "dataNeeds": []}
            for pid in self._pinned_valid_pack_ids
        }

    def _publish_catalog(
        self,
        source_map: dict[str, dict],
        pack_versions: dict[str, int] | None = None,
    ) -> None:
        """Single write-point for the catalog block + allow set.

        Everything the pack tool accepts is listed in the block, and vice
        versa — so the LLM never sees an id the tool would reject, and the
        tool never accepts an id the LLM wasn't told about. The catalog is
        per agent: one fetch serves every user of this adapter.
        """
        catalog = self._catalog
        catalog.allowed_ids = set(source_map)
        catalog.block = f"{CONTEXT_PACK_LIST_MARKER}\n{json.dumps(source_map)}"
        catalog.versions = dict(pack_versions or {})

    # ─── Public API: dynamic instructions (pack-list injection) ────

    def instructions_provider(
        self,
        base: str,
        session_id: str,
        owner_id: str | None = None,
        *,
        auth: PerCallAuth | None = None,
    ):
        """Return an OpenAI Agents SDK ``instructions`` callable.

        The Agents SDK re-invokes the returned coroutine on every turn.
        On the first invocation per ``session_id`` it fetches the agent's
        authorized context-pack catalog from Beacon on the user's connection
        and caches it on the adapter (the catalog is per agent, shared by
        every user):

          - the id set the ``get_context_pack`` tool validates
            against (server catalog wins over the pinned ``valid_pack_ids``
            fallback).
          - the formatted ``[Available context packs]\\n<json>`` block
            appended to ``base`` on every turn so the LLM sees which pack
            ids exist and which data needs each covers.

        Every turn also gets the context-pack instruction (server-published,
        pinned per session — see :meth:`get_context_pack_instruction`),
        placed between ``base`` and the catalog block. It is skipped if
        ``base`` already contains it, so there is no need to prepend
        :data:`CONTEXT_PACK_INSTRUCTION` yourself.

        Mirrors the Claude adapter's ``UserPromptSubmit`` injection — one
        pack-list fetch per session, cached for all subsequent turns of
        that session (independent of the fast-context seed gate used by
        ``push()``), so one adapter can drive many concurrent sessions and
        each gets exactly one fetch.

        Usage::

            agent = Agent(
                name="support",
                instructions=adapter.instructions_provider(
                    base="You are a helpful assistant.",
                    session_id="conv-1",
                    auth=auth,
                ),
                tools=adapter.default_tools(
                    "conv-1", valid_pack_ids=["PlanRules"], auth=auth,
                ),
            )

        A fetch failure (or an empty server catalog) degrades to the
        pinned view, unless this owner already has a server catalog: if
        ``make_get_context_pack_tool`` was constructed with
        ``valid_pack_ids``, those ids are surfaced in the block with empty
        description/dataNeeds; otherwise the block is ``{}``. Either way
        the LLM sees the catalog was consulted and the pack tool's allow
        set matches the block (no silent disagreement). A warning is
        logged on fetch failure.

        If ``auth`` is released (or the adapter closed) after this provider
        was built, each turn logs a warning and returns ``base`` alone.

        Args:
            base: Base system instructions the customer owns. The block is
                always appended when ``instructions_provider`` runs; the
                map is server-, pinned-, or empty-{} depending on fetch
                outcome.
            session_id: Beacon session this Agent will drive. Pinned to
                this provider; reuse the adapter + call
                ``instructions_provider`` again for a new conversation.
            owner_id: Ignored for a ``ContextAuth`` / ``ApiKeyAuth``; must
                match a ``UserContextAuth``'s user.
            auth: Required. Every turn fetches on its connection.

        Raises:
            RuntimeError: If the adapter was constructed with
                ``use_async=False`` — the Agents SDK ``instructions``
                callable is async-only — or ``auth`` was released.
            ValueError: Without ``auth=``, if an ``owner_id=`` differs
                from a ``UserContextAuth``'s (already known) user id, or if
                ``session_id`` belongs to another (already known) owner.
                A turn raises the same once an unknown owner resolves.
        """
        if not self._use_async:
            raise RuntimeError(
                "OpenAIAdapter.instructions_provider() requires use_async=True; "
                "the Agents SDK instructions callable is async-only."
            )
        # Check the owner and connection now so a bad call fails fast at
        # Agent construction, not on the first turn (no token exchange here —
        # it would block the event loop).
        user = require_auth(auth, _NAME)
        self._check_open()
        known = self._known_owner(user, owner_id)
        if known is not None:
            self._check_session(session_id, known)

        async def _provider(run_context: Any, agent: Any) -> str:
            if self._gone(user):
                logger.warning(
                    "[OpenAI] instructions_provider [session=%s]: the auth was "
                    "released or the adapter closed; returning base instructions",
                    session_id[:8],
                )
                return base
            _, owner, conn = await self._resolve(
                session_id, owner_id, user, fallback=False,
            )
            self._claim(session_id, owner)
            catalog = self._catalog
            # Snapshot-then-mark mirrors the Claude adapter: a failed fetch
            # does NOT retry. Uses its own gate (not shared with ``push()``'s
            # fast-context seed) so either call order works.
            is_open = session_id not in self._catalog_fetched_sessions
            self._catalog_fetched_sessions.add(session_id)
            if is_open:
                try:
                    fetched = await conn.retrieval.get_context_pack_list(
                        agent_id=self.agent_id,
                    )
                except Exception as e:
                    logger.warning(
                        "instructions_provider pack list fetch failed "
                        "[session=%s]: %s: %s",
                        session_id[:8], type(e).__name__, e,
                    )
                    # Preserve "server catalog wins once seen": only degrade
                    # to the pinned view if no prior session has populated
                    # the allow set. Empty pinned → empty block, tool
                    # rejects everything.
                    if not catalog.allowed_ids:
                        self._publish_catalog(self._build_pinned_catalog())
                else:
                    if fetched is None:  # no catalog: same as a failed fetch
                        if not catalog.allowed_ids:
                            self._publish_catalog(self._build_pinned_catalog())
                    else:
                        self._update_context_pack_list(fetched)
            parts = [base] if base else []
            # The instruction explains the catalog; with no packs it is only cost.
            if catalog.allowed_ids:
                instruction = await catalog.prompt.get(session_id, conn.retrieval)
                if not catalog.prompt.present_in(base, instruction):
                    parts.append(instruction)
            if catalog.block:
                parts.append(catalog.block)
            return "\n\n".join(parts)

        return _provider

    # ─── Public API: On-demand memory tool ─────────────────────────

    def make_context_retrieval_tool(
        self,
        session_id: str | None = None,
        owner_id: str | None = None,
        *,
        auth: PerCallAuth | None = None,
    ) -> Any:
        """Return an OpenAI Agents SDK ``@function_tool`` for cross-session memory.

        The returned callable is decorated with ``agents.function_tool`` so it
        plugs straight into an Agents SDK ``Agent(tools=[...])`` list. The tool
        reads cross-session profile context — the model passes an optional
        ``topic`` hint to signal what it is reaching for; the hint is logged
        for audit only (the Beacon read is scoped to owner + agent).

        Owner and session are bound server-side here so the model never passes
        a customer id. Without ``session_id`` each call reads the owner's most
        recently written session (never another owner's); ``not_ready`` while
        the owner has none.

        ``auth`` (required) picks the owner and connection, resolved on each
        call; ``owner_id`` is ignored for a ``ContextAuth`` / ``ApiKeyAuth``.
        Building the tool with a released ``auth`` raises ``RuntimeError``; a
        tool whose auth is released later returns ``not_ready``.
        """
        _require_sdk("make_context_retrieval_tool")
        from agents import function_tool  # type: ignore[import-not-found]

        adapter = self
        bound_session = session_id
        bound_owner = owner_id
        bound_auth = require_auth(auth, _NAME)
        self._users.check_usable(bound_auth)

        @function_tool(
            name_override="recall_customer_context",
            description_override=(
                "Look up what we already know about this customer from past "
                "conversations (cross-session memory). Call this when "
                "answering would benefit from memory the current conversation "
                "hasn't covered yet — the customer's plan or account details, "
                "issues raised before, stated preferences, or anything they'd "
                "expect you to remember. You do NOT need to call it for small "
                "talk or when the current conversation already holds the answer."
            ),
        )
        async def recall_customer_context(topic: str = "") -> str:
            """Return cross-session customer context, scoped to this agent."""
            import json as _json
            # Resolve BEFORE consulting the cache: it is keyed by connection,
            # so one auth never reads another's payload.
            try:
                sid, owner, conn = await adapter._resolve(
                    bound_session, bound_owner, bound_auth,
                )
            except (ValueError, RuntimeError):
                logger.info(
                    "[OpenAI] recall_customer_context: owner=%r session_id=%r "
                    "topic=%r → not_ready (no owner or connection)",
                    bound_owner, bound_session, topic,
                    exc_info=True,
                )
                return _json.dumps({
                    "status": "not_ready",
                    "message": (
                        "Context recall is not available for this turn — no "
                        "owner or open connection."
                    ),
                }, indent=2)
            if sid is None:
                logger.info(
                    "[OpenAI] recall_customer_context: topic=%r → not_ready "
                    "(the owner has no session yet)", topic,
                )
                return _json.dumps({
                    "status": "not_ready",
                    "message": (
                        "Context recall is not available for this turn — "
                        "there is no conversation yet."
                    ),
                }, indent=2)
            # The turn's first recall serves the payload the auto-seed read
            # (one Beacon round-trip saved); later recalls read live, so
            # nothing stale is served after the turn's writes.
            context = adapter._seeded_contexts.pop((sid, conn.key), None)
            if context is None:
                context = await adapter.get_context(
                    sid,
                    owner_id=bound_owner,
                    auth=bound_auth,
                )
            has_context = bool(context and context.get("userContext"))
            logger.info(
                "[OpenAI] recall_customer_context: owner=%r session_id=%r "
                "topic=%r → has_context=%s",
                owner,
                sid,
                topic,
                has_context,
            )
            payload = context or {"userContext": []}
            return _json.dumps(payload, indent=2)

        return recall_customer_context

    def make_get_context_pack_tool(
        self,
        valid_pack_ids: list[str],
        session_id: str | None = None,
        owner_id: str | None = None,
        *,
        auth: PerCallAuth | None = None,
        param_defaults: dict[str, Any] | None = None,
        timeout: float | None = CONTEXT_PACK_TIMEOUT_S,
    ) -> Any:
        """Return an OpenAI Agents SDK ``@function_tool`` for the pack-scoped read.

        This is the pack-scoped read (POST GetContext) — the
        agent asks for one server-advertised ``context_pack`` of structured
        detail instead of the fast/deep profile read
        :meth:`make_context_retrieval_tool` does. It is the OpenAI counterpart
        of the Claude/ADK/LangGraph ``make_get_context_pack_tool`` — same
        capability in every adapter, so any agent built from QUICKSTART can
        offer packs.

        One adapter supports at most one pack-tool pinned set: calling this
        method a second time with a different ``valid_pack_ids`` raises
        ``RuntimeError``. The pinned set is agent configuration. Build a second adapter instance for a second
        agent.

        The pinned ids are the catalog until a server catalog
        fetch (via :meth:`instructions_provider`) replaces it with the richer
        server metadata, so a tools-only integrator (no
        ``instructions_provider`` wired) still gets a working pack tool.
        The catalog is per agent, shared by every user of the adapter.

        Args:
            valid_pack_ids: the pack ids this agent advertises. Published to
                the adapter so :meth:`instructions_provider` can surface them
                in the ``[Available context packs]`` block when the server
                catalog is empty or unreachable — the block and this tool's
                allow set are then guaranteed to agree. Any id outside the
                catalog is rejected with
                ``{"status": "invalid_pack"}`` without a pack request.
            session_id / owner_id: bind this tool to a conversation / owner
                (as with :meth:`make_context_retrieval_tool`). Without
                ``session_id`` each call reads the owner's most recently
                written session; ``not_ready`` while the owner has none.
            auth: required. The read runs on its connection (owner = what it
                resolves to), resolved on each call. Building the tool with a
                released ``auth`` raises ``RuntimeError``; a tool whose auth
                is released later is ``not_ready``.
            param_defaults: fixed pack ``params`` merged into every call. The
                model's ``params`` JSON overrides those keys. Blank values are
                omitted.
            timeout: per-call HTTP timeout for the (slow, deep) pack POST;
                defaults to :data:`agentic_context.CONTEXT_PACK_TIMEOUT_S`.

        The tool is best-effort: it NEVER raises. Beyond ``invalid_pack`` it
        returns ``{"status": "ok", "context": {...}}`` on success or
        ``{"status": "not_ready", "detail": ...}`` on any failure (endpoint
        not deployed, sync mode, auth/init failure, timeout) — matching the
        PREVIEW contract in :data:`agentic_context.CONTEXT_PACK_INSTRUCTION`
        so the agent degrades instead of failing.
        """
        _require_sdk("make_get_context_pack_tool")
        from agents import function_tool  # type: ignore[import-not-found]

        import json as _json

        adapter = self
        bound_session = session_id
        bound_owner = owner_id
        bound_auth = require_auth(auth, _NAME)
        self._users.check_usable(bound_auth)
        defaults = dict(param_defaults or {})
        # One adapter supports at most one pack-tool pinned set (agent
        # configuration the catalog degrades to). A second call with
        # a different list would silently change it under the first tool.
        # Build a second adapter instance for a second agent instead.
        new_pinned = list(valid_pack_ids)
        if self._pinned_valid_pack_ids and self._pinned_valid_pack_ids != new_pinned:
            raise RuntimeError(
                "make_get_context_pack_tool was already called on this adapter "
                f"with pinned ids {self._pinned_valid_pack_ids!r}; a second "
                f"call with {new_pinned!r} would change the pinned catalog "
                "under the first tool. Build a second OpenAIAdapter instance "
                "for a second pack tool."
            )
        # Seed the catalog from pinned eagerly so a tools-only integrator
        # (no ``instructions_provider``) still has a working pack tool. A
        # successful server fetch from ``_provider`` overrides it later.
        self._pinned_valid_pack_ids = new_pinned
        if not self._catalog.allowed_ids:
            self._publish_catalog(self._build_pinned_catalog())

        @function_tool(
            name_override="get_context_pack",
            description_override=(
                "Retrieve one named context pack for the current subject. "
                "This is the same read as getContext(contextPack).\n\n"
                "The \"[Available context packs]\" block lists each pack's "
                "description and its data needs. If a pack or one of its data "
                "needs would help answer the user's question, call this tool "
                "with that pack's id as `context_pack_id`.\n\n"
                "Pass parameter values in `params`, a JSON object whose keys "
                "are the parameter names from those data needs. Use values "
                "you can determine from the conversation. If you cannot "
                "determine a value, ask the user, or omit that key. Do not "
                "invent a value and do not send an empty string. A data need "
                "that declares an omitted parameter may be absent from the "
                "result; answer from the data needs that did return.\n\n"
                + CONTEXT_PACK_VERSION_GUIDANCE
            ),
        )
        async def get_context_pack(
            context_pack_id: str,
            params: str = "",
            context_pack_version: int | None = None,
        ) -> str:
            def envelope(payload: dict) -> str:
                return _json.dumps(payload, indent=2)

            # Reject non-integer context_pack_version at the SDK boundary so a
            # bad value never masquerades as "omitted" (which would silently
            # bypass versioning).
            if context_pack_version is not None and (
                isinstance(context_pack_version, bool)
                or not isinstance(context_pack_version, int)
            ):
                logger.warning(
                    "[OpenAI] get_context_pack: %r rejected non-integer "
                    "context_pack_version=%r",
                    context_pack_id, context_pack_version,
                )
                return envelope({
                    "status": "invalid_version",
                    "context_pack_id": context_pack_id,
                    "message": (
                        "`context_pack_version` must be an integer from the "
                        "catalog's `version` field. Re-call with the integer "
                        "value, or omit it if the catalog entry has no version."
                    ),
                })

            def not_ready(reason: str) -> dict:
                logger.info(
                    "[OpenAI] get_context_pack: %r → not_ready (%s)",
                    context_pack_id, reason,
                )
                return {
                    "status": "not_ready",
                    "context_pack_id": context_pack_id,
                    "message": (
                        "Context pack retrieval is a preview capability and "
                        "is not available in this environment yet. Fall back "
                        "to the context you already have."
                    ),
                    "detail": reason,
                }

            # Pack POST is awaited — needs the async retrieval client. Sync
            # mode degrades to not_ready.
            if not adapter._use_async:
                return envelope(not_ready(
                    "pack read requires async mode (use_async=True)"
                ))

            # Unbound tools read the owner's own last session — never the
            # adapter's, so concurrent users never see each other's packs.
            try:
                sid, resolved_owner, conn = await adapter._resolve(
                    bound_session, bound_owner, bound_auth,
                )
            except (ValueError, RuntimeError):
                # The reason can name owners; keep it out of the model's view.
                logger.info(
                    "[OpenAI] get_context_pack: no connection for session %r",
                    bound_session, exc_info=True,
                )
                return envelope(not_ready("no open connection for this turn"))
            if sid is None:
                return envelope(not_ready("no session for this owner yet"))
            catalog = adapter._catalog

            # Enforce CONTEXT_PACK_VERSION_GUIDANCE at the SDK boundary: when
            # the model omits ``context_pack_version`` and the catalog has one for this pack, fill it in.
            if context_pack_version is None:
                context_pack_version = catalog.versions.get(context_pack_id)

            allowed = catalog.allowed_ids
            if context_pack_id not in allowed:
                logger.info(
                    "[OpenAI] get_context_pack: invalid pack id %r",
                    context_pack_id,
                )
                return envelope({
                    "status": "invalid_pack",
                    "context_pack_id": context_pack_id,
                    "valid_pack_ids": sorted(allowed),
                    "message": (
                        f"'{context_pack_id}' is not an available context pack. "
                        f"Valid pack ids: {', '.join(sorted(allowed))}."
                    ),
                })

            # owner_id is bound server-side from the resolved owner — never
            # taken from the model. Blank parameter values are omitted so a
            # data need that requires them is skipped rather than queried empty.
            sent = context_pack_params(params, "", defaults)

            logger.info(
                "[OpenAI] get_context_pack: %r params=%s version=%s",
                context_pack_id, sorted(sent), context_pack_version,
            )
            try:
                payload = await conn.retrieval.get_context_pack(
                    sid,
                    resolved_owner,
                    adapter.agent_id,
                    context_pack_id,
                    params=sent,
                    owner_type=conn.owner_type,
                    context_pack_version=context_pack_version,
                    timeout=timeout,
                )
            except Exception as e:
                # Log the full exception server-side; return only its TYPE.
                # repr(e) can carry request URLs, tokens, or upstream error
                # text, which must not reach the model.
                logger.warning(
                    "[OpenAI] get_context_pack: %r request failed",
                    context_pack_id, exc_info=True,
                )
                return envelope(not_ready(
                    f"request failed: {type(e).__name__}"
                ))

            mismatch = version_mismatch_entry(payload)
            if mismatch is not None:
                logger.info(
                    "[OpenAI] get_context_pack: %r → version_expired "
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
                if isinstance(latest, int) and not isinstance(latest, bool):
                    catalog.versions[context_pack_id] = latest
                else:
                    catalog.versions.pop(context_pack_id, None)
                catalog.block = patch_pack_version_in_catalog(
                    catalog.block, context_pack_id, latest,
                )
                return envelope({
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
                })

            logger.info(
                "[OpenAI] get_context_pack: %r → ok", context_pack_id,
            )
            return envelope({
                "status": "ok",
                "context_pack_id": context_pack_id,
                "context": payload,
            })

        return get_context_pack

    def default_tools(
        self,
        session_id: str | None = None,
        owner_id: str | None = None,
        *,
        valid_pack_ids: list[str] | None = None,
        auth: PerCallAuth | None = None,
    ) -> list[Any]:
        """SDK-provided Agents SDK tools for this adapter.

        Convenience helper that returns both on-demand memory tools in one
        call, matching the Claude/ADK/LangGraph ``default_tools`` shape::

            agent = Agent(
                ...,
                tools=[*adapter.default_tools(session_id, auth=auth), *my_tools],
            )

        Pass the same ``session_id`` used by
        :meth:`instructions_provider` / :meth:`run_hooks`; unbound tools read
        the owner's most recently written session.

        Includes:

        - ``recall_customer_context`` — fast/deep profile read.
        - ``get_context_pack`` — named-pack read for structured detail. The
          tool reads from the adapter's catalog, which starts as
          ``valid_pack_ids`` (tools-only integrators get a working pack tool
          with no ``instructions_provider`` wired) and degrades to it if the
          server catalog fetch returns empty or fails. A successful server
          catalog fetch replaces both the allow set and LLM-visible
          block.

        ``auth=`` (required) binds both tools to one end user (see
        :meth:`make_context_retrieval_tool`).

        Kept separate from :meth:`make_context_retrieval_tool` /
        :meth:`make_get_context_pack_tool` so integrators who want a custom
        tool list can still reach the primitives.
        """
        return [
            self.make_context_retrieval_tool(session_id, owner_id, auth=auth),
            self.make_get_context_pack_tool(
                list(valid_pack_ids or []),
                session_id,
                owner_id,
                auth=auth,
            ),
        ]

    # ─── Public API: Streaming hooks ──────────────────────────────

    def run_hooks(
        self,
        session_id: str,
        owner_id: str | None = None,
        *,
        user_input: str | list[dict] | None = None,
        next_hooks: Any = None,
        auth: PerCallAuth | None = None,
    ) -> Any:
        """Return an Agents SDK ``RunHooks`` that ingests this run as one turn.

        Create one per ``Runner.run`` and pass the turn's user input::

            hooks = adapter.run_hooks(session_id, user_input=user_text, auth=auth)
            try:
                result = await Runner.run(agent, user_text, hooks=hooks)
            finally:
                await hooks.flush()

        One hooks object is one turn: every Record it produces — the user
        message, then ``agent_response`` / ``agent_reasoning`` / ``tool_call``
        from ``on_llm_end`` and ``tool_result`` from ``on_tool_end`` — shares
        one ``interaction_id`` (exposed as ``hooks.interaction_id``) and is
        posted in **one** ``/entries`` batch when the run reaches its final
        output (``on_agent_end``).

        If the run ends without a final output (an exception, an input
        guardrail tripwire, an approval interruption, a cancelled stream),
        ``on_agent_end`` never fires; ``hooks.flush()`` posts what was
        captured. It is idempotent, so calling it in ``finally`` as above is
        always safe. Until then the turn is held in memory; :meth:`close`
        posts any turn left unflushed (with a warning). An output guardrail
        runs after ``on_agent_end``, so a blocked output is still ingested.

        With ``Runner.run_streamed`` put the ``stream_events()`` loop inside
        the ``try`` — ``run_streamed`` itself returns before the run executes,
        so flushing right after it would split the turn::

            hooks = adapter.run_hooks(session_id, user_input=user_text, auth=auth)
            result = Runner.run_streamed(agent, user_text, hooks=hooks)
            try:
                async for event in result.stream_events():
                    ...
            finally:
                await hooks.flush()

        ``user_input`` is the new input for this turn only — a string, or a
        list of message / Responses items. Don't pass prior history: it would
        be written again (``event_id`` is not sent, so nothing is deduped).
        Omit it if you already ``push`` the user message yourself, and when
        resuming an interrupted run from its ``RunState`` (the user message
        was already recorded by the first run).

        Under ``context_mode="auto"`` the first run for a session seeds Beacon
        fast context (``on_agent_start``), exactly as the first :meth:`push`
        does. The seed is awaited before the first model call; if it fails it
        is retried on the next agent start.

        Pass ``next_hooks=`` to compose with the customer's existing ``RunHooks``.
        Both will run on every lifecycle event; the adapter's work runs first
        and swallows its own exceptions so the customer's hook always fires.

        ``auth`` (required) picks the owner and connection the turn posts
        on: ``xid`` for a ``ContextAuth`` / ``ApiKeyAuth`` (``owner_id``
        ignored), the signed-in user for a ``UserContextAuth``. For a user
        whose token was never exchanged, the exchange runs (async) on the
        first hook (``on_agent_start``). Hooks never abort the run: if that
        exchange fails, the error is logged, this turn's records are dropped,
        and later hooks skip ingestion. A missing ``auth=``, or an
        ``owner_id=`` that differs from a known signed-in user's id, raises
        ``ValueError`` here, before the run starts; a released ``auth``
        raises ``RuntimeError``. A session belongs to the first owner that
        writes it: a different owner raises ``ValueError`` here when the
        owner is known, otherwise on the first hook (the turn is dropped).
        If the auth is released while the run is still going, the turn's
        records are dropped with a warning.

        Streaming is async-only — raises ``RuntimeError`` under ``use_async=False``.
        """
        if not self._use_async:
            raise RuntimeError(
                "OpenAIAdapter.run_hooks() requires use_async=True; the "
                "Agents SDK RunHooks interface is async-only."
            )
        # Resolve the owner up front when it is known without a token
        # exchange; otherwise the hooks resolve it (async) before buffering
        # anything.
        user = require_auth(auth, _NAME)
        self._check_open()
        owner = self._known_owner(user, owner_id)  # a released auth raises here
        if owner:
            self._check_session(session_id, owner)
        cls = _build_run_hooks_class()
        return cls(
            self, session_id, owner, next_hooks, user_input, user,
            requested_owner=owner_id,
        )

    # ─── Public API: Shutdown ─────────────────────────────────────

    async def close(self) -> None:
        """Close every session manager and connection. Idempotent.

        Turns captured by ``run_hooks`` but never flushed are posted first.
        Then every auth's connection closes.
        Local cleanup only (no Beacon call); later calls raise
        ``RuntimeError``.
        """
        async def prepare() -> None:
            for hooks in list(self._unflushed_hooks):
                logger.warning(
                    "[OpenAI] run_hooks turn %s was never flushed; posting it at "
                    "close(). Call `await hooks.flush()` in a finally after "
                    "Runner.run so a run that ends without a final output is "
                    "ingested right away.", hooks.interaction_id,
                )
                await hooks.flush()
            self._catalog.prompt.clear()

        async def leftovers() -> None:
            # Managers on no live connection (none expected).
            managers = list(self._managers.values())
            self._managers.clear()
            if self._use_async:
                await self._close_managers(managers)
            else:
                self._close_managers_sync(managers)

        # Each connection closes its own managers first (on_close). Runs
        # once; an overlapping close() waits for it.
        await self._conns.aclose(prepare=prepare, finish=leftovers)

    # ─── Internal ─────────────────────────────────────────────────

    async def _maybe_seed_fast_context(
        self, session_id: str, owner_id: str | None, auth: Any = None,
    ) -> None:
        """Seed Beacon fast context on a session's first turn (``auto`` only).

        Shared by :meth:`push` and the ``run_hooks`` path, so whichever runs
        first for a session seeds it. ``owner_id`` is the call's resolved
        owner; the cached payload is keyed by (session, connection) and the
        recall tool serves it once.
        """
        is_open = session_id not in self._fast_context_seeded
        if not self._should_inject_fast_context(session_id, is_open=is_open):
            self._fast_context_seeded.add(session_id)
            return
        try:
            _, _, conn = await self._resolve(
                session_id, owner_id, auth, fallback=False,
            )
            payload = await self.get_context(
                session_id, owner_id=owner_id, auth=auth,
            )
        except Exception as e:  # noqa: BLE001
            # Fast-context seed is best-effort — a Beacon failure must
            # never break the turn. Mirrors the Claude hook.
            # Leave the session un-seeded so the next turn retries.
            logger.debug(
                "[OpenAI] auto fast-context seed failed (best-effort): %s", e,
            )
        else:
            if payload:
                self._seeded_contexts[(session_id, conn.key)] = payload
            self._fast_context_seeded.add(session_id)

    @staticmethod
    def _collect_entries(
        messages: list[dict] | None,
        items: list[dict] | None,
    ) -> list[dict]:
        """Combine the two accepted input shapes into one entry list."""
        entries: list[dict] = []
        if messages:
            entries.extend(messages)
        if items:
            entries.extend(items)
        return entries


# ─── Module-level helpers ──────────────────────────────────────────


_CONTEXT_MODES = ("auto", "manual")


def _normalize_context_mode(mode: str) -> str:
    """Validate + canonicalize a context_mode value — same shape as the Claude adapter."""
    normalized = str(mode).strip().lower().replace("_", "-").replace(" ", "-")
    if normalized not in _CONTEXT_MODES:
        raise ValueError(
            f"context_mode must be one of {_CONTEXT_MODES!r}; got {mode!r}."
        )
    return normalized


def _normalize_item(item: Any) -> dict:
    """Serialize a Responses API output item (pydantic model or dict) to a dict."""
    if isinstance(item, dict):
        return item
    if hasattr(item, "model_dump"):
        try:
            return item.model_dump()
        except Exception:  # noqa: BLE001 — fall through to attr dump
            pass
    if hasattr(item, "__dict__"):
        return dict(item.__dict__)
    return {}


def _build_run_hooks_class() -> type:
    """Lazily build ``BeaconRunHooks`` — needs ``agents.lifecycle.RunHooks``.

    Deferred so the adapter module stays importable when ``openai-agents`` is
    absent. Mirrors ``make_context_retrieval_tool``'s lazy-import pattern.
    """
    _require_sdk("run_hooks")
    import json as _json
    from uuid import uuid4 as _uuid4

    from agents.lifecycle import RunHooks  # type: ignore[import-not-found]

    # openai-agents <0.3 ships RunHooks without on_llm_start / on_llm_end.
    # The streaming path depends on both — degrade loudly instead of silently
    # dropping every assistant response, reasoning, and tool_call.
    _required = ("on_llm_start", "on_llm_end")
    _missing = [m for m in _required if not hasattr(RunHooks, m)]
    if _missing:
        raise ImportError(
            "OpenAIAdapter.run_hooks() requires openai-agents >= 0.3 "
            f"(installed version is missing {_missing} on agents.lifecycle.RunHooks). "
            "Upgrade with:\n\n    pip install -U 'openai-agents>=0.3'\n"
        )

    # Items the Agents SDK Chat Completions converter can't give a real id —
    # see transformer._SDK_PLACEHOLDER_ID. Keeping the string out of
    # _seen_item_ids avoids dropping every message after the first.
    _PLACEHOLDER_ID = "__fake_id__"

    def _real_item_id(item: dict) -> str:
        """Native item id, treating __fake_id__ and empty as absent."""
        for key in ("call_id", "id"):
            raw = item.get(key)
            if raw and str(raw) != _PLACEHOLDER_ID:
                return str(raw)
        return ""

    class BeaconRunHooks(RunHooks):
        """Captures one Agents SDK run as one Beacon turn.

        One instance is one turn for one ``(session_id, owner_id)``. Create a
        fresh one per ``Runner.run`` call via :meth:`OpenAIAdapter.run_hooks`:
        the instance owns the turn's ``interaction_id``, its record buffer and
        its dedup state (``_seen_item_ids``).
        """

        def __init__(
            self,
            adapter: Any,
            session_id: str,
            owner_id: str | None,
            next_hooks: Any = None,
            user_input: str | list[dict] | None = None,
            auth: Any = None,
            *,
            requested_owner: str | None = None,
        ) -> None:
            super().__init__()
            self._adapter = adapter
            self._session_id = session_id
            # None only for a signed-in user whose token was never exchanged:
            # _ensure_owner resolves it (async) before anything is buffered.
            self._owner_id = owner_id
            self._requested_owner = requested_owner
            # The call's per-call auth.
            self._auth = auth
            self._next = next_hooks
            # Dedupe across repeated on_llm_end calls within one agent run. The
            # SDK gives each Responses item a stable id (or call_id); items
            # without one (reasoning w/o id) are ingested every time, and
            # nothing dedupes them downstream (event_id is not sent).
            self._seen_item_ids: set[str] = set()
            # The whole run is one turn: every record shares this id and is
            # posted in one batch by flush().
            self.interaction_id = f"turn-{session_id}-{_uuid4().hex[:12]}"
            self._pending: list[Any] = []
            # Running fallback-id idx across this turn's _buffer calls, so two
            # id-less items (Chat Completions __fake_id__, reasoning without
            # an id) in one turn don't share a local event_id.
            self._fallback_offset = 0
            self._deferred_input: list[dict] = []
            # Set once the adapter's own work failed (token exchange, owner
            # refusal, released auth): later hooks skip it, so the
            # customer's run is never aborted by ingestion.
            self._dead = False
            if user_input:
                entries = (
                    [{"role": "user", "content": user_input}]
                    if isinstance(user_input, str) else list(user_input)
                )
                if self._owner_id is None:
                    self._deferred_input = entries
                    # Tracked so release()/close() still post it.
                    self._adapter._unflushed_hooks.add(self)
                else:
                    self._buffer(entries)

        async def _ensure_owner(self) -> None:
            """Resolve a not-yet-exchanged user's owner, then buffer the user input.

            A released auth raises ``RuntimeError`` before any token exchange.
            """
            if self._owner_id is not None or self._auth is None:
                return
            owner = await self._adapter._users.owner(self._auth, self._requested_owner)
            # One session, one owner: refuse before buffering anything.
            self._adapter._check_session(self._session_id, owner)
            self._owner_id = owner
            deferred, self._deferred_input = self._deferred_input, []
            self._buffer(deferred)

        def _drop(self, error: BaseException) -> None:
            """Stop this turn after the adapter's own work failed; never raises."""
            self._dead = True
            dropped = len(self._pending) + len(self._deferred_input)
            self._pending, self._deferred_input = [], []
            self._adapter._unflushed_hooks.discard(self)
            # A released / closed auth is the app's own doing: warn, not error.
            log = logger.warning if self._released() else logger.error
            log(
                "[OpenAI] run_hooks turn %s stopped ingesting (%s: %s); "
                "%d record(s) dropped. The agent run continues.",
                self.interaction_id, type(error).__name__, error,
                dropped,
            )

        def _released(self) -> bool:
            return self._auth is not None and self._adapter._gone(self._auth)

        async def _guard(self, work: Any) -> None:
            """Run the adapter's part of a hook; a failure ends this turn's ingestion."""
            if self._dead:
                return
            if self._released():
                self._drop(RuntimeError("the auth was released"))
                return
            try:
                await work()
            except Exception as e:  # noqa: BLE001 — hooks never abort the run
                self._drop(e)

        def _buffer(self, items: list[dict]) -> None:
            if not items:
                return
            transformer = self._adapter._transformer
            records = transformer.transform(
                items, self._session_id,
                owner_id=self._owner_id,
                interaction_id=self.interaction_id,
                fallback_offset=self._fallback_offset,
            )
            self._fallback_offset = transformer.fallback_count
            if records:
                self._pending.extend(records)
                self._adapter._unflushed_hooks.add(self)

        async def flush(self) -> None:
            """Post the records captured so far as one batch. Idempotent; never raises."""
            if self._dead:
                return
            if self._released():
                # Buffered after release()'s flush: never post on a released auth.
                self._drop(RuntimeError("the auth was released"))
                return
            try:
                await self._ensure_owner()
            except Exception as e:  # noqa: BLE001
                # No owner (exchange failed, refused, released): nothing can post.
                self._drop(e)
                return
            records, self._pending = self._pending, []
            try:
                if not records:
                    return
                await self._adapter.ingest(
                    self._session_id, records,
                    owner_id=self._owner_id,
                    auth=self._auth,
                )
            except Exception as e:  # noqa: BLE001
                # Hooks are best-effort: a Beacon failure must never break the
                # agent's run. Mirror the IngestionCallbacks contract.
                logger.error(
                    "[OpenAI] run_hooks ingest failed; %d record(s) dropped: %s",
                    len(records), e,
                )
            finally:
                # Records a hook buffered while this flush awaited stay tracked.
                if not self._pending and not self._deferred_input:
                    self._adapter._unflushed_hooks.discard(self)

        async def on_llm_end(
            self, context: Any, agent: Any, response: Any,
        ) -> None:
            async def work() -> None:
                await self._ensure_owner()
                output = getattr(response, "output", None) or []
                items: list[dict] = []
                for raw in output:
                    item = _normalize_item(raw)
                    if not item:
                        continue
                    item_id = _real_item_id(item)
                    if item_id and item_id in self._seen_item_ids:
                        continue
                    if item_id:
                        self._seen_item_ids.add(item_id)
                    items.append(item)
                self._buffer(items)

            await self._guard(work)
            if self._next is not None:
                await self._next.on_llm_end(context, agent, response)

        async def on_tool_end(
            self, context: Any, agent: Any, tool: Any, result: object,
        ) -> None:
            # Build a function_call_output pseudo-item. The transformer resolves
            # the tool name from _tool_names (populated by the matching
            # function_call in on_llm_end), so the Trace record carries Name.
            #
            # Computer and local-shell tool callbacks receive a bare
            # RunContextWrapper with no tool_call_id. The transformer's
            # fallback event_id is slot-based (idx=0 per on_tool_end call), so
            # every empty-id invocation would share one event_id.
            # Mint a per-invocation uuid when the SDK gives us nothing so each
            # tool_result gets a distinct event_id.
            async def work() -> None:
                await self._ensure_owner()
                raw_call_id = getattr(context, "tool_call_id", None) or ""
                if raw_call_id and raw_call_id != _PLACEHOLDER_ID:
                    call_id = raw_call_id
                else:
                    call_id = f"tool-{_uuid4().hex}"
                if isinstance(result, str):
                    output_text = result
                else:
                    try:
                        output_text = _json.dumps(result, default=str)
                    except (TypeError, ValueError):
                        output_text = str(result)
                item = {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output_text,
                }
                self._buffer([item])

            await self._guard(work)
            if self._next is not None:
                await self._next.on_tool_end(context, agent, tool, result)

        # Pass-through for the other lifecycle methods — don't drop user hooks.
        async def on_agent_start(self, context: Any, agent: Any) -> None:
            async def work() -> None:
                # A not-yet-exchanged user's owner resolves here; a failure
                # (owner_id with auth=, released auth) stops this
                # turn's ingestion and is logged — the run itself goes on.
                await self._ensure_owner()
                # First run for a session seeds fast context under "auto" (the
                # adapter gates it per session, so later agents/turns no-op).
                await self._adapter._maybe_seed_fast_context(
                    self._session_id, self._owner_id, self._auth,
                )

            await self._guard(work)
            if self._next is not None:
                await self._next.on_agent_start(context, agent)

        async def on_agent_end(
            self, context: Any, agent: Any, output: Any,
        ) -> None:
            # Final output reached: the turn is complete — one POST.
            await self.flush()
            if self._next is not None:
                await self._next.on_agent_end(context, agent, output)

        async def on_handoff(
            self, context: Any, from_agent: Any, to_agent: Any,
        ) -> None:
            if self._next is not None:
                await self._next.on_handoff(context, from_agent, to_agent)

        async def on_llm_start(
            self,
            context: Any,
            agent: Any,
            system_prompt: str | None,
            input_items: list[Any],
        ) -> None:
            if self._next is not None:
                await self._next.on_llm_start(
                    context, agent, system_prompt, input_items,
                )

        async def on_tool_start(
            self, context: Any, agent: Any, tool: Any,
        ) -> None:
            if self._next is not None:
                await self._next.on_tool_start(context, agent, tool)

    return BeaconRunHooks
