# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Agentforce adapter for agent-context-sdk (the Agentforce Agent API).

Agentforce runs the agent in Salesforce; your backend reaches it through the
Agent API. The adapter opens the Agent API session with the conversation's
Agent Memory context in a ``customer_context`` variable, sends each turn and
posts it::

    adapter = AgentforceAdapter("support-bot", agentforce_agent_id="0Xx...",
                                instance_url="https://acme.my.salesforce.com")
    auth = ContextAuth(..., aid="support-bot", xid=end_user_id)
    turn = await adapter.send("Where is my order?", session_id="conv-123",
                              auth=auth, agentforce_token=agent_api_token)
    print(turn.text)
    ...
    await adapter.end("conv-123", auth=auth, agentforce_token=agent_api_token)
    await adapter.release(auth)   # when this user is done
    await adapter.close()         # at app shutdown

Add a Text context variable named ``customer_context`` to the agent and
reference it in its instructions. The Agent API session id is Agentforce's;
the Agent Memory conversation is ``session_id``. Agentforce runs its own
actions in Salesforce, so there is no client-side recall tool: the context
arrives in the variable when the Agent API session starts.

The adapter holds no credentials. Every Agent Memory call takes the end
user's ``auth=``; every Agent API call takes that turn's
``agentforce_token=`` (from your Agent API connected app).
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

import httpx
from agentic_context import Record
from agentic_context._connections import PerCallAuth
from agentic_context_openai.items_adapter import ContextFormatter, ItemsAdapterBase

logger = logging.getLogger(__name__)

AGENT_API = "https://api.salesforce.com/einstein/ai-agent/v1"
CONTEXT_VARIABLE = "customer_context"
# Agent API message types that carry text for the user.
_SAYS = {"Inform", "Failure", "Escalation"}


@dataclass
class AgentforceTurn:
    """One Agent API exchange: the reply text, the raw ``messages`` and the
    Agent API session it ran in. ``ended`` is set when Agentforce closed the
    session (a ``SessionEnded`` message)."""

    text: str
    session_id: str
    agentforce_session_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    ended: bool = False

    @property
    def escalated(self) -> bool:
        return any(m.get("type") == "Escalation" for m in self.messages)


@dataclass
class _Open:
    agentforce_session_id: str
    sequence: int = 0
    greeting: list[dict[str, Any]] = field(default_factory=list)


def items_from_messages(
    messages: list[dict[str, Any]],
    *,
    turn_id: str,
    user_text: str | None = None,
    at: datetime | None = None,
) -> list[dict[str, Any]]:
    """Responses items for one Agent API exchange: the user's text (if any),
    then each reply message with text. Ids come from Agentforce's message
    ids, falling back to ``{turn_id}-{n}``."""
    at = at or datetime.now(timezone.utc)
    items: list[dict[str, Any]] = []

    def stamp(n: int) -> str:
        return (at + timedelta(microseconds=n)).isoformat()

    if user_text:
        items.append({"type": "message", "role": "user", "content": user_text,
                      "id": f"{turn_id}-user", "timestamp": stamp(0)})
    for n, message in enumerate(messages, start=1):
        text = message.get("message")
        if message.get("type") not in _SAYS or not isinstance(text, str) or not text.strip():
            continue
        if message.get("isContentSafe") is False:
            continue
        items.append({"type": "message", "role": "assistant", "content": text,
                      "id": message.get("id") or f"{turn_id}-{n}", "timestamp": stamp(n)})
    return items


def reply_text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(
        m["message"] for m in messages
        if m.get("type") in _SAYS and isinstance(m.get("message"), str) and m.get("isContentSafe") is not False
    )


class AgentforceAdapter(ItemsAdapterBase):
    """Agentforce adapter: one instance per Agentforce agent, serving N users.

    Args:
        agent_id: The Agent Memory registered agent id.
        agentforce_agent_id: The Agentforce agent's id (``0Xx...``).
        instance_url: Your org's My Domain URL (the session's
            ``instanceConfig.endpoint``).
        client: An ``httpx.AsyncClient`` for the Agent API (the adapter
            makes one if omitted and closes only its own).
        bypass_user: ``True`` runs as the agent's assigned user (required
            with a client-credentials token); ``False`` as the token's user.
        context_variable: The agent's Text variable for Agent Memory context.
        api_base: The Agent API base URL.

    See :class:`ItemsAdapterBase` for ``dataspace``, ``context_mode`` ...
    """

    framework_name = "Agentforce"

    def __init__(
        self,
        agent_id: str,
        *,
        agentforce_agent_id: str = "",
        instance_url: str = "",
        client: httpx.AsyncClient | None = None,
        bypass_user: bool = True,
        context_variable: str = CONTEXT_VARIABLE,
        api_base: str = AGENT_API,
        **kwargs: Any,
    ) -> None:
        super().__init__(agent_id, **kwargs)
        self.agentforce_agent_id = agentforce_agent_id
        self.instance_url = instance_url
        self.bypass_user = bypass_user
        self.context_variable = context_variable
        self.api_base = api_base.rstrip("/")
        self._client = client
        self._own_client = client is None
        # (session_id, id(auth)) -> open Agent API session.
        self._open: dict[tuple[str, int], _Open] = {}

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=120)
        return self._client

    async def _call(self, method: str, path: str, token: str, body: dict[str, Any] | None = None,
                    headers: dict[str, str] | None = None) -> dict[str, Any]:
        if not token:
            raise ValueError("AgentforceAdapter needs agentforce_token= (an Agent API access token)")
        response = await self.client.request(
            method, f"{self.api_base}{path}", json=body, follow_redirects=False,
            headers={"Authorization": f"Bearer {token}", **(headers or {})},
        )
        if not 200 <= response.status_code < 300:
            raise RuntimeError(f"Agent API {method} {path.split('/')[1]} failed with HTTP {response.status_code}")
        return response.json() if response.content else {}

    # ─── Turns ────────────────────────────────────────────────────

    async def start(
        self,
        session_id: str,
        *,
        auth: PerCallAuth | None = None,
        agentforce_token: str = "",
        owner_id: str | None = None,
        variables: list[dict[str, Any]] | None = None,
        agentforce_agent_id: str | None = None,
        formatter: ContextFormatter | None = None,
    ) -> str:
        """Open the Agent API session for this conversation and user, with
        the context in the agent's variable. ``send`` calls this for you.
        Returns the Agent API session id."""
        user = self.check_auth(auth)
        key = (session_id, id(user))
        if key in self._open:
            return self._open[key].agentforce_session_id
        context = await self.seeded_context(session_id, owner_id, user, formatter)
        all_variables = list(variables or [])
        if context and not any(v.get("name") == self.context_variable for v in all_variables):
            all_variables.append({"name": self.context_variable, "type": "Text", "value": context})
        body: dict[str, Any] = {
            "externalSessionKey": str(uuid.uuid4()),
            "instanceConfig": {"endpoint": self.instance_url},
            "streamingCapabilities": {"chunkTypes": ["Text"]},
            "bypassUser": self.bypass_user,
        }
        if all_variables:
            body["variables"] = all_variables
        agent = agentforce_agent_id or self.agentforce_agent_id
        if not agent:
            raise ValueError("AgentforceAdapter needs agentforce_agent_id=")
        started = await self._call("POST", f"/agents/{quote(agent, safe='')}/sessions", agentforce_token, body)
        opened = _Open(started["sessionId"], greeting=list(started.get("messages") or []))
        self._open[key] = opened
        return opened.agentforce_session_id

    async def send(
        self,
        text: str,
        *,
        session_id: str,
        auth: PerCallAuth | None = None,
        agentforce_token: str = "",
        owner_id: str | None = None,
        variables: list[dict[str, Any]] | None = None,
        agentforce_agent_id: str | None = None,
        formatter: ContextFormatter | None = None,
    ) -> AgentforceTurn:
        """Send one user message and post the turn (best-effort: a failed
        post is logged, never raised). Opens the Agent API session on the
        first turn; ``variables`` pass through on this message."""
        if not text or not text.strip():
            raise ValueError("AgentforceAdapter.send needs text")
        user = self.check_auth(auth)
        await self.start(session_id, auth=user, agentforce_token=agentforce_token, owner_id=owner_id,
                         agentforce_agent_id=agentforce_agent_id, formatter=formatter)
        opened = self._open[(session_id, id(user))]
        opened.sequence += 1
        body: dict[str, Any] = {"message": {"sequenceId": opened.sequence, "type": "Text", "text": text}}
        if variables:
            body["variables"] = variables
        sid = quote(opened.agentforce_session_id, safe="")
        reply = await self._call("POST", f"/sessions/{sid}/messages", agentforce_token, body)
        messages = list(reply.get("messages") or [])
        turn_id = f"{opened.agentforce_session_id}-{opened.sequence}"
        items = items_from_messages(opened.greeting, turn_id=f"{opened.agentforce_session_id}-0")
        opened.greeting = []
        items += items_from_messages(messages, turn_id=turn_id, user_text=text)
        try:
            await self.push_items(session_id, items, owner_id=owner_id, interaction_id=turn_id, auth=user)
        except Exception:  # posting is best-effort: never fail the turn
            logger.warning("[Agentforce] ingest failed [session=%s]", session_id[:8], exc_info=True)
        ended = any(m.get("type") == "SessionEnded" for m in messages)
        if ended:
            self._open.pop((session_id, id(user)), None)
        return AgentforceTurn(text=reply_text(messages), session_id=session_id,
                              agentforce_session_id=opened.agentforce_session_id,
                              messages=messages, ended=ended)

    async def end(
        self,
        session_id: str,
        *,
        auth: PerCallAuth | None = None,
        agentforce_token: str = "",
        reason: str = "UserRequest",
    ) -> None:
        """End this user's Agent API session for the conversation (the
        Agent Memory conversation stays open for later sessions)."""
        user = self.check_auth(auth)
        opened = self._open.pop((session_id, id(user)), None)
        if opened is not None:
            await self._call("DELETE", f"/sessions/{quote(opened.agentforce_session_id, safe='')}",
                             agentforce_token, headers={"x-session-end-reason": reason})

    def agentforce_session_id(self, session_id: str, *, auth: PerCallAuth) -> str | None:
        opened = self._open.get((session_id, id(auth)))
        return opened.agentforce_session_id if opened else None

    # ─── Ingestion ────────────────────────────────────────────────

    def snapshot(
        self,
        session_id: str,
        messages: list[dict[str, Any]] = (),  # type: ignore[assignment]
        *,
        user_text: str | None = None,
        turn_id: str | None = None,
        owner_id: str | None = None,
    ) -> list[Record]:
        """Records for one Agent API exchange you ran yourself. Pure."""
        turn_id = turn_id or uuid.uuid4().hex
        items = items_from_messages(list(messages), turn_id=turn_id, user_text=user_text)
        return self.snapshot_items(session_id, items, owner_id=owner_id, interaction_id=turn_id)

    async def push_messages(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        *,
        user_text: str | None = None,
        turn_id: str | None = None,
        owner_id: str | None = None,
        auth: PerCallAuth | None = None,
    ) -> None:
        """Post one Agent API exchange you ran yourself: the user's text and
        the response's ``messages``."""
        turn_id = turn_id or uuid.uuid4().hex
        items = items_from_messages(list(messages), turn_id=turn_id, user_text=user_text)
        await self.push_items(session_id, items, owner_id=owner_id, interaction_id=turn_id, auth=auth)

    push = push_messages

    # ─── Lifecycle ────────────────────────────────────────────────

    async def release(self, auth: PerCallAuth) -> None:
        for key in [k for k in self._open if k[1] == id(auth)]:
            del self._open[key]
        await super().release(auth)

    async def end_session(self, session_id: str) -> None:
        for key in [k for k in self._open if k[0] == session_id]:
            del self._open[key]
        await super().end_session(session_id)

    async def close(self) -> None:
        self._open.clear()
        try:
            await super().close()
        finally:
            if self._own_client and self._client is not None:
                await self._client.aclose()
                self._client = None
