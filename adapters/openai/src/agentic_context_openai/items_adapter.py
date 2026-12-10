# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Shared base for adapters whose transcripts map to Responses API items.

Pydantic AI, Semantic Kernel and Bedrock Agents each describe a turn as user
text, assistant text, reasoning, tool calls and tool results — the same
vocabulary as Responses items. Those adapters translate their framework's
objects into items and hand them to an internal :class:`OpenAIAdapter`, so
the Beacon side (per-call ``auth=``, one connection per auth, owner checks,
lifecycle, record mapping) is exactly the OpenAI adapter's, not a copy.

Subclasses set ``framework_name`` (Beacon's ``AiAgentType`` label and the
log prefix) and add the framework wiring. This module never imports a
framework SDK.
"""
from __future__ import annotations

import json
import logging
import warnings
from collections.abc import Callable
from typing import Any

from agentic_context import Capabilities, Record
from agentic_context._connections import PerCallAuth, require_auth

from .adapter import OpenAIAdapter

logger = logging.getLogger(__name__)

RECALL_TOOL_NAME = "recall_customer_context"
RECALL_TOOL_DESCRIPTION = (
    "Look up what we already know about this customer from past "
    "conversations (cross-session memory). Call this when answering would "
    "benefit from memory the current conversation hasn't covered yet — the "
    "customer's plan or account details, issues raised before, stated "
    "preferences, or anything they'd expect you to remember. You do NOT need "
    "to call it for small talk or when the current conversation already holds "
    "the answer."
)
RECALL_TOPIC_DESCRIPTION = "Optional hint for what you are reaching for (logged for audit only)."

ContextFormatter = Callable[[dict[str, Any]], str]


def default_context_formatter(context_payload: dict[str, Any]) -> str:
    """Beacon context as a prompt block (the Claude adapter's format)."""
    user_context = context_payload.get("userContext") or []
    if not user_context:
        return ""
    lines = ["[Context from prior conversations]"]
    for entry in user_context:
        content = entry.get("entry", "")
        if isinstance(content, dict):
            content = json.dumps(content, indent=2)
        lines.append(f"- [{entry.get('sourceType', 'Unknown')}] {content}")
    return "\n".join(lines)


def _not_ready(message: str) -> str:
    return json.dumps({"status": "not_ready", "message": message}, indent=2)


class ItemsAdapterBase:
    """One instance per agent, serving every user; every Beacon call takes
    that user's ``auth=`` (as on :class:`OpenAIAdapter`).

    Args:
        agent_id: Beacon registered agent ID.
        dataspace: Beacon dataspace (``CDP_DATASPACE``, then ``"default"``).
        owner_type: Override the Beacon owner type (defaults per auth class).
        context_mode: ``"auto"`` reads FAST context once per conversation and
            adds it to the agent's instructions on every turn; ``"manual"``
            never injects (the recall tool still works).
        context_formatter: ``callable(context_payload) -> str`` for the
            injected block.
        agent_participant_variable: Full override for Beacon's
            ``AiAgentParticipant`` label (default: ``AiAgentType`` =
            ``framework_name``).
    """

    framework_name = "Custom"
    capabilities = Capabilities(working=True, persistent=False)

    def __init__(
        self,
        agent_id: str,
        *,
        dataspace: str | None = None,
        owner_type: str | None = None,
        context_mode: str = "auto",
        context_formatter: ContextFormatter | None = None,
        agent_participant_variable: dict[str, Any] | None = None,
    ) -> None:
        self.agent_id = agent_id
        if agent_participant_variable is None:
            agent_participant_variable = {
                "AiAgentType": self.framework_name,
                "AiAgentApiName": agent_id,
                "AiAgentVersionApiName": "v1",
                "AiAgentTemplateApiName": "default",
            }
        with warnings.catch_warnings():
            # The inner adapter only carries Beacon traffic; it never needs
            # the OpenAI Agents SDK its constructor checks for.
            warnings.simplefilter("ignore")
            self._beacon = OpenAIAdapter(
                agent_id,
                dataspace=dataspace,
                owner_type=owner_type,
                use_async=True,
                # Seeding is ours (into instructions); the inner auto-seed
                # would only warm a cache for a tool we don't use.
                context_mode="manual",
                agent_participant_variable=agent_participant_variable,
            )
        self._context_mode = "auto"
        self.set_context_mode(context_mode)
        self._formatter = context_formatter or default_context_formatter
        # (session_id, id(auth)) -> formatted block; read once per conversation.
        self._seeds: dict[tuple[str, int], str] = {}

    # ─── Context mode ─────────────────────────────────────────────

    @property
    def context_mode(self) -> str:
        return self._context_mode

    def set_context_mode(self, mode: str) -> None:
        mode = (mode or "").strip().lower()
        if mode not in ("auto", "manual"):
            raise ValueError(f"context_mode must be 'auto' or 'manual', got {mode!r}")
        self._context_mode = mode

    # ─── Beacon (delegated) ───────────────────────────────────────

    def snapshot_items(
        self,
        session_id: str,
        items: list[dict[str, Any]],
        *,
        owner_id: str | None = None,
        interaction_id: str | None = None,
    ) -> list[Record]:
        """Records for Responses items (pure; no Beacon call)."""
        return self._beacon.snapshot(session_id, items=items, owner_id=owner_id, interaction_id=interaction_id)

    async def push_items(
        self,
        session_id: str,
        items: list[dict[str, Any]],
        *,
        owner_id: str | None = None,
        interaction_id: str | None = None,
        auth: PerCallAuth | None = None,
    ) -> None:
        """Post one turn's items (lifecycle is lazy, as in ``OpenAIAdapter.push``)."""
        if items:
            await self._beacon.push(
                session_id, items=items, owner_id=owner_id, interaction_id=interaction_id, auth=auth,
            )

    async def start_session(self, session_id: str | None = None, *, owner_id: str | None = None,
                            title: str = "", auth: PerCallAuth | None = None) -> dict[str, str]:
        return await self._beacon.start_session(session_id, owner_id=owner_id, title=title, auth=auth)

    async def get_context(self, session_id: str | None = None, *, owner_id: str | None = None,
                          auth: PerCallAuth | None = None) -> dict[str, Any] | None:
        return await self._beacon.get_context(session_id, owner_id=owner_id, auth=auth)

    async def get_session(self, session_id: str | None = None, *, owner_id: str | None = None,
                          auth: PerCallAuth | None = None) -> dict[str, Any] | None:
        return await self._beacon.get_session(session_id, owner_id=owner_id, auth=auth)

    async def get_context_pack(
        self,
        session_id: str,
        context_pack: str,
        *,
        params: dict[str, Any] | None = None,
        owner_id: str | None = None,
        context_pack_version: int | None = None,
        auth: PerCallAuth | None = None,
    ) -> dict[str, Any]:
        """Read one named context pack for this user's conversation (preview).

        The owner comes from ``auth`` (as in :meth:`push`), never from a
        model or a caller's request body; bind identity ``params`` from your
        verified user, too. Beacon errors raise.
        """
        sid, owner, conn = await self._beacon._resolve(session_id, owner_id, auth, fallback=False)
        return await conn.retrieval.get_context_pack(
            sid or session_id, owner, self.agent_id, context_pack,
            params=params, owner_type=conn.owner_type, context_pack_version=context_pack_version,
        )

    async def list_sessions(self, owner_id: str | None = None, *,
                            auth: PerCallAuth | None = None) -> list[dict[str, Any]]:
        return await self._beacon.list_sessions(owner_id, auth=auth)

    async def release(self, auth: PerCallAuth) -> None:
        """Close this user's connection (final for that auth object)."""
        for key in [k for k in self._seeds if k[1] == id(auth)]:
            del self._seeds[key]
        await self._beacon.release(auth)

    async def end_session(self, session_id: str) -> None:
        """Forget a finished conversation locally (no Beacon call)."""
        for key in [k for k in self._seeds if k[0] == session_id]:
            del self._seeds[key]
        await self._beacon.end_session(session_id)

    async def close(self) -> None:
        """Drain deliveries and close every connection (at app shutdown)."""
        self._seeds.clear()
        await self._beacon.close()

    # ─── Shared memory behaviour ──────────────────────────────────

    def check_auth(self, auth: PerCallAuth | None) -> PerCallAuth:
        """Fail fast at wiring time on a missing or released auth."""
        user = require_auth(auth, type(self).__name__)
        self._beacon._users.check_usable(user)
        return user

    async def seeded_context(
        self, session_id: str, owner_id: str | None, auth: PerCallAuth,
        formatter: ContextFormatter | None = None,
    ) -> str:
        """The conversation's FAST context block ("" in manual mode or on any
        failure). Read once per (session, auth); later turns reuse it."""
        if self._context_mode != "auto":
            return ""
        key = (session_id, id(auth))
        if key not in self._seeds:
            try:
                payload = await self._beacon.get_context(session_id, owner_id=owner_id, auth=auth)
                self._seeds[key] = (formatter or self._formatter)(payload or {}) if payload else ""
            except Exception:
                logger.warning("[%s] context seeding failed [session=%s]; continuing without it",
                               self.framework_name, session_id[:8], exc_info=True)
                return ""
        return self._seeds[key]

    async def recall(
        self, session_id: str, owner_id: str | None, auth: PerCallAuth, topic: str = "",
    ) -> str:
        """The recall tool's answer: context JSON, or ``not_ready``. Never raises."""
        try:
            context = await self._beacon.get_context(session_id, owner_id=owner_id, auth=auth)
        except (ValueError, RuntimeError):
            logger.info("[%s] %s: session=%r topic=%r -> not_ready", self.framework_name,
                        RECALL_TOOL_NAME, session_id, topic, exc_info=True)
            return _not_ready("Context recall is not available for this turn — no owner or open connection.")
        except Exception as exc:
            logger.warning("[%s] %s failed: %s", self.framework_name, RECALL_TOOL_NAME, exc)
            return _not_ready("Context recall failed for this turn.")
        logger.info("[%s] %s: session=%r topic=%r -> has_context=%s", self.framework_name,
                    RECALL_TOOL_NAME, session_id, topic, bool(context and context.get("userContext")))
        return json.dumps(context or {"userContext": []}, indent=2)


__all__ = [
    "RECALL_TOOL_DESCRIPTION",
    "RECALL_TOOL_NAME",
    "ContextFormatter",
    "ItemsAdapterBase",
    "default_context_formatter",
]
