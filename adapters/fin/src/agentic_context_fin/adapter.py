# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Intercom Fin adapter for agent-context-sdk.

Fin runs in Intercom, so this adapter serves the two calls Intercom makes to
your backend:

* **Data connector** — Fin asks for the verified customer's context:
  ``await adapter.context(conversation_id, auth=auth)`` (or with
  ``context_pack=`` for a named pack).
* **Webhook** — Intercom reports a conversation change: verify it with
  ``FinAdapter.verify_signature``, fetch the conversation and post its new
  customer and Fin messages with ``await adapter.push_conversation(...)``.

::

    adapter = FinAdapter("support-bot")

    @app.post("/fin/context")
    async def fin_context(body: Lookup):
        auth = auth_for(verified_customer(body.user_id))    # your identity lookup
        return await adapter.context(body.conversation_id, auth=auth)

    @app.post("/intercom/webhook")
    async def webhook(request: Request):
        raw = await request.body()
        if not FinAdapter.verify_signature(raw, request.headers["X-Hub-Signature"], CLIENT_SECRET):
            raise HTTPException(401)
        item = json.loads(raw)["data"]["item"]
        conversation = await adapter.fetch_conversation(item["id"], access_token=INTERCOM_TOKEN)
        auth = auth_for(verified_customer(FinAdapter.customer_id(conversation)))
        await adapter.push_conversation(conversation, auth=auth)

The Intercom conversation maps to the Agent Memory conversation
``intercom-<id>``. Intercom resends whole conversations, so the adapter posts
only parts it has not posted before; pass ``store=`` (see :class:`SavedParts`)
to keep that record across processes. Internal notes are never posted.

The adapter holds no credentials: Agent Memory calls take the end user's
``auth=``; Intercom calls take ``access_token=``.
"""
from __future__ import annotations

import hashlib
import hmac
import html
import inspect
import json
import logging
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol

import httpx
from agentic_context import Record
from agentic_context._connections import PerCallAuth
from agentic_context_openai.items_adapter import ContextFormatter, ItemsAdapterBase

logger = logging.getLogger(__name__)

# The data connector is Fin's tool call; each lookup is saved under this name.
LOOKUP_TOOL = "fin_data_connector"

INTERCOM_API = "https://api.intercom.io"
INTERCOM_VERSION = "2.14"
CUSTOMER_AUTHORS = frozenset({"user", "lead", "contact"})
FIN_AUTHORS = frozenset({"bot"})
TEAMMATE_AUTHORS = frozenset({"admin"})
# Part types that carry a message to or from the customer (notes are internal).
MESSAGE_PARTS = frozenset({"comment", "open"})

_TAGS = re.compile(r"<[^>]+>")
_BREAKS = re.compile(r"<\s*(br|/p|/li|/div)\s*/?>", re.IGNORECASE)


class SavedParts(Protocol):
    """Which Intercom parts have been posted, per conversation (sync or async
    methods). Back it with your database to share it across workers."""

    def new(self, session_id: str, part_ids: list[str]) -> Any: ...  # -> list[str]
    def add(self, session_id: str, part_ids: list[str]) -> Any: ...


class MemorySavedParts:
    """In-process :class:`SavedParts` (the default)."""

    def __init__(self) -> None:
        self._saved: dict[str, set[str]] = {}

    def new(self, session_id: str, part_ids: list[str]) -> list[str]:
        saved = self._saved.get(session_id, set())
        return [p for p in part_ids if p not in saved]

    def add(self, session_id: str, part_ids: list[str]) -> None:
        self._saved.setdefault(session_id, set()).update(part_ids)

    def forget(self, session_id: str) -> None:
        self._saved.pop(session_id, None)


async def _maybe(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def plain_text(body: str | None) -> str:
    """Intercom part body as text (it is HTML unless fetched as plaintext)."""
    if not body:
        return ""
    text = _TAGS.sub("", _BREAKS.sub("\n", body))
    return html.unescape(text).strip()


def _when(value: Any) -> datetime | None:
    if isinstance(value, (int, float)) and value > 0:
        return datetime.fromtimestamp(value, tz=timezone.utc)
    return None


def conversation_parts(conversation: dict[str, Any]) -> list[dict[str, Any]]:
    """The opening message, then every conversation part, in order."""
    source = conversation.get("source") or {}
    parts = [{"id": f"source-{conversation.get('id')}", "part_type": "comment",
              "author": source.get("author") or {}, "body": source.get("body"),
              "created_at": conversation.get("created_at")}]
    parts += (conversation.get("conversation_parts") or {}).get("conversation_parts") or []
    return parts


def items_from_conversation(
    conversation: dict[str, Any],
    *,
    include_teammates: bool = True,
) -> list[dict[str, Any]]:
    """Responses items for a conversation's customer and Fin messages (and
    teammates' replies when ``include_teammates``). Item ids are Intercom
    part ids; internal notes, events and empty parts are skipped."""
    agents = FIN_AUTHORS | (TEAMMATE_AUTHORS if include_teammates else frozenset())
    items: list[dict[str, Any]] = []
    parts = list(conversation_parts(conversation))
    # A part without created_at takes the time of the part before it; the
    # first such part starts at the conversation's earliest known time (or now).
    known = [w for w in (_when(part.get("created_at")) for part in parts) if w]
    last = (min(known) if known else datetime.now(timezone.utc)) - timedelta(microseconds=1)
    for part in parts:
        if part.get("part_type") not in MESSAGE_PARTS:
            continue
        text = plain_text(part.get("body"))
        author = (part.get("author") or {}).get("type")
        if not text or (author not in CUSTOMER_AUTHORS and author not in agents):
            continue
        when = _when(part.get("created_at")) or last
        when = max(when, last + timedelta(microseconds=1))  # keep posted order
        last = when
        items.append({"type": "message", "role": "user" if author in CUSTOMER_AUTHORS else "assistant",
                      "content": text, "id": str(part.get("id")), "timestamp": when.isoformat()})
    return items


class FinAdapter(ItemsAdapterBase):
    """Intercom Fin adapter: one instance per Fin agent, serving N customers.

    Args:
        agent_id: The Agent Memory registered agent id.
        store: Which parts are already posted (default: in process).
        include_teammates: Also post human teammates' replies.
        session_prefix: Agent Memory conversation id prefix.
        client: An ``httpx.AsyncClient`` for Intercom (made if omitted).
        record_lookups: Save each data connector lookup to the conversation
            as Fin's tool call and its result (default on).

    See :class:`ItemsAdapterBase` for ``dataspace``, ``context_formatter`` ...
    """

    framework_name = "Fin"

    def __init__(
        self,
        agent_id: str,
        *,
        store: SavedParts | None = None,
        include_teammates: bool = True,
        session_prefix: str = "intercom-",
        client: httpx.AsyncClient | None = None,
        intercom_api: str = INTERCOM_API,
        record_lookups: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(agent_id, **kwargs)
        self.record_lookups = record_lookups
        self.store: SavedParts = store if store is not None else MemorySavedParts()
        self.include_teammates = include_teammates
        self.session_prefix = session_prefix
        self.intercom_api = intercom_api.rstrip("/")
        self._client = client
        self._own_client = client is None

    def session_id_for(self, conversation_id: str | int | None) -> str:
        if conversation_id in (None, ""):
            raise ValueError("FinAdapter needs the Intercom conversation id")
        return f"{self.session_prefix}{conversation_id}"

    # ─── Data connector ───────────────────────────────────────────

    async def context(
        self,
        conversation_id: str | int,
        *,
        auth: PerCallAuth | None = None,
        owner_id: str | None = None,
        context_pack: str | None = None,
        params: dict[str, Any] | None = None,
        formatter: ContextFormatter | None = None,
    ) -> dict[str, Any]:
        """The data connector's response for this customer's conversation:
        ``{"status": "ok", "context": ...}`` (formatted memory text, or the
        named pack's payload), or ``{"status": "no_context"}``.

        Bind ``auth`` and pack ``params`` from the verified Intercom user,
        never from Fin's input."""
        user = self.check_auth(auth)
        session_id = self.session_id_for(conversation_id)
        await self.start_session(session_id, owner_id=owner_id, title="Intercom Fin", auth=user)
        if context_pack:
            pack = await self.get_context_pack(session_id, context_pack, params=params,
                                               owner_id=owner_id, auth=user)
            answer: dict[str, Any] = {"status": "ok", "context": pack}
        else:
            payload = await self.get_context(session_id, owner_id=owner_id, auth=user)
            text = (formatter or self._formatter)(payload or {}) if payload else ""
            answer = {"status": "ok", "context": text} if text else {"status": "no_context"}
        if self.record_lookups:
            lookup = {"context_pack": context_pack, "params": params or {}} if context_pack else {}
            await self.push_lookup(session_id, lookup, answer, owner_id=owner_id, auth=user)
        return answer

    async def push_lookup(
        self,
        session_id: str,
        lookup: dict[str, Any],
        answer: dict[str, Any],
        *,
        owner_id: str | None = None,
        auth: PerCallAuth | None = None,
    ) -> None:
        """Save one data connector lookup as Fin's tool call and its result.
        Best-effort: a failed save is logged and the lookup still answers."""
        call_id = f"lookup-{uuid.uuid4().hex[:12]}"
        now = datetime.now(timezone.utc)
        items = [
            {"type": "function_call", "id": call_id, "call_id": call_id, "name": LOOKUP_TOOL,
             "arguments": json.dumps(lookup), "timestamp": now.isoformat()},
            {"type": "function_call_output", "id": f"{call_id}-out", "call_id": call_id,
             "output": json.dumps(answer, default=str),
             "timestamp": (now + timedelta(microseconds=1)).isoformat()},
        ]
        try:
            await self.push_items(session_id, items, owner_id=owner_id, interaction_id=call_id, auth=auth)
        except Exception:  # noqa: BLE001 - recording must not break Fin's answer
            logger.warning("[Fin] could not save the data connector lookup for %s", session_id, exc_info=True)

    # ─── Webhook ──────────────────────────────────────────────────

    @staticmethod
    def verify_signature(raw_body: bytes, signature: str, client_secret: str) -> bool:
        """Check Intercom's ``X-Hub-Signature`` (``sha1=<hex>``) for a webhook."""
        if not signature or not client_secret:
            return False
        expected = "sha1=" + hmac.new(client_secret.encode(), raw_body, hashlib.sha1).hexdigest()
        return hmac.compare_digest(signature, expected)

    @staticmethod
    def customer_id(conversation: dict[str, Any]) -> str | None:
        """The conversation's one contact's ``external_id`` (your verified
        user id), or ``None`` when there isn't exactly one."""
        contacts = (conversation.get("contacts") or {}).get("contacts") or []
        if len(contacts) != 1:
            return None
        return contacts[0].get("external_id") or None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=30)
        return self._client

    async def fetch_conversation(self, conversation_id: str | int, *, access_token: str) -> dict[str, Any]:
        """``GET /conversations/{id}`` as plain text."""
        if not access_token:
            raise ValueError("FinAdapter.fetch_conversation needs access_token=")
        response = await self.client.get(
            f"{self.intercom_api}/conversations/{conversation_id}",
            params={"display_as": "plaintext"},
            headers={"Authorization": f"Bearer {access_token}", "Accept": "application/json",
                     "Intercom-Version": INTERCOM_VERSION},
        )
        if response.status_code >= 300:
            raise RuntimeError(f"Intercom conversation fetch failed with HTTP {response.status_code}")
        return response.json()

    # ─── Ingestion ────────────────────────────────────────────────

    def snapshot(self, conversation: dict[str, Any], *, owner_id: str | None = None) -> list[Record]:
        """Records for a whole conversation. Pure (ignores ``store``)."""
        session_id = self.session_id_for(conversation.get("id"))
        items = items_from_conversation(conversation, include_teammates=self.include_teammates)
        return self.snapshot_items(session_id, items, owner_id=owner_id, interaction_id=session_id)

    async def push_conversation(
        self,
        conversation: dict[str, Any],
        *,
        auth: PerCallAuth | None = None,
        owner_id: str | None = None,
    ) -> int:
        """Post the conversation's messages not posted before; returns how
        many. Safe to call on every webhook for the conversation."""
        user = self.check_auth(auth)
        session_id = self.session_id_for(conversation.get("id"))
        items = items_from_conversation(conversation, include_teammates=self.include_teammates)
        fresh = set(await _maybe(self.store.new(session_id, [i["id"] for i in items])))
        items = [i for i in items if i["id"] in fresh]
        if not items:
            return 0
        await self.push_items(session_id, items, owner_id=owner_id, interaction_id=items[-1]["id"], auth=user)
        await _maybe(self.store.add(session_id, [i["id"] for i in items]))
        return len(items)

    push = push_conversation

    async def end_session(self, session_id: str) -> None:
        forget = getattr(self.store, "forget", None)
        if callable(forget):
            await _maybe(forget(session_id))
        await super().end_session(session_id)

    async def close(self) -> None:
        try:
            await super().close()
        finally:
            if self._own_client and self._client is not None:
                await self._client.aclose()
                self._client = None

