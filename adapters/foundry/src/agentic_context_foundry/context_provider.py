# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""FoundryContextProvider: a ContextProvider is a built-in class for memory persistence in session.

Before each reply, FoundryContextProvider appends known customer context onto the agent's
instructions. Post reply, converts the turn's messages and tool
calls into Records and ingests into session.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from agent_framework import ContextProvider

from .adapter import _SOURCE_ID, session_messages
from .transformer import RecordTransformer

if TYPE_CHECKING:
    from .adapter import FoundryAdapter

_CAPTURE_KEYS = (
    "transformer", "chat_mw", "func_mw", "input_records",
)

logger = logging.getLogger(__name__)

def collect_turn_records(capture: dict[str, Any], context: Any) -> list[Any]:
    """One turn's records in chronological order, first event_id wins.

    Order: input, then the response's tool steps (MAF prepends the
    tool-calling messages to the final response), then middleware records the
    response lacks, then the response's final reply. A client that returns
    only the final message still gets its reasoning and tool records from the
    middleware, ahead of the reply. Middleware reasoning or a middleware reply
    the response already carries is skipped.
    """
    transformer = capture["transformer"]
    session_id = capture["session_id"]
    interaction_id = capture["interaction_id"]

    response = getattr(context, "response", None) if context is not None else None
    messages = getattr(response, "messages", None) or []
    index = int(capture.get("history_len") or 0) + int(
        capture.get("input_message_count") or 0
    )
    steps: list[Any] = []
    replies: list[Any] = []
    for message in messages:
        if (getattr(message, "role", None) or "").lower() == "user":
            continue
        for record in transformer.from_message(message, session_id, interaction_id, index):
            is_reply = getattr(record, "event_type", None) == "agent_response"
            (replies if is_reply else steps).append(record)
        index += 1

    reasoning = [
        record.variable for record in steps
        if getattr(record, "event_type", None) == "agent_reasoning"
    ]
    extras: list[Any] = []
    for record in middleware_records(capture):
        kind = getattr(record, "event_type", None)
        if replies and kind == "agent_response":
            continue
        if kind == "agent_reasoning" and record.variable in reasoning:
            continue
        extras.append(record)
    return _dedupe([*(capture.get("input_records") or []), *steps, *extras, *replies])


def middleware_records(capture: dict[str, Any]) -> list[Any]:
    """The chat + function middleware records, each list once.

    The two middlewares normally share one list (chronological); captures
    built with separate lists get chat records, then function records.
    """
    out: list[Any] = []
    lists: list[list[Any]] = []
    for key in ("chat_mw", "func_mw"):
        records = getattr(capture.get(key), "records", None)
        if records is not None and all(records is not seen for seen in lists):
            lists.append(records)
            out.extend(records)
    return out


class FoundryContextProvider(ContextProvider):
    """Cross-session memory + Record capture for one ``FoundryAdapter``.

    Holds no auth: each turn runs on the auth passed to the ``stream()`` /
    ``run()`` driving it, else the one its session is bound to
    (``FoundryAdapter.bind_auth``). A turn with neither raises.
    """

    after_run_once_per_turn = True

    def __init__(self, adapter: "FoundryAdapter") -> None:
        super().__init__(source_id=_SOURCE_ID)
        self._adapter = adapter

    async def before_run(self, *, agent: Any, session: Any, context: Any, state: dict[str, Any]) -> None:
        adapter = self._adapter
        session_id = session.session_id
        # A legacy key (older versions wrote it to the session's state): drop
        # it so it never applies to this or a later turn.
        state.pop("owner_override", None)
        # One turn at a time per session: refuse before touching the turn in flight.
        adapter._check_no_turn_running(session_id)
        owner_override = adapter._turn_owner_ids.pop(session_id, None)
        # A turn left by a run that never finished (after_run runs only on success).
        if session_id not in adapter._streaming:
            await adapter._end_turn(session_id)
        # Looked up per turn, never stored on the provider or in ``state``:
        # the auth= of the stream() running this turn, else the session's
        # binding (a direct agent.run). A released auth then raises rather
        # than the turn falling back to another connection.
        auth = adapter._turn_auths.pop(session_id, None) or adapter._bound_auth(session_id)
        # The owner is the auth's: a ContextAuth / ApiKeyAuth ignores a
        # stream(owner_id=), a UserContextAuth refuses a mismatched one.
        owner, conn = await adapter._resolve_call(session_id, owner_override, auth)
        capture: dict[str, Any] = {"session_id": session_id, "owner": owner, "conn": conn}
        adapter._begin_turn(session_id, capture)
        try:
            await self._start_turn(agent, session, context, state, capture, auth)
        except BaseException:
            await adapter._end_turn(session_id)
            raise

    async def _start_turn(
        self, agent: Any, session: Any, context: Any, state: dict[str, Any],
        capture: dict[str, Any], auth: Any,
    ) -> None:
        from .middleware import _ChatMiddleware, _FunctionMiddleware

        adapter = self._adapter
        session_id, owner, conn = capture["session_id"], capture["owner"], capture["conn"]
        # The turn delivers on this manager even if its user is released meanwhile.
        capture["manager"] = await adapter._manager(session_id, owner, conn)
        adapter._agent_sessions[session_id] = session

        # Unique per turn (not a counter), so a session resumed after
        # end_session() never reuses an earlier turn's id in Beacon.
        interaction_id = f"turn-{session_id}-{uuid4().hex[:12]}"
        transformer = RecordTransformer(adapter.agent_id, owner)
        # One list for both, so the turn's records stay in the order they happened.
        timeline: list[Any] = []
        chat_mw = _ChatMiddleware(transformer, session_id, interaction_id, timeline)
        func_mw = _FunctionMiddleware(transformer, session_id, interaction_id, timeline)

        history_len = len(session_messages(session))
        input_messages = list(getattr(context, "input_messages", None) or [])

        _update_session_state(
            state,
            owner=owner,
            session_id=session_id,
            interaction_id=interaction_id,
            history_len=history_len,
            input_message_count=len(input_messages),
        )

        is_open = await adapter._claim_seed(session_id, owner)
        if is_open:
            formatted = adapter._format_context(
                await adapter.get_context(
                    session_id, owner_id=owner, auth=auth,
                )
            )
            if formatted:
                context.extend_instructions(self.source_id, formatted)
        catalog = await adapter._maybe_inject_context_pack_list(conn, is_open=is_open)
        allowed_pack_ids = set(catalog.pack_ids)
        # The instruction explains the catalog; with no packs it is only cost.
        if allowed_pack_ids:
            instruction = await adapter._instruction(session_id, conn)
            if not adapter._context_pack_prompt.present_in(
                adapter._agent_instructions_text(agent), instruction,
            ):
                context.extend_instructions(self.source_id, instruction)
        if catalog.block:
            context.extend_instructions(self.source_id, catalog.block)

        context.extend_tools(
            self.source_id,
            adapter.default_tools(
                session_id, owner, valid_pack_ids=sorted(allowed_pack_ids),
                auth=auth,
            ),
        )
        context.extend_middleware(self.source_id, [chat_mw, func_mw])

        records = []
        for offset, message in enumerate(input_messages):
            records.extend(
                transformer.from_message(
                    message, session_id, interaction_id, history_len + offset,
                )
            )
        capture.update({
            "transformer": transformer,
            "chat_mw": chat_mw,
            "func_mw": func_mw,
            "input_records": records,
            "interaction_id": interaction_id,
            "session_id": session_id,
            "owner": owner,
            "conn": conn,
            "history_len": history_len,
            "input_message_count": len(input_messages),
            "skip_after_run_ingest": False,
        })

    async def after_run(self, *, agent: Any, session: Any, context: Any, state: dict[str, Any]) -> None:
        adapter = self._adapter
        session_id = state.get("session_id") or session.session_id
        capture = adapter._captures.get(session_id)
        if capture is None or capture.get("skip_after_run_ingest"):
            return
        records = collect_turn_records(capture, context)
        if session_id in adapter._streaming:
            # FoundryAdapter.stream still reads the capture; it ends the turn.
            await adapter._deliver_turn(capture, records)
        else:
            await adapter._end_turn(session_id, records)

def _update_session_state(state: dict[str, Any], **values: Any) -> None:
    for key in _CAPTURE_KEYS:
        state.pop(key, None)
    state.update(values)


def _dedupe(records: list[Any]) -> list[Any]:
    seen: set[str] = set()
    out: list[Any] = []
    for record in records:
        event_id = getattr(record, "event_id", None)
        if not event_id or event_id in seen:
            continue
        seen.add(event_id)
        out.append(record)
    return out
