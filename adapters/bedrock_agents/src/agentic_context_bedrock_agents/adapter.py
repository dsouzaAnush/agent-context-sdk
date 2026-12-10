# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Amazon Bedrock Agents adapter for agent-context-sdk (``InvokeAgent``).

Add the recall tool to your Bedrock agent once, as a ``RETURN_CONTROL``
action group (no Lambda: the adapter answers it in your process)::

    boto3.client("bedrock-agent").create_agent_action_group(
        agentId=BEDROCK_AGENT_ID, agentVersion="DRAFT", **BedrockAgentsAdapter.action_group(),
    )
    # then prepare_agent / update the alias as usual

Then run each turn through ``invoke()``::

    adapter = BedrockAgentsAdapter(
        "support-bot", client=boto3.client("bedrock-agent-runtime"),
        bedrock_agent_id=BEDROCK_AGENT_ID, bedrock_agent_alias_id=ALIAS_ID,
    )
    auth = ContextAuth(..., aid="support-bot", xid=end_user_id)
    turn = await adapter.invoke("Where is my order?", session_id="conv-123", auth=auth)
    print(turn.text)
    ...
    await adapter.release(auth)   # when this user is done
    await adapter.close()         # at app shutdown

``invoke()`` passes the conversation's context as the ``agent_context``
prompt session attribute (the default orchestration template includes
``$prompt_session_attributes$``), answers ``recall_customer_context`` calls
and re-invokes, and posts the turn with traces: rationale, model reasoning,
action group, knowledge base, code interpreter and collaborator calls with
their results, then the answer. A ``returnControl`` for your own action
groups ends the turn with ``turn.return_control`` set; send the results back
with ``invoke(None, return_control_results=[...], ...)``. One POST per
``invoke``.

The Bedrock session id is the Agent Context session id. Item ids come from
Bedrock's trace and invocation ids.

The adapter holds no credentials: every Beacon call takes the end user's
``auth=``, exactly as on ``OpenAIAdapter`` (which carries the Beacon side).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from agentic_context import Record
from agentic_context._connections import PerCallAuth
from agentic_context_openai.items_adapter import (
    RECALL_TOOL_DESCRIPTION,
    RECALL_TOOL_NAME,
    RECALL_TOPIC_DESCRIPTION,
    ContextFormatter,
    ItemsAdapterBase,
)

ACTION_GROUP = "agent_context"
CONTEXT_ATTRIBUTE = "agent_context"

# Trace invocation types that are not tool use.
_NOT_TOOLS = {"FINISH", "ASK_USER"}


def _to_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str, separators=(",", ":"), ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


def _name(invocation: dict[str, Any]) -> str:
    """The tool name of a return-control invocation input or result."""
    return invocation.get("function") or invocation.get("apiPath") or ""


def _params(parameters: Iterable[dict[str, Any]] | None) -> dict[str, Any]:
    return {p.get("name", ""): p.get("value") for p in parameters or []}


def _call_ids(invocation_id: str, invocations: Sequence[dict[str, Any]]) -> list[str]:
    """Stable ids for one return-control round: ``{invocationId}-{name}-{n}``.

    Calls and results compute them from their own lists, so they pair up
    even when the results arrive in a later ``invoke``.
    """
    seen: Counter[str] = Counter()
    ids = []
    for invocation in invocations:
        name = _name(invocation)
        ids.append(f"{invocation_id}-{name}-{seen[name]}")
        seen[name] += 1
    return ids


def _unwrap(entry: dict[str, Any]) -> dict[str, Any]:
    """``{"functionInvocationInput": {...}}`` / ``{"functionResult": {...}}`` → the inner dict."""
    for key in ("functionInvocationInput", "apiInvocationInput", "functionResult", "apiResult"):
        if key in entry:
            return entry[key]
    return entry


def _response_body_text(body: dict[str, Any] | None) -> str:
    """``responseBody`` (``{"TEXT": {"body": "..."}}`` or a content-type map) as text."""
    if not body:
        return ""
    texts = [part.get("body", "") for part in body.values() if isinstance(part, dict)]
    return "\n".join(t for t in texts if t) if texts else _to_text(body)


def _references_text(references: Iterable[dict[str, Any]] | None) -> str:
    out = []
    for ref in references or []:
        content = (ref.get("content") or {}).get("text", "")
        location = ref.get("location") or {}
        source = next((v for v in location.values() if isinstance(v, dict)), {})
        out.append({"text": content, "source": source.get("uri") or source.get("url") or location.get("type", "")})
    return _to_text(out)


def _chunk_text(event: dict[str, Any]) -> str:
    raw = event["chunk"].get("bytes", b"")
    return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)


def turn_key(session_id: str, invocations: Sequence[dict[str, Any]]) -> str:
    """A deterministic turn id: the same calls and events give the same id."""
    digest = hashlib.sha256(session_id.encode())
    for invocation in invocations:
        digest.update(json.dumps(invocation.get("inputText") or "").encode())
        for event in invocation.get("events") or []:
            digest.update(json.dumps(event, sort_keys=True, default=str).encode())
    return f"bedrock-{digest.hexdigest()[:24]}"


def _when(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return None


@dataclass
class BedrockAgentTurn:
    """One ``invoke()``: the answer, every raw event, and any return control
    left for the caller (calls to your own action groups)."""

    text: str
    session_id: str
    events: list[dict[str, Any]] = field(default_factory=list)
    return_control: dict[str, Any] | None = None


def items_from_invocations(
    invocations: Sequence[dict[str, Any]],
    *,
    turn_id: str,
    include_collaborator_traces: bool = False,
) -> list[dict[str, Any]]:
    """``InvokeAgent`` calls → Responses items, in order.

    Each invocation is ``{"inputText": ..., "sessionState": {...}, "events":
    [...]}``: the request (only ``inputText`` and the return-control results
    in ``sessionState`` are read) and the completion events it streamed.
    Sub-agent traces (``callerChain`` longer than one) are skipped unless
    ``include_collaborator_traces``; the collaborator call and its answer are
    always kept. Timestamps are trace times, kept strictly increasing.
    """
    items: list[dict[str, Any]] = []
    last: datetime | None = None
    answer_parts: list[str] = []
    open_calls: dict[str, tuple[str, str]] = {}  # traceId → (call id, tool name)

    def add(item: dict[str, Any], when: datetime | None = None) -> None:
        nonlocal last
        stamp = when or last or datetime.now(timezone.utc)
        if last is not None and stamp <= last:
            stamp = last + timedelta(milliseconds=1)
        last = stamp
        items.append({**item, "timestamp": stamp})

    def call(call_id: str, name: str, arguments: Any, when: datetime | None) -> None:
        add({"type": "function_call", "call_id": call_id, "name": name, "arguments": _to_text(arguments)}, when)

    def result(call_id: str, output: Any, when: datetime | None) -> None:
        add({"type": "function_call_output", "call_id": call_id, "output": _to_text(output)}, when)

    for number, invocation in enumerate(invocations):
        text = invocation.get("inputText")
        if text:
            add({"type": "message", "role": "user", "content": text, "id": f"{turn_id}-{number}-input"})
        state = invocation.get("sessionState") or {}
        results = [_unwrap(r) for r in state.get("returnControlInvocationResults") or []]
        if results:
            ids = _call_ids(state.get("invocationId", turn_id), results)
            for call_id, res in zip(ids, results):
                result(call_id, _response_body_text(res.get("responseBody")), None)

        for event in invocation.get("events") or []:
            if "chunk" in event:
                answer_parts.append(_chunk_text(event))
            elif "returnControl" in event:
                control = event["returnControl"]
                inputs = [_unwrap(i) for i in control.get("invocationInputs") or []]
                for call_id, inp in zip(_call_ids(control.get("invocationId", turn_id), inputs), inputs):
                    arguments = _params(inp.get("parameters"))
                    if inp.get("requestBody"):
                        arguments = {**arguments, "requestBody": inp["requestBody"]}
                    call(call_id, _name(inp), arguments, None)
            elif "trace" in event:
                envelope = event["trace"]
                if len(envelope.get("callerChain") or []) > 1 and not include_collaborator_traces:
                    continue
                when = _when(envelope.get("eventTime"))
                orchestration = (envelope.get("trace") or {}).get("orchestrationTrace") or {}
                rationale = orchestration.get("rationale") or {}
                if rationale.get("text"):
                    add({"type": "reasoning", "content": rationale["text"],
                         "id": f"{rationale.get('traceId', turn_id)}-rationale"}, when)
                model_output = orchestration.get("modelInvocationOutput") or {}
                reasoning = ((model_output.get("reasoningContent") or {}).get("reasoningText") or {}).get("text")
                if reasoning:
                    add({"type": "reasoning", "content": reasoning,
                         "id": f"{model_output.get('traceId', turn_id)}-reasoning"}, when)
                if "invocationInput" in orchestration:
                    _trace_call(orchestration["invocationInput"], when, call, open_calls)
                if "observation" in orchestration:
                    _trace_result(orchestration["observation"], when, result, open_calls)
            # files, and exception events (boto3 raises those), carry no conversation content.
    answer = "".join(answer_parts)
    if answer.strip():
        add({"type": "message", "role": "assistant", "content": answer, "id": f"{turn_id}-answer"})
    return items


def _trace_call(inp: dict[str, Any], when: datetime | None, call: Any, open_calls: dict[str, tuple[str, str]]) -> None:
    trace_id = inp.get("traceId", "")
    if inp.get("invocationType", "") in _NOT_TOOLS:
        return
    if "actionGroupInvocationInput" in inp:
        group = inp["actionGroupInvocationInput"]
        if group.get("executionType") == "RETURN_CONTROL":
            return  # the returnControl event that follows is the call
        name = _name(group)
        arguments: Any = _params(group.get("parameters"))
        if group.get("requestBody"):
            arguments = {**arguments, "requestBody": group["requestBody"]}
    elif "knowledgeBaseLookupInput" in inp:
        lookup = inp["knowledgeBaseLookupInput"]
        name, arguments = f"knowledge_base:{lookup.get('knowledgeBaseId', '')}", lookup.get("text", "")
    elif "codeInterpreterInvocationInput" in inp:
        name, arguments = "code_interpreter", inp["codeInterpreterInvocationInput"].get("code", "")
    elif "agentCollaboratorInvocationInput" in inp:
        collaborator = inp["agentCollaboratorInvocationInput"]
        name = f"agent:{collaborator.get('agentCollaboratorName', '')}"
        arguments = (collaborator.get("input") or {}).get("text", "")
    else:
        return
    call_id = f"{trace_id}-call"
    open_calls[trace_id] = (call_id, name)
    call(call_id, name, arguments, when)


def _trace_result(obs: dict[str, Any], when: datetime | None, result: Any, open_calls: dict[str, tuple[str, str]]) -> None:
    trace_id = obs.get("traceId", "")
    if trace_id not in open_calls:
        return  # FINISH / ASK_USER / reprompt, or a call this mapping skipped
    call_id, _ = open_calls.pop(trace_id)
    if "actionGroupInvocationOutput" in obs:
        output: Any = obs["actionGroupInvocationOutput"].get("text", "")
    elif "knowledgeBaseLookupOutput" in obs:
        output = _references_text(obs["knowledgeBaseLookupOutput"].get("retrievedReferences"))
    elif "codeInterpreterInvocationOutput" in obs:
        code = obs["codeInterpreterInvocationOutput"]
        output = code.get("executionError") or code.get("executionOutput") or (
            "[timeout]" if code.get("executionTimeout") else "")
    elif "agentCollaboratorInvocationOutput" in obs:
        output = (obs["agentCollaboratorInvocationOutput"].get("output") or {}).get("text", "")
    else:
        return
    result(call_id, output, when)


class BedrockAgentsAdapter(ItemsAdapterBase):
    """Amazon Bedrock Agents adapter — one instance per Bedrock agent alias,
    serving N users and sessions.

    Args:
        agent_id: The Agent Context registered agent id.
        client: A ``boto3`` ``bedrock-agent-runtime`` client (sync; calls run
            in a worker thread so the event loop never blocks).
        bedrock_agent_id / bedrock_agent_alias_id: Defaults for ``invoke()``.
        include_collaborator_traces: Also post sub-agents' own traces in a
            multi-agent collaboration (the collaborator call and its answer
            are always posted).

    Holds no credentials: ``invoke``, ``push`` ... take the end user's
    ``auth=``. See :class:`ItemsAdapterBase` for the other options.
    """

    framework_name = "BedrockAgents"

    def __init__(
        self,
        agent_id: str,
        *,
        client: Any = None,
        bedrock_agent_id: str = "",
        bedrock_agent_alias_id: str = "",
        include_collaborator_traces: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(agent_id, **kwargs)
        self.client = client
        self.bedrock_agent_id = bedrock_agent_id
        self.bedrock_agent_alias_id = bedrock_agent_alias_id
        self.include_collaborator_traces = include_collaborator_traces
        # (session, id(auth)) → (invocationId, recall results held back while
        # the caller answers its own action groups from the same returnControl).
        self._held: dict[tuple[str, int], tuple[str, list[dict[str, Any]]]] = {}

    # ─── Agent setup ──────────────────────────────────────────────

    @staticmethod
    def action_group(*, name: str = ACTION_GROUP) -> dict[str, Any]:
        """Keyword arguments for ``bedrock-agent`` ``create_agent_action_group``
        (add ``agentId`` and ``agentVersion``): ``recall_customer_context`` as
        a ``RETURN_CONTROL`` function schema."""
        return {
            "actionGroupName": name,
            "actionGroupExecutor": {"customControl": "RETURN_CONTROL"},
            "functionSchema": {"functions": [{
                "name": RECALL_TOOL_NAME,
                "description": RECALL_TOOL_DESCRIPTION[:1200],
                "parameters": {
                    "topic": {"type": "string", "description": RECALL_TOPIC_DESCRIPTION, "required": False},
                },
            }]},
            "actionGroupState": "ENABLED",
        }

    # ─── One-call wiring ──────────────────────────────────────────

    async def invoke(
        self,
        input_text: str | None,
        *,
        session_id: str,
        owner_id: str | None = None,
        auth: PerCallAuth | None = None,
        bedrock_agent_id: str | None = None,
        bedrock_agent_alias_id: str | None = None,
        session_state: dict[str, Any] | None = None,
        return_control_results: list[dict[str, Any]] | None = None,
        invocation_id: str | None = None,
        formatter: ContextFormatter | None = None,
        max_round_trips: int = 5,
        **invoke_kwargs: Any,
    ) -> BedrockAgentTurn:
        """Run one turn: add context, ``InvokeAgent`` with traces, answer
        recall calls (up to ``max_round_trips``), post the turn.

        To continue after ``turn.return_control``, pass ``input_text=None``,
        your ``return_control_results`` (``functionResult`` / ``apiResult``
        entries) and ``invocation_id`` (``turn.return_control["invocationId"]``);
        recall results from the same round are added for you.
        ``invoke_kwargs`` pass through (``memoryId=``, ``endSession=``, ...).
        """
        if self.client is None:
            raise ValueError("BedrockAgentsAdapter.invoke needs client=boto3.client('bedrock-agent-runtime')")
        user = self.check_auth(auth)
        base_state = dict(session_state or {})
        seeded = await self.seeded_context(session_id, owner_id, user, formatter)
        if seeded:
            base_state["promptSessionAttributes"] = {
                **(base_state.get("promptSessionAttributes") or {}), CONTEXT_ATTRIBUTE: seeded,
            }

        results = list(return_control_results or [])
        held = self._held.pop((session_id, id(user)), None)
        if results and held and (invocation_id is None or invocation_id == held[0]):
            invocation_id = held[0]
            results = [*held[1], *results]

        invocations: list[dict[str, Any]] = []
        all_events: list[dict[str, Any]] = []
        text_input = input_text
        pending: dict[str, Any] | None = None
        try:
            for _ in range(max(1, max_round_trips)):
                state = dict(base_state)
                if results:
                    state["returnControlInvocationResults"] = results
                    state["invocationId"] = invocation_id
                request: dict[str, Any] = {
                    "agentId": bedrock_agent_id or self.bedrock_agent_id,
                    "agentAliasId": bedrock_agent_alias_id or self.bedrock_agent_alias_id,
                    "sessionId": session_id,
                    "enableTrace": True,
                    **invoke_kwargs,
                }
                if text_input:
                    request["inputText"] = text_input
                if state:
                    request["sessionState"] = state
                events = await asyncio.to_thread(self._invoke_sync, request)
                all_events.extend(events)
                invocations.append({"inputText": text_input, "sessionState": state, "events": events})
                text_input, results = None, []

                control = next((e["returnControl"] for e in events if "returnControl" in e), None)
                if control is None:
                    break
                inputs = [_unwrap(i) for i in control.get("invocationInputs") or []]
                ours = [i for i in inputs if i.get("actionGroup") == ACTION_GROUP]
                our_results = [await self._answer(i, session_id, owner_id, user) for i in ours]
                invocation_id = control.get("invocationId")
                if len(ours) < len(inputs):
                    # Bedrock wants every result of a round together: hold ours
                    # until the caller answers its own action groups.
                    if our_results:
                        self._held[(session_id, id(user))] = (invocation_id or "", our_results)
                    pending = control
                    break
                results = our_results
        finally:
            if invocations:
                try:
                    await self.push_invocations(session_id, invocations, owner_id=owner_id, auth=user)
                except Exception:  # posting is best-effort: never fail the turn
                    import logging

                    logging.getLogger(__name__).warning(
                        "[BedrockAgents] ingest failed [session=%s]", session_id[:8], exc_info=True)
        text = "".join(_chunk_text(e) for e in all_events if "chunk" in e)
        return BedrockAgentTurn(text=text, session_id=session_id, events=all_events, return_control=pending)

    def _invoke_sync(self, request: dict[str, Any]) -> list[dict[str, Any]]:
        response = self.client.invoke_agent(**request)
        return list(response.get("completion") or [])

    async def _answer(
        self, invocation: dict[str, Any], session_id: str, owner_id: str | None, auth: PerCallAuth,
    ) -> dict[str, Any]:
        name = _name(invocation)
        function_result: dict[str, Any] = {
            "actionGroup": invocation.get("actionGroup", ACTION_GROUP),
            "function": name,
        }
        if name == RECALL_TOOL_NAME:
            topic = _params(invocation.get("parameters")).get("topic") or ""
            body = await self.recall(session_id, owner_id, auth, str(topic))
        else:
            body = _to_text({"status": "unknown_tool", "name": name})
            function_result["responseState"] = "FAILURE"
        function_result["responseBody"] = {"TEXT": {"body": body}}
        return {"functionResult": function_result}

    # ─── Ingestion ────────────────────────────────────────────────

    def _items(self, session_id: str, invocations: Sequence[dict[str, Any]],
               turn_id: str | None) -> tuple[list[dict[str, Any]], str]:
        turn_id = turn_id or turn_key(session_id, invocations)
        return items_from_invocations(
            invocations, turn_id=turn_id, include_collaborator_traces=self.include_collaborator_traces,
        ), turn_id

    def snapshot(
        self,
        session_id: str,
        invocations: Sequence[dict[str, Any]] = (),
        *,
        owner_id: str | None = None,
        turn_id: str | None = None,
    ) -> list[Record]:
        """Records for ``InvokeAgent`` calls (request + events). Pure."""
        items, turn_id = self._items(session_id, invocations, turn_id)
        return self.snapshot_items(session_id, items, owner_id=owner_id, interaction_id=turn_id)

    async def push_invocations(
        self,
        session_id: str,
        invocations: Sequence[dict[str, Any]],
        *,
        owner_id: str | None = None,
        turn_id: str | None = None,
        auth: PerCallAuth | None = None,
    ) -> None:
        """Post ``InvokeAgent`` calls you ran yourself: each
        ``{"inputText": ..., "sessionState": {...}, "events": [...]}``."""
        items, turn_id = self._items(session_id, invocations, turn_id)
        await self.push_items(session_id, items, owner_id=owner_id, interaction_id=turn_id, auth=auth)

    push = push_invocations


__all__ = [
    "ACTION_GROUP",
    "CONTEXT_ATTRIBUTE",
    "BedrockAgentTurn",
    "BedrockAgentsAdapter",
    "items_from_invocations",
    "turn_key",
]
