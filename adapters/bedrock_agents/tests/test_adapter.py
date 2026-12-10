# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""BedrockAgentsAdapter: scripted InvokeAgent streams validated against botocore's model, Beacon clients mocked."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import botocore.session
import pytest
from agentic_context_bedrock_agents import CONTEXT_ATTRIBUTE, BedrockAgentsAdapter
from botocore.validate import ParamValidator

from agentic_context import ContextSource

from ._auth import ctx_auth

CONTEXT = {"userContext": [{"sourceType": "ProfileFact", "entry": "Gold tier"}]}
_SESSION = botocore.session.get_session()
_RUNTIME = _SESSION.get_service_model("bedrock-agent-runtime").operation_model("InvokeAgent")
_EVENT_SHAPE = _RUNTIME.output_shape.members["completion"]
T0 = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)


def _conforms(value: Any, shape: Any, path: str = "") -> None:
    """``value`` uses only members ``shape`` defines (botocore's model)."""
    kind = shape.type_name
    if kind == "structure":
        assert isinstance(value, dict), path
        for key, item in value.items():
            assert key in shape.members, f"{path}.{key} is not in {shape.name}"
            _conforms(item, shape.members[key], f"{path}.{key}")
    elif kind == "list":
        for i, item in enumerate(value):
            _conforms(item, shape.member, f"{path}[{i}]")
    elif kind == "map":
        for key, item in value.items():
            _conforms(item, shape.value, f"{path}[{key}]")
    elif kind == "blob":
        assert isinstance(value, bytes), path
    elif kind == "timestamp":
        assert isinstance(value, datetime), path
    elif kind == "string":
        assert isinstance(value, str), path


class FakeRuntime:
    """A ``bedrock-agent-runtime`` client: scripted completions, requests
    validated against botocore's InvokeAgent input shape."""

    def __init__(self, *completions: list[dict[str, Any]]) -> None:
        self.completions = list(completions)
        self.requests: list[dict[str, Any]] = []

    def invoke_agent(self, **request: Any) -> dict[str, Any]:
        report = ParamValidator().validate(request, _RUNTIME.input_shape)
        assert not report.has_errors(), report.generate_report()
        self.requests.append(request)
        events = self.completions.pop(0)
        for event in events:
            _conforms(event, _EVENT_SHAPE)
        return {"completion": iter(events), "sessionId": request["sessionId"], "contentType": "application/json"}


def chunk(text: str) -> dict[str, Any]:
    return {"chunk": {"bytes": text.encode()}}


def trace(orchestration: dict[str, Any], at: int = 0, chain: int = 1) -> dict[str, Any]:
    return {"trace": {
        "agentId": "AGENT", "agentAliasId": "ALIAS", "sessionId": "ses-1", "agentVersion": "1",
        "eventTime": T0 + timedelta(seconds=at),
        "callerChain": [{"agentAliasArn": f"arn:aws:bedrock:us-east-1:1:agent-alias/A/{i}"} for i in range(chain)],
        "trace": {"orchestrationTrace": orchestration},
    }}


def return_control(invocation_id: str, *inputs: dict[str, Any]) -> dict[str, Any]:
    return {"returnControl": {"invocationId": invocation_id, "invocationInputs": list(inputs)}}


def function_input(group: str, function: str, **params: str) -> dict[str, Any]:
    return {"functionInvocationInput": {
        "actionGroup": group, "function": function, "actionInvocationType": "RESULT",
        "parameters": [{"name": k, "type": "string", "value": v} for k, v in params.items()],
    }}


def _adapter(runtime: FakeRuntime, **kw: Any) -> BedrockAgentsAdapter:
    return BedrockAgentsAdapter(
        "bot", client=runtime, bedrock_agent_id="AGENT1234", bedrock_agent_alias_id="ALIAS1234", **kw,
    )


def _posts(mocks) -> list[list[dict]]:
    return [call.args[2] for call in mocks["ingestion"].add_entries.await_args_list]


def _entries(mocks) -> list[dict]:
    return [e for post in _posts(mocks) for e in post]


def test_is_a_context_source() -> None:
    assert isinstance(_adapter(FakeRuntime()), ContextSource)


def test_action_group_is_a_valid_create_agent_action_group_request() -> None:
    model = _SESSION.get_service_model("bedrock-agent").operation_model("CreateAgentActionGroup")
    request = {"agentId": "AGENT1234", "agentVersion": "DRAFT", **BedrockAgentsAdapter.action_group()}
    report = ParamValidator().validate(request, model.input_shape)
    assert not report.has_errors(), report.generate_report()
    names = [f["name"] for f in BedrockAgentsAdapter.action_group()["functionSchema"]["functions"]]
    assert names == ["recall_customer_context"]


async def test_invoke_seeds_context_and_posts_traces(mock_async_clients) -> None:
    mock_async_clients["retrieval"].get_context.return_value = CONTEXT
    runtime = FakeRuntime([
        trace({"rationale": {"traceId": "t-1", "text": "Look up the order, then the policy."}}, 1),
        trace({"invocationInput": {"traceId": "t-1", "invocationType": "ACTION_GROUP", "actionGroupInvocationInput": {
            "actionGroupName": "orders", "function": "lookup_order", "executionType": "LAMBDA",
            "parameters": [{"name": "order_id", "type": "string", "value": "A1"}]}}}, 2),
        trace({"observation": {"traceId": "t-1", "type": "ACTION_GROUP",
                               "actionGroupInvocationOutput": {"text": '{"status": "shipped"}'}}}, 3),
        trace({"invocationInput": {"traceId": "t-2", "invocationType": "KNOWLEDGE_BASE",
                                   "knowledgeBaseLookupInput": {"knowledgeBaseId": "KB1", "text": "refund policy"}}}, 4),
        trace({"observation": {"traceId": "t-2", "type": "KNOWLEDGE_BASE", "knowledgeBaseLookupOutput": {
            "retrievedReferences": [{"content": {"text": "30-day refunds."},
                                     "location": {"type": "S3", "s3Location": {"uri": "s3://kb/policy.md"}}}]}}}, 5),
        trace({"observation": {"traceId": "t-3", "type": "FINISH", "finalResponse": {"text": "Shipped."}}}, 6),
        chunk("A1 shipped. "),
        chunk("Refunds within 30 days."),
    ])
    adapter = _adapter(runtime)

    turn = await adapter.invoke("Where is A1?", session_id="ses-1", auth=ctx_auth("alice", aid="bot"))
    await adapter.close()

    assert turn.text == "A1 shipped. Refunds within 30 days."
    assert turn.return_control is None
    request = runtime.requests[0]
    assert request["enableTrace"] is True and request["sessionId"] == "ses-1"
    assert "Gold tier" in request["sessionState"]["promptSessionAttributes"][CONTEXT_ATTRIBUTE]
    assert len(_posts(mock_async_clients)) == 1
    entries = _entries(mock_async_clients)
    assert [(e["type"], e["participantId"]) for e in entries] == [
        ("user_message", "alice"),
        ("agent_reasoning", "bot"),
        ("tool_call", "bot"),
        ("tool_result", "bot"),
        ("tool_call", "bot"),
        ("tool_result", "bot"),
        ("agent_response", "bot"),
    ]
    assert entries[2]["variable"] == {"Name": "lookup_order", "InputValueText": '{"order_id":"A1"}'}
    assert entries[3]["variable"]["OutputValueText"] == '{"status": "shipped"}'
    assert entries[4]["variable"] == {"Name": "knowledge_base:KB1", "InputValueText": "refund policy"}
    assert json.loads(entries[5]["variable"]["OutputValueText"]) == [
        {"text": "30-day refunds.", "source": "s3://kb/policy.md"},
    ]
    assert entries[6]["content"] == "A1 shipped. Refunds within 30 days."
    assert [e["timestamp"] for e in entries] == sorted(e["timestamp"] for e in entries)


async def test_recall_calls_are_answered_in_process(mock_async_clients) -> None:
    mock_async_clients["retrieval"].get_context.return_value = CONTEXT
    runtime = FakeRuntime(
        [return_control("inv-1", function_input("agent_context", "recall_customer_context", topic="tier"))],
        [chunk("You're Gold tier.")],
    )
    adapter = _adapter(runtime, context_mode="manual")

    turn = await adapter.invoke("What tier am I?", session_id="ses-2", auth=ctx_auth("bob", aid="bot"))
    await adapter.close()

    assert turn.text == "You're Gold tier."
    first, second = runtime.requests
    assert "promptSessionAttributes" not in first.get("sessionState", {})  # manual mode: no seed
    assert "inputText" not in second
    assert second["sessionState"]["invocationId"] == "inv-1"
    [result] = second["sessionState"]["returnControlInvocationResults"]
    assert result["functionResult"]["function"] == "recall_customer_context"
    assert json.loads(result["functionResult"]["responseBody"]["TEXT"]["body"]) == CONTEXT
    assert len(_posts(mock_async_clients)) == 1
    entries = _entries(mock_async_clients)
    assert [e["type"] for e in entries] == ["user_message", "tool_call", "tool_result", "agent_response"]
    assert entries[1]["variable"] == {"Name": "recall_customer_context", "InputValueText": '{"topic":"tier"}'}
    assert json.loads(entries[2]["variable"]["OutputValueText"]) == CONTEXT


async def test_caller_action_groups_end_the_turn_and_recall_results_are_held(mock_async_clients) -> None:
    mock_async_clients["retrieval"].get_context.return_value = CONTEXT
    auth = ctx_auth("carol", aid="bot")
    runtime = FakeRuntime(
        [return_control(
            "inv-7",
            function_input("agent_context", "recall_customer_context", topic=""),
            function_input("billing", "get_invoice", invoice_id="I-9"),
        )],
        [chunk("Invoice I-9 is paid.")],
    )
    adapter = _adapter(runtime, context_mode="manual")

    turn = await adapter.invoke("Is I-9 paid?", session_id="ses-3", auth=auth)
    assert turn.return_control is not None and turn.return_control["invocationId"] == "inv-7"
    mine = {"functionResult": {"actionGroup": "billing", "function": "get_invoice",
                               "responseBody": {"TEXT": {"body": '{"paid": true}'}}}}
    final = await adapter.invoke(None, session_id="ses-3", auth=auth,
                                 return_control_results=[mine], invocation_id="inv-7")
    await adapter.close()

    assert final.text == "Invoice I-9 is paid."
    results = runtime.requests[1]["sessionState"]["returnControlInvocationResults"]
    assert [r["functionResult"]["function"] for r in results] == ["recall_customer_context", "get_invoice"]
    first, second = _posts(mock_async_clients)
    assert [e["type"] for e in first] == ["user_message", "tool_call", "tool_call"]
    assert [e["type"] for e in second] == ["tool_result", "tool_result", "agent_response"]
    assert second[1]["variable"] == {"Name": "get_invoice", "OutputValueText": '{"paid": true}'}


async def test_sub_agent_traces_are_opt_in_but_the_collaborator_call_is_kept(mock_async_clients) -> None:
    events = [
        trace({"invocationInput": {"traceId": "c-1", "invocationType": "AGENT_COLLABORATOR",
                                   "agentCollaboratorInvocationInput": {"agentCollaboratorName": "billing",
                                                                        "input": {"type": "TEXT", "text": "Is I-9 paid?"}}}}, 1),
        trace({"rationale": {"traceId": "s-1", "text": "Sub-agent thinking."}}, 2, chain=2),
        trace({"observation": {"traceId": "c-1", "type": "AGENT_COLLABORATOR", "agentCollaboratorInvocationOutput": {
            "agentCollaboratorName": "billing", "output": {"type": "TEXT", "text": "Paid."}}}}, 3),
        chunk("It's paid."),
    ]
    for include, expected in ((False, 4), (True, 5)):
        adapter = _adapter(FakeRuntime(), include_collaborator_traces=include)
        records = adapter.snapshot("ses-4", [{"inputText": "Is I-9 paid?", "events": events}], owner_id="dan")
        assert len(records) == expected
        assert records[1].variable == {"Name": "agent:billing", "InputValueText": "Is I-9 paid?"}
        await adapter.close()


async def test_captured_events_map_to_the_same_ids(mock_async_clients) -> None:
    events = [
        trace({"rationale": {"traceId": "t-9", "text": "Think."}}, 1),
        trace({"invocationInput": {"traceId": "t-9", "invocationType": "ACTION_GROUP_CODE_INTERPRETER",
                                   "codeInterpreterInvocationInput": {"code": "print(1+1)"}}}, 2),
        trace({"observation": {"traceId": "t-9", "type": "ACTION_GROUP_CODE_INTERPRETER",
                               "codeInterpreterInvocationOutput": {"executionOutput": "2"}}}, 3),
        chunk("2"),
    ]
    for event in events:
        _conforms(event, _EVENT_SHAPE)
    adapter = _adapter(FakeRuntime())
    one = adapter.snapshot("ses-5", [{"inputText": "1+1?", "events": events}], owner_id="erin")
    two = adapter.snapshot("ses-5", [{"inputText": "1+1?", "events": events}], owner_id="erin")
    assert [r.event_id for r in one] == [r.event_id for r in two]
    assert [r.event_type for r in one] == ["user_message", "agent_reasoning", "tool_call", "tool_result", "agent_response"]
    await adapter.push("ses-5", [{"inputText": "1+1?", "events": events}], auth=ctx_auth("erin", aid="bot"))
    await adapter.close()
    assert _entries(mock_async_clients)[3]["variable"] == {"Name": "code_interpreter", "OutputValueText": "2"}


async def test_invoke_without_a_client_is_a_clear_error() -> None:
    adapter = BedrockAgentsAdapter("bot")
    with pytest.raises(ValueError, match="bedrock-agent-runtime"):
        await adapter.invoke("hi", session_id="ses-6", auth=ctx_auth("f", aid="bot"))
    await adapter.close()
