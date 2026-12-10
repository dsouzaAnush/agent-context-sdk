# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""PydanticAIAdapter: real Pydantic AI runs on a scripted FunctionModel, Beacon clients mocked."""
from __future__ import annotations

import json
import os

import pytest
from agentic_context_pydantic_ai import PydanticAIAdapter
from pydantic import BaseModel
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.messages import (
    ModelMessagesTypeAdapter,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
)
from pydantic_ai.models.function import FunctionModel

from agentic_context import ContextSource

from ._auth import ctx_auth

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

CONTEXT = {"userContext": [{"sourceType": "ProfileFact", "entry": "Gold tier"}]}


def _entries(mocks) -> list[dict]:
    return [e for call in mocks["ingestion"].add_entries.await_args_list for e in call.args[2]]


def _scripted(*steps):
    seen: list = []

    def respond(messages, info):
        seen.append(info)
        step = steps[len(seen) - 1]
        return step(info) if callable(step) else step

    return FunctionModel(respond), seen


def _agent(model) -> Agent:
    agent = Agent(model, instructions="Be brief.")

    @agent.tool_plain
    def lookup_order(order_id: str) -> dict:
        """Look up an order."""
        if order_id == "bad":
            raise ModelRetry("no such order")
        return {"order_id": order_id, "status": "shipped"}

    return agent


def test_is_a_context_source() -> None:
    assert isinstance(PydanticAIAdapter("bot"), ContextSource)


def test_requires_auth() -> None:
    with pytest.raises(ValueError):
        PydanticAIAdapter("bot").capability("ses-1")


async def test_capability_ingests_one_run_with_tool_traces(mock_async_clients) -> None:
    adapter = PydanticAIAdapter("bot", context_mode="manual")
    auth = ctx_auth("alice", aid="bot")
    model, _ = _scripted(
        ModelResponse(parts=[ThinkingPart("Check the order."),
                             ToolCallPart("lookup_order", {"order_id": "A1"}, tool_call_id="call_1")]),
        ModelResponse(parts=[TextPart("Order A1 "), TextPart("shipped.")]),
    )

    result = await _agent(model).run("Where is A1?", capabilities=[adapter.capability("ses-1", auth=auth)])
    await adapter.close()

    assert result.output == "Order A1 shipped."
    assert mock_async_clients["ingestion"].add_entries.await_count == 1
    entries = _entries(mock_async_clients)
    assert [(e["type"], e["participantId"]) for e in entries] == [
        ("user_message", "alice"),
        ("agent_reasoning", "bot"),
        ("tool_call", "bot"),
        ("tool_result", "bot"),
        ("agent_response", "bot"),
    ]
    assert entries[0]["content"] == "Where is A1?"
    assert entries[2]["variable"] == {"Name": "lookup_order", "InputValueText": '{"order_id":"A1"}'}
    assert json.loads(entries[3]["variable"]["OutputValueText"]) == {"order_id": "A1", "status": "shipped"}
    assert entries[4]["content"] == "Order A1 shipped."
    assert {e["interactionId"] for e in entries} == {result.run_id}


async def test_recall_tool_and_seeded_instructions(mock_async_clients) -> None:
    mock_async_clients["retrieval"].get_context.return_value = CONTEXT
    adapter = PydanticAIAdapter("bot")
    auth = ctx_auth("alice", aid="bot")
    model, seen = _scripted(
        ModelResponse(parts=[ToolCallPart("recall_customer_context", {"topic": "tier"}, tool_call_id="c1")]),
        ModelResponse(parts=[TextPart("You're Gold tier.")]),
        ModelResponse(parts=[TextPart("Anything else?")]),
    )
    agent = _agent(model)

    first = await adapter.run(agent, "What tier am I?", session_id="ses-1", auth=auth)
    await adapter.run(agent, "Thanks", session_id="ses-1", auth=auth, message_history=first.all_messages())
    await adapter.close()

    assert {t.name for info in seen for t in info.function_tools} == {"lookup_order", "recall_customer_context"}
    assert all("Gold tier" in info.instructions and "Be brief." in info.instructions for info in seen)
    # One FAST read seeds the conversation; one more is the tool call.
    assert mock_async_clients["retrieval"].get_context.await_count == 2
    tool_result = next(e for e in _entries(mock_async_clients) if e["type"] == "tool_result")
    assert json.loads(tool_result["variable"]["OutputValueText"]) == CONTEXT
    second = mock_async_clients["ingestion"].add_entries.await_args_list[1].args[2]
    assert [(e["type"], e.get("content")) for e in second] == [
        ("user_message", "Thanks"), ("agent_response", "Anything else?"),
    ]


async def test_structured_output_is_the_answer_and_retries_are_results(mock_async_clients) -> None:
    class Answer(BaseModel):
        status: str

    adapter = PydanticAIAdapter("bot", context_mode="manual")
    model, _ = _scripted(
        ModelResponse(parts=[ToolCallPart("lookup_order", {"order_id": "bad"}, tool_call_id="c1")]),
        lambda info: ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"status": "unknown"},
                                                       tool_call_id="c2")]),
    )
    result = await adapter.run(_agent(model), "Status of bad?", session_id="ses-2",
                               auth=ctx_auth("bob", aid="bot"), output_type=Answer)
    await adapter.close()

    assert result.output == Answer(status="unknown")
    entries = _entries(mock_async_clients)
    assert [e["type"] for e in entries] == ["user_message", "tool_call", "tool_result", "agent_response"]
    assert "no such order" in entries[2]["variable"]["OutputValueText"]
    assert json.loads(entries[3]["content"]) == {"status": "unknown"}


async def test_streamed_run_ingests_once(mock_async_clients) -> None:
    async def stream(messages, info):
        yield "Hi "
        yield "there."

    adapter = PydanticAIAdapter("bot", context_mode="manual")
    agent = Agent(FunctionModel(stream_function=stream))
    async with agent.run_stream("Hello", capabilities=[adapter.capability("ses-3", auth=ctx_auth("c", aid="bot"))]) as run:
        assert await run.get_output() == "Hi there."
    await adapter.close()
    assert [(e["type"], e.get("content")) for e in _entries(mock_async_clients)] == [
        ("user_message", "Hello"), ("agent_response", "Hi there."),
    ]


async def test_stored_history_maps_to_the_same_records(mock_async_clients) -> None:
    adapter = PydanticAIAdapter("bot", context_mode="manual")
    model, _ = _scripted(
        ModelResponse(parts=[ToolCallPart("lookup_order", {"order_id": "A1"}, tool_call_id="call_1")]),
        ModelResponse(parts=[TextPart("Shipped.")]),
    )
    result = await _agent(model).run("Where is A1?")

    live = adapter.snapshot("ses-4", result.new_messages(), owner_id="carol")
    as_json = adapter.snapshot("ses-4", ModelMessagesTypeAdapter.dump_json(result.all_messages()), owner_id="carol")
    as_dicts = adapter.snapshot(
        "ses-4", ModelMessagesTypeAdapter.dump_python(result.all_messages(), mode="json"), owner_id="carol",
    )
    assert [r.event_id for r in live] == [r.event_id for r in as_json] == [r.event_id for r in as_dicts]
    assert [r.event_id for r in live][1:3] == ["call_1", "call_1-out"]

    await adapter.push("ses-4", ModelMessagesTypeAdapter.dump_json(result.all_messages()),
                       auth=ctx_auth("carol", aid="bot"))
    await adapter.close()
    assert [e["type"] for e in _entries(mock_async_clients)] == [
        "user_message", "tool_call", "tool_result", "agent_response",
    ]


async def test_recall_is_not_ready_after_release(mock_async_clients) -> None:
    adapter = PydanticAIAdapter("bot", context_mode="manual")
    auth = ctx_auth("dan", aid="bot")
    tool = adapter.recall_tool("ses-5", auth=auth)
    assert json.loads(await tool.function(topic="x"))["userContext"]
    await adapter.release(auth)
    assert json.loads(await tool.function(topic="x"))["status"] == "not_ready"
    await adapter.close()
