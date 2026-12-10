# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""SemanticKernelAdapter: real SK function-calling loop on a scripted chat service, Beacon clients mocked."""
from __future__ import annotations

import json

import pytest
from agentic_context_semantic_kernel import SemanticKernelAdapter
from pydantic import Field
from semantic_kernel import Kernel
from semantic_kernel.agents import ChatCompletionAgent
from semantic_kernel.connectors.ai.chat_completion_client_base import ChatCompletionClientBase
from semantic_kernel.connectors.ai.function_choice_behavior import FunctionChoiceBehavior
from semantic_kernel.connectors.ai.prompt_execution_settings import PromptExecutionSettings
from semantic_kernel.contents import (
    ChatHistory,
    ChatMessageContent,
    FunctionCallContent,
    ReasoningContent,
    TextContent,
)
from semantic_kernel.contents.utils.author_role import AuthorRole
from semantic_kernel.functions import kernel_function

from agentic_context import ContextSource

from ._auth import ctx_auth

CONTEXT = {"userContext": [{"sourceType": "ProfileFact", "entry": "Gold tier"}]}


class ScriptedService(ChatCompletionClientBase):
    """Answers with scripted messages; SK runs its real auto function-calling loop around it."""

    SUPPORTS_FUNCTION_CALLING = True
    steps: list = Field(default_factory=list)
    seen: list = Field(default_factory=list)

    async def _inner_get_chat_message_contents(self, chat_history, settings):
        self.seen.append((list(chat_history.messages), settings.extension_data.get("tools", [])))
        return [self.steps.pop(0)]

    def _update_function_choice_settings_callback(self):
        def update(config, settings, _type):
            settings.extension_data["tools"] = [f.fully_qualified_name for f in config.available_functions]
        return update

    def _reset_function_choice_settings(self, settings) -> None:
        settings.extension_data.pop("tools", None)


def _service(*steps) -> ScriptedService:
    return ScriptedService(ai_model_id="scripted", steps=list(steps), seen=[])


def _assistant(*items) -> ChatMessageContent:
    return ChatMessageContent(role=AuthorRole.ASSISTANT, items=list(items))


def _call(call_id: str, name: str, args: dict) -> FunctionCallContent:
    return FunctionCallContent(id=call_id, name=name, arguments=json.dumps(args))


class Orders:
    @kernel_function(description="Look up an order.")
    def lookup_order(self, order_id: str) -> dict:
        return {"order_id": order_id, "status": "shipped"}


def _agent(service: ScriptedService) -> ChatCompletionAgent:
    return ChatCompletionAgent(
        service=service, name="support", instructions="Be brief.", plugins=[Orders()],
        function_choice_behavior=FunctionChoiceBehavior.Auto(),
    )


def _entries(mocks) -> list[dict]:
    return [e for call in mocks["ingestion"].add_entries.await_args_list for e in call.args[2]]


def test_is_a_context_source() -> None:
    assert isinstance(SemanticKernelAdapter("bot"), ContextSource)


def test_requires_auth() -> None:
    with pytest.raises(ValueError):
        SemanticKernelAdapter("bot").plugin("ses-1")


async def test_run_posts_one_turn_with_function_traces(mock_async_clients) -> None:
    adapter = SemanticKernelAdapter("bot", context_mode="manual")
    service = _service(
        _assistant(ReasoningContent(text="Check the order."), _call("call_1", "Orders-lookup_order", {"order_id": "A1"})),
        _assistant(TextContent(text="Order A1 shipped.")),
    )
    seen_by_caller: list = []

    async def on_message(message) -> None:
        seen_by_caller.append(message)

    response = await adapter.run(_agent(service), "Where is order A1?", session_id="ses-1",
                                 auth=ctx_auth("alice", aid="bot"), on_intermediate_message=on_message)
    await adapter.close()

    assert str(response.message) == "Order A1 shipped."
    assert len(seen_by_caller) == 2  # the caller's callback still runs
    assert mock_async_clients["ingestion"].add_entries.await_count == 1
    entries = _entries(mock_async_clients)
    assert [(e["type"], e["participantId"]) for e in entries] == [
        ("user_message", "alice"),
        ("agent_reasoning", "bot"),
        ("tool_call", "bot"),
        ("tool_result", "bot"),
        ("agent_response", "bot"),
    ]
    assert entries[0]["content"] == "Where is order A1?"
    assert entries[2]["variable"] == {"Name": "Orders-lookup_order", "InputValueText": '{"order_id": "A1"}'}
    assert json.loads(entries[3]["variable"]["OutputValueText"]) == {"order_id": "A1", "status": "shipped"}
    assert entries[4]["content"] == "Order A1 shipped."
    assert len({e["interactionId"] for e in entries}) == 1


async def test_plugin_and_seeded_instructions_leave_the_agent_unchanged(mock_async_clients) -> None:
    mock_async_clients["retrieval"].get_context.return_value = CONTEXT
    adapter = SemanticKernelAdapter("bot")
    auth = ctx_auth("alice", aid="bot")
    service = _service(
        _assistant(_call("c1", "agent_context-recall_customer_context", {"topic": "tier"})),
        _assistant(TextContent(text="You're Gold tier.")),
        _assistant(TextContent(text="Anything else?")),
    )
    agent = _agent(service)

    first = await adapter.run(agent, "What tier am I?", session_id="ses-1", auth=auth)
    await adapter.run(agent, "Thanks", session_id="ses-1", auth=auth, thread=first.thread)
    await adapter.close()

    assert "agent_context" not in agent.kernel.plugins  # the caller's kernel is untouched
    assert agent.instructions == "Be brief."
    assert all("agent_context-recall_customer_context" in tools for _, tools in service.seen)
    assert all("Be brief." in str(h[0]) and "Gold tier" in str(h[0]) for h, _ in service.seen)
    # One FAST read seeds the conversation; one more is the tool call.
    assert mock_async_clients["retrieval"].get_context.await_count == 2
    tool_output = next(e for e in _entries(mock_async_clients) if e["type"] == "tool_result")
    assert json.loads(tool_output["variable"]["OutputValueText"]) == CONTEXT
    second = mock_async_clients["ingestion"].add_entries.await_args_list[1].args[2]
    assert [(e["type"], e.get("content")) for e in second] == [
        ("user_message", "Thanks"), ("agent_response", "Anything else?"),
    ]


async def test_seeded_context_cannot_open_a_template_block(mock_async_clients) -> None:
    mock_async_clients["retrieval"].get_context.return_value = {
        "userContext": [{"sourceType": "Note", "entry": "use {{$secret}} here"}],
    }
    adapter = SemanticKernelAdapter("bot")
    service = _service(_assistant(TextContent(text="Ok.")))
    await adapter.run(_agent(service), "Hi", session_id="ses-2", auth=ctx_auth("bob", aid="bot"))
    await adapter.close()
    assert "{ {$secret} }" in str(service.seen[0][0][0])


async def test_kernel_only_history_has_positional_ids(mock_async_clients) -> None:
    adapter = SemanticKernelAdapter("bot", context_mode="manual")
    kernel = Kernel()
    kernel.add_plugin(Orders(), "Orders")
    service = _service(
        _assistant(_call("call_9", "Orders-lookup_order", {"order_id": "B2"})),
        _assistant(TextContent(text="B2 shipped.")),
    )
    history = ChatHistory(system_message="Be brief.")
    history.add_user_message("Where is B2?")
    settings = PromptExecutionSettings(function_choice_behavior=FunctionChoiceBehavior.Auto())
    history.add_message(await service.get_chat_message_content(history, settings, kernel=kernel))

    await adapter.push_chat_history("ses-3", history, start=1, auth=ctx_auth("carol", aid="bot"))
    await adapter.close()

    entries = _entries(mock_async_clients)
    assert [e["type"] for e in entries] == ["user_message", "tool_call", "tool_result", "agent_response"]
    assert json.loads(entries[2]["variable"]["OutputValueText"]) == {"order_id": "B2", "status": "shipped"}
    # Positional ids: the same history maps to the same ids however it is read.
    restored = ChatHistory.restore_chat_history(history.serialize())

    def ids(h, start=0):
        return [r.event_id for r in adapter.snapshot("ses-3", h, owner_id="carol", start=start)]

    assert ids(history, 1) == ids(history) == ids(restored)
    assert ids(history)[1:3] == ["call_9", "call_9-out"]


async def test_recall_is_not_ready_after_release(mock_async_clients) -> None:
    adapter = SemanticKernelAdapter("bot", context_mode="manual")
    auth = ctx_auth("dan", aid="bot")
    plugin = adapter.plugin("ses-5", auth=auth)
    fn = plugin["recall_customer_context"]
    assert json.loads(str(await fn.invoke(Kernel(), topic="x")))["userContext"]
    await adapter.release(auth)
    assert json.loads(str(await fn.invoke(Kernel(), topic="x")))["status"] == "not_ready"
    await adapter.close()
