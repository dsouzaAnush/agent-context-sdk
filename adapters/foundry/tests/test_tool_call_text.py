# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Text the model sends alongside a tool call is an ``agent_reasoning`` Trace.

"Let me look you up." comes with a tool call, so it is recorded as reasoning;
only the final reply (no tool call) is an ``agent_response`` Message. Runs a
real MAF ``Agent`` tool loop on both capture paths: the adapter's ``run()``
and an attached ``context_provider()``.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import respx
from agent_framework import (
    Agent,
    AgentSession,
    BaseChatClient,
    ChatMiddlewareLayer,
    ChatResponse,
    ChatResponseUpdate,
    Content,
    FunctionInvocationLayer,
    Message,
    ResponseStream,
    tool,
)

from agentic_context_foundry.adapter import FoundryAdapter
from agentic_context_foundry.context_provider import collect_turn_records
from agentic_context_foundry.middleware import _ChatMiddleware, _FunctionMiddleware
from agentic_context_foundry.transformer import RecordTransformer

from ._auth import ctx_auth

LEAD, FINAL = "Let me look you up.", "Found you."


class _ToolThenReply(ChatMiddlewareLayer, FunctionInvocationLayer, BaseChatClient):
    """Call 1: text + a ``lookup`` call. Call 2: the final reply."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.calls = 0

    def _contents(self, n: int) -> list[Content]:
        if n == 1:
            return [Content.from_text(LEAD),
                    Content.from_function_call(call_id="c1", name="lookup", arguments='{"q": "x"}')]
        return [Content.from_text(FINAL)]

    def _inner_get_response(self, *, messages: Any, stream: bool, options: Any, **kw: Any) -> Any:
        self.calls += 1
        n = self.calls
        finish = "tool_calls" if n == 1 else "stop"
        if stream:
            async def updates():
                yield ChatResponseUpdate(
                    role="assistant", contents=self._contents(n), finish_reason=finish)
            return ResponseStream(updates(), finalizer=ChatResponse.from_updates)

        async def response() -> ChatResponse:
            return ChatResponse(messages=[Message("assistant", self._contents(n))],
                                finish_reason=finish)
        return response()


@tool
def lookup(q: str) -> str:
    """Look the customer up."""
    return "ok"


def _posted(router) -> list[dict]:
    return [e for c in router.calls if c.request.url.path.endswith("/entries")
            for e in json.loads(c.request.content)["entries"]]


@pytest.fixture
def beacon():
    with respx.mock(assert_all_called=False) as router:
        router.route().mock(return_value=httpx.Response(200, json={"userContext": []}))
        yield router


@pytest.mark.parametrize("path", ["adapter_run", "attached_provider", "adapter_stream"])
async def test_tool_call_text_is_agent_reasoning(path, beacon) -> None:
    adapter = FoundryAdapter("bot")
    auth = ctx_auth("u1", token="tok-u1", base_url="https://tse.example.com")
    session = AgentSession(session_id="s1")
    if path == "adapter_run":
        agent = Agent(client=_ToolThenReply(), tools=[lookup])
        await adapter.run(agent, "hello", session=session, auth=auth)
    elif path == "adapter_stream":
        agent = Agent(client=_ToolThenReply(), tools=[lookup])
        async for _ in adapter.stream(agent, "hello", session=session, auth=auth):
            pass
    else:
        agent = Agent(client=_ToolThenReply(), tools=[lookup],
                      context_providers=[adapter.context_provider()])
        await adapter.bind_auth("s1", auth)
        await agent.run("hello", session=session)
    await adapter.close()

    entries = _posted(beacon)
    types = [e["type"] for e in entries]
    assert types == ["user_message", "agent_reasoning", "tool_call", "tool_result",
                     "agent_response"]  # chronological on every path
    reasoning = [e for e in entries if e["type"] == "agent_reasoning"]
    assert [e["variable"] for e in reasoning] == [{"OutputValueText": LEAD}]  # once
    assert all(e["category"] == "Trace" and "content" not in e for e in reasoning)
    responses = [e for e in entries if e["type"] == "agent_response"]
    assert [e["content"] for e in responses] == [FINAL]
    assert {"tool_call", "tool_result"} <= set(types)


def test_chat_middleware_tool_step_text_and_text_reasoning_are_traces() -> None:
    mw = _ChatMiddleware(RecordTransformer("bot", "u1"), "s1", "turn-s1-0")
    tool_step = SimpleNamespace(finish_reason="tool_calls", messages=[Message("assistant", [
        Content.from_text_reasoning(text="user wants X"),
        Content.from_text(LEAD),
        Content.from_function_call(call_id="c1", name="lookup", arguments="{}"),
    ])])
    final = SimpleNamespace(finish_reason="stop", messages=[
        Message("assistant", [Content.from_text(FINAL)])])
    mw._capture(tool_step)
    mw._capture(final)

    assert [(r.event_type, r.category) for r in mw.records] == [
        ("agent_reasoning", "Trace"), ("agent_reasoning", "Trace"), ("agent_response", "Message"),
    ]
    assert [r.variable for r in mw.records[:2]] == [
        {"OutputValueText": "user wants X"}, {"OutputValueText": LEAD},
    ]
    assert mw.records[2].content == FINAL
    assert len({r.event_id for r in mw.records}) == 3  # distinct, so none is deduped


def _capture(tx: RecordTransformer, **extra: Any) -> dict:
    return {"transformer": tx, "session_id": "s1", "interaction_id": "turn-s1-0",
            "history_len": 0, "input_message_count": 1, "input_records": [], **extra}


async def test_response_without_tool_steps_keeps_middleware_order() -> None:
    """A client whose response holds only the final message: the reasoning and
    tool records come from the middleware, in order, before the reply."""
    tx = RecordTransformer("bot", "u1")
    timeline: list = []
    chat = _ChatMiddleware(tx, "s1", "turn-s1-0", timeline)
    func = _FunctionMiddleware(tx, "s1", "turn-s1-0", timeline)
    # finish_reason "stop" with a tool call: the contents decide, not the reason.
    chat._capture(SimpleNamespace(finish_reason="stop", messages=[Message("assistant", [
        Content.from_text(LEAD),
        Content.from_function_call(call_id="c1", name="lookup", arguments="{}"),
    ])]))

    async def ran() -> None:
        pass
    await func.process(SimpleNamespace(function=SimpleNamespace(name="lookup"), call_id="c1",
                                       arguments={}, result="ok"), ran)
    chat._capture(SimpleNamespace(finish_reason="stop", messages=[
        Message("assistant", [Content.from_text(FINAL)])]))

    response = SimpleNamespace(messages=[Message("assistant", [Content.from_text(FINAL)])])
    records = collect_turn_records(_capture(tx, chat_mw=chat, func_mw=func),
                                   SimpleNamespace(response=response))
    assert [r.event_type for r in records] == [
        "agent_reasoning", "tool_call", "tool_result", "agent_response",
    ]
    assert records[0].variable == {"OutputValueText": LEAD}
    assert records[-1].content == FINAL


def test_tool_step_with_two_texts_is_recorded_once() -> None:
    """Each text piece is one reasoning record on both sides, so the response's
    copy and the middleware's copy match and only one is kept."""
    tx = RecordTransformer("bot", "u1")
    step = Message("assistant", [
        Content.from_text("A"), Content.from_text("B"),
        Content.from_function_call(call_id="c1", name="lookup", arguments="{}"),
    ])
    chat = _ChatMiddleware(tx, "s1", "turn-s1-0")
    chat._capture(SimpleNamespace(finish_reason="tool_calls", messages=[step]))
    response = SimpleNamespace(messages=[step, Message("assistant", [Content.from_text(FINAL)])])
    records = collect_turn_records(_capture(tx, chat_mw=chat), SimpleNamespace(response=response))
    reasoning = [r.variable["OutputValueText"] for r in records if r.event_type == "agent_reasoning"]
    assert reasoning == ["A", "B"]


@pytest.mark.parametrize("kind", ["mcp_server_tool_call", "code_interpreter_tool_call",
                                  "function_approval_request"])
def test_text_before_a_hosted_tool_call_is_reasoning(kind) -> None:
    tx = RecordTransformer("bot", "u1")
    message = SimpleNamespace(role="assistant", message_id="m1", contents=[
        SimpleNamespace(type="text", text=LEAD), SimpleNamespace(type=kind),
    ])
    records = tx.from_message(message, "s1", "turn-s1-0", 1)
    assert [(r.event_type, r.variable) for r in records] == [
        ("agent_reasoning", {"OutputValueText": LEAD}),
    ]
