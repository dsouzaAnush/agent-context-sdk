# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""HerokuAdapter against scripted Heroku Inference endpoints (httpx MockTransport), Beacon mocked.

The agents stream follows the Dev Center example: chat.completion with tool_calls,
tool.completion, final chat.completion, then `event: done` / `[DONE]`.
"""
from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from agentic_context_heroku import HerokuAdapter, items_from_completions, new_user_messages

from agentic_context import ContextSource

from ._auth import ctx_auth

CONTEXT = {"userContext": [{"sourceType": "ProfileFact", "entry": "Deploys app acme-api"}]}


def completion(content: str = "", *, tool_calls: list | None = None, cid: str = "chatcmpl-1",
               reasoning: dict | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content, "refusal": None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    if reasoning:
        message["reasoning"] = reasoning
    return {"id": cid, "object": "chat.completion", "created": 1, "model": "claude-4-5-sonnet",
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}],
            "usage": {}}


def call(cid: str, name: str, arguments: dict) -> dict[str, Any]:
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def tool_done(call_id: str, name: str, output: str) -> dict[str, Any]:
    return {"id": "chatcmpl-t", "object": "tool.completion", "created": 1, "model": "claude-4-5-sonnet",
            "choices": [{"index": 0, "message": {"role": "tool", "content": output, "tool_call_id": call_id,
                                                 "name": name}, "finish_reason": ""}], "usage": {}}


def sse(*events: dict[str, Any]) -> bytes:
    # Mixed spacing on purpose: the docs' example writes "event:message".
    body = "".join(f"event:message\ndata: {json.dumps(e)}\n\n" for e in events)
    return (body + "event: done\ndata: [DONE]\n\n").encode()


class Inference:
    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.responses.pop(0)
        if isinstance(reply, bytes):
            return httpx.Response(200, content=reply, headers={"content-type": "text/event-stream"})
        if isinstance(reply, int):
            return httpx.Response(reply, json={"error": "nope"})
        return httpx.Response(200, json=reply)

    def body(self, n: int) -> dict[str, Any]:
        return json.loads(self.requests[n].content)


def _adapter(api: Inference, **kw: Any) -> HerokuAdapter:
    return HerokuAdapter("bot", inference_url="https://us.inference.heroku.com", inference_key="inf-key",
                         model="claude-4-5-sonnet", client=httpx.AsyncClient(transport=httpx.MockTransport(api)), **kw)


def _entries(mocks) -> list[dict]:
    return [e for c in mocks["ingestion"].add_entries.await_args_list for e in c.args[2]]


def test_is_a_context_source() -> None:
    assert isinstance(_adapter(Inference()), ContextSource)


async def test_run_streams_agent_steps_and_posts_them(mock_async_clients) -> None:
    mock_async_clients["retrieval"].get_context.return_value = CONTEXT
    api = Inference(sse(
        completion(tool_calls=[call("tooluse_1", "dyno_run_command", {"cmd": "heroku releases"})]),
        tool_done("tooluse_1", "dyno_run_command", "v42 failed: missing DATABASE_URL"),
        completion("Release v42 failed because DATABASE_URL is missing.", cid="chatcmpl-2"),
    ))
    adapter = _adapter(api)
    history = [{"role": "system", "content": "You are a Heroku helper."},
               {"role": "user", "content": "old"}, {"role": "assistant", "content": "old answer"},
               {"role": "user", "content": "Why did my deploy fail?"}]
    tools = [{"type": "heroku_tool", "name": "dyno_run_command",
              "runtime_params": {"target_app_name": "acme-api", "tool_params": {"cmd": "heroku releases"}}}]

    turn = await adapter.run(history, session_id="conv-1", auth=ctx_auth("alice", aid="bot"), tools=tools)
    await adapter.close()

    assert turn.text == "Release v42 failed because DATABASE_URL is missing."
    assert len(turn.messages) == 3
    request = api.requests[0]
    assert request.url.path == "/v1/agents/heroku" and request.headers["authorization"] == "Bearer inf-key"
    body = api.body(0)
    assert body["model"] == "claude-4-5-sonnet" and body["tools"] == tools
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][0]["content"].startswith("You are a Heroku helper.")
    assert "Deploys app acme-api" in body["messages"][0]["content"]
    assert history[0]["content"] == "You are a Heroku helper."  # caller's list untouched
    entries = _entries(mock_async_clients)
    assert [e["type"] for e in entries] == ["user_message", "tool_call", "tool_result", "agent_response"]
    assert entries[0]["content"] == "Why did my deploy fail?"  # earlier turns not re-posted
    assert entries[1]["variable"]["Name"] == "dyno_run_command"
    assert entries[2]["variable"]["OutputValueText"] == "v42 failed: missing DATABASE_URL"


async def test_chat_runs_recall_and_your_tools_locally(mock_async_clients) -> None:
    mock_async_clients["retrieval"].get_context.return_value = CONTEXT
    api = Inference(
        completion(tool_calls=[call("c1", "recall_customer_context", {"topic": "apps"}),
                               call("c2", "scale_app", {"app": "acme-api", "web": 2})]),
        completion("Scaled acme-api to 2 web dynos.", reasoning={"thinking": "They own acme-api."}),
    )
    scaled: list[dict] = []

    async def scale_app(arguments: dict) -> dict:
        scaled.append(arguments)
        return {"ok": True}

    adapter = _adapter(api, context_mode="manual")
    turn = await adapter.chat([{"role": "user", "content": "Scale my API to 2"}], session_id="conv-2",
                              auth=ctx_auth("bob", aid="bot"),
                              tools=[{"type": "function", "function": {"name": "scale_app", "parameters": {}}}],
                              tool_handlers={"scale_app": scale_app})
    await adapter.close()

    assert turn.text == "Scaled acme-api to 2 web dynos."
    assert scaled == [{"app": "acme-api", "web": 2}]
    first, second = api.body(0), api.body(1)
    assert first["tool_choice"] == "auto"  # Heroku's default is "required"
    assert [t["function"]["name"] for t in first["tools"]] == ["scale_app", "recall_customer_context"]
    assert first["messages"] == [{"role": "user", "content": "Scale my API to 2"}]  # manual: no context
    results = [m for m in second["messages"] if m["role"] == "tool"]
    assert json.loads(results[0]["content"]) == CONTEXT
    assert json.loads(results[1]["content"]) == {"ok": True}
    entries = _entries(mock_async_clients)
    assert [e["type"] for e in entries] == [
        "user_message", "tool_call", "tool_call", "tool_result", "tool_result", "agent_reasoning", "agent_response",
    ]


async def test_unknown_tools_and_bad_arguments_go_back_to_the_model(mock_async_clients) -> None:
    api = Inference(
        completion(tool_calls=[call("c1", "nope", {}),
                               {"id": "c2", "type": "function", "function": {"name": "x", "arguments": "{bad"}}]),
        completion("ok"),
    )
    adapter = _adapter(api, context_mode="manual")
    await adapter.chat([{"role": "user", "content": "hi"}], session_id="c", auth=ctx_auth("e", aid="bot"))
    await adapter.close()
    results = [json.loads(m["content"]) for m in api.body(1)["messages"] if m["role"] == "tool"]
    assert results == [{"status": "unknown_tool", "name": "nope"},
                       {"status": "error", "message": "arguments are not JSON"}]


async def test_errors_raise_but_the_partial_turn_is_posted(mock_async_clients) -> None:
    adapter = _adapter(Inference(500), context_mode="manual")
    with pytest.raises(RuntimeError, match="HTTP 500"):
        await adapter.run([{"role": "user", "content": "hi"}], session_id="c", auth=ctx_auth("f", aid="bot"))
    await adapter.close()
    assert [e["type"] for e in _entries(mock_async_clients)] == ["user_message"]


async def test_needs_inference_settings(monkeypatch, mock_async_clients) -> None:
    for name in ("INFERENCE_URL", "INFERENCE_KEY", "INFERENCE_MODEL_ID"):
        monkeypatch.delenv(name, raising=False)
    adapter = HerokuAdapter("bot", context_mode="manual")
    with pytest.raises(ValueError, match="INFERENCE_URL"):
        await adapter.chat([{"role": "user", "content": "hi"}], session_id="c", auth=ctx_auth("g", aid="bot"))
    await adapter.close()
    monkeypatch.setenv("INFERENCE_URL", "https://x")
    monkeypatch.setenv("INFERENCE_KEY", "k")
    monkeypatch.setenv("INFERENCE_MODEL_ID", "claude-4-5-haiku")
    assert HerokuAdapter("bot").model == "claude-4-5-haiku"


def test_new_user_messages_and_items_are_pure() -> None:
    assert new_user_messages([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                              {"role": "user", "content": "c"}, {"role": "user", "content": "d"}]) == [
        {"role": "user", "content": "c"}, {"role": "user", "content": "d"}]
    items = items_from_completions([completion("hi")], turn_id="t", user_messages=[{"role": "user", "content": "yo"}])
    assert [(i["type"], i["id"]) for i in items] == [("message", "t-0"), ("message", "t-1")]
