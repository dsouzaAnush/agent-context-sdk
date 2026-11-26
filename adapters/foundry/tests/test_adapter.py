from __future__ import annotations

import logging
from typing import Any
from unittest.mock import AsyncMock

import pytest
from agent_framework import AgentSession, Content, Message, SessionContext

from agentic_context_foundry.adapter import FoundryAdapter, _PackCatalog
from agentic_context_foundry.transformer import RecordTransformer, stream_tool_args_ready

from ._auth import conn_of, ctx_auth, rc, signed_in

pytestmark = pytest.mark.usefixtures("offline_prompt")

AUTH = ctx_auth("user@x.com")


def _adapter(**kwargs: Any) -> FoundryAdapter:
    return FoundryAdapter(agent_id="bot", **kwargs)


def test_transformer_maps_five_event_types() -> None:
    tx = RecordTransformer("bot", "user@x.com")
    sid, iid = "ses-1", "turn-ses-1-0"
    user = tx.from_message(Message("user", [Content.from_text("hi")]), sid, iid, 0)
    assert user[0].event_type == "user_message"
    assert user[0].content == "hi"
    assert user[0].participant_id == "user@x.com"

    assistant = tx.from_message(
        Message("assistant", [Content.from_text("hello")]), sid, iid, 1,
    )
    assert assistant[0].event_type == "agent_response"

    reasoning = tx.from_message(
        Message("assistant", [Content.from_text_reasoning(text="think")]), sid, iid, 2,
    )
    assert reasoning[0].event_type == "agent_reasoning"
    assert reasoning[0].variable["OutputValueText"] == "think"

    call = tx.from_message(
        Message("assistant", [
            Content.from_function_call(call_id="c1", name="recall_customer_context", arguments={"query": "refund"}),
        ]),
        sid, iid, 3,
    )
    assert call[0].event_type == "tool_call"
    assert call[0].event_id == "c1"
    assert call[0].variable["Name"] == "recall_customer_context"

    result = tx.from_message(
        Message("tool", [Content.from_function_result(call_id="c1", result="ok")]),
        sid, iid, 4,
    )
    assert result[0].event_type == "tool_result"
    assert result[0].event_id == "c1-result"
    assert result[0].variable["Name"] == "recall_customer_context"
    assert result[0].variable["OutputValueText"] == "ok"

    # Content.from_function_call's real signature allows arguments as a raw
    # JSON string (not just a Mapping) — must not be silently dropped.
    json_call = tx.from_message(
        Message("assistant", [
            Content.from_function_call(
                call_id="c2", name="get_context_pack", arguments='{"context_pack_id": "PlanRules"}',
            ),
        ]),
        sid, iid, 5,
    )
    assert json_call[0].variable["InputValueText"] == '{"context_pack_id": "PlanRules"}'


def test_stream_update_skips_partial_tool_args() -> None:
    tx = RecordTransformer("bot", "user@x.com")
    sid, iid = "ses-1", "turn-ses-1-0"
    assert stream_tool_args_ready("{") is False
    assert stream_tool_args_ready('{"q": "refund"}') is True

    partial = tx.from_update(
        Message("assistant", [
            Content.from_function_call(call_id="c1", name="recall_customer_context", arguments="{"),
        ]),
        sid, iid, 0, tools_only=True,
    )
    assert partial == []

    complete = tx.from_update(
        Message("assistant", [
            Content.from_function_call(
                call_id="c1", name="recall_customer_context", arguments='{"q": "refund"}',
            ),
        ]),
        sid, iid, 1, tools_only=True,
    )
    assert complete[0].event_type == "tool_call"
    assert complete[0].event_id == "c1"
    assert complete[0].variable["InputValueText"] == '{"q": "refund"}'


@pytest.mark.parametrize(
    "state",
    [
        {"messages": [
            Message("user", [Content.from_text("one")]),
            Message("assistant", [Content.from_text("two")]),
        ]},
        # InMemoryHistoryProvider's namespace wins over a stale top-level
        # ``messages`` list.
        {
            "messages": [Message("user", [Content.from_text("stale")])],
            "in_memory": {"messages": [
                Message("user", [Content.from_text("one")]),
                Message("assistant", [Content.from_text("two")]),
            ]},
        },
    ],
    ids=["session-messages", "in-memory-history-provider-namespace"],
)
def test_snapshot_reads_session_messages_in_order(state: dict) -> None:
    adapter = _adapter()
    session = AgentSession(session_id="ses-1")
    session.state.update(state)
    adapter._agent_sessions["ses-1"] = session
    records = adapter.snapshot("ses-1", auth=AUTH)
    assert [r.event_type for r in records] == ["user_message", "agent_response"]
    assert [r.content for r in records] == ["one", "two"]
    assert records[0].interaction_id == "turn-ses-1-snapshot"


def test_snapshot_unknown_session_raises() -> None:
    with pytest.raises(KeyError):
        _adapter().snapshot("missing", auth=AUTH)


def test_snapshot_accepts_rehydrated_session_without_stream() -> None:
    adapter = _adapter()
    persisted = AgentSession(session_id="ses-cold")
    persisted.state["messages"] = [Message("user", [Content.from_text("one")])]
    rehydrated = AgentSession.from_dict(persisted.to_dict())

    records = adapter.snapshot("ses-cold", session=rehydrated, auth=AUTH)
    assert [r.content for r in records] == ["one"]
    assert "ses-cold" not in adapter._agent_sessions


@pytest.mark.asyncio
async def test_owner_type_propagates_to_session_manager() -> None:
    adapter = _adapter(owner_type="employee")
    manager = await adapter._manager("ses-1", "a@x.com", await conn_of(adapter, AUTH))
    assert manager._owner_type == "employee"
    await adapter.close()


@pytest.mark.asyncio
async def test_session_manager_carries_framework_agent_label() -> None:
    adapter = _adapter()
    manager = await adapter._manager("ses-1", "a@x.com", await conn_of(adapter, AUTH))
    assert manager._agent_participant_variable["AiAgentType"] == "MicrosoftAgentFramework"
    assert manager._agent_participant_variable["AiAgentApiName"] == "bot"
    await adapter.close()


@pytest.mark.asyncio
async def test_agent_participant_variable_full_override_wins() -> None:
    custom = {"AiAgentType": "MyRuntime", "AiAgentApiName": "override"}
    adapter = _adapter(agent_participant_variable=custom)
    manager = await adapter._manager("ses-1", "a@x.com", await conn_of(adapter, AUTH))
    assert manager._agent_participant_variable == custom
    await adapter.close()


@pytest.mark.parametrize(
    ("make", "kwargs", "expected"),
    [
        (ctx_auth, {}, "individual"),
        (signed_in, {}, "employee"),
        (signed_in, {"owner_type": "individual"}, "individual"),
    ],
    ids=["context-auth-default", "user-auth-default", "override-wins-over-auth-default"],
)
async def test_owner_type_resolution(make: Any, kwargs: dict, expected: str) -> None:
    adapter = FoundryAdapter(agent_id="bot", **kwargs)
    assert (await conn_of(adapter, make("u"))).owner_type == expected
    await adapter.close()


@pytest.mark.asyncio
async def test_one_session_serves_one_owner() -> None:
    """The first call records the session's owner; another owner is refused,
    the same owner with a new auth (signed in again) is not."""
    adapter = _adapter()
    o, conn = await adapter._resolve_call("ses-1", None, ctx_auth("a@x.com"))
    await adapter._manager("ses-1", o, conn)
    with pytest.raises(ValueError, match="session 'ses-1' belongs to another owner"):
        await adapter._resolve_call("ses-1", None, ctx_auth("b@x.com"))
    assert (await adapter._resolve_call("ses-1", None, ctx_auth("a@x.com")))[0] == "a@x.com"
    assert (await adapter._resolve_call("ses-2", None, ctx_auth("b@x.com")))[0] == "b@x.com"
    assert [k[1] for k in adapter._sessions] == ["a@x.com"]
    await adapter.end_session("ses-1")  # forgets the owner too
    assert (await adapter._resolve_call("ses-1", None, ctx_auth("b@x.com")))[0] == "b@x.com"
    await adapter.close()


@pytest.mark.asyncio
async def test_empty_format_context_is_blank() -> None:
    adapter = _adapter()
    assert adapter._format_context(None) == ""
    assert adapter._format_context({"userContext": []}) == ""
    assert adapter._format_context({"userContext": [{"entry": "prefers email"}]})
    await adapter.close()


@pytest.mark.asyncio
async def test_recall_customer_context_is_fast_only() -> None:
    adapter = _adapter()
    assert not hasattr(adapter, "get_deep_context")
    adapter.get_context = AsyncMock(return_value={"userContext": [{"entry": "profile"}]})
    fast = await adapter.recall_customer_context(session_id="ses-1", auth=AUTH)
    assert fast["userContext"][0]["entry"] == "profile"
    adapter.get_context.assert_awaited_once()
    await adapter.close()


def _pack_payload(pack_id: str = "PlanRules") -> dict:
    return {
        "contextPacks": [
            {
                "contextPackId": pack_id,
                "description": "plan rules",
                "dataNeeds": [],
            }
        ]
    }


@pytest.mark.asyncio
async def test_pack_list_and_invalid_pack() -> None:
    adapter = _adapter()
    (await rc(adapter, AUTH)).get_context_pack_list = AsyncMock(return_value=_pack_payload())
    listed = await adapter.get_context_pack_list(auth=AUTH)
    assert listed["contextPacks"][0]["contextPackId"] == "PlanRules"
    adapter._pack_catalog = _PackCatalog(pack_ids={"PlanRules"})
    invalid = await adapter.get_context_pack("Nope", session_id="ses-1", auth=AUTH)
    assert invalid["status"] == "invalid_pack"
    await adapter.close()


@pytest.mark.asyncio
async def test_pack_catalog_refreshes_only_on_session_start() -> None:
    adapter = _adapter()
    (await rc(adapter, AUTH)).get_context_pack_list = AsyncMock(return_value=_pack_payload())
    await adapter._maybe_inject_context_pack_list(await conn_of(adapter, AUTH), is_open=True)
    assert adapter._pack_catalog.pack_ids == {"PlanRules"}
    (await rc(adapter, AUTH)).get_context_pack_list.assert_awaited_once_with(agent_id="bot")

    (await rc(adapter, AUTH)).get_context_pack_list.reset_mock()
    await adapter._maybe_inject_context_pack_list(await conn_of(adapter, AUTH), is_open=False)
    (await rc(adapter, AUTH)).get_context_pack_list.assert_not_awaited()
    assert adapter._pack_catalog.pack_ids == {"PlanRules"}
    await adapter.close()


@pytest.mark.asyncio
async def test_pack_catalog_unchanged_on_api_failure() -> None:
    adapter = _adapter()
    (await rc(adapter, AUTH)).get_context_pack_list = AsyncMock(return_value=_pack_payload())
    await adapter._maybe_inject_context_pack_list(await conn_of(adapter, AUTH), is_open=True)
    assert adapter._pack_catalog.pack_ids == {"PlanRules"}
    previous_list = adapter._pack_catalog.block

    (await rc(adapter, AUTH)).get_context_pack_list = AsyncMock(side_effect=RuntimeError("down"))
    await adapter._maybe_inject_context_pack_list(await conn_of(adapter, AUTH), is_open=True)
    assert adapter._pack_catalog.pack_ids == {"PlanRules"}
    assert adapter._pack_catalog.block == previous_list
    await adapter.close()


@pytest.mark.asyncio
async def test_default_tools_names() -> None:
    adapter = _adapter()
    tools = adapter.default_tools("ses-1", "user@x.com", auth=AUTH)
    assert [t.name for t in tools] == [
        "recall_customer_context",
        "get_context_pack",
    ]
    await adapter.close()


@pytest.mark.asyncio
async def test_stream_records_user_message_and_ingests() -> None:
    adapter = _adapter()
    session = AgentSession(session_id="ses-stream")

    class _Stream:
        def __aiter__(self) -> _Stream:
            return self

        async def __anext__(self) -> Any:
            raise StopAsyncIteration

        async def get_final_response(self) -> Any:
            return type("_Final", (), {"messages": [
                Message("assistant", [Content.from_text("hi back")]),
            ]})()

    class _Agent:
        def run(self, *_a: Any, **_k: Any) -> _Stream:
            return _Stream()

    adapter.get_context = AsyncMock(return_value=None)
    adapter.get_context_pack_list = AsyncMock(return_value=None)
    (await rc(adapter, AUTH)).get_context_pack_list = AsyncMock(return_value={"contextPacks": []})
    adapter._manager = AsyncMock()  # type: ignore[method-assign]
    manager = AsyncMock()
    adapter._manager.return_value = manager

    records = [r async for r in adapter.stream(_Agent(), "hello", session=session, auth=AUTH)]
    assert [r.event_type for r in records] == ["user_message", "agent_response"]
    assert records[0].content == "hello"
    assert records[1].content == "hi back"
    manager.ingest.assert_awaited_once()
    manager.flush.assert_awaited_once()
    # One coalesced assistant reply — not one Record per streamed token.
    assert len(manager.ingest.await_args.args[0]) == 2
    assert "ses-stream" not in adapter._captures
    await adapter.close()


@pytest.mark.asyncio
async def test_stream_ingests_collected_records_if_model_fails() -> None:
    adapter = _adapter()
    session = AgentSession(session_id="ses-fail")

    class _Stream:
        def __aiter__(self) -> _Stream:
            return self

        async def __anext__(self) -> Any:
            raise RuntimeError("model down")

    class _Agent:
        def run(self, *_a: Any, **_k: Any) -> _Stream:
            return _Stream()

    adapter.get_context = AsyncMock(return_value=None)
    (await rc(adapter, AUTH)).get_system_prompt = AsyncMock(return_value=None)
    (await rc(adapter, AUTH)).get_context_pack_list = AsyncMock(return_value={"contextPacks": []})
    adapter._manager = AsyncMock()  # type: ignore[method-assign]
    manager = AsyncMock()
    adapter._manager.return_value = manager

    yielded: list[Any] = []
    with pytest.raises(RuntimeError, match="model down"):
        async for record in adapter.stream(_Agent(), "hello", session=session, auth=AUTH):
            yielded.append(record)

    assert [r.event_type for r in yielded] == ["user_message"]
    manager.ingest.assert_awaited_once()
    assert manager.ingest.await_args.args[0][0].event_type == "user_message"
    manager.flush.assert_awaited_once()
    assert "ses-fail" not in adapter._captures
    await adapter.close()


@pytest.mark.asyncio
async def test_stream_pops_capture_even_when_ingest_itself_fails() -> None:
    adapter = _adapter()
    session = AgentSession(session_id="ses-ok")

    class _FinalResponse:
        messages: list[Any] = []

    class _Stream:
        def __aiter__(self) -> _Stream:
            return self

        async def __anext__(self) -> Any:
            raise StopAsyncIteration

        async def get_final_response(self) -> Any:
            return _FinalResponse()

    class _Agent:
        def run(self, *_a: Any, **_k: Any) -> _Stream:
            return _Stream()

    adapter.get_context = AsyncMock(return_value=None)
    (await rc(adapter, AUTH)).get_context_pack_list = AsyncMock(return_value={"contextPacks": []})
    adapter._manager = AsyncMock()  # type: ignore[method-assign]
    manager = AsyncMock()
    manager.ingest = AsyncMock(side_effect=RuntimeError("beacon down"))
    adapter._manager.return_value = manager

    with pytest.raises(RuntimeError, match="beacon down"):
        async for _ in adapter.stream(_Agent(), "hello", session=session, auth=AUTH):
            pass

    assert "ses-ok" not in adapter._captures
    await adapter.close()


@pytest.mark.asyncio
async def test_start_session_logs_outcome(caplog: pytest.LogCaptureFixture) -> None:
    adapter = _adapter()
    manager = AsyncMock()
    manager._owner_id = "user@x.com"
    manager.create_session = AsyncMock(return_value={"session_id": "ses-1"})
    adapter._manager = AsyncMock(return_value=manager)  # type: ignore[method-assign]
    with caplog.at_level(logging.INFO):
        await adapter.start_session("ses-1", auth=AUTH)
    assert "start_session" in caplog.text
    assert "outcome=success" in caplog.text
    assert "user@x.com" in caplog.text

    manager.create_session = AsyncMock(side_effect=RuntimeError("denied"))
    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError, match="denied"):
        await adapter.start_session("ses-1", auth=AUTH)
    assert "outcome=denied" in caplog.text
    await adapter.close()


@pytest.mark.asyncio
async def test_stream_attached_provider_returns_assistant_after_after_run() -> None:
    """MAF runs after_run on stream exhaustion, before stream() maps the final reply."""
    adapter = _adapter()
    session = AgentSession(session_id="ses-attached")
    provider = adapter.context_provider()
    await adapter.bind_auth("ses-attached", AUTH)
    incoming = [Message("user", [Content.from_text("hello")])]
    context = SessionContext(session_id="ses-attached", input_messages=incoming)
    state = session.state.setdefault(provider.source_id, {})

    adapter.get_context = AsyncMock(return_value=None)
    (await rc(adapter, AUTH)).get_system_prompt = AsyncMock(return_value=None)
    (await rc(adapter, AUTH)).get_context_pack_list = AsyncMock(return_value={"contextPacks": []})
    adapter._manager = AsyncMock()  # type: ignore[method-assign]
    manager = AsyncMock()
    adapter._manager.return_value = manager

    await provider.before_run(agent=None, session=session, context=context, state=state)

    class _Stream:
        def __aiter__(self) -> _Stream:
            return self

        async def __anext__(self) -> Any:
            context._response = type("_Resp", (), {"messages": [
                Message("assistant", [Content.from_text("hi back")]),
            ]})()
            await provider.after_run(
                agent=None, session=session, context=context, state=state,
            )
            raise StopAsyncIteration

        async def get_final_response(self) -> Any:
            return context.response

    class _Agent:
        context_providers = [provider]

        def run(self, *_a: Any, **_k: Any) -> _Stream:
            return _Stream()

    records = [r async for r in adapter.stream(_Agent(), incoming, session=session, auth=AUTH)]
    assert [r.event_type for r in records] == ["user_message", "agent_response"]
    assert records[1].content == "hi back"
    manager.ingest.assert_awaited_once()
    assert "ses-attached" not in adapter._captures
    await adapter.close()


@pytest.mark.asyncio
async def test_stream_ingests_complete_tool_args_not_partial_delta() -> None:
    adapter = _adapter()
    session = AgentSession(session_id="ses-tools")

    class _Stream:
        def __init__(self) -> None:
            self._step = 0

        def __aiter__(self) -> _Stream:
            return self

        async def __anext__(self) -> Any:
            self._step += 1
            if self._step == 1:
                return Message("assistant", [
                    Content.from_function_call(
                        call_id="c1", name="recall_customer_context", arguments="{",
                    ),
                ])
            if self._step == 2:
                return Message("assistant", [
                    Content.from_function_call(
                        call_id="c1",
                        name="recall_customer_context",
                        arguments='{"q": "refund"}',
                    ),
                ])
            raise StopAsyncIteration

        async def get_final_response(self) -> Any:
            return type("_Final", (), {"messages": [
                Message("assistant", [
                    Content.from_function_call(
                        call_id="c1",
                        name="recall_customer_context",
                        arguments='{"q": "refund"}',
                    ),
                ]),
            ]})()

    class _Agent:
        def run(self, *_a: Any, **_k: Any) -> _Stream:
            return _Stream()

    adapter.get_context = AsyncMock(return_value=None)
    (await rc(adapter, AUTH)).get_system_prompt = AsyncMock(return_value=None)
    (await rc(adapter, AUTH)).get_context_pack_list = AsyncMock(return_value={"contextPacks": []})
    adapter._manager = AsyncMock()  # type: ignore[method-assign]
    manager = AsyncMock()
    adapter._manager.return_value = manager

    records = [r async for r in adapter.stream(_Agent(), "hello", session=session, auth=AUTH)]
    tool_calls = [r for r in records if r.event_type == "tool_call"]
    assert len(tool_calls) == 1
    assert tool_calls[0].variable["InputValueText"] == '{"q": "refund"}'
    ingested = manager.ingest.await_args.args[0]
    ingested_calls = [r for r in ingested if r.event_type == "tool_call"]
    assert ingested_calls[0].variable["InputValueText"] == '{"q": "refund"}'
    await adapter.close()


@pytest.mark.asyncio
async def test_stream_attached_provider_owner_is_the_xid() -> None:
    """A ContextAuth's owner is its xid; a stream(owner_id=) is ignored."""
    adapter = _adapter()
    bob = ctx_auth("bob")
    session = AgentSession(session_id="ses-owner-run")
    provider = adapter.context_provider()
    incoming = [Message("user", [Content.from_text("hello")])]
    context = SessionContext(session_id="ses-owner-run", input_messages=incoming)

    adapter.get_context = AsyncMock(return_value=None)
    (await rc(adapter, bob)).get_system_prompt = AsyncMock(return_value=None)
    (await rc(adapter, bob)).get_context_pack_list = AsyncMock(return_value={"contextPacks": []})
    adapter._manager = AsyncMock()  # type: ignore[method-assign]
    manager = AsyncMock()
    adapter._manager.return_value = manager

    class _Stream:
        def __aiter__(self) -> _Stream:
            return self

        async def __anext__(self) -> Any:
            state = session.state.setdefault(provider.source_id, {})
            await provider.before_run(
                agent=None, session=session, context=context, state=state,
            )
            assert adapter._captures["ses-owner-run"]["owner"] == "bob"
            context._response = type("_Resp", (), {"messages": [
                Message("assistant", [Content.from_text("hi back")]),
            ]})()
            await provider.after_run(
                agent=None, session=session, context=context, state=state,
            )
            raise StopAsyncIteration

        async def get_final_response(self) -> Any:
            return context.response

    class _Agent:
        context_providers = [provider]

        def run(self, *_a: Any, **_k: Any) -> _Stream:
            return _Stream()

    records = [
        r async for r in adapter.stream(
            _Agent(), incoming, session=session, owner_id="ignored",
            auth=bob,
        )
    ]
    assert [r.event_type for r in records] == ["user_message", "agent_response"]
    assert records[0].participant_id == "bob"
    adapter.get_context.assert_awaited()
    assert adapter.get_context.await_args.kwargs["owner_id"] == "bob"
    await adapter.close()


# ─── Server-side context_pack_instruction (pinned per session + fallback) ──


@pytest.mark.asyncio
async def test_get_context_pack_instruction_pins_server_text_per_session() -> None:
    adapter = _adapter()
    client = await rc(adapter, AUTH)
    client.get_system_prompt = AsyncMock(side_effect=["SERVER V1", "SERVER V2"])

    assert await adapter.get_context_pack_instruction("ses-1", auth=AUTH) == "SERVER V1"
    assert await adapter.get_context_pack_instruction("ses-1", auth=AUTH) == "SERVER V1"
    assert await adapter.get_context_pack_instruction("ses-2", auth=AUTH) == "SERVER V2"
    assert client.get_system_prompt.await_count == 2
    client.get_system_prompt.assert_awaited_with("context_pack_instruction")
    await adapter.close()


@pytest.mark.asyncio
async def test_get_context_pack_instruction_404_falls_back_to_bundled() -> None:
    from agentic_context import CONTEXT_PACK_INSTRUCTION

    adapter = _adapter()
    (await rc(adapter, AUTH)).get_system_prompt = AsyncMock(return_value=None)

    assert await adapter.get_context_pack_instruction("ses-1", auth=AUTH) == CONTEXT_PACK_INSTRUCTION
    await adapter.close()


@pytest.mark.asyncio
async def test_get_context_pack_instruction_error_pins_fallback_for_session() -> None:
    from agentic_context import CONTEXT_PACK_INSTRUCTION

    adapter = _adapter()
    (await rc(adapter, AUTH)).get_system_prompt = AsyncMock(
        side_effect=[RuntimeError("boom"), "SERVER PROMPT"],
    )

    assert await adapter.get_context_pack_instruction("ses-1", auth=AUTH) == CONTEXT_PACK_INSTRUCTION
    assert await adapter.get_context_pack_instruction("ses-1", auth=AUTH) == CONTEXT_PACK_INSTRUCTION
    # Within the failure cooldown a new session also skips the fetch.
    assert await adapter.get_context_pack_instruction("ses-2", auth=AUTH) == CONTEXT_PACK_INSTRUCTION
    assert (await rc(adapter, AUTH)).get_system_prompt.await_count == 1
    await adapter.close()


# ─── Constructor: no credentials; per-call auth ───────────────────────────


@pytest.mark.parametrize(
    "kwargs",
    [
        {"owner_id": "u"},
        {"auth": object()},
        {"private_key": "k", "consumer_key": "c", "subject": "s", "login_url": "l"},
        {"secrets_api_key": "k"},
        {"secrets_url": "https://s"},
    ],
    ids=["owner_id", "auth", "inline-creds", "secrets_api_key", "secrets_url"],
)
def test_constructor_takes_no_credentials(kwargs: dict) -> None:
    with pytest.raises(TypeError):
        FoundryAdapter(agent_id="bot", **kwargs)


async def test_every_beacon_call_needs_auth() -> None:
    adapter = _adapter()
    with pytest.raises(ValueError, match="auth= is required"):
        await adapter.start_session("s")
    with pytest.raises(ValueError, match="auth= is required"):
        await adapter.get_context("s")
    with pytest.raises(ValueError, match="auth= is required"):
        adapter.default_tools("s")
    with pytest.raises(ValueError, match="auth= is required"):
        await adapter.bind_auth("s", None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="auth= is required"):
        adapter.snapshot("s", session=AgentSession(session_id="s"))
    # Best-effort reads with no auth read nothing (never another connection).
    assert await adapter.recall_customer_context(session_id="s") == {"userContext": []}
    assert (await adapter.get_context_pack("p", session_id="s", valid_pack_ids=["p"]))[
        "status"] == "not_ready"
    assert await adapter.get_context_pack_list() is None
    await adapter.close()


async def test_owner_less_instruction_without_auth_is_the_bundled_text() -> None:
    from agentic_context import CONTEXT_PACK_INSTRUCTION

    adapter = _adapter()
    assert await adapter.get_context_pack_instruction("s") == CONTEXT_PACK_INSTRUCTION
    await adapter.close()


async def test_a_turn_with_no_auth_raises() -> None:
    adapter = _adapter()

    class _Agent:
        def run(self, *_a: Any, **_k: Any) -> Any:
            raise AssertionError("never reached")

    with pytest.raises(ValueError, match="auth= is required"):
        async for _ in adapter.stream(_Agent(), "hi", session=AgentSession(session_id="s")):
            pass
    await adapter.close()


async def test_auth_must_be_a_per_call_auth() -> None:
    adapter = _adapter()
    with pytest.raises(ValueError, match="auth= takes a UserContextAuth"):
        await adapter.get_context("s", auth=object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="auth= takes a UserContextAuth"):
        adapter.default_tools("s", auth=object())  # type: ignore[arg-type]
    await adapter.close()


async def test_context_auth_owner_is_xid_and_owner_id_is_ignored() -> None:
    adapter = _adapter()
    auth = ctx_auth("cust-1")
    owner, _ = await adapter._resolve_call("s", "someone-else", auth)
    assert owner == "cust-1"
    session = AgentSession(session_id="s")
    session.state["messages"] = [Message("user", [Content.from_text("hi")])]
    (record,) = adapter.snapshot("s", session=session, auth=auth, owner_id="other")
    assert record.participant_id == "cust-1"
    await adapter.close()


async def test_user_auth_owner_id_must_match() -> None:
    adapter = _adapter()
    alice = signed_in("alice")
    assert (await adapter._resolve_call("s", "alice", alice))[0] == "alice"
    with pytest.raises(ValueError, match="doesn't match the signed-in user"):
        await adapter._resolve_call("s", "bob", alice)
    await adapter.close()


async def test_one_auth_serves_its_sessions_until_released() -> None:
    adapter = _adapter()
    auth = ctx_auth("cust-1")
    conn = await conn_of(adapter, auth)
    await adapter.bind_auth("s1", auth)
    await adapter.bind_auth("s2", auth)
    assert (await adapter._resolve_call("s2", None, auth))[1] is conn
    assert auth.exchanges == 1
    # end_session forgets the session; the auth and its connection stay open.
    await adapter.end_session("s1")
    assert adapter._bound_auth("s1") is None and adapter._bound_auth("s2") is auth
    assert not conn.closed and (await conn_of(adapter, auth)) is conn
    await adapter.release(auth)
    assert conn.closed and adapter._bound_auth("s2") is None
    with pytest.raises(RuntimeError, match="was released"):
        await adapter.get_context("s2", auth=auth)
    await adapter.release(auth)  # repeat: no-op
    await adapter.close()
