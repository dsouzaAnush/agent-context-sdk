# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Pack-scoped get_context_pack tool for the LangGraph adapter.

Parity with the ADK/Claude ``make_get_context_pack_tool`` coverage. The tool wraps
:meth:`agentic_context.AsyncRetrievalClient.get_context_pack` (POST GetContext) and
is best-effort: it NEVER raises, returning ``invalid_pack`` for an unadvertised id,
``not_ready`` when the turn has no open connection or the call fails, and ``ok``
with the pack payload on success. Session identity + owner are resolved from the
per-invocation ``RunnableConfig`` (``configurable.thread_id`` == ``session_id``),
so the tool is invoked here via ``tool.ainvoke({...}, config=...)`` — the same path
LangGraph's ToolNode/bind_tools use. ``owner_id`` is bound server-side, never taken
from the model (the LLM-facing schema is just ``context_pack_id`` + ``query``).
"""
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from agentic_context import CONTEXT_PACK_INSTRUCTION
from langchain_core.tools import BaseTool, StructuredTool

from agentic_context_langgraph import CONTEXT_PACK_INSTRUCTION as LG_INSTRUCTION
from agentic_context_langgraph import LangGraphAdapter

from ._auth import as_owner
from .conftest import _build_graph, tool_config, use_mock_connection

pytest.register_assert_rewrite("context_pack_contract")
from context_pack_contract import PACK, ContextPackToolContract  # noqa: E402

OWNER = "u@o.com"


def _make_adapter(retrieval_client: Any = None, **overrides: Any) -> LangGraphAdapter:
    kwargs: dict[str, Any] = {
        "graph": _build_graph(),
        "agent_id": "bot",
        "dataspace": "default",
    }
    kwargs.update(overrides)
    adapter = LangGraphAdapter(**kwargs)
    if retrieval_client is not None:
        adapter.conn = use_mock_connection(adapter, retrieval_client, auth=as_owner(OWNER))
    return adapter


def _mock_retrieval(return_value: Any = PACK) -> AsyncMock:
    client = AsyncMock()
    client.get_context_pack = AsyncMock(return_value=return_value)
    return client


async def _invoke(tool: StructuredTool, *, sid: str | None = "ses-1", **args: Any) -> Any:
    return await tool.ainvoke(args, config=tool_config(sid, OWNER))


class _Harness:
    conversation_id = "ses-1"
    owner_id = "u@o.com"
    agent_id = "bot"
    instruction = LG_INSTRUCTION

    def __init__(self) -> None:
        self.retrieval = _mock_retrieval(PACK)
        self.adapter = _make_adapter(self.retrieval)

    def set_pack_response(self, return_value: Any = None, *, raises: Exception | None = None) -> None:
        self.retrieval.get_context_pack = AsyncMock(return_value=return_value, side_effect=raises)

    def pack_versions(self) -> dict[str, int]:
        return self.adapter._pack_versions

    def catalog_block(self) -> str:
        return self.adapter._allowed_context_pack_list

    def make_tool(self, pack_ids: list[str]) -> StructuredTool:
        return self.adapter.make_get_context_pack_tool(pack_ids)

    async def invoke(self, tool: StructuredTool, **args: Any) -> dict:
        return await _invoke(tool, sid=self.conversation_id, **args)

    async def load_catalog(self, packs: list[dict]) -> None:
        self.retrieval.get_context_pack_list = AsyncMock(return_value={"contextPacks": packs})
        await self.adapter._maybe_inject_context_pack_list(
            {"messages": []}, conn=self.adapter.conn, is_open=True
        )


@pytest.fixture
def pack_harness() -> _Harness:
    return _Harness()


class TestContextPackContract(ContextPackToolContract):
    pass


# ─── LangGraph-specific ───────────────────────────────────────────────


def test_returns_structured_tool_hiding_config() -> None:
    adapter = _make_adapter(_mock_retrieval())
    tool = adapter.make_get_context_pack_tool(["PlanRules"])
    assert isinstance(tool, StructuredTool)
    assert isinstance(tool, BaseTool)
    assert tool.coroutine is not None
    assert tool.coroutine.__name__ == "get_context_pack"
    # context_pack_id, params, query, and context_pack_version are LLM-visible;
    # config is hidden.
    assert list(tool.args.keys()) == [
        "context_pack_id", "params", "query", "context_pack_version",
    ]


async def test_custom_owner_type_propagates() -> None:
    client = _mock_retrieval(PACK)
    adapter = _make_adapter(client, owner_type="account")
    tool = adapter.make_get_context_pack_tool(["PlanRules"])

    await _invoke(tool, sid="ses-1", context_pack_id="PlanRules")

    _, kwargs = client.get_context_pack.call_args
    assert kwargs["owner_type"] == "account"


async def test_no_connection_degrades_to_not_ready() -> None:
    # No open connection for the turn (no auth): nothing to call.
    adapter = _make_adapter(retrieval_client=None)
    tool = adapter.make_get_context_pack_tool(["PlanRules"])

    result = await _invoke(tool, sid="ses-1", context_pack_id="PlanRules")

    assert result["status"] == "not_ready"
    assert "connection" in result["detail"]


async def test_param_defaults_merge_with_query() -> None:
    client = _mock_retrieval(PACK)
    adapter = _make_adapter(client)
    tool = adapter.make_get_context_pack_tool(
        ["PlanRules"], param_defaults={"policy_type": "MEDICAL"},
    )

    await _invoke(tool, sid="ses-1", context_pack_id="PlanRules", query="copay")

    _, kwargs = client.get_context_pack.call_args
    assert kwargs["params"] == {"policy_type": "MEDICAL", "query": "copay"}


# ─── context-pack catalog (discovery) field projection ────────────────

async def test_empty_catalog_keeps_constructor_fallback() -> None:
    client = _mock_retrieval(PACK)
    client.get_context_pack_list = AsyncMock(return_value={"contextPacks": []})
    adapter = _make_adapter(client)
    tool = adapter.make_get_context_pack_tool(["PlanRules"])

    await adapter._maybe_inject_context_pack_list({"messages": []}, conn=adapter.conn, is_open=True)
    client.get_context_pack_list.reset_mock()
    await adapter._maybe_inject_context_pack_list({"messages": []}, conn=adapter.conn, is_open=False)
    client.get_context_pack_list.assert_not_awaited()
    result = await _invoke(tool, sid="ses-1", context_pack_id="PlanRules")

    assert adapter._allowed_pack_ids == set()
    assert adapter._allowed_context_pack_list == "[Available context packs]\n{}"
    assert result["status"] == "ok"


# ─── Server-side context_pack_instruction (pinned per session + fallback) ──


async def test_get_context_pack_instruction_pins_server_text_per_session() -> None:
    client = _mock_retrieval()
    client.get_system_prompt = AsyncMock(side_effect=["SERVER V1", "SERVER V2"])
    adapter = _make_adapter(client)

    assert await adapter.get_context_pack_instruction("ses-1", auth=as_owner(OWNER)) == "SERVER V1"
    assert await adapter.get_context_pack_instruction("ses-1", auth=as_owner(OWNER)) == "SERVER V1"
    assert await adapter.get_context_pack_instruction("ses-2", auth=as_owner(OWNER)) == "SERVER V2"
    assert client.get_system_prompt.await_count == 2
    client.get_system_prompt.assert_awaited_with("context_pack_instruction")


async def test_get_context_pack_instruction_404_falls_back_to_bundled() -> None:
    client = _mock_retrieval()
    client.get_system_prompt = AsyncMock(return_value=None)
    adapter = _make_adapter(client)

    assert await adapter.get_context_pack_instruction("ses-1", auth=as_owner(OWNER)) == CONTEXT_PACK_INSTRUCTION


async def test_get_context_pack_instruction_error_pins_fallback_for_session() -> None:
    client = _mock_retrieval()
    client.get_system_prompt = AsyncMock(side_effect=[RuntimeError("boom"), "SERVER PROMPT"])
    adapter = _make_adapter(client)

    assert await adapter.get_context_pack_instruction("ses-1", auth=as_owner(OWNER)) == CONTEXT_PACK_INSTRUCTION
    assert await adapter.get_context_pack_instruction("ses-1", auth=as_owner(OWNER)) == CONTEXT_PACK_INSTRUCTION
    # Within the failure cooldown a new session also skips the fetch.
    assert await adapter.get_context_pack_instruction("ses-2", auth=as_owner(OWNER)) == CONTEXT_PACK_INSTRUCTION
    assert client.get_system_prompt.await_count == 1


async def test_get_context_pack_instruction_without_auth_falls_back() -> None:
    # No auth= (so no connection): the bundled constant, not an error.
    adapter = LangGraphAdapter(graph=_build_graph(), agent_id="bot")
    async with adapter:
        assert await adapter.get_context_pack_instruction("ses-1") == CONTEXT_PACK_INSTRUCTION


async def test_injected_system_message_carries_instruction_then_catalog() -> None:
    from langchain_core.messages import SystemMessage

    client = _mock_retrieval()
    client.get_system_prompt = AsyncMock(return_value="SERVER INSTR")
    client.get_context_pack_list = AsyncMock(return_value={"contextPacks": [{"contextPackId": "PlanRules", "description": "d"}]})
    adapter = _make_adapter(client)

    out = await adapter._maybe_inject_context_pack_list(
        {"messages": []}, conn=adapter.conn, is_open=True, session_id="ses-1",
    )
    msg = out["messages"][0]
    assert isinstance(msg, SystemMessage)
    assert msg.id == "agentic-context-pack-list"
    assert msg.content.startswith("SERVER INSTR\n\n[Available context packs]\n{\"PlanRules\"")

    # Later turns reuse the pinned text.
    await adapter._maybe_inject_context_pack_list(
        {"messages": []}, conn=adapter.conn, session_id="ses-1"
    )
    client.get_system_prompt.assert_awaited_once()


async def test_injection_without_session_uses_bundled_instruction() -> None:
    client = _mock_retrieval()
    client.get_context_pack_list = AsyncMock(return_value={"contextPacks": [{"contextPackId": "PlanRules", "description": "d"}]})
    adapter = _make_adapter(client)

    out = await adapter._maybe_inject_context_pack_list(
        {"messages": []}, conn=adapter.conn, is_open=True
    )
    assert out["messages"][0].content.startswith(CONTEXT_PACK_INSTRUCTION)
    client.get_system_prompt.assert_not_awaited()


async def test_end_session_forgets_pinned_instruction() -> None:
    client = _mock_retrieval()
    client.get_system_prompt = AsyncMock(side_effect=["SERVER V1", "SERVER V2"])
    adapter = _make_adapter(client)

    assert await adapter.get_context_pack_instruction("ses-1", auth=as_owner(OWNER)) == "SERVER V1"
    await adapter.end_session("ses-1")
    assert await adapter.get_context_pack_instruction("ses-1", auth=as_owner(OWNER)) == "SERVER V2"


def test_owner_type_reaches_ingestion_manager() -> None:
    # Reads (get_context / get_context_pack) and writes (create_conversation /
    # create_session ownerType) must agree on owner_type, or the conversation is
    # ingested as one owner type and read back as another.
    adapter = _make_adapter(_mock_retrieval(), owner_type="employee")

    mgr = adapter._mgr_for("ses-1", "u@o.com", adapter.conn)

    assert mgr._owner_type == "employee"
