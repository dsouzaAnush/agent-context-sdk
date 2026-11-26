# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Pack-scoped get_context_pack tool for the Google ADK adapter.

Parity with the Claude/LangGraph ``make_get_context_pack_tool`` coverage. The tool
wraps :meth:`agentic_context.AsyncRetrievalClient.get_context_pack` (POST
GetContext) and is best-effort: it NEVER raises, returning ``invalid_pack`` for an
unadvertised id, ``not_ready`` on any failure (client init / no client / call
error), and ``ok`` with the pack payload on success. ``conversation_id`` / owner /
owner_type / agent_id are resolved from the adapter (turn context), never from the
model — the LLM-facing args are just ``context_pack_id`` + ``query``.
"""
from __future__ import annotations

import warnings as _warnings
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from agentic_context_adk import CONTEXT_PACK_INSTRUCTION as ADK_INSTRUCTION
from agentic_context_adk import GoogleAdkAdapter

from agentic_context import CONTEXT_PACK_INSTRUCTION

from .conftest import in_turn, use_mock_connection

pytest.register_assert_rewrite("context_pack_contract")
from context_pack_contract import PACK, ContextPackToolContract  # noqa: E402

_ADK_IMPORT_WARNING = ("ignore", ".*_UnionGenericAlias.*", DeprecationWarning)
_ADK_BASE_AGENT_CONFIG_WARNING = ("ignore", ".*BaseAgentConfig.*", DeprecationWarning)


def _adapter_with_mock_pack(pack_return=PACK, *,
                            retrieval: object | None = ...) -> GoogleAdkAdapter:
    """Adapter wired so the pack tool resolves a live client + turn context.

    Pins ``context_mode="manual"`` (no auto-seed) and mocks the pack-tool seams:
    a mock connection every session is bound to (owner ``user@test.com``), its
    ``retrieval`` (the pack client), and ``_current_manager`` (a stub carrying
    ``_session_id``).
    """
    adapter = GoogleAdkAdapter(agent_id="test-agent", context_mode="manual")
    if retrieval is ...:
        retrieval = AsyncMock()
        retrieval.get_context_pack = AsyncMock(return_value=pack_return)
    # retrieval=None exercises the no-client path.
    use_mock_connection(adapter, retrieval=retrieval, owner="user@test.com")
    adapter._current_manager = MagicMock(
        return_value=SimpleNamespace(_session_id="conv-1"),
    )
    return adapter


def _conn(adapter: GoogleAdkAdapter):
    """The mock connection ``_adapter_with_mock_pack`` registered."""
    (slot,) = adapter._users._by_key.values()
    return slot.conn


def _make_pack_tool(adapter, valid_pack_ids, **kw):
    with _warnings.catch_warnings():
        _warnings.filterwarnings(*_ADK_IMPORT_WARNING)
        _warnings.filterwarnings(*_ADK_BASE_AGENT_CONFIG_WARNING)
        return adapter.make_get_context_pack_tool(valid_pack_ids, **kw)


class _Harness:
    conversation_id = "conv-1"
    owner_id = "user@test.com"
    agent_id = "test-agent"
    instruction = ADK_INSTRUCTION

    def __init__(self) -> None:
        self.real = _adapter_with_mock_pack(PACK)
        self.adapter = self.real
        self.retrieval = _conn(self.real).retrieval

    def set_pack_response(self, return_value=None, *, raises=None) -> None:
        self.retrieval.get_context_pack = AsyncMock(return_value=return_value, side_effect=raises)

    def pack_versions(self) -> dict[str, int]:
        return self.real._pack_catalog.versions

    def catalog_block(self) -> str:
        return self.real._pack_catalog.block

    def make_tool(self, pack_ids):
        return _make_pack_tool(self.real, pack_ids)

    async def invoke(self, tool, **args) -> dict:
        with in_turn(self.conversation_id):
            return await tool.func(**args)

    async def load_catalog(self, packs) -> None:
        self.retrieval.get_context_pack_list = AsyncMock(return_value={"contextPacks": packs})
        await self.real._inject_context_pack_list(
            SimpleNamespace(config=SimpleNamespace(system_instruction="BASE")),
            is_conversation_open=True, session_id=self.conversation_id,
        )


@pytest.fixture
def pack_harness() -> _Harness:
    return _Harness()


class TestContextPackContract(ContextPackToolContract):
    pass


# ─── ADK-specific ─────────────────────────────────────────────────────


def test_returns_function_tool():
    adapter = _adapter_with_mock_pack()
    tool = _make_pack_tool(adapter, ["PlanRules"])
    assert hasattr(tool, "func") and callable(tool.func)
    assert tool.__class__.__name__ == "FunctionTool"
    assert tool.func.__name__ == "get_context_pack"


@pytest.mark.asyncio
async def test_no_client_degrades_to_not_ready():
    adapter = _adapter_with_mock_pack(retrieval=None)
    tool = _make_pack_tool(adapter, ["PlanRules"])

    with in_turn("conv-1"):
        result = await tool.func(context_pack_id="PlanRules")

    assert result["status"] == "not_ready"
    assert "retrieval client" in result["detail"]


@pytest.mark.asyncio
async def test_param_defaults_merge_with_query():
    adapter = _adapter_with_mock_pack(PACK)
    tool = _make_pack_tool(adapter, ["PlanRules"], param_defaults={"policy_type": "MEDICAL"})

    with in_turn("conv-1"):
        await tool.func(context_pack_id="PlanRules", query="copay")

    _, kwargs = _conn(adapter).retrieval.get_context_pack.call_args
    assert kwargs["params"] == {"policy_type": "MEDICAL", "query": "copay"}


@pytest.mark.asyncio
async def test_empty_catalog_keeps_constructor_fallback():
    adapter = _adapter_with_mock_pack(PACK)
    _conn(adapter).retrieval.get_context_pack_list = AsyncMock(return_value={"contextPacks": []})
    tool = _make_pack_tool(adapter, ["PlanRules"])

    req = SimpleNamespace(config=SimpleNamespace(system_instruction="BASE"))
    await adapter._inject_context_pack_list(req, is_conversation_open=True, session_id="conv-1")
    _conn(adapter).retrieval.get_context_pack_list.reset_mock()
    await adapter._inject_context_pack_list(req, is_conversation_open=False, session_id="conv-1")
    _conn(adapter).retrieval.get_context_pack_list.assert_not_awaited()
    with in_turn("conv-1"):
        result = await tool.func(context_pack_id="PlanRules")

    assert adapter._pack_catalog.ids == set()
    assert adapter._pack_catalog.block == "[Available context packs]\n{}"
    assert result["status"] == "ok"


# ─── Server-side context_pack_instruction (pinned per session + fallback) ──


@pytest.mark.asyncio
async def test_get_context_pack_instruction_pins_server_text_per_session():
    adapter = _adapter_with_mock_pack()
    _conn(adapter).retrieval.get_system_prompt = AsyncMock(side_effect=["SERVER V1", "SERVER V2"])

    assert await adapter.get_context_pack_instruction("conv-1") == "SERVER V1"
    assert await adapter.get_context_pack_instruction("conv-1") == "SERVER V1"
    assert await adapter.get_context_pack_instruction("conv-2") == "SERVER V2"
    assert _conn(adapter).retrieval.get_system_prompt.await_count == 2
    _conn(adapter).retrieval.get_system_prompt.assert_awaited_with("context_pack_instruction")


@pytest.mark.asyncio
async def test_get_context_pack_instruction_404_falls_back_to_bundled():
    adapter = _adapter_with_mock_pack()
    _conn(adapter).retrieval.get_system_prompt = AsyncMock(return_value=None)

    assert await adapter.get_context_pack_instruction("conv-1") == CONTEXT_PACK_INSTRUCTION


@pytest.mark.asyncio
async def test_get_context_pack_instruction_error_pins_fallback_for_session():
    adapter = _adapter_with_mock_pack()
    _conn(adapter).retrieval.get_system_prompt = AsyncMock(
        side_effect=[RuntimeError("boom"), "SERVER PROMPT"],
    )

    assert await adapter.get_context_pack_instruction("conv-1") == CONTEXT_PACK_INSTRUCTION
    assert await adapter.get_context_pack_instruction("conv-1") == CONTEXT_PACK_INSTRUCTION
    # Within the failure cooldown a new session also skips the fetch.
    assert await adapter.get_context_pack_instruction("conv-2") == CONTEXT_PACK_INSTRUCTION
    assert _conn(adapter).retrieval.get_system_prompt.await_count == 1


@pytest.mark.asyncio
async def test_get_context_pack_instruction_no_client_falls_back_unpinned():
    # A connection without a retrieval client has no reader;
    # the helper degrades to the bundled text without pinning it, so a later
    # turn with a client still fetches.
    adapter = _adapter_with_mock_pack(retrieval=None)

    assert await adapter.get_context_pack_instruction("conv-1") == CONTEXT_PACK_INSTRUCTION

    rc = AsyncMock()
    rc.get_system_prompt = AsyncMock(return_value="SERVER PROMPT")
    _conn(adapter).retrieval = rc
    assert await adapter.get_context_pack_instruction("conv-1") == "SERVER PROMPT"


# ─── Instruction injection in the before-model callback ──────────────


def _llm_request(system_instruction):
    return SimpleNamespace(config=SimpleNamespace(system_instruction=system_instruction))


@pytest.mark.asyncio
async def test_inject_puts_instruction_between_base_and_catalog():
    adapter = _adapter_with_mock_pack()
    _conn(adapter).retrieval.get_system_prompt = AsyncMock(return_value="SERVER INSTR")
    _conn(adapter).retrieval.get_context_pack_list = AsyncMock(return_value={"contextPacks": [{"contextPackId": "PlanRules", "description": "d"}]})

    req = _llm_request("BASE")
    await adapter._inject_context_pack_list(req, is_conversation_open=True, session_id="conv-1")

    assert req.config.system_instruction.startswith(
        "BASE\n\nSERVER INSTR\n\n[Available context packs]\n{\"PlanRules\""
    )


@pytest.mark.asyncio
async def test_inject_skips_instruction_when_catalog_is_empty():
    adapter = _adapter_with_mock_pack()
    _conn(adapter).retrieval.get_context_pack_list = AsyncMock(return_value={"contextPacks": []})

    req = _llm_request("BASE")
    await adapter._inject_context_pack_list(req, is_conversation_open=True, session_id="conv-1")

    assert req.config.system_instruction == "BASE\n\n[Available context packs]\n{}"
    _conn(adapter).retrieval.get_system_prompt.assert_not_awaited()


@pytest.mark.asyncio
async def test_inject_without_session_reads_nothing():
    # No session → no bound auth → no connection: no catalog, no instruction.
    adapter = _adapter_with_mock_pack()
    _conn(adapter).retrieval.get_context_pack_list = AsyncMock(return_value={"contextPacks": [{"contextPackId": "PlanRules", "description": "d"}]})

    req = _llm_request(None)
    await adapter._inject_context_pack_list(req, is_conversation_open=True)

    assert req.config.system_instruction == "[Available context packs]\n{}"
    _conn(adapter).retrieval.get_context_pack_list.assert_not_awaited()
    _conn(adapter).retrieval.get_system_prompt.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("already_there", ["server", "bundled"])
async def test_inject_skips_instruction_already_in_agent_prompt(already_there):
    adapter = _adapter_with_mock_pack()
    _conn(adapter).retrieval.get_system_prompt = AsyncMock(return_value="SERVER INSTR")
    _conn(adapter).retrieval.get_context_pack_list = AsyncMock(return_value={"contextPacks": [{"contextPackId": "PlanRules", "description": "d"}]})
    text = "SERVER INSTR" if already_there == "server" else CONTEXT_PACK_INSTRUCTION
    base = f"{text}\n\nMY PROMPT"

    req = _llm_request(base)
    await adapter._inject_context_pack_list(req, is_conversation_open=True, session_id="conv-1")

    assert req.config.system_instruction.startswith(f"{base}\n\n[Available context packs]\n")


@pytest.mark.asyncio
async def test_inject_is_idempotent_within_a_request():
    adapter = _adapter_with_mock_pack()
    _conn(adapter).retrieval.get_context_pack_list = AsyncMock(return_value={"contextPacks": []})

    req = _llm_request("BASE")
    await adapter._inject_context_pack_list(req, is_conversation_open=True, session_id="conv-1")
    once = req.config.system_instruction
    await adapter._inject_context_pack_list(req, session_id="conv-1")

    assert req.config.system_instruction == once


@pytest.mark.asyncio
async def test_whole_number_float_version_is_accepted():
    """Gemini may emit integer args as floats (3.0); ADK doesn't coerce."""
    adapter = _adapter_with_mock_pack(PACK)
    tool = _make_pack_tool(adapter, ["PlanRules"])

    with in_turn("conv-1"):
        result = await tool.func(context_pack_id="PlanRules", context_pack_version=3.0)

    assert result["status"] == "ok"


@pytest.mark.asyncio
async def test_fractional_float_version_is_rejected():
    adapter = _adapter_with_mock_pack(PACK)
    tool = _make_pack_tool(adapter, ["PlanRules"])

    with in_turn("conv-1"):
        result = await tool.func(context_pack_id="PlanRules", context_pack_version=3.5)

    assert result["status"] == "invalid_version"
