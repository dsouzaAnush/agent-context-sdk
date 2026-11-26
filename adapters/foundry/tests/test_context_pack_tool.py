"""Pack-scoped get_context_pack tool for the Foundry adapter.

The shared behaviour runs from ``context_pack_contract``; this file supplies the
Foundry harness plus the Foundry-only checks. Catalog refresh cadence and
failure handling live in ``test_adapter.py``.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from agentic_context_foundry import CONTEXT_PACK_INSTRUCTION as FOUNDRY_INSTRUCTION
from agentic_context_foundry.adapter import FoundryAdapter

pytest.register_assert_rewrite("context_pack_contract")
from context_pack_contract import PACK, ContextPackToolContract  # noqa: E402

from ._auth import conn_of, ctx_auth  # noqa: E402


class _Harness:
    conversation_id = "ses-1"
    owner_id = "user@x.com"
    agent_id = "bot"
    instruction = FOUNDRY_INSTRUCTION

    def __init__(self) -> None:
        self.real = FoundryAdapter(agent_id=self.agent_id)
        self.adapter: Any = self.real
        self.auth = ctx_auth(self.owner_id)
        self.real._manager = AsyncMock(  # type: ignore[method-assign]
            return_value=SimpleNamespace(_owner_id=self.owner_id),
        )

    async def open(self) -> None:
        self.conn = await conn_of(self.adapter, self.auth)
        self.retrieval = self.conn.retrieval
        self.retrieval.get_context_pack = AsyncMock(return_value=PACK)
        self.retrieval.get_context_pack_list = AsyncMock(return_value={"contextPacks": []})

    def set_pack_response(self, return_value: Any = None, *, raises: Exception | None = None) -> None:
        self.retrieval.get_context_pack = AsyncMock(return_value=return_value, side_effect=raises)

    def pack_versions(self) -> dict[str, int]:
        return self.real._pack_catalog.versions

    def catalog_block(self) -> str:
        return self.real._pack_catalog.block

    def make_tool(self, pack_ids: list[str]) -> Any:
        self.real._pack_catalog.pack_ids = set(pack_ids)
        return self.adapter.make_get_context_pack_tool(
            self.conversation_id, self.owner_id, auth=self.auth,
        )

    async def invoke(self, tool: Any, **args: Any) -> dict:
        return await tool.invoke(arguments=args, skip_parsing=True)

    async def load_catalog(self, packs: list[dict]) -> None:
        self.retrieval.get_context_pack_list = AsyncMock(return_value={"contextPacks": packs})
        await self.real._maybe_inject_context_pack_list(self.conn, is_open=True)


@pytest.fixture
async def pack_harness():
    harness = _Harness()
    await harness.open()
    yield harness
    await harness.real.close()


class TestContextPackContract(ContextPackToolContract):
    pass


# ─── Foundry-specific ─────────────────────────────────────────────────


async def test_pack_tool_forwards_object_params(pack_harness: _Harness) -> None:
    """``params`` may arrive as a JSON object (not a string); it reaches the
    retrieval client unchanged."""
    h = pack_harness
    tool = h.make_tool(["PlanRules"])

    await h.invoke(tool, context_pack_id="PlanRules", params={"a": "1"})

    assert h.retrieval.get_context_pack.await_args.kwargs["params"] == {"a": "1"}
