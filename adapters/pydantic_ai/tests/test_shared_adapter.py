# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""One PydanticAIAdapter serves many users (ContextAuth and UserContextAuth)."""
from __future__ import annotations

import pytest
from agentic_context_pydantic_ai import PydanticAIAdapter
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

pytest.register_assert_rewrite("shared_adapter_contract")
from shared_adapter_contract import AGENT_ID, SharedAdapterContract  # noqa: E402

_AGENT = Agent(FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart("hi")])))


class _Harness:
    adapter_cls = PydanticAIAdapter

    def make_adapter(self) -> PydanticAIAdapter:
        return PydanticAIAdapter(AGENT_ID, context_mode="manual")

    async def open(self, adapter: PydanticAIAdapter) -> None:
        pass

    async def close(self, adapter: PydanticAIAdapter) -> None:
        await adapter.close()

    async def turn(self, adapter: PydanticAIAdapter, session_id: str, auth) -> None:
        await adapter.get_context(session_id, auth=auth)
        await _AGENT.run("hello", capabilities=[adapter.capability(session_id, auth=auth)])

    def live(self, adapter: PydanticAIAdapter):
        return adapter._beacon._users.live()

    def shared_http(self, adapter: PydanticAIAdapter):
        return adapter._beacon._users._http


class TestPydanticAISharedAdapter(SharedAdapterContract):
    @pytest.fixture
    def shared_harness(self):
        return _Harness()
