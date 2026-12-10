# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""One BedrockAgentsAdapter serves many users (ContextAuth and UserContextAuth)."""
from __future__ import annotations

from typing import Any

import pytest
from agentic_context_bedrock_agents import BedrockAgentsAdapter

pytest.register_assert_rewrite("shared_adapter_contract")
from shared_adapter_contract import AGENT_ID, SharedAdapterContract  # noqa: E402


class _Runtime:
    def invoke_agent(self, **request: Any) -> dict[str, Any]:
        return {"completion": iter([{"chunk": {"bytes": b"hi"}}])}


class _Harness:
    adapter_cls = BedrockAgentsAdapter

    def make_adapter(self) -> BedrockAgentsAdapter:
        return BedrockAgentsAdapter(AGENT_ID, client=_Runtime(), bedrock_agent_id="A",
                                    bedrock_agent_alias_id="B", context_mode="manual")

    async def open(self, adapter: BedrockAgentsAdapter) -> None:
        pass

    async def close(self, adapter: BedrockAgentsAdapter) -> None:
        await adapter.close()

    async def turn(self, adapter: BedrockAgentsAdapter, session_id: str, auth) -> None:
        await adapter.get_context(session_id, auth=auth)
        await adapter.invoke("hello", session_id=session_id, auth=auth)

    def live(self, adapter: BedrockAgentsAdapter):
        return adapter._beacon._users.live()

    def shared_http(self, adapter: BedrockAgentsAdapter):
        return adapter._beacon._users._http


class TestBedrockAgentsSharedAdapter(SharedAdapterContract):
    @pytest.fixture
    def shared_harness(self):
        return _Harness()
