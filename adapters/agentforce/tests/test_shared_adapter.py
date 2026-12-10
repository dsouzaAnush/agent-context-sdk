# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""One AgentforceAdapter serves many users (ContextAuth and UserContextAuth)."""
from __future__ import annotations

import httpx
import pytest
from agentic_context_agentforce import AgentforceAdapter

pytest.register_assert_rewrite("shared_adapter_contract")
from shared_adapter_contract import AGENT_ID, SharedAdapterContract  # noqa: E402


def _api(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/sessions"):
        return httpx.Response(200, json={"sessionId": "s-1", "messages": []})
    return httpx.Response(200, json={"messages": [{"type": "Inform", "message": "hi", "id": "m"}]})


class _Harness:
    adapter_cls = AgentforceAdapter

    def make_adapter(self) -> AgentforceAdapter:
        return AgentforceAdapter(AGENT_ID, agentforce_agent_id="0Xx", context_mode="manual",
                                 client=httpx.AsyncClient(transport=httpx.MockTransport(_api)))

    async def open(self, adapter: AgentforceAdapter) -> None:
        pass

    async def close(self, adapter: AgentforceAdapter) -> None:
        await adapter.close()

    async def turn(self, adapter: AgentforceAdapter, session_id: str, auth) -> None:
        await adapter.get_context(session_id, auth=auth)
        await adapter.send("hello", session_id=session_id, auth=auth, agentforce_token="t")

    def live(self, adapter: AgentforceAdapter):
        return adapter._beacon._users.live()

    def shared_http(self, adapter: AgentforceAdapter):
        return adapter._beacon._users._http


class TestAgentforceSharedAdapter(SharedAdapterContract):
    @pytest.fixture
    def shared_harness(self):
        return _Harness()
