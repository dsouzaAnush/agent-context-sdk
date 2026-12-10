# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""One SemanticKernelAdapter serves many users (ContextAuth and UserContextAuth)."""
from __future__ import annotations

import pytest
from agentic_context_semantic_kernel import SemanticKernelAdapter
from semantic_kernel.contents import ChatHistory

pytest.register_assert_rewrite("shared_adapter_contract")
from shared_adapter_contract import AGENT_ID, SharedAdapterContract  # noqa: E402


class _Harness:
    adapter_cls = SemanticKernelAdapter

    def make_adapter(self) -> SemanticKernelAdapter:
        return SemanticKernelAdapter(AGENT_ID, context_mode="manual")

    async def open(self, adapter: SemanticKernelAdapter) -> None:
        pass

    async def close(self, adapter: SemanticKernelAdapter) -> None:
        await adapter.close()

    async def turn(self, adapter: SemanticKernelAdapter, session_id: str, auth) -> None:
        await adapter.get_context(session_id, auth=auth)
        history = ChatHistory()
        history.add_user_message("hello")
        history.add_assistant_message("hi")
        await adapter.push_chat_history(session_id, history, auth=auth)

    def live(self, adapter: SemanticKernelAdapter):
        return adapter._beacon._users.live()

    def shared_http(self, adapter: SemanticKernelAdapter):
        return adapter._beacon._users._http


class TestSemanticKernelSharedAdapter(SharedAdapterContract):
    @pytest.fixture
    def shared_harness(self):
        return _Harness()
