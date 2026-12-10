# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""One FinAdapter serves many users (ContextAuth and UserContextAuth)."""
from __future__ import annotations

import pytest
from agentic_context_fin import FinAdapter

pytest.register_assert_rewrite("shared_adapter_contract")
from shared_adapter_contract import AGENT_ID, SharedAdapterContract  # noqa: E402


class _Harness:
    adapter_cls = FinAdapter

    def make_adapter(self) -> FinAdapter:
        return FinAdapter(AGENT_ID, context_mode="manual")

    async def open(self, adapter: FinAdapter) -> None:
        pass

    async def close(self, adapter: FinAdapter) -> None:
        await adapter.close()

    async def turn(self, adapter: FinAdapter, session_id: str, auth) -> None:
        await adapter.get_context(session_id, auth=auth)
        convo = {"id": session_id, "source": {"body": "hello", "author": {"type": "user"}}}
        await adapter.push_conversation(convo, auth=auth)

    def live(self, adapter: FinAdapter):
        return adapter._beacon._users.live()

    def shared_http(self, adapter: FinAdapter):
        return adapter._beacon._users._http


class TestFinSharedAdapter(SharedAdapterContract):
    @pytest.fixture
    def shared_harness(self):
        return _Harness()
