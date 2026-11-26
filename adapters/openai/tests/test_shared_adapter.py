# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""One OpenAIAdapter serves many users (ContextAuth and UserContextAuth)."""
from __future__ import annotations

import warnings

import pytest

from agentic_context_openai import OpenAIAdapter

pytest.register_assert_rewrite("shared_adapter_contract")
from shared_adapter_contract import AGENT_ID, SharedAdapterContract  # noqa: E402


class _Harness:
    adapter_cls = OpenAIAdapter

    def make_adapter(self) -> OpenAIAdapter:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return OpenAIAdapter(AGENT_ID, context_mode="manual")

    async def open(self, adapter: OpenAIAdapter) -> None:
        pass

    async def close(self, adapter: OpenAIAdapter) -> None:
        await adapter.close()

    async def turn(self, adapter: OpenAIAdapter, session_id: str, auth) -> None:
        await adapter.get_context(session_id, auth=auth)
        await adapter.push(session_id, messages=[{"role": "user", "content": "hello"}], auth=auth)

    def live(self, adapter: OpenAIAdapter):
        return adapter._users.live()

    def shared_http(self, adapter: OpenAIAdapter):
        return adapter._users._http


class TestOpenAISharedAdapter(SharedAdapterContract):
    @pytest.fixture
    def shared_harness(self):
        return _Harness()
