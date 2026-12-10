# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""FinAdapter: data connector context, signed webhooks and Intercom conversations, Beacon mocked."""
from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from agentic_context_fin import FinAdapter, items_from_conversation, plain_text

from agentic_context import ContextSource

from ._auth import ctx_auth

CONTEXT = {"userContext": [{"sourceType": "ProfileFact", "entry": "Orders oat milk weekly"}]}


def part(pid: str, author: str, body: str, at: int, part_type: str = "comment") -> dict[str, Any]:
    return {"type": "conversation_part", "id": pid, "part_type": part_type, "body": body,
            "created_at": at, "author": {"type": author, "id": f"{author}-1"}}


def conversation(*parts: dict[str, Any], cid: str = "215467", external_id: str = "cust-42") -> dict[str, Any]:
    return {"type": "conversation", "id": cid, "created_at": 1765360000,
            "source": {"type": "conversation", "body": "<p>Where is my order?</p>",
                       "author": {"type": "user", "id": "u-1"}},
            "contacts": {"type": "contact.list", "contacts": [{"type": "contact", "id": "c-1",
                                                               "external_id": external_id}]},
            "conversation_parts": {"type": "conversation_part.list", "conversation_parts": list(parts)}}


def _entries(mocks) -> list[dict]:
    return [e for c in mocks["ingestion"].add_entries.await_args_list for e in c.args[2]]


def test_is_a_context_source() -> None:
    assert isinstance(FinAdapter("bot"), ContextSource)


async def test_context_for_the_data_connector(mock_async_clients) -> None:
    mock_async_clients["retrieval"].get_context.return_value = CONTEXT
    adapter = FinAdapter("bot", context_mode="manual")
    auth = ctx_auth("cust-42", aid="bot")

    answer = await adapter.context(215467, auth=auth)

    assert answer["status"] == "ok" and "Orders oat milk weekly" in answer["context"]
    created = mock_async_clients["ingestion"].create_conversation.await_args
    assert "intercom-215467" in json.dumps([created.args, created.kwargs], default=str)
    mock_async_clients["retrieval"].get_context.return_value = {"userContext": []}
    assert await adapter.context(215467, auth=auth) == {"status": "no_context"}
    await adapter.close()


async def test_context_pack_binds_owner_from_auth(mock_async_clients) -> None:
    pack = {"contextPackId": "Order_and_Delivery", "entries": [{"order": "A1", "status": "shipped"}]}
    mock_async_clients["retrieval"].get_context_pack = AsyncMock(return_value=pack)
    adapter = FinAdapter("bot")
    answer = await adapter.context("77", auth=ctx_auth("cust-7", aid="bot"),
                                   context_pack="Order_and_Delivery", params={"order_id": "A1"})
    await adapter.close()
    assert answer == {"status": "ok", "context": pack}
    call = mock_async_clients["retrieval"].get_context_pack.await_args
    assert call.args[:4] == ("intercom-77", "cust-7", "bot", "Order_and_Delivery")
    assert call.kwargs["params"] == {"order_id": "A1"}


async def test_each_lookup_is_saved_as_fins_tool_call(mock_async_clients) -> None:
    mock_async_clients["retrieval"].get_context.return_value = CONTEXT
    pack = {"contextPackId": "Order_and_Delivery", "entries": [{"order": "A1"}]}
    mock_async_clients["retrieval"].get_context_pack = AsyncMock(return_value=pack)
    adapter = FinAdapter("bot")
    auth = ctx_auth("cust-42", aid="bot")
    await adapter.context(215467, auth=auth)
    await adapter.context(215467, auth=auth, context_pack="Order_and_Delivery", params={"order_id": "A1"})
    await adapter.close()
    entries = _entries(mock_async_clients)
    assert [e["type"] for e in entries] == ["tool_call", "tool_result", "tool_call", "tool_result"]
    assert all(e["category"] == "Trace" for e in entries)
    assert "fin_data_connector" in json.dumps(entries[0]["variable"])
    assert "Orders oat milk weekly" in json.dumps(entries[1]["variable"])
    assert "Order_and_Delivery" in json.dumps(entries[2]["variable"]) and "A1" in json.dumps(entries[3]["variable"])


async def test_lookup_recording_is_optional_and_never_breaks_the_answer(mock_async_clients) -> None:
    mock_async_clients["retrieval"].get_context.return_value = CONTEXT
    quiet = FinAdapter("bot", record_lookups=False)
    assert (await quiet.context(1, auth=ctx_auth("cust-42", aid="bot")))["status"] == "ok"
    assert _entries(mock_async_clients) == []
    mock_async_clients["ingestion"].add_entries.side_effect = RuntimeError("Beacon down")
    loud = FinAdapter("bot")
    assert (await loud.context(2, auth=ctx_auth("cust-42", aid="bot")))["status"] == "ok"
    await quiet.close()
    await loud.close()


async def test_repeated_webhooks_post_each_message_once(mock_async_clients) -> None:
    adapter = FinAdapter("bot", context_mode="manual")
    auth = ctx_auth("cust-42", aid="bot")
    first = conversation(part("p1", "bot", "<p>It shipped &amp; arrives Friday.</p>", 1765360010),
                         part("p2", "admin", "Customer is VIP", 1765360020, part_type="note"))
    later = conversation(*first["conversation_parts"]["conversation_parts"],
                         part("p3", "user", "Thanks!", 1765360030),
                         part("p4", "admin", "Happy to help.", 1765360040),
                         part("p5", "bot", "", 1765360050))

    assert await adapter.push_conversation(first, auth=auth) == 2
    assert await adapter.push_conversation(first, auth=auth) == 0
    assert await adapter.push_conversation(later, auth=auth) == 2
    await adapter.close()

    entries = _entries(mock_async_clients)
    assert [(e["type"], e["content"]) for e in entries] == [
        ("user_message", "Where is my order?"),
        ("agent_response", "It shipped & arrives Friday."),
        ("user_message", "Thanks!"),
        ("agent_response", "Happy to help."),
    ]
    assert entries[0]["participantId"] == "cust-42"
    assert "Customer is VIP" not in json.dumps(entries)


async def test_shared_store_and_teammates_off(mock_async_clients) -> None:
    class Store:
        def __init__(self) -> None:
            self.saved: set[str] = set()

        async def new(self, session_id: str, ids: list[str]) -> list[str]:
            return [i for i in ids if f"{session_id}/{i}" not in self.saved]

        async def add(self, session_id: str, ids: list[str]) -> None:
            self.saved.update(f"{session_id}/{i}" for i in ids)

    store = Store()
    convo = conversation(part("p1", "admin", "A human here.", 1765360010), part("p2", "bot", "Fin here.", 1765360020))
    one = FinAdapter("bot", store=store, include_teammates=False, context_mode="manual")
    two = FinAdapter("bot", store=store, include_teammates=False, context_mode="manual")
    assert await one.push_conversation(convo, auth=ctx_auth("cust-42", aid="bot")) == 2
    assert await two.push_conversation(convo, auth=ctx_auth("cust-42", aid="bot")) == 0
    await one.close()
    await two.close()
    assert [e["content"] for e in _entries(mock_async_clients)] == ["Where is my order?", "Fin here."]


def test_verify_signature_and_customer_id() -> None:
    raw = b'{"data": {"item": {"id": "1"}}}'
    good = "sha1=" + hmac.new(b"secret", raw, hashlib.sha1).hexdigest()
    assert FinAdapter.verify_signature(raw, good, "secret")
    assert not FinAdapter.verify_signature(raw, good, "other")
    assert not FinAdapter.verify_signature(raw + b" ", good, "secret")
    assert not FinAdapter.verify_signature(raw, "", "secret")
    assert FinAdapter.customer_id(conversation()) == "cust-42"
    two = conversation()
    two["contacts"]["contacts"].append({"type": "contact", "id": "c-2", "external_id": "x"})
    assert FinAdapter.customer_id(two) is None


async def test_fetch_conversation_asks_for_plaintext() -> None:
    seen: list[httpx.Request] = []

    def intercom(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=conversation())

    adapter = FinAdapter("bot", client=httpx.AsyncClient(transport=httpx.MockTransport(intercom)))
    convo = await adapter.fetch_conversation("215467", access_token="ic-token")
    assert convo["id"] == "215467"
    request = seen[0]
    assert str(request.url) == "https://api.intercom.io/conversations/215467?display_as=plaintext"
    assert request.headers["authorization"] == "Bearer ic-token"
    assert request.headers["intercom-version"] == "2.14"
    with pytest.raises(ValueError):
        await adapter.fetch_conversation("1", access_token="")
    await adapter.close()


def test_items_are_ordered_and_text_is_plain() -> None:
    assert plain_text("<p>Hi<br>there &lt;3</p>") == "Hi\nthere <3"
    items = items_from_conversation(conversation(part("p1", "bot", "Same second", 1765360000)))
    assert [i["id"] for i in items] == ["source-215467", "p1"]
    assert items[0]["timestamp"] < items[1]["timestamp"]


def test_parts_without_created_at_are_not_dated_1970() -> None:
    convo = conversation(part("p1", "bot", "Shipped.", 1765360010))
    del convo["created_at"]
    items = items_from_conversation(convo)
    assert [i["content"] for i in items] == ["Where is my order?", "Shipped."]
    assert items[0]["timestamp"] < items[1]["timestamp"]
    assert not items[0]["timestamp"].startswith("1970")
    bare = conversation()
    del bare["created_at"]
    assert not items_from_conversation(bare)[0]["timestamp"].startswith("1970")
