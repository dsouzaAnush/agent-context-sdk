# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Per-call owner: every turn's owner comes from that call's ``auth=``.

A multi-tenant server constructs one credential-free adapter and passes each
end user's auth per call. The owner is:

- ``ContextAuth`` / ``ApiKeyAuth``: the auth's ``xid`` (``owner_id=`` ignored);
- ``UserContextAuth``: the signed-in user (``owner_id=``, if given, must match).

The owner flows into the per-turn POST /context ``owner_id``, the
per-``(session_id, owner, connection)`` manager pool, and the run config the
recall tool reads. One session serves one owner: a second owner on a bound
``session_id`` raises ``ValueError``.

The autouse ``_reset_shared_policy_state`` fixture (conftest) clears the
process-shared policy cache between cases.
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Annotated, Any, TypedDict

import httpx
import pytest
import respx
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from agentic_context_langgraph import LangGraphAdapter

from ._auth import as_owner, ctx_auth, signed_in
from .conftest import BASE_URL, CONTEXT_URL, mock_beacon_endpoints


class _State(TypedDict):
    messages: Annotated[list, add_messages]


def _build_graph():
    model = FakeListChatModel(responses=["hi there"])

    async def chat(state: _State) -> dict:
        return {"messages": [await model.ainvoke(state["messages"])]}

    builder: StateGraph = StateGraph(_State)
    builder.add_node("chat", chat)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    return builder.compile()


def _conn_kwargs(**overrides):
    base = {
        "agent_id": "bot",
        "dataspace": "default",
    }
    base.update(overrides)
    return base


def _mount(respx_mock) -> Any:
    """Mount the lifecycle routes + a POST /context route; return the route."""
    mock_beacon_endpoints(respx_mock)
    return respx_mock.post(CONTEXT_URL).mock(
        return_value=httpx.Response(200, json={})
    )


# ─── resolution: owner = the auth's ─────────────────────────────────


def _owner_of_context_call(route) -> str:
    return json.loads(route.calls.last.request.content)["owner_id"]


@pytest.mark.parametrize("owner_id", [None, "", "someone-else"], ids=["none", "empty", "other"])
async def test_context_auth_owner_is_xid_and_owner_id_is_ignored(respx_mock, owner_id):
    """A ContextAuth scopes the turn to its xid whatever ``owner_id=`` says."""
    get_route = _mount(respx_mock)
    async with LangGraphAdapter(graph=_build_graph(), **_conn_kwargs()) as adapter:
        async for _ in adapter.stream("hi", "ses-1", owner_id=owner_id, auth=as_owner("turn-owner")):
            pass
        assert [k[1] for k in adapter._owned_managers] == ["turn-owner"]

    assert _owner_of_context_call(get_route) == "turn-owner"


@respx.mock
async def test_signed_in_user_owner_id_must_match(respx_mock):
    """A UserContextAuth owns the turn; a different ``owner_id=`` is refused."""
    get_route = _mount(respx_mock)
    alice = signed_in("005ALICE")
    async with LangGraphAdapter(graph=_build_graph(), **_conn_kwargs()) as adapter:
        with pytest.raises(ValueError, match="doesn't match the signed-in user"):
            await adapter.run("hi", session_id="ses-1", owner_id="005BOB", auth=alice)
        await adapter.run("hi", session_id="ses-1", owner_id="005ALICE", auth=alice)

    assert _owner_of_context_call(get_route) == "005ALICE"


@respx.mock
async def test_missing_auth_raises(respx_mock):
    """No auth → ValueError at turn time, not a silent post to a blank owner;
    ``owner_id=`` alone is not enough."""
    _mount(respx_mock)
    async with LangGraphAdapter(graph=_build_graph(), **_conn_kwargs()) as adapter:
        with pytest.raises(ValueError, match="auth= is required"):
            async for _ in adapter.stream("hi", "ses-1", owner_id="tenant-a"):
                pass
        with pytest.raises(ValueError, match="auth= is required"):
            await adapter.run("hi", session_id="ses-1")


@respx.mock
async def test_run_forwards_auth(respx_mock):
    """``run()`` forwards ``auth=`` to ``stream()`` (it's a thin wrapper)."""
    get_route = _mount(respx_mock)
    async with LangGraphAdapter(graph=_build_graph(), **_conn_kwargs()) as adapter:
        await adapter.run("hi", session_id="ses-1", auth=as_owner("turn-owner"))

    assert _owner_of_context_call(get_route) == "turn-owner"


# ─── per-(session, owner) isolation ──────────────────────────────────


@respx.mock
async def test_one_session_serves_one_owner(respx_mock):
    """A session is bound to the owner of its first call: another owner on it
    raises ``ValueError`` before any graph run or POST, on stream and ingest
    alike; that owner's own sessions are unaffected."""
    routes = mock_beacon_endpoints(respx_mock)
    respx_mock.post(CONTEXT_URL).mock(return_value=httpx.Response(200, json={}))
    adapter = LangGraphAdapter(graph=_build_graph(), **_conn_kwargs())
    async with adapter:
        async for _ in adapter.stream("hi", "ses-1", auth=as_owner("tenant-a")):
            pass

        with pytest.raises(ValueError, match="belongs to another owner"):
            async for _ in adapter.stream("hi", "ses-1", auth=as_owner("tenant-b")):
                pass
        rec = adapter._record_from_user_input(
            {"messages": [("human", "x")]}, session_id="ses-1", idx=0, interaction_id="i-1",
        )
        with pytest.raises(ValueError, match="belongs to another owner"):
            await adapter.ingest([rec], auth=as_owner("tenant-b"))

        async for _ in adapter.stream("hi", "ses-2", auth=as_owner("tenant-b")):
            pass
        assert [k[:2] for k in adapter._owned_managers] == [
            ("ses-1", "tenant-a"), ("ses-2", "tenant-b"),
        ]
        assert adapter._session_owner["ses-1"].owner == "tenant-a"
    posted = {(str(c.request.url).split("/")[-2],
               json.loads(c.request.content)["conversationOwnerId"])
              for c in routes["add_entries"].calls}
    assert posted == {("ses-1", "tenant-a"), ("ses-2", "tenant-b")}


@respx.mock
async def test_same_owner_on_a_new_auth_keeps_the_session(respx_mock):
    """Re-sign-in: the same owner with a new auth object (a new connection)
    continues the bound session."""
    _mount(respx_mock)
    adapter = LangGraphAdapter(graph=_build_graph(), **_conn_kwargs())
    first, second = signed_in("005ALICE"), signed_in("005ALICE")
    async with adapter:
        async for _ in adapter.stream("hi", "ses-1", auth=first):
            pass
        await adapter.release(first)
        async for _ in adapter.stream("back", "ses-1", auth=second):
            pass
        keys = list(adapter._owned_managers)
        assert [k[:2] for k in keys] == [("ses-1", "005ALICE")]
        assert adapter._session_owner["ses-1"].conn_key == keys[0][2]


@respx.mock
async def test_end_session_drops_the_sessions_managers(respx_mock):
    """``end_session(sid)`` evicts that session's managers, its owner mapping
    and turn counter, leaves other sessions alone, and keeps the auths open."""
    _mount(respx_mock)
    adapter = LangGraphAdapter(graph=_build_graph(), **_conn_kwargs())
    a, b = as_owner("tenant-a"), as_owner("tenant-b")
    async with adapter:
        first_ids = {r.interaction_id async for r in adapter.stream("hi", "ses-1", auth=a)}
        async for _ in adapter.stream("hi", "ses-2", auth=b):
            pass

        await adapter.end_session("ses-1")

        assert not any(k[0] == "ses-1" for k in adapter._owned_managers)
        assert [k[:2] for k in adapter._owned_managers] == [("ses-2", "tenant-b")]
        assert "ses-1" not in adapter._session_owner
        assert "ses-1" not in adapter._opened_sessions
        # end_session never releases: tenant-a's auth still drives new turns,
        # and a resumed session's turn never reuses an earlier interaction id.
        resumed = [r async for r in adapter.stream("back", "ses-1", auth=a)]
        assert resumed and resumed[0].interaction_id not in first_ids
        assert a.exchanges == 1


@respx.mock
async def test_session_first_fetches_once_per_session(respx_mock):
    """SessionFirstPolicy fetches once per session."""
    get_route = _mount(respx_mock)
    adapter = LangGraphAdapter(graph=_build_graph(), **_conn_kwargs())
    a, b = as_owner("tenant-a"), as_owner("tenant-b")
    async with adapter:
        async for _ in adapter.stream("hi", "ses-1", auth=a):
            pass
        async for _ in adapter.stream("hi again", "ses-1", auth=a):
            pass
        async for _ in adapter.stream("hi", "ses-2", auth=b):
            pass
        async for _ in adapter.stream("hi again", "ses-2", auth=b):
            pass
        async for _ in adapter.stream("hi", "ses-3", auth=b):
            pass

    assert get_route.call_count == 3
    owners = [json.loads(c.request.content)["owner_id"] for c in get_route.calls]
    assert owners == ["tenant-a", "tenant-b", "tenant-b"]


@respx.mock
async def test_concurrent_turns_of_different_owners_never_cross_post(respx_mock):
    """Two owners' turns started concurrently (on their own sessions): each
    turn's records go out under its own owner and token only.
    """
    mock_beacon_endpoints(respx_mock)
    respx_mock.post(CONTEXT_URL).mock(return_value=httpx.Response(200, json={}))
    entries_route = respx_mock.post(
        re.compile(
            rf"^{re.escape(BASE_URL)}/api/v1/agentic/conversations/[^/]+/entries$"
        )
    ).mock(return_value=httpx.Response(200, json={"accepted": 1, "rejected": 0, "errors": []}))

    adapter = LangGraphAdapter(graph=_build_graph(), **_conn_kwargs())
    auths = {o: ctx_auth(o, token=f"tok-{o}") for o in ("tenant-a", "tenant-b")}

    async def _drive(owner: str) -> None:
        async for _ in adapter.stream(f"hi from {owner}", f"ses-{owner}", auth=auths[owner]):
            pass

    async with adapter:
        results = await asyncio.gather(
            _drive("tenant-a"), _drive("tenant-b"), return_exceptions=True
        )
        assert results == [None, None]
        assert sorted(k[:2] for k in adapter._owned_managers) == [
            ("ses-tenant-a", "tenant-a"), ("ses-tenant-b", "tenant-b"),
        ]

    seen = set()
    for call in entries_route.calls:
        body = json.loads(call.request.content)
        owner = body["conversationOwnerId"]
        assert call.request.headers["owner_id"] == owner
        assert call.request.headers["authorization"] == f"Bearer tok-{owner}"
        for entry in body["entries"]:
            content = entry.get("content")
            if content and content.startswith("hi from "):
                assert content == f"hi from {owner}"
                assert entry["participantId"] == owner
                seen.add(owner)
    assert seen == {"tenant-a", "tenant-b"}


@respx.mock
async def test_concurrent_same_session_different_owner_only_one_wins(respx_mock):
    """Two owners racing for one new ``session_id``: the first to bind it
    runs; the other raises ``ValueError`` and posts nothing."""
    routes = mock_beacon_endpoints(respx_mock)
    respx_mock.post(CONTEXT_URL).mock(return_value=httpx.Response(200, json={}))
    adapter = LangGraphAdapter(graph=_build_graph(), **_conn_kwargs())
    auths = {o: ctx_auth(o, token=f"tok-{o}") for o in ("tenant-a", "tenant-b")}

    async def _drive(owner: str) -> None:
        async for _ in adapter.stream(f"hi from {owner}", "ses-1", auth=auths[owner]):
            pass

    async with adapter:
        results = await asyncio.gather(
            _drive("tenant-a"), _drive("tenant-b"), return_exceptions=True
        )
    errors = [r for r in results if isinstance(r, ValueError)]
    assert len(errors) == 1 and results.count(None) == 1
    winner = "tenant-a" if results[0] is None else "tenant-b"
    owners = {json.loads(c.request.content)["conversationOwnerId"]
              for c in routes["add_entries"].calls}
    assert owners == {winner}


# ─── the recall tool reads the turn's owner from the run config ──────


@respx.mock
async def test_recall_tool_inside_the_graph_reads_the_turns_owner(respx_mock):
    """Inside ``stream()`` the tool recovers the turn's owner + connection from
    the RunnableConfig and reads *that owner's* cached payload; outside
    ``stream()`` (no stamped config) it serves nothing."""
    from langchain_core.runnables import RunnableConfig

    turn_payload = {"userContext": [{"text": "turn-owner-fact"}]}
    mock_beacon_endpoints(respx_mock)
    get_route = respx_mock.post(CONTEXT_URL).mock(
        return_value=httpx.Response(200, json=turn_payload)
    )
    seen: list[Any] = []
    holder: dict[str, Any] = {}

    async def chat(state: _State, config: RunnableConfig) -> dict:
        seen.append(await holder["tool"].ainvoke({}, config=config))
        return {"messages": [("ai", "ok")]}

    builder: StateGraph = StateGraph(_State)
    builder.add_node("chat", chat)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    adapter = LangGraphAdapter(graph=builder.compile(), **_conn_kwargs())
    holder["tool"] = adapter.make_context_retrieval_tool()
    async with adapter:
        async for _ in adapter.stream("hi", "ses-1", auth=as_owner("turn-owner")):
            pass
        assert _owner_of_context_call(get_route) == "turn-owner"
        gets = get_route.call_count
        outside = await holder["tool"].ainvoke({}, config={"configurable": {"thread_id": "ses-1"}})

    assert seen == [turn_payload]
    assert outside == {"userContext": []}
    # The recall tool is cache-only: no extra GET either way.
    assert get_route.call_count == gets
