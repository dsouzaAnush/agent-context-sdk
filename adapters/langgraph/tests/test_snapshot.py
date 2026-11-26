# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Snapshot-mode tests for ``LangGraphAdapter`` against master's core SDK.

Snapshot-mode dispatch coverage: HumanMessage → user_message,
AIMessage with content + tool_calls → agent_reasoning + tool_call, AIMessage
content-only → agent_response, AIMessage tool_calls-only → tool_call only,
ToolMessage → tool_result. All snapshot records share a single interaction_id.
"""
from __future__ import annotations

import json
from typing import Annotated, TypedDict

import pytest
from agentic_context import ContextSource
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages

from agentic_context_langgraph import LangGraphAdapter

from ._auth import AUTH
from .conftest import _build_graph_with_tool


class _State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _stub_graph_with_messages(messages: list[BaseMessage]):
    """Build a tiny checkpointed graph and seed it with the given messages."""
    def node(state: _State, config):
        return {}

    g = StateGraph(_State)
    g.add_node("node", node)
    g.set_entry_point("node")
    g.set_finish_point("node")
    compiled = g.compile(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "ses-1"}}
    compiled.invoke({"messages": messages}, cfg)
    return compiled


# ─── Per-message-type dispatch ────────────────────────────────────


@pytest.mark.parametrize(
    "message, event_type, expected, metadata",
    [
        (
            HumanMessage(content="hi", id="hu-1"),
            "user_message",
            {"category": "Message", "content": "hi", "participant_id": None},
            {},
        ),
        (
            AIMessage(content="hi back", id="ai-1"),
            "agent_response",
            {"category": "Message", "content": "hi back", "participant_id": "bot"},
            {},
        ),
        (
            ToolMessage(content="result data", tool_call_id="tc-1", name="lookup"),
            "tool_result",
            {
                "category": "Trace",
                "content": None,
                "variable": {"Name": "lookup", "OutputValueText": "result data"},
            },
            {"tool_call_id": "tc-1"},
        ),
    ],
    ids=["human-message", "ai-content-only", "tool-message"],
)
def test_snapshot_single_message_emits_one_record(message, event_type, expected, metadata):
    g = _stub_graph_with_messages([message])
    adapter = LangGraphAdapter(
        agent_id="bot",
        graph=g,
    )
    records = adapter.snapshot("ses-1")
    matching = [r for r in records if r.event_type == event_type]
    assert len(matching) == 1
    r = matching[0]
    for attr, value in expected.items():
        assert getattr(r, attr) == value, attr
    for key, value in metadata.items():
        assert r.metadata.get(key) == value, key


def test_snapshot_ai_with_content_and_tool_calls_emits_reasoning_then_tool_call():
    g = _stub_graph_with_messages([
        AIMessage(
            content="I'll look this up",
            tool_calls=[{"name": "lookup", "args": {"q": "x"}, "id": "tc-1"}],
            id="ai-1",
        )
    ])
    adapter = LangGraphAdapter(
        agent_id="bot",
        graph=g,
    )
    records = adapter.snapshot("ses-1")
    types = [r.event_type for r in records]
    assert "agent_reasoning" in types
    assert "tool_call" in types
    reasoning = next(r for r in records if r.event_type == "agent_reasoning")
    tool_call = next(r for r in records if r.event_type == "tool_call")
    assert reasoning.category == "Trace"
    assert reasoning.content is None
    assert reasoning.variable == {"OutputValueText": "I'll look this up"}
    assert tool_call.category == "Trace"
    assert tool_call.variable["Name"] == "lookup"
    assert json.loads(tool_call.variable["InputValueText"]) == {"q": "x"}
    assert tool_call.metadata.get("tool_call_id") == "tc-1"
    # Order: reasoning before tool_call in the same AIMessage
    assert types.index("agent_reasoning") < types.index("tool_call")


def test_snapshot_ai_empty_content_with_tool_calls_no_reasoning():
    g = _stub_graph_with_messages([
        AIMessage(
            content="",
            tool_calls=[{"name": "lookup", "args": {}, "id": "tc-1"}],
            id="ai-1",
        )
    ])
    adapter = LangGraphAdapter(
        agent_id="bot",
        graph=g,
    )
    records = adapter.snapshot("ses-1")
    types = [r.event_type for r in records]
    assert "agent_reasoning" not in types
    assert "tool_call" in types


def test_snapshot_full_turn_five_records():
    """Tool graph yields user + reasoning + tool_call + tool_result + response."""
    g = _build_graph_with_tool(tool_output="ok")
    cfg = {"configurable": {"thread_id": "ses-1"}}
    g.invoke({"messages": [HumanMessage(content="go", id="hu-1")]}, cfg)

    adapter = LangGraphAdapter(
        agent_id="bot",
        graph=g,
    )
    records = adapter.snapshot("ses-1")
    types = [r.event_type for r in records]
    for required in ["user_message", "agent_reasoning", "tool_call", "tool_result", "agent_response"]:
        assert required in types, f"missing {required} in {types}"

    interaction_ids = {r.interaction_id for r in records}
    assert interaction_ids == {"turn-ses-1-snapshot"}


def test_snapshot_participant_id_multi_agent_contract():
    """All agent-side records carry ``agent_id``; user records carry no
    participant (a snapshot has no owner — :meth:`ingest` fills it in).

    Regression guard for the multi-agent wiring: customers deploy one
    ``LangGraphAdapter`` per sub-agent so Beacon can distinguish them by
    ``participantId``. Mirrors the ADK adapter's convention. The user-side
    invariant is locked in the same test so a future refactor can't silently
    cross the streams.
    """
    g = _build_graph_with_tool(tool_output="ok")
    cfg = {"configurable": {"thread_id": "ses-1"}}
    g.invoke({"messages": [HumanMessage(content="go", id="hu-1")]}, cfg)

    adapter = LangGraphAdapter(
        agent_id="bot",
        graph=g,
    )
    records = adapter.snapshot("ses-1")

    # Sanity: the snapshot produced every agent-side record type plus the user message.
    types = {r.event_type for r in records}
    for required in (
        "user_message",
        "agent_reasoning",
        "tool_call",
        "tool_result",
        "agent_response",
    ):
        assert required in types, f"missing {required} in {types}"

    for r in records:
        if r.event_type == "user_message":
            assert r.participant_id is None, (
                f"user_message participant_id={r.participant_id!r}, expected None"
            )
        else:
            assert r.participant_id == "bot", (
                f"{r.event_type} participant_id={r.participant_id!r}, "
                "expected 'bot' (derived from agent_id='bot')"
            )


def test_snapshot_user_record_has_no_participant_even_after_a_turn():
    """snapshot() takes no auth, so it never guesses an owner — not even the
    one a previous call drove the session for."""
    g = _stub_graph_with_messages([HumanMessage(content="hi", id="hu-1")])
    adapter = LangGraphAdapter(agent_id="bot", graph=g)

    (user,) = [r for r in adapter.snapshot("ses-1") if r.event_type == "user_message"]
    assert user.participant_id is None


async def test_snapshot_then_ingest_posts_user_entries_as_the_owner(respx_routes):
    """ingest() sends snapshot user records with participantId == the auth's
    owner == conversationOwnerId (so Beacon marks them role="owner"); agent
    records and an explicit user participant are kept."""
    from datetime import datetime, timezone

    from agentic_context import Record

    from ._auth import as_owner

    g = _build_graph_with_tool(tool_output="ok")
    g.invoke({"messages": [HumanMessage(content="go", id="hu-1")]},
             {"configurable": {"thread_id": "ses-1"}})
    explicit = Record(
        event_id="e-x", session_id="ses-1", agent_id="bot", event_type="user_message",
        participant_id="someone-else", content="relayed",
        timestamp=datetime.now(timezone.utc),
    )

    async with LangGraphAdapter(agent_id="bot", graph=g) as adapter:
        records = adapter.snapshot("ses-1")
        await adapter.ingest([*records, explicit], auth=as_owner("user-9"))

    body = json.loads(respx_routes["add_entries"].calls.last.request.content)
    assert body["conversationOwnerId"] == "user-9"
    by_content = {e.get("content"): e for e in body["entries"]}
    assert by_content["go"]["participantId"] == "user-9"
    assert by_content["relayed"]["participantId"] == "someone-else"
    assert {e["participantId"] for e in body["entries"]
            if e.get("content") not in ("go", "relayed")} == {"bot"}


def test_snapshot_graph_is_required():
    with pytest.raises(ValueError, match="requires graph="):
        LangGraphAdapter(agent_id="bot")


def test_snapshot_reasoning_classifier_override_makes_text_a_reply():
    g = _stub_graph_with_messages([
        AIMessage(
            content="here you go",
            tool_calls=[{"name": "lookup", "args": {}, "id": "tc-1"}],
            id="ai-1",
        )
    ])
    adapter = LangGraphAdapter(
        agent_id="bot",
        graph=g,
        reasoning_classifier=lambda msg: "reply",
    )
    records = adapter.snapshot("ses-1")
    types = [r.event_type for r in records]
    assert "agent_response" in types
    assert "agent_reasoning" not in types
    assert "tool_call" in types


def test_snapshot_satisfies_contextsource_protocol():
    g = _stub_graph_with_messages([HumanMessage(content="hi", id="hu-1")])
    adapter = LangGraphAdapter(
        agent_id="bot", graph=g
    )
    assert isinstance(adapter, ContextSource)


# ─── End-to-end ───────────────────────────────────────────────────


async def test_snapshot_end_to_end_posts_lifecycle_endpoints(respx_routes):
    """snapshot → ingest → close hits the lifecycle endpoints once each (no close_session)."""
    g = _build_graph_with_tool(tool_output="ok")
    cfg = {"configurable": {"thread_id": "ses-1"}}
    g.invoke({"messages": [HumanMessage(content="go", id="hu-1")]}, cfg)

    async with LangGraphAdapter(
        agent_id="bot", graph=g
    ) as adapter:
        records = adapter.snapshot("ses-1")
        await adapter.ingest(records, auth=AUTH)

    assert respx_routes["create_conv"].call_count == 1
    assert respx_routes["create_sess"].call_count == 1
    assert respx_routes["add_participants"].call_count == 1
    assert respx_routes["add_entries"].call_count == 1
    # Unified model: close() is local-only, no close_session POST to Beacon.
    assert respx_routes["close_sess"].call_count == 0

    body = json.loads(respx_routes["add_entries"].calls.last.request.content)
    posted_entries = body["entries"]
    assert all("category" in e for e in posted_entries)
    assert all("type" in e for e in posted_entries)
    interaction_ids = {e.get("interactionId") for e in posted_entries}
    assert interaction_ids == {"turn-ses-1-snapshot"}


# ─── Regression: event_id stability across re-snapshots ──────────


def test_tool_call_event_id_does_not_use_framework_tc_id():
    """tool_call event_id must be derived from (session, idx, name), not tc['id'].

    LangGraph's tool_call dicts can carry differing 'id' values across
    re-snapshots (server-generated, retry-generated, etc.). Using tc['id']
    as the event_id would give the same logical call different ids across
    reads. The adapter pins event_id to (session, idx, tool_name)
    so re-snapshots round-trip cleanly.
    """
    g = _stub_graph_with_messages([
        AIMessage(
            content="checking",
            tool_calls=[{"name": "lookup", "args": {"q": "x"}, "id": "call_xyz"}],
            id="ai-1",
        )
    ])
    a = LangGraphAdapter(agent_id="bot", graph=g)
    rec = next(r for r in a.snapshot("ses-1") if r.event_type == "tool_call")
    # Even though tc['id']="call_xyz", the event_id must NOT be that value.
    assert rec.event_id != "call_xyz"
    # And the framework id is preserved in metadata for correlation.
    assert rec.metadata.get("tool_call_id") == "call_xyz"


@pytest.mark.parametrize(
    "content, expected",
    [
        ([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
         '[{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]'),
        ("x" * 5000, "x" * 2000),
    ],
    ids=["list-content-json", "capped-at-2000"],
)
def test_snapshot_tool_result_output_text_matches_streaming(content, expected):
    """Snapshot tool_result text uses the same rendering + cap as streaming."""
    g = _stub_graph_with_messages(
        [ToolMessage(content=content, tool_call_id="tc-1", name="lookup")]
    )
    adapter = LangGraphAdapter(
        agent_id="bot", graph=g
    )
    (record,) = [r for r in adapter.snapshot("ses-1") if r.event_type == "tool_result"]
    assert record.variable["OutputValueText"] == expected
