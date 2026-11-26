# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Constructor validation for ``LangGraphAdapter``.

These tests do not run the graph or hit the network — they pin down the
shape of the public constructor contract:

- ``LangGraphAdapter(graph=..., agent_id=..., dataspace=...)`` succeeds and
  holds no credentials (it exposes ``__aenter__``; connections open per call).
- ``graph=`` and ``agent_id=`` are required -> ``ValueError``.
- No credentials or owner on the constructor: ``owner_id``, ``auth``,
  ``api_key``, ``base_url``, ``secret_server_url`` and the inline
  ``ContextAuth`` fields -> ``TypeError``. Every Beacon call takes ``auth=``.
- ``dataspace`` defaults to ``CDP_DATASPACE`` then ``"default"``.
- ``context_mode`` → policy mapping lives in ``test_smart_adapter_context_mode``;
  ``resolve_policy`` (slugs, unknown slug, instance passthrough) in
  ``test_smart_adapter_policies``.
"""
from __future__ import annotations

import pytest
from langgraph.graph import StateGraph

from agentic_context_langgraph import LangGraphAdapter

from .conftest import _build_graph


def _conn_kwargs(**overrides):
    base = {"agent_id": "bot", "dataspace": "default"}
    base.update(overrides)
    return base


def _self_driving(**kwargs):
    return LangGraphAdapter(graph=_build_graph(), **kwargs)


@pytest.mark.parametrize(
    "env, kwargs, dataspace",
    [
        ({}, _conn_kwargs(), "default"),
        ({}, {"agent_id": "bot"}, "default"),
        ({"CDP_DATASPACE": "from-env"}, {"agent_id": "bot"}, "from-env"),
        ({"CDP_DATASPACE": "from-env"}, _conn_kwargs(dataspace="explicit"), "explicit"),
    ],
    ids=["explicit-default", "dataspace-defaults", "dataspace-env", "explicit-wins-over-env"],
)
def test_construction_succeeds_without_credentials(
    monkeypatch: pytest.MonkeyPatch, env, kwargs, dataspace
) -> None:
    monkeypatch.delenv("CDP_DATASPACE", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    adapter = _self_driving(**kwargs)
    assert adapter._resolved_dataspace == dataspace
    assert adapter._conns.users.live() == []  # nothing opened until a call
    assert hasattr(adapter, "__aenter__") and hasattr(adapter, "__aexit__")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"owner_id": "o"},
        {"auth": object()},
        {"api_key": "tok"},
        {"base_url": "https://beacon.example.com"},
        {"secret_server_url": "https://secrets.internal"},
        {"private_key": "k", "consumer_key": "c", "subject": "s", "login_url": "l"},
    ],
    ids=["owner_id", "auth", "api_key", "base_url", "secret-server-url", "inline-credentials"],
)
def test_constructor_takes_no_credentials_or_owner(kwargs) -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        _self_driving(**_conn_kwargs(), **kwargs)


def test_missing_agent_id_raises_clear_error() -> None:
    """agent_id has no env-var fallback — missing it must surface a clear message."""
    with pytest.raises(ValueError, match="agent_id"):
        _self_driving(dataspace="default")


def test_graph_builder_receives_default_tools() -> None:
    """graph= may be a builder; it is called once with default_tools() and its
    return value becomes the driven graph."""
    compiled = _build_graph()
    received: list = []

    def build(sdk_tools):
        received.append(sdk_tools)
        return compiled

    adapter = LangGraphAdapter(graph=build, **_conn_kwargs())

    assert len(received) == 1
    assert [t.name for t in received[0]] == ["recall_customer_context", "get_context_pack"]
    assert adapter._graph is compiled


def test_compiled_graph_is_not_treated_as_builder() -> None:
    compiled = _build_graph()
    adapter = LangGraphAdapter(graph=compiled, **_conn_kwargs())
    assert adapter._graph is compiled


@pytest.mark.parametrize(("turn_owner", "expected"), [("turn-owner", "turn-owner"), (None, None)])
def test_user_record_participant_is_the_turns_owner(turn_owner, expected) -> None:
    """Beacon marks an entry role="owner" only when participantId == ownerId,
    so a turn's user record carries the turn's owner (none: ingest fills it)."""
    adapter = _self_driving(**_conn_kwargs())
    rec = adapter._record_from_user_input(
        {"messages": [("human", "hi")]}, session_id="ses-1", idx=0,
        interaction_id="turn-ses-1-0", owner=turn_owner,
    )
    assert rec is not None and rec.participant_id == expected


def test_user_participant_id_is_not_an_option() -> None:
    """The user participant is always the owner; there is no override."""
    with pytest.raises(TypeError, match="user_participant_id"):
        _self_driving(**_conn_kwargs(user_participant_id="explicit"))


@pytest.mark.parametrize(
    "returned",
    [None, StateGraph(dict)],
    ids=["none", "uncompiled-stategraph"],
)
def test_graph_builder_must_return_compiled_graph(returned) -> None:
    with pytest.raises(TypeError, match="compiled graph"):
        LangGraphAdapter(graph=lambda sdk_tools: returned, **_conn_kwargs())


async def _async_builder(sdk_tools):
    return _build_graph()


def test_async_graph_builder_raises_clear_error() -> None:
    with pytest.raises(TypeError, match="returned a coroutine"):
        LangGraphAdapter(graph=_async_builder, **_conn_kwargs())


def test_callable_snapshot_wrapper_is_not_treated_as_builder() -> None:
    """A callable with get_state but no astream_events (e.g. a snapshot-only
    proxy) is a graph, not a builder — it must not be invoked with tools."""

    class _SnapshotOnly:
        def __call__(self, *args):
            raise AssertionError("wrapper must not be called as a builder")

        def get_state(self, cfg):
            raise NotImplementedError

    wrapper = _SnapshotOnly()
    adapter = LangGraphAdapter(graph=wrapper, **_conn_kwargs())
    assert adapter._graph is wrapper


def test_graph_is_required() -> None:
    with pytest.raises(ValueError, match="requires graph="):
        LangGraphAdapter(**_conn_kwargs())
