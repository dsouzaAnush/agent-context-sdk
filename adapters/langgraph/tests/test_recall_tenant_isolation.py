# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Cross-tenant isolation for the on-demand recall tool (cache-only).

Regression for the read-path hazard: the recall tool used to call
``get_context`` with the owner resolved from the process-shared
``_session_owner`` map (one slot per ``session_id``). Two concurrent turns on
the *same* ``session_id`` but different owners could overwrite that slot
mid-``await``, so one tenant's recall could read another tenant's memory.

Under the current cache-only tool there is no live GET at all — the tool
reads whatever the adapter's policy-driven fetch stored in
``_SHARED_POLICY_STATE[(owner, agent_id, session_id, tenant)]``. The *same hazard*
still applies at the cache lookup: if the tool resolved owner from the
shared map, interleaved turns would read the wrong tenant's cached payload.

The fix is the same shape as before — the tool threads the turn's owner
through the per-invocation ``RunnableConfig`` (``configurable.agentic_owner_id``,
alongside ``thread_id``) so each tool call recovers *its own* run's tenant,
race-free. These tests pin that behaviour against the cache-only read:

- the config owner wins over the ``_session_owner`` map (the whole point);
- two same-session/different-owner reads each hit their own cache entry even
  when interleaved;
- with no owner on the config the tool serves nothing — there is no map
  fallback any more (the owner is whoever the call's ``auth=`` resolves to);
- the same owner + session on two tenants (Beacon base URLs) read separate
  cache entries.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock

from agentic_context_langgraph import LangGraphAdapter
from agentic_context_langgraph.adapter import _SessionOwner

from ._auth import as_owner, ctx_auth
from .conftest import _build_graph, mock_key, use_mock_connection


def _make_adapter(**overrides: Any) -> LangGraphAdapter:
    kwargs: dict[str, Any] = {
        "graph": _build_graph(),
        "agent_id": "bot",
        "dataspace": "default",
    }
    kwargs.update(overrides)
    adapter = LangGraphAdapter(**kwargs)
    for owner in ("alice@o.com", "bob@o.com", "caller@o.com", "victim@o.com"):
        use_mock_connection(adapter, AsyncMock(), auth=as_owner(owner))
    return adapter


def _seed_cache(
    adapter: LangGraphAdapter,
    *,
    owner: str,
    sid: str,
    payload: dict[str, Any],
    tenant: str = "",
) -> None:
    """Seed the process-shared policy state for (owner, agent_id, sid, tenant)."""
    cls = type(adapter)
    key = adapter._policy_key(sid, owner, tenant)
    with cls._SHARED_POLICY_LOCK:
        cls._SHARED_POLICY_STATE[key] = {
            "last_payload": payload,
            "last_fetched_at": datetime.now(timezone.utc),
            "last_user_text": None,
            "turn_idx": 1,
        }


async def _invoke(tool, *, sid: str, owner: str | None) -> Any:
    """Invoke the tool the way LangGraph's ToolNode does — zero args, owner rides on config."""
    configurable: dict[str, Any] = {"thread_id": sid}
    if owner is not None:
        configurable["agentic_owner_id"] = owner
        configurable["agentic_conn"] = mock_key(owner)
    return await tool.ainvoke({}, config={"configurable": configurable})


# ─── no GET regardless of owner (sanity) ─────────────────────────────


async def test_tool_never_calls_get_context_even_with_retrieval_wired() -> None:
    """Baseline for the whole file: the cache-only tool must not touch the
    retrieval client, so any isolation story below is isolation of CACHE READS,
    not of GET /context calls."""
    client = AsyncMock()
    client.get_context = AsyncMock(return_value={"userContext": [{"entry": "x"}]})
    adapter = _make_adapter()
    use_mock_connection(adapter, client, auth=as_owner("alice@o.com"))

    _seed_cache(
        adapter, owner="alice@o.com", sid="ses-shared",
        payload={"userContext": [{"entry": "alice"}]},
    )
    result = await _invoke(
        adapter.make_context_retrieval_tool(), sid="ses-shared", owner="alice@o.com"
    )

    client.get_context.assert_not_awaited()
    assert result == {"userContext": [{"entry": "alice"}]}


# ─── config owner wins over stale map (the main hazard) ──────────────


async def test_config_owner_overrides_stale_session_owner_map() -> None:
    """The owner threaded through the invocation config wins over the
    process-shared ``_session_owner`` map — even when the map holds a
    *different* owner for the same session (the cross-tenant hazard)."""
    adapter = _make_adapter()
    # Simulate another turn/instance having stamped a DIFFERENT owner for this
    # very session into the shared map.
    adapter._session_owner["ses-shared"] = _SessionOwner(
        "victim@o.com", "", mock_key("victim@o.com")
    )

    # Seed separate cache entries under each owner so a wrong-owner cache
    # lookup would surface the *other* tenant's payload.
    _seed_cache(
        adapter, owner="victim@o.com", sid="ses-shared",
        payload={"userContext": [{"entry": "victim-secret"}]},
    )
    _seed_cache(
        adapter, owner="caller@o.com", sid="ses-shared",
        payload={"userContext": [{"entry": "caller-fact"}]},
    )

    result = await _invoke(
        adapter.make_context_retrieval_tool(), sid="ses-shared", owner="caller@o.com"
    )

    assert result == {"userContext": [{"entry": "caller-fact"}]}
    # And crucially — the victim payload MUST NOT leak.
    assert "victim-secret" not in str(result)


# ─── interleaved reads stay isolated ─────────────────────────────────


async def test_concurrent_same_session_different_owner_reads_isolated() -> None:
    """Two interleaved reads on the same session but different owners each hit
    their own cache entry. A single-slot map would let one clobber the other."""
    adapter = _make_adapter()
    _seed_cache(
        adapter, owner="alice@o.com", sid="ses-shared",
        payload={"userContext": [{"entry": "alice-fact"}]},
    )
    _seed_cache(
        adapter, owner="bob@o.com", sid="ses-shared",
        payload={"userContext": [{"entry": "bob-fact"}]},
    )
    tool = adapter.make_context_retrieval_tool()

    async def _read(owner: str) -> dict[str, Any]:
        # Yield control so the two coroutines genuinely interleave — this is
        # exactly the window in which a shared single-slot map gets clobbered.
        await asyncio.sleep(0)
        return await _invoke(tool, sid="ses-shared", owner=owner)

    r_alice, r_bob = await asyncio.gather(_read("alice@o.com"), _read("bob@o.com"))

    assert r_alice == {"userContext": [{"entry": "alice-fact"}]}
    assert r_bob == {"userContext": [{"entry": "bob-fact"}]}


# ─── no owner on the config → nothing ────────────────────────────────


async def test_no_config_owner_serves_nothing_even_with_session_owner_map() -> None:
    """With no owner on the config (direct/non-graph invocation) the tool no
    longer falls back to the ``_session_owner`` map — it returns empty."""
    adapter = _make_adapter()
    adapter._session_owner["ses-1"] = _SessionOwner("alice@o.com", "", mock_key("alice@o.com"))
    _seed_cache(
        adapter, owner="alice@o.com", sid="ses-1",
        payload={"userContext": [{"entry": "alice-fact"}]},
    )

    result = await _invoke(adapter.make_context_retrieval_tool(), sid="ses-1", owner=None)

    assert result == {"userContext": []}


# ─── the cache is tenant-scoped ──────────────────────────────────────


async def test_same_owner_and_session_on_two_tenants_read_their_own_cache() -> None:
    """Two orgs (Beacon base URLs) can both have an owner ``alice@o.com`` and a
    session ``ses-1``: the process-shared cache key carries the tenant, so each
    connection's recall reads only its own org's payload."""
    from agentic_context._connections import Connection, _Slot

    adapter = LangGraphAdapter(graph=_build_graph(), agent_id="bot", dataspace="default")
    adapter._aenter_called = True
    keys = {}
    for tenant in ("https://org-a.example.com", "https://org-b.example.com"):
        ingest = AsyncMock()
        ingest.base_url = tenant
        key = keys[tenant] = f"user-{tenant}"
        auth = ctx_auth("alice@o.com")
        adapter._conns.users._register(
            _Slot(auth, key, Connection(ingest, AsyncMock(), "individual", key))
        )
        _seed_cache(adapter, owner="alice@o.com", sid="ses-1", tenant=tenant,
                    payload={"userContext": [{"entry": f"fact@{tenant}"}]})
    tool = adapter.make_context_retrieval_tool()

    for tenant, key in keys.items():
        result = await tool.ainvoke({}, config={"configurable": {
            "thread_id": "ses-1", "agentic_owner_id": "alice@o.com", "agentic_conn": key,
        }})
        assert result == {"userContext": [{"entry": f"fact@{tenant}"}]}
    assert len(type(adapter)._SHARED_POLICY_STATE) == 2
