# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Shared test helpers: wire an adapter to mock clients / a mock manager."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from agentic_context._connections import Connection, _Slot
from agentic_context.auth import _clear_shared_caches

from ._auth import ctx_auth

MOCK_OWNER = "user@test.com"


@pytest.fixture(autouse=True)
def _fresh_auth_caches() -> Iterator[None]:
    """Process-wide token / leg-1 caches never carry over between tests."""
    _clear_shared_caches()
    yield
    _clear_shared_caches()


class _AutoBound(dict):
    """``_session_keys`` that binds every session it's asked about to one auth.

    Stands in for a ``bind_auth`` call before each test turn, so the
    record-plumbing tests can keep driving callbacks with any session id.
    """

    def __init__(self, adapter: Any, binding: tuple[str, str]) -> None:
        super().__init__()
        self._adapter = adapter
        self._binding = binding

    def get(self, key: Any, default: Any = None) -> Any:
        if key and key not in self:
            self[key] = self._binding
            # bind_auth also records the session's one owner.
            self._adapter._session_owners.setdefault(key, self._binding[1])
        return super().get(key, default)


def register_auth(adapter: Any, auth: Any, ingest: Any = None, retrieval: Any = None) -> Connection:
    """Open ``auth``'s connection on ``adapter`` over mock clients (no token
    exchange): ``bind_auth`` / ``auth=`` calls with ``auth`` then use it."""
    owner_type = adapter._conns.owner_type_override or auth.default_owner_type
    key = f"user-mock-{len(adapter._users._by_key)}"
    conn = Connection(ingest, retrieval, owner_type, key)
    adapter._users._register(_Slot(auth, key, conn=conn))
    return conn


def bind_sync(adapter: Any, session_id: str, auth: Any) -> None:
    """``bind_auth`` without awaiting, for an auth already :func:`register_auth`-ed."""
    slot = adapter._users._slot(auth)
    adapter._session_keys[session_id] = (slot.key, auth.xid)
    adapter._session_auths[session_id] = auth
    adapter._session_owners[session_id] = auth.xid


def use_mock_connection(
    adapter: Any,
    ingest: Any = None,
    retrieval: Any = None,
    *,
    owner: str = MOCK_OWNER,
    auth: Any = None,
) -> Connection:
    """Give ``adapter`` an open mock connection for ``auth`` (a ContextAuth
    with ``xid=owner`` by default; no token exchange) and bind every session
    to it, as if ``bind_auth(session_id, auth)`` ran before each turn."""
    auth = auth if auth is not None else ctx_auth(owner)
    conn = register_auth(adapter, auth, ingest, retrieval)
    adapter._session_keys = _AutoBound(adapter, (conn.key, owner))
    adapter._mock_auth = auth
    return conn


def use_mock_manager(adapter: Any, mgr: Any, *, retrieval: Any = None, owner: str = MOCK_OWNER) -> Any:
    """Every session of ``adapter`` resolves to ``mgr`` on a mock connection."""
    use_mock_connection(adapter, getattr(mgr, "_client", None), retrieval, owner=owner)
    adapter._new_manager = lambda session_id, owner, conn: mgr
    return mgr


@contextmanager
def in_turn(session_id: str) -> Iterator[None]:
    """Run the block as ``session_id``'s turn (what ``wrap_before_model`` sets)."""
    from agentic_context_adk.adapter import _current_session_id

    token = _current_session_id.set(session_id)
    try:
        yield
    finally:
        _current_session_id.reset(token)
