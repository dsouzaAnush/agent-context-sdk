# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Per-call auths with a faked token exchange (no network) for the tests.

The fake exchange returns ``(f"tok-{owner}", BASE_URL)`` — each owner its own
bearer token — so the respx Beacon routes in ``conftest`` match and a test can
tell users' requests apart by their ``Authorization`` header.
"""
from __future__ import annotations

import asyncio

from agentic_context import ContextAuth
from agentic_context.auth import UserContextAuth

FAKE_BASE_URL = "https://beacon.example.com"


def _fake_exchange(auth, owner: str, *, user: bool = False, token: str):
    auth.exchanges = 0

    def fetch() -> tuple[str, str]:
        if user:
            auth._user_id = owner
        auth.exchanges += 1
        return token, FAKE_BASE_URL

    async def afetch() -> tuple[str, str]:
        await asyncio.sleep(0)
        return fetch()

    auth.get_token = fetch
    auth.aget_token = afetch
    return auth


def ctx_auth(xid: str = "user-1", *, aid: str = "bot", token: str | None = None) -> ContextAuth:
    """One end user's ContextAuth (owner = ``xid``, token ``tok-<xid>``) with a faked exchange."""
    auth = ContextAuth(
        private_key="-----BEGIN PRIVATE KEY-----\nMIIfake\n-----END PRIVATE KEY-----",
        consumer_key="3MVG.test", subject="svc@org.com", login_url="login.salesforce.com",
        aid=aid, xid=xid,
    )
    return _fake_exchange(auth, xid, token=token or f"tok-{xid}")


def signed_in(user_id: str, *, aid: str = "bot", token: str | None = None) -> UserContextAuth:
    """A signed-in user's UserContextAuth (owner = ``user_id``) with a faked exchange."""
    auth = UserContextAuth(
        refresh_token="rt", consumer_key="ck", login_url="login.example.com", aid=aid,
    )
    return _fake_exchange(auth, user_id, user=True, token=token or f"tok-{user_id}")


# The default test owner's auth; ``as_owner(xid)`` gives one auth per owner per test.
AUTH = ctx_auth("user-1")
_BY_OWNER: dict[str, ContextAuth] = {}


def as_owner(xid: str) -> ContextAuth:
    """The (cached, per test) ContextAuth whose owner is ``xid``."""
    if xid == "user-1":
        return AUTH
    auth = _BY_OWNER.get(xid)
    if auth is None:
        auth = _BY_OWNER[xid] = ctx_auth(xid)
    return auth


def reset_owners() -> None:
    """Forget the per-test auths and reset ``AUTH``'s exchange count."""
    _BY_OWNER.clear()
    AUTH.exchanges = 0
