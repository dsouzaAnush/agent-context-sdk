# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Per-call auths with a faked token exchange (no network) for the tests."""
from __future__ import annotations

import asyncio

from agentic_context import ContextAuth
from agentic_context.auth import UserContextAuth

FAKE_TOKEN = "test-key"
FAKE_BASE_URL = "https://beacon.test"


def _fake_exchange(auth, owner: str, *, user: bool = False, token: str = FAKE_TOKEN):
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


def ctx_auth(xid: str = "user-001", *, aid: str = "agent-test") -> ContextAuth:
    """One end user's ContextAuth (owner = ``xid``, token ``tok-<xid>``) with a faked exchange."""
    auth = ContextAuth(
        private_key="-----BEGIN PRIVATE KEY-----\nMIIfake\n-----END PRIVATE KEY-----",
        consumer_key="3MVG.test", subject="svc@org.com", login_url="login.salesforce.com",
        aid=aid, xid=xid,
    )
    return _fake_exchange(auth, xid, token=f"tok-{xid}")


def signed_in(user_id: str, *, aid: str = "agent-test") -> UserContextAuth:
    """A signed-in user's UserContextAuth (owner = ``user_id``) with a faked exchange."""
    auth = UserContextAuth(
        refresh_token="rt", consumer_key="ck", login_url="login.example.com", aid=aid,
    )
    return _fake_exchange(auth, user_id, user=True)
