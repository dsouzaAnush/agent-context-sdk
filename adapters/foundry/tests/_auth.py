# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Per-call auths with a faked token exchange (no network) for the tests."""
from __future__ import annotations

import asyncio
from typing import Any

from agentic_context import ApiKeyAuth, ContextAuth
from agentic_context.auth import UserContextAuth

FAKE_BASE_URL = "https://beacon.test"


def _fake_exchange(auth: Any, owner: str, *, user: bool = False, token: str | None = None,
                   base_url: str = FAKE_BASE_URL) -> Any:
    """Fake ``auth``'s exchange: token ``tok-<owner>`` unless given, so each
    owner's Beacon calls carry a distinct Authorization header."""
    token = token if token is not None else f"tok-{owner}"
    auth.exchanges = 0

    def fetch() -> tuple[str, str]:
        if user:
            auth._user_id = owner
        auth.exchanges += 1
        return token, base_url

    async def afetch() -> tuple[str, str]:
        await asyncio.sleep(0)
        return fetch()

    auth.get_token = fetch
    auth.aget_token = afetch
    return auth


def ctx_auth(xid: str = "user@x.com", *, aid: str = "bot", **kw: Any) -> ContextAuth:
    """One end user's ContextAuth (owner = ``xid``) with a faked exchange."""
    auth = ContextAuth(
        private_key="-----BEGIN PRIVATE KEY-----\nMIIfake\n-----END PRIVATE KEY-----",
        consumer_key="3MVG.test", subject="svc@org.com", login_url="login.salesforce.com",
        aid=aid, xid=xid,
    )
    return _fake_exchange(auth, xid, **kw)


def signed_in(user_id: str, *, aid: str = "bot", **kw: Any) -> UserContextAuth:
    """A signed-in user's UserContextAuth (owner = ``user_id``) with a faked exchange."""
    auth = UserContextAuth(
        refresh_token="rt", consumer_key="ck", login_url="login.salesforce.com", aid=aid,
    )
    return _fake_exchange(auth, user_id, user=True, **kw)


def api_key_auth(xid: str = "user@x.com", *, aid: str = "bot", **kw: Any) -> ApiKeyAuth:
    """One end user's ApiKeyAuth (owner = ``xid``) with a faked exchange."""
    auth = ApiKeyAuth("ak-test", secret_server_url="https://secrets.salesforce.com", aid=aid, xid=xid)
    return _fake_exchange(auth, xid, **kw)


async def conn_of(adapter: Any, auth: Any) -> Any:
    """``auth``'s connection on ``adapter`` (opened on first use)."""
    return await adapter._connection_for_call(auth)


async def rc(adapter: Any, auth: Any) -> Any:
    """``auth``'s retrieval client on ``adapter``."""
    return (await conn_of(adapter, auth)).retrieval
