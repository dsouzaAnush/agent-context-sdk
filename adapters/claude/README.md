# agentic-context-claude

Claude Agent SDK adapter for agent-context-sdk.

## Usage

The adapter holds no credentials. One adapter serves every end user; each
Beacon call passes that user's auth as `auth=`.

```python
from agentic_context import ContextAuth
from agentic_context_claude import ClaudeAdapter

adapter = ClaudeAdapter(agent_id="support-agent")

# One auth per end user, reused for all of that user's conversations.
# aid and xid are required; the owner is xid. ContextAuths sharing the same
# service-account credentials share the JWT login; the CDP exchange is per xid.
auth = ContextAuth(
    private_key=open("server.key").read(),   # PEM RSA private key
    consumer_key="3MVG...",                   # Connected App consumer key
    subject="you@example.com",                # Salesforce username for JWT bearer
    login_url="login.salesforce.com",         # login host (no scheme)
    aid="support-agent",                      # registered agent id
    xid="customer@corp.com",                  # end user (the owner)
)

options = adapter.apply_to(options, session_id, auth=auth)  # hooks + tools + prompt
# ...run the Claude agent with `options`...

await adapter.release(auth)   # when this user is done (final for that auth object)
await adapter.close()         # at app shutdown
```

`auth=` can be a `ContextAuth(..., aid=, xid=)`, an `ApiKeyAuth(api_key,
aid=, xid=)` or a signed-in user's `UserContextAuth` (`aid=` required; owner =
the user, and an `owner_id=` passed too must match). Every Beacon call takes
it — `hooks`, `apply_to`, `push`, `ingest`, `get_context`, `get_session`, the
tool factories, … — and a call without it raises `ValueError`
(`get_context_pack_instruction()` alone falls back to the bundled text).

Rules:

- **Reuse one auth object per end user.** Connections are keyed by the auth
  object; a new object per request means a new token exchange each time.
- **One session serves one owner.** Another owner on a known `session_id`
  raises `ValueError`; the same owner with a new auth (re-sign-in) is fine.
- **The app owns the lifecycle.** `release(auth)` is final — later calls with
  that object raise. `end_session(session_id)` is local cleanup for a finished
  conversation and leaves the auth open. `close()` releases everyone.
- With `session_id=None`, a call uses the caller's most recently written
  session (never another owner's).

See `docs/Design.md` §3 for the full design specification.
