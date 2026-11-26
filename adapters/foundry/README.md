# agentic-context-foundry

Microsoft Foundry adapter for the [agent-context-sdk](https://github.com/salesforce-misc/agent-context-sdk) SDK.

This adapter reads Foundry agent turns and emits them as Records for ingestion into the Context Service, and retrieves context for the agent with GET /context.

NOTE: Foundry (`agent_framework`) is not bundled. If Foundry is missing, constructing `FoundryAdapter` warns and names the install needed.


The adapter holds no credentials. One adapter serves every end user; each
call passes that user's auth as `auth=`:

```python
from agentic_context import ContextAuth
from agentic_context_foundry import FoundryAdapter

adapter = FoundryAdapter(agent_id="support-agent")

# One auth per end user, reused for all of that user's conversations.
# aid and xid are required; the owner is xid.
auth = ContextAuth(
    private_key=open("server.key").read(),
    consumer_key="3MVG...",
    subject="you@example.com",
    login_url="login.salesforce.com",
    aid="support-agent",
    xid="customer@corp.com",
)

records = await adapter.run(agent, messages, session=session, auth=auth)
await adapter.release(auth)   # when this user is done
await adapter.close()         # at app shutdown
```

`auth=` can be a `ContextAuth(..., aid=, xid=)` (owner = `xid`), an
`ApiKeyAuth(api_key, aid=, xid=)`, or a signed-in user's `UserContextAuth`
(`aid=` required; owner = the user, and an `owner_id=` passed too must match).
`run`, `stream`, `default_tools`, `get_context`, … take it; a call with no
auth (and no session bound with `bind_auth`) raises `ValueError`.

The context provider holds no user, so one agent built at startup serves
everyone. `run`/`stream` with `auth=` bind the session to that auth; before a
direct `agent.run()`, bind it yourself:

```python
agent = Agent(FoundryChatClient(), context_providers=[adapter.context_provider()])
await adapter.bind_auth(session.session_id, auth)   # before each user's turn
await agent.run(messages, session=session)
```

Rules:

- **Reuse one auth object per end user.** Connections are keyed by the auth
  object. ContextAuths sharing the same service-account credentials share the
  JWT login; the CDP exchange is per `xid`.
- **One session serves one owner.** Binding another owner's auth to a known
  session raises `ValueError`; the same owner with a new auth (re-sign-in)
  replaces the old binding.
- **The app owns the lifecycle.** `end_session(session_id)` is local cleanup
  for a finished conversation (drops its binding, leaves the auth open).
  `release(auth)` is final for that auth object — it drops the sessions bound
  to it, and a user who signs in again passes a new auth. `close()` releases
  everyone.
- The context-pack catalog is per agent, shared by all users.
