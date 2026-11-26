# examples/

Six demos live here, each in its own folder with its own README. They're
layered — the first two isolate failures, the next two exercise real
agents, and the last two show two ways to use AgentContextClient (direct method
calls vs hooks). Walk them top-to-bottom when onboarding or debugging.

- [`non_sdk_basic_demo/`](non_sdk_basic_demo/README.md) — same two HTTP legs
  with pure `httpx`, no `agentic_context` import. If this works and
  `ace_basic_demo` doesn't, blame the SDK; if both fail, blame org/ECA/tenant.
- [`ace_basic_demo/`](ace_basic_demo/README.md) — SDK-backed lifecycle
  shakedown (`create`/`ingest`/`read`/`list`) with no LLM or gateway. Isolates
  "is it auth/transport?" vs "is it Claude/adapter?" when quickstart fails.
- [`quickstart_demo/`](quickstart_demo/README.md) — one-turn Claude Agent SDK
  integration; proves auth + Beacon + Claude gateway + adapter + context pack
  all work end-to-end. The right thing to put in front of a new customer.
- [`interactive_agent/`](interactive_agent/README.md) — multi-turn LangGraph
  REPL with `recall_customer_context` and a checkpointer. Validates
  agent-shape behavior and the streaming/per-turn ingest path, not just
  "one write succeeded".
- [`client_direct_demo/`](client_direct_demo/README.md) — `AgentContextClient` via
  direct method calls (LangGraph host in this demo).
- [`client_hooks_demo/`](client_hooks_demo/README.md) — `AgentContextClient` via
  hooks + MCP tools (Claude Agent SDK host in this demo).

The demos use the SDK's auth classes (shared helpers in `_demo_auth.py`)
to handle token issuance, so you never paste a bearer token:

- `agentic_context.UserContextAuth.login()` (default) — OAuth + PKCE
  loopback; the signed-in user's `005…` is the owner.
- `agentic_context.ContextAuth(..., aid=, xid=)` — service-account JWT
  bearer two-leg exchange for one end user: `aid` is `BEACON_AGENT_ID`,
  `xid` is the owner id and becomes the owner. Used by
  `interactive_agent --auth ent` (`--owner-id` or `BEACON_OWNER_ID`) and by
  the `client_*` demos only when `--owner-id` is passed.

Adapters take no credentials: the auth goes on every call (`auth=`), the
app calls `release(auth)` when that user is done and `close()` at shutdown.

## Setup — do this once

You need Python 3.10+ (the setup script prefers 3.11). From the repo root,
run the shared setup script. It creates `.venv`, installs the SDK in
editable mode plus every demo's deps (LangGraph/Anthropic,
`claude-agent-sdk`, `anyio`, `httpx`) with pip, and creates
`examples/ace_agent.env` from the template if it's missing. Safe to re-run.

```bash
./examples/setup.sh
source .venv/bin/activate
python examples/<demo>/<demo>.py
```

Every command below assumes `.venv` is activated.

## Shared param file

Both demos read from the same file: **`examples/ace_agent.env`**. Copy
the template once, fill in your values, then run either demo:

```bash
cp examples/ace_agent.env.example examples/ace_agent.env
# then edit examples/ace_agent.env in any text editor
```

The file is gitignored (via `*.env` + `!*.env.example` rules) so your
secrets never get committed. Variables already set in the shell win
over the file, so you can override one value ad-hoc without editing:

```bash
BEACON_AGENT_ID=OtherAgent python examples/ace_basic_demo/ace_basic_demo.py list
```

### What's in the file

| Var | Who reads it |
|---|---|
| `SF_PRIVATE_KEY_PATH`, `SF_SUBJECT` | service-account `ContextAuth` flow only |
| `SF_CONSUMER_KEY`, `SF_LOGIN_URL` | all — needed for either auth flow |
| `BEACON_AGENT_ID` | all — Beacon-registered agent id (the auth's `aid`) |
| `BEACON_OWNER_ID` | service-account flow — the end user (`ContextAuth` `xid`, the owner); with `UserContextAuth` the owner is the signed-in user |
| `ANTHROPIC_BASE_URL`, `ANTHROPIC_CUSTOM_HEADERS`, `ANTHROPIC_MODEL` | `interactive_agent/` only (LLM gateway) |

See `ace_agent.env.example` for inline descriptions and format rules
(KEY=value, `export` prefix tolerated, quotes stripped).

### Point at a different file

```bash
python examples/ace_basic_demo/ace_basic_demo.py --env-file ~/configs/beacon.env list
python examples/interactive_agent/interactive_agent.py --env-file ~/configs/beacon.env
```

## Ownership gotcha (shared)

Always set `BEACON_OWNER_ID`. Beacon accepts a create without
`conversationOwnerId` and returns 200, but list filters by `owner_id` —
a conversation ingested with no owner becomes unfetchable.
