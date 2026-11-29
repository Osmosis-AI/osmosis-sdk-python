# Rollout SDK

> The library API you implement against. Anchored to [../osmosis_ai/rollout/__init__.py](../osmosis_ai/rollout/__init__.py). For how rollouts run end to end see [architecture.md](./architecture.md); for usage and the `osmosis rollout` CLI see [docs.osmosis.ai](https://docs.osmosis.ai/cli/rollout/overview).

A rollout has two halves you provide: an `AgentWorkflow` (the agent loop) and a `Grader` (turns the trajectory into rewards). The framework-neutral core runs them behind an execution backend; install the `server` extra when you also need the FastAPI server.

## Public surface

`osmosis_ai.rollout` exports framework-neutral core only. Server, Harbor, and framework integrations have explicit import paths and installation extras.

| Symbol | Source | Purpose |
|--------|--------|---------|
| `AgentWorkflow` | [agent_workflow.py](../osmosis_ai/rollout/agent_workflow.py) | ABC you subclass; implement `async run(ctx)` |
| `Grader` | [grader.py](../osmosis_ai/rollout/grader.py) | ABC you subclass; implement `async grade(ctx)` |
| `AgentWorkflowContext`, `GraderContext`, `RolloutContext`, `SampleSource`, `get_rollout_context` | [context.py](../osmosis_ai/rollout/context.py) | Execution contexts and sample-source contract |
| `AgentWorkflowConfig`, `GraderConfig`, `ConcurrencyConfig` | [types/config.py](../osmosis_ai/rollout/types/config.py) | Pydantic config models |
| `AgentWorkflowOutput` | [types/output.py](../osmosis_ai/rollout/types/output.py) | Single-sample workflow return model |
| `RolloutSample`, `RolloutStatus`, `RolloutErrorCategory` | [types/sample.py](../osmosis_ai/rollout/types/sample.py) | Sample + status types |
| `ExecutionBackend`, `LocalBackend` | [backend/](../osmosis_ai/rollout/backend/) | Execution backends |
| `RolloutClient` | [client/](../osmosis_ai/rollout/client/) | Admission and long-poll result client |

Optional features use these canonical modules:

| Extra | Import | Purpose |
|-------|--------|---------|
| `server` | `from osmosis_ai.rollout.server import create_rollout_server` | Generic FastAPI rollout server |
| `harbor` | `from osmosis_ai.rollout.backend.harbor import HarborBackend, TaskMode` | Harbor execution backend |
| `strands` | `from osmosis_ai.rollout.integrations.agents.strands import OsmosisStrandsAgent, OsmosisRolloutModel` | Strands integration |
| `openai-agents` | `from osmosis_ai.rollout.integrations.agents.openai_agents import OsmosisAgent` | OpenAI Agents integration |
| `eval` | `from osmosis_ai.eval.local import LlmBridgeListener` | Localhost in-process LiteLLM bridge. Install with `pip install "osmosis-ai[eval]"` (includes `[server]` and LiteLLM). `RolloutClient` ships in the base install. |

The `Messages` return type is available from `osmosis_ai.rollout.types`.

The `harbor` extra installs Harbor with its Daytona environment dependencies. It is a host-side extra: it also carries `uv` and the other dependencies [../osmosis_ai/packaging.py](../osmosis_ai/packaging.py) needs to build the bundle wheel. Inside the task container only the framework-neutral core runs, so a bundle never installs the `harbor` extra — which is why the in-container runner and ATIF persistence must work on a bare install.

## AgentWorkflow

```python
class AgentWorkflow[TConfig: AgentWorkflowConfig](ABC):
    def __init__(self, config: TConfig | None = None): ...
    @abstractmethod
    async def run(
        self, ctx: AgentWorkflowContext[TConfig]
    ) -> AgentWorkflowOutput | Messages | None: ...
```

[../osmosis_ai/rollout/agent_workflow.py](../osmosis_ai/rollout/agent_workflow.py)

- `run` is **async** — the backend awaits it.
- `ctx.prompt` is the initial message list; `ctx.config` is your typed config.
- The return value is the primary trajectory source. Return an `AgentWorkflowOutput` (importable from `osmosis_ai.rollout`) with the rollout's single message history in `messages` and optional finite numeric `metrics`; unknown top-level fields and non-finite metric values are rejected. A bare message list is wrapped as `messages`. The `info` field is reserved and is not currently passed to graders.
- Return `None` to fall back to the sample collected on the active `RolloutContext` (see [Samples](#samples)); the integrations register sources for you.

## Grader

```python
class Grader(ABC):
    def __init__(self, config: GraderConfig | None = None): ...
    @abstractmethod
    async def grade(self, ctx: GraderContext) -> Any: ...
```

[../osmosis_ai/rollout/grader.py](../osmosis_ai/rollout/grader.py)

- `ctx.sample` is the single `RolloutSample` produced by the workflow; it is `None` when an explicit output contains no sample or when a `None` return has no registered ambient source.
- Attach its scalar reward with `ctx.set_reward(reward)`; this raises `ValueError` when `ctx.sample` is `None` ([context.py](../osmosis_ai/rollout/context.py)).
- The reward must be a finite number. `NaN`, infinity, and non-numeric values raise `pydantic.ValidationError`, because a result containing one cannot be encoded as JSON. Leaving it unset (`None`) still means "not graded".
- `ctx.label` carries the dataset row's label (the ground-truth string).
- `ctx.metadata` is the read-only input-side dataset row metadata.

## Contexts

[../osmosis_ai/rollout/context.py](../osmosis_ai/rollout/context.py)

- `AgentWorkflowContext` — `prompt: list[dict]`, `config`. `HarborBackend` runs the workflow *inside* the task container, so it receives the same context and reaches the environment with ordinary process calls.
- `GraderContext` — `label`, singular `sample`, and input-side `metadata`, plus `set_reward()` for grading output.
- `RolloutContext` — ambient per-rollout context (chat completions URL, API key, rollout id). It is a context manager; the server enters it around execution. Local backends pass connection info directly; container runners read it from `OSMOSIS_CHAT_COMPLETIONS_URL` / `OSMOSIS_API_KEY` / `OSMOSIS_ROLLOUT_ID`. Fetch the current one with `get_rollout_context()`.

### Samples

A workflow may return one sample directly as `AgentWorkflowOutput` or a bare message list. When it returns `None`, a `SampleSource` registered on the **ambient** `RolloutContext` (fetched with `get_rollout_context()`, not the `ctx` passed to `run`) is called lazily at collection time:

```python
from osmosis_ai.rollout import get_rollout_context

rollout_ctx = get_rollout_context()  # the active RolloutContext
if rollout_ctx is None:
    raise RuntimeError("no active rollout context")
rollout_ctx.set_sample_source(source)  # exactly one source per rollout
sample = await rollout_ctx.get_sample()  # async -> RolloutSample | None
```

`OsmosisStrandsAgent` and `OsmosisMemorySession` register a source automatically, so most workflows never call `set_sample_source` directly.

`RolloutSample` ([types/sample.py](../osmosis_ai/rollout/types/sample.py)) fields: `messages`, `trajectory_messages`, `label`, `reward`, `remove_sample`, `metrics`, `extra_fields`.

## Artifacts

[../osmosis_ai/rollout/utils/file_artifacts.py](../osmosis_ai/rollout/utils/file_artifacts.py)

Artifacts are files produced by a rollout — logs, traces, generated outputs, screenshots, or other large/binary data that does not belong in the sample.

There is one rule: write files under `ctx.artifacts_dir` (available on both `AgentWorkflowContext` and `GraderContext`). It is `Path | None`, so check `if ctx.artifacts_dir:` before using it. In Harbor-backed rollouts it is the sandbox's `/logs/artifacts/`; `LocalBackend` provides an isolated per-rollout directory. If a file is produced elsewhere, copy it in once you've confirmed the dir exists (`if ctx.artifacts_dir: shutil.copy2(path, ctx.artifacts_dir / "name")`).

```python
import asyncio
import json


async def grade(self, ctx: GraderContext) -> Any:
    if ctx.artifacts_dir:
        trace = ctx.artifacts_dir / "trace.json"
        await asyncio.to_thread(
            trace.write_text, json.dumps({"score_reason": "matched rubric"})
        )
    ctx.set_reward(1.0)
```

Write artifacts off the event loop, as above. In managed runs the directory can be backed by remote storage, so closing a file may wait for its upload; a synchronous write in `run` or `grade` then blocks every rollout on the server and delays result polling.

After each rollout the artifacts land on the host under `~/.osmosis/<rollout_id>/artifacts/`. `LocalBackend` writes your files at that root. Harbor mirrors its collected-trial layout, so the `/logs/artifacts/` convention dir lands at `.../artifacts/logs/artifacts/<file>`, next to any paths you declare in the task's `artifacts` config.

The backend's directory setup and collection is best-effort and never affects rewards or rollout status. Writes you make in `run` or `grade` run as normal code. An unguarded write that raises will fail that workflow or grader, so always check `if ctx.artifacts_dir:` before writing to it.

## Trajectory saving

[../osmosis_ai/rollout/trajectory/](../osmosis_ai/rollout/trajectory/)

The server saves every finished rollout as an SDK-owned implementation of the ATIF trajectory schema. Saving is a server-level concern — it observes the `ExecutionResult` at the backend boundary and works identically with any backend. The generic server does not import or depend on Harbor. Saving is always on and needs no configuration: documents are written to the same platform-managed directory as file artifacts (`~/.osmosis/<rollout_id>/`), which the platform persists to durable storage.

Layout per rollout, keyed by `rollout_id` (callers that need position semantics — e.g. an eval run's row/run index — keep them in their own index and join on the rollout id, which is also echoed in `extra.osmosis`):

```
~/.osmosis/<rollout_id>/
├── trajectory.json          # the rollout's ATIF document
└── artifacts/...            # file artifacts (see above)
```

Each document carries a normalized transcript as ATIF steps (tool calls fold into agent-step observations) and namespaces platform context under `extra.osmosis`: `rollout_id`, `label`, `reward`, sample `metrics`/`extra_fields`, and the request's `metadata`/`extra_fields` (the natural channel for run identity such as an eval run id).

Non-finite values in a sample's `metrics`/`extra_fields` are **dropped** from the result rather than failing it: they cannot be encoded as JSON, and losing one telemetry value is preferable to losing the reward. This is deliberately the opposite of `AgentWorkflowOutput.metrics` above, which *rejects* them because workflow-authored output can be fixed. The server checks that the result sample can be serialized; if it cannot, it logs a warning and returns only the sample's reward, label, and removal flag. Failed or removed samples still expose no reward. The original sample is used for best-effort trajectory persistence before this wire conversion.

Built-in sample sources keep their framework-native `RolloutSample.messages` for graders and prepare a separate `trajectory_messages` copy through the framework converter used for OpenAI-compatible `/chat/completions` traffic. `trajectory_messages` is SDK-internal and crosses backend boundaries for persistence. This is not an exact wire replay because call-specific conversion arguments and separately supplied system instructions are not retained. Framework-native items omitted by the framework converter are outside the persisted transcript contract. Custom sample sources whose native history is already OpenAI chat-completions-shaped get the same behavior by default. A source with another native shape sets `RolloutSample.trajectory_messages` itself from `get_sample` (an explicit `None` marks conversion as unavailable and skips trajectory persistence for that sample). Like artifacts, conversion and saving are best-effort: failures are logged and never affect rewards or rollout status.

### Optional live file previews

Live previews are off by default, including on managed servers with a configured preview directory. To enable them, set `OSMOSIS_ROLLOUT_LIVE_PREVIEWS=1` on the rollout server and set `_OSMOSIS_ROLLOUT_PREVIEW_ROOT` to an absolute, dedicated directory outside canonical per-rollout directories, final artifact discovery, and Harbor trial directories. The server atomically replaces `<root>/<rollout_id>/preview.json` with an ATIF document, at most 900 KiB including metadata. Rollout IDs used by this optional export must match `[A-Za-z0-9][A-Za-z0-9._:-]{0,255}`. The server rejects symlinked roots and destinations.

Harbor preview destinations are resolved internally from the active rollout context. Subclasses do not accept or forward preview paths through `build_trial_config`, `build_agent_config`, or `harness_agent_config`; these hooks retain their ordinary configuration arguments. Prewarm remains install-only and does not enable previews.

The document identifies the admitted rollout in `session_id`, `trajectory_id`, and `extra.osmosis.rollout_id`. `extra.osmosis` also contains `preview: true`, a positive change-only `preview_version`, UTC ISO `updated_at`, `status`, `turn`, and `truncated`. Status comes from the server's existing progress and result registry (`running`, `grading`, `success`, `failure`, or `cancelled`); a finished execution without a canonical result is `unknown`. Missing files and stale timestamps never imply failure. There is no empty placeholder: status changes update only an existing transcript. Consumers own run authorization and attach trusted run identity; native source IDs and metadata are not authority.

Collectors sample approximately every three seconds. Built-in Strands and OpenAI Agents sources expose isolated recent message copies for both LocalBackend and bundled Harbor workflows. Custom `SampleSource` implementations can opt in with `async get_preview(max_messages) -> RolloutSample | None`; this must be a bounded, read-only snapshot and must not call `get_sample()` or mutate grading history. The default returns `None`. A custom preview has unknown step IDs and turn count, and a window of 100 or more messages is marked truncated. To keep a rollout out of live previews, set `get_rollout_context().preview_enabled = False` at the start of `run()`, before constructing the built-in agent or session (or calling `set_sample_source`) and before the first `await`; setting it later stops further snapshots but does not retract one already captured. Workflows that only return messages at completion have no live source. Bundles must contain an SDK version supporting this optional field and method; older bundles simply produce no preview and retain their final-result behavior.

Harbor wrappers cover Terminus-2's latest host trajectory, mini-swe-agent's sandbox trajectory file, and completed OpenCode turns. Mini versions that only write on exit cannot provide running previews. Remote reads use fixed source paths, an 8 MiB input cap, and a three-second budget. Private staging and bundled sandbox snapshots are outside trial logs, grader artifacts, and final archives. Agent completion seals and cancels sampling without awaiting a final remote read; malformed, oversized, or unavailable input retains the last valid preview. A final preview is still a partial diagnostic and does not replace canonical `trajectory.json`.

Exports retain at most 100 recent ATIF steps with bounded text. Steps are renumbered from one and retain confirmed source IDs in `step.extra.osmosis.original_step_id`; unknown source IDs and turn counts are `null`. Missing tool references are removed. Sources exceeding the 8 MiB raw budget are skipped before conversion, retaining the last valid preview. Request metadata, rewards, model configuration, arbitrary native metadata, and token arrays are excluded. Provider credentials, credential-bearing fields, authorization text, and URL credentials are sanitized. No preview data enters `RolloutSample`, graders, optimizer traffic, or the rollout HTTP protocol. The file consumer handles upload and lifecycle cleanup separately.

### Per-call metrics (model, tokens, cost, logprobs)

ATIF has first-class slots for LLM operational data (`Step.metrics`, `Step.model_name`, `final_metrics`), but agent frameworks may drop response metadata when they append to the conversation. The trajectory package retains two optional ways to provide it:

1. **Trajectory reports** — callers with externally collected metrics can construct the `TrajectoryReport`, `SampleReport`, and `LlmCallMetrics` models from [report.py](../osmosis_ai/rollout/trajectory/report.py). Pass a `TrajectoryReport` to `save_trajectory`, or a `SampleReport` directly to `convert_sample_to_trajectory`. Per-call metrics map onto agent steps in dispatch order only when the counts match exactly; unmatched data is preserved under `extra.osmosis` instead of being guessed. The long-poll protocol does not currently transport these reports.
2. **Inline message metadata** — custom workflows that manage their own message list can copy `response.usage` / `response.model` onto the assistant message using top-level `usage`/`model` keys or a compatible `extra.response` shape. Both chat-completions (`prompt_tokens`) and Responses API (`input_tokens`) field names are accepted, and `created_at`/`timestamp` fields become `Step.timestamp`. An explicit trajectory report overrides inline metadata when both are present.

## Configs

[../osmosis_ai/rollout/types/config.py](../osmosis_ai/rollout/types/config.py)

```python
class ConcurrencyConfig(BaseModel):
    max_concurrent: int | None = None  # ge=1; None = backend default / no limit


class AgentWorkflowConfig(BaseConfig):  # also GraderConfig
    name: str
    description: str | None = None
    concurrency: ConcurrencyConfig = ConcurrencyConfig()
```

- `BaseConfig` sets `extra="allow"` and `validate_assignment=True`, so you can add your own fields (model paths, tool flags) and read them off `self.config` in `run` / `grade`.
- `name` becomes the resolved agent name.
- `concurrency.max_concurrent` caps in-flight executions — raise/lower it to avoid saturating an MCP-based rollout server (see [troubleshooting.md](./troubleshooting.md)).

## Client

`RolloutClient` takes only server connection settings. The chat completions URL, `llm_api_key`, grading choice, metadata, and phase timeouts belong to each rollout request:

```python
import httpx

from osmosis_ai.rollout.client import RolloutClient
from osmosis_ai.rollout.types import RolloutStatus

async with httpx.AsyncClient() as http_client:
    client = RolloutClient(url="http://127.0.0.1:8000", http_client=http_client)
    result = await client.run_rollout(
        initial_messages=[{"role": "user", "content": "Solve this task"}],
        chat_completions_url="http://127.0.0.1:9000/v1",
        rollout_id="run-123",
        llm_api_key="chat-endpoint-key",
        grade=True,
    )
```

`run_rollout()` returns the terminal `RolloutResultResponse`. When the caller needs access immediately after admission, `run_rollout_async()` returns an awaitable `RolloutHandle`:

```python
rollout = await client.run_rollout_async(
    initial_messages=[{"role": "user", "content": "Solve this task"}],
    chat_completions_url="http://127.0.0.1:9000/v1",
    rollout_id="run-124",
    grade=False,
)
phase = await rollout.wait_for_grading()
result = await rollout
```

`wait_for_running()` and `wait_for_grading()` return when that milestone is reached or passed, or when the rollout terminates. `wait_for_completion()` is equivalent to awaiting the handle. `rollout.status` exposes the latest status, and `rollout.latest_result` exposes the latest result response after the first poll.

The server creates the polling lease and chooses both the long-poll wait and lease timeout. The client carries the returned lease between result requests; callers do not supply a lease token or wait duration. Admission retries on HTTP 429. When set, `admission_timeout_sec` must be finite and bounds the entire admission operation, including HTTP requests and retry delays; it does not limit execution after admission. `cancel_rollout(rollout_id)` requests cancellation with a five-second wall-clock bound. Cancellation is idempotent for all backends, including LocalBackend; the result becomes terminal after execution cleanup finishes. To observe cleanup after cancellation, keep awaiting the handle while requesting cancellation separately. Result responses omit the persistence-only `trajectory_messages` field.

An admission deadline that expires during an HTTP request does not prove the server rejected the rollout. `RolloutAdmissionTimeoutError` reports that admission may have succeeded; the server requests cancellation of unobserved work when its polling lease expires. The client does not automatically cancel by ID: a lost duplicate-ID rejection could otherwise cancel another active rollout. Use a fresh rollout ID for each new attempt. A deadline reached while waiting to retry an explicit 429 reports only the admission timeout.

Each result GET retries `httpx.RemoteProtocolError`, `httpx.NetworkError`, `httpx.ConnectTimeout`, `httpx.ReadTimeout`, and HTTP 502, 503, and 504 responses (which a load balancer or gateway in front of the server returns when its connection to the server fails) using the same rollout ID, polling lease, and request timeout (the server's result wait plus 10 seconds). Retries wait 0.1, 0.5, 1, 2, 4, and then every 8 seconds; with the default 30-second wait and 120-second lease, that is at most 14 retries. A retry starts only when its backoff and full request timeout fit before the last confirmed lease deadline; the retry request also has that wall-clock bound, and reaching it raises the last failure. The deadline is measured from the start of the last successful admission or result request, since receiving a delayed response does not renew the lease. Failed requests and gateway error responses cannot extend it. Caller cancellation and deadlines can interrupt both requests and backoff. Other timeouts, other HTTP errors (including 500 and every 4xx), and invalid protocol responses are not retried; persistent gateway errors raise `RolloutProtocolError` with the last status code. This recovery does not replay admission or cancellation requests; admission's existing HTTP 429 retry behavior is unchanged.

## Server and backends

`LocalBackend.__init__` is keyword-only and takes `workflow` / `grader` (a class or a dotted import string), plus optional `workflow_config` / `grader_config` ([backend/local/backend.py](../osmosis_ai/rollout/backend/local/backend.py)):

```python
from osmosis_ai.rollout import LocalBackend
from osmosis_ai.rollout.server import create_rollout_server

backend = LocalBackend(
    workflow=MyWorkflow,
    workflow_config=MyConfig(name="my-rollout"),
    grader=MyGrader,
    grader_config=GraderConfig(name="my-grader"),
)
app = create_rollout_server(backend=backend)
```

- `create_rollout_server` ([server/app.py](../osmosis_ai/rollout/server/app.py)) is provided by the `server` extra. `POST /rollout` registers a result future, schedules execution, and returns the server-generated polling lease. `GET /rollout/{id}/result` sends that lease as `X-Osmosis-Rollout-Lease`, waits up to 30 seconds by default, and returns either the terminal result or the current state. Both carry `agent_started_at`, a UTC timestamp that is null until the rollout's agent starts. A backend that sets `reports_agent_start = True` records it with `RolloutContext.mark_agent_started` (the first call wins); for any other backend the server records it when `execute()` begins. Each result request renews the 120-second lease; expiry records a `lease_expired` failure and cancels the execution task. `GET /rollout/{id}/trajectory`, with the same lease, returns the trajectory document a finished rollout saved. It returns 204 when the rollout saved none or ended in a lease-expiry or crash failure, 409 before it finishes, and 404 once its result retention ends. Once retention ends and execution cleanup has finished, the server writes an empty `.osmosis-released` file in the rollout's directory (`~/.osmosis/<rollout_id>/`, not its `artifacts/`), if that directory exists, so the platform's uploader can delete the directory after uploading it; a new rollout with the same ID removes the file when it starts. `result_wait_timeout_sec`, `polling_lease_timeout_sec`, and `result_retention_sec` are server configuration only. Duplicate active or retained `rollout_id`s return 409; an expired rollout keeps its ID reserved until execution cleanup finishes, even if result retention has elapsed. On shutdown, the app gives active work 10 seconds to finish, then requests cancellation and allows up to 120 seconds for cleanup. It directly cancels any remaining tasks and waits at most another 10 seconds before calling `backend.shutdown()` and closing the caller's lifespan. The server has no Harbor dependency. See [graceful shutdown](rollout-lifecycle.md#graceful-shutdown) for Harbor cleanup and stdout reporting.
- `ExecutionBackend` ([backend/base.py](../osmosis_ai/rollout/backend/base.py)) is the ABC (a backend whose `execute()` records the agent start itself sets `reports_agent_start = True`; see `create_rollout_server` above); pick one:
  - `LocalBackend` ([backend/local/](../osmosis_ai/rollout/backend/local/)) — runs workflow + grader in-process. Re-exported from `osmosis_ai.rollout`. Used by the scaffold and eval. It records the agent start when a concurrency slot frees up, so a rollout still queued behind `max_concurrent` has not started.
  - `HarborBackend` ([backend/harbor/backend.py](../osmosis_ai/rollout/backend/harbor/backend.py)) — runs the agent inside a Harbor container. It is **not** re-exported from `osmosis_ai.rollout`; import it from its canonical module (`from osmosis_ai.rollout.backend.harbor import HarborBackend`), which requires the `harbor` extra.

### Harbor backend

[../osmosis_ai/rollout/backend/harbor/](../osmosis_ai/rollout/backend/harbor/)

`agent=` picks the track. A registered native agent name (`"terminus-2"`, `"mini-swe-agent"`, `"opencode"`, `"oracle"`) runs Harbor's own agent with the rollout endpoint injected; an `AgentWorkflow` class (or `"module:Class"` path) is packaged into a wheel and installed in the task container at trial start. `grader=None` always uses the task's own `tests/` as the reward source. A `Grader` class is installed as the verifier only when the task does not already contain `tests/test.sh`; an existing task verifier remains authoritative.

```python
from pathlib import Path

from osmosis_ai.rollout.backend.harbor import HarborBackend
from osmosis_ai.rollout.server import create_rollout_server

backend = HarborBackend(
    tasks_dir=Path("tasks"),
    agent=MyWorkflow,  # or a native agent name, such as "opencode"
    grader=MyGrader,  # used when the task has no tests/test.sh
)
app = create_rollout_server(backend=backend, lifespan=backend.prewarm_lifespan())
```

- The trial limit is how many trials the server runs at once. On the platform it is the run's number from `_OSMOSIS_ROLLOUT_CONCURRENCY` (at most 32), and an `orchestrator=TrialQueue(n_concurrent=N)` applies only when `N` is lower. Local runs use `N`, or 8 without a queue. `N` below 1 stops the server from starting. The server logs the limit and its source at startup and reports it as `concurrency.max_concurrent` in `/health`; eval callers send at most that many rollouts at once.
- Tasks come from `tasks_dir` (`task_mode="template"` or `"dataset"`), or per rollout via `metadata["harbor_task"]` — a local path, a registry package `"org/name[@ref]"`, or a git checkout (`metadata["git_url"]`, ideally with a pinned `metadata["git_commit_id"]`).
- In template mode, native agents receive plain-text `system`/`user` message contents joined in input order with blank lines in `instruction.md`. Dataset system prompts become part of the user task, not a replacement for the harness's own system prompt. This changes the effective task text from the previous JSON message-list representation. Prompts containing other roles, non-string content, or additional message fields retain that JSON representation to avoid dropping structured information; this fallback is not conversation replay or native multimodal input. Bundled workflows still receive the original structured messages through `ContainerInput`, and dataset mode preserves the task's authored instruction. The conversion lives in [Harbor task materialization](../osmosis_ai/rollout/backend/harbor/tasks.py).
- Reward precedence is deterministic: a task-provided `tests/test.sh` wins over `grader=`. To use the SDK grader, supply a task without that file; the backend never overwrites a benchmark's native verifier.
- `prewarm()` builds every task image and runs agent setup before the server accepts traffic; `prewarm_lifespan()` wraps it as an ASGI lifespan. In dataset mode, omitting `task_ids` discovers tasks under `tasks_dir`. `prewarm` accepts `"auto"` (default: skips prewarm for build-verified tasks with no runtime healthcheck, and runs healthcheck-only prewarm for verified tasks with a healthcheck), `"full"` (always runs full agent setup), `"healthcheck"` (runs container startup and healthcheck without agent setup), or `"off"`/`False` (skips prewarm). `HarborGatewayConfig.prewarm` configures the same mode for source gateways, and `_OSMOSIS_HARBOR_PREWARM` sets the default when `prewarm` is not passed explicitly. Prewarm logs per-trial/group `Prewarm progress <done>/<total>` and, when failures occur, a `Prewarm summary:` line, bounds concurrency when `_OSMOSIS_OPENSANDBOX_MAX_SANDBOXES` is set, filters to `_OSMOSIS_PREWARM_TASK_IDS` when supplied, and respects `verified_tasks=True` or `_OSMOSIS_HARBOR_TASKS_VERIFIED=1`. Systemic failures (all or a majority of tasks failing, or multiple tasks failing with auth/proxy/quota errors) abort startup; isolated task failures start in best-effort mode and fail only rollouts targeting the unavailable task. Native agent options, including `native_agent_kwargs={"version": "..."}`, also apply during prewarm.
- Native Mini-SWE writes `native_agent_kwargs["reasoning_effort"]` into its model configuration so effort alone does not switch the supplied Chat Completions endpoint to Responses. Other inline `config` or YAML `config_file` settings, including an explicit model class, are preserved; the top-level effort takes precedence. `config` and `config_file` remain mutually exclusive.
- Native OpenCode uses the supplied session endpoint through its OpenAI-compatible provider. Its API key stays in the agent environment. Auto-compaction and pruning are disabled to preserve the training token trajectory; other `native_agent_kwargs["opencode_config"]` settings, such as model context limits, are retained. An omitted `metadata["harbor_model"]` uses the backend's model; an explicit override must be a non-empty `"provider/model"` string. Empty strings, `null`, and other non-string values are rejected.
- `max_queue_depth` bounds admission (`has_capacity()`), and `cancel_rollouts()` cancels queued or running rollouts by id, prefix, or all.
- Built-in Daytona environments (`environment_config.type="daytona"` and `environment_config.import_path=None`) with `delete=True` default to auto-stop after 60 minutes of [Daytona-observed inactivity](https://www.daytona.io/docs/en/sandboxes/#what-resets-the-timer) and deletion immediately after stop. This provider-side backstop survives a crashed rollout server; normal teardown and agent/grader timeouts still apply. In the locked Harbor 0.23.0 Linux execution path, Harbor polls command status through the Daytona API every second, refreshing activity while the server drives the command. Processes running inside the sandbox alone do not refresh activity. Increase `environment_config.kwargs["auto_stop_interval_mins"]` for legitimate periods without Daytona interactions (for example, an intermediate multi-step trial waiting for a separate verifier), or set it to `0` to disable auto-stop. Other clients' activity can keep a sandbox alive after a server crash; this policy does not check server health. Explicit `auto_stop_interval_mins` and `auto_delete_interval_mins` values are preserved. No Daytona defaults are added for `delete=False` or custom `import_path` environments. Harbor 0.23.0 with the locked Daytona SDK forces immediate deletion for snapshot-backed sandboxes even when a nonzero deletion interval is requested, and rejects nonzero deletion intervals for GPU tasks; the SDK's default of `0` works with both paths.
- Built-in OpenSandbox environments (`environment_config.type="opensandbox"` and `environment_config.import_path=None`) default `protocol` to the scheme of the `domain` kwarg or `OPENSANDBOX_DOMAIN`, falling back to `https`. In managed runs, which set `_OSMOSIS_OPENSANDBOX_RUN_ID`, they also default `use_server_proxy=True`, because managed sandboxes are reachable only through the OpenSandbox server; selecting `EnvironmentType.OPENSANDBOX` is enough there. Self-hosted servers keep Harbor's `use_server_proxy=False` default. Managed runs set `_OSMOSIS_OPENSANDBOX_REQUEST_TIMEOUT_SEC` as their client `request_timeout_sec` default; a self-hosted run can set `OPENSANDBOX_REQUEST_TIMEOUT_SEC`. The value must be a positive whole number of seconds; anything else is ignored. Explicit kwargs are preserved.
- OpenSandbox runs tasks from a prebuilt `[environment] docker_image` and never builds `environment/Dockerfile`, so the SDK's Dockerfile pre-install (`patch_dockerfile_with_sdk`, on by default with a bundle) does not reach those images. Tasks without a Dockerfile are left unpatched, with a warning when `patch_dockerfile_with_sdk=True` is explicit. Each trial then installs the bundle and its dependencies into the image's system Python. To avoid that per-trial install, bake the SDK venv into the image: put a static `uv` binary at `/opt/osmosis/uv` (trials call it at that path, with no fallback), create `/opt/osmosis/venv` with Python 3.12, and install the bundle's requirements into it (the same steps `patch_dockerfile_with_sdk` appends to a Dockerfile); trials then install only the bundle wheel into that venv. Build the image for `linux/amd64` and pin it by digest in `docker_image`.
- Keep Harbor's `TrialQueue` at its default `RetryConfig(max_retries=0)`. The SDK treats Harbor's `END` event as the terminal rollout result, so queue-level attempt retries are not supported; resubmit with a new rollout id if client-level retry is required.
- Bundle wheels are content-addressed and retained under `platformdirs.user_cache_path("osmosis") / "bundles"` (by default `~/Library/Caches/osmosis/bundles` on macOS and `~/.cache/osmosis/bundles` on Linux; Windows and environment overrides follow `platformdirs`). The SDK does not prune them automatically; stop rollout servers before deleting that directory to reclaim space.

#### Harbor version compatibility

The `harbor` extra supports `>=0.20.0,<0.25`; applications select their own release or fork revision. The SDK owns the stable [`harbor-v1` source-image identity](rollout-lifecycle.md#source-image-values), so upgrading Harbor does not change existing image tags.

When moving an existing task or native agent configuration to Harbor 0.23:

- Remove unsupported native-agent kwargs; agents with options schemas now reject unknown keys and invalid types.
- Use portable, case-insensitively unique step names and repository-relative Git task paths that stay inside the repository.
- Write finite JSON numbers in native verifier `reward.json` files, such as `{"reward": 1}`, rather than quoted numbers. The SDK grader already writes numeric rewards.
- Allow Mini-SWE setup to install its managed Python 3.12 toolchain. A valid configuration alone does not verify downloads or sandbox network access.

Native evidence follows the installed Harbor's ATIF schema: Terminus in Harbor 0.23 writes v1.8. The SDK retains that native evidence separately and generates its canonical trajectory using its own v1.7 model; tools that consume raw native files must support their writer's schema.

On OpenSandbox, Pi writes its full native session files. Its auxiliary `pi.txt` transcript keeps the events used for trajectory reconstruction and token accounting, plus up to 8 MiB of other diagnostics. The foreground command returns the last 16 KiB of output for error reporting. Harbor downloads sandbox files to disk in chunks.

For OpenSandbox verifier diagnostics, the SDK retains up to 4 MiB from each end of `/logs/verifier/*.log`, `test-stdout.txt`, and `test-stderr.txt`. Larger logs include a marker with the number of omitted bytes and preserve UTF-8 character boundaries. Reward files, structured reports, declared artifacts, and the agent's native trajectories are downloaded in full.

#### Migrating from the pre-v0.3 Harbor backend

v0.3 removed the original Harbor backend and gave its name to the implementation that had been called `HarborBackendV2`. The old one mounted the SDK and your source tree into the task environment and ran the workflow through an installed-agent adapter; `HarborBackend` builds a wheel from your project instead, so task images stay pure task environments.

Note that `HarborBackend` still resolves — with a different constructor. Port a pre-v0.3 call site with this table:

| Pre-v0.3 | v0.3 |
|----------|------|
| `task_dir=` (one task) | `tasks_dir=` plus `task_mode=` (`"template"` or `"dataset"`) |
| `workflow=` | `agent=` — an `AgentWorkflow` **or** a native Harbor agent name |
| `user_code_dir=` | `code_dir=` (defaults to the agent's project dir) or a prebuilt `bundle=` |
| `grader=` or `custom_tests_dir=` (the two reward sources) | `grader=` for tasks without `tests/test.sh`; otherwise the task's native verifier wins. Use `grader=None` to always score with task tests; `custom_tests_dir=` is gone |
| `prebuild_local_image=`, `symlink_environment=` | dropped — image reuse is Harbor's, and `prewarm()` warms it |
| `HarborAgentWorkflowContext.environment` | gone: the workflow runs *inside* the container, so use ordinary process calls |

`workflow_config`, `grader_config`, `trials_dir`, `environment_config`, and `cleanup_successful_trials` carry over unchanged.

### Running a server

There is no `osmosis rollout serve` command. Scaffold a server with `osmosis rollout init <name>`, which writes `rollouts/<name>/main.py` wiring `LocalBackend` + `create_rollout_server` + `uvicorn` ([../osmosis_ai/templates/_scaffolds/rollout/main.py.tpl](../osmosis_ai/templates/_scaffolds/rollout/main.py.tpl)), then run `python rollouts/<name>/main.py` from the workspace root (it listens on `_OSMOSIS_ROLLOUT_PORT`, default 8000). The scaffold and the Harbor source gateway ([backend/harbor/source.py](../osmosis_ai/rollout/backend/harbor/source.py)) pass `timeout_keep_alive=2160` to `uvicorn.run`: the Osmosis platform load balancer keeps idle connections for 2100 seconds, and with uvicorn's 5-second default it can reuse a connection the server is closing, failing the request with HTTP 502. Keep a keep-alive above 2100 seconds if you start the server another way.

## Integrations

[../osmosis_ai/rollout/integrations/agents/](../osmosis_ai/rollout/integrations/agents/)

- **Strands** — with `pip install "osmosis-ai[strands]"`, import `OsmosisStrandsAgent` and `OsmosisRolloutModel` from `osmosis_ai.rollout.integrations.agents.strands`. `OsmosisStrandsAgent` is a drop-in for `strands.Agent`: it swaps in the rollout model from the active `RolloutContext` and auto-registers a sample source. Unlike plain Strands, which drops reasoning from Chat Completions history, the rollout model sends each earlier assistant turn's reasoning back as `reasoning_content`, and trajectories record it as the ATIF step's `reasoning_content`.
- **OpenAI Agents** — with `pip install "osmosis-ai[openai-agents]"`, import `OsmosisAgent` from the canonical integration module:

  ```python
  from osmosis_ai.rollout.integrations.agents.openai_agents import OsmosisAgent
  ```

## Minimal example

```python
from typing import Any
from osmosis_ai.rollout import (
    AgentWorkflow,
    AgentWorkflowConfig,
    AgentWorkflowContext,
    Grader,
    GraderConfig,
    GraderContext,
)
from osmosis_ai.rollout.integrations.agents.strands import (
    OsmosisRolloutModel,
    OsmosisStrandsAgent,
)


class MyConfig(AgentWorkflowConfig):
    pass


class MyWorkflow(AgentWorkflow[MyConfig]):
    async def run(self, ctx: AgentWorkflowContext[MyConfig]) -> Any:
        # OsmosisRolloutModel is a placeholder; at sample time it binds to the
        # active rollout model via RolloutContext (no model id needed here).
        agent = OsmosisStrandsAgent(name="solver", model=OsmosisRolloutModel())
        await agent.invoke_async(ctx.prompt[-1]["content"])


class MyGrader(Grader):
    async def grade(self, ctx: GraderContext) -> Any:
        if ctx.sample is None:
            raise ValueError("workflow did not produce a sample")
        reward = 1.0 if str(ctx.label) in str(ctx.sample.messages[-1]) else 0.0
        ctx.set_reward(reward)
```

For complete, runnable rollouts (local Strands, local OpenAI Agents, Harbor) see the [Osmosis-AI/workspace-template](https://github.com/Osmosis-AI/workspace-template) `rollouts/` directory.

## See also

- [architecture.md](./architecture.md) — protocol + execution model
- [troubleshooting.md](./troubleshooting.md) — timeouts, event-loop blocking, concurrency
