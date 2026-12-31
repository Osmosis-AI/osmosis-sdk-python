"""Harbor execution backend. Host-side only.

``agent=`` selects the track: a registered native agent name ("terminus-2",
"mini-swe-agent", "oracle") runs Harbor's own agent with the rollout endpoint
injected; an AgentWorkflow class (or "module:Class" path) is packaged into a
wheel and installed in the task container at trial start. ``grader=None`` uses
the task's own tests; a Grader class is installed as the verifier only when the
task does not already contain ``tests/test.sh``.

Tasks come from ``tasks_dir`` (template or dataset mode), or per rollout via
``metadata["harbor_task"]``: a local path, a registry package "org/name[@ref]",
or a git checkout (with ``metadata["git_url"]`` and, ideally, a pinned
``metadata["git_commit_id"]``). ``metadata["harbor_model"]`` overrides the
model per rollout.

Task images stay pure task environments either way.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shutil
import tempfile
import time
import traceback
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harbor.models.environment_type import EnvironmentType
from harbor.models.trajectories import Trajectory
from harbor.models.trial.config import (
    AgentConfig as HarborAgentConfig,
)
from harbor.models.trial.config import (
    EnvironmentConfig as HarborEnvironmentConfig,
)
from harbor.models.trial.config import (
    TaskConfig,
    TrialConfig,
    VerifierConfig,
)
from harbor.models.trial.result import TrialResult
from harbor.tasks.client import TaskClient
from harbor.trial.hooks import TrialEvent, TrialHookEvent
from harbor.trial.queue import TrialQueue

from osmosis_ai.packaging import (
    BundleInfo,
    build_bundle,
    inspect_bundle,
    project_dir_for,
)
from osmosis_ai.rollout.backend.base import ExecutionBackend
from osmosis_ai.rollout.backend.harbor.artifacts import (
    merge_grader_artifacts,
    relocate_trial_artifacts,
    retain_trial_logs,
)
from osmosis_ai.rollout.backend.harbor.diagnostics import (
    agent_phase_failure,
    diagnostic_payload,
    failure_phase,
    is_systemic_prewarm_error,
    prewarm_failure_phase,
    redact_secrets,
    trial_metrics,
    trial_timings,
)
from osmosis_ai.rollout.backend.harbor.environment import (
    apply_chat_endpoint_egress,
    apply_opensandbox_defaults,
    is_loopback_url,
    load_task_network_config,
    rewrite_url_for_docker,
    sandbox_reaches_host_loopback,
    uses_local_docker_runtime,
)
from osmosis_ai.rollout.backend.harbor.evidence import retain_trial_evidence
from osmosis_ai.rollout.backend.harbor.native_agents import (
    NativeAgentBinding,
    native_agent_config,
    native_binding,
    native_prewarm_agent_config,
)
from osmosis_ai.rollout.backend.harbor.tasks import (
    HarborTask,
    TaskMode,
    discover_dataset_task_ids,
    parse_task_ref,
    task_has_healthcheck,
)
from osmosis_ai.rollout.backend.harbor.trial import (
    TRIAL_NAME_PREFIX,
    PendingTrial,
    get_agent_metadata,
    log_trial_exception,
    parse_rollout_id,
)
from osmosis_ai.rollout.backend.harbor.trial_limit import (
    TrialLimit,
    resolve_trial_limit,
)
from osmosis_ai.rollout.container.files import (
    REMOVE_SAMPLE_REWARD_KEY,
    ContainerInput,
    ContainerResult,
)
from osmosis_ai.rollout.container.trajectories import messages_from_trajectory
from osmosis_ai.rollout.context import get_rollout_context
from osmosis_ai.rollout.types import (
    ExecutionOutcome,
    ExecutionRequest,
    ExecutionResult,
    RolloutErrorCategory,
    RolloutSample,
    RolloutStatus,
)
from osmosis_ai.rollout.utils.errors import categorize_error_type, categorize_exception
from osmosis_ai.rollout.utils.evidence import evidence_rollout_id
from osmosis_ai.rollout.utils.file_artifacts import default_artifact_root
from osmosis_ai.rollout.utils.imports import ensure_import_path, resolve_object
from osmosis_ai.rollout.utils.rewards import validate_sample_has_reward
from osmosis_ai.rollout.utils.ttl_cache import TtlCache

logger: logging.Logger = logging.getLogger(__name__)


async def _finish_archive(future: asyncio.Future[None]) -> None:
    # Keep execution active until archiving settles, even when shutdown
    # cancels the task repeatedly.
    cancelled = False
    while not future.done():
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError:
            cancelled = True
        except Exception:
            if not cancelled:
                raise
            logger.exception("Trial archive failed after cancellation")
    if cancelled:
        if not future.cancelled():
            future.exception()
        raise asyncio.CancelledError
    future.result()


HARNESS_AGENT_IMPORT_PATH = (
    "osmosis_ai.rollout.backend.harbor.harness_agent:OsmosisHarnessInstalledAgent"
)
PREWARM_PREFIX = "prewarm-"
STATUS_RETENTION_SEC = 900.0
MIN_PREWARM_CONCURRENCY = 8
SHUTDOWN_TIMEOUT_SEC = 180.0


class CredentialScrubError(RuntimeError):
    """A retained trial tree may still hold the rollout credential.

    Raised when scrubbing could not inspect or clean the whole tree and then
    could not delete it. Nothing from such a tree may be merged, relocated, or
    preserved.
    """


def _scrub_trial_file(path: Path, needle: bytes) -> None:
    """Replace an exact key in a binary file, opening it for writing only on a match."""
    replacement = b"[REDACTED]"
    block_size = max(64 * 1024, len(needle))
    carry = b""
    with path.open("rb") as source, contextlib.ExitStack() as files:
        destination = output = None
        while block := source.read(block_size):
            data = carry + block
            parts = data.split(needle)
            # Only the final unmatched bytes can start a key in the next block.
            tail = parts[-1]
            cut = max(0, len(tail) - len(needle) + 1)
            carry = tail[cut:]
            if output is None:
                if len(parts) == 1:
                    continue
                destination = files.enter_context(path.open("r+b"))
                destination.seek(source.tell() - len(data))
                # Shorter replacements can be written behind the reader. If the
                # marker expands the key, stage the suffix to protect unread bytes.
                output = destination
                if len(replacement) > len(needle):
                    output = files.enter_context(tempfile.TemporaryFile())
            parts[-1] = tail[:cut]
            output.write(replacement.join(parts))

        if destination is not None and output is not None:
            output.write(carry)
            if output is not destination:
                output.seek(0)
                shutil.copyfileobj(output, destination)
            destination.truncate()


def trial_cancelled(err: Any) -> bool:
    """True when harbor recorded an external cancellation on the trial result."""
    return err is not None and err.exception_type == "CancelledError"


def _normalize_prewarm_mode(value: str | bool | None) -> str:
    if value is False:
        return "off"
    if value is True or value is None:
        return "auto"
    if isinstance(value, str):
        normalized = value.strip().lower()
        if not normalized or normalized in ("true", "1", "yes", "on", "auto"):
            return "auto"
        if normalized in ("off", "false", "0", "no"):
            return "off"
        if normalized in ("full", "healthcheck"):
            return normalized
    raise ValueError(
        f"invalid prewarm mode {value!r}; expected 'auto', 'full', 'healthcheck', or 'off'"
    )


def _env_prewarm_task_ids() -> list[str] | None:
    raw = os.environ.get("_OSMOSIS_PREWARM_TASK_IDS", "").strip()
    if not raw:
        return None
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
        except ValueError:
            logger.warning("Ignoring malformed _OSMOSIS_PREWARM_TASK_IDS JSON")
            return None
        if not isinstance(parsed, list):
            logger.warning("Ignoring non-list _OSMOSIS_PREWARM_TASK_IDS JSON")
            return None
        items = [str(item).strip() for item in parsed if str(item).strip()]
    else:
        items = [part.strip() for part in raw.split(",") if part.strip()]
    return items or None


@dataclass
class _PrewarmPlan:
    effective_mode: str
    total_candidates: int
    total_tasks: int
    skipped_verified: int = 0
    trial_specs: list[tuple[str, list[str], TrialConfig]] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)
    trial_errors: list[str] = field(default_factory=list)
    raw_failures: list[str] = field(default_factory=list)
    succeeded_tasks: int = 0
    aborted_early: bool = False

    def record_failure(
        self,
        label: str,
        group_members: Sequence[str],
        phase: str,
        detail: str,
        raw_failure: str,
    ) -> None:
        self.raw_failures.append(raw_failure)
        self.trial_errors.append(f"{phase}: {detail}")
        for member in group_members:
            self.failures[member] = f"{phase}: {detail}"


def _format_prewarm_failure(label: str, outcome: Any) -> tuple[str, str, str] | None:
    if isinstance(outcome, BaseException):
        phase = prewarm_failure_phase(None, outcome)
        detail = f"{type(outcome).__name__}: {outcome}"
        return phase, detail, f"{label}: {detail}"
    err = getattr(outcome, "exception_info", None)
    if err is not None:
        phase = prewarm_failure_phase(outcome)
        exc_msg = getattr(err, "exception_message", None)
        detail = (
            f"{err.exception_type}: {exc_msg}" if exc_msg else str(err.exception_type)
        )
        return phase, detail, f"{label}: {err.exception_type}"
    return None


def _is_systemic_prewarm_outcome(
    total_candidates: int, trial_errors: list[str]
) -> bool:
    if not trial_errors:
        return False
    failed_count = len(trial_errors)
    return (
        failed_count == total_candidates
        or (total_candidates > 1 and failed_count > total_candidates / 2)
        or sum(1 for reason in trial_errors if is_systemic_prewarm_error(reason)) >= 2
    )


def _resolve_backend_bundle(
    *,
    agent: str | type | None,
    grader: type | str | None,
    workflow_config: Any = None,
    grader_config: Any = None,
    code_dir: Path | None = None,
    bundle: Path | None = None,
    native: bool = False,
) -> BundleInfo | None:
    """Native agents need a bundle only when a grader is delivered;
    workflow agents always need one."""
    if bundle is not None:
        return inspect_bundle(Path(bundle))
    if native:
        if grader is None:
            return None
        anchor = resolve_object(grader)
    else:
        if agent is None:
            raise ValueError("pass agent (a native name or an AgentWorkflow)")
        anchor = resolve_object(agent)
    wheel = build_bundle(
        code_dir or project_dir_for(anchor),
        workflow=None if native else ensure_import_path(agent),
        grader=ensure_import_path(grader) if grader else None,
        workflow_config=ensure_import_path(workflow_config)
        if workflow_config
        else None,
        grader_config=ensure_import_path(grader_config) if grader_config else None,
    )
    return inspect_bundle(wheel)


class HarborBackend(ExecutionBackend):
    # on_agent_start stamps agent_started_at once the sandbox is up; a server stamp
    # at execute() entry would land first (first write wins) and include setup.
    reports_agent_start = True

    def __init__(
        self,
        *,
        orchestrator: TrialQueue | None = None,
        tasks_dir: Path,
        agent: str | type | None = None,
        native_agent_kwargs: dict[str, Any] | None = None,
        task_mode: TaskMode | str = TaskMode.TEMPLATE,
        model_name: str = "openai/osmosis-rollout",
        grader: type | str | None = None,
        workflow_config: Any = None,
        grader_config: Any = None,
        code_dir: Path | None = None,
        bundle: Path | None = None,
        environment_config: HarborEnvironmentConfig | None = None,
        trials_dir: Path | None = None,
        cleanup_successful_trials: bool = True,
        patch_dockerfile_with_sdk: bool | None = None,
        agent_setup_timeout_sec: float | None = None,
        max_queue_depth: int | None = None,
        prewarm: str | bool | None = None,
        verified_tasks: Sequence[str] | set[str] | bool = False,
    ) -> None:
        self.trial_limit: TrialLimit = resolve_trial_limit(orchestrator)
        # Prewarm runs before any rollout, so the default queue leaves it room
        # above the trial limit; trial_slots holds rollouts to the limit.
        self.orchestrator: TrialQueue = (
            orchestrator
            if orchestrator is not None
            else TrialQueue(
                n_concurrent=max(self.trial_limit.value, MIN_PREWARM_CONCURRENCY)
            )
        )
        self.trial_slots: asyncio.Semaphore = asyncio.Semaphore(self.trial_limit.value)
        self.tasks_dir: Path = Path(tasks_dir)
        self.task_mode: TaskMode = TaskMode(task_mode)
        self.model_name = model_name
        self.agent = agent
        self.agent_setup_timeout_sec = agent_setup_timeout_sec
        self.prewarm_mode: str | None = (
            _normalize_prewarm_mode(prewarm) if prewarm is not None else None
        )
        if isinstance(verified_tasks, str):
            raise TypeError(
                "verified_tasks must be a bool or a collection of task IDs, not a str"
            )
        self.verified_tasks: set[str] | bool = (
            verified_tasks if isinstance(verified_tasks, bool) else set(verified_tasks)
        )
        self.failed_prewarm_tasks: dict[str, str] = {}
        self.prewarm_summary: dict[str, Any] | None = None
        self.native: NativeAgentBinding | None = native_binding(agent)
        if native_agent_kwargs and self.native is None:
            raise ValueError(
                "native_agent_kwargs configures native harbor agents; "
                "workflow agents take workflow_config"
            )
        self.native_agent_kwargs: dict[str, Any] | None = (
            dict(native_agent_kwargs) if native_agent_kwargs else None
        )
        if self.native and not self.native.trainable:
            logger.warning(
                "native agent %r emits no model trajectory; use it to validate "
                "datasets and verifiers, never for training",
                agent,
            )
        self.bundle: BundleInfo | None = _resolve_backend_bundle(
            agent=agent,
            grader=grader,
            workflow_config=workflow_config,
            grader_config=grader_config,
            code_dir=code_dir,
            bundle=bundle,
            native=self.native is not None,
        )
        # Keep the caller's object untouched when applying provider defaults.
        self.environment_config: HarborEnvironmentConfig = (
            environment_config.model_copy(deep=True)
            if environment_config is not None
            else HarborEnvironmentConfig()
        )
        if (
            self.environment_config.type == EnvironmentType.DAYTONA
            and self.environment_config.import_path is None
            and self.environment_config.delete
        ):
            # Provider-side cleanup survives a crashed rollout server.
            self.environment_config.kwargs.setdefault("auto_stop_interval_mins", 60)
            self.environment_config.kwargs.setdefault("auto_delete_interval_mins", 0)
        if (
            self.environment_config.type == EnvironmentType.OPENSANDBOX
            and self.environment_config.import_path is None
        ):
            apply_opensandbox_defaults(self.environment_config.kwargs)
        if patch_dockerfile_with_sdk and self.bundle is None:
            raise ValueError("patch_dockerfile_with_sdk requires a bundle")
        self.patch_dockerfile_requested: bool = bool(patch_dockerfile_with_sdk)
        self.unpatched_tasks_warned: set[Path] = set()
        if patch_dockerfile_with_sdk is None:
            patch_dockerfile_with_sdk = self.bundle is not None
        # The bundle's declared dependencies (stable) are pre-installed into the
        # task image; the bundle itself (volatile user code) installs per trial.
        self.sdk_requirements: list[str] | None = (
            self.bundle.requirements
            if patch_dockerfile_with_sdk and self.bundle
            else None
        )

        root = Path(tempfile.gettempdir()) / f"osmosis-harbor-{self.tasks_dir.name}"
        self.rollouts_dir: Path = root / "rollouts"
        self.rollouts_dir.mkdir(parents=True, exist_ok=True)
        self.trials_dir: Path = trials_dir or root / "trials"
        self.artifact_root: Path = default_artifact_root()
        self.cleanup_successful_trials = cleanup_successful_trials
        if max_queue_depth is not None and max_queue_depth < 1:
            # A depth of 0 is unenforceable here; it previously meant
            # reject-everything.
            raise ValueError("max_queue_depth must be >= 1, or None for unbounded")
        self.max_queue_depth = max_queue_depth
        self.pending: dict[str, PendingTrial] = {}
        self.executions: set[asyncio.Future[None]] = set()
        self.shutting_down: bool = False
        # Hooks dispatch on membership, never on caller-controlled id patterns.
        self.prewarm_trials: set[str] = set()
        self.fetch_locks: dict[str, asyncio.Lock] = {}
        self.running: int = 0
        self.finished: TtlCache[str, dict[str, Any]] = TtlCache(STATUS_RETENTION_SEC)
        # Archiving blocks on artifact storage (a Mountpoint S3 filesystem in
        # cloud eval), so it runs off the event loop. A dedicated pool keeps it
        # out of the loop's default executor, which DNS resolution and
        # trajectory writes share.
        self.archive_executor: ThreadPoolExecutor = ThreadPoolExecutor(
            thread_name_prefix="harbor-archive"
        )

        self.orchestrator.add_hook(TrialEvent.START, self.on_trial_started)
        self.orchestrator.add_hook(TrialEvent.AGENT_START, self.on_agent_start)
        self.orchestrator.add_hook(
            TrialEvent.VERIFICATION_START, self.on_verification_start
        )
        self.orchestrator.add_hook(TrialEvent.END, self.on_trial_end)

    def log_startup(self) -> None:
        logger.log(self.trial_limit.log_level, self.trial_limit.message)

    def queued(self) -> int:
        return max(0, len(self.pending) - self.running)

    def has_capacity(self) -> bool:
        return self.max_queue_depth is None or self.queued() < self.max_queue_depth

    def record_outcome(
        self,
        rollout_id: str,
        status: RolloutStatus,
        reward: float | None = None,
        err_message: str | None = None,
    ) -> None:
        """Retain a terminal state so status polls answer after completion."""
        self.finished.set(
            rollout_id,
            {"status": status, "reward": reward, "err_message": err_message},
        )

    def rollout_status(self, rollout_id: str) -> dict[str, Any] | None:
        pending = self.pending.get(rollout_id)
        if pending is not None:
            if pending.grading:
                return {"status": RolloutStatus.GRADING}
            if pending.started:
                return {"status": RolloutStatus.RUNNING}
            return {"status": RolloutStatus.QUEUED}
        return self.finished.get(rollout_id)

    def health(self) -> dict[str, Any]:
        environment_type = self.environment_config.type
        environment = (
            environment_type.value if environment_type is not None else "custom"
        )
        uses_chat_endpoint = not (
            self.native is not None and self.native.wiring == "none"
        )
        return {
            "status": "ok",
            "backend": "harbor",
            "agent": self.agent
            if isinstance(self.agent, str)
            else ensure_import_path(self.agent),
            "in_flight": len(self.pending),
            "running": self.running,
            "queued": self.queued(),
            "max_queue_depth": self.max_queue_depth,
            "concurrency": {"max_concurrent": self.trial_limit.value},
            # The local-eval CLI runs outside this environment. Advertising
            # reachability here lets it choose ingress from the backend's
            # resolved placement instead of guessing from rollout source.
            "chat_endpoint": {
                "environment": environment,
                "requires_public_url": uses_chat_endpoint
                and not sandbox_reaches_host_loopback(self.environment_config),
            },
        }

    async def resolve_task(self, request: ExecutionRequest) -> HarborTask:
        metadata = request.metadata or {}
        if ref := metadata.get("harbor_task"):
            return await self.fetch_task(str(ref), metadata)
        return self.select_task(request)

    def select_task(self, request: ExecutionRequest) -> HarborTask:
        if self.task_mode == TaskMode.TEMPLATE:
            return HarborTask(self.tasks_dir)
        task_id = (request.metadata or {}).get("harbor_task_id")
        if not task_id:
            raise ValueError(
                "dataset mode requires metadata['harbor_task_id'] or "
                "metadata['harbor_task']"
            )
        return HarborTask.from_dataset(self.tasks_dir, task_id)

    async def fetch_task(self, ref: str, metadata: dict[str, Any]) -> HarborTask:
        """Download (or reuse from cache) a git/package/local task ref."""
        lock = self.fetch_locks.setdefault(ref, asyncio.Lock())
        async with lock:
            batch = await TaskClient().download_tasks([parse_task_ref(ref, metadata)])
        return HarborTask(batch.paths[0])

    def build_input(self, request: ExecutionRequest) -> ContainerInput:
        container_input = ContainerInput(
            rollout_id=request.id,
            # Dataset tasks carry their own instruction.md; row prompts only
            # drive template mode.
            prompt=(request.prompt or [])
            if self.task_mode == TaskMode.TEMPLATE
            else [],
            label=request.label,
            metadata=request.metadata,
        )
        ctx = get_rollout_context()
        if ctx:
            url = ctx.chat_completions_url or ""
            if url and uses_local_docker_runtime(self.environment_config):
                url = rewrite_url_for_docker(url)
            if (
                url
                and is_loopback_url(url)
                and not sandbox_reaches_host_loopback(self.environment_config)
                # The guard protects agents that will dial the URL; an agent
                # wired to nothing (oracle) produces no model traffic, so an
                # unreachable endpoint cannot hang it.
                and not (self.native is not None and self.native.wiring == "none")
            ):
                # Without this the sandbox dials an unreachable loopback and
                # the rollout hangs silently until its timeout. Checked after
                # the Docker rewrite, so macOS Docker (rewritten to
                # host.docker.internal) passes and Linux Docker (no-op
                # rewrite) is refused instead of hanging.
                env_type = self.environment_config.type
                label = env_type.value if env_type is not None else "custom"
                raise ValueError(
                    f"rollout {request.id!r}: chat endpoint {url} is loopback-"
                    f"only, and a {label!r} sandbox cannot reach this "
                    "machine's loopback interface. Run `osmosis eval run` "
                    "with --tunnel cloudflared (or --advertise-url), or "
                    "switch the rollout's environment_config to a runtime "
                    "that can (EnvironmentType.DOCKER on macOS)."
                )
            container_input.chat_completions_url = url
            container_input.api_key = ctx.api_key
        return container_input

    def build_agent_config(
        self,
        task_dir: Path,
        container_input: ContainerInput,
    ) -> HarborAgentConfig:
        ctx = get_rollout_context()
        preview_path = ctx.preview_path if ctx is not None else None
        if self.native is not None and isinstance(self.agent, str):
            metadata = container_input.metadata or {}
            model = metadata.get("harbor_model", self.model_name)
            if self.native.wiring not in ("opencode", "pi"):
                model = model or self.model_name
            url = container_input.chat_completions_url
            if self.native.wiring != "none" and not url:
                # An empty api_base routes litellm (and the credential) to the
                # provider's public endpoint.
                raise ValueError(
                    f"rollout {container_input.rollout_id!r} has no "
                    f"chat_completions_url; refusing to wire {self.agent!r} "
                    "without the controller endpoint"
                )
            return native_agent_config(
                self.agent,
                self.native,
                model,
                url,
                container_input.api_key or "dummy",
                extra_kwargs=self.native_agent_kwargs,
                preview_path=preview_path,
            )
        config = self.harness_agent_config(task_dir)
        if preview_path is not None:
            config.kwargs["_osmosis_preview_path"] = str(preview_path)
        return config

    def harness_agent_config(self, task_dir: Path) -> HarborAgentConfig:
        if self.bundle is None:
            raise ValueError("workflow agents require a bundle")
        return HarborAgentConfig(
            import_path=HARNESS_AGENT_IMPORT_PATH,
            kwargs={
                "bundle_path": str(self.bundle.wheel),
                "agent_script": self.bundle.agent_script,
                "input_path": str(task_dir / "container_input.json"),
            },
        )

    def build_trial_config(
        self,
        task_dir: Path,
        request: ExecutionRequest,
        container_input: ContainerInput,
        agent_config: HarborAgentConfig | None = None,
    ) -> TrialConfig:
        if agent_config is None:
            agent_config = self.build_agent_config(task_dir, container_input)
        if request.agent_timeout_sec is not None:
            agent_config.override_timeout_sec = request.agent_timeout_sec
        if self.agent_setup_timeout_sec is not None:
            agent_config.override_setup_timeout_sec = self.agent_setup_timeout_sec
        if (
            self.native is not None
            and "_osmosis_preview_path" in agent_config.kwargs
            and agent_config.override_setup_timeout_sec is not None
        ):
            # Harbor's import-path factory omits the built-in constructor override.
            agent_config.kwargs["override_setup_timeout_sec"] = (
                agent_config.override_setup_timeout_sec
            )

        verifier_config = VerifierConfig(
            disable=not request.grade or not (task_dir / "tests").is_dir()
        )
        if request.grader_timeout_sec is not None:
            verifier_config.override_timeout_sec = request.grader_timeout_sec

        task_config = TaskConfig(path=task_dir)
        environment_config = self.environment_config.model_copy(deep=True)
        allowed_host = apply_chat_endpoint_egress(
            environment_config,
            agent_config,
            task_config=load_task_network_config(task_dir),
            chat_completions_url=container_input.chat_completions_url or "",
        )
        if allowed_host is not None:
            logger.info(
                "allowlisting chat endpoint host %s for rollout %s",
                allowed_host,
                request.id,
            )

        return TrialConfig(
            task=task_config,
            trial_name=f"{TRIAL_NAME_PREFIX}{request.id}",
            trials_dir=self.trials_dir,
            agent=agent_config,
            environment=environment_config,
            verifier=verifier_config,
        )

    def materialize_task(
        self, task: HarborTask, rollout_id: str, container_input: ContainerInput
    ) -> Path:
        if (
            self.patch_dockerfile_requested
            and task.path not in self.unpatched_tasks_warned
            and not task.has_dockerfile()
        ):
            self.unpatched_tasks_warned.add(task.path)
            logger.warning(
                "Not pre-installing the SDK into task %s: it has no Dockerfile",
                task.path.name,
            )
        return task.materialize(
            self.rollouts_dir / rollout_id,
            container_input,
            grader_script=self.bundle.grader_script if self.bundle else None,
            grader_wheel=self.bundle.wheel if self.bundle and self.native else None,
            sdk_requirements=self.sdk_requirements,
            # Only the bundled harness reads the top-level input file; don't
            # stage the api_key without a consumer.
            write_input=self.bundle is not None and self.native is None,
            native_agent=self.native is not None,
        )

    async def run_trial(self, config: TrialConfig) -> TrialResult:
        async with self.trial_slots:
            return await self.orchestrator.submit(config)

    async def execute(
        self,
        request: ExecutionRequest,
    ) -> ExecutionOutcome:
        if self.shutting_down:
            raise RuntimeError("Harbor backend is shut down")
        evidence_rollout_id(request.id)
        pending = PendingTrial()
        pending.label = request.label
        pending.grade = request.grade
        pending.rollout_context = get_rollout_context()
        self.pending[request.id] = pending
        completion: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self.executions.add(completion)
        outcome: ExecutionOutcome | None = None
        try:
            container_input = self.build_input(request)
            pending.api_key = container_input.api_key
            task = await self.resolve_task(request)
            resolved_root = self.tasks_dir.resolve()
            if task.path != resolved_root and task.path.is_relative_to(resolved_root):
                task_key = task.path.relative_to(resolved_root).as_posix()
                if prewarm_failure := self.failed_prewarm_tasks.get(task_key):
                    raise RuntimeError(
                        f"task {task_key!r} failed prewarm: {prewarm_failure}"
                    )
            # Dataset mode zeroes the prompt, so the task keeps its own
            # instruction.md. In template mode the prompt owns it: silently
            # for the configured template dir, with a warning elsewhere.
            if (
                container_input.prompt
                and task.path != self.tasks_dir.resolve()
                and (task.path / "instruction.md").is_file()
            ):
                logger.warning(
                    "rollout %s: template mode replaces the instruction.md that "
                    "task %s ships with the request prompt; use "
                    "task_mode='dataset' to keep the task's own instruction",
                    request.id,
                    task.path.name,
                )
            task_dir = self.materialize_task(task, request.id, container_input)
            pending.task = asyncio.create_task(
                self.run_trial(
                    self.build_trial_config(
                        task_dir,
                        request,
                        container_input,
                    )
                )
            )
            trial_result = await pending.task
            outcome = await pending.done
        except asyncio.CancelledError:
            self.pending.pop(request.id, None)
            self.record_outcome(request.id, RolloutStatus.CANCELLED)
            await _finish_archive(
                asyncio.get_running_loop().run_in_executor(
                    self.archive_executor,
                    self.archive_cancelled_trial,
                    request.id,
                    None,
                    pending,
                )
            )
            self.cleanup_rollout_residue(request.id, include_trial=True)
            if not pending.cancel_requested:
                # An external canceller (uvicorn shutdown, task group) owns
                # this; swallowing it would corrupt its bookkeeping.
                raise
            logger.info("Rollout %s cancelled", request.id)
            cancelled = ExecutionResult(status=RolloutStatus.CANCELLED)
            return ExecutionOutcome(workflow=cancelled)
        except Exception as e:
            self.pending.pop(request.id, None)
            try:
                await _finish_archive(
                    asyncio.get_running_loop().run_in_executor(
                        self.archive_executor,
                        self.archive_interrupted_trial,
                        request.id,
                        None,
                        pending,
                    )
                )
            except CredentialScrubError:
                logger.exception("Trial %s retains files after scrub", request.id)
            self.cleanup_rollout_residue(request.id, include_trial=False)
            logger.error("Failed trial %s: %s", request.id, traceback.format_exc())
            if pending.done.done() and not pending.done.cancelled():
                return pending.done.result()
            category = categorize_exception(e)
            self.record_outcome(request.id, RolloutStatus.FAILURE, err_message=str(e))
            failure = ExecutionResult(
                status=RolloutStatus.FAILURE,
                err_message=str(e),
                err_category=category,
                extra_fields=diagnostic_payload(
                    phase="setup",
                    category=category,
                    exception_type=type(e).__name__,
                    timings={},
                ),
            )
            workflow = pending.workflow_result or failure
            return ExecutionOutcome(
                workflow=workflow,
                grader=failure if request.grade else None,
            )
        else:
            # Completion includes the durable copy, including cancelled trials.
            # A forced shutdown cannot drop an archive queued in the executor.
            await _finish_archive(
                asyncio.get_running_loop().run_in_executor(
                    self.archive_executor,
                    self.archive_trial,
                    request.id,
                    trial_result,
                    pending,
                )
            )
            return outcome

        finally:
            self.executions.discard(completion)
            completion.set_result(None)
            if self.shutting_down and not self.executions:
                self.archive_executor.shutdown(wait=False)

    def scrub_trial_credentials(self, rollout_id: str, api_key: str | None) -> None:
        """Remove the rollout controller key from every retained trial file.

        Native kwargs-wired agents (terminus-2) carry the key inside
        ``agent.kwargs.llm_kwargs.api_key``, which harbor serializes verbatim
        into ``config.json``/``result.json``. Harbor's own scrubbing only knows
        secrets that arrived through env vars, so it never redacts this one —
        and failed or preserved trials keep those files. Byte-replace the exact
        credential across the trial tree, failing closed at every step: a file
        that cannot be read (container-written root-owned files, say) cannot be
        verified clean and is deleted, as is one whose rewrite fails. A
        directory that cannot be traversed also makes the tree unverifiable.
        In either case, if the affected entry cannot be removed, the whole
        trial directory goes rather than retain the key on disk. Raises
        ``CredentialScrubError`` when the tree cannot be verified or removed,
        so callers never archive or preserve it.
        """
        if not api_key or len(api_key) < 8:
            # ``dummy`` and other short placeholders are not real credentials.
            return
        trial_dir = self.trials_dir / f"{TRIAL_NAME_PREFIX}{rollout_id}"
        if not trial_dir.is_dir():
            return
        needle = api_key.encode()
        unremovable: list[Path] = []
        walk_errors: list[OSError] = []
        for root, _, filenames in trial_dir.walk(on_error=walk_errors.append):
            for filename in filenames:
                path = root / filename
                try:
                    if path.is_symlink() or not path.is_file():
                        continue
                    _scrub_trial_file(path, needle)
                except OSError:
                    if not self._delete_unscrubbable(path):
                        unremovable.append(path)
        if unremovable or walk_errors:
            unverifiable = list(unremovable)
            unverifiable.extend(
                Path(error.filename) if isinstance(error.filename, str) else trial_dir
                for error in walk_errors
            )
            # Losing the trial's debug value beats retaining the key.
            shutil.rmtree(trial_dir, ignore_errors=True)
            if trial_dir.exists():
                raise CredentialScrubError(
                    f"could not verify or delete {len(unverifiable)} path(s) "
                    f"under {trial_dir}; the rollout credential may remain "
                    "on disk: " + ", ".join(str(p) for p in unverifiable[:5])
                )

    @staticmethod
    def _delete_unscrubbable(path: Path) -> bool:
        """Delete a file that could not be verified or scrubbed clean."""
        try:
            path.unlink()
        except OSError:
            return False
        logger.warning(
            "Deleted trial file %s: could not verify or scrub the rollout "
            "credential out of it",
            path,
        )
        return True

    def archive_trial(
        self, rollout_id: str, trial_result: Any, pending: PendingTrial
    ) -> None:
        """Persist trial artifacts and clean per-rollout staging.

        Runs strictly after ``orchestrator.submit()`` resolved: harbor scrubs
        secrets before ``submit()`` returns, so any earlier relocation (e.g.
        from a trial hook) copies unredacted content into durable storage.
        """
        if trial_cancelled(getattr(trial_result, "exception_info", None)):
            self.archive_cancelled_trial(rollout_id, trial_result, pending)
            return
        # Scrub before anything is merged, relocated, or preserved, so no
        # durable copy is made from an unredacted trial tree. A failed scrub
        # aborts archiving entirely — but the staging dir, which always holds
        # the key, is removed regardless.
        try:
            self.scrub_trial_credentials(rollout_id, pending.api_key)
        except CredentialScrubError:
            self.cleanup_rollout_residue(rollout_id, include_trial=False)
            raise
        merge_grader_artifacts(self.trials_dir, rollout_id)
        # Retained before the trial directory can be removed below; a failed
        # retention keeps it, since the trial dir is then the only copy.
        retained = retain_trial_logs(self.trials_dir, self.artifact_root, rollout_id)
        evidence_retained = self._retain_native_evidence(
            rollout_id, trial_result, pending
        )
        delete_trial = bool(
            self.cleanup_successful_trials
            and retained
            and evidence_retained
            and trial_result is not None
            and getattr(trial_result, "exception_info", None) is None
            and not pending.preserve_trial
        )
        relocated = relocate_trial_artifacts(
            self.trials_dir, self.artifact_root, rollout_id, move=delete_trial
        )
        if self.cleanup_successful_trials and not pending.preserve_trial:
            self.cleanup_rollout_residue(
                rollout_id, include_trial=delete_trial and relocated
            )

    def _retain_native_evidence(
        self, rollout_id: str, trial_result: Any, pending: PendingTrial
    ) -> bool:
        try:
            return retain_trial_evidence(
                self.trials_dir / f"{TRIAL_NAME_PREFIX}{rollout_id}",
                self.artifact_root,
                rollout_id,
                api_key=pending.api_key,
                trial_result=trial_result,
                process_id=pending.rollout_context.process_id
                if pending.rollout_context
                else None,
            )
        except (OSError, ValueError):
            logger.warning(
                "Could not finalize native evidence for rollout %s", rollout_id
            )
            return False

    def archive_cancelled_trial(
        self, rollout_id: str, trial_result: Any, pending: PendingTrial
    ) -> None:
        # Cancellation may bypass upstream credential scrubbing. Retain only
        # the sanitized native surface, then remove the untrusted working tree.
        try:
            try:
                self.scrub_trial_credentials(rollout_id, pending.api_key)
            finally:
                self._retain_native_evidence(rollout_id, trial_result, pending)
        finally:
            self.cleanup_rollout_residue(rollout_id, include_trial=True)
            if (self.rollouts_dir / rollout_id).exists() or (
                self.trials_dir / f"{TRIAL_NAME_PREFIX}{rollout_id}"
            ).exists():
                raise CredentialScrubError("Cancelled trial cleanup did not complete")

    def archive_interrupted_trial(
        self, rollout_id: str, trial_result: Any, pending: PendingTrial
    ) -> None:
        # An exception from submit() also has no upstream scrubbing guarantee.
        try:
            self.scrub_trial_credentials(rollout_id, pending.api_key)
            self._retain_native_evidence(rollout_id, trial_result, pending)
        finally:
            self.cleanup_rollout_residue(rollout_id, include_trial=False)

    def cleanup_rollout_residue(self, rollout_id: str, *, include_trial: bool) -> None:
        """Remove per-rollout staging (and optionally the trial directory).

        The staging dir can hold the api_key in cleartext; failed trials keep
        their trial directory for debugging.
        """
        shutil.rmtree(self.rollouts_dir / rollout_id, ignore_errors=True)
        if include_trial:
            trial_dir = self.trials_dir / f"{TRIAL_NAME_PREFIX}{rollout_id}"
            shutil.rmtree(trial_dir, ignore_errors=True)

    def _is_task_verified(self, task_id: str) -> bool:
        if os.environ.get("_OSMOSIS_HARBOR_TASKS_VERIFIED", "").strip().lower() in (
            "1",
            "true",
            "yes",
        ):
            return True
        if isinstance(self.verified_tasks, bool):
            return self.verified_tasks
        return task_id in self.verified_tasks

    def task_requires_runtime_healthcheck(self, task: HarborTask) -> bool:
        return task_has_healthcheck(task)

    def _resolve_prewarm_concurrency_cap(self) -> int | None:
        raw = (
            os.environ.get("_OSMOSIS_OPENSANDBOX_MAX_SANDBOXES")
            or os.environ.get("OPENSANDBOX_MAX_SANDBOXES")
            or ""
        ).strip()
        if not raw:
            return None
        try:
            max_sandboxes = int(raw)
        except ValueError:
            return None
        if max_sandboxes <= 0:
            return None
        return max(1, max_sandboxes // 2) if max_sandboxes > 1 else 1

    def _resolve_prewarm_task_ids(self, task_ids: Sequence[str] | None) -> list[str]:
        if self.task_mode != TaskMode.DATASET:
            return [self.tasks_dir.resolve().name]
        if task_ids is None:
            resolved = discover_dataset_task_ids(self.tasks_dir)
            if not resolved:
                raise ValueError("dataset mode prewarm requires task ids")
        else:
            if not task_ids:
                raise ValueError("dataset mode prewarm requires task ids")
            resolved = list(task_ids)
        if env_ids := _env_prewarm_task_ids():
            filtered = self.filter_prewarm_task_ids(resolved, env_ids)
            if not filtered:
                raise ValueError("_OSMOSIS_PREWARM_TASK_IDS matched no candidate tasks")
            resolved = filtered
        return resolved

    def filter_prewarm_task_ids(
        self, candidate_ids: list[str], requested_ids: list[str]
    ) -> list[str]:
        requested = {Path(t).as_posix().strip("/") for t in requested_ids if t.strip()}
        return [t for t in candidate_ids if Path(t).as_posix().strip("/") in requested]

    def prewarm_task_groups(self, task_ids: list[str]) -> list[tuple[str, list[str]]]:
        return [(t, [t]) for t in task_ids]

    def _plan_prewarm_trials(
        self, task_ids: Sequence[str] | None, effective_mode: str
    ) -> _PrewarmPlan:
        resolved_root = self.tasks_dir.resolve()
        resolved_ids = self._resolve_prewarm_task_ids(task_ids)
        groups = self.prewarm_task_groups(resolved_ids)
        plan = _PrewarmPlan(
            effective_mode=effective_mode,
            total_candidates=len(groups),
            total_tasks=sum(len(members) for _, members in groups),
        )
        active_tasks: list[tuple[str, list[str], HarborTask, bool]] = []

        for raw_id, group_members in groups:
            try:
                if self.task_mode == TaskMode.DATASET:
                    task = HarborTask.from_dataset(self.tasks_dir, raw_id)
                    canonical_id = task.path.relative_to(resolved_root).as_posix()
                else:
                    task = HarborTask(self.tasks_dir)
                    canonical_id = task.path.name
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                plan.record_failure(
                    raw_id, group_members, "build", detail, f"{raw_id}: {detail}"
                )
                continue
            verified = self._is_task_verified(canonical_id)
            if (
                effective_mode == "auto"
                and verified
                and not self.task_requires_runtime_healthcheck(task)
            ):
                plan.skipped_verified += len(group_members)
                continue
            canonical_members = (
                [canonical_id] if group_members == [raw_id] else list(group_members)
            )
            active_tasks.append((canonical_id, canonical_members, task, verified))

        for label, group_members, task, verified in active_tasks:
            healthcheck_only = effective_mode == "healthcheck" or (
                effective_mode == "auto" and verified
            )
            try:
                config = self.prewarm_trial_config(
                    task, healthcheck_only=healthcheck_only
                )
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                plan.record_failure(
                    label, group_members, "build", detail, f"{label}: {detail}"
                )
                continue
            plan.trial_specs.append((label, group_members, config))

        plan.succeeded_tasks = plan.skipped_verified
        return plan

    async def _run_prewarm_trials(self, plan: _PrewarmPlan) -> None:
        total_trials = len(plan.trial_specs) + len(plan.raw_failures)
        cap = self._resolve_prewarm_concurrency_cap()
        semaphore = asyncio.Semaphore(cap) if cap is not None else None
        completed = len(plan.raw_failures)
        abort_early = asyncio.Event()
        running_tasks: list[asyncio.Task[None]] = []

        async def _submit_one(
            label: str, group_members: list[str], config: TrialConfig
        ) -> None:
            nonlocal completed
            async with semaphore if semaphore is not None else contextlib.nullcontext():
                if abort_early.is_set():
                    return
                started_at = time.monotonic()
                try:
                    outcome: Any = await self.orchestrator.submit(config)
                except asyncio.CancelledError as exc:
                    if abort_early.is_set():
                        return
                    current = asyncio.current_task()
                    if current is not None and current.cancelling():
                        raise
                    outcome = exc
                except Exception as exc:
                    outcome = exc
                duration_s = max(0.0, time.monotonic() - started_at)
                completed += 1
                failure = _format_prewarm_failure(label, outcome)
                if failure is None:
                    plan.succeeded_tasks += len(group_members)
                    if self.cleanup_successful_trials:
                        self.cleanup_rollout_residue(
                            config.trial_name.removeprefix(TRIAL_NAME_PREFIX),
                            include_trial=True,
                        )
                    logger.info(
                        "Prewarm task %s ok (duration=%.1fs) — Prewarm progress %d/%d",
                        label,
                        duration_s,
                        completed,
                        total_trials,
                    )
                    return
                phase, detail, raw_failure = failure
                plan.record_failure(label, group_members, phase, detail, raw_failure)
                logger.warning(
                    "Prewarm task %s failed (phase=%s, duration=%.1fs): %s — Prewarm progress %d/%d",
                    label,
                    phase,
                    duration_s,
                    detail,
                    completed,
                    total_trials,
                )
                if (
                    completed >= 3
                    and len(plan.trial_errors) == completed
                    and all(is_systemic_prewarm_error(r) for r in plan.trial_errors)
                ):
                    abort_early.set()
                    for sibling in running_tasks:
                        if sibling is not asyncio.current_task() and not sibling.done():
                            sibling.cancel()

        running_tasks = [
            asyncio.create_task(_submit_one(label, group_members, config))
            for label, group_members, config in plan.trial_specs
        ]
        results = await asyncio.gather(*running_tasks, return_exceptions=True)
        for item in results:
            if isinstance(item, asyncio.CancelledError) and not abort_early.is_set():
                raise item
            if isinstance(item, BaseException) and not isinstance(
                item, asyncio.CancelledError
            ):
                raise item
        plan.aborted_early = abort_early.is_set()

    def _finalize_prewarm(self, plan: _PrewarmPlan) -> None:
        self.prewarm_summary = {
            "mode": plan.effective_mode,
            "total": plan.total_tasks,
            "succeeded": plan.succeeded_tasks,
            "skipped_verified": plan.skipped_verified,
            "failed": len(plan.failures),
            "failed_tasks": dict(plan.failures),
        }
        if not plan.raw_failures:
            if plan.skipped_verified:
                logger.info(
                    "Prewarmed %d harbor task(s) (%d verified at build time)",
                    plan.total_tasks,
                    plan.skipped_verified,
                )
            else:
                logger.info("Prewarmed %d harbor task(s)", plan.total_tasks)
            return
        summary_items = ", ".join(
            f"{task_name}: {reason}"
            for task_name, reason in list(plan.failures.items())[:5]
        )
        logger.error(
            "Prewarm summary: prewarmed %d/%d, %d failed: %s",
            plan.succeeded_tasks,
            plan.total_tasks,
            len(plan.failures),
            summary_items,
        )
        if plan.aborted_early or _is_systemic_prewarm_outcome(
            plan.total_candidates, plan.trial_errors
        ):
            raise RuntimeError(
                f"prewarm failed for {len(plan.raw_failures)} of {plan.total_candidates} task(s):\n"
                + "\n".join(f"  - {failure}" for failure in plan.raw_failures)
            )
        self.failed_prewarm_tasks.update(plan.failures)
        logger.warning(
            "Starting server in best-effort mode; %d task(s) marked unavailable: %s",
            len(plan.failures),
            ", ".join(sorted(plan.failures)),
        )

    async def prewarm(
        self,
        task_ids: Sequence[str] | None = None,
        *,
        prewarm: str | bool | None = None,
    ) -> None:
        """Prepare task environments and agent dependencies before serving rollouts.

        Prewarm trials are install-only and carry no rollout credentials.
        Supports modes ``"auto"``, ``"full"``, ``"healthcheck"``, and ``"off"``.
        Systemic failures raise ``RuntimeError``; isolated task failures start
        in best-effort mode with those tasks recorded in ``failed_prewarm_tasks``.
        """
        raw_mode = (
            prewarm
            if prewarm is not None
            else (
                self.prewarm_mode
                if self.prewarm_mode is not None
                else (os.environ.get("_OSMOSIS_HARBOR_PREWARM", "").strip() or None)
            )
        )
        effective_mode = _normalize_prewarm_mode(raw_mode)
        self.failed_prewarm_tasks.clear()
        if effective_mode == "off":
            self.prewarm_summary = {
                "mode": "off",
                "total": 0,
                "succeeded": 0,
                "failed": 0,
                "failed_tasks": {},
            }
            logger.info("Prewarm disabled (mode=off); skipping")
            return

        plan: _PrewarmPlan | None = None
        try:
            plan = self._plan_prewarm_trials(task_ids, effective_mode)
            if plan.skipped_verified:
                logger.info(
                    "Skipping prewarm for %d build-verified harbor task(s)",
                    plan.skipped_verified,
                )
            if not plan.trial_specs and not plan.raw_failures:
                self._finalize_prewarm(plan)
                return
            total_trials = len(plan.trial_specs) + len(plan.raw_failures)
            logger.info("Prewarming %d harbor task(s)", total_trials)
            await self._run_prewarm_trials(plan)
        finally:
            if plan is not None:
                self.prewarm_trials.difference_update(
                    config.trial_name for _, _, config in plan.trial_specs
                )

        self._finalize_prewarm(plan)

    async def shutdown(self) -> None:
        """Cancel trials and wait for their cleanup, including artifact saving."""
        self.shutting_down = True
        self.cancel_rollouts(all=True)
        if self.executions:
            _, unfinished = await asyncio.wait(
                self.executions, timeout=SHUTDOWN_TIMEOUT_SEC
            )
            if unfinished:
                print(
                    f"Harbor shutdown: cleanup is unconfirmed for "
                    f"{len(unfinished)} unfinished rollout(s).",
                    flush=True,
                )
        else:
            self.archive_executor.shutdown(wait=False)

    def prewarm_agent_config(
        self, task_dir: Path, *, healthcheck_only: bool = False
    ) -> HarborAgentConfig:
        """Install-only trials never run the agent: no endpoint, no credentials."""
        if healthcheck_only:
            return HarborAgentConfig(name="oracle", model_name=self.model_name)
        if self.native is not None and isinstance(self.agent, str):
            return native_prewarm_agent_config(
                self.agent, self.native, self.model_name, self.native_agent_kwargs
            )
        return self.harness_agent_config(task_dir)

    def prewarm_trial_config(
        self, task: HarborTask, *, healthcheck_only: bool = False
    ) -> TrialConfig:
        rollout_id = f"{PREWARM_PREFIX}{uuid.uuid4().hex[:8]}"
        container_input = ContainerInput(
            rollout_id=rollout_id,
            prompt=[{"role": "user", "content": "prewarm"}]
            if self.task_mode == TaskMode.TEMPLATE
            else [],
        )
        task_dir = self.materialize_task(task, rollout_id, container_input)
        config = self.build_trial_config(
            task_dir,
            ExecutionRequest(id=rollout_id, prompt=[]),
            container_input,
            agent_config=self.prewarm_agent_config(
                task_dir, healthcheck_only=healthcheck_only
            ),
        )
        config.install_only = True
        config.verifier.disable = True
        self.prewarm_trials.add(config.trial_name)
        return config

    def prewarm_lifespan(
        self,
        task_ids: Sequence[str] | None = None,
        *,
        prewarm: str | bool | None = None,
    ) -> Callable[[object], AbstractAsyncContextManager[None]]:
        """An ASGI lifespan that prewarms before the server accepts traffic."""

        @asynccontextmanager
        async def lifespan(app: object) -> AsyncIterator[None]:
            await self.prewarm(task_ids, prewarm=prewarm)
            yield

        return lifespan

    async def on_trial_started(self, event: TrialHookEvent) -> None:
        self.running += 1
        if event.config.trial_name in self.prewarm_trials:
            return
        pending = self.pending.get(parse_rollout_id(event))
        if pending:
            pending.started = True

    def cancel_rollouts(
        self,
        ids: Sequence[str] | None = None,
        prefix: str | None = None,
        all: bool = False,
    ) -> dict[str, str]:
        """Cancel matching rollouts; queued ones never reach a sandbox.

        Returns a disposition per requested rollout: ``cancelled_queued``,
        ``cancelled_running``, or ``not_found`` (unknown or already finished,
        making cancellation idempotent).
        """
        if all:
            selected = list(self.pending)
        elif prefix is not None:
            selected = [rid for rid in self.pending if rid.startswith(prefix)]
        else:
            selected = list(ids or [])

        dispositions: dict[str, str] = {}
        for rollout_id in selected:
            pending = self.pending.get(rollout_id)
            if pending is None or pending.task is None or pending.task.done():
                dispositions[rollout_id] = "not_found"
                continue
            pending.cancel_requested = True
            if not pending.task.cancelling():
                pending.task.cancel()
            dispositions[rollout_id] = (
                "cancelled_running" if pending.started else "cancelled_queued"
            )
        return dispositions

    def event_diagnostics(
        self,
        event: TrialHookEvent,
        category: RolloutErrorCategory | None = None,
        phase: str | None = None,
    ) -> dict[str, Any]:
        err = event.result.exception_info if event.result else None
        return diagnostic_payload(
            phase=phase or failure_phase(event.result),
            category=category,
            exception_type=err.exception_type if err else None,
            timings=trial_timings(event.result),
        )

    def container_result(self, event: TrialHookEvent) -> ContainerResult | None:
        metadata = get_agent_metadata(event)
        if not metadata:
            return None
        try:
            return ContainerResult.model_validate(metadata)
        except ValueError:
            return None

    def load_native_trajectory(
        self, rollout_id: str, pending: PendingTrial
    ) -> dict[str, Any] | None:
        """The redacted Harbor-authored ATIF document for this trial.

        Returns None — preserving the trial directory — when a document
        exists but cannot be used verbatim (invalid, or several of them).

        Native agents write this document with Harbor's own ATIF models, so it
        is read back with those models rather than the SDK's copy in
        ``rollout/trajectory/atif.py``: the writer defines the schema, and this
        code already requires the harbor extra. The SDK copy stays authoritative
        for every document the SDK itself writes. The two are kept in step by
        the update note in that module.
        """
        trial_dir = self.trials_dir / f"{TRIAL_NAME_PREFIX}{rollout_id}"
        paths = [p for p in (trial_dir / "agent" / "trajectory.json",) if p.is_file()]
        paths += sorted(trial_dir.glob("steps/*/agent/trajectory.json"))
        if not paths:
            return None
        if len(paths) > 1:
            logger.warning(
                "rollout %s emitted %d trajectory documents; preserving the "
                "trial instead of fabricating a merged trajectory",
                rollout_id,
                len(paths),
            )
            pending.preserve_trial = True
            return None
        try:
            trajectory = Trajectory.model_validate(json.loads(paths[0].read_text()))
        except Exception:
            logger.warning(
                "rollout %s emitted an invalid ATIF trajectory; preserving the trial",
                rollout_id,
                exc_info=True,
            )
            pending.preserve_trial = True
            return None
        if trajectory.agent.extra:
            trajectory.agent.extra = redact_secrets(
                trajectory.agent.extra, pending.api_key
            )
        return trajectory.to_json_dict(exclude_none=True)

    def native_sample(
        self, event: TrialHookEvent, rollout_id: str, pending: PendingTrial
    ) -> RolloutSample | None:
        """Chat-shaped sample projected from the trial's ATIF document.

        Reward-only bindings (oracle) yield a trajectoryless sample; trainable
        bindings missing a document fail validation.
        """
        assert self.native is not None
        document = self.load_native_trajectory(rollout_id, pending)
        if document is None:
            if not self.native.trainable:
                return RolloutSample(
                    trajectory_messages=None,
                    label=pending.label,
                    metrics=trial_metrics(event.result),
                )
            return None
        messages = messages_from_trajectory(document)
        if not messages:
            return None
        return RolloutSample(
            messages=messages,
            label=pending.label,
            metrics=trial_metrics(event.result),
        )

    def bundle_sample(
        self, event: TrialHookEvent, pending: PendingTrial
    ) -> RolloutSample | None:
        result = self.container_result(event)
        if result is None:
            return None
        if result.sample is not None:
            # The workflow's sample round-trips field-for-field; the host adds
            # only trial metrics and the request-label fallback. model_copy
            # skips validators, so trajectory_messages=None stays untouched.
            sample = result.sample
            return sample.model_copy(
                update={
                    "metrics": {
                        **trial_metrics(event.result),
                        **(sample.metrics or {}),
                    },
                    "label": sample.label
                    if sample.label is not None
                    else pending.label,
                }
            )
        output = result.output
        if output is None or output.messages is None:
            return None
        return RolloutSample(
            messages=output.messages,
            label=pending.label,
            metrics={**trial_metrics(event.result), **output.metrics},
        )

    def primary_sample(
        self, event: TrialHookEvent, rollout_id: str, pending: PendingTrial
    ) -> RolloutSample | None:
        if self.native is not None:
            return self.native_sample(event, rollout_id, pending)
        return self.bundle_sample(event, pending)

    def agent_succeeded(self, event: TrialHookEvent) -> tuple[bool, str | None]:
        if event.result and event.result.exception_info:
            return False, event.result.exception_info.exception_message
        if self.native is not None:
            return True, None
        result = self.container_result(event)
        if result is not None and result.status == RolloutStatus.SUCCESS:
            return True, None
        return False, result.err_message if result else "Unknown error"

    async def on_agent_start(self, event: TrialHookEvent) -> None:
        if event.config.trial_name in self.prewarm_trials:
            return
        rollout_id = parse_rollout_id(event)
        pending = self.pending.get(rollout_id)
        if not pending:
            logger.error("No pending trial found for rollout %s", rollout_id)
            return
        if pending.rollout_context is not None:
            await pending.rollout_context.mark_agent_started(event.timestamp)

    async def on_verification_start(self, event: TrialHookEvent) -> None:
        if event.config.trial_name in self.prewarm_trials:
            return
        rollout_id = parse_rollout_id(event)
        pending = self.pending.get(rollout_id)
        if not pending:
            logger.error("No pending trial found for rollout %s", rollout_id)
            return
        pending.grading = True
        if pending.rollout_context is not None:
            await pending.rollout_context.set_status(RolloutStatus.GRADING)
        pending.workflow_result = self.workflow_outcome(event, rollout_id, pending)

    def workflow_outcome(
        self, event: TrialHookEvent, rollout_id: str, pending: PendingTrial
    ) -> ExecutionResult:
        """Build the agent-phase result before optional grading."""

        succeeded, err_message = self.agent_succeeded(event)
        sample = self.primary_sample(event, rollout_id, pending)
        if succeeded:
            return ExecutionResult(
                status=RolloutStatus.SUCCESS,
                sample=sample,
                extra_fields=self.event_diagnostics(event),
            )
        # Harbor drops structured HTTP status codes. Only unambiguous provider
        # exception names can be promoted to a run-wide infrastructure failure.
        err = event.result.exception_info if event.result else None
        category = categorize_error_type(err.exception_type if err else None)
        return ExecutionResult(
            status=RolloutStatus.FAILURE,
            err_message=err_message,
            err_category=category,
            extra_fields=self.event_diagnostics(event, category),
        )

    def grader_outcome(
        self, event: TrialHookEvent, rollout_id: str, pending: PendingTrial
    ) -> ExecutionResult:
        sample = self.primary_sample(event, rollout_id, pending)
        err = event.result.exception_info if event.result else None

        # Report agent-phase failures before the verifier branch buries them
        # under a secondary validation error.
        if (agent_err := agent_phase_failure(event.result)) is not None:
            log_trial_exception(rollout_id, agent_err, phase="during the agent run")
            category = categorize_error_type(agent_err.exception_type)
            return ExecutionResult(
                status=RolloutStatus.FAILURE,
                sample=sample,
                err_message=agent_err.exception_message,
                err_category=category,
                extra_fields=self.event_diagnostics(event, category),
            )

        if event.result and event.result.verifier_result:
            # The 'reward' channel is the harbor-wide convention (telemetry,
            # viewer, step gating all hardcode it); never guess another one.
            rewards = event.result.verifier_result.rewards or {}
            reward = rewards.get("reward")
            try:
                # Both the conversion and the assignment reject a malformed
                # verifier reward, so they belong with the check below: harbor
                # emits this hook unguarded, and anything escaping here skips
                # the archive_trial() call in the caller's else branch.
                if sample is not None and reward is not None:
                    sample.reward = float(reward)
                if sample is not None and rewards.get(REMOVE_SAMPLE_REWARD_KEY):
                    # The SDK grader removed the sample inside the container.
                    sample.remove_sample = True
                validate_sample_has_reward(sample)
            except (TypeError, ValueError) as e:
                logger.warning(
                    "Unusable verifier reward for rollout %s: %s",
                    rollout_id,
                    e,
                )
                return ExecutionResult(
                    status=RolloutStatus.FAILURE,
                    sample=sample,
                    err_message=str(e),
                    err_category=RolloutErrorCategory.VALIDATION_ERROR,
                    extra_fields=self.event_diagnostics(
                        event, RolloutErrorCategory.VALIDATION_ERROR, phase="grading"
                    ),
                )
            return ExecutionResult(
                status=RolloutStatus.SUCCESS,
                sample=sample,
                extra_fields=self.event_diagnostics(event),
            )

        if err:
            log_trial_exception(rollout_id, err, phase="during grading")
            category = categorize_error_type(err.exception_type)
            return ExecutionResult(
                status=RolloutStatus.FAILURE,
                sample=sample,
                err_message=err.exception_message,
                err_category=category,
                extra_fields=self.event_diagnostics(event, category),
            )
        # A task without tests/ and without a grader has no reward source.
        return ExecutionResult(
            status=RolloutStatus.FAILURE,
            sample=sample,
            err_message=(
                "trial ended with no verifier result and no recorded error; "
                "the task has no reward source (no tests/ and no grader)"
            ),
            err_category=RolloutErrorCategory.VALIDATION_ERROR,
            extra_fields=self.event_diagnostics(
                event, RolloutErrorCategory.VALIDATION_ERROR, phase="grading"
            ),
        )

    async def on_trial_end(self, event: TrialHookEvent) -> None:
        self.running = max(0, self.running - 1)
        if event.config.trial_name in self.prewarm_trials:
            # Prewarm cleanup happens at the prewarm() call site, after
            # submit() resolves (post-scrub).
            return
        rollout_id = parse_rollout_id(event)

        pending = self.pending.pop(rollout_id, None)
        if not pending:
            logger.error("No pending trial found for rollout %s", rollout_id)
            return

        err = event.result.exception_info if event.result else None
        if trial_cancelled(err):
            self.record_outcome(rollout_id, RolloutStatus.CANCELLED)
            if not pending.done.done():
                cancelled = ExecutionResult(status=RolloutStatus.CANCELLED)
                pending.done.set_result(ExecutionOutcome(workflow=cancelled))
            return

        outcome: ExecutionOutcome | None = None
        try:
            grader_result = (
                self.grader_outcome(event, rollout_id, pending)
                if pending.grade
                else None
            )
            pending.grader_result = grader_result
            workflow_result = pending.workflow_result
            if workflow_result is None:
                if pending.grade:
                    if err:
                        log_trial_exception(
                            rollout_id, err, phase="before the agent completed"
                        )
                    category = categorize_error_type(
                        err.exception_type if err else None
                    )
                    workflow_result = ExecutionResult(
                        status=RolloutStatus.FAILURE,
                        err_message=err.exception_message
                        if err
                        else "Trial ended before agent completed",
                        err_category=category,
                        extra_fields=self.event_diagnostics(event, category),
                    )
                else:
                    workflow_result = self.workflow_outcome(event, rollout_id, pending)
                pending.workflow_result = workflow_result
            outcome = ExecutionOutcome(
                workflow=workflow_result,
                grader=grader_result,
            )
            final_result = outcome.result
            self.record_outcome(
                rollout_id,
                RolloutStatus(final_result.status.value),
                reward=final_result.sample.reward if final_result.sample else None,
                err_message=final_result.err_message,
            )
        finally:
            timings = trial_timings(event.result)
            if timings:
                logger.info("rollout %s phase timings: %s", rollout_id, timings)
                if pending.rollout_context is not None:
                    pending.rollout_context.record_phase_timings(timings)
            if outcome is not None and not pending.done.done():
                pending.done.set_result(outcome)
