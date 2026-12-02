"""Harbor environment placement and runtime-specific host adjustments.

Shared by both Harbor backends, so neither depends on the other.
"""

from __future__ import annotations

import logging
import os
import platform
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from harbor.models.environment_type import EnvironmentType
from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.task.config import TaskConfig as TaskNetworkConfig
from harbor.models.trial.config import (
    AgentConfig as HarborAgentConfig,
)
from harbor.models.trial.config import (
    EnvironmentConfig as HarborEnvironmentConfig,
)

logger: logging.Logger = logging.getLogger(__name__)


def _preserve_offline_network_policies() -> None:
    from harbor.trial import trial

    add_inference_hosts = getattr(trial, "add_inference_hosts", None)
    if add_inference_hosts is None:
        return

    # Harbor 0.27 adds inference hosts even to explicitly offline phases.
    # Keep those phases offline while retaining automatic allowlist handling.
    def add_hosts(policy: NetworkPolicy, hosts: list[str]) -> NetworkPolicy:
        if policy.network_mode is NetworkMode.NO_NETWORK:
            return policy
        return add_inference_hosts(policy, hosts)

    vars(trial)["add_inference_hosts"] = add_hosts


_preserve_offline_network_policies()


def apply_opensandbox_defaults(kwargs: dict[str, Any]) -> None:
    """Route Harbor's OpenSandbox client the way managed OpenSandbox expects."""
    domain = kwargs.get("domain") or os.environ.get("OPENSANDBOX_DOMAIN", "")
    scheme = urlsplit(domain).scheme
    # OpenSandbox's execution adapters use protocol separately from domain;
    # an explicit http:// service URL only overrides the control-plane client.
    kwargs.setdefault("protocol", scheme if scheme in {"http", "https"} else "https")
    # Managed sandboxes are reachable only through the server. The managed
    # entrypoint always exports a run ID; self-hosted servers keep Harbor's default.
    # The unprefixed names are what platform images wrote before the _OSMOSIS_ names.
    if os.environ.get("_OSMOSIS_OPENSANDBOX_RUN_ID") or os.environ.get(
        "OPENSANDBOX_RUN_ID"
    ):
        kwargs.setdefault("use_server_proxy", True)
    try:
        request_timeout_sec = int(
            os.environ.get("_OSMOSIS_OPENSANDBOX_REQUEST_TIMEOUT_SEC")
            or os.environ.get("OPENSANDBOX_REQUEST_TIMEOUT_SEC", "")
        )
    except ValueError:
        request_timeout_sec = 0
    if request_timeout_sec > 0:
        kwargs.setdefault("request_timeout_sec", request_timeout_sec)


def uses_local_docker_runtime(environment_config: HarborEnvironmentConfig) -> bool:
    """Return whether Harbor will run the trial on the host Docker runtime."""
    return environment_config.type == EnvironmentType.DOCKER


def is_loopback_url(url: str) -> bool:
    """Whether the URL's host is reachable only from this machine."""
    if not url:
        return False
    from urllib.parse import urlparse

    hostname = urlparse(url).hostname
    if hostname is None:
        return False
    if hostname == "localhost":
        return True
    import ipaddress

    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        return False
    # An IPv4-mapped IPv6 form of a loopback address (::ffff:127.0.0.1) is
    # still loopback, but ``is_loopback`` alone does not say so.
    mapped = getattr(address, "ipv4_mapped", None)
    return address.is_loopback or (mapped is not None and mapped.is_loopback)


def sandbox_reaches_host_loopback(
    environment_config: HarborEnvironmentConfig,
) -> bool:
    """Whether this trial runtime can dial the host's loopback interface.

    An explicit allowlist, not "everything but cloud": every environment type
    not named here gets the loopback guard, because a silently unreachable
    chat endpoint hangs the rollout until its timeout.

    * ``SINGULARITY`` shares the host network namespace, so 127.0.0.1 works.
    * ``DOCKER`` works only through the macOS ``host.docker.internal``
      rewrite; on Linux the rewrite is a no-op and loopback is unreachable
      from a bridge network.
    * ``type is None`` is an ``import_path`` custom environment — unknown
      topology, most plausibly a bespoke local runner, so it is not blocked.
    """
    env_type = environment_config.type
    if env_type is None:
        return True
    if env_type == EnvironmentType.SINGULARITY:
        return True
    if env_type == EnvironmentType.DOCKER:
        return platform.system() == "Darwin"
    return False


def rewrite_url_for_docker(url: str) -> str:
    if platform.system() != "Darwin":
        return url
    from urllib.parse import urlparse, urlunparse

    # Any loopback form (127.0.0.0/8, ::1, IPv4-mapped) gets the rewrite, so
    # the guard's "Docker on macOS reaches host loopback" answer stays true
    # for every URL this predicate classifies as loopback. The netloc is
    # rebuilt rather than substring-replaced because an IPv6 host carries
    # brackets the replacement would have to strip.
    if not is_loopback_url(url):
        return url
    parsed = urlparse(url)
    userinfo, separator, _ = parsed.netloc.rpartition("@")
    netloc = f"{userinfo}{separator}host.docker.internal"
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    return urlunparse(parsed._replace(netloc=netloc))


def chat_endpoint_host(url: str) -> str | None:
    """Hostname the sandbox must reach for chat completions, if any.

    Harbor allowlist entries are bare hostnames or IPs -- never URLs, ports, or
    paths -- so the host is extracted rather than passed through.
    """
    if not url:
        return None
    from urllib.parse import urlparse

    hostname = urlparse(url).hostname
    return hostname or None


def load_task_network_config(task_dir: Path) -> TaskNetworkConfig | None:
    """Parse a materialized task's ``task.toml``, or ``None`` when unreadable.

    Only egress decisions read this, and the safe answer to "which network mode
    is this task in?" when the file cannot be parsed is "not allowlist" -- Harbor
    is about to fail the trial on the same file anyway, and guessing would risk
    widening a policy we could not read.
    """
    config_path = task_dir / "task.toml"
    try:
        return TaskNetworkConfig.model_validate_toml(config_path.read_text())
    except Exception:
        logger.debug("could not read %s for egress resolution", config_path)
        return None


def apply_chat_endpoint_egress(
    environment_config: HarborEnvironmentConfig,
    agent_config: HarborAgentConfig,
    *,
    task_config: TaskNetworkConfig | None,
    chat_completions_url: str,
) -> str | None:
    """Allow the sandbox to reach the chat endpoint under ``allowlist`` egress.

    A task running ``allowlist`` egress blocks the chat endpoint unless the
    host is listed; a phase whose author declared ``no-network`` is never
    modified. The two extras surfaces are gated separately: environment
    extras follow the ``[environment]`` baseline (which the verifier also
    inherits — its own ``resolve_baseline``, deliberately not
    ``resolve_agent_env_baseline``, whose extras merge could upgrade a
    no-network baseline), and agent extras follow the phase policy Harbor
    itself resolves per step, skipped entirely if any step is offline.

    Returns the host that was allowed, or ``None`` when nothing was needed.
    """
    host = chat_endpoint_host(chat_completions_url)
    if host is None or task_config is None:
        return None

    baseline = task_config.environment.resolve_baseline()
    # Resolve the declared policies before merging run-specific host overrides.
    task_agent_policy = task_config.agent.explicit_phase_policy() or baseline
    agent_modes = (
        {
            (step.agent.explicit_phase_policy() or task_agent_policy).network_mode
            for step in task_config.steps
        }
        if task_config.steps
        else {task_agent_policy.network_mode}
    )
    surfaces: list[list[str]] = []
    if baseline.network_mode is NetworkMode.ALLOWLIST:
        surfaces.append(environment_config.extra_allowed_hosts)
    if (
        NetworkMode.ALLOWLIST in agent_modes
        and NetworkMode.NO_NETWORK not in agent_modes
    ):
        surfaces.append(agent_config.extra_allowed_hosts)
    if not surfaces:
        return None

    for hosts in surfaces:
        if host not in hosts:
            hosts.append(host)
    return host
