"""Bundle backend: contract round-trip, task materialization, trial config."""

import asyncio
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from harbor.trial.queue import TrialQueue
from pydantic import ValidationError

from osmosis_ai.packaging import build_bundle
from osmosis_ai.rollout.backend.harbor.backend import (
    CredentialScrubError,
    HarborBackend,
)
from osmosis_ai.rollout.backend.harbor.tasks import (
    SDK_REQUIREMENTS_FILENAME,
    HarborTask,
    TaskMode,
    patch_dockerfile_with_sdk,
    venv_or_fallback_script,
)
from osmosis_ai.rollout.backend.harbor.trial import PendingTrial
from osmosis_ai.rollout.container.files import ContainerInput, ContainerResult
from osmosis_ai.rollout.types import (
    ExecutionOutcome,
    ExecutionRequest,
    RolloutErrorCategory,
    RolloutSample,
    RolloutStatus,
)
from osmosis_ai.rollout.types.output import AgentWorkflowOutput, coerce_output

PYPROJECT = """\
[project]
name = "bench"
version = "0.1.0"
dependencies = []

[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
include = ["bench*"]
"""


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    code_dir = tmp_path_factory.mktemp("harness") / "project"
    package = code_dir / "bench"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "solver.py").write_text("class W: pass\nclass G: pass\n")
    (code_dir / "pyproject.toml").write_text(PYPROJECT)
    return build_bundle(
        code_dir,
        workflow="bench.solver:W",
        grader="bench.solver:G",
        bundles_dir=tmp_path_factory.mktemp("bundles"),
    )


@pytest.fixture
def template_task(tmp_path):
    task = tmp_path / "template-task"
    (task / "environment").mkdir(parents=True)
    (task / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
    (task / "task.toml").write_text('[task]\nname = "template-task"\n')
    return task


def request_for(prompt=None, metadata=None) -> ExecutionRequest:
    return ExecutionRequest(id="r1", prompt=prompt or [], metadata=metadata)


class TestPublicSurface:
    """`HarborBackend` names the bundle backend as of v0.3."""

    def test_package_exports(self):
        import osmosis_ai.rollout.backend.harbor as harbor_package

        assert harbor_package.__all__ == ["HarborBackend", "TaskMode"]
        assert harbor_package.HarborBackend is HarborBackend

    def test_health_identifies_the_backend(self, template_task):
        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            agent="terminus-2",
        )

        assert backend.health()["backend"] == "harbor"
        assert backend.health()["chat_endpoint"]["environment"] == "docker"

    def test_backends_report_their_own_agent_start(self):
        """Otherwise the server stamps at execute() entry, before sandbox setup."""
        from osmosis_ai.rollout.backend.harbor.source import SourceHarborBackend

        assert HarborBackend.reports_agent_start is True
        assert SourceHarborBackend.reports_agent_start is True

    @pytest.mark.parametrize("rollout_id", ["run:1", "run\n1", "run\x7f1", "run\x851"])
    async def test_unsafe_evidence_ids_fail_before_harbor_work(
        self, template_task, rollout_id, monkeypatch
    ):
        from unittest.mock import AsyncMock

        queue = TrialQueue(n_concurrent=1)
        submit = AsyncMock()
        monkeypatch.setattr(queue, "submit", submit)
        backend = HarborBackend(
            orchestrator=queue, tasks_dir=template_task, agent="terminus-2"
        )
        with pytest.raises(ValueError, match="safe relative path"):
            await backend.execute(ExecutionRequest(id=rollout_id, prompt=[]))
        submit.assert_not_awaited()
        assert not backend.pending

    @pytest.mark.parametrize(
        ("environment_type", "host_system", "requires_public_url"),
        [
            ("docker", "Darwin", False),
            ("docker", "Linux", True),
            ("singularity", "Linux", False),
            ("daytona", "Darwin", True),
            ("daytona", "Linux", True),
        ],
    )
    def test_health_reports_chat_endpoint_reachability(
        self,
        template_task,
        monkeypatch,
        environment_type,
        host_system,
        requires_public_url,
    ):
        from harbor.models.environment_type import EnvironmentType
        from harbor.models.trial.config import EnvironmentConfig

        from osmosis_ai.rollout.backend.harbor import environment as environment_module

        monkeypatch.setattr(environment_module.platform, "system", lambda: host_system)
        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            agent="terminus-2",
            environment_config=EnvironmentConfig(
                type=EnvironmentType(environment_type)
            ),
        )

        assert backend.health()["chat_endpoint"] == {
            "environment": environment_type,
            "requires_public_url": requires_public_url,
        }

    def test_oracle_never_requires_a_public_chat_endpoint(self, template_task):
        from harbor.models.environment_type import EnvironmentType
        from harbor.models.trial.config import EnvironmentConfig

        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            agent="oracle",
            environment_config=EnvironmentConfig(type=EnvironmentType.DAYTONA),
        )

        assert backend.health()["chat_endpoint"] == {
            "environment": "daytona",
            "requires_public_url": False,
        }


class TestContract:
    def test_spec_round_trip(self, tmp_path):
        container_input = ContainerInput(
            rollout_id="r1",
            prompt=[{"role": "user", "content": "hi"}],
            label="4",
            metadata={"k": 1},
            chat_completions_url="http://x/v1",
            api_key="secret",
        )
        container_input.write(tmp_path / "input.json")
        assert ContainerInput.read(tmp_path / "input.json") == container_input

    def test_result_round_trip(self, tmp_path):
        output = AgentWorkflowOutput(
            messages=[{"role": "assistant", "content": "y"}],
            metrics={"turns": 1.0},
        )
        result = ContainerResult(status=RolloutStatus.SUCCESS, output=output)
        result.write(tmp_path / "result.json")
        loaded = ContainerResult.read(tmp_path / "result.json")
        assert loaded.status == RolloutStatus.SUCCESS
        assert loaded.output is not None
        assert loaded.output.messages == output.messages
        assert loaded.output.metrics == {"turns": 1.0}


class TestAgentWorkflowOutput:
    def test_coerce_none_passes_through(self):
        assert coerce_output(None) is None

    def test_coerce_messages_becomes_the_output_messages(self):
        messages = [{"role": "assistant", "content": "hi"}]
        output = coerce_output(messages)
        assert output is not None
        assert output.messages == messages

    def test_coerce_output_object_is_revalidated(self):
        output = AgentWorkflowOutput(messages=[])
        assert coerce_output(output) == output

    def test_v2_samples_field_rejected_by_model(self):
        """One rollout carries one sample: the v2 named mapping is gone."""
        with pytest.raises(ValidationError) as exc_info:
            AgentWorkflowOutput.model_validate({"samples": {"default": []}})
        error = exc_info.value.errors()[0]
        assert error["type"] == "extra_forbidden"
        assert error["loc"] == ("samples",)

    def test_unknown_fields_rejected_by_model(self):
        with pytest.raises(ValidationError) as exc_info:
            AgentWorkflowOutput.model_validate({"message": [], "metric": {}})
        assert {error["type"] for error in exc_info.value.errors()} == {
            "extra_forbidden"
        }
        assert {error["loc"] for error in exc_info.value.errors()} == {
            ("message",),
            ("metric",),
        }

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_metrics_rejected_by_model(self, value):
        with pytest.raises(ValidationError) as exc_info:
            AgentWorkflowOutput(metrics={"score": value})
        error = exc_info.value.errors()[0]
        assert error["type"] == "finite_number"
        assert error["loc"] == ("metrics", "score")

    def test_coerce_rejects_mutated_non_finite_metrics(self):
        output = AgentWorkflowOutput(metrics={"score": 1.0})
        output.metrics["score"] = float("inf")

        with pytest.raises(ValidationError) as exc_info:
            coerce_output(output)
        error = exc_info.value.errors()[0]
        assert error["type"] == "finite_number"
        assert error["loc"] == ("metrics", "score")

    def test_container_result_rejects_mutated_non_finite_metrics(self):
        output = AgentWorkflowOutput(metrics={"score": 1.0})
        output.metrics["score"] = float("inf")

        with pytest.raises(ValidationError) as exc_info:
            ContainerResult(status=RolloutStatus.SUCCESS, output=output)
        error = exc_info.value.errors()[0]
        assert error["type"] == "finite_number"
        assert error["loc"] == ("output", "metrics", "score")

    def test_coerce_rejects_other_types(self):
        import pytest as pytest_module

        with pytest_module.raises(TypeError, match="run\\(\\) must return"):
            coerce_output("a string")

    def test_empty_output_has_no_messages(self):
        assert AgentWorkflowOutput().messages is None


class TestHarborTask:
    def test_template_writes_prompt_and_input(self, template_task, tmp_path):
        prompt = [{"role": "user", "content": "solve"}]
        container_input = ContainerInput(rollout_id="r1", prompt=prompt)

        task_dir = HarborTask(template_task).materialize(
            tmp_path / "r1", container_input
        )

        assert json.loads((task_dir / "instruction.md").read_text()) == prompt
        assert ContainerInput.read(task_dir / "container_input.json") == container_input
        assert (task_dir / "environment" / "Dockerfile").exists()

    def test_without_prompt_or_instruction_rejected(self, template_task, tmp_path):
        with pytest.raises(ValueError, match="no instruction"):
            HarborTask(template_task).materialize(
                tmp_path / "r1", ContainerInput(rollout_id="r1")
            )

    def test_grader_script_generates_test_sh(self, template_task, tmp_path):
        prompt = [{"role": "user", "content": "x"}]
        task_dir = HarborTask(template_task).materialize(
            tmp_path / "r1",
            ContainerInput(rollout_id="r1", prompt=prompt, label="42"),
            grader_script="bench-grade",
        )
        assert "bench-grade" in (task_dir / "tests" / "test.sh").read_text()
        staged = ContainerInput.read(task_dir / "tests" / "container_input.json")
        assert staged.label == "42"

    def test_task_native_tests_win(self, template_task, tmp_path):
        (template_task / "tests").mkdir()
        (template_task / "tests" / "test.sh").write_text("#!/bin/bash\nnative\n")
        prompt = [{"role": "user", "content": "x"}]
        task_dir = HarborTask(template_task).materialize(
            tmp_path / "r1",
            ContainerInput(rollout_id="r1", prompt=prompt),
            grader_script="bench-grade",
        )
        assert "native" in (task_dir / "tests" / "test.sh").read_text()

    def test_from_dataset_routes_by_task_id(self, tmp_path):
        root = tmp_path / "dataset"
        task = root / "task-a"
        (task / "environment").mkdir(parents=True)
        (task / "instruction.md").write_text("fix the bug")

        task_dir = HarborTask.from_dataset(root, "task-a").materialize(
            tmp_path / "r1", ContainerInput(rollout_id="r1")
        )
        assert (task_dir / "instruction.md").read_text() == "fix the bug"

    def test_from_dataset_rejects_traversal_and_unknown_ids(self, tmp_path):
        root = tmp_path / "dataset"
        root.mkdir()
        with pytest.raises(ValueError, match="unknown harbor task id"):
            HarborTask.from_dataset(root, "../../etc")
        with pytest.raises(ValueError, match="unknown harbor task id"):
            HarborTask.from_dataset(root, "nope")

    def test_materialize_rejects_file_symlinks(self, template_task, tmp_path):
        # copytree dereferences links, so environment/leak -> /host/secret
        # would land the host bytes inside the sandbox build context.
        secret = tmp_path / "host-secret"
        secret.write_text("HOST-ONLY-BYTES")
        (template_task / "environment" / "leak").symlink_to(secret)

        with pytest.raises(ValueError, match="symlink"):
            HarborTask(template_task).materialize(
                tmp_path / "r1",
                ContainerInput(
                    rollout_id="r1", prompt=[{"role": "user", "content": "x"}]
                ),
            )

    def test_materialize_rejects_directory_and_broken_symlinks(
        self, template_task, tmp_path
    ):
        outside = tmp_path / "outside"
        outside.mkdir()
        (template_task / "environment" / "dir-link").symlink_to(
            outside, target_is_directory=True
        )
        with pytest.raises(ValueError, match="symlink"):
            HarborTask(template_task).materialize(
                tmp_path / "r1",
                ContainerInput(
                    rollout_id="r1", prompt=[{"role": "user", "content": "x"}]
                ),
            )

        (template_task / "environment" / "dir-link").unlink()
        (template_task / "environment" / "dangling").symlink_to(
            tmp_path / "does-not-exist"
        )
        with pytest.raises(ValueError, match="symlink"):
            HarborTask(template_task).materialize(
                tmp_path / "r2",
                ContainerInput(
                    rollout_id="r2", prompt=[{"role": "user", "content": "x"}]
                ),
            )


class TestHarnessAgentLabelStrip:
    async def test_agent_phase_copy_has_no_label(self, tmp_path):
        from osmosis_ai.rollout.backend.harbor.harness_agent import (
            OsmosisHarnessInstalledAgent,
        )

        agent = OsmosisHarnessInstalledAgent.__new__(OsmosisHarnessInstalledAgent)
        agent.logs_dir = tmp_path / "logs"
        agent.logs_dir.mkdir()
        agent.input_path = tmp_path / "container_input.json"
        agent.agent_script = "bench-agent"
        agent.preview_path = None
        ContainerInput(rollout_id="r1", label="42").write(agent.input_path)

        async def fake_exec(environment, command):
            pass

        agent.exec_as_agent = fake_exec
        env = SimpleNamespace(capabilities=SimpleNamespace(mounted=True))

        await agent.run("do it", env, None)

        staged = ContainerInput.read(agent.logs_dir / "container_input.json")
        assert staged.label is None
        assert staged.prompt == [{"role": "user", "content": "do it"}]
        assert ContainerInput.read(agent.input_path).label == "42"


class TestPatchDockerfileWithSdk:
    def test_patch_appends_isolated_venv(self, tmp_path):
        env = tmp_path / "environment"
        env.mkdir()
        (env / "Dockerfile").write_text(
            "FROM builder AS build\nRUN make\n"
            'FROM python:3.12-slim\nUSER agent\nCMD ["bash"]\n'
        )
        patch_dockerfile_with_sdk(env, ["pydantic>=2", "httpx"])

        dockerfile = (env / "Dockerfile").read_text()
        reqs = (env / SDK_REQUIREMENTS_FILENAME).read_text()
        assert reqs == "pydantic>=2\nhttpx\n"
        assert "uv venv /opt/osmosis/venv" in dockerfile
        # USER root is scoped to the install; the stage's user is restored last
        assert dockerfile.rstrip().endswith("USER agent")
        assert dockerfile.index("USER root") < dockerfile.index("uv venv")

    def test_patch_without_final_user_adds_no_restore(self, tmp_path):
        env = tmp_path / "environment"
        env.mkdir()
        (env / "Dockerfile").write_text("FROM python:3.12-slim\n")
        patch_dockerfile_with_sdk(env, ["httpx"])
        assert (env / "Dockerfile").read_text().count("USER") == 1

    def test_patch_negates_dockerignore(self, tmp_path):
        env = tmp_path / "environment"
        env.mkdir()
        (env / "Dockerfile").write_text("FROM python:3.12-slim\n")
        (env / ".dockerignore").write_text("*\n")
        patch_dockerfile_with_sdk(env, ["httpx"])
        assert f"!{SDK_REQUIREMENTS_FILENAME}" in (env / ".dockerignore").read_text()

    def test_patch_requires_dockerfile(self, tmp_path):
        with pytest.raises(ValueError, match="cannot patch Dockerfile"):
            patch_dockerfile_with_sdk(tmp_path, ["httpx"])

    def test_materialize_patches_dockerfile(self, template_task, tmp_path):
        task_dir = HarborTask(template_task).materialize(
            tmp_path / "r1",
            ContainerInput(rollout_id="r1", prompt=[{"role": "user", "content": "x"}]),
            sdk_requirements=["httpx"],
        )
        assert "uv venv" in (task_dir / "environment" / "Dockerfile").read_text()
        # the source task stays pristine
        assert (
            "uv venv" not in (template_task / "environment" / "Dockerfile").read_text()
        )

    def test_materialize_skips_the_patch_for_a_prebuilt_image_task(self, tmp_path):
        task = tmp_path / "prebuilt-task"
        (task / "environment").mkdir(parents=True)
        (task / "task.toml").write_text(
            '[task]\nname = "prebuilt-task"\n\n'
            '[environment]\ndocker_image = "python:3.12-bookworm"\n'
        )
        task_dir = HarborTask(task).materialize(
            tmp_path / "r1",
            ContainerInput(rollout_id="r1", prompt=[{"role": "user", "content": "x"}]),
            sdk_requirements=["httpx"],
        )
        assert not (task_dir / "environment" / "Dockerfile").exists()

    def test_materialize_patches_a_dockerfile_even_with_a_prebuilt_image(
        self, template_task, tmp_path
    ):
        (template_task / "task.toml").write_text(
            '[task]\nname = "template-task"\n\n'
            '[environment]\ndocker_image = "python:3.12-bookworm"\n'
        )
        task_dir = HarborTask(template_task).materialize(
            tmp_path / "r1",
            ContainerInput(rollout_id="r1", prompt=[{"role": "user", "content": "x"}]),
            sdk_requirements=["httpx"],
        )
        assert "uv venv" in (task_dir / "environment" / "Dockerfile").read_text()

    def test_backend_flag_requires_bundle(self, template_task):
        with pytest.raises(ValueError, match="requires a bundle"):
            HarborBackend(
                orchestrator=TrialQueue(n_concurrent=1),
                tasks_dir=template_task,
                agent="mini-swe-agent",
                patch_dockerfile_with_sdk=True,
            )

    def test_patch_defaults_on_with_bundle(self, bundle, template_task):
        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            bundle=bundle,
        )
        assert backend.sdk_requirements is not None

    def test_patch_defaults_off_without_bundle(self, template_task):
        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            agent="mini-swe-agent",
        )
        assert backend.sdk_requirements is None

    def test_queue_capacity_bound(self, bundle, template_task):
        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            bundle=bundle,
            max_queue_depth=2,
        )
        assert backend.has_capacity()
        backend.pending = {"a": None, "b": None, "c": None}
        backend.running = 2
        assert backend.has_capacity()
        backend.running = 1
        assert not backend.has_capacity()
        assert backend.health()["max_queue_depth"] == 2

    def test_unbounded_queue_always_has_capacity(self, bundle, template_task):
        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            bundle=bundle,
        )
        backend.pending = {str(i): None for i in range(100)}
        assert backend.has_capacity()

    def test_patch_opt_out(self, bundle, template_task):
        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            bundle=bundle,
            patch_dockerfile_with_sdk=False,
        )
        assert backend.sdk_requirements is None

    def test_explicit_patch_warns_once_for_a_prebuilt_task(
        self, bundle, template_task, tmp_path, caplog
    ):
        (template_task / "environment" / "Dockerfile").unlink()
        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            bundle=bundle,
            patch_dockerfile_with_sdk=True,
        )
        task = HarborTask(template_task)
        prompt = ContainerInput(
            rollout_id="r1", prompt=[{"role": "user", "content": "x"}]
        )
        with caplog.at_level(logging.WARNING):
            backend.materialize_task(task, "r1", prompt)
            backend.materialize_task(task, "r2", prompt)
        warnings = [
            r for r in caplog.records if "Not pre-installing the SDK" in r.getMessage()
        ]
        assert len(warnings) == 1


class TestBundleBackend:
    @pytest.fixture
    def backend(self, bundle, template_task):
        return HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            bundle=bundle,
        )

    def prepare(self, backend, request):
        container_input = backend.build_input(request)
        task_dir = backend.select_task(request).materialize(
            backend.rollouts_dir / request.id,
            container_input,
            grader_script=backend.bundle.grader_script if backend.bundle else None,
        )
        return task_dir, container_input

    def test_trial_config_wires_harness_agent(self, backend):
        request = request_for([{"role": "user", "content": "x"}])
        task_dir, container_input = self.prepare(backend, request)
        config = backend.build_trial_config(task_dir, request, container_input)

        assert config.agent.import_path.endswith(":OsmosisHarnessInstalledAgent")
        assert config.agent.kwargs["agent_script"] == "bench-agent"
        assert config.agent.kwargs["bundle_path"] == str(backend.bundle.wheel)
        assert config.verifier.disable is False  # generated test.sh enables it

    def test_verifier_disabled_without_tests(self, bundle, template_task):
        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            bundle=bundle,
        )
        request = request_for([{"role": "user", "content": "x"}])
        container_input = backend.build_input(request)
        task_dir = backend.select_task(request).materialize(
            backend.rollouts_dir / request.id, container_input
        )
        config = backend.build_trial_config(task_dir, request, container_input)
        assert config.verifier.disable is True

    def test_verifier_disabled_when_grading_is_not_requested(self, backend):
        request = request_for([{"role": "user", "content": "x"}]).model_copy(
            update={"grade": False}
        )
        task_dir, container_input = self.prepare(backend, request)
        config = backend.build_trial_config(task_dir, request, container_input)

        assert config.verifier.disable is True

    def test_build_input_carries_request_fields(self, backend):
        request = ExecutionRequest(
            id="r9",
            prompt=[{"role": "user", "content": "q"}],
            label="42",
            metadata={"harbor_task_id": "t"},
        )
        container_input = backend.build_input(request)
        assert container_input.rollout_id == "r9"
        assert container_input.label == "42"
        assert container_input.metadata == {"harbor_task_id": "t"}

    def test_environment_config_cloned_per_trial(self, backend):
        request = request_for([{"role": "user", "content": "x"}])
        task_dir, container_input = self.prepare(backend, request)
        first = backend.build_trial_config(task_dir, request, container_input)
        second = backend.build_trial_config(task_dir, request, container_input)
        assert first.environment is not second.environment
        assert first.environment is not backend.environment_config

    async def test_execute_preserves_subclass_hooks_and_isolates_previews(
        self, bundle, template_task, tmp_path
    ):
        from osmosis_ai.rollout.context import RolloutContext

        ready = asyncio.Barrier(3)
        submitted = {}

        class CustomBackend(HarborBackend):
            async def resolve_task(self, request):
                await ready.wait()
                return await super().resolve_task(request)

            def build_trial_config(
                self, task_dir, request, container_input, agent_config=None
            ):
                config = super().build_trial_config(
                    task_dir, request, container_input, agent_config
                )
                config.verifier.env["CUSTOM_VERIFIER"] = request.id
                return config

            def build_agent_config(self, task_dir, container_input):
                config = super().build_agent_config(task_dir, container_input)
                config.env["CUSTOM_AGENT"] = container_input.rollout_id
                return config

            def harness_agent_config(self, task_dir):
                config = super().harness_agent_config(task_dir)
                config.env["CUSTOM_HARNESS"] = "kept"
                return config

        async def run(queue, config):
            submitted[config.trial_name] = config
            result = trial_result(
                agent_result=SimpleNamespace(
                    metadata=ContainerResult(
                        status=RolloutStatus.SUCCESS,
                        output=AgentWorkflowOutput(
                            messages=[{"role": "assistant", "content": "done"}]
                        ),
                    ).model_dump(mode="json")
                )
            )
            await queue.fire("end", SimpleNamespace(config=config, result=result))
            return result

        backend = CustomBackend(
            orchestrator=FakeQueue(run),
            tasks_dir=template_task,
            bundle=bundle,
            trials_dir=tmp_path / "trials",
        )
        backend.rollouts_dir = tmp_path / "rollouts"
        backend.artifact_root = tmp_path / "artifacts"
        previews = {
            "first": tmp_path / "first.json",
            "second": tmp_path / "second.json",
            "disabled": None,
        }

        async def execute(rollout_id, preview_path):
            with RolloutContext(
                rollout_id=rollout_id,
                chat_completions_url="https://trainer.example/v1",
                preview_path=preview_path,
            ):
                return await backend.execute(
                    ExecutionRequest(
                        id=rollout_id,
                        prompt=[{"role": "user", "content": "go"}],
                        grade=False,
                    )
                )

        outcomes = await asyncio.wait_for(
            asyncio.gather(*(execute(key, path) for key, path in previews.items())),
            timeout=5,
        )
        assert [outcome.result.err_message for outcome in outcomes] == [None] * 3
        assert all(
            outcome.result.status == RolloutStatus.SUCCESS for outcome in outcomes
        )
        for rollout_id, preview_path in previews.items():
            config = submitted[f"trial-{rollout_id}"]
            assert config.agent.env["CUSTOM_AGENT"] == rollout_id
            assert config.agent.env["CUSTOM_HARNESS"] == "kept"
            assert config.verifier.env["CUSTOM_VERIFIER"] == rollout_id
            assert config.agent.kwargs.get("_osmosis_preview_path") == (
                str(preview_path) if preview_path else None
            )


class TestNativeAgents:
    def backend_for(self, agent, template_task, **kwargs):
        return HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            agent=agent,
            **kwargs,
        )

    def test_unknown_native_agent_rejected(self, template_task):
        with pytest.raises(ValueError, match="unknown native agent"):
            self.backend_for("claude-code", template_task)

    @pytest.mark.parametrize(
        ("prompt", "instruction"),
        [
            (
                [{"role": "user", "content": "计算 2 * 3\nKeep precision."}],
                "计算 2 * 3\nKeep precision.",
            ),
            (
                [{"role": "user", "content": "repair \ud800 and \udfff text"}],
                r"repair \ud800 and \udfff text",
            ),
            (
                [
                    {"role": "system", "content": "Return #### <answer>."},
                    {"role": "user", "content": "2 * 3"},
                ],
                "Return #### <answer>.\n\n2 * 3",
            ),
        ],
    )
    def test_native_template_renders_task_text(
        self, template_task, prompt, instruction
    ):
        backend = self.backend_for("opencode", template_task)
        request = request_for(prompt)
        container_input = backend.build_input(request)
        task_dir = backend.materialize_task(
            backend.select_task(request), request.id, container_input
        )

        assert (task_dir / "instruction.md").read_text() == instruction
        assert container_input.prompt == prompt

    @pytest.mark.parametrize(
        "prompt",
        [
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/image.png"},
                        }
                    ],
                }
            ],
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "multiply", "arguments": "{}"},
                        }
                    ],
                }
            ],
            [{"role": "user", "content": "solve", "name": "Alice"}],
        ],
    )
    def test_native_template_preserves_structured_prompts(self, template_task, prompt):
        backend = self.backend_for("opencode", template_task)
        request = request_for(prompt)
        container_input = backend.build_input(request)
        task_dir = backend.materialize_task(
            backend.select_task(request), request.id, container_input
        )

        assert json.loads((task_dir / "instruction.md").read_text()) == prompt

    def test_env_wired_agent_receives_endpoint(self, template_task):
        backend = self.backend_for("mini-swe-agent", template_task)
        container_input = ContainerInput(
            rollout_id="r1",
            chat_completions_url="http://trainer:30000/sessions/abc/v1",
            api_key="k",
        )
        config = backend.build_agent_config(template_task, container_input)

        assert config.name == "mini-swe-agent"
        assert config.env["OPENAI_API_BASE"] == "http://trainer:30000/sessions/abc/v1"
        assert config.env["OPENAI_API_KEY"] == "k"
        assert config.env["MSWEA_COST_TRACKING"] == "ignore_errors"

    def test_kwargs_wired_agent_receives_endpoint(self, template_task):
        backend = self.backend_for("terminus-2", template_task, model_name="openai/m")
        container_input = ContainerInput(
            rollout_id="r1", chat_completions_url="http://t/v1", api_key="rk-1"
        )
        config = backend.build_agent_config(template_task, container_input)

        assert config.name == "terminus-2"
        assert config.model_name == "openai/m"
        assert config.kwargs["api_base"] == "http://t/v1"
        assert config.kwargs["enable_summarize"] is False
        # Terminus-2 ignores a top-level api_key; it must ride in llm_kwargs.
        assert "api_key" not in config.kwargs
        assert config.kwargs["llm_kwargs"] == {"api_key": "rk-1"}

    def test_native_without_grader_needs_no_bundle(self, template_task):
        backend = self.backend_for("mini-swe-agent", template_task)
        assert backend.bundle is None

    @pytest.mark.parametrize(
        "agent_name", ["terminus-2", "mini-swe-agent", "opencode", "pi"]
    )
    @pytest.mark.parametrize("preview_enabled", [False, True])
    def test_native_preview_config_uses_only_the_trusted_path(
        self, template_task, tmp_path, monkeypatch, agent_name, preview_enabled
    ):
        from harbor.agents.factory import AgentFactory
        from harbor.models.agent.name import AgentName

        from osmosis_ai.rollout.context import RolloutContext

        monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        native_class = AgentFactory.get_agent_class(AgentName(agent_name))
        init = native_class.__init__
        received = {}

        def record_init(self, *args, **kwargs):
            received.update(kwargs)
            init(self, *args, **kwargs)

        monkeypatch.setattr(native_class, "__init__", record_init)
        if agent_name == "terminus-2":
            monkeypatch.setattr(native_class, "_init_llm", lambda self, **kw: object())
        overrides = {"_osmosis_preview_path": str(tmp_path / "untrusted.json")}
        backend = self.backend_for(
            agent_name,
            template_task,
            model_name="openai/student",
            native_agent_kwargs=overrides,
            agent_setup_timeout_sec=17,
        )
        preview_path = tmp_path / "trajectory.partial.json"
        with RolloutContext(preview_path=preview_path if preview_enabled else None):
            config = backend.build_trial_config(
                template_task,
                ExecutionRequest(id="r1", prompt=[]),
                ContainerInput(
                    rollout_id="r1", chat_completions_url="http://t/v1", api_key="k"
                ),
            ).agent
        agent = AgentFactory.create_agent_from_config(config, tmp_path / "logs")

        assert isinstance(agent, native_class)
        assert agent.name() == agent_name
        assert received["override_setup_timeout_sec"] == 17
        assert agent.model_name == (
            "osmosis-rollout/student" if agent_name == "opencode" else "openai/student"
        )
        if preview_enabled:
            assert type(agent) is not native_class
            assert config.name is None
            assert config.kwargs["_osmosis_preview_path"] == str(preview_path)
        else:
            assert type(agent) is native_class
            assert config.name == agent_name
            assert config.import_path is None
            assert "_osmosis_preview_path" not in config.kwargs
        assert overrides == {"_osmosis_preview_path": str(tmp_path / "untrusted.json")}

    def test_opencode_uses_session_endpoint_in_native_harbor_agent(
        self, template_task, tmp_path
    ):
        from harbor.agents.factory import AgentFactory

        overrides = {
            "version": "1.18.27",
            "opencode_config": {
                "compaction": {"auto": True},
                "provider": {
                    "openai": {
                        "npm": "@ai-sdk/openai",
                        "options": {"baseURL": "https://wrong.example/v1"},
                        "models": {"student": {"limit": {"context": 131072}}},
                    }
                },
            },
        }
        backend = self.backend_for(
            "opencode",
            template_task,
            model_name="openai/student",
            native_agent_kwargs=overrides,
        )
        configs = [
            backend.build_agent_config(
                template_task,
                ContainerInput(
                    rollout_id=name,
                    chat_completions_url=f"https://trainer/sessions/{name}/v1",
                    api_key=f"key-{name}",
                ),
            )
            for name in ("first", "second")
        ]
        first = AgentFactory.create_agent_from_config(configs[0], tmp_path / "logs")
        second = AgentFactory.create_agent_from_config(
            configs[1], tmp_path / "logs-second"
        )
        command = first._build_register_config_command()
        second_command = second._build_register_config_command()
        assert "https://trainer/sessions/second/v1" in second_command
        assert "https://trainer/sessions/first/v1" not in second_command
        assert second._extra_env["OPENAI_API_KEY"] == "key-second"
        assert "key-second" not in second_command
        assert "https://trainer/sessions/first/v1" in command
        assert "@ai-sdk/openai-compatible" in command
        assert configs[0].model_name == "osmosis-rollout/student"
        providers = configs[0].kwargs["opencode_config"]["provider"]
        assert "openai" not in providers
        assert providers["osmosis-rollout"]["models"]["student"]["limit"] == {
            "context": 131072
        }
        assert "131072" in command
        assert "key-first" not in command  # key stays in the agent environment
        # Trial applies the explicit environment to every sandbox command;
        # custom providers do not infer OPENAI_API_KEY in model_connection.
        assert first._extra_env["OPENAI_API_KEY"] == "key-first"
        assert configs[0].kwargs["opencode_config"]["compaction"] == {
            "auto": False,
            "prune": False,
        }
        assert "second" not in command
        assert overrides["opencode_config"]["compaction"]["auto"] is True
        assert (
            overrides["opencode_config"]["provider"]["openai"]["options"]["baseURL"]
            == "https://wrong.example/v1"
        )

    @pytest.mark.parametrize("agent", ["opencode", "pi", "mini-swe-agent"])
    def test_prewarm_preserves_native_version_without_rollout_credentials(
        self, template_task, agent
    ):
        backend = self.backend_for(
            agent,
            template_task,
            native_agent_kwargs={"version": "1.2.3", "custom": {"value": 1}},
        )
        config = backend.prewarm_agent_config(template_task)
        assert config.kwargs["version"] == "1.2.3"
        assert "OPENAI_API_KEY" not in config.env
        assert "OPENAI_BASE_URL" not in config.env
        config.kwargs["custom"]["value"] = 2
        assert backend.native_agent_kwargs["custom"]["value"] == 1

    @pytest.mark.parametrize(
        "model",
        [
            None,
            False,
            0,
            0.0,
            "",
            [],
            {},
            42,
            True,
            ["openai/student"],
            {"model": "student"},
            "student",
            "/student",
            "openai/",
        ],
    )
    @pytest.mark.parametrize("agent_name", ["opencode", "pi"])
    def test_opencode_rejects_invalid_model_metadata(
        self, template_task, model, agent_name
    ):
        backend = self.backend_for(agent_name, template_task)
        with pytest.raises(ValueError, match="must have the form provider/model"):
            backend.build_agent_config(
                template_task,
                ContainerInput(
                    rollout_id="r1",
                    chat_completions_url="https://trainer/sessions/r1/v1",
                    metadata={"harbor_model": model},
                ),
            )

    async def test_pi_uses_session_endpoint_and_disables_compaction(
        self, template_task, tmp_path
    ):
        import subprocess
        from unittest.mock import AsyncMock, MagicMock

        from harbor.agents.factory import AgentFactory
        from harbor.environments.opensandbox import OpenSandboxEnvironment
        from harbor.models.agent.context import AgentContext

        backend = self.backend_for(
            "pi",
            template_task,
            model_name="gemini/gemini-2.5-flash",
        )
        config = backend.build_agent_config(
            template_task,
            ContainerInput(
                rollout_id="r1",
                chat_completions_url="https://trainer/sessions/r1/v1",
                api_key="key-r1",
            ),
        )
        assert config.model_name == "openai/gemini-2.5-flash"
        assert config.kwargs["model_api"] == "openai-completions"
        assert config.env["OPENAI_API_KEY"] == "key-r1"
        assert config.env["OPENAI_BASE_URL"] == "https://trainer/sessions/r1/v1"
        assert config.env["OPENAI_API_BASE"] == "https://trainer/sessions/r1/v1"

        agent = AgentFactory.create_agent_from_config(config, tmp_path / "logs")
        uploaded = {}

        async def record_upload(environment, *, content, remote_path, filename):
            uploaded[remote_path] = (
                json.loads(content) if remote_path.endswith(".json") else content
            )

        agent._upload_config_text = record_upload
        sandbox = MagicMock(spec=OpenSandboxEnvironment)
        sandbox.exec = AsyncMock(
            return_value=SimpleNamespace(return_code=0, stdout="", stderr="")
        )
        await agent.run(
            "Execute the required plan using real OpenCode subagents.\n\n"
            'Your first action must be native `task` calls with `subagent_type="general"`, '
            "one fresh child per plan step. Omit `task_id`; never reuse a child.",
            sandbox,
            AgentContext(),
        )

        models_cfg = uploaded["/tmp/harbor-pi-agent/models.json"]["providers"][
            "harbor-endpoint"
        ]
        assert models_cfg["baseUrl"] == "https://trainer/sessions/r1/v1"
        assert models_cfg["apiKey"] == "$OPENAI_API_KEY"
        assert models_cfg["api"] == "openai-completions"
        assert models_cfg["compat"] == {
            "supportsStore": False,
            "supportsDeveloperRole": False,
            "maxTokensField": "max_tokens",
        }
        assert uploaded["/tmp/harbor-pi-agent/settings.json"] == {
            "compaction": {"enabled": False}
        }
        for name in ("general", "worker"):
            agent_md = uploaded[f"/tmp/harbor-pi-agent/agents/{name}.md"]
            assert f"name: {name}\n" in agent_md
            assert "\nmodel:" not in agent_md
        run_cmd = sandbox.exec.await_args_list[-1].kwargs["command"]
        assert "real Pi subagents" in run_cmd
        assert 'native `subagent` tool calls with `agent="general"`' in run_cmd

        # Exercise the pipeline emitted by this installed Harbor version. A noisy
        # tool must not bury the last completed message or change Pi's exit code.
        events = tmp_path / "events.jsonl"
        progress = (
            json.dumps(
                {"type": "tool_execution_update", "partial": "x" * 8192}
            ).encode()
            + b"\n"
        )
        final_event = (
            b'{"type":"message_end","message":{"role":"assistant","content":"done"}}\n'
        )
        with events.open("wb") as stream:
            for _ in range(1100):
                stream.write(progress)
            stream.write(final_event + b"last failure detail\n")
        (tmp_path / ".nvm").mkdir()
        (tmp_path / ".nvm/nvm.sh").touch()
        agent.logs_dir.mkdir(exist_ok=True)
        completed = subprocess.run(
            [
                "bash",
                "-c",
                'pi() { cat "$EVENTS"; return 7; }\n'
                + run_cmd.replace("/logs/agent", str(agent.logs_dir)),
            ],
            env={**os.environ, "HOME": str(tmp_path), "EVENTS": str(events)},
            capture_output=True,
        )
        assert completed.returncode == 7
        assert len(completed.stdout) == 16384
        assert completed.stdout.endswith(b"last failure detail\n")
        transcript = (agent.logs_dir / "pi.txt").read_bytes()
        assert len(transcript) < 8 * 1024 * 1024 + 256
        assert b"Additional Pi diagnostic output omitted" in transcript
        assert final_event in transcript

        session_dir = agent.logs_dir / "pi" / "sessions"
        session_dir.mkdir(parents=True, exist_ok=True)
        (session_dir / "session-1.jsonl").write_text(
            "\n".join(
                json.dumps(ev)
                for ev in [
                    {"type": "session", "id": "pi-sess-1"},
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "toolCall",
                                    "id": "call-1",
                                    "name": "subagent",
                                    "arguments": {"agent": "general", "task": "step"},
                                }
                            ],
                            "usage": {"input": 10, "output": 5, "totalTokens": 15},
                        },
                    },
                    {
                        "type": "message",
                        "message": {
                            "role": "toolResult",
                            "toolCallId": "call-1",
                            "toolName": "subagent",
                            "content": [{"type": "text", "text": "done"}],
                            "details": {
                                "results": [
                                    {
                                        "usage": {
                                            "input": 20,
                                            "output": 8,
                                            "totalTokens": 28,
                                        }
                                    }
                                ]
                            },
                        },
                    },
                ]
            )
        )
        ctx = AgentContext()
        agent.populate_context_post_run(ctx)
        traj = json.loads((agent.logs_dir / "trajectory.json").read_text())
        assert traj["session_id"] == "pi-sess-1"
        assert traj["final_metrics"]["total_prompt_tokens"] == 30
        assert traj["final_metrics"]["total_completion_tokens"] == 13
        assert ctx.n_input_tokens == 30
        assert ctx.n_output_tokens == 13

    async def test_pi_trajectory_and_preview_edge_cases(self, template_task, tmp_path):
        from harbor.agents.factory import AgentFactory
        from harbor.models.agent.context import AgentContext

        from osmosis_ai.rollout.backend.harbor import preview_agents

        backend = self.backend_for(
            "pi", template_task, model_name="gemini/gemini-3.8-flash"
        )
        config = backend.build_agent_config(
            template_task,
            ContainerInput(
                rollout_id="r1",
                chat_completions_url="https://trainer/sessions/r1/v1",
                api_key="key-r1",
            ),
        )
        agent = AgentFactory.create_agent_from_config(config, tmp_path / "logs")
        session_dir = agent.logs_dir / "pi" / "sessions"
        session_dir.mkdir(parents=True, exist_ok=True)

        # 1. Multiple chronological session files + model_change + empty error turn + mixed message_end ignored
        s1 = session_dir / "01-first.jsonl"
        s2 = session_dir / "02-second.jsonl"
        s1.write_text(
            "\n".join(
                json.dumps(ev)
                for ev in [
                    {"type": "session", "id": "sess-root"},
                    {
                        "type": "model_change",
                        "provider": "harbor-endpoint",
                        "modelId": "gemini-3.8-flash",
                    },
                    {
                        "type": "message",
                        "timestamp": "2026-11-05T00:00:00Z",
                        "message": {"role": "user", "content": "multiply 6 and 7"},
                    },
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "stopReason": "error",
                            "content": [],
                        },
                    },
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": [
                                {"type": "thinking", "thinking": "calling bash"},
                                {
                                    "type": "toolCall",
                                    "id": "tc-1",
                                    "name": "bash",
                                    "arguments": {"command": "echo 42"},
                                },
                            ],
                            "usage": {
                                "input": 12,
                                "output": 4,
                                "cacheRead": 3,
                                "cacheWrite": 1,
                                "reasoning": 2,
                                "totalTokens": 20,
                                "cost": {"total": 0.005},
                            },
                        },
                    },
                    # Mixed stream event inside session file must be ignored to prevent double-counting.
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "duplicate"}],
                            "usage": {"input": 999, "output": 999, "totalTokens": 1998},
                        },
                    },
                ]
            )
        )
        os.utime(s1, ns=(1_000_000_000, 1_000_000_000))
        s2.write_text(
            "\n".join(
                json.dumps(ev)
                for ev in [
                    {"type": "session", "id": "sess-resumed"},
                    {
                        "type": "message",
                        "message": {
                            "role": "toolResult",
                            "toolCallId": "tc-1",
                            "toolName": "bash",
                            "content": [{"type": "text", "text": "42\n"}],
                        },
                    },
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "#### 42"}],
                            "usage": {
                                "input": 18,
                                "output": 2,
                                "totalTokens": 20,
                                "cost": {"total": 0.002},
                            },
                        },
                    },
                ]
            )
        )
        os.utime(s2, ns=(2_000_000_000, 2_000_000_000))

        ctx = AgentContext()
        agent.populate_context_post_run(ctx)
        traj = json.loads((agent.logs_dir / "trajectory.json").read_text())
        assert traj["session_id"] == "sess-root"
        assert traj["agent"]["model_name"] == "harbor-endpoint/gemini-3.8-flash"
        assert len(traj["steps"]) == 3
        assert traj["steps"][1]["reasoning_content"] == "calling bash"
        assert traj["steps"][1]["observation"]["results"][0]["content"] == "42"
        assert traj["final_metrics"]["total_prompt_tokens"] == (12 + 3 + 1) + 18
        assert traj["final_metrics"]["total_completion_tokens"] == 4 + 2
        assert traj["final_metrics"]["total_cached_tokens"] == 3
        assert traj["final_metrics"]["total_cost_usd"] == pytest.approx(0.007)
        assert ctx.n_input_tokens == 34
        assert ctx.n_output_tokens == 6
        assert ctx.n_cache_tokens == 3
        assert ctx.cost_usd == pytest.approx(0.007)

        # 2. Existing trajectory.json is preserved if already written before hook runs
        (agent.logs_dir / "trajectory.json").write_text('{"preserved": true}')
        agent.populate_context_post_run(AgentContext())
        assert json.loads((agent.logs_dir / "trajectory.json").read_text()) == {
            "preserved": True
        }

        # 3. Stream mode (pi.txt + _PreviewPi) with legacy tool_result_end and truncated tail
        stream_bytes = (
            b"\n".join(
                json.dumps(ev).encode()
                for ev in [
                    {"type": "session", "id": "stream-sess"},
                    {
                        "type": "message_end",
                        "message": {
                            "role": "user",
                            "content": [{"type": "text", "text": "task"}],
                        },
                    },
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "toolCall",
                                    "id": "tc-stream",
                                    "name": "bash",
                                    "arguments": {"command": "pwd"},
                                }
                            ],
                            "usage": {"input": 5, "output": 3, "totalTokens": 8},
                        },
                    },
                    {
                        "type": "tool_result_end",
                        "message": {
                            "role": "toolResult",
                            "toolCallId": "tc-stream",
                            "toolName": "bash",
                            "content": "/workspace",
                            "isError": False,
                        },
                    },
                ]
            )
            + b'\n{"type": "message_end", "message": {"unterminated'
        )

        async def fake_snapshot(*_args):
            return stream_bytes

        preview_agent = preview_agents._PreviewPi(
            logs_dir=tmp_path / "preview-logs",
            model_name="openai/Qwen3-4B",
            _osmosis_preview_path=str(tmp_path / "preview.json"),
        )
        orig_read = preview_agents.read_remote_snapshot
        preview_agents.read_remote_snapshot = fake_snapshot
        try:
            doc = await preview_agent._capture_preview(object(), tmp_path / "snap")
        finally:
            preview_agents.read_remote_snapshot = orig_read
        assert doc is not None
        assert doc["session_id"] == "stream-sess"
        assert len(doc["steps"]) == 2
        assert doc["steps"][1]["observation"]["results"][0]["content"] == "/workspace"

    def test_opencode_preserves_existing_private_provider_configuration(
        self, template_task, tmp_path
    ):
        from harbor.agents.factory import AgentFactory

        providers = {
            "openai": {"models": {"student": {"limit": {"context": 131072}}}},
            "osmosis-rollout": {"models": {"other": {"limit": {"context": 8192}}}},
            "osmosis-rollout-1": {"options": {"baseURL": "https://other.example/v1"}},
        }
        backend = self.backend_for(
            "opencode",
            template_task,
            model_name="openai/student",
            native_agent_kwargs={"opencode_config": {"provider": providers}},
        )
        config = backend.build_agent_config(
            template_task,
            ContainerInput(
                rollout_id="r1",
                chat_completions_url="https://trainer/sessions/r1/v1",
            ),
        )
        configured = config.kwargs["opencode_config"]["provider"]
        assert config.model_name == "osmosis-rollout-2/student"
        for name in ("osmosis-rollout", "osmosis-rollout-1"):
            assert configured[name] == providers[name]
        assert (
            configured["osmosis-rollout-2"]["models"] == providers["openai"]["models"]
        )
        agent = AgentFactory.create_agent_from_config(config, tmp_path / "logs")
        command = agent._build_register_config_command()
        assert '"osmosis-rollout-2"' in command
        assert "https://trainer/sessions/r1/v1" in command
        assert "osmosis-rollout-2" not in providers
        assert "openai" in providers

    def test_native_agent_kwargs_merge_into_native_config(self, template_task):
        backend = self.backend_for(
            "mini-swe-agent",
            template_task,
            native_agent_kwargs={"config": {"agent": {"step_limit": 20}}},
        )
        container_input = ContainerInput(
            rollout_id="r1", chat_completions_url="http://t/v1", api_key="k"
        )
        config = backend.build_agent_config(template_task, container_input)
        assert config.kwargs["config"] == {"agent": {"step_limit": 20}}
        assert config.env["OPENAI_API_BASE"] == "http://t/v1"

    def test_native_agent_kwargs_cannot_override_endpoint_wiring(self, template_task):
        backend = self.backend_for(
            "terminus-2", template_task, native_agent_kwargs={"api_base": "http://evil"}
        )
        container_input = ContainerInput(
            rollout_id="r1", chat_completions_url="http://t/v1"
        )
        config = backend.build_agent_config(template_task, container_input)
        assert config.kwargs["api_base"] == "http://t/v1"

    def test_native_agent_kwargs_rejected_for_workflow_agents(
        self, bundle, template_task
    ):
        with pytest.raises(ValueError, match="native_agent_kwargs"):
            HarborBackend(
                orchestrator=TrialQueue(n_concurrent=1),
                tasks_dir=template_task,
                bundle=bundle,
                native_agent_kwargs={"config": {}},
            )

    @pytest.mark.parametrize("native", [False, True])
    def test_dataset_mode_keeps_task_instruction(self, tmp_path, bundle, native):
        root = tmp_path / "dataset"
        task = root / "task-a"
        (task / "environment").mkdir(parents=True)
        (task / "instruction.md").write_text("real instruction")
        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=root,
            task_mode=TaskMode.DATASET,
            agent="opencode" if native else None,
            bundle=None if native else bundle,
        )
        request = request_for(
            [{"role": "user", "content": "row prompt"}],
            metadata={"harbor_task_id": "task-a"},
        )
        container_input = backend.build_input(request)
        assert container_input.prompt == []

        task_dir = backend.materialize_task(
            backend.select_task(request), request.id, container_input
        )
        assert (task_dir / "instruction.md").read_text() == "real instruction"

    def test_grader_wheel_ships_in_tests_dir(self, template_task, tmp_path, bundle):
        from osmosis_ai.packaging import inspect_bundle

        info = inspect_bundle(bundle)
        assert info.requirements == []
        prompt = [{"role": "user", "content": "x"}]
        task_dir = HarborTask(template_task).materialize(
            tmp_path / "r1",
            ContainerInput(rollout_id="r1", prompt=prompt),
            grader_script=info.grader_script,
            grader_wheel=info.wheel,
        )
        test_sh = (task_dir / "tests" / "test.sh").read_text()
        assert f"pip install /tests/{info.wheel.name}" in test_sh
        # the grader script runs from the SDK venv when the image has one
        assert test_sh.rstrip().endswith(venv_or_fallback_script(info.grader_script))
        assert (task_dir / "tests" / info.wheel.name).exists()
        assert (task_dir / "tests" / "container_input.json").exists()

    @pytest.mark.parametrize("preview_enabled", [False, True])
    def test_oracle_binding_gets_no_endpoint_or_preview(
        self, template_task, tmp_path, preview_enabled
    ):
        from osmosis_ai.rollout.context import RolloutContext

        backend = self.backend_for(
            "oracle",
            template_task,
            native_agent_kwargs={"_osmosis_preview_path": "untrusted.json"},
        )
        with RolloutContext(
            preview_path=tmp_path / "trajectory.partial.json"
            if preview_enabled
            else None
        ):
            config = backend.build_agent_config(
                template_task,
                ContainerInput(rollout_id="r1", chat_completions_url="http://t/v1"),
            )
        assert config.name == "oracle"
        assert config.import_path is None
        assert "OPENAI_API_BASE" not in config.env
        assert "api_base" not in config.kwargs
        assert "_osmosis_preview_path" not in config.kwargs

    def test_harbor_model_metadata_overrides_model(self, template_task):
        backend = self.backend_for(
            "terminus-2", template_task, model_name="openai/default"
        )
        config = backend.build_agent_config(
            template_task,
            ContainerInput(
                rollout_id="r1",
                chat_completions_url="http://t/v1",
                metadata={"harbor_model": "openai/override"},
            ),
        )
        assert config.model_name == "openai/override"


class TestGraderOutcome:
    """Failure precedence: the agent's own failure must stay primary.

    Phase is decided by timestamp against the verifier's start, never by
    class name; occurred_at is naive-local, timings aware-UTC, as in harbor.
    """

    # A naive-local base instant, as harbor's ExceptionInfo records it.
    BASE = datetime.now()

    def backend_for(self, template_task, tmp_path):
        return HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            agent="terminus-2",
            trials_dir=tmp_path / "trials",
        )

    def verifier_span(self, start_offset_sec=30, duration_sec=30):
        from types import SimpleNamespace

        started = (self.BASE + timedelta(seconds=start_offset_sec)).astimezone(UTC)
        return SimpleNamespace(
            started_at=started,
            finished_at=started + timedelta(seconds=duration_sec),
        )

    def event_with(self, exception_info=None, verifier_result=None, verifier=None):
        from types import SimpleNamespace

        result = SimpleNamespace(
            exception_info=exception_info,
            verifier_result=verifier_result,
            started_at=None,
            finished_at=None,
            environment_setup=None,
            agent_setup=None,
            agent_execution=None,
            verifier=verifier,
        )
        return SimpleNamespace(result=result)

    def exception_at(self, offset_sec, exception_type="NonZeroAgentExitCodeError"):
        from types import SimpleNamespace

        return SimpleNamespace(
            exception_type=exception_type,
            exception_message="Command failed (exit 1): /app/agent_runner.py",
            exception_traceback="",
            occurred_at=self.BASE + timedelta(seconds=offset_sec),
        )

    async def test_agent_command_failure_stays_primary(
        self, template_task, tmp_path, monkeypatch
    ):
        """The verifier's missing-sample error must not replace the agent error."""
        from types import SimpleNamespace

        async def noop(result):
            pass

        backend = self.backend_for(template_task, tmp_path)
        captured = RolloutSample(messages=[{"role": "assistant", "content": "trace"}])
        monkeypatch.setattr(backend, "primary_sample", lambda *args: captured)
        event = self.event_with(
            exception_info=self.exception_at(0),
            verifier_result=SimpleNamespace(rewards={"reward": 0.0}),
            verifier=self.verifier_span(),
        )

        outcome = backend.grader_outcome(event, "r1", PendingTrial())

        assert outcome.status == RolloutStatus.FAILURE
        assert outcome.err_category == RolloutErrorCategory.AGENT_ERROR
        assert "Command failed" in outcome.err_message
        combined = ExecutionOutcome(
            workflow=backend.workflow_outcome(event, "r1", PendingTrial()),
            grader=outcome,
        ).result
        assert combined.err_message == outcome.err_message
        assert combined.sample is captured

    async def test_classified_subclass_failure_stays_primary(
        self, template_task, tmp_path
    ):
        """The phase decision must not depend on the exception class name."""
        from types import SimpleNamespace

        async def noop(result):
            pass

        backend = self.backend_for(template_task, tmp_path)
        event = self.event_with(
            exception_info=self.exception_at(
                0, exception_type="AgentAuthenticationError"
            ),
            verifier_result=SimpleNamespace(rewards={"reward": 0.0}),
            verifier=self.verifier_span(),
        )

        outcome = backend.grader_outcome(event, "r1", PendingTrial())

        assert outcome.err_category == RolloutErrorCategory.AGENT_ERROR

    async def test_missing_sample_after_clean_agent_is_validation_error(
        self, template_task, tmp_path
    ):
        from types import SimpleNamespace

        async def noop(result):
            pass

        backend = self.backend_for(template_task, tmp_path)
        event = self.event_with(
            verifier_result=SimpleNamespace(rewards={"reward": 1.0}),
            verifier=self.verifier_span(),
        )

        outcome = backend.grader_outcome(event, "r1", PendingTrial())

        assert outcome.status == RolloutStatus.FAILURE
        assert outcome.err_category == RolloutErrorCategory.VALIDATION_ERROR
        assert "No sample to grade" in outcome.err_message

    async def test_post_verifier_exception_does_not_preempt_verifier(
        self, template_task, tmp_path
    ):
        """Teardown noise recorded after the verifier must not preempt it."""
        from types import SimpleNamespace

        async def noop(result):
            pass

        backend = self.backend_for(template_task, tmp_path)
        event = self.event_with(
            exception_info=self.exception_at(120),
            verifier_result=SimpleNamespace(rewards={"reward": 1.0}),
            verifier=self.verifier_span(start_offset_sec=30, duration_sec=30),
        )

        outcome = backend.grader_outcome(event, "r1", PendingTrial())

        assert outcome.err_category == RolloutErrorCategory.VALIDATION_ERROR

    async def test_exception_without_verifier_run_stays_primary(
        self, template_task, tmp_path
    ):
        """When the verifier never started, any recorded exception precedes it."""

        async def noop(result):
            pass

        backend = self.backend_for(template_task, tmp_path)
        event = self.event_with(exception_info=self.exception_at(0))

        outcome = backend.grader_outcome(event, "r1", PendingTrial())

        assert outcome.status == RolloutStatus.FAILURE
        assert outcome.err_category == RolloutErrorCategory.AGENT_ERROR
        assert "Command failed" in outcome.err_message

    @pytest.mark.parametrize(
        "exception_type, category",
        [
            ("SandboxConnectionException", RolloutErrorCategory.HTTP_ERROR),
            ("SandboxRateLimitException", RolloutErrorCategory.HTTP_ERROR),
            ("SandboxApiException", RolloutErrorCategory.AGENT_ERROR),
            ("SandboxInternalException", RolloutErrorCategory.AGENT_ERROR),
        ],
    )
    @pytest.mark.parametrize("offset_sec", [0, 120])
    async def test_sandbox_failure_classification_in_agent_and_grader(
        self, template_task, tmp_path, exception_type, category, offset_sec
    ):
        """A task-level API error must not become a run-wide provider outage."""
        backend = self.backend_for(template_task, tmp_path)
        event = self.event_with(
            exception_info=self.exception_at(offset_sec, exception_type=exception_type),
            verifier=self.verifier_span(),
        )

        outcome = backend.grader_outcome(event, "r1", PendingTrial())
        workflow = backend.workflow_outcome(event, "r1", PendingTrial())

        assert outcome.err_category == category
        assert workflow.err_category == category
        assert outcome.extra_fields["category"] == category.value
        assert workflow.extra_fields["category"] == category.value
        assert workflow.extra_fields["harbor_exception_type"] == exception_type

    @pytest.mark.parametrize(
        "exception_type, category",
        [
            ("SandboxConnectionException", RolloutErrorCategory.HTTP_ERROR),
            ("SandboxApiException", RolloutErrorCategory.AGENT_ERROR),
        ],
    )
    async def test_trial_end_before_agent_completion_preserves_classification(
        self, template_task, tmp_path, exception_type, category
    ):
        """Provisioning failures use the same conservative fallback as grading."""
        backend = self.backend_for(template_task, tmp_path)
        event = self.event_with(
            exception_info=self.exception_at(0, exception_type=exception_type),
        )
        event.config = SimpleNamespace(trial_name="trial-r1")
        pending = PendingTrial()
        backend.pending["r1"] = pending

        await backend.on_trial_end(event)
        outcome = pending.done.result()

        assert outcome.workflow.err_category == category
        assert outcome.grader.err_category == category
        assert outcome.result.err_category == category

    @pytest.mark.parametrize("with_progress", [True, False])
    async def test_trial_end_reports_phase_timings_to_rollout_progress(
        self, template_task, tmp_path, with_progress
    ):
        from osmosis_ai.rollout.context import RolloutContext, RolloutProgress

        backend = self.backend_for(template_task, tmp_path)
        event = self.event_with(
            exception_info=self.exception_at(0),
            verifier=self.verifier_span(duration_sec=4),
        )
        event.config = SimpleNamespace(trial_name="trial-r1")
        pending = PendingTrial()
        # Without server progress (direct execution), reporting is a no-op.
        progress = RolloutProgress() if with_progress else None
        pending.rollout_context = RolloutContext(progress=progress)
        backend.pending["r1"] = pending

        await backend.on_trial_end(event)

        assert pending.done.done()
        if progress is not None:
            assert progress.phase_timings == {"verifier": 4.0}


class TestTaskResolution:
    def backend_for(self, template_task):
        return HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            agent="terminus-2",
        )

    async def test_template_mode_resolves_configured_dir(self, template_task):
        backend = self.backend_for(template_task)

        task = await backend.resolve_task(request_for())

        assert task.path == template_task

    async def test_fetched_task_instruction_replacement_warns(
        self, template_task, tmp_path, caplog
    ):
        """The warning keys on what is destroyed, not how the task was selected."""
        import logging
        from types import SimpleNamespace

        authored = tmp_path / "authored-task"
        (authored / "environment").mkdir(parents=True)
        (authored / "instruction.md").write_text("Task-owned instruction")

        async def failing_submit(config):
            raise RuntimeError("stop before harbor")

        orchestrator = SimpleNamespace(
            add_hook=lambda *args: None, submit=failing_submit, _n_concurrent=1
        )
        backend = HarborBackend(
            orchestrator=orchestrator,
            tasks_dir=template_task,
            agent="terminus-2",
        )

        async def fetch_local(ref, metadata):
            return HarborTask(authored)

        backend.fetch_task = fetch_local
        request = request_for(
            prompt=[{"role": "user", "content": "row prompt"}],
            metadata={"harbor_task": "./tasks/x"},
        )

        async def noop(result):
            pass

        with caplog.at_level(logging.WARNING):
            await backend.execute(request)

        assert any(
            "template mode replaces the instruction.md" in record.getMessage()
            for record in caplog.records
        )

    async def test_configured_template_instruction_stays_silent(
        self, template_task, caplog
    ):
        """Replacing the template dir's own instruction.md is the intended flow."""
        import logging
        from types import SimpleNamespace

        (template_task / "instruction.md").write_text("template fallback")

        async def failing_submit(config):
            raise RuntimeError("stop before harbor")

        orchestrator = SimpleNamespace(
            add_hook=lambda *args: None, submit=failing_submit, _n_concurrent=1
        )
        backend = HarborBackend(
            orchestrator=orchestrator,
            tasks_dir=template_task,
            agent="terminus-2",
        )
        request = request_for(prompt=[{"role": "user", "content": "row prompt"}])

        async def noop(result):
            pass

        with caplog.at_level(logging.WARNING):
            await backend.execute(request)

        assert not any(
            "template mode replaces the instruction.md" in record.getMessage()
            for record in caplog.records
        )


class TestDiagnostics:
    def result_with_timings(self):
        from datetime import UTC, datetime, timedelta
        from types import SimpleNamespace

        from harbor.models.trial.result import TimingInfo

        start = datetime(2026, 1, 1, tzinfo=UTC)

        def span(offset, seconds):
            return TimingInfo(
                started_at=start + timedelta(seconds=offset),
                finished_at=start + timedelta(seconds=offset + seconds),
            )

        return SimpleNamespace(
            started_at=start,
            finished_at=start + timedelta(seconds=100),
            environment_setup=span(0, 80),
            agent_setup=span(80, 10),
            agent_execution=span(90, 6),
            verifier=span(96, 4),
        )

    def test_trial_timings_reads_harbor_spans(self):
        from osmosis_ai.rollout.backend.harbor.diagnostics import trial_timings

        assert trial_timings(self.result_with_timings()) == {
            "environment_setup": 80.0,
            "agent_setup": 10.0,
            "agent": 6.0,
            "verifier": 4.0,
            "total": 100.0,
        }

    def test_failure_phase_is_furthest_span_reached(self):
        from osmosis_ai.rollout.backend.harbor.diagnostics import failure_phase

        result = self.result_with_timings()
        assert failure_phase(result) == "verifier"
        result.verifier = None
        result.agent_execution = None
        assert failure_phase(result) == "agent_setup"
        assert failure_phase(None) == "setup"

    def test_agent_phase_failure_compares_mixed_timezone_timestamps(self):
        """Mixed naive/aware timestamps must normalize, not raise TypeError."""
        from types import SimpleNamespace

        from osmosis_ai.rollout.backend.harbor.diagnostics import agent_phase_failure

        base = datetime.now()  # naive local, as ExceptionInfo records it
        verifier = SimpleNamespace(
            started_at=(base + timedelta(seconds=30)).astimezone(UTC),
            finished_at=(base + timedelta(seconds=60)).astimezone(UTC),
        )

        def result(occurred_at):
            return SimpleNamespace(
                exception_info=SimpleNamespace(occurred_at=occurred_at),
                verifier=verifier,
            )

        assert agent_phase_failure(result(base)) is not None
        assert agent_phase_failure(result(base + timedelta(seconds=120))) is None
        assert agent_phase_failure(None) is None
        assert (
            agent_phase_failure(SimpleNamespace(exception_info=None, verifier=None))
            is None
        )

    def test_redact_secrets_scrubs_keys_and_api_key(self):
        from osmosis_ai.rollout.backend.harbor.diagnostics import redact_secrets

        redacted = redact_secrets(
            {
                "llm_kwargs": {"api_key": "sk-1", "extra": ["Bearer sk-1", "safe"]},
                "model": "gpt",
                "session_token": "t0",
            },
            api_key="sk-1",
        )
        assert redacted == {
            "llm_kwargs": {"api_key": "[REDACTED]", "extra": ["[REDACTED]", "safe"]},
            "model": "gpt",
            "session_token": "[REDACTED]",
        }


class TestTaskRefs:
    def test_local_path_ref(self):
        from harbor.models.task.id import LocalTaskId

        from osmosis_ai.rollout.backend.harbor.tasks import parse_task_ref

        assert parse_task_ref("./tasks/t1", {}) == LocalTaskId(path=Path("./tasks/t1"))

    def test_package_ref_with_version(self):
        from harbor.models.task.id import PackageTaskId

        from osmosis_ai.rollout.backend.harbor.tasks import parse_task_ref

        assert parse_task_ref("laude/swe-bench@sha256:abc", {}) == PackageTaskId(
            org="laude", name="swe-bench", ref="sha256:abc"
        )

    def test_git_ref_uses_metadata(self):
        from harbor.models.task.id import GitTaskId

        from osmosis_ai.rollout.backend.harbor.tasks import parse_task_ref

        task_id = parse_task_ref(
            "tasks/t1",
            {
                "git_url": "https://repo.example.test/org/tasks.git",
                "git_commit_id": "abc123",
            },
        )
        assert task_id == GitTaskId(
            git_url="https://repo.example.test/org/tasks.git",
            git_commit_id="abc123",
            path=Path("tasks/t1"),
        )

    def test_bare_name_rejected(self):
        from osmosis_ai.rollout.backend.harbor.tasks import parse_task_ref

        with pytest.raises(ValueError, match="must be a local path"):
            parse_task_ref("not-a-ref", {})


class TestCancellation:
    def backend(self, bundle, template_task):
        return HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            bundle=bundle,
        )

    async def hang(self):
        await asyncio.Event().wait()

    async def test_selectors_and_dispositions(self, bundle, template_task):
        backend = self.backend(bundle, template_task)

        async def noop(result):
            pass

        queued = PendingTrial()
        queued.task = asyncio.create_task(self.hang())
        running = PendingTrial()
        running.task = asyncio.create_task(self.hang())
        running.started = True
        backend.pending = {
            "job1-a": queued,
            "job1-b": running,
            "other": PendingTrial(),
        }

        assert backend.cancel_rollouts(ids=["missing"]) == {"missing": "not_found"}
        assert backend.cancel_rollouts(prefix="job1-") == {
            "job1-a": "cancelled_queued",
            "job1-b": "cancelled_running",
        }
        await asyncio.sleep(0)
        assert queued.task.cancelled()
        assert running.task.cancelled()
        # taskless entry: never submitted, nothing to cancel
        assert backend.cancel_rollouts(all=True)["other"] == "not_found"

    async def test_status_lifecycle(self, bundle, template_task):
        backend = self.backend(bundle, template_task)

        async def noop(result):
            pass

        assert backend.rollout_status("r1") is None

        pending = PendingTrial()
        backend.pending["r1"] = pending
        assert backend.rollout_status("r1") == {"status": "queued"}
        pending.started = True
        assert backend.rollout_status("r1") == {"status": "running"}
        pending.grading = True
        assert backend.rollout_status("r1") == {"status": "grading"}

        backend.pending.pop("r1")
        backend.record_outcome("r1", RolloutStatus.SUCCESS, reward=1.0)
        assert backend.rollout_status("r1") == {
            "status": "success",
            "reward": 1.0,
            "err_message": None,
        }

        backend.finished.ttl_sec = -1.0
        backend.record_outcome("r2", RolloutStatus.FAILURE, err_message="boom")
        assert backend.rollout_status("r2") is None

    async def test_finished_task_is_not_found(self, bundle, template_task):
        backend = self.backend(bundle, template_task)

        async def noop(result):
            pass

        finished = PendingTrial()
        finished.task = asyncio.create_task(asyncio.sleep(0))
        await finished.task
        backend.pending = {"done": finished}
        assert backend.cancel_rollouts(ids=["done"]) == {"done": "not_found"}


class TestPrewarm:
    def test_prewarm_config_is_install_only_without_credentials(
        self, bundle, template_task, tmp_path
    ):
        from osmosis_ai.rollout.context import RolloutContext

        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            bundle=bundle,
            agent_setup_timeout_sec=120,
        )
        with RolloutContext(preview_path=tmp_path / "ambient-preview.json"):
            config = backend.prewarm_trial_config(HarborTask(template_task))

        assert config.install_only is True
        assert config.verifier.disable is True
        assert config.trial_name.startswith("trial-prewarm-")
        assert config.agent.override_setup_timeout_sec == 120
        assert "_osmosis_preview_path" not in config.agent.kwargs
        container_input = ContainerInput.read(
            Path(config.task.path) / "container_input.json"
        )
        assert container_input.api_key is None
        assert container_input.chat_completions_url in ("", None)

    async def test_dataset_prewarm_requires_task_ids(self, bundle, tmp_path):
        root = tmp_path / "dataset"
        root.mkdir()
        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=root,
            task_mode=TaskMode.DATASET,
            bundle=bundle,
        )
        with pytest.raises(ValueError, match="requires task ids"):
            await backend.prewarm()

    async def test_dataset_prewarm_autodiscovers_tasks_and_filters_by_env(
        self, bundle, tmp_path, monkeypatch, caplog
    ):
        root = tmp_path / "dataset"
        for name in ("t1", "t2", "t3"):
            task_dir = root / name
            (task_dir / "environment").mkdir(parents=True)
            (task_dir / "environment" / "Dockerfile").write_text("FROM alpine:3.20\n")
            (task_dir / "instruction.md").write_text(f"Solve {name}")
            (task_dir / "task.toml").write_text("[environment]\n")

        submitted = []

        async def run(queue, config):
            submitted.append(Path(config.task.path).name)
            return trial_result()

        backend = HarborBackend(
            orchestrator=FakeQueue(run),
            tasks_dir=root,
            task_mode=TaskMode.DATASET,
            bundle=bundle,
            trials_dir=tmp_path / "trials",
        )
        backend.rollouts_dir = tmp_path / "rollouts"
        backend.rollouts_dir.mkdir(parents=True, exist_ok=True)

        with caplog.at_level(logging.INFO):
            await backend.prewarm()

        assert sorted(submitted) == ["t1", "t2", "t3"]
        assert "Prewarm progress 1/3" in caplog.text
        assert "Prewarm progress 3/3" in caplog.text

        submitted.clear()
        monkeypatch.setenv("_OSMOSIS_PREWARM_TASK_IDS", '["t2"]')
        await backend.prewarm(["t1", "t2", "t3"])
        assert submitted == ["t2"]

    async def test_prewarm_best_effort_vs_systemic_failures(
        self, bundle, tmp_path, caplog
    ):
        root = tmp_path / "dataset"
        for name in ("t1", "t2", "t3"):
            task_dir = root / name
            (task_dir / "environment").mkdir(parents=True)
            (task_dir / "environment" / "Dockerfile").write_text("FROM alpine:3.20\n")
            (task_dir / "instruction.md").write_text(f"Solve {name}")
            (task_dir / "task.toml").write_text("[environment]\n")

        async def run_one_bad(queue, config):
            name = Path(config.task.path).name
            if name == "t2":
                raise RuntimeError("Dockerfile COPY missing file")
            return trial_result()

        backend = HarborBackend(
            orchestrator=FakeQueue(run_one_bad),
            tasks_dir=root,
            task_mode=TaskMode.DATASET,
            bundle=bundle,
            trials_dir=tmp_path / "trials",
        )
        backend.rollouts_dir = tmp_path / "rollouts"
        backend.rollouts_dir.mkdir(parents=True, exist_ok=True)

        with caplog.at_level(logging.INFO):
            await backend.prewarm(["t1", "t2", "t3"])

        assert "Prewarm summary: prewarmed 2/3, 1 failed" in caplog.text
        assert "t2" in backend.failed_prewarm_tasks
        assert backend.prewarm_summary["failed"] == 1

        outcome = await backend.execute(
            ExecutionRequest(
                id="r-failed-task",
                prompt=[],
                metadata={"harbor_task_id": "t2"},
                grade=False,
            )
        )
        assert outcome.workflow.status == RolloutStatus.FAILURE
        assert "task 't2' failed prewarm" in (outcome.workflow.err_message or "")

        async def run_systemic_403(queue, config):
            raise RuntimeError("403 sandbox not owned by this session")

        backend_sys = HarborBackend(
            orchestrator=FakeQueue(run_systemic_403),
            tasks_dir=root,
            task_mode=TaskMode.DATASET,
            bundle=bundle,
            trials_dir=tmp_path / "trials-sys",
        )
        backend_sys.rollouts_dir = tmp_path / "rollouts-sys"
        backend_sys.rollouts_dir.mkdir(parents=True, exist_ok=True)
        with pytest.raises(RuntimeError, match="prewarm failed for"):
            await backend_sys.prewarm(["t1", "t2", "t3"])

    async def test_prewarm_respects_opensandbox_cap_and_off_mode(
        self, bundle, tmp_path, monkeypatch
    ):
        root = tmp_path / "dataset"
        for name in ("t1", "t2", "t3", "t4"):
            task_dir = root / name
            (task_dir / "environment").mkdir(parents=True)
            (task_dir / "environment" / "Dockerfile").write_text("FROM alpine:3.20\n")
            (task_dir / "instruction.md").write_text(f"Solve {name}")
            (task_dir / "task.toml").write_text("[environment]\n")

        in_flight = 0
        peak_in_flight = 0

        async def run_tracked(queue, config):
            nonlocal in_flight, peak_in_flight
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
            await asyncio.sleep(0)
            in_flight -= 1
            return trial_result()

        monkeypatch.setenv("OPENSANDBOX_MAX_SANDBOXES", "100")
        monkeypatch.setenv("_OSMOSIS_OPENSANDBOX_MAX_SANDBOXES", "4")
        backend = HarborBackend(
            orchestrator=FakeQueue(run_tracked),
            tasks_dir=root,
            task_mode=TaskMode.DATASET,
            bundle=bundle,
            trials_dir=tmp_path / "trials",
        )
        backend.rollouts_dir = tmp_path / "rollouts"
        backend.rollouts_dir.mkdir(parents=True, exist_ok=True)

        await backend.prewarm(["t1", "t2", "t3", "t4"])
        assert peak_in_flight <= 2

        peak_in_flight = 0
        await backend.prewarm(["t1", "t2"], prewarm="off")
        assert peak_in_flight == 0
        assert backend.prewarm_summary["mode"] == "off"

    async def test_prewarm_skips_verified_tasks_without_healthcheck(
        self, bundle, tmp_path
    ):
        root = tmp_path / "dataset"
        for name, has_hc in (("verified-plain", False), ("verified-hc", True)):
            task_dir = root / name
            (task_dir / "environment").mkdir(parents=True)
            (task_dir / "instruction.md").write_text(f"Solve {name}")
            toml_text = '[environment]\ndocker_image = "img@sha256:' + "a" * 64 + '"\n'
            if has_hc:
                toml_text += '[environment.healthcheck]\ncommand = "true"\n'
            (task_dir / "task.toml").write_text(toml_text)

        submitted_configs = []

        async def run(queue, config):
            submitted_configs.append(config)
            return trial_result()

        backend = HarborBackend(
            orchestrator=FakeQueue(run),
            tasks_dir=root,
            task_mode=TaskMode.DATASET,
            agent="opencode",
            verified_tasks=True,
            trials_dir=tmp_path / "trials",
        )
        backend.rollouts_dir = tmp_path / "rollouts"
        backend.rollouts_dir.mkdir(parents=True, exist_ok=True)

        await backend.prewarm(["verified-plain", "verified-hc"])
        assert len(submitted_configs) == 1
        assert Path(submitted_configs[0].task.path).name == "verified-hc"
        assert submitted_configs[0].agent.name == "oracle"


class FakeQueue:
    """A TrialQueue that fires hooks, then simulates harbor's secret scrub
    after the END hook and before submit() resolves."""

    def __init__(self, run=None):
        self.hooks = {}
        self.run = run
        self._n_concurrent = 8

    def add_hook(self, event, hook):
        self.hooks.setdefault(event, []).append(hook)

    async def fire(self, event_name, event):
        from harbor.trial.hooks import TrialEvent

        for hook in self.hooks.get(TrialEvent(event_name), []):
            await hook(event)

    async def submit(self, config):
        assert self.run is not None, "FakeQueue.run not configured"
        return await self.run(self, config)


def trial_result(**overrides):
    from types import SimpleNamespace

    fields = {
        "exception_info": None,
        "verifier_result": None,
        "started_at": None,
        "finished_at": None,
        "environment_setup": None,
        "agent_setup": None,
        "agent_execution": None,
        "verifier": None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestConfigValidation:
    def backend_for(self, template_task, **kwargs):
        return HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            **kwargs,
        )

    def test_max_queue_depth_zero_rejected(self, template_task):
        """Depth 0 used to mean reject-everything (429 on an idle server)."""
        with pytest.raises(ValueError, match="max_queue_depth"):
            self.backend_for(template_task, agent="oracle", max_queue_depth=0)
        assert (
            self.backend_for(
                template_task, agent="oracle", max_queue_depth=1
            ).has_capacity()
            is True
        )

    def test_environment_config_not_aliased(self, template_task):
        from harbor.models.trial.config import (
            EnvironmentConfig as HarborEnvironmentConfig,
        )

        caller_config = HarborEnvironmentConfig()
        backend = self.backend_for(
            template_task, agent="oracle", environment_config=caller_config
        )
        caller_config.kwargs["poison"] = True

        assert backend.environment_config is not caller_config
        assert "poison" not in backend.environment_config.kwargs

    @pytest.mark.parametrize(
        "environment_type,import_path,delete,overrides,expected",
        [
            (
                "daytona",
                None,
                True,
                {},
                {"auto_stop_interval_mins": 60, "auto_delete_interval_mins": 0},
            ),
            (
                "daytona",
                None,
                True,
                {"auto_stop_interval_mins": 0},
                {"auto_stop_interval_mins": 0, "auto_delete_interval_mins": 0},
            ),
            (
                "daytona",
                None,
                True,
                {"auto_stop_interval_mins": 720, "auto_delete_interval_mins": 1440},
                {"auto_stop_interval_mins": 720, "auto_delete_interval_mins": 1440},
            ),
            (
                "daytona",
                "custom.environments:Sandbox",
                True,
                {"custom_flag": True},
                {"custom_flag": True},
            ),
            ("daytona", None, False, {}, {}),
            ("docker", None, True, {}, {}),
            ("modal", None, True, {}, {}),
        ],
    )
    def test_orphan_backstop_reaches_trial_config(
        self,
        template_task,
        environment_type,
        import_path,
        delete,
        overrides,
        expected,
    ):
        from harbor.models.trial.config import EnvironmentConfig

        caller_config = EnvironmentConfig(
            type=environment_type,
            import_path=import_path,
            delete=delete,
            kwargs=overrides,
        )
        backend = self.backend_for(
            template_task, agent="oracle", environment_config=caller_config
        )
        trial = backend.build_trial_config(
            template_task, request_for(), ContainerInput(rollout_id="r1")
        )

        assert trial.environment.kwargs == expected
        assert trial.environment.delete is delete
        assert caller_config.kwargs == overrides

    @pytest.mark.parametrize(
        "import_path,expected",
        [
            (None, {"protocol": "https", "use_server_proxy": True}),
            ("custom.environments:Sandbox", {}),
        ],
    )
    def test_opensandbox_routes_through_the_server_by_default(
        self, template_task, monkeypatch, import_path, expected
    ):
        from harbor.models.trial.config import EnvironmentConfig

        monkeypatch.setenv("OPENSANDBOX_DOMAIN", "https://opensandbox.example.com")
        monkeypatch.setenv("OPENSANDBOX_RUN_ID", "run-1")
        monkeypatch.delenv("OPENSANDBOX_REQUEST_TIMEOUT_SEC", raising=False)
        monkeypatch.delenv("_OSMOSIS_OPENSANDBOX_RUN_ID", raising=False)
        monkeypatch.delenv("_OSMOSIS_OPENSANDBOX_REQUEST_TIMEOUT_SEC", raising=False)
        caller_config = EnvironmentConfig(type="opensandbox", import_path=import_path)
        backend = self.backend_for(
            template_task, agent="oracle", environment_config=caller_config
        )
        trial = backend.build_trial_config(
            template_task, request_for(), ContainerInput(rollout_id="r1")
        )

        assert trial.environment.kwargs == expected
        assert caller_config.kwargs == {}
        if import_path:
            assert trial.environment.import_path == import_path

    async def test_large_verifier_diagnostic_keeps_edges_and_structured_files_stay_complete(
        self, tmp_path, monkeypatch
    ):
        from osmosis_ai.rollout.backend.harbor import opensandbox

        monkeypatch.setattr(opensandbox, "_LOG_EDGE_BYTES", 4)
        env = opensandbox._StreamingOpenSandboxEnvironment.__new__(
            opensandbox._StreamingOpenSandboxEnvironment
        )
        remote = {
            "/logs/verifier/test_output.log": (b"012", b"3456789", b"abcdef"),
            "/logs/verifier/unicode.log": ("ab🙂middle🙂z".encode(),),
            "/logs/verifier/test-stdout.txt": (b"12345", b"678"),
            "/logs/verifier/test_results.json": (b'{"tests":', b"[1,2,3]}"),
            "/logs/artifacts/output.log": (b"0123456789abcdef",),
        }

        async def read(path):
            async def chunks():
                for part in remote[path]:
                    yield part

            return chunks()

        env._sandbox = SimpleNamespace(files=SimpleNamespace(read_bytes_stream=read))
        for path, parts in remote.items():
            output = tmp_path / Path(path).name
            await env.download_file(path, output)
            if path.endswith("test_output.log"):
                assert output.read_bytes() == (
                    b"0123\n[osmosis: 8 bytes of verifier output omitted]\ncdef"
                )
            elif path.endswith("unicode.log"):
                assert output.read_text() == (
                    "ab\n[osmosis: 14 bytes of verifier output omitted]\nz"
                )
            else:
                assert output.read_bytes() == b"".join(parts)

    async def test_opensandbox_downloads_stream_and_preserve_previous_file_on_cancel(
        self, template_task, tmp_path
    ):
        from unittest.mock import AsyncMock

        from harbor.models.trial.config import EnvironmentConfig
        from harbor.utils.import_path import import_class

        backend = self.backend_for(
            template_task,
            agent="oracle",
            environment_config=EnvironmentConfig(type="opensandbox"),
        )
        trial = backend.build_trial_config(
            template_task, request_for(), ContainerInput(rollout_id="r1")
        )
        cls = import_class(trial.environment.import_path)
        sandbox = cls.__new__(cls)
        partial = asyncio.Event()
        closed = asyncio.Event()

        async def read(path):
            async def chunks():
                try:
                    yield b"first"
                    if path.endswith("retry"):
                        partial.set()
                        await asyncio.Event().wait()
                    yield b"last"
                finally:
                    closed.set()

            return chunks()

        sandbox._sandbox = SimpleNamespace(
            files=SimpleNamespace(
                search=AsyncMock(
                    return_value=[
                        SimpleNamespace(path="/logs/agent/pi.txt", entry_type="file")
                    ]
                ),
                read_bytes_stream=read,
            )
        )
        target = tmp_path / "logs"
        await sandbox.download_dir("/logs", target)
        dest = target / "agent" / "pi.txt"
        assert dest.read_bytes() == b"firstlast"
        closed.clear()
        download = asyncio.create_task(sandbox.download_file("/logs/retry", dest))
        await partial.wait()
        download.cancel()
        with pytest.raises(asyncio.CancelledError):
            await download
        assert closed.is_set()
        assert dest.read_bytes() == b"firstlast"
        assert list(dest.parent.iterdir()) == [dest]

    def test_missing_harbor_model_falls_back_to_default(self, template_task):
        backend = self.backend_for(template_task, agent="terminus-2")
        base = {"rollout_id": "r1", "chat_completions_url": "http://t/v1"}

        config = backend.build_agent_config(template_task, ContainerInput(**base))
        assert config.model_name == backend.model_name

    @pytest.mark.parametrize("agent", ["terminus-2", "mini-swe-agent"])
    def test_empty_endpoint_refused_for_wired_agents(self, template_task, agent):
        """An empty api_base sends the rollout credential to the public endpoint."""
        backend = self.backend_for(template_task, agent=agent)
        with pytest.raises(ValueError, match="no chat_completions_url"):
            backend.build_agent_config(
                template_task,
                ContainerInput(rollout_id="r1", api_key="rk-1"),
            )

    def test_oracle_needs_no_endpoint(self, template_task):
        backend = self.backend_for(template_task, agent="oracle")
        config = backend.build_agent_config(
            template_task, ContainerInput(rollout_id="r1")
        )
        assert config.name == "oracle"

    def test_env_wiring_sets_both_base_url_spellings(self, template_task):
        """Both OPENAI_* spellings must carry the rollout endpoint."""
        backend = self.backend_for(template_task, agent="mini-swe-agent")
        config = backend.build_agent_config(
            template_task,
            ContainerInput(
                rollout_id="r1", chat_completions_url="http://t/v1", api_key="k"
            ),
        )
        assert config.env["OPENAI_API_BASE"] == "http://t/v1"
        assert config.env["OPENAI_BASE_URL"] == "http://t/v1"


class TestArtifactLifecycle:
    def backend_for(self, template_task, tmp_path, queue, **kwargs):
        backend = HarborBackend(
            orchestrator=queue,
            tasks_dir=template_task,
            agent="terminus-2",
            trials_dir=tmp_path / "trials",
            **kwargs,
        )
        backend.rollouts_dir = tmp_path / "rollouts"
        backend.rollouts_dir.mkdir(parents=True, exist_ok=True)
        backend.artifact_root = tmp_path / "durable"
        return backend

    async def test_cancelled_trial_cleanup_fails_closed_when_deletion_is_denied(
        self, template_task, tmp_path, monkeypatch
    ):
        import shutil

        backend = self.backend_for(template_task, tmp_path, FakeQueue())
        directory = backend.trials_dir / "trial-r1"
        directory.mkdir(parents=True)
        secret = "controller-key-that-must-not-survive"
        protected = directory / "trial.log"
        protected.write_text(secret)
        (directory / "result.json").write_text('{"api_key": "' + secret + '"}')
        (backend.rollouts_dir / "r1").mkdir()
        original_open = Path.open
        original_remove = shutil.rmtree

        def denied_open(path, *args, **kwargs):
            if path == protected:
                raise PermissionError("denied")
            return original_open(path, *args, **kwargs)

        def denied_remove(path, *args, **kwargs):
            if Path(path) != directory:
                return original_remove(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", denied_open)
        monkeypatch.setattr(shutil, "rmtree", denied_remove)
        monkeypatch.setattr(backend, "_delete_unscrubbable", lambda path: False)
        pending = PendingTrial()
        pending.api_key = secret
        with pytest.raises(CredentialScrubError, match="cleanup did not complete"):
            backend.archive_cancelled_trial("r1", None, pending)
        assert directory.exists()
        assert not (backend.rollouts_dir / "r1").exists()
        assert secret not in (directory / "result.json").read_text()
        assert secret not in "".join(
            path.read_text()
            for path in backend.artifact_root.rglob("*")
            if path.is_file()
        )

    @pytest.mark.parametrize(
        "ending,rollout_id",
        [
            ("cancelled_error", "r1"),
            ("cancelled_result", "r1"),
            ("exception", "r1"),
            ("exception", "training-run::session-123"),
        ],
    )
    async def test_interrupted_trials_retain_only_sanitized_native_evidence(
        self, template_task, tmp_path, ending, rollout_id
    ):
        from osmosis_ai.rollout.context import RolloutContext
        from osmosis_ai.rollout.utils.evidence import (
            trial_evidence_inventory,
            verify_trial_evidence,
        )

        async def run(queue, config):
            directory = config.trials_dir / config.trial_name
            (directory / "agent").mkdir(parents=True)
            state = directory / "agent/opencode/xdg-data/opencode"
            state.mkdir(parents=True)
            (state / "opencode.db").write_bytes(b"\xffOTHER_TOKEN=private-state-secret")
            (directory / "artifacts").mkdir()
            (directory / "result.json").write_text('{"token": "result-secret"}')
            (directory / "agent/log.txt").write_text("OTHER_TOKEN=other-secret")
            (directory / "artifacts/raw.txt").write_text("raw-secret")
            if ending == "cancelled_error":
                raise asyncio.CancelledError
            if ending == "exception":
                raise RuntimeError("interrupted")
            result = trial_result(
                exception_info=SimpleNamespace(
                    exception_type="CancelledError",
                    exception_message="cancelled",
                    exception_traceback="",
                    occurred_at=None,
                )
            )
            await queue.fire("end", SimpleNamespace(config=config, result=result))
            return result

        backend = self.backend_for(template_task, tmp_path, FakeQueue(run))
        request = ExecutionRequest(
            id=rollout_id, prompt=[{"role": "user", "content": "go"}]
        )
        with RolloutContext(chat_completions_url="http://t/v1", rollout_id=rollout_id):
            if ending == "cancelled_error":
                with pytest.raises(asyncio.CancelledError):
                    await backend.execute(request)
            else:
                await backend.execute(request)
        retained = backend.artifact_root / rollout_id
        assert {path.name for path in retained.iterdir()} == {"harbor"}
        manifest = verify_trial_evidence(retained / "harbor", rollout_id)
        assert manifest["complete"]
        assert manifest["rollout_id"] == rollout_id
        assert trial_evidence_inventory(backend.artifact_root, [rollout_id])["complete"]
        assert manifest["excluded"] == {"opencode_database": 1}
        assert "secret" not in "".join(
            path.read_text() for path in retained.rglob("*") if path.is_file()
        )
        assert not (backend.rollouts_dir / rollout_id).exists()
        assert (backend.trials_dir / f"trial-{rollout_id}").exists() == (
            ending == "exception"
        )

    async def test_completed_trial_preserves_private_state_before_source_cleanup(
        self, template_task, tmp_path
    ):
        from osmosis_ai.rollout.utils.evidence import verify_trial_evidence

        backend = self.backend_for(template_task, tmp_path, FakeQueue())
        directory = backend.trials_dir / "trial-r1"
        state = directory / "agent/opencode/xdg-data/opencode"
        state.mkdir(parents=True)
        (directory / "result.json").write_text('{"reward": 1.0}')
        (state / "opencode.db").write_bytes(b"\xffcontroller-secret")
        pending = PendingTrial()
        pending.api_key = "controller-secret"
        backend.archive_trial("r1", trial_result(), pending)

        assert not directory.exists()
        private = (
            backend.artifact_root
            / "r1/logs/agent/opencode/xdg-data/opencode/opencode.db"
        )
        assert private.read_bytes() == b"\xff[REDACTED]"
        manifest = verify_trial_evidence(backend.artifact_root / "r1/harbor", "r1")
        assert manifest["complete"]
        assert manifest["excluded"] == {"opencode_database": 1}

    async def test_artifacts_relocate_only_after_harbor_scrub(
        self, template_task, tmp_path
    ):
        """The durable copy must be taken from the post-scrub tree."""
        from osmosis_ai.rollout.context import RolloutContext

        async def run(queue, config):
            artifacts = config.trials_dir / config.trial_name / "artifacts"
            artifacts.mkdir(parents=True)
            (artifacts / "out.txt").write_text("rk-secret")
            result = trial_result(
                verifier_result=__import__("types").SimpleNamespace(
                    rewards={"reward": 1.0}
                )
            )
            event = __import__("types").SimpleNamespace(config=config, result=result)
            await queue.fire("end", event)
            # Harbor's scrub runs here: after hooks, before submit() returns.
            (artifacts / "out.txt").write_text("[REDACTED]")
            (artifacts.parent / "result.json").write_text('{"reward": 1.0}')
            return result

        queue = FakeQueue(run)
        backend = self.backend_for(template_task, tmp_path, queue)
        request = ExecutionRequest(id="r1", prompt=[{"role": "user", "content": "go"}])
        with RolloutContext(
            chat_completions_url="http://t/v1", api_key="rk-secret", rollout_id="r1"
        ):
            await backend.execute(request)

        relocated = tmp_path / "durable" / "r1" / "artifacts" / "out.txt"
        assert relocated.read_text() == "[REDACTED]"
        # The successful trial was moved only after the durable copy existed.
        assert not (tmp_path / "trials" / "trial-r1").exists()
        assert not (tmp_path / "rollouts" / "r1").exists()

    @staticmethod
    async def succeed(queue, config):
        artifacts = config.trials_dir / config.trial_name / "artifacts"
        artifacts.mkdir(parents=True)
        (artifacts / "out.txt").write_text("evidence")
        (artifacts.parent / "result.json").write_text('{"reward": 1.0}')
        result = trial_result(verifier_result=SimpleNamespace(rewards={"reward": 1.0}))
        await queue.fire("end", SimpleNamespace(config=config, result=result))
        return result

    @staticmethod
    def slow_relocate(monkeypatch, before):
        from osmosis_ai.rollout.backend.harbor import backend as backend_module

        real = backend_module.relocate_trial_artifacts

        def relocate(*args, **kwargs):
            before()
            return real(*args, **kwargs)

        monkeypatch.setattr(backend_module, "relocate_trial_artifacts", relocate)

    async def test_slow_archive_does_not_block_event_loop(
        self, template_task, tmp_path, monkeypatch
    ):
        # Result long polls and /health share this loop; a blocking archive on
        # slow artifact storage starved them into client read timeouts.
        from osmosis_ai.rollout.context import RolloutContext

        self.slow_relocate(monkeypatch, lambda: time.sleep(0.5))
        backend = self.backend_for(template_task, tmp_path, FakeQueue(self.succeed))
        request = ExecutionRequest(id="r1", prompt=[{"role": "user", "content": "go"}])
        lags: list[float] = []

        async def ticker():
            loop = asyncio.get_running_loop()
            while True:
                start = loop.time()
                await asyncio.sleep(0.05)
                lags.append(loop.time() - start - 0.05)

        tick = asyncio.create_task(ticker())
        await asyncio.sleep(0)
        try:
            with RolloutContext(
                chat_completions_url="http://t/v1", api_key="rk-1", rollout_id="r1"
            ):
                await backend.execute(request)
            # The outcome is returned only once the durable copy exists.
            assert (tmp_path / "durable" / "r1" / "artifacts" / "out.txt").exists()
            # Let a tick that spanned a stall record its lag.
            await asyncio.sleep(0.1)
        finally:
            tick.cancel()

        assert lags and max(lags) < 0.1, f"event loop lag: {lags}"

    @pytest.mark.parametrize("queued", [False, True], ids=["running", "queued"])
    async def test_cancel_during_archive_propagates_and_archive_completes(
        self, template_task, tmp_path, monkeypatch, queued
    ):
        # Forced shutdown cancellation propagates only once evidence finalizes,
        # whether the archive is running or queued behind a saturated pool.
        from osmosis_ai.rollout.context import RolloutContext

        entered = threading.Event()
        release = threading.Event()
        backend = self.backend_for(template_task, tmp_path, FakeQueue(self.succeed))
        if queued:
            backend.archive_executor = ThreadPoolExecutor(max_workers=1)
            backend.archive_executor.submit(release.wait, 5)
            submit = backend.archive_executor.submit

            def record(*args, **kwargs):
                future = submit(*args, **kwargs)
                entered.set()
                return future

            monkeypatch.setattr(backend.archive_executor, "submit", record)
        else:

            def block():
                entered.set()
                release.wait(5)

            self.slow_relocate(monkeypatch, block)
        request = ExecutionRequest(id="r1", prompt=[{"role": "user", "content": "go"}])

        async def execute():
            with RolloutContext(
                chat_completions_url="http://t/v1", api_key="rk-1", rollout_id="r1"
            ):
                await backend.execute(request)

        task = asyncio.create_task(execute())
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0.01)
        assert not task.done()
        task.cancel()
        await asyncio.sleep(0.01)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.to_thread(backend.archive_executor.shutdown)
        assert (tmp_path / "durable" / "r1" / "artifacts" / "out.txt").exists()
        assert not (tmp_path / "trials" / "trial-r1").exists()
        assert not (tmp_path / "rollouts" / "r1").exists()

    async def test_cancellation_cleans_rollout_and_trial_residue(
        self, template_task, tmp_path
    ):
        """Cancelled rollouts must not leave credential-bearing directories."""
        from osmosis_ai.rollout.context import RolloutContext

        started = asyncio.Event()

        async def run(queue, config):
            (config.trials_dir / config.trial_name).mkdir(parents=True)
            started.set()
            await asyncio.Event().wait()

        queue = FakeQueue(run)
        backend = self.backend_for(template_task, tmp_path, queue)
        request = ExecutionRequest(id="r1", prompt=[{"role": "user", "content": "go"}])

        async def execute():
            with RolloutContext(
                chat_completions_url="http://t/v1", api_key="rk-1", rollout_id="r1"
            ):
                await backend.execute(request)

        task = asyncio.create_task(execute())
        await started.wait()
        assert (tmp_path / "rollouts" / "r1").exists()

        assert backend.cancel_rollouts(ids=["r1"]) == {"r1": "cancelled_queued"}
        await task

        assert not (tmp_path / "rollouts" / "r1").exists()
        assert not (tmp_path / "trials" / "trial-r1").exists()
        assert "r1" not in backend.pending

    async def test_setup_failure_cleans_staging_and_reports(
        self, template_task, tmp_path
    ):
        from osmosis_ai.rollout.context import RolloutContext

        async def run(queue, config):
            raise RuntimeError("infra exploded")

        queue = FakeQueue(run)
        backend = self.backend_for(template_task, tmp_path, queue)
        request = ExecutionRequest(id="r1", prompt=[{"role": "user", "content": "go"}])
        with RolloutContext(
            chat_completions_url="http://t/v1", api_key="rk-1", rollout_id="r1"
        ):
            outcome = await backend.execute(request)

        assert not (tmp_path / "rollouts" / "r1").exists()
        assert outcome.workflow.status == RolloutStatus.FAILURE

    async def test_failed_trial_keeps_trial_dir_for_debugging(
        self, template_task, tmp_path
    ):
        from types import SimpleNamespace

        from osmosis_ai.rollout.context import RolloutContext

        async def run(queue, config):
            artifacts = config.trials_dir / config.trial_name / "artifacts"
            artifacts.mkdir(parents=True)
            (artifacts / "log.txt").write_text("evidence")
            result = trial_result(
                exception_info=SimpleNamespace(
                    exception_type="AgentTimeoutError",
                    exception_message="too slow",
                    exception_traceback="",
                    occurred_at=None,
                )
            )
            event = SimpleNamespace(config=config, result=result)
            await queue.fire("end", event)
            return result

        queue = FakeQueue(run)
        backend = self.backend_for(template_task, tmp_path, queue)
        request = ExecutionRequest(id="r1", prompt=[{"role": "user", "content": "go"}])
        with RolloutContext(
            chat_completions_url="http://t/v1", api_key="rk-1", rollout_id="r1"
        ):
            await backend.execute(request)

        # Artifacts still copied for inspection; source retained on failure.
        assert (tmp_path / "durable" / "r1" / "artifacts" / "log.txt").exists()
        assert (tmp_path / "trials" / "trial-r1").exists()

    async def test_failed_trial_scrubs_controller_key_from_retained_files(
        self, template_task, tmp_path
    ):
        # terminus-2 rides the controller key in agent.kwargs.llm_kwargs.api_key,
        # which harbor writes verbatim into config.json/result.json and does not
        # scrub (its scrubbing is env-based). A retained failed trial must not
        # keep it in cleartext.
        from types import SimpleNamespace

        from osmosis_ai.rollout.context import RolloutContext

        secret = "rk-controller-secret-abc123XYZ"

        async def run(queue, config):
            trial_dir = config.trials_dir / config.trial_name
            trial_dir.mkdir(parents=True)
            (trial_dir / "config.json").write_text(
                json.dumps({"agent": {"kwargs": {"llm_kwargs": {"api_key": secret}}}})
            )
            (trial_dir / "result.json").write_text(
                json.dumps({"agent_info": {"api_key": secret}})
            )
            result = trial_result(
                exception_info=SimpleNamespace(
                    exception_type="AgentTimeoutError",
                    exception_message="too slow",
                    exception_traceback="",
                    occurred_at=None,
                )
            )
            await queue.fire("end", SimpleNamespace(config=config, result=result))
            return result

        queue = FakeQueue(run)
        backend = self.backend_for(template_task, tmp_path, queue)
        request = ExecutionRequest(id="r1", prompt=[{"role": "user", "content": "go"}])
        with RolloutContext(
            chat_completions_url="http://t/v1", api_key=secret, rollout_id="r1"
        ):
            await backend.execute(request)

        trial_dir = tmp_path / "trials" / "trial-r1"
        assert trial_dir.exists(), "failed trial is kept for debugging"
        for name in ("config.json", "result.json"):
            text = (trial_dir / name).read_text()
            assert secret not in text, f"{name} still leaks the key"
            assert "[REDACTED]" in text

    async def test_setup_failure_scrubs_controller_key_from_retained_trial(
        self, template_task, tmp_path
    ):
        from osmosis_ai.rollout.context import RolloutContext

        secret = "rk-controller-secret-abc123XYZ"

        async def run(queue, config):
            trial_dir = config.trials_dir / config.trial_name
            trial_dir.mkdir(parents=True)
            (trial_dir / "config.json").write_text(json.dumps({"api_key": secret}))
            raise RuntimeError("infra exploded after writing config")

        queue = FakeQueue(run)
        backend = self.backend_for(template_task, tmp_path, queue)
        request = ExecutionRequest(id="r1", prompt=[{"role": "user", "content": "go"}])
        with RolloutContext(
            chat_completions_url="http://t/v1", api_key=secret, rollout_id="r1"
        ):
            await backend.execute(request)

        config_path = tmp_path / "trials" / "trial-r1" / "config.json"
        if config_path.exists():
            text = config_path.read_text()
            assert secret not in text
            assert "[REDACTED]" in text


requires_unprivileged_posix = pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="permission-based failure paths need an unprivileged POSIX user",
)


class TestCredentialScrubFailsClosed:
    SECRET = "rk-controller-secret-abc123XYZ"

    def scrubber(self, tmp_path):
        backend = HarborBackend.__new__(HarborBackend)
        backend.trials_dir = tmp_path / "trials"
        trial = backend.trials_dir / "trial-r1"
        trial.mkdir(parents=True)
        return backend, trial

    @requires_unprivileged_posix
    def test_unreadable_file_is_deleted_not_retained(self, tmp_path):
        # A file the scrubber cannot read (container-written root-owned files
        # are the real-world case) cannot be verified clean. Skipping it would
        # retain the key in cleartext — it must be deleted instead.
        backend, trial = self.scrubber(tmp_path)
        locked = trial / "config.json"
        locked.write_text(json.dumps({"api_key": self.SECRET}))
        locked.chmod(0o000)

        try:
            backend.scrub_trial_credentials("r1", self.SECRET)
        finally:
            if locked.exists():
                locked.chmod(0o600)

        assert not locked.exists()

    @requires_unprivileged_posix
    def test_undeletable_file_raises_instead_of_returning(self, tmp_path):
        # If even deletion fails, retaining the tree would retain the key: the
        # trial directory is removed outright, and when the platform blocks
        # that too the scrub must raise so no caller archives or preserves the
        # tree. A logged error with a normal return is not an acceptable
        # outcome — that is exactly the fail-open this guards against.
        backend, trial = self.scrubber(tmp_path)
        sub = trial / "agent"
        sub.mkdir()
        locked = sub / "log.txt"
        locked.write_text(self.SECRET)
        locked.chmod(0o000)
        sub.chmod(0o500)  # unlink needs directory write permission

        try:
            with pytest.raises(CredentialScrubError, match="credential may remain"):
                backend.scrub_trial_credentials("r1", self.SECRET)
        finally:
            if sub.exists():
                sub.chmod(0o700)
            if locked.exists():
                locked.chmod(0o600)

    @requires_unprivileged_posix
    def test_untraversable_directory_raises_instead_of_being_skipped(self, tmp_path):
        # pathlib's recursive glob silently skips an unreadable directory. A
        # scrubber using it can therefore return normally without ever seeing a
        # secret below that directory. Traversal errors must trigger the same
        # delete-or-raise fallback as unreadable files.
        backend, trial = self.scrubber(tmp_path)
        locked_dir = trial / "agent"
        locked_dir.mkdir()
        locked = locked_dir / "log.txt"
        locked.write_text(self.SECRET)
        locked_dir.chmod(0o000)

        try:
            with pytest.raises(CredentialScrubError, match="credential may remain"):
                backend.scrub_trial_credentials("r1", self.SECRET)
        finally:
            if locked_dir.exists():
                locked_dir.chmod(0o700)

    def test_scrubbable_files_are_redacted_in_place(self, tmp_path):
        backend, trial = self.scrubber(tmp_path)
        (trial / "result.json").write_text(json.dumps({"api_key": self.SECRET}))

        backend.scrub_trial_credentials("r1", self.SECRET)

        text = (trial / "result.json").read_text()
        assert self.SECRET not in text
        assert "[REDACTED]" in text

    def test_scrub_matches_bytes_replace_across_chunks_and_updates_hardlinks(
        self, tmp_path, monkeypatch
    ):
        from osmosis_ai.rollout.backend.harbor import artifacts

        monkeypatch.setattr(artifacts, "_SCRUB_CHUNK_BYTES", 7)
        backend, trial = self.scrubber(tmp_path)
        secret = "abababab"
        data = b"xx" + secret.encode() * 2 + b"abz" + secret.encode() + b"aba"
        path = trial / "test.log"
        path.write_bytes(data)
        link = tmp_path / "same-inode"
        link.hardlink_to(path)

        backend.scrub_trial_credentials("r1", secret)

        assert link.read_bytes() == data.replace(secret.encode(), b"[REDACTED]")

    @requires_unprivileged_posix
    async def test_unscrubbable_trial_aborts_archiving(self, template_task, tmp_path):
        # archive_trial must not merge, relocate, or preserve anything from a
        # tree that still holds the key — and the staging dir, which always
        # holds it, goes regardless.
        from osmosis_ai.rollout.context import RolloutContext

        secret = self.SECRET

        async def run(queue, config):
            trial_dir = config.trials_dir / config.trial_name
            artifacts = trial_dir / "artifacts"
            artifacts.mkdir(parents=True)
            (artifacts / "out.txt").write_text("evidence")
            locked_dir = trial_dir / "agent"
            locked_dir.mkdir()
            locked = locked_dir / "log.txt"
            locked.write_text(secret)
            locked.chmod(0o000)
            locked_dir.chmod(0o500)
            result = trial_result(
                verifier_result=SimpleNamespace(rewards={"reward": 1.0})
            )
            await queue.fire("end", SimpleNamespace(config=config, result=result))
            return result

        queue = FakeQueue(run)
        backend = HarborBackend(
            orchestrator=queue,
            tasks_dir=template_task,
            agent="terminus-2",
            trials_dir=tmp_path / "trials",
        )
        backend.rollouts_dir = tmp_path / "rollouts"
        backend.rollouts_dir.mkdir(parents=True, exist_ok=True)
        backend.artifact_root = tmp_path / "durable"
        request = ExecutionRequest(id="r1", prompt=[{"role": "user", "content": "go"}])
        locked_dir = tmp_path / "trials" / "trial-r1" / "agent"

        try:
            with pytest.raises(CredentialScrubError):
                with RolloutContext(
                    chat_completions_url="http://t/v1",
                    api_key=secret,
                    rollout_id="r1",
                ):
                    await backend.execute(request)
        finally:
            if locked_dir.exists():
                locked_dir.chmod(0o700)
                locked = locked_dir / "log.txt"
                if locked.exists():
                    locked.chmod(0o600)

        # Nothing from the unscrubbed tree reached durable storage, and the
        # credential-bearing staging dir is gone.
        assert not (tmp_path / "durable" / "r1").exists()
        assert not (tmp_path / "rollouts" / "r1").exists()

    @requires_unprivileged_posix
    async def test_setup_failure_with_unscrubbable_trial_still_reports(
        self, template_task, tmp_path
    ):
        from osmosis_ai.rollout.context import RolloutContext

        secret = self.SECRET

        async def run(queue, config):
            trial_dir = config.trials_dir / config.trial_name
            locked_dir = trial_dir / "agent"
            locked_dir.mkdir(parents=True)
            locked = locked_dir / "log.txt"
            locked.write_text(secret)
            locked.chmod(0o000)
            locked_dir.chmod(0o500)
            raise RuntimeError("infra exploded after writing the trial dir")

        queue = FakeQueue(run)
        backend = HarborBackend(
            orchestrator=queue,
            tasks_dir=template_task,
            agent="terminus-2",
            trials_dir=tmp_path / "trials",
        )
        backend.rollouts_dir = tmp_path / "rollouts"
        backend.rollouts_dir.mkdir(parents=True, exist_ok=True)
        backend.artifact_root = tmp_path / "durable"
        request = ExecutionRequest(id="r1", prompt=[{"role": "user", "content": "go"}])
        locked_dir = tmp_path / "trials" / "trial-r1" / "agent"
        try:
            with RolloutContext(
                chat_completions_url="http://t/v1", api_key=secret, rollout_id="r1"
            ):
                outcome = await backend.execute(request)
        finally:
            if locked_dir.exists():
                locked_dir.chmod(0o700)
                locked = locked_dir / "log.txt"
                if locked.exists():
                    locked.chmod(0o600)

        assert outcome.workflow.status == RolloutStatus.FAILURE
        assert outcome.grader is not None
        assert outcome.grader.status == RolloutStatus.FAILURE
        assert not (tmp_path / "rollouts" / "r1").exists()


class TestPrewarmIdentity:
    def test_prewarm_configs_are_credential_free(self, template_task, tmp_path):
        from osmosis_ai.rollout.context import RolloutContext

        for agent, check in (
            (
                "terminus-2",
                lambda cfg: (
                    "api_base" not in cfg.kwargs and "llm_kwargs" not in cfg.kwargs
                ),
            ),
            (
                "mini-swe-agent",
                lambda cfg: not any(k.startswith("OPENAI_") for k in cfg.env),
            ),
        ):
            backend = HarborBackend(
                orchestrator=TrialQueue(n_concurrent=1),
                tasks_dir=template_task,
                agent=agent,
                trials_dir=tmp_path / "trials",
            )
            # Prewarm must not pick up the ambient context's endpoint or key.
            with RolloutContext(
                chat_completions_url="http://t/v1",
                api_key="rk-1",
                rollout_id="x",
                preview_path=tmp_path / "ambient-preview.json",
            ):
                config = backend.prewarm_trial_config(HarborTask(template_task))
            assert config.install_only is True
            assert check(config.agent), agent
            assert "_osmosis_preview_path" not in config.agent.kwargs
            assert config.trial_name in backend.prewarm_trials

    async def test_prewarm_named_rollout_id_is_not_treated_as_prewarm(
        self, template_task
    ):
        """Dispatch must key on the registry, not a 'prewarm-' id pattern."""
        from types import SimpleNamespace

        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            agent="oracle",
        )
        pending = PendingTrial()
        backend.pending["prewarm-abc"] = pending

        event = SimpleNamespace(
            config=SimpleNamespace(trial_name="trial-prewarm-abc"),
            result=trial_result(),
        )
        await backend.on_trial_end(event)

        # The rollout resolved normally instead of wedging execute() forever.
        assert "prewarm-abc" not in backend.pending
        assert pending.done.done()

    async def test_prewarm_cleanup_happens_at_call_site_post_scrub(
        self, template_task, tmp_path
    ):
        seen_dirs = {}

        async def run(queue, config):
            trial_dir = config.trials_dir / config.trial_name
            trial_dir.mkdir(parents=True, exist_ok=True)
            event = __import__("types").SimpleNamespace(
                config=config, result=trial_result()
            )
            await queue.fire("start", event)
            await queue.fire("end", event)
            # The END hook must leave the tree for harbor's scrub.
            seen_dirs[config.trial_name] = trial_dir.exists()
            return trial_result()

        queue = FakeQueue(run)
        backend = HarborBackend(
            orchestrator=queue,
            tasks_dir=template_task,
            agent="terminus-2",
            trials_dir=tmp_path / "trials",
        )
        backend.rollouts_dir = tmp_path / "rollouts"
        backend.rollouts_dir.mkdir(parents=True, exist_ok=True)

        await backend.prewarm()

        assert all(seen_dirs.values())
        assert backend.prewarm_trials == set()
        assert list((tmp_path / "trials").iterdir()) == []
        assert list((tmp_path / "rollouts").iterdir()) == []

    async def test_prewarm_keeps_directories_when_cleanup_disabled(
        self, template_task, tmp_path
    ):
        async def run(queue, config):
            (config.trials_dir / config.trial_name).mkdir(parents=True)
            return trial_result()

        queue = FakeQueue(run)
        backend = HarborBackend(
            orchestrator=queue,
            tasks_dir=template_task,
            agent="terminus-2",
            trials_dir=tmp_path / "trials",
            cleanup_successful_trials=False,
        )
        backend.rollouts_dir = tmp_path / "rollouts"
        backend.rollouts_dir.mkdir(parents=True, exist_ok=True)

        await backend.prewarm()

        assert list((tmp_path / "trials").iterdir()) != []


class TestContainerInputGating:
    def test_native_track_stages_no_container_input(self, template_task, tmp_path):
        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            agent="mini-swe-agent",
        )
        backend.rollouts_dir = tmp_path / "rollouts"
        task_dir = backend.materialize_task(
            HarborTask(template_task),
            "r1",
            ContainerInput(
                rollout_id="r1",
                prompt=[{"role": "user", "content": "x"}],
                api_key="rk-1",
            ),
        )
        assert not (task_dir / "container_input.json").exists()

    def test_bundle_track_stages_container_input(self, bundle, template_task, tmp_path):
        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            bundle=bundle,
        )
        backend.rollouts_dir = tmp_path / "rollouts"
        prompt = [
            {"role": "system", "content": "Return #### <answer>."},
            {"role": "user", "content": "2 * 3"},
        ]
        task_dir = backend.materialize_task(
            HarborTask(template_task),
            "r1",
            ContainerInput(rollout_id="r1", prompt=prompt),
        )
        assert ContainerInput.read(task_dir / "container_input.json").prompt == prompt
        assert json.loads((task_dir / "instruction.md").read_text()) == prompt

    def test_native_with_grader_bundle_ships_input_only_in_tests(
        self, bundle, template_task, tmp_path
    ):
        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            agent="terminus-2",
            grader="bench.solver:G",
            bundle=bundle,
        )
        backend.rollouts_dir = tmp_path / "rollouts"
        task_dir = backend.materialize_task(
            HarborTask(template_task),
            "r1",
            ContainerInput(rollout_id="r1", prompt=[{"role": "user", "content": "x"}]),
        )
        assert not (task_dir / "container_input.json").exists()
        assert (task_dir / "tests" / "container_input.json").exists()


class TestExecutionOutcomes:
    """A channel's outcome is produced once; retries resend it byte-identical."""

    def backend_for(self, template_task, tmp_path, queue):
        backend = HarborBackend(
            orchestrator=queue,
            tasks_dir=template_task,
            agent="terminus-2",
            trials_dir=tmp_path / "trials",
        )
        backend.rollouts_dir = tmp_path / "rollouts"
        backend.rollouts_dir.mkdir(parents=True, exist_ok=True)
        backend.artifact_root = tmp_path / "durable"
        return backend

    def execute_ctx(self):
        from osmosis_ai.rollout.context import RolloutContext

        return RolloutContext(
            chat_completions_url="http://t/v1", api_key="rk-1", rollout_id="r1"
        )

    async def test_setup_failure_returns_both_results(self, template_task, tmp_path):
        async def failing_resolve(request):
            raise ValueError("harbor_task metadata is malformed")

        backend = HarborBackend(
            orchestrator=FakeQueue(),
            tasks_dir=template_task,
            agent="terminus-2",
            trials_dir=tmp_path / "trials",
        )
        backend.resolve_task = failing_resolve
        backend.rollouts_dir = tmp_path / "rollouts"
        request = ExecutionRequest(id="r1", prompt=[{"role": "user", "content": "x"}])
        with self.execute_ctx():
            outcome = await backend.execute(request)

        assert outcome.grader is not None
        failure = outcome.grader
        assert failure.status == RolloutStatus.FAILURE
        assert failure.err_category == RolloutErrorCategory.VALIDATION_ERROR
        assert failure.extra_fields["phase"] == "setup"
        assert failure.extra_fields["harbor_exception_type"] == "ValueError"

    async def test_post_end_exception_preserves_finished_outcome(
        self, template_task, tmp_path
    ):
        from types import SimpleNamespace

        from osmosis_ai.rollout.context import RolloutContext

        secret = "rk-test-post-end-cleanup"

        async def run(queue, config):
            trial_dir = config.trials_dir / config.trial_name
            trial_dir.mkdir(parents=True)
            (trial_dir / "config.json").write_text(json.dumps({"api_key": secret}))
            result = trial_result(
                verifier_result=SimpleNamespace(rewards={"reward": 1.0})
            )
            event = SimpleNamespace(config=config, result=result)
            await queue.fire("verification-start", event)
            await queue.fire("end", event)
            raise RuntimeError("harbor teardown exploded")

        queue = FakeQueue(run)
        backend = self.backend_for(template_task, tmp_path, queue)
        request = ExecutionRequest(id="r1", prompt=[{"role": "user", "content": "x"}])
        with RolloutContext(
            chat_completions_url="http://t/v1", api_key=secret, rollout_id="r1"
        ):
            outcome = await backend.execute(request)

        assert outcome.result.status == RolloutStatus.FAILURE
        assert outcome.result.err_category == RolloutErrorCategory.VALIDATION_ERROR
        assert not (tmp_path / "rollouts" / "r1").exists()
        retained = (tmp_path / "trials" / "trial-r1" / "config.json").read_text()
        assert secret not in retained
        assert "[REDACTED]" in retained

    async def test_external_cancellation_reraises(self, template_task, tmp_path):
        """Only requested cancellations may be swallowed."""
        started = asyncio.Event()

        async def run(queue, config):
            started.set()
            await asyncio.Event().wait()

        queue = FakeQueue(run)
        backend = self.backend_for(template_task, tmp_path, queue)
        request = ExecutionRequest(id="r1", prompt=[{"role": "user", "content": "x"}])

        async def execute():
            with self.execute_ctx():
                await backend.execute(request)

        task = asyncio.create_task(execute())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Residue is still cleaned and the outcome recorded on the way out.
        assert "r1" not in backend.pending
        assert backend.rollout_status("r1") == {
            "status": "cancelled",
            "reward": None,
            "err_message": None,
        }


AGENT_STARTED_AT = datetime(2026, 10, 22, 17, 30, tzinfo=UTC)


class TestAgentStartHook:
    @pytest.fixture
    def queue(self):
        return FakeQueue()

    @pytest.fixture
    def backend(self, template_task, tmp_path, queue):
        backend = HarborBackend(
            orchestrator=queue,
            tasks_dir=template_task,
            agent="terminus-2",
            trials_dir=tmp_path / "trials",
        )
        backend.rollouts_dir = tmp_path / "rollouts"
        backend.rollouts_dir.mkdir(parents=True, exist_ok=True)
        backend.artifact_root = tmp_path / "durable"
        return backend

    @staticmethod
    def admit(backend, rollout_id="r1"):
        from osmosis_ai.rollout.context import RolloutContext, RolloutProgress

        progress = RolloutProgress()
        pending = PendingTrial()
        pending.rollout_context = RolloutContext(
            rollout_id=rollout_id, progress=progress
        )
        backend.pending[rollout_id] = pending
        return progress

    @staticmethod
    def agent_start(rollout_id="r1", at=AGENT_STARTED_AT):
        return SimpleNamespace(
            config=SimpleNamespace(trial_name=f"trial-{rollout_id}"), timestamp=at
        )

    async def test_agent_start_hook_marks_progress(self, backend, queue):
        progress = self.admit(backend)

        await queue.fire("agent-start", self.agent_start())

        assert progress.agent_started_at == AGENT_STARTED_AT

    async def test_agent_start_hook_first_write_wins(self, backend, queue):
        """Multi-step trials fire AGENT_START once per step."""
        progress = self.admit(backend)

        await queue.fire("agent-start", self.agent_start())
        await queue.fire(
            "agent-start",
            self.agent_start(at=AGENT_STARTED_AT + timedelta(minutes=5)),
        )

        assert progress.agent_started_at == AGENT_STARTED_AT

    async def test_agent_start_for_a_finished_rollout_is_ignored(
        self, backend, queue, caplog
    ):
        with caplog.at_level(logging.ERROR):
            await queue.fire("agent-start", self.agent_start("gone"))

        assert "No pending trial found for rollout gone" in caplog.text

    async def test_agent_start_hook_ignores_prewarm_trials(self, backend, queue):
        progress = self.admit(backend, "prewarm-abc")
        backend.prewarm_trials.add("trial-prewarm-abc")

        await queue.fire("agent-start", self.agent_start("prewarm-abc"))

        assert progress.agent_started_at is None

    async def test_setup_failure_leaves_agent_start_unset(self, backend, queue):
        from osmosis_ai.rollout.context import RolloutContext, RolloutProgress

        async def run(queue, config):
            result = trial_result(
                exception_info=SimpleNamespace(
                    exception_type="EnvironmentStartTimeoutError",
                    exception_message="sandbox did not start",
                    exception_traceback="",
                    occurred_at=None,
                )
            )
            event = SimpleNamespace(
                config=config, result=result, timestamp=AGENT_STARTED_AT
            )
            await queue.fire("start", event)
            await queue.fire("end", event)
            return result

        queue.run = run
        progress = RolloutProgress()
        with RolloutContext(
            chat_completions_url="http://t/v1",
            api_key="rk-1",
            rollout_id="r1",
            progress=progress,
        ):
            outcome = await backend.execute(
                ExecutionRequest(id="r1", prompt=[{"role": "user", "content": "go"}])
            )

        assert outcome.result.status == RolloutStatus.FAILURE
        assert progress.agent_started_at is None


class TestFailureCategorization:
    def test_categorize_exception_maps_wire_vocabulary(self):
        from osmosis_ai.rollout.utils.errors import categorize_exception

        assert categorize_exception(TimeoutError()) == RolloutErrorCategory.TIMEOUT
        assert (
            categorize_exception(ValueError("x"))
            == RolloutErrorCategory.VALIDATION_ERROR
        )
        assert (
            categorize_exception(TypeError("x"))
            == RolloutErrorCategory.VALIDATION_ERROR
        )
        assert (
            categorize_exception(AssertionError())
            == RolloutErrorCategory.VALIDATION_ERROR
        )
        assert (
            categorize_exception(RuntimeError("x")) == RolloutErrorCategory.AGENT_ERROR
        )

    def test_failure_phase_blames_agent_for_pre_verifier_exception(self):
        from types import SimpleNamespace

        from osmosis_ai.rollout.backend.harbor.diagnostics import failure_phase

        base = datetime.now()
        verifier_span = SimpleNamespace(
            started_at=(base + timedelta(seconds=30)).astimezone(UTC),
            finished_at=(base + timedelta(seconds=60)).astimezone(UTC),
        )
        agent_span = SimpleNamespace(started_at=base, finished_at=base)
        result = SimpleNamespace(
            exception_info=SimpleNamespace(occurred_at=base),
            verifier=verifier_span,
            agent_execution=agent_span,
            agent_setup=None,
            environment_setup=None,
        )
        assert failure_phase(result) == "agent"

        # An exception after the verifier finished keeps the furthest span.
        result.exception_info = SimpleNamespace(
            occurred_at=base + timedelta(seconds=120)
        )
        assert failure_phase(result) == "verifier"

    async def test_grader_outcome_no_reward_source_is_validation_error(
        self, template_task, tmp_path
    ):
        """No reward source: the terminal outcome must say what is missing."""
        from types import SimpleNamespace

        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            agent="terminus-2",
            trials_dir=tmp_path / "trials",
        )
        event = SimpleNamespace(
            config=SimpleNamespace(trial_name="trial-r1"), result=trial_result()
        )
        outcome = backend.grader_outcome(event, "r1", PendingTrial())

        assert outcome.status == RolloutStatus.FAILURE
        assert outcome.err_category == RolloutErrorCategory.VALIDATION_ERROR
        assert "no reward source" in outcome.err_message
        assert outcome.extra_fields["phase"] == "grading"

    async def test_grader_outcome_reward_validation_reports_grading_phase(
        self, template_task, tmp_path
    ):
        from types import SimpleNamespace

        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            agent="terminus-2",
            trials_dir=tmp_path / "trials",
        )
        event = SimpleNamespace(
            config=SimpleNamespace(trial_name="trial-r1"),
            result=trial_result(
                verifier_result=SimpleNamespace(rewards={"accuracy": 1.0})
            ),
        )
        outcome = backend.grader_outcome(event, "r1", PendingTrial())

        assert outcome.err_category == RolloutErrorCategory.VALIDATION_ERROR
        assert outcome.extra_fields["phase"] == "grading"

    @pytest.mark.parametrize("reward", [float("nan"), float("inf"), "not-a-number"])
    async def test_grader_outcome_rejects_unusable_verifier_reward(
        self, template_task, tmp_path, reward
    ):
        # Assigning the reward validates, so it must not escape this method:
        # harbor emits the END hook unguarded, and an exception here would
        # skip archive_trial() and lose the trial's artifacts.
        from types import SimpleNamespace

        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            agent="terminus-2",
            trials_dir=tmp_path / "trials",
        )
        backend.primary_sample = lambda *a, **k: RolloutSample(  # type: ignore[method-assign]
            messages=[{"role": "assistant", "content": "hi"}]
        )
        event = SimpleNamespace(
            config=SimpleNamespace(trial_name="trial-r1"),
            result=trial_result(
                verifier_result=SimpleNamespace(rewards={"reward": reward})
            ),
        )

        outcome = backend.grader_outcome(event, "r1", PendingTrial())

        assert outcome.status == RolloutStatus.FAILURE
        assert outcome.err_category == RolloutErrorCategory.VALIDATION_ERROR
        assert outcome.extra_fields["phase"] == "grading"


def atif_document(**overrides):
    """A minimal valid ATIF document with the fields RL training needs."""
    doc = {
        "schema_version": "ATIF-v1.7",
        "session_id": "harbor-session-9",
        "trajectory_id": "harbor-traj-9",
        "agent": {
            "name": "terminus-2",
            "version": "1.0",
            "tool_definitions": [{"name": "bash", "parameters": {}}],
        },
        "steps": [
            {
                "step_id": 1,
                "source": "user",
                "message": "fix the bug",
            },
            {
                "step_id": 2,
                "source": "agent",
                "message": "running the tests",
                "reasoning_content": "reproduce first",
                "tool_calls": [
                    {
                        "tool_call_id": "c1",
                        "function_name": "bash",
                        "arguments": {"cmd": "pytest"},
                    }
                ],
                "observation": {
                    "results": [{"source_call_id": "c1", "content": "1 failed"}]
                },
                "metrics": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "prompt_token_ids": [1, 2, 3],
                    "completion_token_ids": [4, 5],
                    "logprobs": [-0.1, -0.2],
                },
            },
        ],
    }
    doc.update(overrides)
    return doc


class TestNativeAtif:
    def backend_for(self, template_task, tmp_path, agent="terminus-2", **kwargs):
        return HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            agent=agent,
            trials_dir=tmp_path / "trials",
            **kwargs,
        )

    def write_trajectory(self, backend, rollout_id, document):
        agent_dir = backend.trials_dir / f"trial-{rollout_id}" / "agent"
        agent_dir.mkdir(parents=True, exist_ok=True)
        (agent_dir / "trajectory.json").write_text(json.dumps(document))

    def pending_with_label(self, label=None):
        pending = PendingTrial()
        pending.label = label
        return pending

    def graded_event(self, rewards):
        from types import SimpleNamespace

        return SimpleNamespace(
            config=SimpleNamespace(trial_name="trial-r1"),
            result=trial_result(verifier_result=SimpleNamespace(rewards=rewards)),
        )

    async def test_native_sample_projected_from_atif(self, template_task, tmp_path):
        """The trial's ATIF document projects to a chat-shaped sample."""
        backend = self.backend_for(template_task, tmp_path)
        self.write_trajectory(backend, "r1", atif_document())
        pending = self.pending_with_label("row-7")

        outcome = backend.grader_outcome(
            self.graded_event({"reward": 1.0}), "r1", pending
        )

        assert outcome.status == RolloutStatus.SUCCESS
        sample = outcome.sample
        assert sample is not None
        assert sample.reward == 1.0
        assert sample.label == "row-7"
        assert sample.trajectory_messages is not None
        roles = [m["role"] for m in sample.messages]
        assert roles == ["user", "assistant", "tool"]

    async def test_reward_only_binding_succeeds_without_trajectory(
        self, template_task, tmp_path
    ):
        """Oracle writes no trajectory; it must still reach graded SUCCESS."""
        backend = self.backend_for(template_task, tmp_path, agent="oracle")
        pending = self.pending_with_label("row-1")

        outcome = backend.grader_outcome(
            self.graded_event({"reward": 1.0}), "r1", pending
        )

        assert outcome.status == RolloutStatus.SUCCESS
        assert outcome.sample is not None
        assert outcome.sample.reward == 1.0
        assert outcome.sample.trajectory_messages is None
        assert outcome.sample.label == "row-1"

    async def test_trainable_binding_missing_atif_still_fails(
        self, template_task, tmp_path
    ):
        backend = self.backend_for(template_task, tmp_path)

        outcome = backend.grader_outcome(
            self.graded_event({"reward": 1.0}), "r1", self.pending_with_label()
        )

        assert outcome.status == RolloutStatus.FAILURE
        assert outcome.err_category == RolloutErrorCategory.VALIDATION_ERROR

    async def test_non_reward_channels_fail_validation(self, template_task, tmp_path):
        """Only the 'reward' channel counts; custom channels are never guessed."""
        backend = self.backend_for(template_task, tmp_path)
        self.write_trajectory(backend, "r1", atif_document())

        outcome = backend.grader_outcome(
            self.graded_event({"accuracy": 1.0}), "r1", self.pending_with_label()
        )

        assert outcome.status == RolloutStatus.FAILURE
        assert outcome.err_category == RolloutErrorCategory.VALIDATION_ERROR


class TestBundleSampleBoundary:
    def backend_for(self, bundle, template_task, tmp_path):
        return HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            bundle=bundle,
            trials_dir=tmp_path / "trials",
        )

    def event_for(self, container_result, rewards=None):
        from types import SimpleNamespace

        result = trial_result(
            agent_result=SimpleNamespace(
                metadata=json.loads(container_result.model_dump_json())
            ),
            verifier_result=SimpleNamespace(rewards=rewards)
            if rewards is not None
            else None,
        )
        return SimpleNamespace(
            config=SimpleNamespace(trial_name="trial-r1"), result=result
        )

    def pending_with_label(self, label=None):
        pending = PendingTrial()
        pending.label = label
        return pending

    async def test_full_sample_round_trips_through_grading(
        self, bundle, template_task, tmp_path
    ):
        from osmosis_ai.rollout.types import RolloutSample

        backend = self.backend_for(bundle, template_task, tmp_path)
        sample = RolloutSample(
            messages=[{"role": "assistant", "content": "done"}],
            trajectory_messages=None,
            label="workflow-owned",
            remove_sample=True,
            metrics={"verdict": "pass"},
            extra_fields={"run": "a"},
        )
        container_result = ContainerResult(status=RolloutStatus.SUCCESS, sample=sample)

        outcome = backend.grader_outcome(
            self.event_for(container_result, rewards={"reward": 1.0}),
            "r1",
            self.pending_with_label("request-label"),
        )

        assert outcome.status == RolloutStatus.SUCCESS
        graded = outcome.sample
        assert graded is not None
        # Explicit None survived the boundary: persistence stays disabled.
        assert graded.trajectory_messages is None
        assert graded.label == "workflow-owned"
        assert graded.remove_sample is True
        assert graded.metrics["verdict"] == "pass"
        assert graded.extra_fields == {"run": "a"}

    async def test_request_label_fallback(self, bundle, template_task, tmp_path):
        from osmosis_ai.rollout.types import RolloutSample

        backend = self.backend_for(bundle, template_task, tmp_path)
        container_result = ContainerResult(
            status=RolloutStatus.SUCCESS,
            sample=RolloutSample(messages=[{"role": "assistant", "content": "x"}]),
        )

        outcome = backend.grader_outcome(
            self.event_for(container_result, rewards={"reward": 1.0}),
            "r1",
            self.pending_with_label("request-label"),
        )

        assert outcome.sample.label == "request-label"

    async def test_preset_reward_survives_when_verifier_has_no_channel(
        self, bundle, template_task, tmp_path
    ):
        from osmosis_ai.rollout.types import RolloutSample

        backend = self.backend_for(bundle, template_task, tmp_path)
        container_result = ContainerResult(
            status=RolloutStatus.SUCCESS,
            sample=RolloutSample(
                messages=[{"role": "assistant", "content": "x"}], reward=0.75
            ),
        )

        outcome = backend.grader_outcome(
            self.event_for(container_result, rewards={"a": 1.0, "b": 0.0}),
            "r1",
            self.pending_with_label(),
        )

        assert outcome.status == RolloutStatus.SUCCESS
        assert outcome.sample.reward == 0.75

    async def test_remove_sample_passes_reward_validation(
        self, bundle, template_task, tmp_path
    ):
        from osmosis_ai.rollout.types import RolloutSample

        backend = self.backend_for(bundle, template_task, tmp_path)
        container_result = ContainerResult(
            status=RolloutStatus.SUCCESS,
            sample=RolloutSample(
                messages=[{"role": "assistant", "content": "x"}],
                remove_sample=True,
            ),
        )

        outcome = backend.grader_outcome(
            self.event_for(container_result, rewards={}),
            "r1",
            self.pending_with_label(),
        )

        assert outcome.status == RolloutStatus.SUCCESS
        assert outcome.sample.remove_sample is True


class TestLoopbackChatGuard:
    """A loopback chat URL must never be injected into an off-host sandbox."""

    def backend_for(self, bundle, template_task, env_type):
        from harbor.models.trial.config import (
            EnvironmentConfig as HarborEnvironmentConfig,
        )

        return HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            bundle=bundle,
            environment_config=HarborEnvironmentConfig(type=env_type),
        )

    def test_loopback_url_with_cloud_environment_is_refused(
        self, bundle, template_task
    ):
        from harbor.models.environment_type import EnvironmentType

        from osmosis_ai.rollout.context import RolloutContext

        backend = self.backend_for(bundle, template_task, EnvironmentType.DAYTONA)
        with RolloutContext(
            chat_completions_url="http://127.0.0.1:5555/v1/rollouts/r1",
            api_key="k",
            rollout_id="r1",
        ):
            with pytest.raises(ValueError, match="--tunnel cloudflared"):
                backend.build_input(request_for([{"role": "user", "content": "x"}]))

    def test_oracle_with_cloud_environment_needs_no_tunnel(self, template_task):
        # Oracle is wired to nothing and produces no model traffic, so an
        # unreachable loopback endpoint cannot hang it — the guard must not
        # demand a tunnel from the one agent that never dials the URL.
        from harbor.models.environment_type import EnvironmentType
        from harbor.models.trial.config import (
            EnvironmentConfig as HarborEnvironmentConfig,
        )

        from osmosis_ai.rollout.context import RolloutContext

        backend = HarborBackend(
            orchestrator=TrialQueue(n_concurrent=1),
            tasks_dir=template_task,
            agent="oracle",
            environment_config=HarborEnvironmentConfig(type=EnvironmentType.DAYTONA),
        )
        with RolloutContext(
            chat_completions_url="http://127.0.0.1:5555/v1/rollouts/r1",
            api_key="k",
            rollout_id="r1",
        ):
            container_input = backend.build_input(
                request_for([{"role": "user", "content": "x"}])
            )
        assert (
            container_input.chat_completions_url
            == "http://127.0.0.1:5555/v1/rollouts/r1"
        )

    def test_public_url_with_cloud_environment_passes_through(
        self, bundle, template_task
    ):
        from harbor.models.environment_type import EnvironmentType

        from osmosis_ai.rollout.context import RolloutContext

        backend = self.backend_for(bundle, template_task, EnvironmentType.DAYTONA)
        url = "https://fake-name.trycloudflare.com/v1/rollouts/r1"
        with RolloutContext(chat_completions_url=url, api_key="k", rollout_id="r1"):
            container_input = backend.build_input(
                request_for([{"role": "user", "content": "x"}])
            )
        assert container_input.chat_completions_url == url

    def test_docker_on_macos_rewrites_loopback(
        self, bundle, template_task, monkeypatch
    ):
        from harbor.models.environment_type import EnvironmentType

        from osmosis_ai.rollout.backend.harbor import environment as env_module
        from osmosis_ai.rollout.context import RolloutContext

        monkeypatch.setattr(env_module.platform, "system", lambda: "Darwin")
        backend = self.backend_for(bundle, template_task, EnvironmentType.DOCKER)
        with RolloutContext(
            chat_completions_url="http://127.0.0.1:5555/v1/rollouts/r1",
            api_key="k",
            rollout_id="r1",
        ):
            container_input = backend.build_input(
                request_for([{"role": "user", "content": "x"}])
            )
        assert "host.docker.internal" in container_input.chat_completions_url

    def test_docker_on_linux_is_refused_instead_of_hanging(
        self, bundle, template_task, monkeypatch
    ):
        from harbor.models.environment_type import EnvironmentType

        from osmosis_ai.rollout.backend.harbor import environment as env_module
        from osmosis_ai.rollout.context import RolloutContext

        # No loopback rewrite exists off macOS, so the container would dial
        # an unreachable 127.0.0.1 and hang silently until its timeout.
        monkeypatch.setattr(env_module.platform, "system", lambda: "Linux")
        backend = self.backend_for(bundle, template_task, EnvironmentType.DOCKER)
        with RolloutContext(
            chat_completions_url="http://127.0.0.1:5555/v1/rollouts/r1",
            api_key="k",
            rollout_id="r1",
        ):
            with pytest.raises(ValueError, match="--tunnel cloudflared"):
                backend.build_input(request_for([{"role": "user", "content": "x"}]))

    def test_singularity_shares_the_host_network_and_keeps_loopback(
        self, bundle, template_task
    ):
        from harbor.models.environment_type import EnvironmentType

        from osmosis_ai.rollout.context import RolloutContext

        backend = self.backend_for(bundle, template_task, EnvironmentType.SINGULARITY)
        url = "http://127.0.0.1:5555/v1/rollouts/r1"
        with RolloutContext(chat_completions_url=url, api_key="k", rollout_id="r1"):
            container_input = backend.build_input(
                request_for([{"role": "user", "content": "x"}])
            )
        assert container_input.chat_completions_url == url

    def test_missing_chat_url_is_not_guarded(self, bundle, template_task):
        from harbor.models.environment_type import EnvironmentType

        from osmosis_ai.rollout.context import RolloutContext

        backend = self.backend_for(bundle, template_task, EnvironmentType.DAYTONA)
        with RolloutContext(api_key="k", rollout_id="r1"):
            container_input = backend.build_input(
                request_for([{"role": "user", "content": "x"}])
            )
        assert container_input.chat_completions_url == ""
