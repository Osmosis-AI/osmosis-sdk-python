"""In-container runner: the sample must cross the container boundary whole."""

import asyncio
import json
import threading
import time
from typing import Any

import pytest

import osmosis_ai.rollout.container.files as files
import osmosis_ai.rollout.container.runner as runner
from osmosis_ai.rollout.container.files import (
    INPUT_FILENAME,
    RESULT_FILENAME,
    ContainerInput,
    ContainerResult,
)
from osmosis_ai.rollout.container.trajectories import messages_from_trajectory
from osmosis_ai.rollout.context import SampleSource, get_rollout_context
from osmosis_ai.rollout.types import RolloutSample, RolloutStatus
from osmosis_ai.rollout.types.output import AgentWorkflowOutput


class RecordedSource(SampleSource):
    def __init__(self, sample: RolloutSample):
        self.sample = sample

    async def get_sample(self) -> RolloutSample:
        return self.sample


def workflow_returning(value: Any, sample: RolloutSample | None = None):
    class Workflow:
        def __init__(self, config: Any) -> None:
            pass

        async def run(self, ctx: Any) -> Any:
            if sample is not None:
                context = get_rollout_context()
                assert context is not None
                context.set_sample_source(RecordedSource(sample))
            return value

    return Workflow


def stage_input(tmp_path) -> None:
    ContainerInput(
        rollout_id="r1", prompt=[{"role": "user", "content": "solve"}]
    ).write(tmp_path / INPUT_FILENAME)


class TestFallbackSampleBoundary:
    async def test_fallback_sample_round_trips_field_for_field(
        self, monkeypatch, tmp_path
    ):
        """run()->None: every sample field must survive the file boundary."""
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)
        stage_input(tmp_path)
        sample = RolloutSample(
            messages=[{"role": "assistant", "content": "done"}],
            trajectory_messages=None,
            label="workflow-label",
            reward=0.25,
            remove_sample=True,
            metrics={"turns": 2, "verdict": "pass"},
            extra_fields={"run": "a"},
        )

        result = await runner.run_agent(workflow_returning(None, sample), None)
        result.write(tmp_path / RESULT_FILENAME)
        loaded = ContainerResult.read(tmp_path / RESULT_FILENAME)

        assert loaded.status == RolloutStatus.SUCCESS
        assert loaded.sample is not None
        assert loaded.sample.trajectory_messages is None
        assert loaded.sample.label == "workflow-label"
        assert loaded.sample.reward == 0.25
        assert loaded.sample.remove_sample is True
        assert loaded.sample.metrics == {"turns": 2, "verdict": "pass"}
        assert loaded.sample.extra_fields == {"run": "a"}
        # The projection stays for older readers, numeric metrics only.
        assert loaded.output is not None
        assert loaded.output.metrics == {"turns": 2.0}

    async def test_fallback_sample_default_trajectory_survives(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)
        stage_input(tmp_path)
        messages = [{"role": "assistant", "content": "hi"}]
        sample = RolloutSample(messages=messages)

        result = await runner.run_agent(workflow_returning(None, sample), None)
        result.write(tmp_path / RESULT_FILENAME)
        loaded = ContainerResult.read(tmp_path / RESULT_FILENAME)

        assert loaded.sample is not None
        assert list(loaded.sample.trajectory_messages or []) == messages

    async def test_explicit_output_carries_no_sample(self, monkeypatch, tmp_path):
        """A workflow that returned its own output chose its own contract."""
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)
        stage_input(tmp_path)

        result = await runner.run_agent(
            workflow_returning([{"role": "assistant", "content": "y"}]), None
        )

        assert result.sample is None
        assert result.output is not None
        assert result.output.messages == [{"role": "assistant", "content": "y"}]

    async def test_non_finite_ambient_metrics_are_dropped_from_projection(
        self, monkeypatch, tmp_path
    ):
        """Bad ambient telemetry must not fail the rollout or lose the sample."""
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)
        stage_input(tmp_path)
        sample = RolloutSample(
            messages=[{"role": "assistant", "content": "done"}],
            metrics={"turns": 2, "loss": float("nan")},
        )

        result = await runner.run_agent(workflow_returning(None, sample), None)

        assert result.status == RolloutStatus.SUCCESS
        assert result.sample is not None
        assert result.sample.metrics["turns"] == 2
        assert result.output is not None
        assert result.output.metrics == {"turns": 2.0}


class TestLivePreviewBoundary:
    async def test_workflow_completion_does_not_wait_for_preview_cancellation(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)
        preview_path = tmp_path / "private-preview" / "snapshot.json"
        ContainerInput(rollout_id="r1", preview_path=str(preview_path)).write(
            tmp_path / INPUT_FILENAME
        )
        started = asyncio.Event()
        release = asyncio.Event()
        completed = asyncio.Event()

        class Source(RecordedSource):
            async def get_preview(self, max_messages):
                started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    await release.wait()
                completed.set()
                return self.sample

        class Workflow:
            def __init__(self, config):
                pass

            async def run(self, ctx):
                context = get_rollout_context()
                assert context is not None
                context.set_sample_source(
                    Source(
                        RolloutSample(
                            messages=[{"role": "assistant", "content": "done"}]
                        )
                    )
                )
                await started.wait()

        try:
            result = await asyncio.wait_for(runner.run_agent(Workflow, None), timeout=1)
            assert result.status == RolloutStatus.SUCCESS
            assert not completed.is_set()
        finally:
            release.set()
            await asyncio.wait_for(completed.wait(), timeout=1)

        assert not preview_path.exists()

    def test_agent_main_writes_result_without_joining_preview_conversion(
        self, monkeypatch, tmp_path
    ):
        from osmosis_ai.rollout.trajectory import preview

        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)
        preview_path = tmp_path / "private-preview" / "snapshot.json"
        ContainerInput(rollout_id="r1", preview_path=str(preview_path)).write(
            tmp_path / INPUT_FILENAME
        )
        entered, release = threading.Event(), threading.Event()
        convert = preview.convert_sample_to_trajectory

        def slow_conversion(*args, **kwargs):
            entered.set()
            release.wait(timeout=5)
            return convert(*args, **kwargs)

        monkeypatch.setattr(preview, "convert_sample_to_trajectory", slow_conversion)
        messages = [{"role": "assistant", "content": "done"}]

        class Source(RecordedSource):
            async def get_preview(self, max_messages):
                return self.sample

        class Workflow:
            def __init__(self, config):
                pass

            async def run(self, ctx):
                context = get_rollout_context()
                assert context is not None
                context.set_sample_source(Source(RolloutSample(messages=messages)))
                while not entered.is_set():
                    await asyncio.sleep(0.01)
                return messages

        # Without the fix, interpreter-joined work ends only when this fires.
        timer = threading.Timer(3, release.set)
        timer.start()
        try:
            started = time.monotonic()
            runner.agent_main(Workflow)
            elapsed = time.monotonic() - started
            assert not release.is_set()
        finally:
            release.set()
            timer.cancel()

        assert elapsed < 2
        result = ContainerResult.read(tmp_path / RESULT_FILENAME)
        assert result.status == RolloutStatus.SUCCESS
        assert not preview_path.exists()

    async def test_preview_is_written_before_workflow_finishes(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)
        preview_path = tmp_path / "private-preview" / "snapshot.json"
        ContainerInput(rollout_id="r1", preview_path=str(preview_path)).write(
            tmp_path / INPUT_FILENAME
        )
        release = asyncio.Event()
        sample_calls = 0
        final_sample = RolloutSample(
            messages=[{"role": "assistant", "content": "final"}], reward=0.75
        )

        class Source(SampleSource):
            async def get_preview(self, max_messages):
                return RolloutSample(
                    messages=[{"role": "assistant", "content": "in progress"}]
                )

            async def get_sample(self):
                nonlocal sample_calls
                sample_calls += 1
                return final_sample

        class Workflow:
            def __init__(self, config):
                pass

            async def run(self, ctx):
                context = get_rollout_context()
                assert context is not None
                context.set_sample_source(Source())
                await release.wait()

        task = asyncio.create_task(runner.run_agent(Workflow, None))
        try:
            async with asyncio.timeout(1):
                while not preview_path.exists():
                    await asyncio.sleep(0)
            assert not task.done()
            preview = json.loads(preview_path.read_text())
            assert preview["steps"][-1]["message"] == "in progress"
            assert sample_calls == 0
            assert not (tmp_path / "trajectory.json").exists()
        finally:
            release.set()
            result = await task

        assert sample_calls == 1
        assert result.sample is final_sample
        assert result.sample.reward == 0.75
        assert (
            json.loads((tmp_path / "trajectory.json").read_text())["steps"][-1][
                "message"
            ]
            == "final"
        )

    @pytest.mark.parametrize("enabled_path", [False, True])
    async def test_disabled_preview_never_reads_source(
        self, monkeypatch, tmp_path, enabled_path
    ):
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)
        preview_path = tmp_path / "private-preview" / "snapshot.json"
        ContainerInput(
            rollout_id="r1",
            preview_path=str(preview_path) if enabled_path else None,
        ).write(tmp_path / INPUT_FILENAME)
        preview_calls = 0

        class Source(RecordedSource):
            async def get_preview(self, max_messages):
                nonlocal preview_calls
                preview_calls += 1
                return self.sample

        class Workflow:
            def __init__(self, config):
                pass

            async def run(self, ctx):
                context = get_rollout_context()
                assert context is not None
                if enabled_path:
                    context.preview_enabled = False
                context.set_sample_source(
                    Source(
                        RolloutSample(
                            messages=[{"role": "assistant", "content": "done"}]
                        )
                    )
                )
                await asyncio.sleep(0)

        result = await runner.run_agent(Workflow, None)

        assert result.status == RolloutStatus.SUCCESS
        assert preview_calls == 0
        assert not preview_path.exists()


class TestUnsupportedOutputs:
    async def test_mutated_non_finite_metrics_rejected(self, monkeypatch, tmp_path):
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)
        stage_input(tmp_path)
        output = AgentWorkflowOutput(metrics={"score": 1.0})
        output.metrics["score"] = float("nan")

        with pytest.raises(ValueError, match="finite"):
            await runner.run_agent(workflow_returning(output), None)

    async def test_explicit_output_accepted(self, monkeypatch, tmp_path):
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)
        stage_input(tmp_path)
        output = AgentWorkflowOutput(messages=[{"role": "assistant", "content": "y"}])

        result = await runner.run_agent(workflow_returning(output), None)
        assert result.status == RolloutStatus.SUCCESS


class TestGraderSampleSource:
    def test_load_sample_prefers_full_sample(self, monkeypatch, tmp_path):
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)
        sample = RolloutSample(
            messages=[{"role": "assistant", "content": "full"}],
            label="from-sample",
            metrics={"verdict": "pass"},
        )
        ContainerResult(
            status=RolloutStatus.SUCCESS,
            sample=sample,
            output=AgentWorkflowOutput(
                messages=[{"role": "assistant", "content": "projected"}]
            ),
        ).write(tmp_path / RESULT_FILENAME)

        loaded = runner.load_sample()

        assert loaded is not None
        assert loaded.label == "from-sample"
        assert loaded.messages[0]["content"] == "full"

    def test_load_sample_falls_back_to_projection(self, monkeypatch, tmp_path):
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)
        ContainerResult(
            status=RolloutStatus.SUCCESS,
            output=AgentWorkflowOutput(
                messages=[{"role": "assistant", "content": "projected"}],
                metrics={"turns": 1.0},
            ),
        ).write(tmp_path / RESULT_FILENAME)

        loaded = runner.load_sample()

        assert loaded is not None
        assert loaded.messages[0]["content"] == "projected"
        assert loaded.metrics == {"turns": 1.0}

    def test_load_sample_falls_back_to_trajectory_file(self, monkeypatch, tmp_path):
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)
        (tmp_path / "trajectory.json").write_text(
            json.dumps({"steps": [{"source": "agent", "message": "from atif"}]})
        )

        loaded = runner.load_sample()

        assert loaded is not None
        assert loaded.messages == [{"role": "assistant", "content": "from atif"}]


def grader_that(reward: float | None, remove: bool):
    class Grader:
        def __init__(self, config: Any) -> None:
            pass

        async def grade(self, ctx: Any) -> None:
            if reward is not None:
                ctx.set_reward(reward)
            if remove:
                ctx.sample.remove_sample = True

    return Grader


class TestGraderMainRemovedSample:
    @pytest.fixture
    def container(self, monkeypatch, tmp_path):
        verifier = tmp_path / "verifier"
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)
        monkeypatch.setattr(runner, "TESTS_DIR", tmp_path / "tests")
        monkeypatch.setattr(runner, "VERIFIER_LOGS_DIR", verifier)
        monkeypatch.setattr(files, "VERIFIER_LOGS_DIR", verifier)
        monkeypatch.setattr(runner, "HARBOR_ARTIFACTS_DIR", tmp_path / "artifacts")
        stage_input(tmp_path)

        def run(grader: Any, *, removed_by_workflow: bool = False) -> dict:
            ContainerResult(
                status=RolloutStatus.SUCCESS,
                sample=RolloutSample(
                    messages=[{"role": "assistant", "content": "x"}],
                    remove_sample=removed_by_workflow,
                ),
            ).write(tmp_path / RESULT_FILENAME)
            runner.grader_main(grader)
            return json.loads((verifier / "reward.json").read_text())

        return run

    @pytest.mark.parametrize("reward", [1.0, 0.0])
    def test_grader_removal_reaches_reward_file(self, container, reward):
        assert container(grader_that(reward, remove=True)) == {
            "reward": reward,
            "remove_sample": 1,
        }

    def test_grader_removal_without_reward_still_writes_reward_file(self, container):
        assert container(grader_that(None, remove=True)) == {
            "reward": 0.0,
            "remove_sample": 1,
        }

    def test_workflow_removal_without_reward_still_writes_reward_file(self, container):
        rewards = container(grader_that(None, remove=False), removed_by_workflow=True)

        assert rewards == {"reward": 0.0, "remove_sample": 1}

    def test_kept_sample_writes_reward_only(self, container):
        assert container(grader_that(0.5, remove=False)) == {"reward": 0.5}

    def test_kept_sample_without_reward_still_fails(self, container):
        with pytest.raises(RuntimeError, match="no reward after grading"):
            container(grader_that(None, remove=False))


class TestMessagesFromTrajectory:
    def test_raw_messages_document_passes_through(self):
        doc = {"messages": [{"role": "user", "content": "hi"}]}
        assert messages_from_trajectory(doc) == [{"role": "user", "content": "hi"}]

    def test_atif_steps_keep_tool_calls_and_observations(self):
        """Tool results must come back as tool turns."""
        doc = {
            "steps": [
                {"source": "user", "message": "fix it"},
                {
                    "source": "agent",
                    "message": "running ls",
                    "reasoning_content": "look around first",
                    "tool_calls": [
                        {
                            "tool_call_id": "c1",
                            "function_name": "bash",
                            "arguments": {"cmd": "ls"},
                        }
                    ],
                    "observation": {
                        "results": [{"source_call_id": "c1", "content": "file.txt"}]
                    },
                },
                {"source": "agent", "message": "done"},
            ]
        }

        messages = messages_from_trajectory(doc)

        assert messages == [
            {"role": "user", "content": "fix it"},
            {
                "role": "assistant",
                "content": "running ls",
                "reasoning_content": "look around first",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"cmd": "ls"}'},
                    }
                ],
            },
            {"role": "tool", "content": "file.txt", "tool_call_id": "c1"},
            {"role": "assistant", "content": "done"},
        ]

    def test_unmatched_observation_result_has_no_call_id(self):
        doc = {
            "steps": [
                {
                    "source": "agent",
                    "message": "checking",
                    "observation": {"results": [{"content": "ambient output"}]},
                }
            ]
        }
        messages = messages_from_trajectory(doc)
        assert messages[1] == {"role": "tool", "content": "ambient output"}


MESSAGES = [
    {"role": "system", "content": "multiply things"},
    {"role": "user", "content": "val1 = 2\nval2 = 3"},
    {"role": "assistant", "content": "#### 6"},
]


class TestWriteTrajectoryDocument:
    def test_writes_atif_from_sample(self, tmp_path, monkeypatch):
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)
        sample = RolloutSample(messages=MESSAGES)

        runner.write_trajectory_json(sample, AgentWorkflowOutput(), "r-1")

        doc = json.loads((tmp_path / "trajectory.json").read_text())
        assert doc["session_id"] == "r-1"
        assert doc["agent"]["name"] == "osmosis-rollout-sdk"
        sources = [step["source"] for step in doc["steps"]]
        assert sources == ["system", "user", "agent"]
        assert "#### 6" in doc["steps"][-1]["message"]

    def test_falls_back_to_output_messages(self, tmp_path, monkeypatch):
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)
        output = AgentWorkflowOutput(messages=MESSAGES)

        runner.write_trajectory_json(None, output, "r-2")

        doc = json.loads((tmp_path / "trajectory.json").read_text())
        assert doc["trajectory_id"] == "r-2"

    def test_no_messages_writes_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)

        runner.write_trajectory_json(None, AgentWorkflowOutput(), "r-3")

        assert not (tmp_path / "trajectory.json").exists()

    def test_persistence_opt_out_writes_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)
        sample = RolloutSample(messages=MESSAGES, trajectory_messages=None)

        runner.write_trajectory_json(sample, AgentWorkflowOutput(), "r-4")

        assert not (tmp_path / "trajectory.json").exists()

    def test_writes_atif_without_harbor_installed(self, tmp_path, monkeypatch):
        """The task container installs the bundle, never the harbor extra."""
        import builtins

        real_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name.partition(".")[0] == "harbor":
                raise ModuleNotFoundError("No module named 'harbor'", name="harbor")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", guarded_import)
        monkeypatch.setattr(runner, "AGENT_LOGS_DIR", tmp_path)

        runner.write_trajectory_json(
            RolloutSample(messages=MESSAGES), AgentWorkflowOutput(), "r-5"
        )

        doc = json.loads((tmp_path / "trajectory.json").read_text())
        assert doc["session_id"] == "r-5"
