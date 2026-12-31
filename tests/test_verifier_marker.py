import json
from pathlib import Path
from typing import Any

import pytest
from conftest import eval_dict, make_task

from agent_harness_lab.core.config import EvalConfig, HarnessConfig
from agent_harness_lab.core.results import Outcome
from agent_harness_lab.dataset.loaders import _task_ref
from agent_harness_lab.evaluation import harbor
from agent_harness_lab.evaluation.base import TrialSpec
from agent_harness_lab.evaluation.harbor_results import HarborTrial

FIXTURES = Path(__file__).parent / "fixtures" / "harbor"
MARKER = "SWEBench Multilingual results starts here"


def convert(
    tmp_path: Path,
    tasks: Path,
    reward: float,
    stdout: str | None,
    marker: str | None = MARKER,
    artifacts: str | None = None,
    mode: str = "shared",
) -> Any:
    data = json.loads((FIXTURES / "0.27.0-nop" / "result.json").read_text())
    data["verifier_result"] = {"rewards": {"reward": reward}}
    trial = HarborTrial.model_validate(data)
    dataset: dict[str, Any] = {"name": "d", "source": {"type": "local", "path": str(tasks)}, "split": "smoke"}
    if marker:
        dataset["verifier_marker"] = marker
    config = EvalConfig.model_validate(
        eval_dict(
            tasks,
            tmp_path,
            model={"id": "none"},
            inference={"backend": "none"},
            harnesses=[{"name": "nop", "version": "1.0.0"}],
            datasets=[dataset],
            runner={"type": "harbor", "version": "0.27.0"},
        )
    )
    trial_dir = tmp_path / "trial"
    (trial_dir / "verifier").mkdir(parents=True)
    if stdout is not None:
        (trial_dir / "verifier" / "test-stdout.txt").write_text(stdout)
    if artifacts is not None:
        (trial_dir / "artifacts").mkdir()
        (trial_dir / "artifacts" / "manifest.json").write_text(artifacts)
    task = make_task(tasks, f"x{tmp_path.name}")
    with (task / "task.toml").open("a") as toml:
        toml.write(f'\n[verifier]\nenvironment_mode = "{mode}"\n')
    spec = TrialSpec(
        "d",
        _task_ref(task),
        HarnessConfig(name="nop", version="1.0.0"),
        1,
        0,
    )
    return harbor.convert(config, spec, trial, trial_dir)


def test_a_reward_without_a_parsed_result_is_a_verifier_error_not_a_model_failure(
    tmp_path: Path, tasks: Path
) -> None:
    swe_failure = "error: Failed to download cpython ...\n+ exit_code=2\n+ echo 0\n+ exit 2\n"
    result = convert(tmp_path, tasks, 0.0, swe_failure)
    assert result.outcome is Outcome.VERIFIER_ERROR and "printed no result" in (result.error or "")
    assert not result.outcome.graded


@pytest.mark.parametrize(("reward", "outcome"), [(0.0, Outcome.FAILED), (1.0, Outcome.SOLVED)])
def test_a_parsed_result_keeps_the_reward(
    tmp_path: Path, tasks: Path, reward: float, outcome: Outcome
) -> None:
    assert convert(tmp_path, tasks, reward, f"x\n{MARKER}\nFAILED\n").outcome is outcome


def test_a_missing_output_file_or_no_marker_configured(tmp_path: Path, tasks: Path) -> None:
    assert convert(tmp_path, tasks, 1.0, None).outcome is Outcome.VERIFIER_ERROR
    assert convert(tmp_path / "b", tasks, 0.0, "anything", marker=None).outcome is Outcome.FAILED


def _manifest(app: str, logs: str = "ok") -> str:
    return json.dumps([{"source": "/logs/artifacts", "status": logs}, {"source": "/app", "status": app}])


@pytest.mark.parametrize("reward", [0.0, 1.0])
def test_a_partial_copy_of_the_agents_work_is_not_graded(tmp_path: Path, tasks: Path, reward: float) -> None:
    result = convert(
        tmp_path, tasks, reward, None, marker=None, artifacts=_manifest("failed"), mode="separate"
    )
    assert result.outcome is Outcome.VERIFIER_ERROR and "/app not fully copied" in (result.error or "")


def test_an_unreadable_artifacts_manifest_is_not_graded(tmp_path: Path, tasks: Path) -> None:
    result = convert(tmp_path, tasks, 1.0, None, marker=None, artifacts="[{", mode="separate")
    assert result.outcome is Outcome.VERIFIER_ERROR


@pytest.mark.parametrize(
    ("artifacts", "mode"),
    [
        (_manifest("ok"), "separate"),
        (_manifest("ok", logs="failed"), "separate"),  # Harbor's own optional directory
        (None, "separate"),
        (_manifest("failed"), "shared"),  # graded in place, the copy is not used
    ],
)
def test_a_complete_or_unused_copy_keeps_the_reward(
    tmp_path: Path, tasks: Path, artifacts: str | None, mode: str
) -> None:
    result = convert(tmp_path, tasks, 1.0, None, marker=None, artifacts=artifacts, mode=mode)
    assert result.outcome is Outcome.SOLVED


def test_a_trajectory_that_mentions_the_benchmarks_sources_is_invalid_not_solved(
    tmp_path: Path, tasks: Path
) -> None:
    def run(log: str, sub: str) -> Any:
        base = tmp_path / sub
        base.mkdir()
        data = json.loads((FIXTURES / "0.27.0-nop" / "result.json").read_text())
        data["verifier_result"] = {"rewards": {"reward": 1.0}}
        trial = HarborTrial.model_validate(data)
        dataset = {
            "name": "d",
            "source": {"type": "local", "path": str(tasks)},
            "split": "smoke",
            "contamination_patterns": ["GitHub.com/harbor-framework"],
        }
        config = EvalConfig.model_validate(
            eval_dict(
                tasks,
                base,
                model={"id": "none"},
                inference={"backend": "none"},
                harnesses=[{"name": "nop", "version": "1.0.0"}],
                datasets=[dataset],
                runner={"type": "harbor", "version": "0.27.0"},
            )
        )
        (base / "trial" / "agent" / "setup").mkdir(parents=True)
        (base / "trial" / "agent" / "pi.txt").write_text(log)
        (base / "trial" / "agent" / "setup" / "install.log").write_text(
            "https://github.com/harbor-framework/x"
        )
        ref = _task_ref(make_task(tasks, f"y{sub}"))
        spec = TrialSpec("d", ref, HarnessConfig(name="nop", version="1.0.0"), 1, 0)
        return harbor.convert(config, spec, trial, base / "trial")

    clean = run("curl https://example.org/data.csv", "a")
    assert clean.outcome is Outcome.SOLVED  # setup logs are not the agent's own doing
    hit = run("git clone https://github.com/harbor-framework/terminal-bench-2-1", "b")
    assert hit.outcome is Outcome.VERIFIER_ERROR and "possible contamination" in (hit.error or "")


def test_strict_pass_rate_counts_every_verifier_error_as_a_failure() -> None:
    from conftest import trial

    from agent_harness_lab.evaluation.analysis import _cell
    from agent_harness_lab.evaluation.metrics import summarize

    rows = [
        trial("a", "solved", simulated=False),
        trial("b", "failed", simulated=False),
        trial("c", "verifier_error", simulated=False, error="no result"),
        trial("d", "verifier_error", simulated=False, error="no result"),
        trial("e", "infra_error", simulated=False),
    ]
    summary = summarize(rows)[0]
    assert summary.pass_at_1 == 0.5  # solved / graded
    assert summary.strict_pass_at_1 == 0.25  # solved / (graded + verifier errors); infra stays out
    cell = _cell("c", "d", "pi", rows, None, {})
    assert cell.solve_rate == 0.5 and cell.strict_solve_rate == 0.25 and cell.n_verifier_errors == 2
