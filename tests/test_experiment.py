import json
import platform
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from agent_harness_lab.core import experiment
from agent_harness_lab.core.config import EvalConfig
from agent_harness_lab.core.experiment import run_evaluation, trial_seed
from agent_harness_lab.core.manifest import Manifest
from agent_harness_lab.core.results import Outcome, TrialResult
from agent_harness_lab.errors import ConfigError, RunError
from agent_harness_lab.evaluation.runners import MockRunner
from agent_harness_lab.reporting.writers import read_results


def test_run_is_deterministic_and_complete(config: EvalConfig) -> None:
    run_dir = run_evaluation(config)
    first = (run_dir / "results.jsonl").read_text()
    manifest = Manifest.read(run_dir)
    assert manifest.status == "completed" and manifest.simulated
    assert manifest.n_planned == manifest.n_recorded == 12
    assert manifest.datasets[0].revision.startswith("sha256:")
    assert manifest.harnesses[0].observed_versions == ["mock-1.0.0"]
    assert len(manifest.config_hash) == 64
    assert "SIMULATED" in (run_dir / "report.md").read_text()
    run_evaluation(config, overwrite=True)
    assert (run_dir / "results.jsonl").read_text() == first


def test_seed_changes_results(config: EvalConfig) -> None:
    run_dir = run_evaluation(config)
    first = read_results(run_dir)
    run_evaluation(config.model_copy(update={"seed": 8}), overwrite=True)
    assert read_results(run_dir) != first


def test_trial_seed_is_stable() -> None:
    assert trial_seed(0, "d", "t", 1) == trial_seed(0, "d", "t", 1)
    assert len({trial_seed(0, "d", "t", a) for a in range(50)}) == 50


def test_existing_runs_are_protected(config: EvalConfig) -> None:
    run_dir = run_evaluation(config)
    with pytest.raises(RunError, match="already exists"):
        run_evaluation(config)
    (run_dir / "notes.txt").write_text("mine")
    with pytest.raises(RunError, match="refusing"):
        run_evaluation(config, overwrite=True)
    assert (run_dir / "notes.txt").read_text() == "mine"
    assert (run_dir / "manifest.json").exists()


def test_failure_keeps_finished_trials(config: EvalConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    real = MockRunner.run

    def broken(self: MockRunner, *args: object) -> Iterator[TrialResult]:
        it = real(self, *args)  # type: ignore[arg-type]
        yield next(it)
        raise OSError("disk gone")

    monkeypatch.setattr(MockRunner, "run", broken)
    with pytest.raises(OSError, match="disk gone"):
        run_evaluation(config)
    run_dir = Path(config.output_dir) / config.name
    manifest = Manifest.read(run_dir)
    assert manifest.status == "failed" and "disk gone" in (manifest.error or "")
    assert manifest.n_recorded == len(read_results(run_dir)) == 1


@pytest.mark.parametrize("fault", ["missing", "duplicate", "unsimulated"])
def test_misbehaving_runners_are_caught(
    config: EvalConfig, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    real = MockRunner.run

    def bad(self: MockRunner, *args: object) -> Iterator[TrialResult]:
        results = list(real(self, *args))  # type: ignore[arg-type]
        if fault == "missing":
            return iter(results[:-1])
        if fault == "duplicate":
            return iter([*results, results[0]])
        return iter([results[0].model_copy(update={"simulated": False})])

    monkeypatch.setattr(MockRunner, "run", bad)
    with pytest.raises(RunError):
        run_evaluation(config)


def test_nothing_is_written_when_preflight_fails(config: EvalConfig) -> None:
    bad = config.model_copy(
        update={"runner": config.runner.model_copy(update={"solve_rate_by_harness": {"typo": 0.5}})}
    )
    with pytest.raises(ConfigError, match="typo"):
        run_evaluation(bad)
    assert not Path(config.output_dir).exists()


def test_unknown_harness_lists_choices(config: EvalConfig) -> None:
    bad = config.model_copy(update={"harnesses": [config.harnesses[0].model_copy(update={"name": "nope"})]})
    with pytest.raises(ConfigError, match="available: nop, opencode, opencode-v2, oracle, pi"):
        run_evaluation(bad)


def test_infra_errors_and_parquet(config: EvalConfig) -> None:
    import pyarrow.parquet as pq

    data = config.model_dump()
    data["runner"]["infra_error_rate"] = 0.5
    data["report"]["formats"] = ["parquet", "markdown"]
    run_dir = run_evaluation(EvalConfig.model_validate(data))
    results = read_results(run_dir)
    assert {r.outcome for r in results} >= {Outcome.INFRA_ERROR}
    rows = pq.read_table(run_dir / "results.parquet").to_pylist()
    assert len(rows) == len(results)
    for row, result in zip(rows, results, strict=True):
        rewards = None if row["rewards"] is None else dict(row["rewards"])
        assert rewards == result.rewards and row["input_tokens"] == result.input_tokens


def test_corrupt_results(config: EvalConfig) -> None:
    run_dir = run_evaluation(config)
    path = run_dir / "results.jsonl"
    path.write_text(path.read_text() + path.read_text().splitlines()[0] + "\n")
    with pytest.raises(RunError, match="duplicate"):
        read_results(run_dir)
    path.write_text("{}\n")
    with pytest.raises(RunError, match="invalid record"):
        read_results(run_dir)
    (run_dir / "manifest.json").write_text(json.dumps({"x": 1}))
    with pytest.raises(RunError, match="invalid manifest"):
        Manifest.read(run_dir)


def test_parquet_dependency_is_checked_first(config: EvalConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(formats: object) -> None:
        raise ConfigError("parquet")

    monkeypatch.setattr(experiment, "check_formats", missing)
    with pytest.raises(ConfigError):
        run_evaluation(config)
    assert not Path(config.output_dir).exists()


def test_trained_on_typo(config: EvalConfig) -> None:
    with pytest.raises(ConfigError, match="Pi"):
        run_evaluation(config.model_copy(update={"trained_on": ["Pi"]}))


def test_stale_temporary_manifest_does_not_block_overwrite(config: EvalConfig) -> None:
    run_dir = run_evaluation(config)
    (run_dir / "manifest.json.tmp").write_text("{")
    run_evaluation(config, overwrite=True)
    assert not (run_dir / "manifest.json.tmp").exists()


_SLOW_RUN = """
import json, sys, time
from pathlib import Path
from agent_harness_lab.core.config import EvalConfig
from agent_harness_lab.core.experiment import run_evaluation
from agent_harness_lab.evaluation.runners import MockRunner

real = MockRunner.run

def slow(self, *args):
    it = real(self, *args)
    yield next(it)
    Path(sys.argv[2]).write_text("ready")
    time.sleep(60)

MockRunner.run = slow
if len(sys.argv) > 3 and sys.argv[3] == "reports":  # a signal right after the reports are written
    import os, signal
    from agent_harness_lab.core import experiment

    reports = experiment.write_reports

    def reports_then_signal(*args):
        reports(*args)
        os.kill(os.getpid(), signal.SIGTERM)

    experiment.write_reports = reports_then_signal
    MockRunner.run = real
elif len(sys.argv) > 3 and sys.argv[3] == "reports-fail":  # the reports cannot be written, then a signal
    import os, signal
    from agent_harness_lab.core import experiment

    def broken_reports(*args):
        os.kill(os.getpid(), signal.SIGTERM)
        raise OSError("disk full")

    experiment.write_reports = broken_reports
    MockRunner.run = real
elif len(sys.argv) > 3 and sys.argv[3] == "late":  # a signal while the manifest of a completed run is written
    import os, signal
    from agent_harness_lab.core.manifest import Manifest

    write = Manifest.write

    def write_then_signal(self, run_dir):
        if self.status == "completed":
            os.kill(os.getpid(), signal.SIGTERM)
        return write(self, run_dir)

    Manifest.write = write_then_signal
    MockRunner.run = real
elif len(sys.argv) > 3:  # a second signal while the failure is being recorded
    import os, signal
    from agent_harness_lab.core import experiment

    finish = experiment._finish

    def finish_then_signal(*args):
        os.kill(os.getpid(), signal.SIGTERM)
        finish(*args)

    experiment._finish = finish_then_signal
run_evaluation(EvalConfig.model_validate(json.loads(Path(sys.argv[1]).read_text())))
"""


@pytest.mark.parametrize(("sig", "name"), [(signal.SIGTERM, "SIGTERM"), (signal.SIGHUP, "SIGHUP")])
def test_a_killed_run_is_recorded_as_failed(
    config: EvalConfig, tmp_path: Path, sig: signal.Signals, name: str
) -> None:
    cfg, ready = tmp_path / "config.json", tmp_path / "ready"
    cfg.write_text(config.model_dump_json())
    proc = subprocess.Popen([sys.executable, "-c", _SLOW_RUN, str(cfg), str(ready)])  # noqa: S603
    try:
        deadline = time.monotonic() + 60
        while not ready.exists():
            assert proc.poll() is None and time.monotonic() < deadline, "the run did not start"
            time.sleep(0.05)
        run_dir = Path(config.output_dir) / config.name
        assert Manifest.read(run_dir).status == "running"
        proc.send_signal(sig)
        assert proc.wait(timeout=30) == 128 + sig
    finally:
        proc.kill()
    manifest = Manifest.read(run_dir)
    assert (manifest.status, manifest.error) == ("failed", f"terminated by {name}")
    assert manifest.n_recorded == 1 and manifest.finished_at is not None
    assert manifest.pid == proc.pid and manifest.host == platform.node()
    assert len(read_results(run_dir)) == 1  # the finished trial is kept


def test_signal_handlers_are_restored_after_a_run(config: EvalConfig) -> None:
    before = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGHUP)
    run_evaluation(config)
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGHUP)) == before


def test_a_second_signal_does_not_cut_the_failure_record_short(config: EvalConfig, tmp_path: Path) -> None:
    cfg, ready = tmp_path / "config.json", tmp_path / "ready"
    cfg.write_text(config.model_dump_json())
    proc = subprocess.Popen([sys.executable, "-c", _SLOW_RUN, str(cfg), str(ready), "twice"])  # noqa: S603
    try:
        deadline = time.monotonic() + 60
        while not ready.exists():
            assert proc.poll() is None and time.monotonic() < deadline, "the run did not start"
            time.sleep(0.05)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=30) == 128 + signal.SIGTERM
    finally:
        proc.kill()
    manifest = Manifest.read(Path(config.output_dir) / config.name)
    assert (manifest.status, manifest.error) == ("failed", "terminated by SIGTERM")


def test_an_ignored_signal_stays_ignored_during_a_run(
    config: EvalConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[object] = []
    real = MockRunner.run

    def spy(self: MockRunner, *args: object) -> Iterator[TrialResult]:
        seen.append((signal.getsignal(signal.SIGHUP), signal.getsignal(signal.SIGTERM)))
        return real(self, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(MockRunner, "run", spy)
    old = signal.signal(signal.SIGHUP, signal.SIG_IGN)  # what nohup does
    try:
        run_evaluation(config)
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, old)
    assert seen[0][0] is signal.SIG_IGN and seen[0][1] is not signal.SIG_DFL


def test_terminated_survives_pickling() -> None:
    import pickle

    from agent_harness_lab.core.experiment import Terminated

    again = pickle.loads(pickle.dumps(Terminated(signal.SIGTERM)))  # noqa: S301
    assert (again.code, again.signum, again.reason) == (143, signal.SIGTERM, "terminated by SIGTERM")


def test_the_host_stays_in_the_manifest_and_out_of_the_report(config: EvalConfig) -> None:
    run_dir = run_evaluation(config)
    host = Manifest.read(run_dir).host
    assert host and host not in (run_dir / "report.md").read_text()


@pytest.mark.parametrize("mode", ["late", "reports"])
def test_a_signal_while_a_run_completes_keeps_it_completed(
    config: EvalConfig, tmp_path: Path, mode: str
) -> None:
    cfg, ready = tmp_path / "config.json", tmp_path / "ready"
    cfg.write_text(config.model_dump_json())
    proc = subprocess.Popen([sys.executable, "-c", _SLOW_RUN, str(cfg), str(ready), mode])  # noqa: S603
    try:
        assert proc.wait(timeout=60) == 128 + signal.SIGTERM
    finally:
        proc.kill()
    manifest = Manifest.read(Path(config.output_dir) / config.name)
    assert (manifest.status, manifest.error) == ("completed", None)


def test_a_failed_first_manifest_write_keeps_its_own_error(
    config: EvalConfig, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[str] = []

    def full(self: Manifest, run_dir: Path) -> None:
        calls.append(self.status)
        raise OSError("disk full")

    monkeypatch.setattr(Manifest, "write", full)
    with pytest.raises(OSError, match="disk full"):
        run_evaluation(config)
    assert calls == ["running", "failed"]  # the failure was recorded as far as it could be
    assert "cannot record the failure" in caplog.text


def test_a_signal_is_not_lost_when_completing_the_run_fails(config: EvalConfig, tmp_path: Path) -> None:
    cfg, ready = tmp_path / "config.json", tmp_path / "ready"
    cfg.write_text(config.model_dump_json())
    proc = subprocess.Popen([sys.executable, "-c", _SLOW_RUN, str(cfg), str(ready), "reports-fail"])  # noqa: S603
    try:
        assert proc.wait(timeout=60) == 128 + signal.SIGTERM
    finally:
        proc.kill()
    manifest = Manifest.read(Path(config.output_dir) / config.name)
    assert manifest.status == "failed"  # the real cause first, the signal as context
    assert manifest.error == "OSError: disk full (also received SIGTERM during completion)"
