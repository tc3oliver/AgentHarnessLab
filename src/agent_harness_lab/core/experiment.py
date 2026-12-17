"""Evaluation lifecycle: load -> plan -> preflight -> run -> report. Nothing is written before preflight."""

from __future__ import annotations

import hashlib
import logging
import os
import signal
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from agent_harness_lab.core.config import EvalConfig
from agent_harness_lab.core.endpoint import probe_endpoint
from agent_harness_lab.core.manifest import MANIFEST_FILE, BenchmarkInfo, Manifest, new_manifest
from agent_harness_lab.core.registry import DATASETS, HARNESSES, RUNNERS
from agent_harness_lab.core.results import TrialResult
from agent_harness_lab.core.signals import signals_ignored
from agent_harness_lab.dataset.base import DatasetLoader, LoadedDataset
from agent_harness_lab.errors import ConfigError, RunError
from agent_harness_lab.evaluation.base import EvaluationRunner, TrialSpec
from agent_harness_lab.harness.base import HarnessAdapter
from agent_harness_lab.reporting.writers import RESULTS_FILE, ResultWriter, check_formats, write_reports

logger = logging.getLogger(__name__)

_OWNED = (MANIFEST_FILE, f"{MANIFEST_FILE}.tmp", RESULTS_FILE, "results.parquet", "report.md")


class Terminated(SystemExit):
    """Raised by the SIGTERM/SIGHUP handler of a run. A `SystemExit`, so a runner that catches `Exception`
    cannot swallow it, and the process exits with 128 + the signal number."""

    def __init__(self, signum: int) -> None:
        super().__init__(128 + signum)
        self.signum = signum
        self.reason = f"terminated by {signal.Signals(signum).name}"

    def __reduce__(self) -> tuple[type[Terminated], tuple[int]]:
        return type(self), (self.signum,)  # args holds the exit code, not the signal number


@contextmanager
def _terminate_as_failure() -> Iterator[None]:
    """Turn SIGTERM and SIGHUP into an exception during a run, so the failure path records them."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def handler(signum: int, _frame: object) -> None:
        raise Terminated(signum)

    # A signal that is ignored stays ignored: `nohup agentlab ...` must survive the terminal closing.
    numbers = [n for n in (signal.SIGTERM, signal.SIGHUP) if signal.getsignal(n) is not signal.SIG_IGN]
    old = {n: signal.signal(n, handler) for n in numbers}
    try:
        yield
    finally:
        for number, previous in old.items():
            signal.signal(number, signal.SIG_DFL if previous is None else previous)  # None: not from Python


def trial_seed(seed: int, dataset: str, task_id: str, attempt: int) -> int:
    """Independent of model and harness, so paired arms get the same seed for the same task and attempt."""
    digest = hashlib.sha256(f"{seed}\0{dataset}\0{task_id}\0{attempt}".encode()).digest()
    return int.from_bytes(digest[:4]) & 0x7FFFFFFF


def build_plan(config: EvalConfig, datasets: Sequence[LoadedDataset]) -> list[TrialSpec]:
    return [
        TrialSpec(
            dataset=d.config.name,
            task=task,
            harness=harness,
            attempt=attempt,
            seed=trial_seed(config.seed, d.config.name, task.task_id, attempt),
        )
        for d in datasets
        for task in d.tasks
        for harness in config.harnesses
        for attempt in range(1, config.n_attempts + 1)
    ]


def _prepare_dir(run_dir: Path, overwrite: bool) -> None:
    if run_dir.exists() and any(run_dir.iterdir()):
        if not overwrite:
            raise RunError(f"{run_dir} already exists; use --overwrite or change the experiment name")
        unknown = sorted(p.name for p in run_dir.iterdir() if p.name not in _OWNED)
        if unknown:
            raise RunError(
                f"refusing to overwrite {run_dir}: it contains other files ({', '.join(unknown[:5])})"
            )
        for name in _OWNED:
            (run_dir / name).unlink(missing_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)


def run_evaluation(
    config: EvalConfig, *, overwrite: bool = False, benchmark: BenchmarkInfo | None = None
) -> Path:
    # A typo here would turn in-harness gains into transfer gains.
    if unknown := sorted(set(config.trained_on) - set(HARNESSES.names())):
        raise ConfigError(f"trained_on names unknown harnesses: {', '.join(unknown)}")
    loaded: list[LoadedDataset] = []
    for dataset in config.datasets:
        loader: DatasetLoader = DATASETS.get(dataset.source.type)()
        loaded.append(loader.load(dataset))
    adapters: dict[str, HarnessAdapter] = {h.name: HARNESSES.get(h.name)() for h in config.harnesses}
    runner: EvaluationRunner = RUNNERS.get(config.runner.type)()
    plan = build_plan(config, loaded)
    runtime = runner.preflight(config, adapters, plan)
    check_formats(config.report.formats)

    run_dir = Path(config.output_dir) / config.name
    _prepare_dir(run_dir, overwrite)
    endpoint = None if runner.simulated else probe_endpoint(config)
    manifest = new_manifest(config, loaded, len(plan), runner.simulated, runtime, benchmark, endpoint)

    results: list[TrialResult] = []
    expected = {(s.dataset, s.task.task_id, s.harness.name, s.attempt) for s in plan}
    held: list[int] = []
    with _terminate_as_failure():
        try:
            manifest.write(run_dir)
            with ResultWriter(run_dir / RESULTS_FILE) as writer:
                for result in runner.run(config, plan, adapters, run_dir):
                    if result.key not in expected:
                        raise RunError(f"runner returned an unplanned or duplicate trial: {result.key}")
                    if result.simulated != runner.simulated:
                        raise RunError("runner returned a result with the wrong 'simulated' flag")
                    expected.discard(result.key)
                    results.append(result)
                    writer.write(result)
            if expected:
                raise RunError(f"runner returned {len(results)} of {len(plan)} planned trials")
            with signals_ignored(held):  # a late signal must not turn a completed run into a failed one
                _finish(manifest, results, "completed", None)
                write_reports(run_dir, manifest, results, config.report.formats)
                manifest.write(run_dir)
        except BaseException as exc:  # record interrupts too; the exception is always re-raised
            if held:  # a signal arrived while the run was being completed: that is how it ended
                reason = f"terminated by {signal.Signals(held[0]).name}"
            elif isinstance(exc, Terminated):
                reason = exc.reason
            else:
                reason = f"{type(exc).__name__}: {exc}"
            with signals_ignored():  # a second signal must not cut the record short
                _finish(manifest, results, "failed", reason)
                try:
                    manifest.write(run_dir)
                except OSError as write_error:  # keep the original exception, not this one
                    logger.warning("cannot record the failure of run %s: %s", config.name, write_error)
            if held:  # not lost because another error came first; the process still ends with 128 + signal
                os.kill(os.getpid(), held[0])
            raise
        if (
            held
        ):  # delivered only now: the run is complete and recorded, the process still exits with 128 + signal
            os.kill(os.getpid(), held[0])
    return run_dir


def _finish(manifest: Manifest, results: list[TrialResult], status: str, error: str | None) -> None:
    manifest.status = "completed" if status == "completed" else "failed"
    manifest.error = error
    manifest.finished_at = datetime.now(UTC)
    manifest.n_recorded = len(results)
    for harness in manifest.harnesses:
        harness.observed_versions = sorted(
            {r.harness_version for r in results if r.harness == harness.name and r.harness_version}
        )
