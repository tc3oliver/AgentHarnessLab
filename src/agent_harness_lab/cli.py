from __future__ import annotations

import signal
import sys
from pathlib import Path
from typing import Annotated

import typer

from agent_harness_lab import __version__
from agent_harness_lab.core.config import EvalConfig, TrainConfig, load_dataset_config, load_experiment
from agent_harness_lab.core.experiment import run_evaluation
from agent_harness_lab.core.manifest import Manifest
from agent_harness_lab.core.registry import DATASETS, TRAINERS
from agent_harness_lab.dataset.audit import audit as run_audit
from agent_harness_lab.dataset.base import LoadedDataset
from agent_harness_lab.dataset.splits import split_by_repository
from agent_harness_lab.errors import AgentLabError, ConfigError, LeakageError
from agent_harness_lab.evaluation.analysis import Attempts, Run
from agent_harness_lab.evaluation.analysis import analyze as analyze_runs
from agent_harness_lab.evaluation.compare import compare as compare_runs
from agent_harness_lab.evaluation.images import build_images
from agent_harness_lab.reporting.writers import read_results, render_analysis, render_comparison, render_run

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
    help="Reproducible cross-harness agent evaluation. Training is not implemented yet.",
)
ConfigOption = Annotated[Path, typer.Option("--config", "-c", help="Experiment YAML file.")]


def _version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit


@app.callback()
def _root(
    version: Annotated[bool, typer.Option("--version", callback=_version, is_eager=True)] = False,
) -> None: ...


@app.command("eval")
def eval_(
    config: ConfigOption,
    overwrite: Annotated[bool, typer.Option(help="Replace an earlier run of the same name.")] = False,
) -> None:
    """Run an evaluation with the mock or the Harbor runner."""
    experiment = load_experiment(config)
    if not isinstance(experiment, EvalConfig):
        raise ConfigError(f"{config} is a training config; use 'agentlab train'")
    run_dir = run_evaluation(experiment, overwrite=overwrite)
    typer.echo(render_run(Manifest.read(run_dir), read_results(run_dir)))
    typer.echo(f"Wrote {run_dir}")


@app.command()
def images(config: ConfigOption) -> None:
    """Build the task images that `runner.prebuilt` uses. Existing images are kept."""
    experiment = load_experiment(config)
    if not isinstance(experiment, EvalConfig):
        raise ConfigError(f"{config} is a training config")
    tasks = [t for d in experiment.datasets for t in DATASETS.get(d.source.type)().load(d).tasks]
    for tag, built in build_images(experiment.harnesses, tasks):
        typer.echo(f"{'built ' if built else 'exists'} {tag}")


@app.command()
def train(config: ConfigOption) -> None:
    """Validate a training config, then stop: training is NOT IMPLEMENTED (planned: v0.2, v0.3)."""
    experiment = load_experiment(config)
    if not isinstance(experiment, TrainConfig):
        raise ConfigError(f"{config} is an evaluation config; use 'agentlab eval'")
    typer.echo(f"Config is valid: {config}")
    TRAINERS.get(experiment.trainer.backend)().train(experiment)


@app.command()
def validate(config: ConfigOption) -> None:
    """Check an experiment config without running it."""
    experiment = load_experiment(config)
    typer.echo(f"Config is valid: {config} (kind: {experiment.kind})")


@app.command()
def compare(
    base: Path,
    candidate: Path,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Also write the report here.")] = None,
    allow_mismatch: Annotated[bool, typer.Option(help="Compare runs whose setups differ.")] = False,
) -> None:
    """Compare two runs on the trials both graded."""
    text = render_comparison(
        compare_runs(
            Manifest.read(base),
            read_results(base),
            Manifest.read(candidate),
            read_results(candidate),
            allow_mismatch=allow_mismatch,
        )
    )
    if output is not None:
        output.write_text(text, encoding="utf-8")
    typer.echo(text)


@app.command()
def analyze(
    runs: Annotated[list[str], typer.Argument(help="Run directory, or LABEL=DIR; runs with one label pool.")],
    pair: Annotated[
        list[str] | None, typer.Option("--pair", help="BASE:CANDIDATE labels to compare; repeatable.")
    ] = None,
    gpus: Annotated[int, typer.Option(help="GPUs the serving ran on, for GPU-seconds per solved task.")] = 1,
    shared: Annotated[bool, typer.Option(help="Concurrent runs share the GPUs: split the time.")] = False,
    attempts: Annotated[str, typer.Option(help="`all` graded attempts or the `first`.")] = "all",
    harness: Annotated[str | None, typer.Option(help="Only this harness.")] = None,
    by_repository: Annotated[bool, typer.Option(help="Pair per repository too (from the task id).")] = False,
    requests: Annotated[
        Path | None, typer.Option(help="Monitor requests.jsonl, for each run's window.")
    ] = None,
    json_output: Annotated[
        Path | None, typer.Option("--json", help="Also write the analysis as JSON.")
    ] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Also write the text here.")] = None,
) -> None:
    """Solve rate, tokens, latency, GPU-seconds per solved task and paired differences of two or more runs."""
    if attempts not in ("all", "first"):
        raise ConfigError("--attempts is `all` or `first`")
    chosen: Attempts = "first" if attempts == "first" else "all"
    loaded = []
    for spec in runs:
        label, _, directory = spec.rpartition("=")
        path = Path(directory)
        manifest = Manifest.read(path)
        loaded.append(Run(label or manifest.name, manifest, read_results(path)))
    pairs = []
    for spec in pair or []:
        base, _, candidate = spec.partition(":")
        if not candidate:
            raise ConfigError("--pair is BASE:CANDIDATE")
        pairs.append((base, candidate))
    result = analyze_runs(
        loaded,
        pairs,
        gpus=gpus,
        shared=shared,
        attempts=chosen,
        harness=harness,
        monitor=requests,
        by_repository=by_repository,
    )
    text = render_analysis(result)
    if json_output is not None:
        json_output.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    if output is not None:
        output.write_text(text, encoding="utf-8")
    typer.echo(text)


@app.command()
def audit(
    train: Annotated[list[Path], typer.Option(help="Training dataset YAML; repeatable.")],
    evaluation: Annotated[list[Path], typer.Option("--eval", help="Evaluation dataset YAML; repeatable.")],
) -> None:
    """Look for train/evaluation leakage in local, git and Hugging Face datasets."""

    def load(paths: list[Path]) -> list[LoadedDataset]:
        configs = [load_dataset_config(p) for p in paths]
        return [DATASETS.get(c.source.type)().load(c) for c in configs]

    report = run_audit(load(train), load(evaluation))
    typer.echo(report.model_dump_json(indent=2))
    if report.leaked:
        raise LeakageError("leakage found")
    if not report.repository_check_complete:
        typer.echo("warning: some tasks declare no repository; the repository check is incomplete", err=True)


@app.command()
def split(
    dataset: Path,
    validation_fraction: Annotated[
        float, typer.Option(help="Approximate share of repositories for validation.")
    ],
    seed: Annotated[int, typer.Option(help="Seed of the repository hash.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Write the split file here.")],
) -> None:
    """Split a dataset by repository into train and validation and write a hashed split file."""
    config = load_dataset_config(dataset)
    result = split_by_repository(DATASETS.get(config.source.type)().load(config), validation_fraction, seed)
    result.write(output)
    for name, part in (("train", result.train), ("validation", result.validation)):
        typer.echo(f"{name}: {len(part.task_ids)} tasks in {len(part.repositories)} repositories")
    typer.echo(f"Wrote {output} ({result.hash})")


def _terminate(signum: int, frame: object) -> None:
    """Unwind instead of dying, so that a runner can stop Harbor and Harbor can remove its containers."""
    raise SystemExit(128 + signum)


def main() -> None:
    for number in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(number) is not signal.SIG_IGN:  # respect nohup
            signal.signal(number, _terminate)
    try:
        app()
    except AgentLabError as exc:
        typer.echo(f"error: {exc}", err=True)
        sys.exit(exc.exit_code)
