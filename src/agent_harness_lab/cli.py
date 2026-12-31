from __future__ import annotations

import re
import signal
import sys
from pathlib import Path
from typing import Annotated

import typer

from agent_harness_lab import __version__
from agent_harness_lab.benchmark.build import build_config, profile_hashes, select
from agent_harness_lab.benchmark.guard import explain, verdict
from agent_harness_lab.benchmark.history import history, resolve_run
from agent_harness_lab.benchmark.lock import (
    check_base_images,
    check_built_bases,
    docker_repo_digests,
    load_lock,
)
from agent_harness_lab.benchmark.prepare import prepare
from agent_harness_lab.benchmark.report import render_extras, write_jsonl
from agent_harness_lab.benchmark.spec import Catalog
from agent_harness_lab.core.config import (
    EvalConfig,
    TrainConfig,
    load_dataset_config,
    load_experiment,
)
from agent_harness_lab.core.experiment import run_evaluation
from agent_harness_lab.core.manifest import Manifest
from agent_harness_lab.core.registry import DATASETS, TRAINERS
from agent_harness_lab.dataset.audit import audit as run_audit
from agent_harness_lab.dataset.base import LoadedDataset
from agent_harness_lab.dataset.splits import split_by_repository
from agent_harness_lab.errors import AgentLabError, ComparisonError, ConfigError, LeakageError
from agent_harness_lab.evaluation.analysis import Attempts, Run
from agent_harness_lab.evaluation.analysis import analyze as analyze_runs
from agent_harness_lab.evaluation.compare import compare as compare_runs
from agent_harness_lab.evaluation.images import base_tag, build_images, declared_image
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
    for tag, built in build_images(
        experiment.harnesses,
        tasks,
        getattr(experiment.runner, "declared_images", False),
        getattr(experiment.runner, "verifier_prep", None),
    ):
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
    base: str,
    candidate: str,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Also write the report here.")] = None,
    allow_mismatch: Annotated[bool, typer.Option(help="Compare runs whose setups differ.")] = False,
    runs: Annotated[
        Path, typer.Option("--runs", help="Where run names are looked up (a past run as baseline).")
    ] = Path("runs"),
    jsonl: Annotated[Path | None, typer.Option("--jsonl", help="Also write JSON lines.")] = None,
) -> None:
    """Compare two runs on the trials both graded. BASE and CANDIDATE are run directories or run names."""
    base_dir, candidate_dir = resolve_run(base, runs), resolve_run(candidate, runs)
    a, b = Manifest.read(base_dir), Manifest.read(candidate_dir)
    found = verdict(a, b)
    notice = ""
    if not found.comparable:
        reasons = explain(found)
        if not allow_mismatch:
            raise ComparisonError(
                f"runs are not comparable:\n{reasons}\npass --allow-mismatch to compare anyway"
            )
        typer.echo(f"warning: runs are NOT comparable, compared anyway:\n{reasons}", err=True)
        notice = f"> **NOT directly comparable.** Compared anyway (--allow-mismatch):\n{reasons}\n\n"
    a_results, b_results = read_results(base_dir), read_results(candidate_dir)
    result = compare_runs(a, a_results, b, b_results, allow_mismatch=True)
    text = notice + render_comparison(result) + "\n" + render_extras(found, result, a_results, b_results)
    if output is not None:
        output.write_text(text, encoding="utf-8")
    if jsonl is not None:
        write_jsonl(jsonl, found, result, a_results, b_results)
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


benchmark_app = typer.Typer(
    no_args_is_help=True, help="Standardised model and agent benchmarks: suites and profiles."
)
app.add_typer(benchmark_app, name="benchmark")
CatalogOption = Annotated[Path, typer.Option("--catalog", help="Benchmark catalog directory.")]


@benchmark_app.command("list")
def benchmark_list(catalog: CatalogOption = Path("benchmarks")) -> None:
    """List suites and their benchmarks, with domain, coverage and status."""
    cat = Catalog(catalog)
    typer.echo("Suites")
    for suite in cat.suites.values():
        typer.echo(f"  {suite.name} (v{suite.version}): {suite.description}")
    typer.echo("\nBenchmarks")
    for b in cat.benchmarks.values():
        profiles = ",".join(b.profiles) or "-"
        typer.echo(
            f"  {b.name:<20} {b.domain:<14} {b.coverage:<7} {b.level:<6} {b.status:<9} profiles: {profiles}"
        )


@benchmark_app.command("info")
def benchmark_info(
    suite: Annotated[str, typer.Option(help="Suite name.")],
    catalog: CatalogOption = Path("benchmarks"),
) -> None:
    """Show what a suite runs: benchmarks, how each is verified, and the tasks per profile."""
    cat = Catalog(catalog)
    if suite not in cat.suites:
        raise ConfigError(f"unknown suite '{suite}'; available: {', '.join(sorted(cat.suites))}")
    s = cat.suites[suite]
    typer.echo(f"{s.name} v{s.version}: {s.description}")
    for b in cat.expand(suite):
        typer.echo(f"\n{b.name}: {b.title}")
        typer.echo(f"  domain {b.domain}; {b.coverage} coverage; {b.level}-level; {b.status}")
        typer.echo(f"  verification: {b.verification}")
        if b.license:
            typer.echo(f"  license: {b.license}")
        for profile, tasks in b.profiles.items():
            typer.echo(f"  {profile}: {'all tasks' if tasks == 'all' else f'{len(tasks)} pinned tasks'}")
        if b.notes:
            typer.echo(f"  note: {b.notes}")


@benchmark_app.command("history")
def benchmark_history(
    runs: Annotated[Path, typer.Option("--runs", help="Directory of run directories.")] = Path("runs"),
    suite: Annotated[str | None, typer.Option(help="Only this suite.")] = None,
    profile: Annotated[str | None, typer.Option(help="Only this profile.")] = None,
    model: Annotated[str | None, typer.Option(help="Only this model id.")] = None,
    jsonl: Annotated[Path | None, typer.Option("--jsonl", help="Also write JSON lines.")] = None,
) -> None:
    """List past runs: model, date, solve rate and manifest hash. Compare one with `agentlab compare`."""
    entries = history(
        runs, suite=suite, profile=profile, model=model, warn=lambda m: typer.echo(f"warning: {m}", err=True)
    )
    for e in entries:
        rate = "n/a" if e.solve_rate is None else f"{e.solve_rate:.1%} of {e.n_graded}"
        if e.n_verifier_errors:
            rate += f" (+{e.n_verifier_errors} verifier errors; strict {e.strict_solve_rate:.1%})"
        typer.echo(
            f"{e.created_at:%Y-%m-%d %H:%M}  {e.name}  {e.model}  {e.suite or '-'}/{e.profile or '-'}"
            f"  {e.mode or 'unlabelled'}  net={e.network or '-'}  {e.status}"
            f"  solve {rate}  {e.manifest_hash[:12]}"
        )
    if not entries:
        typer.echo(f"no matching runs under {runs}")
    if jsonl is not None:
        jsonl.write_text("".join(e.model_dump_json() + "\n" for e in entries), encoding="utf-8")


@benchmark_app.command("pin")
def benchmark_pin(
    benchmark: Annotated[str, typer.Option(help="Benchmark name from the catalog.")],
    catalog: CatalogOption = Path("benchmarks"),
) -> None:
    """Print the tasks_hash of each profile, to paste under `hashes:` in the catalog entry."""
    cat = Catalog(catalog)
    if benchmark not in cat.benchmarks or cat.benchmarks[benchmark].status != "available":
        raise ConfigError(f"'{benchmark}' is not an available benchmark")
    entry = cat.benchmarks[benchmark]
    typer.echo("hashes:")
    for profile, found in profile_hashes(entry, cat.root.parent).items():
        typer.echo(f"  {profile}: {found}")


@benchmark_app.command("prepare")
def benchmark_prepare(
    suite: Annotated[str, typer.Option(help="Suite whose generated benchmarks to prepare.")],
    cache: Annotated[
        Path, typer.Option(help="Where upstream repositories are cloned (reused on later runs).")
    ] = Path(".cache/benchmark-sources"),
    catalog: CatalogOption = Path("benchmarks"),
) -> None:
    """Generate tasks that are built from upstream history, then check them against the pinned hashes."""
    cat = Catalog(catalog)
    targets = [b for b in cat.expand(suite) if b.prepare]
    if not targets:
        typer.echo(f"{suite}: nothing to prepare (no member generates its tasks)")
        return
    for entry in targets:
        done = prepare(entry, cache, root=cat.root.parent)
        typer.echo(f"{entry.name}: generated {done.tasks} tasks into {done.out}")
        found = profile_hashes(entry, cat.root.parent)
        if unpinned := [p for p in found if p not in entry.hashes]:
            raise ConfigError(
                f"{entry.name}: profiles {unpinned} have no pinned hash, so nothing was verified"
            )
        wrong = {p: h for p, h in found.items() if p in entry.hashes and entry.hashes[p] != h}
        if wrong:
            lines = "; ".join(f"{p}: pinned {entry.hashes[p]}, got {h}" for p, h in wrong.items())
            raise ConfigError(f"{entry.name}: generated tasks differ from the pinned ones ({lines})")
        typer.echo(f"{entry.name}: matches the pinned hashes ({', '.join(found)})")


@benchmark_app.command("run")
def benchmark_run(
    suite: Annotated[str, typer.Option(help="Suite name (see `benchmark list`).")],
    model: Annotated[str, typer.Option(help="Model name as the endpoint serves it.")],
    base_url: Annotated[
        str, typer.Option(help="OpenAI-compatible endpoint, for example http://host:8000/v1.")
    ],
    harness: Annotated[list[str], typer.Option(help="Harness config name or YAML path; repeatable.")],
    profile: Annotated[str, typer.Option(help="smoke, quick or full.")] = "quick",
    name: Annotated[str | None, typer.Option(help="Run name; default <model>-<suite>-<profile>.")] = None,
    agent_base_url: Annotated[str | None, typer.Option(help="Endpoint as seen from the sandbox.")] = None,
    revision: Annotated[str | None, typer.Option(help="40-character model commit, when known.")] = None,
    api_key_env: Annotated[str | None, typer.Option(help="Environment variable holding the API key.")] = None,
    concurrency: Annotated[int, typer.Option(help="Concurrent trials.")] = 1,
    timeout: Annotated[float | None, typer.Option(help="Agent timeout per trial, seconds.")] = None,
    attempts: Annotated[int, typer.Option(help="Attempts per task.")] = 1,
    seed: Annotated[int, typer.Option(help="Seed for the per-trial seeds.")] = 0,
    harbor_version: Annotated[str, typer.Option(help="Exact Harbor version.")] = "0.27.0",
    harbor_command: Annotated[
        str | None, typer.Option(help="Harbor command if not on PATH, space separated.")
    ] = None,
    temperature: Annotated[
        float | None, typer.Option(help="Declared sampling temperature (the server applies it).")
    ] = None,
    top_p: Annotated[float | None, typer.Option(help="Declared top_p.")] = None,
    top_k: Annotated[int | None, typer.Option(help="Declared top_k.")] = None,
    max_output_tokens: Annotated[int | None, typer.Option(help="Declared output token cap.")] = None,
    thinking: Annotated[
        bool, typer.Option("--thinking/--no-thinking", help="Declared reasoning mode.")
    ] = False,
    server_arg: Annotated[
        list[str] | None, typer.Option(help="Serving flag to record, KEY=VALUE; repeatable. Not a secret.")
    ] = None,
    trial_subnets: Annotated[
        str | None, typer.Option(help="Unused IPv4 range for trial networks, for example 10.232.0.0/16.")
    ] = None,
    output_dir: Annotated[str, typer.Option(help="Where run directories go.")] = "runs",
    mode: Annotated[
        str | None,
        typer.Option(help="Label: `controlled` (same harness and settings for all models) or `native`."),
    ] = None,
    catalog: CatalogOption = Path("benchmarks"),
    no_build: Annotated[bool, typer.Option(help="Do not build missing task images first.")] = False,
    overwrite: Annotated[bool, typer.Option(help="Replace an earlier run of the same name.")] = False,
    dry_run: Annotated[bool, typer.Option(help="Show the plan and stop.")] = False,
) -> None:
    """Run a suite and profile against one model endpoint with one or more harnesses."""
    if mode not in (None, "controlled", "native"):
        raise ConfigError("--mode is `controlled` or `native`")
    cat = Catalog(catalog)
    selection = select(cat, suite, profile)
    run_name = name or re.sub(r"[^A-Za-z0-9._-]", "-", f"{model}-{suite}-{profile}").lstrip("._-")
    sampling = {
        k: v
        for k, v in {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "max_output_tokens": max_output_tokens,
        }.items()
        if v is not None
    }
    sampling["enable_thinking"] = thinking
    server_args: dict[str, str] = {}
    for item in server_arg or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ConfigError("--server-arg is KEY=VALUE")
        server_args[key] = value
    config = build_config(
        selection,
        name=run_name,
        model=model,
        base_url=base_url,
        agent_base_url=agent_base_url,
        harnesses=harness,
        revision=revision,
        api_key_env=api_key_env,
        concurrency=concurrency,
        timeout_s=timeout,
        attempts=attempts,
        seed=seed,
        harbor_version=harbor_version,
        harbor_command=harbor_command.split() if harbor_command else None,
        trial_subnets=trial_subnets,
        sampling=sampling,
        server_args=server_args,
        output_dir=output_dir,
    )
    names = ", ".join(b.name for b in selection.included)
    typer.echo(f"{suite} v{selection.suite_version}, profile {profile}: {names}")
    for skipped in selection.skipped:
        typer.echo(f"skipped {skipped.benchmark}: {skipped.reason}", err=True)
    loaded = [DATASETS.get(d.source.type)().load(d) for d in config.datasets]
    for d in loaded:
        typer.echo(f"  {d.config.name}: {len(d.tasks)} tasks")
    info = selection.info().model_copy(update={"mode": mode})
    locked = {e.name: load_lock(selection.root / e.image_lock) for e in selection.included if e.image_lock}
    base_images: dict[str, str] = {}
    for d in loaded:
        if d.config.name in locked:
            _, unpinned = check_base_images(locked[d.config.name], d.tasks)
            if unpinned:
                typer.echo(
                    f"warning: {len(unpinned)} {d.config.name} tasks have no pinned base image", err=True
                )
    if dry_run:
        return
    if not no_build:
        tasks = [t for d in loaded for t in d.tasks]
        for tag, built in build_images(
            config.harnesses,
            tasks,
            getattr(config.runner, "declared_images", False),
            getattr(config.runner, "verifier_prep", None),
        ):
            typer.echo(f"{'built ' if built else 'exists'} {tag}")
    for d in loaded:
        if d.config.name in locked:  # only what the built image really contains is recorded as verified
            base_images.update(
                check_built_bases(
                    locked[d.config.name],
                    d.tasks,
                    lambda t: base_tag(t, getattr(config.runner, "verifier_prep", None)),
                )
            )
    for d in loaded:
        for t in d.tasks:
            if (image := declared_image(t)) is not None and t.task_id not in base_images:
                found = docker_repo_digests(image) or []
                repo = image.rsplit(":", 1)[0]
                base_images[t.task_id] = next((x for x in found if x.startswith(f"{repo}@")), "unavailable")
    run_dir = run_evaluation(
        config, overwrite=overwrite, benchmark=info.model_copy(update={"base_images": base_images})
    )
    typer.echo(render_run(Manifest.read(run_dir), read_results(run_dir)))
    typer.echo(f"Wrote {run_dir}")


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
