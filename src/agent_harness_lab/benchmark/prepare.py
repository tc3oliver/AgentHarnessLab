"""Generate the tasks of a benchmark that are built from upstream history instead of committed.

A catalog entry declares `prepare:` steps: an upstream repository, a generator script and a glob of task
specs. `prepare` clones each repository once into a cache directory and runs the generator for every task
spec into the dataset's local directory. The CLI then checks the result against the pinned `hashes`, so a
prepared benchmark is the one that was validated.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_harness_lab.benchmark.spec import BenchmarkEntry
from agent_harness_lab.core.config import read_yaml
from agent_harness_lab.errors import ConfigError

Run = Callable[..., Any]


@dataclass(frozen=True)
class Prepared:
    benchmark: str
    out: Path
    tasks: int


def output_dir(entry: BenchmarkEntry, root: Path = Path()) -> Path:
    """The local directory the dataset config reads, which `prepare` fills (under `root`)."""
    assert entry.dataset is not None  # noqa: S101 (validated by the spec)
    source = read_yaml(root / entry.dataset).get("source") or {}
    if source.get("type") != "local" or not source.get("path"):
        raise ConfigError(f"{entry.name}: prepare needs a dataset with a local source path")
    return root / str(source["path"])


def clone_dir(cache: Path, repo: str) -> Path:
    """`<cache>/<host>/<owner>/<repo>`, so two repositories with the same name do not share a clone."""
    path = repo.split("://", 1)[-1].split("@", 1)[-1].replace(":", "/").rstrip("/").removesuffix(".git")
    parts = [part for part in path.split("/") if part not in ("", ".", "..")]
    if not parts:
        raise ConfigError(f"cannot derive a clone directory from repository '{repo}'")
    return cache.joinpath(*parts)


def _call(run: Run, cmd: list[str], **kwargs: Any) -> Any:
    try:
        return run(cmd, check=True, **kwargs)
    except FileNotFoundError as exc:
        raise ConfigError(f"cannot run {cmd[0]}: {exc}") from exc
    except subprocess.CalledProcessError as exc:
        raise ConfigError(f"command failed with exit code {exc.returncode}: {' '.join(cmd)}") from exc


def _ensure_clone(run: Run, repo: str, clone: Path) -> None:
    """Clone once; reuse only a complete clone of the same repository."""
    if not clone.exists():
        clone.parent.mkdir(parents=True, exist_ok=True)
        _call(run, ["git", "clone", "--quiet", "--", repo, str(clone)])
        return
    try:
        origin = _call(
            run, ["git", "-C", str(clone), "remote", "get-url", "origin"], capture_output=True, text=True
        )
        _call(run, ["git", "-C", str(clone), "rev-parse", "--verify", "HEAD"], capture_output=True, text=True)
    except ConfigError as exc:
        raise ConfigError(f"{clone} is not a complete clone of {repo}; remove it and prepare again") from exc
    if origin.stdout.strip() != repo:
        raise ConfigError(
            f"{clone} is a clone of {origin.stdout.strip()}, not {repo}; remove it or use --cache"
        )


def prepare(
    entry: BenchmarkEntry, cache: Path, *, run: Run = subprocess.run, root: Path = Path()
) -> Prepared:
    """Clone each repository once and generate every task; raises on the first failure.
    Task globs, the generator and the dataset config are relative to `root`, not the cwd."""
    if not entry.prepare:
        raise ConfigError(f"{entry.name}: nothing to prepare (its tasks are not generated)")
    out = output_dir(entry, root)
    count = 0
    for step in entry.prepare:
        specs = sorted(p for p in root.glob(step.tasks) if p.is_dir())
        if not specs:
            raise ConfigError(f"{entry.name}: no task specs match {step.tasks}")
        clone = clone_dir(cache, step.repo)
        _ensure_clone(run, step.repo, clone)
        for spec in specs:
            _call(
                run,
                [
                    sys.executable,
                    str(root / step.generator),
                    str(spec),
                    "--clone",
                    str(clone),
                    "--out",
                    str(out),
                ],
            )
            count += 1
    return Prepared(entry.name, out, count)
