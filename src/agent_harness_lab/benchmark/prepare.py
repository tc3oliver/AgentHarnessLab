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


def output_dir(entry: BenchmarkEntry) -> Path:
    """The local directory the dataset config reads, which `prepare` fills."""
    assert entry.dataset is not None  # noqa: S101 (validated by the spec)
    source = read_yaml(Path(entry.dataset)).get("source") or {}
    if source.get("type") != "local" or not source.get("path"):
        raise ConfigError(f"{entry.name}: prepare needs a dataset with a local source path")
    return Path(source["path"])


def _clone_name(repo: str) -> str:
    return repo.rstrip("/").removesuffix(".git").rsplit("/", 1)[-1]


def prepare(entry: BenchmarkEntry, cache: Path, *, run: Run = subprocess.run) -> Prepared:
    """Clone each step's repository (once) and generate every task. Raises on the first failure."""
    if not entry.prepare:
        raise ConfigError(f"{entry.name}: nothing to prepare (its tasks are not generated)")
    out = output_dir(entry)
    count = 0
    for step in entry.prepare:
        specs = sorted(p for p in Path().glob(step.tasks) if p.is_dir())
        if not specs:
            raise ConfigError(f"{entry.name}: no task specs match {step.tasks}")
        clone = cache / _clone_name(step.repo)
        if not (clone / ".git").is_dir():
            cache.mkdir(parents=True, exist_ok=True)
            run(["git", "clone", "--quiet", step.repo, str(clone)], check=True)
        for spec in specs:
            run(
                [sys.executable, step.generator, str(spec), "--clone", str(clone), "--out", str(out)],
                check=True,
            )
            count += 1
    return Prepared(entry.name, out, count)
