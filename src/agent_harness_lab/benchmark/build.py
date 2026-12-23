"""Turn (suite, profile, model, endpoint, harness) into an `EvalConfig` for the existing runner."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_harness_lab.benchmark.spec import PROFILES, BenchmarkEntry, Catalog
from agent_harness_lab.core.config import DatasetConfig, EvalConfig, read_yaml
from agent_harness_lab.core.manifest import BenchmarkInfo
from agent_harness_lab.core.registry import DATASETS
from agent_harness_lab.dataset.loaders import tasks_hash
from agent_harness_lab.errors import ConfigError

HARNESS_DIR = Path("configs/harnesses")


@dataclass(frozen=True)
class Skipped:
    benchmark: str
    reason: str


@dataclass(frozen=True)
class Selection:
    suite: str
    suite_version: int
    profile: str
    included: list[BenchmarkEntry]
    skipped: list[Skipped] = field(default_factory=list)
    root: Path = Path()
    """Repository root (parent of the catalog directory); dataset and harness configs are found here."""

    def info(self) -> BenchmarkInfo:
        return BenchmarkInfo(
            suite=self.suite,
            suite_version=self.suite_version,
            profile=self.profile,
            benchmarks=[b.name for b in self.included],
            skipped={s.benchmark: s.reason for s in self.skipped},
            synthetic=[b.name for b in self.included if b.synthetic],
        )


def _missing_local_source(entry: BenchmarkEntry, root: Path = Path()) -> str | None:
    """A local dataset directory that generated tasks should fill (see its README) but that is absent.
    The dataset config and the directory are looked up under `root`, the repository root, not the cwd."""
    assert entry.dataset is not None  # noqa: S101 (validated by the spec)
    source = read_yaml(root / entry.dataset).get("source") or {}
    path = source.get("path") if source.get("type") == "local" else None
    return str(path) if path and not (root / path).is_dir() else None


def select(catalog: Catalog, suite: str, profile: str) -> Selection:
    """Members that can run now. Skipped members are listed with the reason, never dropped silently."""
    if profile not in PROFILES:
        raise ConfigError(f"unknown profile '{profile}'; choose from {', '.join(PROFILES)}")
    if suite not in catalog.suites:
        raise ConfigError(f"unknown suite '{suite}'; available: {', '.join(sorted(catalog.suites))}")
    included, skipped = [], []
    for entry in catalog.expand(suite):
        if entry.status != "available":
            skipped.append(Skipped(entry.name, "planned: no tasks yet"))
        elif profile not in entry.profiles:
            skipped.append(Skipped(entry.name, f"no '{profile}' profile"))
        elif (missing := _missing_local_source(entry, catalog.root.parent)) is not None:
            hint = f"; run `agentlab benchmark prepare --suite {suite}`" if entry.prepare else ""
            skipped.append(Skipped(entry.name, f"tasks not generated: {missing} does not exist{hint}"))
        else:
            included.append(entry)
    if not included:
        why = "; ".join(f"{s.benchmark} ({s.reason})" for s in skipped)
        raise ConfigError(f"suite '{suite}' has nothing to run for profile '{profile}': {why}")
    return Selection(suite, catalog.suites[suite].version, profile, included, skipped, catalog.root.parent)


def dataset_data(
    entry: BenchmarkEntry, profile: str, *, pinned: bool = True, root: Path = Path()
) -> dict[str, Any]:
    assert entry.dataset is not None  # noqa: S101 (validated by the spec)
    path = root / entry.dataset
    if not path.is_file():
        raise ConfigError(
            f"{entry.name}: dataset config {path} not found (relative to the catalog's repository)"
        )
    data: dict[str, Any] = dict(read_yaml(path))
    tasks = entry.profiles[profile]  # type: ignore[index]
    if tasks != "all":
        unknown = sorted(set(tasks) - set(data.get("task_names") or tasks))
        if unknown:
            raise ConfigError(f"{entry.name}: profile '{profile}' names tasks not in the dataset: {unknown}")
        data = {**data, "task_names": tasks}
        data.pop("tasks_hash", None)
        data.pop("n_tasks", None)
    if pinned and profile in entry.hashes:
        data["tasks_hash"] = entry.hashes[profile]
    return data


def profile_hashes(entry: BenchmarkEntry, root: Path = Path()) -> dict[str, str]:
    """The `tasks_hash` of each profile as loaded now, ignoring the pins (what `benchmark pin` prints)."""
    found: dict[str, str] = {}
    for profile in entry.profiles:
        config = DatasetConfig.model_validate(dataset_data(entry, profile, pinned=False, root=root))
        found[profile] = tasks_hash(DATASETS.get(config.source.type)().load(config).tasks)
    return found


def harness_config(name: str, root: Path = Path()) -> dict[str, Any]:
    path = Path(name) if name.endswith((".yaml", ".yml")) else root / HARNESS_DIR / f"{name}.yaml"
    if not path.is_file():
        raise ConfigError(f"unknown harness '{name}': no {path}")
    return dict(read_yaml(path))


def build_config(
    selection: Selection,
    *,
    name: str,
    model: str,
    base_url: str,
    agent_base_url: str | None,
    harnesses: list[str],
    revision: str | None = None,
    api_key_env: str | None = None,
    backend: str = "openai_compatible",
    concurrency: int = 1,
    timeout_s: float | None = None,
    attempts: int = 1,
    seed: int = 0,
    harbor_version: str = "0.27.0",
    harbor_command: list[str] | None = None,
    sandbox_network: str | None = None,
    trial_subnets: str | None = None,
    output_dir: str = "runs",
    sampling: dict[str, Any] | None = None,
    server_args: dict[str, Any] | None = None,
) -> EvalConfig:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ConfigError(f"run name '{name}' may use letters, digits, '.', '_' and '-' only")
    modes = {e.sandbox_network for e in selection.included}
    if len(modes) > 1:
        raise ConfigError(
            "the selected benchmarks need different sandbox networks "
            f"({', '.join(f'{e.name}: {e.sandbox_network}' for e in selection.included)}); "
            "run them as separate suites, for example terminal-bench-only"
        )
    sandbox_network = sandbox_network or modes.pop()
    harness_list = []
    for h in harnesses:
        data = harness_config(h, selection.root)
        if timeout_s is not None:
            data["timeout_s"] = timeout_s
        harness_list.append(data)
    model_data: dict[str, Any] = {"id": model}
    model_data.update({"revision": revision} if revision else {"revision_unpinned": True})
    runner: dict[str, Any] = {
        "type": "harbor",
        "version": harbor_version,
        "n_concurrent": concurrency,
        "prebuilt": True,
        "sandbox_network": sandbox_network,
    }
    if harbor_command:
        runner["command"] = harbor_command
    if any(e.declared_images for e in selection.included):
        runner["declared_images"] = True
    if preps := {e.verifier_prep for e in selection.included if e.verifier_prep}:
        if len(preps) > 1:
            raise ConfigError(
                f"the selected benchmarks need different verifier preparations: {sorted(preps)}"
            )
        runner["verifier_prep"] = preps.pop()
    if trial_subnets:
        runner["trial_subnets"] = trial_subnets
    inference: dict[str, Any] = {"backend": backend, "base_url": base_url, "served_model": model}
    if agent_base_url:
        inference["agent_base_url"] = agent_base_url
    if api_key_env:
        inference["api_key_env"] = api_key_env
    if sampling:
        inference["sampling"] = sampling
    if server_args:
        inference["server_args"] = server_args
    raw = {
        "kind": "eval",
        "name": name,
        "seed": seed,
        "output_dir": output_dir,
        "model": model_data,
        "inference": inference,
        "harnesses": harness_list,
        "datasets": [dataset_data(e, selection.profile, root=selection.root) for e in selection.included],
        "runner": runner,
        "n_attempts": attempts,
    }
    return EvalConfig.model_validate(raw)
