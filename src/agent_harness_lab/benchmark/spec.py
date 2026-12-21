"""Declarative specs. Everything is YAML so a new benchmark or suite needs no Python."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, ValidationError, model_validator

from agent_harness_lab.core.config import Strict
from agent_harness_lab.errors import ConfigError

PROFILES = ("smoke", "quick", "full")
type Profile = Literal["smoke", "quick", "full"]


class Domain(Strict):
    id: str
    title: str
    description: str = ""


class DomainFile(Strict):
    domains: list[Domain]


class PrepareStep(Strict):
    """Generate tasks from an upstream repository.

    Runs `python <generator> <task spec> --clone <clone> --out <dir>` for each matching task spec.
    """

    repo: str
    """Public git URL, cloned once into the prepare cache."""
    generator: str
    """Generator script, relative to the repository root."""
    tasks: str
    """Glob of the task spec directories this step generates, relative to the repository root."""


class BenchmarkEntry(Strict):
    """One benchmark of the catalog. `coverage` says whether it measures the domain itself."""

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    title: str
    domain: str
    coverage: Literal["direct", "proxy"]
    """`proxy`: measures a related ability only (for example generic C or Python repository tasks)."""
    level: Literal["agent", "model"]
    """`agent`: an agent harness works in a sandbox. `model`: single-shot model evaluation."""
    status: Literal["available", "planned"]
    verification: str
    """How success is decided, for example `hidden unit tests in a Harbor verifier`. Never an LLM judge."""
    dataset: str | None = None
    """Path of a dataset config (configs/datasets/*.yaml); required when available."""
    license: str | None = None
    notes: str = ""
    synthetic: bool = False
    """The tasks are made from real code by a fixed rule (for example by removing function bodies), not taken
    from upstream history. Reports label such a run, and its scores are not mixed with real-task scores."""
    declared_images: bool = False
    """The tasks name their own published image (`environment.docker_image`); the run uses it as the base."""
    sandbox_network: Literal["inference_only", "open"] = "inference_only"
    """What the agent can reach. `open` only for a benchmark whose tasks need the internet (Terminal-Bench);
    its results are labelled and never mixed with `inference_only` ones."""
    verifier_prep: Literal["uv-offline"] | None = None
    """Layer added to each task image at build time so the verifier works without network."""
    image_lock: str | None = None
    """Path of a file mapping task ids to the digest of their base image, for tasks whose Dockerfile builds
    `FROM` a mutable tag. `benchmark run` checks the local image against it."""
    profiles: dict[Profile, list[str] | Literal["all"]] = Field(default_factory=dict)
    """Pinned task names per profile. `all` means the dataset config's whole task list. A profile that is
    not listed is not offered by this benchmark."""

    hashes: dict[Profile, str] = Field(default_factory=dict)
    """`tasks_hash` of each pinned profile (from `agentlab benchmark pin`). A loaded task list that differs,
    by name or by content, is an error, so a Quick profile cannot drift silently."""

    prepare: list[PrepareStep] = Field(default_factory=list)
    """Steps of `agentlab benchmark prepare`, for tasks generated from upstream history, not committed."""

    @model_validator(mode="after")
    def _check(self) -> BenchmarkEntry:
        if self.status == "available" and (self.dataset is None or not self.profiles):
            raise ValueError("an available benchmark needs a dataset config and at least one profile")
        if self.status == "planned" and self.profiles:
            raise ValueError("a planned benchmark offers no profile yet")
        if unknown := sorted(set(self.hashes) - set(self.profiles)):
            raise ValueError(f"hashes for profiles that do not exist: {unknown}")
        for profile, tasks in self.profiles.items():
            if tasks != "all" and (not tasks or len(set(tasks)) != len(tasks)):
                raise ValueError(f"profile '{profile}' needs a non-empty list of unique task names")
        return self


class Suite(Strict):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    version: int = Field(ge=1)
    """Bump when members or pinned tasks change; results of different versions are not directly comparable."""
    description: str
    members: list[str] = Field(min_length=1)
    """Benchmark names, or other suite names (expanded once, no cycles)."""


def _read(path: Path) -> object:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError, UnicodeDecodeError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc


def _validate[T: Strict](model: type[T], path: Path) -> T:
    try:
        return model.model_validate(_read(path))
    except ValidationError as exc:
        lines = "\n".join(f"  {'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise ConfigError(f"invalid {model.__name__} in {path}:\n{lines}") from exc


class Catalog:
    """Domains, benchmarks and suites found under one root (default `benchmarks/`)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.domains: dict[str, Domain] = {}
        self.benchmarks: dict[str, BenchmarkEntry] = {}
        self.suites: dict[str, Suite] = {}
        domains = root / "domains.yaml"
        if not domains.is_file():
            raise ConfigError(f"no benchmark catalog at {root} (missing domains.yaml)")
        self.domains = {d.id: d for d in _validate(DomainFile, domains).domains}
        for path in sorted((root / "catalog").glob("*.yaml")):
            entry = _validate(BenchmarkEntry, path)
            if entry.name != path.stem:
                raise ConfigError(f"{path}: name '{entry.name}' must match the file name")
            if entry.domain not in self.domains:
                raise ConfigError(f"{path}: unknown domain '{entry.domain}'")
            self.benchmarks[entry.name] = entry
        for path in sorted((root / "suites").glob("*.yaml")):
            suite = _validate(Suite, path)
            if suite.name != path.stem:
                raise ConfigError(f"{path}: name '{suite.name}' must match the file name")
            self.suites[suite.name] = suite
        for suite in self.suites.values():
            self.expand(suite.name)  # unknown members and cycles fail at load

    def expand(self, name: str, _stack: tuple[str, ...] = ()) -> list[BenchmarkEntry]:
        """The benchmarks of a suite, in order, without duplicates."""
        if name in _stack:
            raise ConfigError(f"suite cycle: {' -> '.join((*_stack, name))}")
        if name not in self.suites:
            raise ConfigError(f"unknown suite '{name}'; available: {', '.join(sorted(self.suites))}")
        found: dict[str, BenchmarkEntry] = {}
        for member in self.suites[name].members:
            if member in self.suites:
                found.update({b.name: b for b in self.expand(member, (*_stack, name))})
            elif member in self.benchmarks:
                found[member] = self.benchmarks[member]
            else:
                raise ConfigError(f"suite '{name}' names unknown member '{member}'")
        return list(found.values())
