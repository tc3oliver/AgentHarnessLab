"""The experiment manifest: what is needed to say whether two runs are comparable, and to repeat one."""

from __future__ import annotations

import os
import platform
import re
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from agent_harness_lab import __version__
from agent_harness_lab.core.config import EvalConfig, canonical_hash
from agent_harness_lab.core.endpoint import EndpointInfo
from agent_harness_lab.dataset.base import LoadedDataset, Provenance
from agent_harness_lab.dataset.loaders import tasks_hash
from agent_harness_lab.errors import RunError

MANIFEST_FILE = "manifest.json"
_PACKAGES = ("harbor", "openenv", "trl", "peft", "transformers", "torch", "vllm")


class CodeInfo(BaseModel):
    package_version: str
    commit: str | None
    dirty: bool | None


class DatasetInfo(BaseModel):
    name: str
    split: str
    revision: str
    license: str | None
    n_tasks: int
    tasks_hash: str
    version: str | None = None
    source_type: str | None = None
    source: str | None = None
    source_revision: str | None = None
    source_path: str | None = None
    redistributable: bool | None = None

    @field_validator("tasks_hash", mode="before")
    @classmethod
    def _prefix(cls, value: object) -> object:
        """Manifests written before the prefix existed hold bare hex."""
        if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
            return f"sha256:{value}"
        return value


class HarnessInfo(BaseModel):
    name: str
    requested_version: str
    observed_versions: list[str] = []


class BenchmarkInfo(BaseModel):
    """Which suite and profile a run came from and which members were left out, with the reason."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    suite: str
    suite_version: int
    profile: str
    benchmarks: list[str]
    skipped: dict[str, str] = {}
    synthetic: list[str] = []
    """Benchmarks among `benchmarks` whose tasks are made from real code by a rule (not upstream tasks)."""
    base_images: dict[str, str] = {}
    """Task id to the digest of the base image the run was checked against (`benchmark run`, from the
    benchmark's image lock). Tasks without a lock entry are absent: their base image is not pinned."""
    mode: Literal["controlled", "native"] | None = None
    """Declared at run time. `controlled`: same harness and configuration for every model. `native`: each
    model with its own recommended settings. Never inferred; absent means unlabelled."""


class Manifest(BaseModel):
    """`schema_version` stays 1 because every field added since is optional with a default: a newer reader
    accepts an older manifest. An older reader rejects a newer one (`extra="forbid"`) rather than ignoring
    fields it does not know. Add a field only with a default; bump `schema_version` for anything else."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    name: str
    status: Literal["running", "completed", "failed"]
    simulated: bool
    created_at: datetime
    finished_at: datetime | None = None
    error: str | None = None
    n_planned: int
    n_recorded: int = 0
    seed: int
    config: EvalConfig
    config_hash: str
    code: CodeInfo
    datasets: list[DatasetInfo]
    harnesses: list[HarnessInfo]
    python: str
    platform: str
    packages: dict[str, str]
    runtime: dict[str, str]
    """Versions reported by the runner at preflight: Harbor, Docker, served model, engine."""
    benchmark: BenchmarkInfo | None = None
    """Set by `agentlab benchmark run`; absent for runs made from a config file."""
    endpoint: EndpointInfo | None = None
    """What the serving endpoint reported at run start; absent for simulated runs and older manifests."""
    pid: int | None = None
    host: str | None = None
    """Process and machine of the run, so a reader can tell a killed run (SIGKILL cannot be caught) from a
    live one when the status is still `running`. Absent in older manifests. `host` is the machine's own name:
    it stays in manifest.json and is not written to report.md or any other published output."""

    @model_validator(mode="before")
    @classmethod
    def _old_runs_had_an_open_sandbox(cls, data: Any) -> Any:
        """Runs from before `runner.sandbox_network` had an open sandbox, whatever the default is now."""
        if not isinstance(data, dict) or not isinstance(data.get("config"), dict):
            return data
        runner = data["config"].get("runner")
        if isinstance(runner, dict) and runner.get("type") == "harbor":
            # Runs from before each option: open, and on Docker's own subnets.
            old = {"sandbox_network": "open", "trial_subnets": None}
            data = {**data, "config": {**data["config"], "runner": {**old, **runner}}}
        return data

    def comparability(self) -> dict[str, Any]:
        """Everything that must match between two arms. Model and adapter are the variable under test."""
        c = self.config
        return {
            "simulated": self.simulated,
            "benchmark": None
            if self.benchmark is None
            else self.benchmark.model_dump(exclude={"skipped", "base_images"}),
            "package_version": self.code.package_version,
            "seed": self.seed,
            "n_attempts": c.n_attempts,
            "datasets": sorted(
                (d.name, d.version or "", d.split, d.revision, d.tasks_hash) for d in self.datasets
            ),
            "harnesses": [h.model_dump() for h in sorted(c.harnesses, key=lambda h: h.name)],
            "observed_harness_versions": sorted((h.name, tuple(h.observed_versions)) for h in self.harnesses),
            "sampling": c.inference.sampling.model_dump(),
            "server_args": c.inference.server_args,
            "runner": None if self.simulated else c.runner.model_dump(exclude={"trial_subnets"}),
            "cost": c.cost.model_dump() if c.cost else None,
            "hardware": c.hardware.model_dump(),
            "packages": self.packages,
            "runtime": {k: v for k, v in self.runtime.items() if k not in {"served_model", "trial_subnets"}},
        }

    def write(self, run_dir: Path) -> None:
        tmp = run_dir / f"{MANIFEST_FILE}.tmp"
        tmp.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        tmp.replace(run_dir / MANIFEST_FILE)

    @classmethod
    def read(cls, run_dir: Path) -> Manifest:
        path = run_dir / MANIFEST_FILE
        try:
            return cls.model_validate_json(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise RunError(f"{run_dir} is not a run directory: cannot read {MANIFEST_FILE}") from exc
        except ValidationError as exc:
            raise RunError(f"invalid manifest {path}: {exc}") from exc


def _git(*args: str) -> str | None:
    """Query the checkout that contains this package; installed wheels have no commit."""
    here = Path(__file__).resolve().parent
    try:
        out = subprocess.run(  # noqa: S603
            ["git", "-C", str(here), *args],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def code_info() -> CodeInfo:
    # A wheel in some other project's .venv would otherwise report that project's commit.
    tracked = _git("ls-files", "--error-unmatch", Path(__file__).name)
    if tracked is None:
        return CodeInfo(package_version=__version__, commit=None, dirty=None)
    status = _git("status", "--porcelain")
    return CodeInfo(
        package_version=__version__,
        commit=_git("rev-parse", "HEAD"),
        dirty=None if status is None else bool(status),
    )


def installed_packages() -> dict[str, str]:
    found = {}
    for name in _PACKAGES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            continue
    return found


def _provenance(p: Provenance) -> dict[str, Any]:
    return {
        "source_type": p.source_type,
        "source": p.location,
        "source_revision": p.revision,
        "source_path": p.path,
        "redistributable": p.redistributable,
    }


def new_manifest(
    config: EvalConfig,
    datasets: list[LoadedDataset],
    n_planned: int,
    simulated: bool,
    runtime: dict[str, str],
    benchmark: BenchmarkInfo | None = None,
    endpoint: EndpointInfo | None = None,
) -> Manifest:
    return Manifest(
        name=config.name,
        status="running",
        simulated=simulated,
        created_at=datetime.now(UTC),
        n_planned=n_planned,
        seed=config.seed,
        config=config,
        config_hash=canonical_hash(config.model_dump(mode="json")),
        code=code_info(),
        datasets=[
            DatasetInfo(
                name=d.config.name,
                split=d.config.split,
                revision=d.revision,
                license=d.config.license,
                n_tasks=len(d.tasks),
                tasks_hash=tasks_hash(d.tasks),
                version=d.config.version,
                **({} if d.provenance is None else _provenance(d.provenance)),
            )
            for d in datasets
        ],
        harnesses=[HarnessInfo(name=h.name, requested_version=h.version) for h in config.harnesses],
        python=platform.python_version(),
        platform=f"{platform.system()}-{platform.machine()}",
        packages=installed_packages(),
        runtime=runtime,
        benchmark=benchmark,
        endpoint=endpoint,
        pid=os.getpid(),
        host=platform.node(),
    )
