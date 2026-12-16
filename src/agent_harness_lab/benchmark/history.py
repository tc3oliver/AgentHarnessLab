"""Past runs of a suite and profile, read from an output directory. Nothing is rerun."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from agent_harness_lab.core.manifest import MANIFEST_FILE, Manifest
from agent_harness_lab.core.results import Outcome
from agent_harness_lab.errors import RunError
from agent_harness_lab.reporting.writers import read_results


class HistoryEntry(BaseModel):
    name: str
    """The directory name: what `compare` resolves."""
    path: str
    model: str
    suite: str | None
    profile: str | None
    mode: str | None
    status: str
    network: str | None = None
    """`sandbox_network` of the run; `open` results are not comparable with `inference_only` ones."""
    created_at: datetime
    n_graded: int | None
    solve_rate: float | None
    """Solved / graded over first attempts; None when the results cannot be read or nothing was graded."""
    n_verifier_errors: int | None = None
    """First attempts whose verifier gave no verdict (left out of `solve_rate`)."""
    strict_solve_rate: float | None = None
    """The same with every verifier error counted as a failure."""
    manifest_hash: str


def history(
    root: Path,
    *,
    suite: str | None = None,
    profile: str | None = None,
    model: str | None = None,
    warn: Callable[[str], None] = lambda _: None,
) -> list[HistoryEntry]:
    entries = []
    for path in sorted(root.glob(f"*/{MANIFEST_FILE}")):
        run_dir = path.parent
        try:
            manifest = Manifest.read(run_dir)
        except RunError as exc:
            warn(f"skipped {run_dir.name}: {exc}")  # do not hide the other runs
            continue
        info = manifest.benchmark
        if (suite and (info is None or info.suite != suite)) or (
            profile and (info is None or info.profile != profile)
        ):
            continue
        if model and manifest.config.model.id != model:
            continue
        try:
            every = [r for r in read_results(run_dir) if r.attempt == 1]
        except RunError as exc:
            warn(f"{run_dir.name}: solve rate unknown: {exc}")
            every = []
        first = [r for r in every if r.outcome.graded]
        invalid = sum(r.outcome is Outcome.VERIFIER_ERROR for r in every)
        solved = sum(r.outcome is Outcome.SOLVED for r in first)
        entries.append(
            HistoryEntry(
                name=run_dir.name,
                path=str(run_dir),
                model=manifest.config.model.id,
                suite=info.suite if info else None,
                profile=info.profile if info else None,
                mode=info.mode if info else None,
                status=manifest.status,
                network=getattr(manifest.config.runner, "sandbox_network", None),
                created_at=manifest.created_at,
                n_graded=len(first) if first else None,
                solve_rate=solved / len(first) if first else None,
                n_verifier_errors=invalid if every else None,
                strict_solve_rate=solved / (len(first) + invalid) if first or invalid else None,
                manifest_hash=manifest.config_hash,
            )
        )
    return sorted(entries, key=lambda e: e.created_at)


def resolve_run(spec: str, root: Path) -> Path:
    """The run named `spec` under `root`, or the directory `spec`. Both existing and different is an error."""
    found = [c for c in (root / spec, Path(spec)) if (c / MANIFEST_FILE).is_file()]
    if len(found) == 2 and found[0].resolve() != found[1].resolve():
        raise RunError(f"'{spec}' is ambiguous: both {found[0]} and ./{spec} are runs; pass one as a path")
    if not found:
        raise RunError(f"'{spec}' is not a run directory and no run of that name is under {root}")
    return found[0]
