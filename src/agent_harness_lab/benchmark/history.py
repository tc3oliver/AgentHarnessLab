"""Past runs of a suite and profile, read from an output directory. Nothing is rerun."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from agent_harness_lab.core.manifest import MANIFEST_FILE, Manifest
from agent_harness_lab.core.results import Outcome
from agent_harness_lab.errors import RunError
from agent_harness_lab.reporting.writers import read_results


class HistoryEntry(BaseModel):
    name: str
    path: str
    model: str
    suite: str | None
    profile: str | None
    mode: str | None
    status: str
    created_at: datetime
    n_graded: int | None
    solve_rate: float | None
    """Solved / graded over first attempts; None when the results cannot be read or nothing was graded."""
    manifest_hash: str


def history(
    root: Path, *, suite: str | None = None, profile: str | None = None, model: str | None = None
) -> list[HistoryEntry]:
    entries = []
    for path in sorted(root.glob(f"*/{MANIFEST_FILE}")):
        run_dir = path.parent
        try:
            manifest = Manifest.read(run_dir)
        except RunError:
            continue  # not a readable run; do not hide the others
        info = manifest.benchmark
        if (suite and (info is None or info.suite != suite)) or (
            profile and (info is None or info.profile != profile)
        ):
            continue
        if model and manifest.config.model.id != model:
            continue
        try:
            first = [r for r in read_results(run_dir) if r.attempt == 1 and r.outcome.graded]
        except RunError:
            first = []
        solved = sum(r.outcome is Outcome.SOLVED for r in first)
        entries.append(
            HistoryEntry(
                name=manifest.name,
                path=str(run_dir),
                model=manifest.config.model.id,
                suite=info.suite if info else None,
                profile=info.profile if info else None,
                mode=info.mode if info else None,
                status=manifest.status,
                created_at=manifest.created_at,
                n_graded=len(first) if first else None,
                solve_rate=solved / len(first) if first else None,
                manifest_hash=manifest.config_hash,
            )
        )
    return sorted(entries, key=lambda e: e.created_at)


def resolve_run(spec: str, root: Path) -> Path:
    """A run directory, or the name of one under `root`."""
    for candidate in (Path(spec), root / spec):
        if (candidate / MANIFEST_FILE).is_file():
            return candidate
    raise RunError(f"'{spec}' is not a run directory and no run of that name is under {root}")
