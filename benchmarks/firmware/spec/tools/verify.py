"""Grade /app: replace everything but `src/dsp/fru.c` by the pristine tree (with the full test file), build with
meson and run all libpldm unit suites. Reward 1.0 only if exactly the expected suites ran and all passed,
including the complete `dsp/fru` suite. Details go to /logs/verifier/details.json."""

from __future__ import annotations

import json
import shutil
import subprocess
import tarfile
from pathlib import Path

APP = Path("/app")
LOG = Path("/logs/verifier")
RESTORE = Path("/tests/restore.tar")
EXPECTED = Path("/tests/expected_suites.json")
MODULE = "src/dsp/fru.c"
details: dict[str, object] = {"stage": "start"}


def finish(reward: float, stage: str, **extra: object) -> None:
    details.update(stage=stage, reward=reward, **extra)
    (LOG / "reward.txt").write_text(f"{reward}\n")
    (LOG / "details.json").write_text(json.dumps(details, indent=2))
    print(json.dumps(details))
    raise SystemExit(0)


def run(cmd: str, timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, shell=True, cwd=APP, capture_output=True, text=True, timeout=timeout, check=False
    )


def restore() -> None:
    """Keep only the agent's module; every other top-level entry of the pristine tree is put back."""
    module = (APP / MODULE).read_bytes() if (APP / MODULE).is_file() else b""
    with tarfile.open(RESTORE) as tar:
        members = tar.getmembers()
        for top in sorted({m.name.split("/", 1)[0] for m in members}):
            target = APP / top
            if target.is_symlink() or target.is_file():
                target.unlink()
            elif target.exists():
                shutil.rmtree(target)
        tar.extractall(APP, members=members, filter="data")
    shutil.rmtree(APP / "build", ignore_errors=True)
    (APP / MODULE).write_bytes(module)


LOG.mkdir(parents=True, exist_ok=True)
(LOG / "reward.txt").write_text("0\n")
restore()
if (r := run("meson setup build -Dtests=true", 600)).returncode != 0:
    finish(0.0, "configure_failed", error=(r.stdout + r.stderr)[-1500:])
if (r := run("ninja -C build", 1500)).returncode != 0:
    finish(0.0, "build_failed", error=(r.stdout + r.stderr)[-1500:])
run("meson test -C build --no-rebuild --num-processes 1", 1500)
results: dict[str, str] = {}
log = APP / "build/meson-logs/testlog.json"
if log.exists():
    for line in log.read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            results[entry["name"].split(":", 1)[-1]] = str(entry.get("result"))
expected = set(json.loads(EXPECTED.read_text()))
bad = sorted(n for n, r in results.items() if r != "OK")
bad += [f"{n} (not run)" for n in sorted(expected - results.keys())]
bad += [f"{n} (unexpected)" for n in sorted(results.keys() - expected)]
fru_detail = ""
if "dsp/fru" in bad or "dsp/fru (not run)" in bad:
    fru = next(iter((APP / "build").rglob("fru")), None)
    if fru and fru.is_file():
        fru_detail = run(f"'{fru}' 2>&1 | grep -E '^\\[  (FAILED|PASSED)' | head -40", 120).stdout
finish(1.0 if not bad else 0.0, "graded", suites=results, failed_suites=bad, fru_summary=fru_detail)
