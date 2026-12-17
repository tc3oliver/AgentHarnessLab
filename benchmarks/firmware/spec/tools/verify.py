"""Grade /app: restore every test file the agent may have touched, put the hidden fru tests in place, build with
meson and run all libpldm unit suites. Reward 1.0 only if every suite passes, including the full dsp/fru suite.
Details go to /logs/verifier/details.json."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

APP = Path("/app")
LOG = Path("/logs/verifier")
HIDDEN = Path("/tests/fru.cpp")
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


LOG.mkdir(parents=True, exist_ok=True)
(LOG / "reward.txt").write_text("0\n")
# agent edits under tests/ are discarded; the full fru tests replace the visible subset
run("git checkout -- tests && git clean -fdq tests", 120)
shutil.copy(HIDDEN, APP / "tests/unit/dsp/fru.cpp")
run("rm -rf build", 120)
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
bad = sorted(n for n, r in results.items() if r != "OK")
if "dsp/fru" not in results:
    bad.append("dsp/fru (not run)")
fru_detail = ""
if "dsp/fru" in bad or "dsp/fru (not run)" in bad:
    fru = next(iter((APP / "build").rglob("fru")), None)
    if fru and fru.is_file():
        fru_detail = run(f"'{fru}' 2>&1 | grep -E '^\\[  (FAILED|PASSED)' | head -40", 120).stdout
finish(1.0 if not bad else 0.0, "graded", suites=results, failed_suites=bad, fru_summary=fru_detail)
