"""Admit candidate tasks: stub the functions, run the tests, keep a candidate only when some case fails.

    python discover.py SOURCE_ROOT LIBPLDM_DIR OUT_DIR TIER QUOTA [--runs 3]    (inside the tools image)

Needs LIBPLDM_DIR/{candidates,ranked}.json and source.yaml. Walks the ranked list of TIER in order and admits
until QUOTA tasks are admitted, so a candidate that fails admission is replaced by the next one in the list.
Rules (recorded per candidate in OUT_DIR/admission-TIER.json):
  stub_build_failed   the stubbed tree does not compile
  no_f2p              no case fails with the stub (the tests do not notice the removal)
  oracle_mismatch     restoring the bodies does not give back the pristine files
A case is fail-to-pass when it passes at the base and fails in every run with the stub; a case that passes in some
runs and fails in others is `unstable` and counts in neither set. Everything else that passes at the base is
pass-to-pass. Only the test binaries that run the stubbed lines are executed with the stub; the others cannot
change. `--cap-per-file N` skips (without recording) a candidate whose first file already has N admitted tasks. Resumable: candidates already in the admission file are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import libpldm_tests as lt
import stub


def sh(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted((root / "src").rglob("*.c")):
        h.update(p.relative_to(root).as_posix().encode() + p.read_bytes())
    return h.hexdigest()


def task_id(tier: str, ids: list[str]) -> str:
    key = hashlib.sha256("|".join(sorted(ids)).encode()).hexdigest()[:8]
    return f"synth-libpldm-{tier}-{key}"


def run_cases(work: Path, only: list[str] | None, runs: int) -> list[dict[str, bool | None]]:
    return [lt.run_all(str(work / "build"), only) for _ in range(runs)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("libpldm", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("tier")
    ap.add_argument("quota", type=int)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument(
        "--cap-per-file", type=int, default=0, help="admit at most this many tasks per source file"
    )
    a = ap.parse_args()
    source = yaml.safe_load((a.libpldm / "source.yaml").read_text())
    cands = {c["id"]: c for c in json.loads((a.libpldm / "candidates.json").read_text())}
    ranked = json.loads((a.libpldm / "ranked.json").read_text())[a.tier]
    work = Path("/tmp/synth-work")
    if not work.exists():
        shutil.copytree(a.source, work)
        for cmd in (lt.SETUP, ["ninja", "-C", "build"]):
            r = sh(cmd, work)
            if r.returncode:
                sys.exit(r.stdout[-1500:] + r.stderr[-1500:])
    pristine = tree_hash(work)
    base_file = a.out / "base_cases.txt"
    if base_file.exists():
        base = set(base_file.read_text().split("\n")) - {""}
    else:
        runs = run_cases(work, None, a.runs)
        base = {k for k in runs[0] if all(r.get(k) is True for r in runs)}
        base_file.write_text("\n".join(sorted(base)) + "\n")
        flaky = sorted({k for r in runs for k in r} - base)
        print(f"base: {len(base)} stable passing cases, {len(flaky)} flaky or failing", flush=True)
    log_file = a.out / f"admission-{a.tier}.json"
    log = json.loads(log_file.read_text()) if log_file.exists() else []
    done = {tuple(e["targets"]) for e in log}
    admitted = sum(e["status"] == "admitted" for e in log)
    for ids in ranked:
        if admitted >= a.quota:
            break
        if tuple(ids) in done:
            continue
        targets = [cands[i] for i in ids]
        files = sorted({c["file"] for c in targets})
        if (
            a.cap_per_file
            and sum(files[0] in e["files"] for e in log if e["status"] == "admitted") >= a.cap_per_file
        ):
            continue
        entry: dict = {"id": task_id(a.tier, ids), "targets": ids, "files": files}
        stub_spec, restore_spec = stub.build_specs(work, targets)
        (Path("/tmp/stub.json")).write_text(json.dumps(stub_spec))
        (Path("/tmp/restore.json")).write_text(json.dumps(restore_spec))
        sh([sys.executable, str(TOOLS / "stub.py"), "apply", "/tmp/stub.json", str(work)], work)
        built = sh(["ninja", "-C", "build"], work)
        covering = sorted({t for c in targets for t in c["tests"]})
        results = run_cases(work, covering, a.runs) if built.returncode == 0 else []
        restored = sh(
            [sys.executable, str(TOOLS / "stub.py"), "restore", "/tmp/restore.json", str(work)], work
        )
        if restored.returncode or tree_hash(work) != pristine:
            entry["status"], entry["reason"] = "dropped", "oracle_mismatch"
            sh(["rm", "-rf", str(work)], Path("/tmp"))
            shutil.copytree(a.source, work)
            sh(lt.SETUP, work)
        elif built.returncode:
            entry["status"], entry["reason"] = "dropped", "stub_build_failed"
            entry["detail"] = (built.stdout + built.stderr)[-300:]
        else:
            cases = {k for r in results for k in r}
            f2p = sorted(k for k in cases if k in base and all(r.get(k) is False for r in results))
            unstable = sorted(
                k for k in cases if k in base and k not in f2p and any(r.get(k) is False for r in results)
            )
            if not f2p:
                entry["status"], entry["reason"] = "dropped", "no_f2p"
            else:
                entry["status"] = "admitted"
                entry["tier"] = a.tier
                entry["binaries"] = covering
                tdir = a.out / "tasks" / entry["id"]
                tdir.mkdir(parents=True, exist_ok=True)
                spec = {
                    "id": entry["id"],
                    "benchmark": "firmware-synthetic-libpldm",
                    "tier": a.tier,
                    "knobs": {
                        "n_functions": len(targets),
                        "removed_exec_lines": sum(c["exec_lines"] for c in targets),
                        "n_test_binaries": len(covering),
                        "n_fail_to_pass": len(f2p),
                    },
                    "source": source,
                    "targets": [
                        {k: c[k] for k in ("id", "name", "file", "start", "end", "ret", "params")}
                        for c in targets
                    ],
                    "tests": {"binaries": covering, "fail_to_pass": f2p, "unstable": unstable},
                    "resources": {
                        "cpus": 4,
                        "memory_mb": 8192,
                        "agent_timeout_s": 1800,
                        "verifier_timeout_s": 1200,
                    },
                }
                (tdir / "task.yaml").write_text(yaml.safe_dump(spec, sort_keys=False, width=120))
        log.append(entry)
        admitted += entry["status"] == "admitted"
        log_file.write_text(json.dumps(log, indent=1) + "\n")
        print(entry["id"], entry["status"], entry.get("reason", ""), flush=True)


if __name__ == "__main__":
    main()
