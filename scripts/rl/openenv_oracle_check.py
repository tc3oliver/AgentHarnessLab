"""Oracle or nop on staged tasks through the OpenEnv rollout path, with no model and no vLLM.

Runs in the venv of `serve_openenv.sh`. It imports `serve_openenv` (which patches OpenEnv's trial config and
`Trial.create` exactly as the real server does: a /28 per rollout, the one-port forwarder, a verifier with its own /28 and
a hard-linked copy of the task) and then runs each task with Harbor's `oracle` agent (solve.sh) or `nop` agent in
place of Pi. A staged task has no `solution/`, so for `oracle` give `--solutions-root` (once per source), the directory of the
generated tasks: `solution/` is copied into the staged tasks of THIS check, which must therefore be a staged
directory of its own (never the one that is served).

Usage: openenv_oracle_check.py STAGED_DIR oracle|nop --out DIR [--solutions-root DIR] [--only NAME ...]
Prints one line per task: name, reward, forbidden, suspicious, verifier_failed; exit code 1 if any task is not as expected
(oracle: reward 1; nop: reward 0) or has no verdict.
"""

import argparse
import asyncio
import shutil
import sys
from pathlib import Path

args = argparse.ArgumentParser()
args.add_argument("staged", type=Path)
args.add_argument("mode", choices=["oracle", "nop"])
args.add_argument("--out", type=Path, required=True)
args.add_argument(
    "--solutions-root",
    type=Path,
    action="append",
    help="directory of generated tasks; repeat for several sources",
)
args.add_argument("--only", nargs="*", help="staged task names (NNNN__id); default: all")
ns = args.parse_args()
sys.argv = ["serve_openenv", str(ns.staged)]  # the server module reads STAGED from argv at import
sys.path.insert(0, str(Path(__file__).resolve().parent))

import serve_openenv as server
from harbor.models.trial.config import AgentConfig
from harbor.trial.trial import Trial

BRIDGE_URL = (
    f"http://{server.BRIDGE}:8300/v1"  # the forwarder's upstream; nothing listens there in this check
)


def prepare_solutions(names: list[str]) -> None:
    if ns.mode != "oracle":
        return
    if ns.solutions_root is None:
        sys.exit("oracle needs --solutions-root")
    for name in names:
        task_id = name.split("__", 1)[1]
        found = [r / task_id / "solution" for r in ns.solutions_root if (r / task_id / "solution").is_dir()]
        if not found:
            sys.exit(f"no solution directory for {name} in {[str(r) for r in ns.solutions_root]}")
        target = ns.staged / name / "solution"
        if not target.exists():
            shutil.copytree(found[0], target)


async def one(name: str) -> tuple[str, float | None, dict]:
    config = server.build_trial_config(
        task_dir=ns.staged / name,
        harness="pi",
        sandbox="docker",
        intercept_url=BRIDGE_URL,
        session_id=f"check-{name}",
        model="check",
        trial_name=f"check-{ns.mode}-{name[:40]}",
        trials_dir=ns.out,
        agent_timeout_sec=600,
    )
    config.agent = AgentConfig(name=ns.mode, override_timeout_sec=600)
    try:
        trial = await Trial.create(config)
        result = await server.run_trial(trial, None)
    except Exception as exc:
        return name, None, {"error": f"{type(exc).__name__}: {exc}"[:200]}
    rewards = getattr(getattr(result, "verifier_result", None), "rewards", None) or {}
    info = getattr(result, "exception_info", None)
    extra = {"exception": info.exception_type} if info else {}
    return name, rewards.get("reward"), {**rewards, **extra}


async def main() -> int:
    ns.out.mkdir(parents=True, exist_ok=True)
    index = __import__("json").loads((ns.staged / "index.json").read_text())["tasks"]
    names = ns.only or index
    prepare_solutions(names)
    results = await asyncio.gather(*(one(n) for n in names))
    expected = 1.0 if ns.mode == "oracle" else 0.0
    bad = 0
    for name, reward, info in results:
        ok = reward == expected
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {name} reward={reward} {info}")
    print(f"{ns.mode}: {len(results) - bad}/{len(results)} as expected")
    return 1 if bad else 0


sys.exit(asyncio.run(main()))
