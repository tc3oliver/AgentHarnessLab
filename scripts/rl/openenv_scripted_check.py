"""A real harness rollout through the OpenEnv server and its capture proxy against a scripted endpoint: no GPU, no model.

Runs in the venv of `serve_openenv.sh` (openenv 0.14.0 and harbor 0.27.0), with the staged task directory of the harness under
test. It starts a `ScriptedCaptureEndpoint` (vLLM-shaped: token ids and logprobs, `agent_harness_lab.training.scripted_endpoint`), starts
the real `serve_openenv.py` against it (all of its patches: a /28 per rollout, the one-port forwarder, the verifier's own /28, the
OpenCode v2 seam with `ENABLE_OPENCODE_V2=1`), runs rollouts through `HarborSessionFactory` as the GRPO trainer does
(`purpose=train`, the sampling of Run1), and prints what the capture saw. It stops the server by its PID when it is done.

Usage: openenv_scripted_check.py STAGED_DIR --out DIR [--harness opencode-v2] [--pick 0 6] [--scenario bash_then_done|loop]
         [--step-limit 40] [--agent-timeout 600] [--rollouts 1] [--envs DIR] [--port 18200] [--capture-port 18300]
Writes DIR/evidence-<scenario>.json (one record per rollout) and prints one line per rollout:
  reward, ok, exit code, the agent / auxiliary / discarded conversation roots, the turns, the token ids and logprobs per turn
  (all aligned), the findings, and what the endpoint was asked (agent calls, tool-less calls such as session titles).
Exit code 1 if a rollout is not a clean capture (no trainable turns, misaligned ids, more than one agent root) unless `--expect-refusal`.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from agent_harness_lab.training.grpo import ended_on
from agent_harness_lab.training.scripted_endpoint import KEY, MODEL, ScriptedCaptureEndpoint

ap = argparse.ArgumentParser()
ap.add_argument("staged", type=Path)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--harness", default="opencode-v2")
ap.add_argument("--pick", type=int, nargs="+", default=[0], help="indices of the staged tasks (staged order)")
ap.add_argument("--scenario", default="bash_then_done", choices=["bash_then_done", "loop"])
ap.add_argument("--step-limit", type=int, default=40)
ap.add_argument("--agent-timeout", type=float, default=600.0)
ap.add_argument("--rollouts", type=int, default=1, help="rollouts per picked task")
ap.add_argument(
    "--envs",
    type=Path,
    default=Path(os.environ.get("OPENENV_ENVS", Path.home() / "Developer/scratch/OpenEnv/envs")),
)
ap.add_argument("--port", type=int, default=18200)
ap.add_argument("--capture-port", type=int, default=18300)
ap.add_argument("--trial-subnets", default=os.environ.get("TRIAL_SUBNETS", "10.232.100.0/24"))
ap.add_argument(
    "--expect-refusal",
    action="store_true",
    help="the scenario is meant to run into the step limit: report, do not fail",
)
ns = ap.parse_args()
sys.path.insert(0, str(ns.envs))
from harbor_env.harness import HarborSessionFactory


def wait_ready(url: str, proc: subprocess.Popen, seconds: float = 180) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if proc.poll() is not None:
            sys.exit(f"the server exited with {proc.returncode}: see {ns.out}/server.log")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2):  # noqa: S310
                return
        except OSError:
            time.sleep(1)
    sys.exit("the server did not become ready")


def evidence(session, code: int, endpoint_rows: list[dict]) -> dict:
    result = session.result
    roots = [c for c in result.conversations if c.role == "agent"]
    turns = [t for t in result.turns if t.role == "agent" and not t.discarded]
    row = {
        "task": session._task_index,
        "exit_code": code,
        "ok": result.ok,
        "error": result.error,
        "reward": result.reward,
        "rewards": result.rewards,
        "rollout_type": result.rollout_type,
        "capture_level": result.capture_level,
        "agent_roots": len(roots),
        "auxiliary_roots": sum(c.role == "auxiliary" for c in result.conversations),
        "discarded_roots": sum(c.role == "discarded" for c in result.conversations),
        "agent_turns_per_root": [c.n_turns for c in roots],
        "n_turns": len(turns),
        "prompt_ids_per_turn": [len(t.prompt_token_ids) for t in turns],
        "completion_ids_per_turn": [len(t.completion_token_ids) for t in turns],
        "logprobs_per_turn": [len(t.per_token_logps) for t in turns],
        "aligned": all(len(t.completion_token_ids) == len(t.per_token_logps) > 0 for t in turns)
        and bool(turns),
        "trainable_turns": sum(t.trainable for t in turns),
        "finish_reasons": [t.finish_reason for t in turns],
        "n_trainable_tokens": getattr(result, "n_trainable_tokens", None),
        "findings": list(result.findings),
        "wall_s": getattr(result, "wall_s", None),
        "budget_stop_count": getattr(result, "budget_stop_count", None),
        "ended_on": ended_on(result, ns.step_limit),
        "endpoint_calls": len(endpoint_rows),
        "endpoint_agent_calls": sum(r["kind"] == "agent" for r in endpoint_rows),
        "endpoint_toolless_calls": sum(r["kind"] == "toolless" for r in endpoint_rows),
    }
    try:
        trace = session.fetch_training_trace()
        row["training_trace"] = "ok" if trace is not None else "none"
    except Exception as exc:
        row["training_trace"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    return row


def main() -> int:
    ns.out.mkdir(parents=True, exist_ok=True)
    with ScriptedCaptureEndpoint("127.0.0.1", scenario=ns.scenario) as endpoint:
        env = {
            k: v
            for k, v in os.environ.items()
            if k in ("PATH", "HOME", "LANG", "XDG_RUNTIME_DIR", "SSL_CERT_FILE") or k.startswith("DOCKER_")
        }
        env.update(
            ENABLE_OPENCODE_V2="1",
            OPENENV_LLM_API_KEY=KEY,
            OPENENV_HARBOR_AGENT_VERSIONS='{"pi": "1.5.2", "opencode-v2": "2.2.7"}',
            TRIAL_SUBNETS=ns.trial_subnets,
            HARBOR_TELEMETRY="off",
            MAX_CONCURRENT_ENVS="20",
        )
        command = [
            sys.executable,
            "-I",
            str(HERE / "serve_openenv.py"),
            str(ns.staged),
            "--llm-url",
            endpoint.url,
            "--model",
            MODEL,
            "--port",
            str(ns.port),
            "--capture-port",
            str(ns.capture_port),
            "--max-output-tokens",
            "4096",
        ]
        server = subprocess.Popen(  # noqa: S603
            command,
            env=env,
            stdout=open(ns.out / "server.log", "w"),
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        try:
            wait_ready(f"http://127.0.0.1:{ns.port}", server)
            factory = HarborSessionFactory(
                f"http://127.0.0.1:{ns.port}",
                split=str(ns.staged),
                harness=ns.harness,
                sandbox="docker",
                llm_url=endpoint.url,
                model=MODEL,
                api_key=KEY,
                agent_timeout_sec=ns.agent_timeout,
                agent_step_limit=ns.step_limit,
                reward_key="reward",
                sampling={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
                purpose="train",
            )
            tasks = factory.tasks()

            def one(index: int, n: int) -> dict:
                before = len(endpoint.requests)
                session = factory.create(tasks[index]["instruction"])
                started = time.time()
                code = session.wait_for_completion()
                session.verify([])
                # requests of concurrent rollouts interleave in the endpoint's log: with one rollout at a time they are this one's
                row = evidence(session, code, endpoint.requests[before:])
                row.update(
                    task_name=tasks[index]["task_name"], rollout=n, seconds=round(time.time() - started)
                )
                session.close()
                return row

            jobs = [(i, n) for i in ns.pick for n in range(ns.rollouts)]
            with ThreadPoolExecutor(
                1 if ns.rollouts == 1 and len(ns.pick) == 1 else min(4, len(jobs))
            ) as pool:
                rows = list(pool.map(lambda j: one(*j), jobs))
        finally:
            server.send_signal(signal.SIGTERM)
            try:
                server.wait(60)
            except subprocess.TimeoutExpired:
                server.kill()
        (ns.out / f"evidence-{ns.scenario}.json").write_text(
            json.dumps({"endpoint_requests": endpoint.requests, "rollouts": rows}, indent=1)
        )
    bad = 0
    for r in rows:
        print(
            f"{r['task_name'][:44]:44} reward={r['reward']} ok={r['ok']} exit={r['exit_code']} agent_roots={r['agent_roots']} aux={r['auxiliary_roots']} "
            f"turns={r['n_turns']} aligned={r['aligned']} prompt_ids={r['prompt_ids_per_turn'][:3]}.. completion_ids={r['completion_ids_per_turn']} "
            f"endpoint(agent={r['endpoint_agent_calls']}, toolless={r['endpoint_toolless_calls']}) trace={r['training_trace']} findings={r['findings'][:2]} error={r['error']}"
        )
        bad += not (r["aligned"] and r["agent_roots"] == 1 and r["training_trace"] == "ok")
    return 0 if ns.expect_refusal or not bad else 1


if __name__ == "__main__":
    sys.exit(main())
