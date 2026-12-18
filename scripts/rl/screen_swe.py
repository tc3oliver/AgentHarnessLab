"""Screening rollouts: the base policy on the training pool, four attempts per task, no training.

Runs through the same OpenEnv server, sandbox policy and harness as `grpo_swe.py`, with `purpose="eval"`, so it
needs no GPU and no TRL; the trainer image has what it needs. It exists because `agentlab eval` refuses train
splits. Writes results.jsonl rows (`task_id`, `attempt`, `outcome`, `reward`) that `training.selection band`
reads. A rollout the server could not grade is `infra_error` and does not count.

Rows carry `engine` (ROLLOUT_LLM_URL) and `duration_s`. Resuming skips graded (task, attempt) pairs and runs `infra_error` pairs again.
Environment: SCREEN_MODEL (the served model or LoRA module to screen, default the base model); SCREEN_TEMPERATURE and SCREEN_TOP_K (sampling, default 1.0 and -1).
`--harness NAME` (default Pi) screens another harness, for example `opencode-v2` against an OpenEnv server and a staged directory of that
harness; its rows then carry `harness`, and its agent timeout and step limit come from `HARNESS_AGENT_TIMEOUT_SEC` /
`HARNESS_AGENT_STEP_LIMIT` (`name=value`) if they name it. Pi rows are unchanged.
`--purpose train` runs the rollouts as the trainer's (the harness's training seam settings, training sampling and capture; rows say `purpose`).
`--save-turns DIR` (opt-in) also writes one `<task>.a<attempt>.json` per graded rollout there: the engine's prompt and sampled token ids of every model call
with the reward, harness, model-call count and an error flag per call (`rft_data.rollout_record`); `rft_data.py captured` builds the RFT dataset from them.
Usage: screen_swe.py [--harness NAME] [--purpose eval|train] [--save-turns DIR] OPENENV_URL STAGED_TASKS_DIR_AS_SERVED OUT.jsonl ATTEMPTS CONCURRENCY (at most 16)
"""

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial

from agent_harness_lab.training.grpo import Run1, drop_partial_tail, graded_pairs, read_rows, screening_row
from agent_harness_lab.training.joint import screen_options, screen_purpose
from harbor_env.harness import HarborSessionFactory

RUN = Run1()
ENGINE = os.environ["ROLLOUT_LLM_URL"]
MODEL = (
    os.environ.get("SCREEN_MODEL") or RUN.model
)  # S3c screens the reference policy: SCREEN_MODEL=pi-adapted (a module the engine serves)


def screen_sampling(environ) -> dict:
    """The sampling a screen sends. Run 1's (T 1.0, top_p 1, top_k off) unless SCREEN_TEMPERATURE / SCREEN_TOP_K are set (a run with another
    harness' evaluation sampling, for example T 0.8 and top_k 20 for OpenCode); the rows say what was sent."""
    return {
        "temperature": float(environ.get("SCREEN_TEMPERATURE") or RUN.temperature),
        "top_p": 1.0,
        "top_k": int(environ.get("SCREEN_TOP_K") or -1),
    }


def take_option(argv: list[str], name: str) -> tuple[list[str], str | None]:
    """`name VALUE` removed from argv (None when absent)."""
    if name not in argv:
        return argv, None
    i = argv.index(name)
    if i + 1 >= len(argv):
        sys.exit(f"{name} needs a directory")
    return argv[:i] + argv[i + 2 :], argv[i + 1]


def save_turns(directory: str, task_id: str, attempt: int, harness: str, reward, flags, result) -> None:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rft"))
    from rft_data import rollout_record

    roots = sum(1 for c in getattr(result, "conversations", None) or [] if c.role == "agent")
    refused = next(
        (str(f) for f in getattr(result, "findings", None) or [] if str(f).startswith("[FATAL")), None
    )
    record = rollout_record(
        task_id=task_id,
        attempt=attempt,
        harness=harness,
        model=MODEL,
        reward=reward,
        flags=flags,
        # as openenv_scripted_check.py: the agent's own calls; a discarded retry is not trained on and not an error
        turns=[t for t in getattr(result, "turns", None) or [] if t.role == "agent" and not t.discarded],
        agent_roots=roots,
        capture_refused=refused,
    )
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{task_id}.a{attempt}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(record, f)
    os.replace(path + ".tmp", path)


def try_save_turns(*a) -> None:
    """A failure to write the turns must not turn a graded rollout into an infra_error row."""
    try:
        save_turns(*a)
    except Exception as exc:
        print(f"--save-turns failed for {a[1]} attempt {a[2]}: {type(exc).__name__}: {exc}", file=sys.stderr)


def main() -> None:
    argv, turns_dir = take_option(sys.argv[1:], "--save-turns")
    try:
        rest, purpose = screen_purpose(argv)
        args, harness, timeout_sec, step_limit = screen_options(rest, os.environ, RUN)
    except ValueError as exc:
        sys.exit(str(exc))
    limits = (  # a harness given: the rows say which limits were used; Pi rows keep their shape
        {"agent_timeout_sec": timeout_sec, "agent_step_limit": step_limit} if harness else {}
    ) | ({"purpose": purpose} if purpose != "eval" else {})  # a train-purpose screen says so in every row
    # Every field explicit: the model's generation_config.json has top_k 20 and top_p 0.95, which vLLM fills in when a request omits them. A train-purpose
    # screen sends exactly what the trainer's session does (TRL's `training_sampling`: no omitted field, repetition_penalty 1.0); the eval override takes three fields.
    sampling = screen_sampling(os.environ)
    if purpose == "train":
        sampling["repetition_penalty"] = 1.0
        limits = {**limits, "sampling": sampling}  # the row says what was sent
    server, split, out, attempts, workers = args[0], args[1], args[2], int(args[3]), int(args[4])
    factory = partial(
        HarborSessionFactory,
        server,
        split=split,
        harness=harness or "pi",
        sandbox="docker",
        llm_url=os.environ["ROLLOUT_LLM_URL"],
        model=MODEL,
        api_key=os.environ["AGENTLAB_API_KEY"],
        agent_timeout_sec=timeout_sec,
        agent_step_limit=step_limit,
        reward_key="reward",
        purpose=purpose,
        **({"sampling": sampling} if purpose == "train" else {"eval_sampling": sampling}),
    )
    meta = factory()
    names = json.load(open(os.path.join(os.environ["STAGED_INDEX_DIR"], "index.json")))["tasks"]
    tasks = meta.tasks()
    if len(tasks) != len(names):
        sys.exit(f"the server lists {len(tasks)} tasks, the staged index {len(names)}")
    lock = threading.Lock()
    done = set()
    if os.path.exists(out):  # resume: graded pairs are done; infra_error and verifier_failed pairs run again
        if drop_partial_tail(out):
            print(f"{out}: dropped a truncated last line", file=sys.stderr)
        done = graded_pairs(read_rows(out))

    def one(index: int, attempt: int) -> dict:
        started = time.monotonic()
        task_id = names[index].split("__", 1)[1]
        try:
            session = factory().create(tasks[index]["instruction"])
            try:
                code = session.wait_for_completion()
                reward = session.verify([]).env_reward
                rewards = getattr(session.result, "rewards", None) or {}
                flags = {k: rewards.get(k) for k in ("forbidden", "suspicious", "verifier_failed")}
                if turns_dir and reward is not None:
                    try_save_turns(
                        turns_dir, task_id, attempt, harness or "pi", reward, flags, session.result
                    )
                # A train-purpose rollout whose capture the trainer would refuse (a FATAL finding) is dropped there: say so, exit 1 alone cannot tell it from a timeout
                refused = next(
                    (
                        str(f)
                        for f in getattr(session.result, "findings", None) or []
                        if str(f).startswith("[FATAL")
                    ),
                    None,
                )
                return screening_row(
                    task_id,
                    attempt,
                    code,
                    reward,
                    flags,
                    engine=ENGINE,
                    duration_s=time.monotonic() - started,
                    harness=harness,
                    capture_refused=refused if purpose == "train" else None,
                    **limits,
                )
            finally:
                session.close()
        except Exception as exc:  # one task must not kill the screener: no verdict is an infra_error row
            error = {"error": f"{type(exc).__name__}: {exc}"[:200]}
            return screening_row(
                task_id,
                attempt,
                1,
                None,
                error,
                engine=ENGINE,
                duration_s=time.monotonic() - started,
                harness=harness,
                **limits,
            )

    jobs = [
        (i, a)
        for a in range(1, attempts + 1)
        for i in range(len(names))
        if (names[i].split("__", 1)[1], a) not in done
    ]
    with ThreadPoolExecutor(workers) as pool, open(out, "a") as sink:
        for future in as_completed([pool.submit(one, i, a) for i, a in jobs]):
            row = future.result()
            with lock:
                sink.write(json.dumps(row) + "\n")
                sink.flush()


if __name__ == "__main__":
    main()
