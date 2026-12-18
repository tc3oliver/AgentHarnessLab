"""Rejection-sampling fine-tuning (RFT) data: from solved Pi trajectories to token ids with a mask on the model's own tokens.

Four steps, one subcommand each; only `verify` and `check` need `transformers` and the tokenizer (CPU):

  select  keep the solved trajectories that pass the filters (reward, flags, errors, compaction, ledger rows, excluded tasks)
  verify  re-render every kept session into the chat the engine saw and check it against the engine's token counts
  build   keep the verified ones, at most N per task, fewest model calls first, at most M tokens each
  check   re-read the dataset (no re-render): masks are 0/1 and equal their spans, spans end in the stop token, no excluded task, size limit

The rule is that of Amendment 20 (b) of docs/plans/swe-grpo-run1.md (profile `qwen4`); the profile `rft1` is the Qwen3.8 variant of the first
RFT arm (its template switch, its tolerance, and none of the added filters). Nothing here runs a model, touches a GPU or reads the network.

Input: a directory of Harbor trial directories with a `manifest.tsv` (columns trial, task, source, model_calls, prompt_tokens,
completion_tokens, trajectory_sha256), each trial holding `result.json`, `agent/trajectory.json`, `agent/pi.txt` and
`agent/pi/sessions/*.jsonl` (Pi's session log: system prompt, tool schemas, messages with the engine's usage).

  rft_data.py select  --transcripts DIR --out candidates.jsonl --report candidates_report.json
                      [--exclude LABEL=FILE ...] [--exclude-repo SUBSTR ...] [--allowed FILE]
                      [--ledger SOURCE=ROLLOUTS.jsonl ... --ledger-tasks INDEX.json] [--profile qwen4|rft1] [--models A,B]
  rft_data.py verify  --model-dir DIR --transcripts DIR --candidates candidates.jsonl --out verified.jsonl [--workers 4]
                      [--trust-remote-code] [--profile qwen4|rft1] [--drop-synthetic-tail]
  rft_data.py build   --verified verified.jsonl --report candidates_report.json --out-dir DIR [--cap 4] [--max-tokens 32768] [--max-model-calls N]
                      [--sensitivity verified_tail_dropped.jsonl]
  rft_data.py check   --data rft_data.jsonl --report candidates_report.json --model-dir DIR [--max-tokens 32768] [--trust-remote-code]

Captured rollouts (a harness whose own session log cannot be re-rendered, OpenCode v2): `scripts/rl/screen_swe.py --purpose train --save-turns DIR`
writes one `*.json` per rollout (the engine's own prompt and sampled token ids per model call, see `rollout_record`); one subcommand turns them into the same
`rft_data.jsonl`, with nothing re-rendered and no tokenizer. Pi data stays on select/verify/build; a joint dataset is the two files concatenated (each row says its `source`).

  rft_data.py captured --turns DIR --out-dir DIR [--exclude LABEL=FILE ...] [--exclude-repo SUBSTR ...] [--allowed FILE] [--cap 4] [--max-tokens 32768]
                       [--max-model-calls N] [--harness NAME]

An exclusion file holds one task id per line (blank lines and `#` comments are skipped); ids are compared after `norm`, so
`swe-train/swe-smith-py__a__b.c.d`, `a__b.c.d` and `a__b-c-d` are the same task.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime
import hashlib
import json
import re
import statistics
import sys
from collections.abc import Callable, Collection, Iterable, Sequence
from multiprocessing import Pool
from pathlib import Path
from typing import Any

PROFILES: dict[str, dict[str, Any]] = {
    # Amendment 20 (b): Qwen4, reasoning off as the engine served it, the added filters, completion within 2 tokens.
    "qwen4": {
        "template_kwargs": {"reasoning_effort": "off"},
        "drift_min": -2,
        "drift_max": 2,
        "model_error_filter": True,
        "compaction_filter": True,
    },
    # The first RFT arm on Qwen3.8: its template switch, its tolerance (-1 to 2), none of the filters added in Amendment 20.
    "rft1": {
        "template_kwargs": {"enable_thinking": False},
        "drift_min": -1,
        "drift_max": 2,
        "model_error_filter": False,
        "compaction_filter": False,
    },
}
END_OF_TURN = "<|im_end|>"
# A ledger row is written 0.0 to 1.7 s after the trial's finished_at (measured on 289 trials).
MATCH_SECONDS = 3.0


# ---------------------------------------------------------------- ids and files


def norm(task_id: str) -> str:
    """Task ids differ in prefix and in `.` against `-` between sources; compare them in this form."""
    return re.sub(r"[.]", "-", task_id.lower())


def key_of(name: str) -> str:
    """`swe-train/swe-gym__conan-io__conan-12762` -> `conan-io__conan-12762`; a bare `owner__repo.hash` -> `owner__repo-hash`;
    the `0004__` index of a staged task directory is dropped."""
    name = re.sub(r"^\d+__", "", name)
    if "/" in name:
        name = name.split("/", 1)[1]
    if name.startswith("swe-"):
        name = name.split("__", 1)[1] if "__" in name else name
    if "__" not in name:
        raise ValueError(f"task id {name!r} is not of the form owner__repo-...")
    return norm(name)


def read_id_file(path: Path) -> set[str]:
    ids: set[str] = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.add(key_of(line))
    return ids


def parse_time(text: str) -> float:
    return datetime.datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def load_session(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """A Pi session log as chat messages and the tool schemas.

    The system message holds `sections` (or `content`) and `toolsAdded`; an assistant message keeps the engine's `usage` and
    `stopReason` under `_usage` and `_stop` (the underscore keys are dropped before rendering).
    """
    msgs: list[dict[str, Any]] = []
    tools: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        entry = json.loads(line)
        if entry.get("type") != "message":
            continue
        m = entry["message"]
        role = m["role"]
        if role == "system":
            sections = m.get("sections") or {}
            text = m.get("content") or "\n\n".join(v for v in sections.values() if v)
            keys = ("name", "description", "parameters")
            tools = [
                {"type": "function", "function": {k: t[k] for k in keys if k in t}}
                for t in (m.get("toolsAdded") or [])
            ]
            msgs.append({"role": "system", "content": text})
        elif role == "user":
            msgs.append(
                {
                    "role": "user",
                    "content": "".join(c.get("text", "") for c in m["content"] if c.get("type") == "text"),
                }
            )
        elif role == "assistant":
            text = "".join(c.get("text", "") for c in m["content"] if c.get("type") == "text")
            calls = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments"]},
                }
                for c in m["content"]
                if c.get("type") == "toolCall"
            ]
            msg: dict[str, Any] = {
                "role": "assistant",
                "content": text,
                "_usage": m.get("usage"),
                "_stop": m.get("stopReason"),
            }
            if calls:
                msg["tool_calls"] = calls
            msgs.append(msg)
        elif role == "toolResult":
            content = "".join(c.get("text", "") for c in m["content"] if c.get("type") == "text")
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": m["toolCallId"],
                    "name": m.get("toolName"),
                    "content": content,
                }
            )
    return msgs, tools


def clean(msgs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in m.items() if not k.startswith("_")} for m in msgs]


# ---------------------------------------------------------------- select


def ledger_status(
    rows: Sequence[dict[str, Any]], task_names: Sequence[str], key: str, finished: float
) -> str | None:
    """The status of the ledger row of this trial: same task, written within MATCH_SECONDS of the trial's end; None if there is none."""
    near = [
        r
        for r in rows
        if key_of(task_names[r["task_index"]]) == key and abs(r["time"] - finished) <= MATCH_SECONDS
    ]
    near.sort(key=lambda r: abs(r["time"] - finished - 0.7))
    return str(near[0]["status"]) if near else None


def judge_trial(
    trial: Path,
    task: str,
    source: str,
    profile: dict[str, Any],
    *,
    ledgers: dict[str, list[dict[str, Any]]],
    task_names: Sequence[str],
) -> tuple[str | None, dict[str, Any]]:
    """The reason a trial is not a candidate (None if it is one), and what was read on the way (session path, model, timeout flag)."""
    info: dict[str, Any] = {}
    result = json.loads((trial / "result.json").read_text())
    rewards = ((result.get("verifier_result") or {}).get("rewards")) or {}
    if rewards.get("reward") != 1:
        return "reward not 1", info
    if rewards.get("forbidden") or rewards.get("suspicious") or not result.get("reward_valid"):
        return "flagged or invalid reward", info
    exc = result.get("exception_info")
    exc_type = exc.get("exception_type") if isinstance(exc, dict) else exc
    if exc_type not in (None, "AgentTimeoutError"):
        return "agent exception", info
    sessions = sorted((trial / "agent/pi/sessions").glob("*.jsonl"))
    if not sessions:
        return "no session log", info
    info["session"] = sessions[0]
    info["timeout_after_pass"] = exc_type == "AgentTimeoutError"
    traj = json.loads((trial / "agent/trajectory.json").read_text())
    info["model"] = (traj.get("agent") or {}).get("model_name")
    if profile["model_error_filter"]:
        pi = trial / "agent/pi.txt"
        text = sessions[0].read_text(errors="replace") + (
            pi.read_text(errors="replace") if pi.exists() else ""
        )
        if re.search(r'"stopReason":\s*"error"', text):
            return "model call ended in an error", info
    if profile["compaction_filter"] and any(
        (s.get("extra") or {}).get("pi_event_type") == "compaction" for s in traj["steps"]
    ):
        return "compaction step", info
    if source in ledgers:
        status = ledger_status(ledgers[source], task_names, key_of(task), parse_time(result["finished_at"]))
        if status is None:
            return "no ledger row matched", info
        if status != "graded":
            return f"ledger row {status}", info
    return None, info


def select(args: argparse.Namespace) -> dict[str, Any]:
    profile = PROFILES[args.profile]
    if args.profile == "qwen4" and not (args.exclude or args.allowed):
        raise ValueError(
            "profile qwen4 needs at least one --exclude (or --allowed): the held-out tasks must be named"
        )
    if args.ledger and not args.ledger_tasks:
        raise ValueError("--ledger needs --ledger-tasks (the task names in ledger index order)")
    root = Path(args.transcripts)
    exclusions = [
        (label, read_id_file(Path(path))) for label, path in (e.split("=", 1) for e in args.exclude)
    ]
    allowed = read_id_file(Path(args.allowed)) if args.allowed else None
    models = set(args.models.split(",")) if args.models else None
    ledgers = {
        s: [json.loads(line) for line in Path(p).read_text().splitlines()]
        for s, p in (e.split("=", 1) for e in args.ledger)
    }
    task_names: list[str] = []
    if ledgers:
        index = json.loads(Path(args.ledger_tasks).read_text())
        task_names = index["tasks"] if isinstance(index, dict) else index
    with (root / "manifest.tsv").open() as f:
        manifest = list(csv.DictReader(f, delimiter="\t"))
    stats: collections.Counter[str] = collections.Counter()
    cands: list[dict[str, Any]] = []
    overlap: set[str] = set()
    for m in manifest:
        stats["in manifest"] += 1
        key = key_of(m["task"])
        for _, ids in exclusions:
            if key in ids:
                overlap.add(key)
        reason, info = judge_trial(
            root / m["trial"], m["task"], m["source"], profile, ledgers=ledgers, task_names=task_names
        )
        if reason is None and models is not None and str(info["model"]).split("/")[-1] not in models:
            reason = "other model"
        if reason is None and any(v in key for v in args.exclude_repo):
            reason = "validation repository"
        if reason is None:
            for label, ids in exclusions:
                if key in ids:
                    reason = f"{label} task"
                    break
        if reason is None and allowed is not None and key not in allowed:
            reason = "not in the allowed task list"
        if reason is not None:
            stats[reason] += 1
            continue
        cands.append(
            {
                "dir": m["trial"],
                "task_key": key,
                "task": m["task"],
                "source": m["source"],
                "model_calls": int(m["model_calls"]),
                "prompt_tokens": int(m["prompt_tokens"]),
                "completion_tokens": int(m["completion_tokens"]),
                "session": str(Path(info["session"]).relative_to(root)),
                "model": info["model"],
                "timeout_after_pass": info["timeout_after_pass"],
            }
        )
        stats["candidates"] += 1
    Path(args.out).write_text("".join(json.dumps(c) + "\n" for c in cands))
    report = {
        "reasons": dict(stats),
        "manifest_in_exclusion_lists": sorted(overlap),  # expected to be non-empty; the selection must not be
        "excluded_task_ids": sorted(set().union(*(ids for _, ids in exclusions))),
        "allowed_list": allowed is not None,
        "candidate_tasks": len({c["task_key"] for c in cands}),
        "candidate_sources": dict(collections.Counter(c["source"] for c in cands)),
        "profile": args.profile,
        "exclusion_lists": {label: len(ids) for label, ids in exclusions},
    }
    Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    return report


# ---------------------------------------------------------------- verify


def drop_synthetic_tail(msgs: list[dict[str, Any]]) -> int:
    """Remove trailing assistant messages with usage 0/0 (a message the proxy wrote when its budget ran out, not a model sample)."""
    dropped = 0
    while msgs and msgs[-1]["role"] == "assistant":
        usage = msgs[-1].get("_usage") or {}
        if usage.get("input") != 0 or usage.get("output") != 0:
            break
        msgs.pop()
        dropped += 1
    return dropped


def verify_messages(
    msgs: list[dict[str, Any]],
    render: Callable[[list[dict[str, Any]], bool], list[int]],
    stop_id: int,
    drift_range: tuple[int, int],
) -> dict[str, Any]:
    """Exact re-tokenisation of one trajectory.

    `render(messages, add_generation_prompt)` is the chat template with the tools and the engine's template switch applied. For every
    assistant message with usage: the prompt render must have the engine's input token count; the render up to and including the message must
    extend the prompt render; the tokens it adds, less the newline after the stop token, may differ from the engine's output count by at
    most the drift range (`drift = output + 1 - added`); and each render must be a prefix of the last one, so that one sequence carries the
    whole trajectory. A span is the model's own tokens, from the end of the prompt to the stop token; it must end in the stop token.
    """
    out: dict[str, Any] = {"ok": False, "reason": None}
    plain = clean(msgs)
    asst = [i for i, m in enumerate(msgs) if m["role"] == "assistant" and m.get("_usage")]
    if not asst:
        out["reason"] = "no assistant turn with usage"
        return out
    final = render(plain, False)
    spans: list[tuple[int, int]] = []
    drifts: list[int] = []
    bad: list[tuple[Any, ...]] = []
    prompt_bad = 0
    for i in asst:
        prompt = render(plain[:i], True)
        full = render(plain[: i + 1], False)
        usage = msgs[i]["_usage"]
        if len(prompt) != usage["input"]:
            bad.append((i, "prompt", len(prompt), usage["input"]))
            prompt_bad += 1
        added = len(full) - len(prompt)
        if full[: len(prompt)] != prompt:
            bad.append((i, "not an extension", None, None))
        drift = usage["output"] + 1 - added
        drifts.append(drift)
        if not drift_range[0] <= drift <= drift_range[1]:
            bad.append((i, "completion", added, usage["output"]))
        if final[: len(full)] != full:
            bad.append((i, "not a chain", None, None))
        end = min(len(prompt) + usage["output"] - drift, len(final))
        if final[end - 1] != stop_id:
            bad.append((i, "span end not the stop token", end, final[end - 1]))
        spans.append((len(prompt), end))
    out.update(
        {
            "ok": not bad,
            "bad": bad[:3],
            "drifts": drifts,
            "turns": len(asst),
            "prompt_exact": len(asst) - prompt_bad,
            "completion_exact": sum(d == 0 for d in drifts),
            "n_tokens": len(final),
            "n_trained_tokens": sum(b - a for a, b in spans),
        }
    )
    if bad:
        out["reason"] = sorted({str(b[1]) for b in bad})[0]
    else:
        out.update({"input_ids": final, "trained_spans": spans})
    return out


_TOKENIZER: Any = None
_STOP_ID: int = -1
_CONFIG: dict[str, Any] = {}


def _init_worker(model_dir: str, trust_remote_code: bool, config: dict[str, Any]) -> None:
    global _TOKENIZER, _STOP_ID, _CONFIG
    from transformers import AutoTokenizer

    _TOKENIZER = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=trust_remote_code)
    _STOP_ID = _TOKENIZER.convert_tokens_to_ids(END_OF_TURN)
    _CONFIG = config


def _verify_row(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "dir": row["dir"],
        "task_key": row["task_key"],
        "source": row["source"],
        "model": row.get("model"),
        "model_calls": row["model_calls"],
        "profile": _CONFIG["profile"],
    }
    try:
        msgs, tools = load_session(Path(_CONFIG["transcripts"]) / row["session"])
        dropped = drop_synthetic_tail(msgs) if _CONFIG["drop_synthetic_tail"] else 0
        kwargs = dict(_CONFIG["template_kwargs"])

        def render(messages: list[dict[str, Any]], generation_prompt: bool) -> list[int]:
            ids = _TOKENIZER.apply_chat_template(
                messages,
                tools=tools,
                add_generation_prompt=generation_prompt,
                tokenize=True,
                return_dict=False,
                **kwargs,
            )
            return list(ids)

        out.update(verify_messages(msgs, render, _STOP_ID, (_CONFIG["drift_min"], _CONFIG["drift_max"])))
        out["synthetic_tail_dropped"] = dropped
    except Exception as exc:
        out.update({"ok": False, "reason": "render error", "error": repr(exc)[:300]})
    return out


def verify(args: argparse.Namespace) -> int:
    profile = PROFILES[args.profile]
    config = {
        "transcripts": str(args.transcripts),
        "template_kwargs": profile["template_kwargs"],
        "drift_min": profile["drift_min"],
        "drift_max": profile["drift_max"],
        "drop_synthetic_tail": args.drop_synthetic_tail,
        "profile": args.profile,
    }
    rows = [json.loads(line) for line in Path(args.candidates).read_text().splitlines() if line]
    done = 0
    with (
        Pool(
            args.workers, initializer=_init_worker, initargs=(args.model_dir, args.trust_remote_code, config)
        ) as pool,
        Path(args.out).open("w") as sink,
    ):
        for result in pool.imap_unordered(_verify_row, rows, chunksize=1):
            sink.write(json.dumps(result) + "\n")
            sink.flush()
            done += 1
            if done % 20 == 0:
                print(done, "done", flush=True)
    return done


# ---------------------------------------------------------------- build


def completion_mask(length: int, spans: Sequence[Sequence[int]]) -> list[int]:
    mask = [0] * length
    for start, end in spans:
        for j in range(start, end):
            mask[j] = 1
    return mask


def select_per_task(rows: Iterable[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """At most `cap` per task, fewest model calls first, then fewest tokens, then the trial name (so the choice is reproducible);
    tasks in the order of their id."""
    by: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by[r["task_key"]].append(r)
    chosen: list[dict[str, Any]] = []
    for key in sorted(by):
        chosen += sorted(by[key], key=lambda r: (r["model_calls"], r["n_tokens"], r["dir"]))[:cap]
    return chosen


def dataset_row(r: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "dir",
        "task_key",
        "source",
        "model",
        "model_calls",
        "n_tokens",
        "n_trained_tokens",
        "input_ids",
        "trained_spans",
    )
    mask = completion_mask(len(r["input_ids"]), r["trained_spans"])
    if sum(mask) != r["n_trained_tokens"]:
        raise ValueError(f"{r['dir']}: spans overlap or leave the sequence")
    return {k: r[k] for k in keys} | {"completion_mask": mask}


def build(args: argparse.Namespace) -> dict[str, Any]:
    verified = [json.loads(line) for line in Path(args.verified).read_text().splitlines() if line]
    cand_report = json.loads(Path(args.report).read_text())
    reasons: collections.Counter[str] = collections.Counter(cand_report["reasons"])
    reasons.pop("in manifest", None)
    reasons.pop("candidates", None)
    profile = cand_report.get("profile")
    wrong = sorted({str(r.get("profile")) for r in verified if r.get("profile") != profile})
    if wrong:
        raise ValueError(f"verified rows were made with profile {wrong}, the select report says {profile!r}")
    excluded = set(cand_report.get("excluded_task_ids", []))
    if profile == "qwen4" and not (excluded or cand_report.get("allowed_list")):
        raise ValueError("the select report names no excluded tasks and no allowed list")
    for r in verified:
        if not r["ok"]:
            reasons["re-tokenisation: " + (r.get("reason") or "failed")] += 1
    ok = [r for r in verified if r["ok"]]
    too_long = sum(r["n_tokens"] > args.max_tokens for r in ok)
    ok = [r for r in ok if r["n_tokens"] <= args.max_tokens]
    too_many_calls = 0
    if args.max_model_calls is not None:  # before the cap, so a task's slots go to its shorter trajectories
        too_many_calls = sum(r["model_calls"] > args.max_model_calls for r in ok)
        ok = [r for r in ok if r["model_calls"] <= args.max_model_calls]
    sel = select_per_task(ok, args.cap)
    for reason, count in (
        ("over the token limit", too_long),
        ("over the model-call limit", too_many_calls),
        ("over the cap per task", len(ok) - len(sel)),
    ):
        if count:
            reasons[reason] += count
    leaked = sorted({r["task_key"] for r in sel} & excluded)
    if leaked:
        raise ValueError(f"the selection holds excluded tasks: {leaked}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = out_dir / "rft_data.jsonl"
    data.write_text("".join(json.dumps(dataset_row(r)) + "\n" for r in sel))
    sha1 = hashlib.sha1(data.read_bytes()).hexdigest()  # noqa: S324 - a file identity, not a secret
    per = collections.Counter(r["task_key"] for r in sel)
    scored = [r for r in verified if "turns" in r]
    turns = sum(r["turns"] for r in scored)
    summary: dict[str, Any] = {
        "cap": args.cap,
        "max_tokens": args.max_tokens,
        "max_model_calls": args.max_model_calls,
        "removed_by_max_model_calls": too_many_calls,
        "candidates": len(verified),
        "verified_ok": sum(r["ok"] for r in verified),
        "accepted_after_filters": len(ok),
        "tasks_available": len({r["task_key"] for r in ok}),
        "trajectories": len(sel),
        "tasks": len(per),
        "floor": {
            "min_trajectories": args.floor_trajectories,
            "min_tasks": args.floor_tasks,
            "passed": len(sel) >= args.floor_trajectories and len(per) >= args.floor_tasks,
        },
        "per_task_count_histogram": dict(sorted(collections.Counter(per.values()).items())),
        "rejections": {k: v for k, v in reasons.most_common() if v},
        "source_split_selected": dict(collections.Counter(r["source"] for r in sel)),
        "source_split_candidates": cand_report["candidate_sources"],
        "per_turn_exactness_all_candidates": {
            "turns": turns,
            "prompt_exact": sum(r["prompt_exact"] for r in scored),
            "prompt_exact_rate": round(sum(r["prompt_exact"] for r in scored) / max(turns, 1), 4),
            "completion_exact_drift0": sum(r["completion_exact"] for r in scored),
            "completion_exact_rate": round(sum(r["completion_exact"] for r in scored) / max(turns, 1), 4),
        },
    }
    if sel:
        summary["selected"] = {
            "turns": sum(r["turns"] for r in sel),
            "tokens": sum(r["n_tokens"] for r in sel),
            "trained_tokens": sum(r["n_trained_tokens"] for r in sel),
            "model_calls_median": statistics.median(r["model_calls"] for r in sel),
            "model_calls_mean": round(statistics.mean(r["model_calls"] for r in sel), 1),
            "model_calls_max": max(r["model_calls"] for r in sel),
            "tokens_median": statistics.median(r["n_tokens"] for r in sel),
            "share_le_30_calls": round(sum(r["model_calls"] <= 30 for r in sel) / len(sel), 3),
            "share_le_50_calls": round(sum(r["model_calls"] <= 50 for r in sel) / len(sel), 3),
        }
    if (
        args.sensitivity
    ):  # counts only: the same selection if the proxy's synthetic tail were dropped before the checks
        alt = [json.loads(line) for line in Path(args.sensitivity).read_text().splitlines() if line]
        strict_ok = {r["dir"] for r in verified if r["ok"]}
        alt_ok = [
            r
            for r in alt
            if r["ok"]
            and r["n_tokens"] <= args.max_tokens
            and (args.max_model_calls is None or r["model_calls"] <= args.max_model_calls)
        ]
        alt_sel = select_per_task(alt_ok, args.cap)
        summary["sensitivity_synthetic_tail_dropped"] = {
            "verified_ok": sum(r["ok"] for r in alt),
            "recovered_vs_strict": sum(1 for r in alt if r["ok"] and r["dir"] not in strict_ok),
            "still_failing": sum(not r["ok"] for r in alt),
            "trajectories_after_cap": len(alt_sel),
            "tasks": len({r["task_key"] for r in alt_ok}),
        }
    summary["rft_data_sha1"] = sha1
    summary["per_task_selected"] = dict(sorted(per.items()))
    (out_dir / "rft_selection.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


# ---------------------------------------------------------------- captured rollouts (no re-render)

TURNS_FORMAT = 1
BAD_FINISH = frozenset({"length", "error", "abort"})
"""A turn that stopped for one of these did not end in a complete message of the model's: never trained on."""


def turn_error(turn: Any) -> bool:
    """A model call that cannot be trained on: discarded, its logprobs rejected at ingest, or cut off / failed."""
    return bool(
        getattr(turn, "discarded", False)
        or not getattr(turn, "trainable", True)
        or getattr(turn, "finish_reason", None) in BAD_FINISH
    )


def rollout_record(
    *,
    task_id: str,
    attempt: int,
    harness: str,
    model: str,
    reward: float | None,
    flags: dict[str, Any] | None,
    turns: Sequence[Any],
    agent_roots: int,
    capture_refused: str | None = None,
) -> dict[str, Any]:
    """One rollout as a JSON-able record, from OpenEnv's `HarborTurn`s (prompt_token_ids, completion_token_ids, loss_mask, finish_reason).

    A turn's prompt normally extends the previous prompt plus completion, so it is stored as `shared` (the length of that
    prefix) and `prompt_new` (the tokens after it); a prompt that does not extend it is stored whole with `shared` 0.
    `completion_mask` is the part of the turn's loss mask over its own sampled tokens."""
    seq: list[int] = []
    out: list[dict[str, Any]] = []
    for t in turns:
        prompt = [int(x) for x in t.prompt_token_ids]
        comp = [int(x) for x in t.completion_token_ids]
        mask = list(t.loss_mask) if getattr(t, "loss_mask", None) is not None else None
        usable = bool(mask) and len(mask) == len(prompt) + len(comp)  # no mask: nothing is assumed trainable
        comp_mask = [int(m) for m in mask[len(prompt) :]] if usable and mask else [0] * len(comp)
        shared = len(seq) if seq and prompt[: len(seq)] == seq else 0
        out.append(
            {
                "shared": shared,
                "prompt_new": prompt[shared:],
                "completion_token_ids": comp,
                "completion_mask": comp_mask,
                "finish_reason": getattr(t, "finish_reason", None),
                "error": turn_error(t) or not usable,
            }
        )
        seq = prompt + comp
    return {
        "format": TURNS_FORMAT,
        "task_id": task_id,
        "attempt": attempt,
        "harness": harness,
        "model": model,
        "reward": reward,
        "flags": dict(flags or {}),
        "agent_roots": agent_roots,
        "capture_refused": capture_refused,
        "model_calls": len(out),
        "turns": out,
    }


def linearise(record: dict[str, Any]) -> tuple[list[int], list[list[int]]] | str:
    """The token ids of one rollout as a single sequence and its trained spans, or the reason it is not one thread."""
    seq: list[int] = []
    spans: list[list[int]] = []
    for i, t in enumerate(record["turns"]):
        if t["shared"] != len(seq) or (i > 0 and t["shared"] == 0):
            return "a turn's prompt does not extend the previous turn"
        if i > 0 and not t["prompt_new"]:
            return "a turn adds no prompt tokens (its span would merge with the previous one)"
        seq += t["prompt_new"]
        comp, mask = t["completion_token_ids"], t["completion_mask"]
        if len(mask) != len(comp):
            return "completion mask and tokens differ in length"
        start: int | None = None
        for j, bit in enumerate([*mask, 0]):
            if bit and start is None:
                start = j
            elif not bit and start is not None:
                spans.append([len(seq) + start, len(seq) + j])
                start = None
        seq += comp
    return seq, spans


def judge_record(record: dict[str, Any]) -> str | None:
    """Why a captured rollout is not a candidate (None: it is one)."""
    if record.get("format") != TURNS_FORMAT:
        return "unknown turns format"
    reward = record.get("reward")
    if reward is None or float(reward) < 1.0:
        return "not solved"
    if any(record["flags"].get(k) for k in ("forbidden", "suspicious", "verifier_failed")):
        return "verifier flag"
    if record.get("capture_refused"):
        return "capture refused"
    if record.get("agent_roots") != 1:
        return "not a single agent conversation root"
    if not record["turns"]:
        return "no model call"
    if any(t["error"] for t in record["turns"]):
        return "error turn"
    return None


def captured(args: argparse.Namespace) -> dict[str, Any]:
    if not (args.exclude or args.allowed):
        raise ValueError(
            "captured needs at least one --exclude (or --allowed): the held-out tasks must be named"
        )
    bad = [e for e in args.exclude if "=" not in e]
    if bad:
        raise ValueError(f"--exclude takes LABEL=FILE, got {bad[0]!r}")
    exclusions = [
        (label, read_id_file(Path(path))) for label, path in (e.split("=", 1) for e in args.exclude)
    ]
    excluded = set().union(*(ids for _, ids in exclusions)) if exclusions else set()
    allowed = read_id_file(Path(args.allowed)) if args.allowed else None
    reasons: collections.Counter[str] = collections.Counter()
    rows: list[dict[str, Any]] = []
    files = sorted(Path(args.turns).glob("*.json"))
    for path in files:
        rec = json.loads(path.read_text())
        try:
            key = key_of(rec["task_id"])
        except ValueError:
            reasons["unparsable task id"] += 1
            continue
        reason = judge_record(rec)
        if reason is None and args.harness and rec.get("harness") != args.harness:
            reason = "other harness"
        if reason is None and any(v in key for v in args.exclude_repo):
            reason = "validation repository"
        if reason is None:
            reason = next((f"{label} task" for label, ids in exclusions if key in ids), None)
        if reason is None and allowed is not None and key not in allowed:
            reason = "not in the allowed task list"
        if reason is None:
            lin = linearise(rec)
            if isinstance(lin, str):
                reason = lin
            else:
                ids, spans = lin
                rows.append(
                    {
                        "dir": path.stem,
                        "task_key": key,
                        "source": rec["harness"],
                        "model": rec["model"],
                        "model_calls": rec["model_calls"],
                        "n_tokens": len(ids),
                        "n_trained_tokens": sum(e - s for s, e in spans),
                        "input_ids": ids,
                        "trained_spans": spans,
                    }
                )
        if reason is not None:
            reasons[reason] += 1
    ok = [r for r in rows if r["n_tokens"] <= args.max_tokens]
    reasons["over the token limit"] += len(rows) - len(ok)
    if args.max_model_calls is not None:
        reasons["over the model-call limit"] += sum(r["model_calls"] > args.max_model_calls for r in ok)
        ok = [r for r in ok if r["model_calls"] <= args.max_model_calls]
    sel = select_per_task(ok, args.cap)
    reasons["over the cap per task"] += len(ok) - len(sel)
    leaked = sorted({r["task_key"] for r in sel} & excluded)
    if leaked:
        raise ValueError(f"the selection holds excluded tasks: {leaked}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = out_dir / "rft_data.jsonl"
    data.write_text("".join(json.dumps(dataset_row(r)) + "\n" for r in sel))
    per = collections.Counter(r["task_key"] for r in sel)
    # the keys `check` reads, so the same `check --report` works on this output
    report = {
        "profile": "captured",
        "excluded_task_ids": sorted(excluded),
        "allowed_list": allowed is not None,
    }
    summary: dict[str, Any] = {
        "rollouts": len(files),
        "cap": args.cap,
        "max_tokens": args.max_tokens,
        "max_model_calls": args.max_model_calls,
        "trajectories": len(sel),
        "tasks": len(per),
        "rejections": {k: v for k, v in reasons.most_common() if v},
        "per_task_selected": dict(sorted(per.items())),
        "tokens": sum(r["n_tokens"] for r in sel),
        "trained_tokens": sum(r["n_trained_tokens"] for r in sel),
        "model_calls_median": statistics.median(r["model_calls"] for r in sel) if sel else None,
        "rft_data_sha1": hashlib.sha1(data.read_bytes()).hexdigest(),  # noqa: S324 - a file identity, not a secret
    }
    (out_dir / "candidates_report.json").write_text(json.dumps(report, indent=1) + "\n")
    (out_dir / "rft_selection.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


# ---------------------------------------------------------------- check


def check_rows(
    rows: Iterable[dict[str, Any]],
    stop_id: int,
    max_tokens: int | None = None,
    excluded: Collection[str] = (),
) -> list[str]:
    """Problems in a dataset: a mask that is not 0/1 or differs from its spans, no span, a span that does not end in the stop
    token, a trained first token, a row over `max_tokens`, a task in `excluded`. It does not render anything again."""
    problems: list[str] = []
    for r in rows:
        ids, mask = r["input_ids"], r["completion_mask"]
        if r.get("task_key") in excluded:
            problems.append(f"{r['dir']}: task {r['task_key']} is excluded")
        if max_tokens is not None and len(ids) > max_tokens:
            problems.append(f"{r['dir']}: {len(ids)} tokens, over the limit {max_tokens}")
        if len(ids) != len(mask):
            problems.append(f"{r['dir']}: mask and ids differ in length")
            continue
        if any(type(m) is not int or m not in (0, 1) for m in mask):
            problems.append(f"{r['dir']}: the mask holds a value other than 0 or 1")
            continue
        if not any(mask):
            problems.append(f"{r['dir']}: no trained span")
        runs: list[tuple[int, int]] = []
        start: int | None = None
        for i, bit in enumerate([*mask, 0]):
            if bit and start is None:
                start = i
            elif not bit and start is not None:
                runs.append((start, i))
                start = None
        if [tuple(s) for s in r["trained_spans"]] != runs:
            problems.append(f"{r['dir']}: spans differ from the mask")
        problems += [
            f"{r['dir']}: span {s}-{e} does not end in the stop token"
            for s, e in runs
            if ids[e - 1] != stop_id
        ]
        if mask and mask[0]:
            problems.append(f"{r['dir']}: the first token is trained")
    return problems


def check(args: argparse.Namespace) -> list[str]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=args.trust_remote_code)
    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line]
    report = json.loads(Path(args.report).read_text())
    excluded = set(report.get("excluded_task_ids", []))
    return check_rows(rows, tok.convert_tokens_to_ids(END_OF_TURN), args.max_tokens, excluded)


# ---------------------------------------------------------------- command line


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select", help="candidates from the solved trajectories")
    s.add_argument("--transcripts", required=True, type=Path)
    s.add_argument("--out", required=True)
    s.add_argument("--report", required=True)
    s.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="LABEL=FILE",
        help="task ids that must not be used (repeatable)",
    )
    s.add_argument(
        "--exclude-repo",
        action="append",
        default=[],
        metavar="SUBSTR",
        help="repository name part that excludes a task",
    )
    s.add_argument("--allowed", help="file of the task ids that may be used; any other is rejected")
    s.add_argument(
        "--ledger",
        action="append",
        default=[],
        metavar="SOURCE=ROLLOUTS",
        help="ledger of a source (needs --ledger-tasks)",
    )
    s.add_argument(
        "--ledger-tasks", help="JSON list (or {'tasks': [...]}) of the task names in ledger index order"
    )
    s.add_argument(
        "--models",
        help="comma-separated model names to keep (the part of the agent's model name after the last /)",
    )
    s.add_argument("--profile", choices=sorted(PROFILES), default="qwen4")
    v = sub.add_parser("verify", help="exact re-tokenisation against the engine's token counts")
    v.add_argument("--model-dir", required=True)
    v.add_argument("--transcripts", required=True, type=Path)
    v.add_argument("--candidates", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--workers", type=int, default=4)
    v.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="the Qwen4 tokenizer is custom code in the model directory",
    )
    v.add_argument("--profile", choices=sorted(PROFILES), default="qwen4")
    v.add_argument(
        "--drop-synthetic-tail", action="store_true", help="sensitivity only; not part of the rule"
    )
    b = sub.add_parser("build", help="the dataset: per-task cap, fewest calls first, token limit")
    b.add_argument("--verified", required=True)
    b.add_argument("--report", required=True, help="the report of `select`")
    b.add_argument("--out-dir", required=True)
    b.add_argument("--cap", type=int, default=4)
    b.add_argument("--max-tokens", type=int, default=32768)
    b.add_argument(
        "--max-model-calls",
        type=int,
        default=None,
        help="drop trajectories with more model calls (default: no limit)",
    )
    b.add_argument("--floor-trajectories", type=int, default=100)
    b.add_argument("--floor-tasks", type=int, default=30)
    b.add_argument(
        "--sensitivity", help="a `verify --drop-synthetic-tail` output; adds counts to the summary"
    )
    k = sub.add_parser(
        "captured", help="the dataset from rollouts saved by screen_swe.py --save-turns (no re-render)"
    )
    k.add_argument("--turns", required=True, type=Path)
    k.add_argument("--out-dir", required=True)
    k.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="LABEL=FILE",
        help="task ids that must not be used (repeatable)",
    )
    k.add_argument("--exclude-repo", action="append", default=[], metavar="SUBSTR")
    k.add_argument("--allowed", help="file of the task ids that may be used; any other is rejected")
    k.add_argument("--harness", help="keep only rollouts of this harness")
    k.add_argument("--cap", type=int, default=4)
    k.add_argument("--max-tokens", type=int, default=32768)
    k.add_argument("--max-model-calls", type=int, default=None)
    c = sub.add_parser("check", help="masks and spans of a dataset")
    c.add_argument("--data", required=True)
    c.add_argument("--report", required=True, help="the report of `select` (its excluded task ids)")
    c.add_argument("--max-tokens", type=int, default=32768)
    c.add_argument("--model-dir", required=True)
    c.add_argument("--trust-remote-code", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return run(parser().parse_args(argv))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3


def run(args: argparse.Namespace) -> int:
    if args.command == "select":
        print(json.dumps(select(args), indent=1))
        return 0
    if args.command == "verify":
        verify(args)
        return 0
    if args.command == "build":
        summary = build(args)
        print(json.dumps({k: v for k, v in summary.items() if k != "per_task_selected"}, indent=1))
        if not summary["floor"]["passed"]:
            print("below the floor: the run does not start; report", file=sys.stderr)
            return 2
        return 0
    if args.command == "captured":
        print(json.dumps({k: v for k, v in captured(args).items() if k != "per_task_selected"}, indent=1))
        return 0
    problems = check(args)
    print(json.dumps({"problems": len(problems)}))
    for p in problems[:20]:
        print(p, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
