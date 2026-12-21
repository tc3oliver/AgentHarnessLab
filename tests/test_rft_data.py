"""The RFT data pipeline (scripts/rl/rft/rft_data.py): selection, exclusion, re-tokenisation, cap, masks.

CPU only, no tokenizer download: the chat template is a toy one with the properties the check relies on
(a prefix-stable render, a stop token and a newline after every message), so the logic of the rule is
tested, not a particular model's template.
"""

import hashlib
import importlib.util
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
STOP = 1  # the id of "<|im_end|>" in the toy vocabulary
START, NEWLINE = 2, 3
ROLES = {"system": 10, "user": 11, "assistant": 12, "tool": 13}


def rft() -> Any:
    spec = importlib.util.spec_from_file_location("rl_rft_data", ROOT / "scripts/rl/rft/rft_data.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MOD = rft()


def words(text: str) -> list[int]:
    return [100 + sum(ord(c) for c in w) % 400 for w in text.split()]


def toy_render(messages: list[dict[str, Any]], generation_prompt: bool) -> list[int]:
    ids: list[int] = []
    for m in messages:
        ids += [START, ROLES[m["role"]], *words(str(m.get("content", ""))), STOP, NEWLINE]
    if generation_prompt:
        ids += [START, ROLES["assistant"]]
    return ids


def session_messages(turns: list[tuple[str, int]]) -> list[dict[str, Any]]:
    """A system message, a user message and one (assistant, tool) pair per turn, with the toy engine's usage.

    `turns` is (the assistant's words, the error to add to the engine's output count)."""
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "you are an agent"},
        {"role": "user", "content": "fix the bug"},
    ]
    for text, skew in turns:
        prompt = toy_render(msgs, True)
        msgs.append(
            {
                "role": "assistant",
                "content": text,
                "_usage": {"input": len(prompt), "output": len(words(text)) + 1 + skew},
                "_stop": "stop",
            }
        )
        msgs.append({"role": "tool", "content": "ok done", "tool_call_id": "t"})
    return msgs


def verify(
    msgs: list[dict[str, Any]],
    render: Callable[..., list[int]] = toy_render,
    drift: tuple[int, int] = (-2, 2),
) -> dict[str, Any]:
    return MOD.verify_messages(msgs, render, STOP, drift)


# ---- exact re-tokenisation, the prefix property and the tolerance


def test_an_exact_trajectory_passes_and_its_spans_are_the_models_own_tokens() -> None:
    msgs = session_messages([("look at the code", 0), ("edit the file now", 0)])
    out = verify(msgs)
    assert out["ok"] and out["turns"] == 2 and out["prompt_exact"] == 2 and out["completion_exact"] == 2
    ids, spans = out["input_ids"], out["trained_spans"]
    assert ids == toy_render(MOD.clean(msgs), False)
    for (start, end), text in zip(spans, ["look at the code", "edit the file now"], strict=True):
        assert ids[start:end] == [
            *words(text),
            STOP,
        ]  # the words and the stop token; the newline after it is the template's
    assert out["n_trained_tokens"] == sum(e - s for s, e in spans)


def test_a_prompt_that_differs_from_the_engines_count_is_rejected() -> None:
    msgs = session_messages([("look at the code", 0)])
    msgs[2]["_usage"]["input"] += 1
    out = verify(msgs)
    assert not out["ok"] and out["reason"] == "prompt" and "input_ids" not in out


@pytest.mark.parametrize(("skew", "ok"), [(0, True), (2, True), (-2, True), (3, False), (-3, False)])
def test_a_completion_may_differ_from_the_engines_count_by_at_most_two_tokens(skew: int, ok: bool) -> None:
    out = verify(session_messages([("look at the code", skew)]))
    assert out["ok"] is ok
    assert out["drifts"] == [skew]  # drift = the engine's output + 1 - the tokens the template adds
    if not ok:
        assert out["reason"] == "completion"


def test_the_first_rft_arm_keeps_its_own_tolerance() -> None:
    skewed = session_messages([("look at the code", -2)])  # drift -2
    assert verify(skewed, drift=(MOD.PROFILES["qwen4"]["drift_min"], MOD.PROFILES["qwen4"]["drift_max"]))[
        "ok"
    ]
    assert not verify(skewed, drift=(MOD.PROFILES["rft1"]["drift_min"], MOD.PROFILES["rft1"]["drift_max"]))[
        "ok"
    ]
    assert MOD.PROFILES["rft1"]["template_kwargs"] == {"enable_thinking": False}
    assert MOD.PROFILES["qwen4"]["template_kwargs"] == {"reasoning_effort": "off"}


def test_renders_that_do_not_form_a_chain_are_rejected() -> None:
    msgs = session_messages([("look at the code", 0), ("edit the file now", 0), ("run the tests", 0)])
    final_length = len(toy_render(MOD.clean(msgs), False))

    def unstable(messages: list[dict[str, Any]], generation_prompt: bool) -> list[int]:
        ids = toy_render(messages, generation_prompt)
        # the final render gets one early token replaced by another: same length, other content;
        # every shorter render stays a clean extension of its prompt, so only the chain check can see it
        if not generation_prompt and len(ids) == final_length:
            ids[2] += 1
        return ids

    out = verify(msgs, unstable)
    assert not out["ok"] and out["reason"] == "not a chain"


def test_a_span_that_does_not_end_in_the_stop_token_is_rejected() -> None:
    msgs = session_messages([("look at the code", 0)])
    out = MOD.verify_messages(msgs, toy_render, stop_id=999, drift_range=(-2, 2))
    assert not out["ok"] and out["reason"] == "span end not the stop token"


def test_a_trajectory_without_an_assistant_turn_with_usage_is_rejected() -> None:
    assert verify(session_messages([]))["reason"] == "no assistant turn with usage"


def test_a_synthetic_tail_fails_the_rule_and_is_dropped_only_on_request() -> None:
    msgs = session_messages([("look at the code", 0)])
    msgs.append(
        {
            "role": "assistant",
            "content": "Step budget exhausted; stopping.",
            "_usage": {"input": 0, "output": 0},
            "_stop": "stop",
        }
    )
    assert not verify(msgs)["ok"]
    assert MOD.drop_synthetic_tail(msgs) == 1 and verify(msgs)["ok"]
    assert MOD.drop_synthetic_tail(msgs) == 0  # a real sample is never dropped


# ---- masks and spans


def test_the_mask_is_one_only_inside_the_spans_and_spans_may_not_overlap() -> None:
    assert MOD.completion_mask(8, [[2, 4], [6, 7]]) == [0, 0, 1, 1, 0, 0, 1, 0]
    row = {
        "dir": "t",
        "task_key": "a__b",
        "source": "s",
        "model": "m",
        "model_calls": 1,
        "n_tokens": 8,
        "input_ids": list(range(8)),
        "trained_spans": [[2, 5], [4, 6]],
        "n_trained_tokens": 5,
    }
    with pytest.raises(ValueError, match="overlap"):
        MOD.dataset_row(row)


def test_check_rows_finds_a_mask_that_does_not_match_its_spans_or_the_stop_token() -> None:
    good = {
        "dir": "g",
        "input_ids": [5, 6, 7, STOP, 8],
        "completion_mask": [0, 1, 1, 1, 0],
        "trained_spans": [[1, 4]],
    }
    no_stop = {
        "dir": "n",
        "input_ids": [5, 6, 7, 9, 8],
        "completion_mask": [0, 1, 1, 1, 0],
        "trained_spans": [[1, 4]],
    }
    wrong = {
        "dir": "w",
        "input_ids": [5, 6, 7, STOP, 8],
        "completion_mask": [0, 1, 1, 1, 0],
        "trained_spans": [[1, 3]],
    }
    first = {"dir": "f", "input_ids": [STOP, 8], "completion_mask": [1, 0], "trained_spans": [[0, 1]]}
    problems = MOD.check_rows([good, no_stop, wrong, first], STOP)
    assert [p.split(":")[0] for p in problems] == ["n", "w", "f"]


# ---- the per-task cap and the order


def vrow(name: str, task: str, calls: int, tokens: int) -> dict[str, Any]:
    ids = [START, ROLES["assistant"], 100, STOP, NEWLINE] + [7] * tokens
    return {
        "ok": True,
        "dir": name,
        "task_key": task,
        "source": "screen",
        "model": "m",
        "model_calls": calls,
        "n_tokens": len(ids),
        "n_trained_tokens": 2,
        "input_ids": ids,
        "trained_spans": [[2, 4]],
        "turns": 1,
        "prompt_exact": 1,
        "completion_exact": 1,
    }


def test_fewest_calls_first_then_fewest_tokens_then_name_and_at_most_the_cap_per_task() -> None:
    rows = [
        vrow("e", "t1", 30, 10),
        vrow("a", "t1", 12, 50),
        vrow("d", "t1", 12, 20),
        vrow("c", "t1", 12, 20),
        vrow("b", "t1", 40, 5),
        vrow("z", "t0", 99, 5),
    ]
    chosen = MOD.select_per_task(rows, 4)
    assert [r["dir"] for r in chosen] == [
        "z",
        "c",
        "d",
        "a",
        "e",
    ]  # tasks in id order; (12, 20) ties by name; "b" is over the cap
    assert [r["dir"] for r in MOD.select_per_task(rows, 1)] == ["z", "c"]


def build_args(tmp_path: Path, verified: Path, report: Path, **kw: Any) -> Any:
    defaults = {
        "cap": 4,
        "max_tokens": 32768,
        "floor_trajectories": 2,
        "floor_tasks": 2,
        "sensitivity": None,
        "max_model_calls": None,
    }
    return MOD.argparse.Namespace(
        verified=str(verified), report=str(report), out_dir=str(tmp_path / "out"), **(defaults | kw)
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_build_writes_the_dataset_with_masks_and_counts_every_rejection(tmp_path: Path) -> None:
    rows = [vrow(f"a{i}", "t1", 10 + i, 20) for i in range(6)] + [
        vrow("b0", "t2", 5, 20),
        vrow("long", "t3", 3, 40000),
    ]
    rows.append(
        {
            "ok": False,
            "dir": "bad",
            "task_key": "t4",
            "source": "screen",
            "reason": "completion",
            "turns": 3,
            "prompt_exact": 3,
            "completion_exact": 2,
        }
    )
    write_jsonl(tmp_path / "verified.jsonl", rows)
    (tmp_path / "report.json").write_text(
        json.dumps(
            {
                "reasons": {"in manifest": 9, "candidates": 9, "reward not 1": 4},
                "candidate_sources": {"screen": 9},
            }
        )
    )
    summary = MOD.build(build_args(tmp_path, tmp_path / "verified.jsonl", tmp_path / "report.json"))
    assert (
        summary["trajectories"] == 5 and summary["tasks"] == 2
    )  # t1 capped at 4, t2 one; t3 too long; t4 not verified
    assert summary["rejections"] == {
        "reward not 1": 4,
        "over the cap per task": 2,
        "re-tokenisation: completion": 1,
        "over the token limit": 1,
    }
    assert summary["per_task_count_histogram"] == {1: 1, 4: 1}
    assert summary["floor"]["passed"]
    data = (tmp_path / "out/rft_data.jsonl").read_bytes()
    assert summary["rft_data_sha1"] == hashlib.sha1(data).hexdigest()  # noqa: S324
    first = json.loads(data.splitlines()[0])
    assert first["task_key"] == "t1" and first["dir"] == "a0"
    assert first["completion_mask"][:5] == [0, 0, 1, 1, 0] and sum(first["completion_mask"]) == 2
    assert list(first)[-1] == "completion_mask"


def test_build_reports_a_run_below_the_floor(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "verified.jsonl", [vrow("a", "t1", 3, 20)])
    (tmp_path / "report.json").write_text(json.dumps({"reasons": {}, "candidate_sources": {}}))
    summary = MOD.build(
        build_args(
            tmp_path,
            tmp_path / "verified.jsonl",
            tmp_path / "report.json",
            floor_trajectories=100,
            floor_tasks=30,
        )
    )
    assert not summary["floor"]["passed"]
    code = MOD.main(
        [
            "build",
            "--verified",
            str(tmp_path / "verified.jsonl"),
            "--report",
            str(tmp_path / "report.json"),
            "--out-dir",
            str(tmp_path / "o2"),
        ]
    )
    assert code == 2


def test_the_sensitivity_counts_use_the_same_cap_and_leave_the_dataset_alone(tmp_path: Path) -> None:
    strict = [
        vrow("a", "t1", 3, 20),
        {"ok": False, "dir": "b", "task_key": "t2", "source": "screen", "reason": "prompt"},
    ]
    alt = [vrow("a", "t1", 3, 20), vrow("b", "t2", 4, 20)]
    write_jsonl(tmp_path / "verified.jsonl", strict)
    write_jsonl(tmp_path / "alt.jsonl", alt)
    (tmp_path / "report.json").write_text(json.dumps({"reasons": {}, "candidate_sources": {}}))
    summary = MOD.build(
        build_args(
            tmp_path,
            tmp_path / "verified.jsonl",
            tmp_path / "report.json",
            sensitivity=str(tmp_path / "alt.jsonl"),
        )
    )
    assert summary["trajectories"] == 1
    assert summary["sensitivity_synthetic_tail_dropped"] == {
        "verified_ok": 2,
        "recovered_vs_strict": 1,
        "still_failing": 0,
        "trajectories_after_cap": 2,
        "tasks": 2,
    }


# ---- selection from trial directories


def pi_session(path: Path, *, error: bool = False) -> None:
    system = {
        "role": "system",
        "content": "",
        "sections": {"preamble": "you are an agent", "rules": ""},
        "toolsAdded": [{"name": "bash", "description": "run", "parameters": {"type": "object"}}],
    }
    usage = {"input": 5, "output": 3}
    assistant = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "look"},
            {"type": "toolCall", "id": "c1", "name": "bash", "arguments": {"command": "ls"}},
        ],
        "usage": usage,
        "stopReason": "error" if error else "toolUse",
    }
    tool = {
        "role": "toolResult",
        "toolCallId": "c1",
        "toolName": "bash",
        "content": [{"type": "text", "text": "a.py"}],
    }
    user = {"role": "user", "content": [{"type": "text", "text": "fix it"}]}
    lines = [{"type": "session"}] + [
        {"type": "message", "message": m} for m in (system, user, assistant, tool)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))


def make_trial(
    root: Path,
    name: str,
    task: str,
    *,
    source: str = "screen stage 1",
    calls: int = 10,
    finished: str = "2026-12-16T10:00:00Z",
    **kw: Any,
) -> dict[str, str]:
    d = root / name
    reward = kw.get("reward", 1)
    result: dict[str, Any] = {
        "verifier_result": {
            "rewards": {"reward": reward, "forbidden": kw.get("forbidden", 0), "suspicious": 0}
        },
        "reward_valid": kw.get("valid", True),
        "exception_info": kw.get("exception"),
        "started_at": "2026-12-16T09:58:00Z",
        "finished_at": finished,
    }
    d.mkdir(parents=True)
    (d / "result.json").write_text(json.dumps(result))
    step = {"source": "agent", "extra": {"pi_event_type": "compaction"} if kw.get("compaction") else {}}
    (d / "agent").mkdir()
    (d / "agent/trajectory.json").write_text(
        json.dumps({"agent": {"model_name": kw.get("model", "intercept/policy-v1")}, "steps": [step]})
    )
    (d / "agent/pi.txt").write_text("")
    if not kw.get("no_session"):
        pi_session(d / "agent/pi/sessions/s.jsonl", error=kw.get("error", False))
    return {
        "trial": name,
        "task": task,
        "source": source,
        "model_calls": str(calls),
        "prompt_tokens": "1",
        "completion_tokens": "1",
        "trajectory_sha256": "x",
    }


def write_manifest(root: Path, rows: list[dict[str, str]]) -> None:
    head = [
        "trial",
        "task",
        "source",
        "model_calls",
        "prompt_tokens",
        "completion_tokens",
        "trajectory_sha256",
    ]
    (root / "manifest.tsv").write_text(
        "\t".join(head) + "\n" + "".join("\t".join(r[h] for h in head) + "\n" for r in rows)
    )


def select_args(root: Path, tmp_path: Path, **kw: Any) -> Any:
    base = {
        "transcripts": root,
        "out": str(tmp_path / "cand.jsonl"),
        "report": str(tmp_path / "rep.json"),
        "exclude": [],
        "exclude_repo": [],
        "allowed": None,
        "ledger": [],
        "ledger_tasks": None,
        "models": None,
        "profile": "qwen4",
    }
    args = base | kw
    if args["profile"] == "qwen4" and not (args["exclude"] or args["allowed"]):
        (tmp_path / "unrelated.txt").write_text("nobody__nothing-0\n")  # qwen4 must name something held out
        args["exclude"] = [f"unrelated={tmp_path / 'unrelated.txt'}"]
    return MOD.argparse.Namespace(**args)


def test_load_session_gives_the_chat_the_tools_and_the_engines_usage(tmp_path: Path) -> None:
    pi_session(tmp_path / "s.jsonl")
    msgs, tools = MOD.load_session(tmp_path / "s.jsonl")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool"]
    assert msgs[0]["content"] == "you are an agent"
    assert tools == [
        {
            "type": "function",
            "function": {"name": "bash", "description": "run", "parameters": {"type": "object"}},
        }
    ]
    assert msgs[2]["tool_calls"][0]["function"] == {"name": "bash", "arguments": {"command": "ls"}}
    assert msgs[2]["_usage"] == {"input": 5, "output": 3}
    assert all(not k.startswith("_") for m in MOD.clean(msgs) for k in m)


def test_every_filter_names_its_reason(tmp_path: Path) -> None:
    root = tmp_path / "t"
    root.mkdir()
    rows = [
        make_trial(root, "ok-1", "swe-train/swe-gym__o__good-1"),
        make_trial(root, "fail", "swe-train/swe-gym__o__good-2", reward=0),
        make_trial(root, "flag", "swe-train/swe-gym__o__good-3", forbidden=1),
        make_trial(root, "invalid", "swe-train/swe-gym__o__good-4", valid=False),
        make_trial(root, "exc", "swe-train/swe-gym__o__good-5", exception={"exception_type": "RuntimeError"}),
        make_trial(
            root,
            "timeout-ok",
            "swe-train/swe-gym__o__good-6",
            exception={"exception_type": "AgentTimeoutError"},
        ),
        make_trial(root, "err", "swe-train/swe-gym__o__good-7", error=True),
        make_trial(root, "compact", "swe-train/swe-gym__o__good-8", compaction=True),
        make_trial(root, "nosess", "swe-train/swe-gym__o__good-9", no_session=True),
    ]
    write_manifest(root, rows)
    report = MOD.select(select_args(root, tmp_path))
    assert report["reasons"] == {
        "in manifest": 9,
        "reward not 1": 1,
        "flagged or invalid reward": 2,
        "agent exception": 1,
        "no session log": 1,
        "model call ended in an error": 1,
        "compaction step": 1,
        "candidates": 2,
    }
    kept = [json.loads(line) for line in (tmp_path / "cand.jsonl").read_text().splitlines()]
    assert (
        [c["dir"] for c in kept] == ["ok-1", "timeout-ok"]
        and kept[1]["timeout_after_pass"]
        and not kept[0]["timeout_after_pass"]
    )
    assert (
        kept[0]["session"] == "ok-1/agent/pi/sessions/s.jsonl"
    )  # relative to the transcripts directory: no host path in the candidates
    # the first RFT arm does not apply the filters added for Qwen4
    report = MOD.select(select_args(root, tmp_path, profile="rft1"))
    assert report["reasons"]["candidates"] == 4


def test_a_task_of_an_exclusion_list_is_never_used_and_the_overlap_is_reported(tmp_path: Path) -> None:
    root = tmp_path / "t"
    root.mkdir()
    rows = [
        make_trial(root, "a", "swe-train/swe-smith-py__own__proj.abc123.func_x__q1"),
        make_trial(root, "b", "swe-train/swe-gym__own__train-1"),
        make_trial(root, "c", "swe-train/swe-gym__dask__dask-10064"),
        make_trial(root, "d", "swe-train/swe-gym__own__devtask-2"),
    ]
    write_manifest(root, rows)
    (tmp_path / "eval.txt").write_text("# the evaluation sets\nown__proj-abc123-func_x__q1\n\n")
    (tmp_path / "dev.txt").write_text("OWN__DEVTASK-2\n")
    args = select_args(
        root,
        tmp_path,
        exclude=[f"final-evaluation={tmp_path / 'eval.txt'}", f"dev={tmp_path / 'dev.txt'}"],
        exclude_repo=["dask__dask"],
    )
    report = MOD.select(args)
    assert report["reasons"] == {
        "in manifest": 4,
        "candidates": 1,
        "final-evaluation task": 1,
        "validation repository": 1,
        "dev task": 1,
    }
    assert report["manifest_in_exclusion_lists"] == ["own__devtask-2", "own__proj-abc123-func_x__q1"]
    assert [json.loads(line)["dir"] for line in (tmp_path / "cand.jsonl").read_text().splitlines()] == ["b"]


def test_task_ids_compare_the_same_in_every_spelling() -> None:
    assert (
        MOD.key_of("swe-train/swe-smith-py__a__b.c.d")
        == MOD.key_of("a__b.c.d")
        == MOD.key_of("a__b-c-d")
        == "a__b-c-d"
    )
    assert (
        MOD.key_of("0004__iterative__dvc-8381")
        == MOD.key_of("swe-train/swe-gym__iterative__dvc-8381")
        == "iterative__dvc-8381"
    )


def test_only_allowed_tasks_and_models_are_kept(tmp_path: Path) -> None:
    root = tmp_path / "t"
    root.mkdir()
    rows = [
        make_trial(root, "a", "swe-train/swe-gym__o__in-list"),
        make_trial(root, "b", "swe-train/swe-gym__o__elsewhere"),
        make_trial(root, "c", "swe-train/swe-gym__o__in-list", model="intercept/other"),
    ]
    write_manifest(root, rows)
    (tmp_path / "allowed.txt").write_text("o__in-list\n")
    report = MOD.select(
        select_args(root, tmp_path, allowed=str(tmp_path / "allowed.txt"), models="policy-v1")
    )
    assert report["reasons"] == {
        "in manifest": 3,
        "candidates": 1,
        "not in the allowed task list": 1,
        "other model": 1,
    }


def test_a_trial_is_matched_to_its_ledger_row_by_task_and_finish_time(tmp_path: Path) -> None:
    root = tmp_path / "t"
    root.mkdir()
    rows = [
        make_trial(
            root, "graded", "swe-train/swe-gym__o__x-1", source="attempt 1", finished="2026-12-16T10:00:00Z"
        ),
        make_trial(
            root, "stale", "swe-train/swe-gym__o__x-1", source="attempt 1", finished="2026-12-16T10:05:00Z"
        ),
        make_trial(
            root, "closed", "swe-train/swe-gym__o__x-2", source="attempt 1", finished="2026-12-16T10:10:00Z"
        ),
        make_trial(
            root, "norow", "swe-train/swe-gym__o__x-2", source="attempt 1", finished="2026-12-16T11:00:00Z"
        ),
        make_trial(
            root,
            "screen",
            "swe-train/swe-gym__o__x-2",
            source="screen stage 1",
            finished="2026-12-16T11:00:00Z",
        ),
    ]
    write_manifest(root, rows)
    t0 = 1797415200.0  # 2026-12-16T10:00:00Z
    ledger = [
        {"time": t0 + 0.7, "status": "graded", "task_index": 0},
        {"time": t0 + 300.7, "status": "stale_adapter", "task_index": 0},
        {"time": t0 + 600.7, "status": "closed", "task_index": 1},
        {
            "time": t0 + 0.7,
            "status": "graded",
            "task_index": 1,
        },  # another task, same time: not this trial's row
    ]
    write_jsonl(tmp_path / "rollouts.jsonl", ledger)
    (tmp_path / "index.json").write_text(json.dumps({"tasks": ["0000__o__x-1", "0001__o__x-2"]}))
    args = select_args(
        root,
        tmp_path,
        ledger=[f"attempt 1={tmp_path / 'rollouts.jsonl'}"],
        ledger_tasks=str(tmp_path / "index.json"),
    )
    report = MOD.select(args)
    assert report["reasons"] == {
        "in manifest": 5,
        "candidates": 2,
        "ledger row stale_adapter": 1,
        "ledger row closed": 1,
        "no ledger row matched": 1,
    }
    assert [json.loads(line)["dir"] for line in (tmp_path / "cand.jsonl").read_text().splitlines()] == [
        "graded",
        "screen",
    ]


def test_key_of_rejects_an_id_without_owner_and_repo_and_keeps_them_behind_an_org_prefix() -> None:
    with pytest.raises(ValueError, match="owner__repo"):
        MOD.key_of("justaname")
    with pytest.raises(ValueError, match="owner__repo"):
        MOD.key_of("swe-train/swe-gym-noseparator")
    assert MOD.key_of("org/own__repo.x") == "own__repo-x"
    assert MOD.key_of("org/swe-gym__own__repo-1") == "own__repo-1"


def test_the_qwen4_profile_needs_an_exclusion_and_a_ledger_needs_its_task_index(tmp_path: Path) -> None:
    root = tmp_path / "t"
    root.mkdir()
    write_manifest(root, [make_trial(root, "a", "swe-train/swe-gym__o__x-1")])
    no_exclusion = select_args(root, tmp_path, profile="rft1")
    no_exclusion.profile = "qwen4"
    with pytest.raises(ValueError, match="--exclude"):
        MOD.select(no_exclusion)
    assert MOD.main(["select", "--transcripts", str(root), "--out", "o", "--report", "r"]) == 3
    MOD.select(select_args(root, tmp_path, profile="rft1"))  # the first arm had no exclusion list of its own
    with pytest.raises(ValueError, match="--ledger-tasks"):
        MOD.select(select_args(root, tmp_path, profile="rft1", ledger=["x=y"]))


def test_build_stops_on_an_excluded_task_and_on_a_profile_mismatch(tmp_path: Path) -> None:
    rows = [vrow("a", "t1", 3, 20) | {"profile": "qwen4"}, vrow("b", "t2", 3, 20) | {"profile": "qwen4"}]
    write_jsonl(tmp_path / "verified.jsonl", rows)
    report = {"reasons": {}, "candidate_sources": {}, "profile": "qwen4", "excluded_task_ids": ["t9"]}
    (tmp_path / "report.json").write_text(json.dumps(report))
    assert (
        MOD.build(build_args(tmp_path, tmp_path / "verified.jsonl", tmp_path / "report.json"))["trajectories"]
        == 2
    )
    (tmp_path / "report.json").write_text(json.dumps(report | {"excluded_task_ids": ["t2"]}))
    with pytest.raises(ValueError, match="excluded tasks"):
        MOD.build(build_args(tmp_path, tmp_path / "verified.jsonl", tmp_path / "report.json"))
    (tmp_path / "report.json").write_text(json.dumps(report | {"profile": "rft1"}))
    with pytest.raises(ValueError, match="profile"):
        MOD.build(build_args(tmp_path, tmp_path / "verified.jsonl", tmp_path / "report.json"))
    (tmp_path / "report.json").write_text(json.dumps(report | {"excluded_task_ids": []}))
    with pytest.raises(ValueError, match="no excluded tasks"):
        MOD.build(build_args(tmp_path, tmp_path / "verified.jsonl", tmp_path / "report.json"))


def test_check_rows_rejects_other_mask_values_no_span_long_rows_and_excluded_tasks() -> None:
    def row(name: str, mask: list[Any], task: str = "t1", ids: list[int] | None = None) -> dict[str, Any]:
        ids = ids or [5, 6, 7, STOP, 8]
        runs = [[1, 4]] if mask[:5] == [0, 1, 1, 1, 0] else []
        return {
            "dir": name,
            "task_key": task,
            "input_ids": ids,
            "completion_mask": mask,
            "trained_spans": runs,
        }

    rows = [
        row("ok", [0, 1, 1, 1, 0]),
        row("two", [0, 2, 1, 1, 0]),
        row("bool", [0, True, 1, 1, 0]),
        row("none", [0, 0, 0, 0, 0]),
        row("long", [0, 1, 1, 1, 0, 0], ids=[5, 6, 7, STOP, 8, 9]),
        row("leak", [0, 1, 1, 1, 0], task="t9"),
    ]
    problems = MOD.check_rows(rows, STOP, max_tokens=5, excluded={"t9"})
    assert sorted(p.split(":")[0] for p in problems) == ["bool", "leak", "long", "none", "two"]


def test_build_leaves_out_a_rejection_count_of_zero(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "verified.jsonl", [vrow("a", "t1", 3, 20), vrow("b", "t2", 3, 20)])
    (tmp_path / "report.json").write_text(json.dumps({"reasons": {}, "candidate_sources": {}}))
    summary = MOD.build(build_args(tmp_path, tmp_path / "verified.jsonl", tmp_path / "report.json"))
    assert summary["rejections"] == {}


def test_max_model_calls_drops_long_trajectories_before_the_cap_and_is_recorded(tmp_path: Path) -> None:
    rows = [vrow(f"a{i}", "t1", c, 20) for i, c in enumerate([5, 10, 20, 31, 40, 50])] + [
        vrow("b", "t2", 45, 20)
    ]
    write_jsonl(tmp_path / "verified.jsonl", rows)
    (tmp_path / "report.json").write_text(json.dumps({"reasons": {}, "candidate_sources": {}}))
    args = build_args(
        tmp_path, tmp_path / "verified.jsonl", tmp_path / "report.json", cap=3, max_model_calls=30
    )
    summary = MOD.build(args)
    chosen = [json.loads(line)["dir"] for line in (tmp_path / "out/rft_data.jsonl").read_text().splitlines()]
    assert chosen == [
        "a0",
        "a1",
        "a2",
    ]  # t1 has 3 rows within 30 calls; t2's only row is dropped, so the task is gone
    assert summary["max_model_calls"] == 30 and summary["removed_by_max_model_calls"] == 4
    assert summary["rejections"] == {"over the model-call limit": 4}  # nothing is left for the cap to remove
    saved = json.loads((tmp_path / "out/rft_selection.json").read_text())
    assert saved["max_model_calls"] == 30 and saved["removed_by_max_model_calls"] == 4


def test_without_max_model_calls_nothing_is_dropped_for_calls(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "verified.jsonl", [vrow("a", "t1", 500, 20), vrow("b", "t2", 3, 20)])
    (tmp_path / "report.json").write_text(json.dumps({"reasons": {}, "candidate_sources": {}}))
    summary = MOD.build(build_args(tmp_path, tmp_path / "verified.jsonl", tmp_path / "report.json"))
    assert summary["trajectories"] == 2 and summary["max_model_calls"] is None
    assert (
        summary["removed_by_max_model_calls"] == 0
        and "over the model-call limit" not in summary["rejections"]
    )
    assert (
        MOD.parser()
        .parse_args(["build", "--verified", "v", "--report", "r", "--out-dir", "o"])
        .max_model_calls
        is None
    )
