"""`rft_data.py captured`: the RFT dataset from saved rollout token ids (CPU only, no tokenizer)."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
STOP = 1


def load() -> Any:
    spec = importlib.util.spec_from_file_location("rl_rft_data_cap", ROOT / "scripts/rl/rft/rft_data.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MOD = load()


def turn(prompt: list[int], comp: list[int], **kw: Any) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_token_ids=prompt,
        completion_token_ids=comp,
        loss_mask=[0] * len(prompt) + [1] * len(comp),
        finish_reason="stop",
        discarded=False,
        trainable=True,
        **kw,
    )


def thread(n: int, base: int = 100) -> list[SimpleNamespace]:
    """n model calls; each prompt is the previous prompt, completion and a 2-token tool result."""
    prompt = [base, base + 1, base + 2]
    turns = []
    for i in range(n):
        comp = [500 + i, 501 + i, STOP]
        turns.append(turn(list(prompt), comp))
        prompt = prompt + comp + [900 + i, 3]
    return turns


def record(task: str = "a__b-1", attempt: int = 1, turns: Any = None, **kw: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "task_id": task,
        "attempt": attempt,
        "harness": "opencode-v2",
        "model": "qwen4",
        "reward": 1.0,
        "flags": {"forbidden": 0.0},
        "turns": thread(3) if turns is None else turns,
        "agent_roots": 1,
    }
    return MOD.rollout_record(**(fields | kw))


def write(directory: Path, rec: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{rec['task_id']}.a{rec['attempt']}.json").write_text(json.dumps(rec))


def args(tmp_path: Path, **kw: Any) -> Any:
    excl = tmp_path / "excl.txt"
    excl.write_text("held__out-9\n")
    base: dict[str, Any] = {
        "turns": tmp_path / "turns",
        "out_dir": str(tmp_path / "out"),
        "exclude": [f"A={excl}"],
        "exclude_repo": [],
        "allowed": None,
        "harness": None,
        "cap": 4,
        "max_tokens": 32768,
        "max_model_calls": None,
    }
    return SimpleNamespace(**(base | kw))


def test_roundtrip_is_one_sequence_with_spans_on_own_tokens() -> None:
    rec = record()
    ids, spans = MOD.linearise(rec)
    last = thread(3)[-1]
    assert ids == last.prompt_token_ids + last.completion_token_ids
    assert len(spans) == 3
    assert all(ids[e - 1] == STOP for _, e in spans)
    assert sum(e - s for s, e in spans) == 9
    assert rec["turns"][1]["shared"] == 6 and rec["turns"][1]["prompt_new"] == [
        900,
        3,
    ]  # delta, not the whole prompt


def test_prompt_that_does_not_extend_is_refused() -> None:
    turns = thread(2)
    turns[1].prompt_token_ids = [7, 7, 7]
    turns[1].loss_mask = [0, 0, 0, 1, 1, 1]
    assert isinstance(MOD.linearise(record(turns=turns)), str)


@pytest.mark.parametrize(
    ("kw", "reason"),
    [
        ({"reward": 0.0}, "not solved"),
        ({"reward": None}, "not solved"),
        ({"flags": {"suspicious": 1.0}}, "verifier flag"),
        ({"agent_roots": 2}, "not a single agent conversation root"),
        ({"capture_refused": "[FATAL multi_root_agent_capture]"}, "capture refused"),
        ({"turns": []}, "no model call"),
    ],
)
def test_judge(kw: dict[str, Any], reason: str) -> None:
    assert MOD.judge_record(record(**kw)) == reason


def test_error_turn_is_rejected() -> None:
    turns = thread(3)
    turns[1].finish_reason = "length"
    assert MOD.judge_record(record(turns=turns)) == "error turn"
    turns = thread(3)
    turns[2].trainable = False
    assert MOD.judge_record(record(turns=turns)) == "error turn"
    assert MOD.judge_record(record()) is None


def test_captured_applies_cap_fewest_calls_and_exclusion(tmp_path: Path) -> None:
    d = tmp_path / "turns"
    for a, n in enumerate([5, 2, 4, 3, 6], start=1):  # five solved attempts on one task
        write(d, record(attempt=a, turns=thread(n)))
    write(d, record(task="held__out-9", turns=thread(2)))
    write(d, record(task="c__d-2", reward=0.0))
    summary = MOD.captured(args(tmp_path))
    rows = [json.loads(line) for line in (tmp_path / "out/rft_data.jsonl").read_text().splitlines()]
    assert summary["tasks"] == 1 and len(rows) == 4
    assert sorted(r["model_calls"] for r in rows) == [2, 3, 4, 5]  # the 6-call one lost its slot
    assert {r["task_key"] for r in rows} == {"a__b-1"}
    assert all(r["source"] == "opencode-v2" for r in rows)
    assert summary["rejections"]["A task"] == 1 and summary["rejections"]["not solved"] == 1
    assert summary["rejections"]["over the cap per task"] == 1
    assert MOD.check_rows(rows, STOP, 32768, {"held__out-9"}) == []


def test_token_limit_and_required_exclusion(tmp_path: Path) -> None:
    write(tmp_path / "turns", record(turns=thread(3)))
    assert MOD.captured(args(tmp_path, max_tokens=10))["trajectories"] == 0
    with pytest.raises(ValueError, match="held-out"):
        MOD.captured(args(tmp_path, exclude=[], allowed=None))


def test_allowed_list_and_cli(tmp_path: Path) -> None:
    write(tmp_path / "turns", record(task="a__b-1"))
    write(tmp_path / "turns", record(task="c__d-2"))
    allowed = tmp_path / "allowed.txt"
    allowed.write_text("c__d-2\n")
    rc = MOD.main(
        [
            "captured",
            "--turns",
            str(tmp_path / "turns"),
            "--out-dir",
            str(tmp_path / "o"),
            "--allowed",
            str(allowed),
        ]
    )
    assert rc == 0
    rows = [json.loads(line) for line in (tmp_path / "o/rft_data.jsonl").read_text().splitlines()]
    assert [r["task_key"] for r in rows] == ["c__d-2"]
    assert json.loads((tmp_path / "o/candidates_report.json").read_text())["allowed_list"] is True


def test_missing_or_short_loss_mask_marks_the_turn_error_and_trains_nothing() -> None:
    for mask in (None, [0, 0]):
        turns = thread(3)
        turns[1].loss_mask = mask
        rec = record(turns=turns)
        assert rec["turns"][1]["error"] is True
        assert rec["turns"][1]["completion_mask"] == [0, 0, 0]
        assert MOD.judge_record(rec) == "error turn"


def test_turn_without_new_prompt_tokens_is_refused() -> None:
    turns = thread(2)
    turns[1].prompt_token_ids = turns[0].prompt_token_ids + turns[0].completion_token_ids
    turns[1].loss_mask = [0] * len(turns[1].prompt_token_ids) + [1] * 3
    assert "adds no prompt tokens" in MOD.linearise(record(turns=turns))


def test_bad_exclude_and_unparsable_task_id(tmp_path: Path) -> None:
    write(tmp_path / "turns", record(task="noowner"))
    with pytest.raises(ValueError, match="LABEL=FILE"):
        MOD.captured(args(tmp_path, exclude=["nofile"]))
    assert MOD.captured(args(tmp_path))["rejections"] == {"unparsable task id": 1}


def screen_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """scripts/rl/screen_swe.py with the sandbox client stubbed (it needs the trainer image's harbor_env)."""
    import sys
    import types

    pkg = types.ModuleType("harbor_env")
    sub = types.ModuleType("harbor_env.harness")
    sub.HarborSessionFactory = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "harbor_env", pkg)
    monkeypatch.setitem(sys.modules, "harbor_env.harness", sub)
    monkeypatch.setenv("ROLLOUT_LLM_URL", "http://x")
    spec = importlib.util.spec_from_file_location("rl_screen_swe", ROOT / "scripts/rl/screen_swe.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_save_turns_failure_is_logged_not_raised(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    screen = screen_module(monkeypatch)
    blocker = tmp_path / "file"
    blocker.write_text("x")  # a file where the directory should be
    screen.try_save_turns(
        str(blocker / "sub"), "a__b-1", 1, "opencode-v2", 1.0, {}, SimpleNamespace(turns=[])
    )
    assert "--save-turns failed for a__b-1" in capsys.readouterr().err


def test_save_turns_keeps_agent_turns_and_drops_discarded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    screen = screen_module(monkeypatch)
    turns = thread(3)
    for t in turns:
        t.role, t.discarded = "agent", False
    turns[1].discarded = True  # a retry
    aux = thread(1, base=300)[0]
    aux.role, aux.discarded = "auxiliary", False
    result = SimpleNamespace(
        turns=[turns[0], aux, turns[1], turns[2]], conversations=[SimpleNamespace(role="agent")]
    )
    screen.save_turns(str(tmp_path), "a__b-1", 1, "opencode-v2", 1.0, {}, result)
    rec = json.loads((tmp_path / "a__b-1.a1.json").read_text())
    assert rec["model_calls"] == 2 and rec["agent_roots"] == 1
    assert not any(t["error"] for t in rec["turns"])


def test_screen_sampling_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    screen = screen_module(monkeypatch)
    assert screen.screen_sampling({}) == {"temperature": 1.0, "top_p": 1.0, "top_k": -1}
    assert screen.screen_sampling({"SCREEN_TEMPERATURE": "0.8", "SCREEN_TOP_K": "20"}) == {
        "temperature": 0.8,
        "top_p": 1.0,
        "top_k": 20,
    }
