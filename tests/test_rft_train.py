"""RFT trainer (scripts/rl/rft): the pure parts and the launch script, CPU only; the GPU run is not tested."""

import argparse
import hashlib
import importlib.util
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
RFT = ROOT / "scripts/rl/rft"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("rl_train_rft", RFT / "train_rft.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rft = load()


def test_completion_mask_marks_only_the_models_own_tokens() -> None:
    assert rft.completion_mask(8, [[2, 4], [6, 8]]) == [0, 0, 1, 1, 0, 0, 1, 1]
    assert rft.completion_mask(4, [[3, 9]]) == [0, 0, 0, 1]  # a span past the end is cut
    assert rft.completion_mask(3, []) == [0, 0, 0]
    row = {"input_ids": list(range(10)), "trained_spans": [[4, 6]], "n_tokens": 10}
    assert rft.make_example(row) == {
        "input_ids": list(range(10)),
        "completion_mask": [0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
    }
    window = rft.make_example(row, 5)  # a window starting 40 tokens before the first span, clipped at 0
    assert window["input_ids"] == [0, 1, 2, 3, 4] and window["completion_mask"] == [0, 0, 0, 0, 1]


def test_the_collator_keeps_every_masked_token_but_the_first() -> None:
    assert (
        rft.expected_labels([1, 1, 0, 1]) == 2
    )  # the first token has nothing before it to be predicted from
    assert rft.expected_labels([0, 0, 1, 1]) == 2
    assert rft.expected_labels([]) == 0


def test_rows_over_the_token_cap_are_dropped_and_the_n_longest_kept() -> None:
    rows = [{"n_tokens": n, "id": n} for n in (10, 30, 20, 50)]
    assert [r["id"] for r in rft.select_rows(rows, 40)] == [10, 30, 20]
    assert [r["id"] for r in rft.select_rows(rows, 40, 2)] == [30, 20]
    assert rft.select_rows(rows, 5) == []


def test_a_one_step_smoke_does_not_warm_up_but_a_full_run_does() -> None:
    assert rft.effective_warmup(3, 1, True) == 0
    assert rft.effective_warmup(3, 3, True) == 0
    assert rft.effective_warmup(3, 4, True) == 3
    assert rft.effective_warmup(3, -1, True) == 3  # no step cap: a full run, even with the checks
    assert rft.effective_warmup(3, 1, False) == 3


def test_stop_rules_non_finite_loss_or_grad_norm() -> None:
    rules = rft.StopRules()
    assert rules.on_log(1, 0.3, 0.1) is None
    assert "non-finite" in rules.on_log(2, float("nan"), 0.1)
    assert "non-finite" in rules.on_log(3, 0.3, float("inf"))
    assert rules.on_log(4, None, None) is None  # a log line without loss or grad norm says nothing


def test_stop_rules_grad_norm_needs_consecutive_steps() -> None:
    rules = rft.StopRules(limit=50.0, steps=3)
    assert [rules.on_log(i, 0.1, 51.0) for i in (1, 2)] == [None, None]
    assert rules.on_log(3, 0.1, 49.0) is None  # a step under the limit resets the count
    assert [rules.on_log(i, 0.1, 51.0) for i in (4, 5)] == [None, None]
    assert "grad norm above 50" in rules.on_log(6, 0.1, 60.0)
    assert rft.StopRules(limit=50.0, steps=3).on_log(1, 0.1, 50.0) is None  # the limit itself is allowed


def test_stop_rules_wall_limit() -> None:
    rules = rft.StopRules(wall_s=100)
    assert rules.on_step_end(100) is None
    assert "wall limit 100 s" in rules.on_step_end(100.5)


def test_step0_nll_from_micro_batches() -> None:
    per_micro = [
        {"loss": 1.0, "n_tokens": 10, "num_items_in_batch": None},
        {"loss": 3.0, "n_tokens": 30, "num_items_in_batch": None},
    ]
    assert rft.step0_nll(per_micro) == pytest.approx(2.5)  # token weighted
    normalised = [
        {"loss": 0.25, "n_tokens": 10, "num_items_in_batch": 40.0},
        {"loss": 0.75, "n_tokens": 30, "num_items_in_batch": 40.0},
    ]
    assert rft.step0_nll(normalised) == pytest.approx(1.0)  # already divided by the whole batch: they add up
    assert rft.step0_nll([{"loss": 0.0, "n_tokens": 0, "num_items_in_batch": None}]) == 0.0


def test_device_report_accepts_a_model_wholly_on_the_gpu() -> None:
    summary, problems = rft.device_report(None, [("cuda:0", 2**30), ("cuda:0", 2**30)])
    assert problems == [] and summary["parameter_gb_by_device"] == {"cuda:0": 2.0}
    summary, problems = rft.device_report(
        {"model.embed": 0, "model.layers": "cuda:0", "lm_head": 0}, [("cuda:0", 1)]
    )
    assert problems == [] and summary["hf_device_map_entries"] == {
        "0": 2,
        "cuda:0": 1,
    }  # accelerate may name a GPU by its index


def test_device_report_refuses_any_offload() -> None:
    _, problems = rft.device_report({"model.embed": "cpu", "model.layers": 0}, [("cuda:0", 1)])
    assert len(problems) == 1 and "off the GPU" in problems[0] and "model.embed" in problems[0]
    _, problems = rft.device_report({"model.layers": "disk"}, [])
    assert "disk" in problems[0]
    _, problems = rft.device_report(None, [("cuda:0", 2**30), ("cpu", 4 * 2**30)])
    assert problems == ["parameters not on the GPU (GB by device): {'cpu': 4.0}"]
    _, problems = rft.device_report({"a": "meta"}, [("meta", 1)])
    assert len(problems) == 2  # the meta device holds no weights either


def test_device_report_on_real_parameters() -> None:
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(4, 4)  # on the CPU in this test: must be refused
    params = [(str(p.device), p.numel() * p.element_size()) for p in model.parameters()]
    _, problems = rft.device_report(None, params)
    assert problems and "not on the GPU" in problems[0]


def args(**over: object) -> argparse.Namespace:
    base = rft.parser().parse_args([])
    for key, value in over.items():
        setattr(base, key, value)
    return base


def test_run_record_holds_config_and_the_sha1_of_every_input(tmp_path: Path) -> None:
    data = tmp_path / "rft_data.jsonl"
    data.write_text('{"n_tokens": 1}\n')
    script = tmp_path / "train_rft.py"
    script.write_text("x = 1\n")
    record = rft.run_record(
        args(model="/some/where/qwen-model", data=str(data), checks=True, max_steps=1, batch=1),
        name="rft-smoke",
        run_id="r1",
        gpu="renderD128",
        image="img:tag",
        image_id="sha256:abc",
        src_head="deadbeef",
        wall_limit_s=1800,
        smoke=True,
        files={
            "rft_data": str(data),
            "train_rft_py": str(script),
            "rft_selection": str(tmp_path / "missing.json"),
            "init_adapter": "",
        },
        started="2026-01-01T00:00:00Z",
    )  # fmt: skip
    assert record["rft_data_sha1"] == hashlib.sha1(data.read_bytes()).hexdigest()  # noqa: S324
    assert record["train_rft_py_sha1"] == hashlib.sha1(b"x = 1\n").hexdigest()  # noqa: S324
    assert record["rft_selection_sha1"] is None and record["init_adapter_sha1"] is None
    assert record["config"]["model_dir_name"] == "qwen-model" and "/some" not in json.dumps(
        record
    )  # a name, not a host path
    assert record["config"]["warmup_steps"] == 0 and record["config"]["lora"] == {
        "rank": 32,
        "alpha": 64,
        "fresh": True,
    }
    assert (
        record["config"]["lr"] == 1e-4
        and record["config"]["epochs"] == 2.0
        and record["config"]["trajectories_per_step"] == 1
    )
    assert record["smoke"] is True and record["wall_limit_s"] == 1800 and record["image_id"] == "sha256:abc"
    json.dumps(record)


def test_an_init_adapter_brings_its_own_rank_and_alpha(tmp_path: Path) -> None:
    kwargs = {
        "name": "n",
        "run_id": "r",
        "gpu": "g",
        "image": "i",
        "image_id": "",
        "src_head": "",
        "wall_limit_s": 1,
        "smoke": False,
        "files": {},
        "started": "t",
    }
    fresh = rft.run_record(args(), **kwargs)  # type: ignore[arg-type]
    assert fresh["config"]["lora"] == {"rank": 32, "alpha": 64, "fresh": True}
    continued = rft.run_record(args(init_adapter="/adapter"), **kwargs)  # type: ignore[arg-type]
    assert continued["config"]["lora"] == {"rank": None, "alpha": None, "fresh": False}
    assert continued["config"]["init_adapter"] is True


def test_the_frozen_defaults() -> None:
    a = rft.parser().parse_args([])
    assert (a.lr, a.epochs, a.batch, a.max_tokens, a.warmup_steps, a.seed) == (1e-4, 2.0, 8, 32768, 3, 0)
    assert (a.lora_rank, a.lora_alpha, a.wall_s, a.grad_norm_limit, a.grad_norm_steps) == (
        32,
        64,
        10800,
        50.0,
        3,
    )


def test_print_record_runs_on_the_host_without_torch(tmp_path: Path) -> None:
    data = tmp_path / "rft_data.jsonl"
    data.write_text("{}\n")
    done = subprocess.run(  # noqa: S603
        [
            *(sys.executable, str(RFT / "train_rft.py"), "--print-record", "--data", str(data)),
            *("--model", "/m", "--name", "n", "--src", str(tmp_path)),
        ],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    record = json.loads(done.stdout)
    assert (
        record["name"] == "n"
        and record["rft_data_sha1"]
        and record["wall_limit_s"] == 10800 + 600
        and record["qwen4_patch_sha1"] is None
    )


# --- run_rft.sh ----------------------------------------


@pytest.fixture
def launch(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """A fake `docker` on PATH (the image exists; nothing else runs) and the required environment."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    fake = '[ "$1 $2" = "image inspect" ] && { [ "$3" = "--format" ] && echo sha256:fake; exit 0; }'
    docker.write_text(f"#!/bin/sh\n{fake}\nexit 1\n")
    docker.chmod(docker.stat().st_mode | stat.S_IXUSR)
    model = tmp_path / "model"
    model.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    (data / "rft_data.jsonl").write_text("{}\n")
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "MODEL_DIR": str(model),
        "RFT_DATA": str(data / "rft_data.jsonl"),
        "TRAIN_RENDER": "renderD128",
        "OUT_ROOT": str(tmp_path / "out"),
        "DRY_RUN": "1",
    }
    for key in ("SMOKE", "INIT_ADAPTER", "EXPECT_ADAPTER_SHA1", "ALLOWED_RENDERS", "NAME"):
        env.pop(key, None)
    return tmp_path, env


def run_script(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", str(RFT / "run_rft.sh")], env=env, capture_output=True, text=True)  # noqa: S603, S607


def test_dry_run_prints_the_record_and_a_sandboxed_command(launch: tuple[Path, dict[str, str]]) -> None:
    _, env = launch
    done = run_script(env)
    assert done.returncode == 0, done.stderr
    assert '"image_id": "sha256:fake"' in done.stdout and '"smoke": false' in done.stdout
    command = done.stdout.splitlines()[-1]
    for needed in (
        "--network none",
        "--security-opt no-new-privileges",
        "/dev/dri/renderD128",
        ":/model:ro",
        ":/data:ro",
        ":/src:ro",
        "--lr 1e-4",
        "--epochs 2",
        "--batch 8",
        "--wall-s 10800",
        "--max-tokens 32768",
        "--warmup-steps 3",
        "--seed 0",
        "timeout",
    ):
        assert needed in command, needed
    assert "--checks" not in command and "--init-adapter" not in command
    assert " 11400 " in command  # the hard limit is the wall limit plus a load margin
    assert not (Path(env["OUT_ROOT"]) / "rft").exists()  # a dry run creates nothing


def test_smoke_takes_the_longest_trajectory_one_step_without_warm_up(
    launch: tuple[Path, dict[str, str]],
) -> None:
    _, env = launch
    done = run_script({**env, "SMOKE": "1"})
    assert done.returncode == 0, done.stderr
    command = done.stdout.splitlines()[-1]
    assert (
        "--n 1 --max-steps 1 --batch 1 --warmup-steps 0 --checks" in command
        and "agentlab-rft-rft-smoke" in command
    )
    assert '"smoke": true' in done.stdout and " 1800 " in command


def test_a_relative_path_is_made_absolute_for_docker(launch: tuple[Path, dict[str, str]]) -> None:
    tmp_path, env = launch
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"w")
    relative = {
        **env,
        "MODEL_DIR": "model",
        "OUT_ROOT": "out2",
        "INIT_ADAPTER": "adapter",
        "SRC": str(ROOT / "src"),
    }
    done = subprocess.run(  # noqa: S603
        ["bash", str(RFT / "run_rft.sh")],  # noqa: S607
        env=relative,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    command = done.stdout.splitlines()[-1]
    for mount in (
        f"{tmp_path}/model:/model:ro",
        f"{tmp_path}/adapter:/init-adapter:ro",
        f"{tmp_path}/out2/rft:/out",
    ):
        assert f"-v {mount}" in command.replace("\\", ""), mount
    for line in command.split(" -v ")[1:]:  # every mount source is an absolute path
        assert line.startswith("/"), line


def test_an_unrestricted_render_node_is_warned_about(launch: tuple[Path, dict[str, str]]) -> None:
    _, env = launch
    done = run_script(env)
    assert done.returncode == 0 and "ALLOWED_RENDERS is not set" in done.stderr
    quiet = run_script({**env, "ALLOWED_RENDERS": "renderD128"})
    assert quiet.returncode == 0 and "WARNING" not in quiet.stderr


def test_the_render_node_can_be_restricted(launch: tuple[Path, dict[str, str]]) -> None:
    _, env = launch
    refused = run_script({**env, "ALLOWED_RENDERS": "renderD129 renderD130"})
    assert refused.returncode == 2 and "not in ALLOWED_RENDERS" in refused.stderr
    assert run_script({**env, "ALLOWED_RENDERS": "renderD129 renderD128"}).returncode == 0


def test_required_environment_and_files(launch: tuple[Path, dict[str, str]]) -> None:
    _, env = launch
    for name in ("MODEL_DIR", "RFT_DATA", "TRAIN_RENDER"):
        done = run_script({k: v for k, v in env.items() if k != name})
        assert done.returncode != 0 and name in done.stderr
    missing = run_script({**env, "RFT_DATA": str(Path(env["RFT_DATA"]).with_name("nope.jsonl"))})
    assert missing.returncode == 2 and "missing" in missing.stderr


def test_the_init_adapter_is_checked_and_mounted_read_only(launch: tuple[Path, dict[str, str]]) -> None:
    tmp_path, env = launch
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    good = hashlib.sha1(b"weights").hexdigest()  # noqa: S324
    done = run_script({**env, "INIT_ADAPTER": str(adapter), "EXPECT_ADAPTER_SHA1": good})
    assert done.returncode == 0, done.stderr
    assert (
        ":/init-adapter:ro" in done.stdout
        and "--init-adapter /init-adapter" in done.stdout
        and f'"init_adapter_sha1": "{good}"' in done.stdout
    )
    wrong = run_script({**env, "INIT_ADAPTER": str(adapter), "EXPECT_ADAPTER_SHA1": "0" * 40})
    assert wrong.returncode == 2 and "not the expected one" in wrong.stderr
    unreadable = run_script({**env, "INIT_ADAPTER": str(tmp_path / "model")})
    assert unreadable.returncode == 2 and "not a readable LoRA directory" in unreadable.stderr


def test_a_finished_run_is_never_overwritten_and_a_used_directory_is_refused(
    launch: tuple[Path, dict[str, str]],
) -> None:
    _, env = launch
    live = {k: v for k, v in env.items() if k != "DRY_RUN"}
    run_dir = Path(env["OUT_ROOT"]) / "rft"
    (run_dir / "final").mkdir(parents=True)
    done = run_script(live)
    assert done.returncode == 2 and "never overwritten" in done.stderr
    (run_dir / "final").rmdir()
    (run_dir / "train.log").write_text("an earlier run\n")
    done = run_script(live)
    assert done.returncode == 2 and "is not empty" in done.stderr


def test_the_scripts_hold_no_host_paths() -> None:
    for path in (RFT / "train_rft.py", RFT / "run_rft.sh"):
        text = path.read_text()
        for forbidden in ("/data1", "/data2", "/data3", "/home/", "Developer", "/Users/"):
            assert forbidden not in text, (path.name, forbidden)
