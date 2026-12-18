"""scripts/rl/rft/merge_lora.py: the merged LoRA's delta is the weighted sum of the inputs' deltas.

The tensor tests need torch and safetensors (the trainer image has them) and are skipped where they are
missing; the config rules run anywhere.
"""

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_module() -> Any:
    spec = importlib.util.spec_from_file_location("rl_merge_lora", ROOT / "scripts/rl/rft/merge_lora.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MOD = load_module()
TARGETS = ["self_attn.q_proj", "mlp.shared_expert.up_proj"]
SHAPES = {
    "base_model.model.layers.0.self_attn.q_proj": (24, 16),
    "base_model.model.layers.1.mlp.shared_expert.up_proj": (8, 16),
}  # (out, in)


def config(r: int = 4, alpha: int = 8, **kw: Any) -> dict[str, Any]:
    base = {
        "peft_type": "LORA", "r": r, "lora_alpha": alpha, "target_modules": list(TARGETS),
        "base_model_name_or_path": "/model",
        "bias": "none", "fan_in_fan_out": False, "task_type": None, "use_dora": False, "use_rslora": False,
        "rank_pattern": {}, "alpha_pattern": {},
    }  # fmt: skip
    return base | kw


# ---- configuration rules (no tensors)


def test_the_merged_config_adds_the_ranks_and_keeps_the_first_scaling() -> None:
    out = MOD.merged_config([config(32, 64), config(32, 64)])
    assert out["r"] == 64 and out["lora_alpha"] == 128 and out["lora_alpha"] / out["r"] == 2
    assert out["target_modules"] == TARGETS and out["peft_type"] == "LORA" and out["rank_pattern"] == {}
    out = MOD.merged_config(
        [config(4, 8), config(8, 8)]
    )  # another rank and scaling: scaling stays the first one's (2)
    assert out["r"] == 12 and out["lora_alpha"] / out["r"] == 2


@pytest.mark.parametrize(
    ("other", "message"),
    [
        (config(use_dora=True), "DoRA"),
        (config(use_rslora=True), "DoRA"),
        (config(lora_bias=True), "lora_bias"),
        (config(rank_pattern={"x": 2}), "pattern"),
        (config(peft_type="IA3"), "only LORA"),
        (config(target_modules=["self_attn.k_proj"]), "target_modules"),
        (config(base_model_name_or_path="/other"), "base_model_name_or_path"),
    ],
)
def test_adapters_that_cannot_be_concatenated_are_refused(other: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        MOD.merged_config([config(), other])


def test_the_default_weights_are_explicit_and_checked_before_any_tensor_is_read(tmp_path: Path) -> None:
    assert MOD.DEFAULT_WEIGHTS == (0.5, 0.5)
    assert (
        MOD.main(["--adapters", "a", "b", "c", "--weights", "0.5", "0.5", "--output", str(tmp_path / "o")])
        == 2
    )  # 3 adapters, 2 weights
    assert (
        MOD.main(["--adapters", "a", "--weights", "1.0", "--output", str(tmp_path / "o")]) == 2
    )  # one adapter


# ---- tensors


def write_adapter(root: Path, name: str, cfg: dict[str, Any], seed: int, dtype: Any = None) -> Path:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    gen = torch.Generator().manual_seed(seed)
    tensors = {}
    for module, (out, inp) in SHAPES.items():
        r = cfg["r"]
        tensors[f"{module}.lora_A.weight"] = torch.randn(r, inp, generator=gen, dtype=torch.float32).to(
            dtype or torch.float32
        )
        tensors[f"{module}.lora_B.weight"] = torch.randn(out, r, generator=gen, dtype=torch.float32).to(
            dtype or torch.float32
        )
    path = root / name
    path.mkdir()
    safetensors_torch.save_file(tensors, str(path / MOD.WEIGHTS), metadata={"format": "pt"})
    (path / MOD.CONFIG).write_text(json.dumps(cfg))
    return path


def delta(tensors: dict[str, Any], module: str, cfg: dict[str, Any]) -> Any:
    a, b = tensors[f"{module}.lora_A.weight"].double(), tensors[f"{module}.lora_B.weight"].double()
    return (b @ a) * (cfg["lora_alpha"] / cfg["r"])


@pytest.mark.parametrize(
    ("cfg1", "cfg2", "weights"),
    [
        (config(4, 8), config(4, 8), (0.5, 0.5)),
        (config(4, 8), config(4, 8), (0.3, 0.7)),
        (config(4, 8), config(6, 6), (0.5, 0.5)),  # other rank and other scaling
        (
            config(4, 8),
            config(2, 8),
            (1.0, -0.25),
        ),  # a weight above 1 and a negative one are plain arithmetic
    ],
)
def test_the_merged_delta_is_the_weighted_sum_of_the_input_deltas(
    tmp_path: Path, cfg1: dict[str, Any], cfg2: dict[str, Any], weights: tuple[float, float]
) -> None:
    safetensors_torch = pytest.importorskip("safetensors.torch")
    a, b = write_adapter(tmp_path, "a", cfg1, 1), write_adapter(tmp_path, "b", cfg2, 2)
    out = MOD.merge([a, b], weights, tmp_path / "merged")
    merged_cfg = json.loads((out / MOD.CONFIG).read_text())
    merged = safetensors_torch.load_file(str(out / MOD.WEIGHTS))
    assert merged_cfg["r"] == cfg1["r"] + cfg2["r"]
    assert merged_cfg["lora_alpha"] / merged_cfg["r"] == cfg1["lora_alpha"] / cfg1["r"]
    s1, s2 = (
        safetensors_torch.load_file(str(a / MOD.WEIGHTS)),
        safetensors_torch.load_file(str(b / MOD.WEIGHTS)),
    )
    for module in SHAPES:
        want = weights[0] * delta(s1, module, cfg1) + weights[1] * delta(s2, module, cfg2)
        got = delta(merged, module, merged_cfg)
        assert (got - want).abs().max().item() < 1e-5
        assert merged[f"{module}.lora_A.weight"].shape[0] == merged_cfg["r"]
        assert merged[f"{module}.lora_B.weight"].shape[1] == merged_cfg["r"]


def test_the_manifest_records_the_input_hashes_the_weights_and_the_output(tmp_path: Path) -> None:
    a, b = write_adapter(tmp_path, "a", config(), 1), write_adapter(tmp_path, "b", config(), 2)
    out = MOD.merge([a, b], MOD.DEFAULT_WEIGHTS, tmp_path / "merged")
    manifest = json.loads((out / MOD.MANIFEST).read_text())
    assert manifest["weights"] == [0.5, 0.5] and manifest["combination_type"] == "cat"
    inputs = manifest["inputs"]
    assert [i["adapter_model_sha1"] for i in inputs] == [MOD.sha1_of(p / MOD.WEIGHTS) for p in (a, b)]
    assert inputs[0]["adapter_config_sha1"] == MOD.sha1_of(a / MOD.CONFIG)
    assert manifest["merged"]["adapter_model_sha1"] == MOD.sha1_of(out / MOD.WEIGHTS)
    assert manifest["merged"]["r"] == 8 and manifest["merged"]["scaling"] == 2.0


def test_the_cli_writes_the_same_result_and_a_bfloat16_adapter_keeps_its_dtype(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    a = write_adapter(tmp_path, "a", config(), 1, torch.bfloat16)
    b = write_adapter(tmp_path, "b", config(), 2, torch.bfloat16)
    assert (
        MOD.main(["--adapters", str(a), str(b), "--output", str(tmp_path / "m")]) == 0
    )  # the default weights 0.5 0.5
    merged = safetensors_torch.load_file(str(tmp_path / "m" / MOD.WEIGHTS))
    assert all(t.dtype == torch.bfloat16 for t in merged.values())
    assert json.loads((tmp_path / "m" / MOD.MANIFEST).read_text())["weights"] == [0.5, 0.5]


def test_tensors_that_do_not_fit_are_refused(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    state = {"m.lora_A.weight": torch.zeros(4, 16), "m.lora_B.weight": torch.zeros(24, 4)}
    other = {"m.lora_A.weight": torch.zeros(4, 16)}
    with pytest.raises(ValueError, match="tensor names differ"):
        MOD.merge_state([state, other], [config(), config()], [0.5, 0.5])
    wide = {"m.lora_A.weight": torch.zeros(4, 32), "m.lora_B.weight": torch.zeros(24, 4)}
    lonely = {"m.lora_A.weight": torch.zeros(4, 16), "n.lora_B.weight": torch.zeros(24, 4)}
    with pytest.raises(ValueError, match="no matching"):
        MOD.merge_state([lonely, lonely], [config(), config()], [0.5, 0.5])
    with pytest.raises(ValueError, match="input width"):
        MOD.merge_state([state, wide], [config(), config()], [0.5, 0.5])
    with pytest.raises(ValueError, match="rank"):
        MOD.merge_state([state, state], [config(), config(r=8)], [0.5, 0.5])
    with pytest.raises(ValueError, match="only lora_A / lora_B"):
        MOD.merge_state([{"x.weight": torch.zeros(1)}] * 2, [config(), config()], [0.5, 0.5])
