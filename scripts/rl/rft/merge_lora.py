"""Merge PEFT LoRA adapters of one base into one standalone LoRA, on the adapter tensors (no base model, CPU).

    python3 merge_lora.py --adapters ADAPTER_A ADAPTER_B --weights 0.5 0.5 --output OUT_DIR

This is PEFT's `add_weighted_adapter(..., combination_type="cat")` done directly on the files: for adapters i with rank r_i, scaling
s_i = alpha_i / r_i (all targets alike) and weight w_i, the merged adapter has

    A = cat_i(A_i)              along the rank axis      [sum r_i, in]
    B = cat_i(w_i * s_i / s * B_i)   along the rank axis      [out, sum r_i]
    r = sum r_i,  alpha = s * r  (so the scaling is s = alpha / r, that of the first adapter)

and therefore  B @ A * s = sum_i w_i * (B_i @ A_i * s_i): the delta is the weighted sum of the inputs' deltas. Weights are not normalised:
0.5 0.5 averages the two deltas, 1 1 adds them. The result is a directory vLLM loads as a LoRA module (`adapter_config.json` with the new `r`
and `lora_alpha`, `adapter_model.safetensors`), plus `merge_manifest.json` (sha1 of every input file, the weights, the new r and alpha, the
sha1 of the output files).

The adapters must come from the same base with the same target modules and the same tensor names and shapes (apart from the rank). Rank or
alpha patterns, DoRA, rsLoRA and other types than LoRA are refused. The sum is computed in float32 and written in the dtype of the first adapter
(a bf16 adapter rounds the scaled B; use `--dtype float32` for an exact sum).

Needs `torch` and `safetensors` (the trainer image has both); `merge()` has the signature of `AdapterMerger.merge`.
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"
MANIFEST = "merge_manifest.json"
DEFAULT_WEIGHTS = (0.5, 0.5)
# Config keys whose values must agree between the inputs (the merged adapter must fit the same base and targets).
SAME = (
    "base_model_name_or_path",
    "peft_type",
    "target_modules",
    "fan_in_fan_out",
    "bias",
    "task_type",
    "use_dora",
    "use_rslora",
)


def sha1_of(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()  # noqa: S324 - a file identity, not a secret


def check_configs(configs: Sequence[Mapping[str, Any]]) -> None:
    """Refuse inputs that cannot be concatenated into one standard LoRA."""
    for i, cfg in enumerate(configs):
        if cfg.get("peft_type") != "LORA":
            raise ValueError(f"adapter {i}: peft_type {cfg.get('peft_type')!r}, only LORA can be merged")
        if cfg.get("lora_bias"):
            raise ValueError(f"adapter {i}: lora_bias=True adds bias tensors and is not merged here")
        if cfg.get("use_dora") or cfg.get("use_rslora"):
            raise ValueError(f"adapter {i}: DoRA and rsLoRA change the scaling and are not merged here")
        if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
            raise ValueError(f"adapter {i}: rank_pattern / alpha_pattern are not supported")
        if not cfg.get("r") or not cfg.get("lora_alpha"):
            raise ValueError(f"adapter {i}: r and lora_alpha must be set")
    first = configs[0]
    for key in SAME:
        for i, cfg in enumerate(configs[1:], start=1):
            a, b = first.get(key), cfg.get(key)
            if key == "target_modules":
                a, b = sorted(a or []), sorted(b or [])
            if a != b:
                raise ValueError(f"adapter {i}: {key} differs from adapter 0 ({b!r} against {a!r})")


def merged_config(configs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The first adapter's config with r = sum of the ranks and lora_alpha chosen so that alpha / r stays the first adapter's scaling."""
    check_configs(configs)
    rank = sum(int(c["r"]) for c in configs)
    scale = float(configs[0]["lora_alpha"]) / float(configs[0]["r"])
    alpha = scale * rank
    out = dict(configs[0])
    out["r"] = rank
    out["lora_alpha"] = int(alpha) if alpha == int(alpha) else alpha
    out["rank_pattern"] = {}
    out["alpha_pattern"] = {}
    return out


def scalings(configs: Sequence[Mapping[str, Any]]) -> list[float]:
    return [float(c["lora_alpha"]) / float(c["r"]) for c in configs]


def merge_state(
    states: Sequence[Mapping[str, Any]], configs: Sequence[Mapping[str, Any]], weights: Sequence[float]
) -> dict[str, Any]:
    """The merged tensors (float32). `states` map `...lora_A.weight` [r, in] and `...lora_B.weight` [out, r] to torch tensors."""
    import torch

    if not len(states) == len(configs) == len(weights) >= 2:
        raise ValueError("need at least two adapters, each with a config and a weight")
    new_scale = float(configs[0]["lora_alpha"]) / float(configs[0]["r"])
    names = set(states[0])
    for i, state in enumerate(states[1:], start=1):
        if set(state) != names:
            diff = sorted(set(state) ^ names)[:3]
            raise ValueError(f"adapter {i}: tensor names differ from adapter 0, for example {diff}")
    for name in sorted(names):
        pair = (
            name.replace(".lora_A.", ".lora_B.")
            if ".lora_A." in name
            else name.replace(".lora_B.", ".lora_A.")
        )
        if pair not in names:
            raise ValueError(f"{name} has no matching {pair}: every lora_A needs its lora_B")
    merged: dict[str, Any] = {}
    for name in sorted(names):
        if ".lora_A." in name:
            parts = [s[name].to(torch.float32) for s in states]
            if len({p.shape[1] for p in parts}) != 1:
                raise ValueError(f"{name}: input width differs between the adapters")
            merged[name] = torch.cat(parts, dim=0)
        elif ".lora_B." in name:
            parts = [
                (w * s / new_scale) * st[name].to(torch.float32)
                for st, w, s in zip(states, weights, scalings(configs), strict=True)
            ]
            if len({p.shape[0] for p in parts}) != 1:
                raise ValueError(f"{name}: output width differs between the adapters")
            merged[name] = torch.cat(parts, dim=1)
        else:
            raise ValueError(f"unexpected tensor {name}: only lora_A / lora_B weights are merged")
    for i, (state, cfg) in enumerate(zip(states, configs, strict=True)):
        for name in names:
            rank_axis = 0 if ".lora_A." in name else 1
            if state[name].shape[rank_axis] != int(cfg["r"]):
                raise ValueError(
                    f"adapter {i}: {name} has rank {state[name].shape[rank_axis]}, config says r={cfg['r']}"
                )
    return merged


def merge(adapters: Sequence[Path], weights: Sequence[float], output: Path, dtype: str | None = None) -> Path:
    if len(adapters) != len(weights):
        raise ValueError(f"{len(adapters)} adapters but {len(weights)} weights")
    if len(adapters) < 2:
        raise ValueError("merging needs at least two adapters")
    import torch
    from safetensors.torch import load_file, save_file

    configs = [json.loads((Path(a) / CONFIG).read_text()) for a in adapters]
    cfg_out = merged_config(configs)
    states = [load_file(str(Path(a) / WEIGHTS)) for a in adapters]
    tensors = merge_state(states, configs, weights)
    target = getattr(torch, dtype) if dtype else next(iter(states[0].values())).dtype
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.to(target).contiguous() for k, v in tensors.items()},
        str(output / WEIGHTS),
        metadata={"format": "pt"},
    )
    (output / CONFIG).write_text(json.dumps(cfg_out, indent=2, sort_keys=True) + "\n")
    manifest = {
        "combination_type": "cat",
        "weights": list(weights),
        "inputs": [
            {
                "adapter": str(a),
                "r": c["r"],
                "lora_alpha": c["lora_alpha"],
                "adapter_model_sha1": sha1_of(Path(a) / WEIGHTS),
                "adapter_config_sha1": sha1_of(Path(a) / CONFIG),
            }
            for a, c in zip(adapters, configs, strict=True)
        ],
        "merged": {
            "r": cfg_out["r"],
            "lora_alpha": cfg_out["lora_alpha"],
            "scaling": cfg_out["lora_alpha"] / cfg_out["r"],
            "dtype": str(target).removeprefix("torch."),
            "adapter_model_sha1": sha1_of(output / WEIGHTS),
            "adapter_config_sha1": sha1_of(output / CONFIG),
        },
        "rule": "B_cat@A_cat*s = sum_i w_i * (B_i@A_i*s_i); weights are not normalised",
    }
    (output / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return output


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--adapters",
        nargs="+",
        required=True,
        type=Path,
        help="adapter directories (adapter_config.json, adapter_model.safetensors)",
    )
    ap.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=list(DEFAULT_WEIGHTS),
        help="one weight per adapter (default 0.5 0.5)",
    )
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument(
        "--dtype",
        choices=("float32", "bfloat16", "float16"),
        help="dtype of the written tensors (default: the first adapter's)",
    )
    args = ap.parse_args(argv)
    try:
        out = merge(args.adapters, args.weights, args.output, args.dtype)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
