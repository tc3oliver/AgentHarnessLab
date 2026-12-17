"""Rejection-sampling fine-tuning (RFT) of a LoRA on selected solved trajectories. One GPU, no network, run inside the trainer image.

    python3 train_rft.py --data rft_data.jsonl --model /model --out /out [--init-adapter /adapter] [--checks --n 1 --max-steps 1 --batch 1]
    python3 train_rft.py --print-record ...      # the run record (stdlib only; run_rft.sh calls it on the host)
    python3 train_rft.py --tiny ...              # CPU: a tiny random Qwen4 built from the model's config.json (code path, not memory or speed)

Each data row is one whole trajectory as the engine saw it: `input_ids`, `trained_spans` (the model's own tokens, as [start, end) pairs) and
`n_tokens`. The loss is the next-token cross-entropy on the trained tokens only (TRL SFTTrainer, `completion_only_loss`).

Qwen4-35B-A3B (`model_type` qwen4_moe): a fresh LoRA (rank 32, alpha 64, `QWEN4_LORA_TARGETS`, no task type: the keys vLLM serves) on the model loaded as
`Qwen4MoeForConditionalGeneration` in bf16 (FP8 checkpoints are dequantised on load). TRL's SFTTrainer has no tree packing and Qwen4 refuses
`flash_attention_2`, so this script runs plain sequences with `sdpa` and makes the sparse-attention indexer return nothing for every forward: dense
causal attention, the same approximation `agent_harness_lab.training.qwen4_patch` makes for tree-packed GRPO. With `--init-adapter` (any model) the
LoRA starts from that adapter instead (`is_trainable`), loaded on `AutoModelForCausalLM` with `--attn-implementation`.

`--checks` (the smoke) fails loudly on: peak memory not logged, non-finite loss, the patch INFO line missing, attention not dense, no `lora_B` non-zero
after the step, step-0 NLL missing, the collator's labels differing from the completion mask, or any module or parameter off the GPU (device_map="auto"
can offload silently). A full run logs the step-0 NLL of the first batch (before any update), loss and gradient norm per step, and stops on a non-finite loss
or gradient norm, a gradient norm above the limit for several steps in a row, or the wall limit. `final/` is written only when the run completes and is never overwritten.
"""

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

QWEN4_MODEL_TYPE = "qwen4_moe"
PATCH_LINE = "qwen4 tree-packing patches applied"


class Failure(SystemExit):
    """A check failed: the message is printed and the process exits non-zero."""


def fail(message: str) -> None:
    print(f"FAIL: {message}", flush=True)
    raise Failure(f"FAIL: {message}")


def sha1_file(path: str | Path) -> str:
    digest = hashlib.sha1()  # noqa: S324 - a content record, not a security measure
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --- data -------------------------------------------------------------------------------------------------------------------------------------------


def completion_mask(length: int, spans: Iterable[Sequence[int]]) -> list[int]:
    """1 on the model's own tokens (the [start, end) spans), 0 elsewhere."""
    mask = [0] * length
    for start, end in spans:
        for i in range(max(start, 0), min(end, length)):
            mask[i] = 1
    return mask


def make_example(row: dict[str, Any], window: int | None = None) -> dict[str, list[int]]:
    ids = row["input_ids"]
    mask = completion_mask(len(ids), row["trained_spans"])
    if (
        window
    ):  # tiny CPU run: a short stretch around the first assistant turn, so that the labels are not empty
        s0 = max(row["trained_spans"][0][0] - 40, 0)
        return {"input_ids": ids[s0 : s0 + window], "completion_mask": mask[s0 : s0 + window]}
    return {"input_ids": ids, "completion_mask": mask}


def expected_labels(mask: Sequence[int]) -> int:
    """Labels the collator must keep: the first token has no previous token to be predicted from."""
    return int(sum(mask[1:]))


def select_rows(rows: list[dict[str, Any]], max_tokens: int, n_longest: int = 0) -> list[dict[str, Any]]:
    kept = [r for r in rows if r["n_tokens"] <= max_tokens]
    if n_longest:
        kept = sorted(kept, key=lambda r: -r["n_tokens"])[:n_longest]
    return kept


# --- stop rules and the step-0 loss --------------------------------------------------------------------------------------------------------------------


def effective_warmup(warmup_steps: int, max_steps: int, checks: bool) -> int:
    """A one-step smoke with warm-up has learning rate 0 at its only update, so `lora_B` would stay 0 and the check could never pass."""
    return 0 if checks and 0 < max_steps <= warmup_steps else warmup_steps


class StopRules:
    """Non-finite loss or gradient norm; a gradient norm above `limit` for `steps` logged steps in a row; the wall limit."""

    def __init__(self, limit: float = 50.0, steps: int = 3, wall_s: float = 10800.0) -> None:
        self.limit, self.steps, self.wall_s = limit, steps, wall_s
        self.big = 0

    def on_log(self, step: int, loss: float | None, grad_norm: float | None) -> str | None:
        if (loss is not None and not math.isfinite(loss)) or (
            grad_norm is not None and not math.isfinite(grad_norm)
        ):
            return f"non-finite loss or grad norm at step {step}: loss={loss} grad_norm={grad_norm}"
        if grad_norm is not None:
            self.big = self.big + 1 if grad_norm > self.limit else 0
            if self.big >= self.steps:
                return f"grad norm above {self.limit} for {self.steps} steps (step {step}: {grad_norm})"
        return None

    def on_step_end(self, elapsed_s: float) -> str | None:
        return f"wall limit {self.wall_s:g} s" if elapsed_s > self.wall_s else None


def step0_nll(micro_batches: list[dict[str, Any]]) -> float:
    """Mean NLL of the first optimiser step's batch from its micro-batches (all run on the unchanged weights).

    Each entry holds the micro-batch `loss`, its trained-token count `n_tokens` and `num_items_in_batch` (None when the trainer
    normalised the loss per micro-batch). With it set, the losses are already normalised by the whole batch and add up.
    """
    tokens = sum(m["n_tokens"] for m in micro_batches)
    if any(m.get("num_items_in_batch") is not None for m in micro_batches):
        return float(sum(m["loss"] for m in micro_batches))
    return float(sum(m["loss"] * m["n_tokens"] for m in micro_batches) / max(tokens, 1))


# --- device placement --------------------------------------------------------------------------------------------------------------------------------


def device_report(
    device_map: dict[str, Any] | None, params: Iterable[tuple[str, int]]
) -> tuple[dict[str, Any], list[str]]:
    """Summary and problems of where a model sits. `params` is (device, bytes) per parameter. A problem is any `hf_device_map` entry or
    parameter that is not on a CUDA device (device_map="auto" offloads to CPU or disk without an error when the model does not fit)."""
    entries: dict[str, list[str]] = {}
    for module, device in (device_map or {}).items():
        entries.setdefault(str(device), []).append(module)
    gigabytes: dict[str, float] = {}
    for device, size in params:
        gigabytes[str(device)] = gigabytes.get(str(device), 0.0) + size / 2**30
    summary = {
        "hf_device_map_entries": {d: len(m) for d, m in entries.items()},
        "parameter_gb_by_device": {d: round(g, 3) for d, g in gigabytes.items()},
    }

    def on_gpu(device: str) -> bool:
        return device.startswith("cuda") or device.isdigit()  # accelerate names a GPU by its index

    problems = []
    off_map = {d: m[:5] for d, m in entries.items() if not on_gpu(d)}
    if off_map:
        problems.append(f"hf_device_map has entries off the GPU (offloaded): {off_map}")
    off_params = {d: round(g, 1) for d, g in gigabytes.items() if not on_gpu(d)}
    if off_params:
        problems.append(f"parameters not on the GPU (GB by device): {off_params}")
    return summary, problems


# --- run record --------------------------------------------------------------------------------------------------------------------------------------


def run_record(
    a: argparse.Namespace,
    *,
    name: str,
    run_id: str,
    gpu: str,
    image: str,
    image_id: str,
    src_head: str,
    wall_limit_s: int,
    smoke: bool,
    files: dict[str, str],
    started: str,
) -> dict[str, Any]:
    """What a run was: the config it will use and the sha1 of its data, scripts and image. `files` maps a record key to a path (missing ones are null)."""
    return {
        "name": name,
        "run_id": run_id,
        "started": started,
        "smoke": smoke,
        "gpu": gpu,
        "config": {
            "model_dir_name": Path(a.model).name,
            "init_adapter": bool(a.init_adapter),
            "lora": {
                "rank": None
                if a.init_adapter
                else a.lora_rank,  # an init adapter brings its own rank and alpha
                "alpha": None if a.init_adapter else a.lora_alpha,
                "fresh": not a.init_adapter,
            },
            "lr": a.lr,
            "schedule": "cosine",
            "warmup_steps": effective_warmup(a.warmup_steps, a.max_steps, a.checks),
            "epochs": a.epochs,
            "trajectories_per_step": a.batch,
            "max_tokens": a.max_tokens,
            "seed": a.seed,
            "loss": "completion-only (SFTTrainer completion_only_loss)",
            "stop_rules": f"non-finite loss or grad norm; grad norm > {a.grad_norm_limit:g} for {a.grad_norm_steps} steps; wall limit {a.wall_s} s",
        },
        "image": image,
        "image_id": image_id,
        "src_git_head": src_head,
        "wall_limit_s": wall_limit_s,
        **{
            f"{key}_sha1": (sha1_file(path) if path and Path(path).is_file() else None)
            for key, path in files.items()
        },
    }


# --- command line ------------------------------------------------------------------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="rft_data.jsonl")
    ap.add_argument("--model", default="/model")
    ap.add_argument(
        "--init-adapter", default="", help="start from this LoRA (trainable) instead of a fresh one"
    )
    ap.add_argument("--out", default="out/rft")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8, help="trajectories per optimiser step")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--warmup-steps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument(
        "--lora-targets",
        default="",
        help="comma-separated module suffixes; default: the Qwen4 targets (needed for other models without --init-adapter)",
    )
    ap.add_argument(
        "--attn-implementation",
        default="sdpa",
        help="attention for a non-Qwen4 model with --init-adapter (Qwen4 always uses sdpa)",
    )
    ap.add_argument("--n", type=int, default=0, help="only the n longest trajectories (smoke); 0 = all")
    ap.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="stop after this many optimiser steps (smoke); -1 = run the epochs",
    )
    ap.add_argument(
        "--wall-s", type=int, default=10800, help="stop training at this wall time since the script started"
    )
    ap.add_argument("--grad-norm-limit", type=float, default=50.0)
    ap.add_argument("--grad-norm-steps", type=int, default=3)
    ap.add_argument("--checks", action="store_true", help="the smoke checks; each fails loudly")
    ap.add_argument(
        "--tiny", action="store_true", help="CPU: a tiny random Qwen4 from the model's config.json"
    )
    ap.add_argument("--src", default="/src", help="a checkout's src/ holding agent_harness_lab.training")
    rec = ap.add_argument_group("record (host side)")
    rec.add_argument(
        "--print-record", action="store_true", help="print the run record as JSON and exit (stdlib only)"
    )
    rec.add_argument("--name", default="rft")
    rec.add_argument("--run-id", default="")
    rec.add_argument("--gpu", default="")
    rec.add_argument("--image", default="")
    rec.add_argument("--image-id", default="")
    rec.add_argument("--src-head", default="")
    rec.add_argument(
        "--wall-limit-s", type=int, default=0, help="the container's hard limit; 0 = wall-s + 600"
    )
    return ap


def print_record(a: argparse.Namespace) -> None:
    here = Path(__file__).resolve().parent
    files = {
        "rft_data": a.data,
        "rft_selection": str(Path(a.data).with_name("rft_selection.json")),
        "train_rft_py": str(Path(__file__).resolve()),
        "run_rft_sh": str(here / "run_rft.sh"),
        "init_adapter": str(Path(a.init_adapter) / "adapter_model.safetensors") if a.init_adapter else "",
        "qwen4_patch": str(Path(a.src) / "agent_harness_lab/training/qwen4_patch.py"),
    }
    record = run_record(
        a,
        name=a.name,
        run_id=a.run_id,
        gpu=a.gpu,
        image=a.image,
        image_id=a.image_id,
        src_head=a.src_head,
        wall_limit_s=a.wall_limit_s or a.wall_s + 600,
        smoke=a.checks,
        files=files,
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    print(json.dumps(record, indent=1))


# --- the run (GPU, or a tiny CPU model) -------------------------------------------------------------------------------------------------------------


def main(
    a: argparse.Namespace,
) -> None:  # pragma: no cover - needs torch, transformers, trl in the trainer image
    t0 = time.time()
    logging.basicConfig(
        stream=sys.stdout, level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    patch_logger = logging.getLogger("agent_harness_lab.training.qwen4_patch")
    patch_logger.setLevel(logging.INFO)  # the patch announces itself at INFO
    seen: list[str] = []

    class Seen(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            seen.append(record.getMessage())

    patch_logger.addHandler(Seen())
    if os.path.isdir(a.src):
        sys.path.insert(0, a.src)
    os.environ.setdefault("USE_HUB_KERNELS", "NO")  # transformers must not fetch Hub kernels offline

    import torch
    import transformers
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoConfig, AutoTokenizer, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final").exists():
        fail(f"{out}/final exists: a finished run is never overwritten")

    model_type = json.loads((Path(a.model) / "config.json").read_text()).get("model_type", "")
    is_qwen4 = model_type == QWEN4_MODEL_TYPE
    if not (is_qwen4 or a.init_adapter or a.lora_targets):
        fail("this model needs --lora-targets or --init-adapter (only Qwen4 has built-in targets)")
    qwen4_patch: Any = None
    modeling: Any = None
    if is_qwen4:
        from agent_harness_lab.training import qwen4_patch  # as the GRPO trainer
        from agent_harness_lab.training.grpo import QWEN4_LORA_TARGETS
        from transformers.models.qwen4_moe import modeling_qwen4_moe as modeling

        qwen4_patch.apply()
        modeling.Qwen4MoeTextQSAIndexer.forward = lambda self, *args, **kwargs: (
            None
        )  # dense causal attention, no indexer work (module docstring)

    rows = select_rows([json.loads(line) for line in open(a.data)], a.max_tokens, a.n)
    if not rows:
        fail("no trajectory left")
    window = 128 if a.tiny else None
    dataset = Dataset.from_list([make_example(r, window) for r in rows])
    print(
        f"data: {len(rows)} trajectories, longest {max(r['n_tokens'] for r in rows)} tokens, trained tokens {sum(r['n_trained_tokens'] for r in rows)}",
        flush=True,
    )

    bf16 = not a.tiny
    peft_config = None
    if is_qwen4 and a.tiny:
        cfg = AutoConfig.from_pretrained(a.model, trust_remote_code=True)
        text = cfg.get_text_config()
        for key, value in (
            ("hidden_size", 64), ("num_hidden_layers", 4), ("num_attention_heads", 4), ("num_key_value_heads", 2), ("head_dim", 32),
            ("num_experts", 4), ("num_experts_per_tok", 2), ("moe_intermediate_size", 32), ("shared_expert_intermediate_size", 32),
            ("linear_num_key_heads", 2), ("linear_num_value_heads", 4), ("linear_key_head_dim", 16), ("linear_value_head_dim", 16),
            ("indexer_head_dim", 16), ("indexer_n_heads", 2), ("indexer_budget", 16), ("ple_embed_dim", 64), ("ngram_vocab_size_base", 1000),
            ("mtp_num_hidden_layers", 0), ("hc_lowrank", 16), ("ple_layer_ids", [1]),
        ):  # fmt: skip
            setattr(text, key, value)
        text.layer_types = list(text.layer_types[:4])
        vision = getattr(cfg, "vision_config", None)
        for key, value in (
            ("depth", 1),
            ("hidden_size", 32),
            ("intermediate_size", 32),
            ("num_heads", 2),
            ("out_hidden_size", 64),
        ):
            if vision is not None and hasattr(vision, key):
                setattr(vision, key, value)
        model = transformers.Qwen4MoeForConditionalGeneration._from_config(
            cfg, dtype=torch.float32, attn_implementation="sdpa"
        )
    elif is_qwen4:
        kwargs = qwen4_patch.model_init_kwargs(
            json.loads((Path(a.model) / "config.json").read_text())
        )  # FP8 -> bf16 on load
        model = transformers.Qwen4MoeForConditionalGeneration.from_pretrained(
            a.model,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
            trust_remote_code=True,
            **kwargs,
        )
    else:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            a.model, dtype=torch.bfloat16, attn_implementation=a.attn_implementation, device_map="auto"
        )
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        targets = list(QWEN4_LORA_TARGETS) if is_qwen4 and not a.lora_targets else a.lora_targets.split(",")
        peft_config = LoraConfig(
            r=a.lora_rank, lora_alpha=a.lora_alpha, target_modules=targets
        )  # fresh LoRA, no task type, no dropout
    text_config = model.config.get_text_config()

    def check_devices() -> None:
        if a.tiny:
            return
        params = [(str(p.device), p.numel() * p.element_size()) for p in model.parameters()]
        summary, problems = device_report(getattr(model, "hf_device_map", None), params)
        print("device map summary:", summary, flush=True)
        (out / "device_map.json").write_text(json.dumps(summary, indent=1))
        if problems:
            fail("; ".join(problems))

    def check_dense() -> None:
        if not is_qwen4:
            return
        impl = getattr(text_config, "_attn_implementation", None)
        if impl != "sdpa":
            fail(f"attention implementation is {impl!r}, expected 'sdpa' (dense causal)")
        if modeling.Qwen4MoeTextQSAIndexer.forward(object()) is not None:
            fail("the sparse-attention indexer is not forced dense")
        if modeling.build_attention_mask_from_topk(text_config, topk_indices=None) is not None:
            fail("build_attention_mask_from_topk returned a mask for no indices")
        if not any(m.startswith(PATCH_LINE) for m in seen):
            fail(f"the INFO line {PATCH_LINE!r} was not logged")
        print(
            f"dense-attention check OK: _attn_implementation={impl}, indexer forced dense, patch line logged",
            flush=True,
        )

    check_dense()
    check_devices()

    warmup = effective_warmup(a.warmup_steps, a.max_steps, a.checks)
    args = SFTConfig(
        output_dir=str(out), per_device_train_batch_size=1, gradient_accumulation_steps=a.batch, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_steps=warmup, num_train_epochs=a.epochs, max_steps=a.max_steps, bf16=bf16, gradient_checkpointing=not a.tiny,
        gradient_checkpointing_kwargs={"use_reentrant": False}, max_length=None, completion_only_loss=True, packing=False, padding_free=False,
        save_strategy="no", logging_steps=1, report_to="none", seed=a.seed, use_cpu=a.tiny, dataloader_num_workers=0, remove_unused_columns=True,
    )  # fmt: skip
    rules = StopRules(a.grad_norm_limit, a.grad_norm_steps, a.wall_s)
    state: dict[str, Any] = {"stop": None, "losses": [], "grad_norms": [], "peak_gb": 0.0, "step0": None}

    def append(name: str, record: dict[str, Any]) -> None:
        with open(out / name, "a") as handle:
            handle.write(json.dumps(record) + "\n")

    def stop(control: Any, why: str) -> None:
        state["stop"] = why
        control.should_training_stop = True
        print(f"STOP: {why}", flush=True)
        (out / "stopped.json").write_text(json.dumps({"reason": why, "at_s": round(time.time() - t0)}))

    class Watch(TrainerCallback):
        def on_log(self, args_: Any, st: Any, control: Any, logs: Any = None, **kw: Any) -> None:
            logs = logs or {}
            record: dict[str, Any] = {"step": st.global_step, "t_s": round(time.time() - t0)}
            if torch.cuda.is_available():
                record.update(
                    allocated_gb=round(torch.cuda.memory_allocated() / 2**30, 1),
                    peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1),
                    reserved_peak_gb=round(torch.cuda.max_memory_reserved() / 2**30, 1),
                )
                state["peak_gb"] = max(state["peak_gb"], record["peak_gb"])
            record.update({k: v for k, v in logs.items() if isinstance(v, int | float)})
            append("metrics.jsonl", record)
            loss, grad_norm = logs.get("loss"), logs.get("grad_norm")
            if loss is not None:
                state["losses"].append(loss)
            if grad_norm is not None:
                state["grad_norms"].append(grad_norm)
            why = rules.on_log(st.global_step, loss, grad_norm)
            if why:
                stop(control, why)

        def on_step_end(self, args_: Any, st: Any, control: Any, **kw: Any) -> None:
            why = rules.on_step_end(time.time() - t0)
            if why:
                stop(control, why)

    micro: list[dict[str, Any]] = []

    class Step0Trainer(SFTTrainer):
        """Logs the first batch's mean NLL before any update: the micro-batches of step 1 all run on the unchanged weights."""

        def compute_loss(
            self, model: Any, inputs: Any, return_outputs: bool = False, num_items_in_batch: Any = None
        ) -> Any:
            result = super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
            if self.state.global_step == 0 and state["step0"] is None and len(micro) < a.batch:
                loss = result[0] if return_outputs else result
                n_tokens = int((inputs["labels"][..., 1:] != -100).sum())
                nib = None if num_items_in_batch is None else float(num_items_in_batch)
                micro.append({"loss": float(loss.detach()), "n_tokens": n_tokens, "num_items_in_batch": nib})
                if len(micro) == a.batch or len(micro) == len(dataset):
                    nll = step0_nll(micro)
                    state["step0"] = {
                        "mean_nll_step0": nll,
                        "trained_tokens": sum(m["n_tokens"] for m in micro),
                        "micro_batches": list(micro),
                        "normalised_by_num_items_in_batch": nib is not None,
                    }
                    (out / "step0_nll.json").write_text(json.dumps(state["step0"], indent=1))
                    print(
                        f"step-0 mean NLL of the first batch (before any update): {nll:.4f} over {state['step0']['trained_tokens']} trained tokens",
                        flush=True,
                    )
            return result

    tokenizer = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    trainer = Step0Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
        callbacks=[Watch()],
    )
    head = min(2, len(dataset))
    batch = trainer.data_collator(
        [trainer.train_dataset[i] for i in range(head)]
    )  # -100 exactly where completion_mask is 0
    trained = int((batch["labels"] != -100).sum())
    expect = sum(expected_labels(make_example(r, window)["completion_mask"]) for r in rows[:head])
    print(
        "collator labels trained",
        trained,
        "expected from the masks",
        expect,
        "OK" if trained == expect else "MISMATCH",
        flush=True,
    )
    if trained != expect:
        fail("collator labels differ from the completion mask")
    print(
        f"trainable parameters: {sum(p.numel() for p in trainer.model.parameters() if p.requires_grad):,}",
        flush=True,
    )
    try:
        trainer.train()
    finally:
        (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
        if torch.cuda.is_available():
            print(
                f"peak GPU memory allocated {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, reserved {torch.cuda.max_memory_reserved() / 2**30:.1f} GB",
                flush=True,
            )
    b_max = max(
        (p.detach().abs().max().item() for name, p in trainer.model.named_parameters() if "lora_B" in name),
        default=None,
    )
    result = {
        "status": "stopped" if state["stop"] else "completed", "stop_reason": state["stop"], "steps": trainer.state.global_step, "step0": state["step0"],
        "loss_first": state["losses"][:1], "loss_last": state["losses"][-1:], "grad_norm_max": max(state["grad_norms"], default=None),
        "peak_gb": state["peak_gb"], "lora_B_max_abs": b_max, "wall_s": round(time.time() - t0), "n_trajectories": len(dataset),
    }  # fmt: skip
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print("RESULT", json.dumps(result), flush=True)
    if a.checks:  # the smoke: every check fails loudly
        if not state["losses"] or not all(math.isfinite(x) for x in state["losses"]):
            fail(f"loss not finite or not logged: {state['losses']}")
        if torch.cuda.is_available() and not state["peak_gb"] > 0:
            fail("peak memory not logged")
        if b_max is None or not b_max > 0:
            fail(f"no lora_B is non-zero after the step (max abs {b_max})")
        if state["step0"] is None:
            fail("the step-0 NLL was not logged")
        check_dense()
        check_devices()
        print("SMOKE CHECKS OK", flush=True)
    if state["stop"]:
        fail(f"stopped by a rule: {state['stop']}; no final/ written")
    trainer.save_model(str(out / "final"))
    print("saved", out / "final", flush=True)


if __name__ == "__main__":
    namespace = parser().parse_args()
    if namespace.print_record:
        print_record(namespace)
    else:
        main(namespace)
