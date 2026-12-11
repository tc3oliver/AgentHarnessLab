"""Qwen4-35B-A3B training: plan variant, targets, shell scripts and tree-packing patches (CPU only)."""

import contextlib
import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from agent_harness_lab.training import grpo, qwen4_patch
from agent_harness_lab.training.grpo import QWEN4_LORA_TARGETS, QWEN4_MODEL, Run1

ROOT = Path(__file__).resolve().parents[1]
ENGINE_ARGS = [
    "--logprobs-mode", "processed_logprobs", "--enable-lora", "--max-lora-rank", "32", "--max-loras", "4",
    "--max-model-len", "32768", "--trust-remote-code",
]  # fmt: skip


@pytest.fixture(autouse=True)
def _undo_patches() -> Iterator[None]:
    yield
    qwen4_patch.restore()
    qwen4_patch.restore_layer_types()


def test_the_default_model_keeps_the_pre_registered_plan() -> None:
    assert grpo.run1_from_env({}) == (Run1(), {})
    assert grpo.run1_from_env({"AGENTLAB_MODEL": "", "MODEL_DIR": "/x"}) == (Run1(), {})
    assert grpo.run1_from_env({"AGENTLAB_MODEL": Run1().model}) == (Run1(), {})
    assert grpo.run1_from_env({"MODEL": QWEN4_MODEL}) == (Run1(), {})  # a stray MODEL means nothing
    assert Run1().trust_remote_code is False and Run1().attention_backend == "ROCM_AITER_FA"


def test_the_qwen4_plan_changes_model_targets_context_and_loading() -> None:
    plan, overrides = grpo.run1_from_env({"AGENTLAB_MODEL": QWEN4_MODEL})
    assert overrides == {}  # a model is not an S0 override
    assert plan.model == QWEN4_MODEL and plan.max_context == 32768
    assert plan.lora_targets == QWEN4_LORA_TARGETS and plan.trust_remote_code
    assert plan.attention_backend is None
    assert plan.lora_rank == Run1().lora_rank and plan.num_generations == Run1().num_generations
    assert grpo.run1_from_env({"AGENTLAB_MODEL": QWEN4_MODEL, "MAX_STEPS": "3"})[1] == {"max_steps": 3}
    with pytest.raises(ValueError, match="AGENTLAB_MODEL must be"):
        grpo.run1_from_env({"AGENTLAB_MODEL": "Qwen/Qwen2-0.5B"})


def peft_matches(target: str, module: str) -> bool:
    """PEFT's rule for a list of names: the whole name, or a suffix that starts at a module boundary."""
    return module == target or module.endswith("." + target)


def test_the_qwen4_targets_hit_only_the_language_models_projections() -> None:
    layer = "model.language_model.layers"
    hit = [
        f"{layer}.3.self_attn.q_proj", f"{layer}.3.self_attn.k_proj", f"{layer}.3.self_attn.v_proj",
        f"{layer}.3.self_attn.o_proj", f"{layer}.0.linear_attn.in_proj_qkv",
        f"{layer}.0.linear_attn.in_proj_z",
        f"{layer}.0.linear_attn.out_proj", f"{layer}.0.mlp.shared_expert.gate_proj",
        f"{layer}.0.mlp.shared_expert.up_proj", f"{layer}.39.mlp.shared_expert.down_proj",
    ]  # fmt: skip
    miss = [
        f"{layer}.3.self_attn.indexer.index_qk_proj", f"{layer}.0.linear_attn.in_proj_b",
        f"{layer}.0.linear_attn.in_proj_a", f"{layer}.0.mlp.gate", f"{layer}.0.mlp.shared_expert_gate",
        f"{layer}.0.mlp.experts", "model.visual.blocks.0.attn.qkv", "model.visual.blocks.0.attn.proj",
        "model.visual.blocks.0.mlp.linear_fc1", "lm_head", f"{layer}.2.ple.key_proj",
        f"{layer}.2.ple.value_proj",
    ]  # fmt: skip
    for name in hit:
        assert any(peft_matches(t, name) for t in QWEN4_LORA_TARGETS), name
    for name in miss:
        assert not any(peft_matches(t, name) for t in QWEN4_LORA_TARGETS), name


def test_the_qwen4_adapter_check_and_engine_check_follow_the_plan() -> None:
    plan = grpo.run1_from_env({"AGENTLAB_MODEL": QWEN4_MODEL})[0]
    config = {
        "peft_type": "LORA",
        "r": 32,
        "lora_alpha": 64,
        "bias": "none",
        "target_modules": list(QWEN4_LORA_TARGETS),
    }
    assert grpo.init_adapter_problems(config, plan) == []
    assert grpo.init_adapter_problems(config)  # the Qwen3.8 plan refuses it
    assert grpo.serving_problems(ENGINE_ARGS, plan) == []
    assert grpo.serving_problems(ENGINE_ARGS)  # 32768 and no attention backend are not the Qwen3.8 plan
    assert any("--trust-remote-code" in p for p in grpo.serving_problems(ENGINE_ARGS[:-1], plan))
    assert any(
        "--max-model-len" in p
        for p in grpo.serving_problems([*ENGINE_ARGS[:-3], "--max-model-len", "65536"], plan)
    )
    qwen38 = [*ENGINE_ARGS[:-3], "--max-model-len", "65536", "--attention-backend", "ROCM_AITER_FA"]
    assert grpo.serving_problems(qwen38) == []  # unchanged for the default plan


def test_the_shell_scripts_switch_on_model_and_keep_the_default() -> None:
    train = (ROOT / "scripts/rl/run_grpo_swe.sh").read_text()
    assert "agentlab-trainer:trl1.19.0-openenv0.14.0-tf5.27.0" in train and "USE_HUB_KERNELS=NO" in train
    assert "IMAGE=agentlab-trainer:trl1.19.0-openenv0.14.0;" in train  # the default image stays
    assert '--entrypoint timeout "$IMAGE"' in train and "run1_from_env(os.environ)[0]" in train
    serve = (ROOT / "scripts/serve_vllm_rocm.sh").read_text()
    assert "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True" in serve  # LORA_DIR turns it on for every model
    assert "--tool-call-parser qwen4 --reasoning-parser qwen4" in serve and "--trust-remote-code" in serve
    assert "--served-model-name Qwen/Qwen3.8-27B" not in serve and "SERVED=Qwen/Qwen3.8-27B" in serve
    env_server = (ROOT / "scripts/rl/serve_openenv.sh").read_text()
    assert '--model "${AGENTLAB_MODEL:-Qwen/Qwen3.8-27B}"' in env_server
    dockerfile = (ROOT / "scripts/rl/Dockerfile.trainer-qwen4").read_text()
    assert "transformers==5.27.0" in dockerfile and dockerfile.startswith("#")
    for script in ("scripts/rl/run_grpo_swe.sh", "scripts/serve_vllm_rocm.sh", "scripts/rl/serve_openenv.sh"):
        check = subprocess.run(["bash", "-n", str(ROOT / script)], check=False)  # noqa: S603, S607
        assert check.returncode == 0, script


def test_serve_script_refuses_an_unknown_model(tmp_path: Path) -> None:
    result = subprocess.run(  # noqa: S603
        ["bash", str(ROOT / "scripts/serve_vllm_rocm.sh")],  # noqa: S607
        env={
            "PATH": "/usr/bin:/bin", "VLLM_API_KEY": "k", "MODEL_DIR": str(tmp_path), "RENDER": "renderD0",
            "AGENTLAB_MODEL": "other/model",
        },
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert result.returncode == 2 and "is not served by this script" in result.stderr


def test_the_trainer_script_builds_the_qwen4_pieces_from_the_plan() -> None:
    text = (ROOT / "scripts/rl/grpo_swe.py").read_text()
    assert "qwen4_patch.apply()" in text and "RUN.model == QWEN4_MODEL" in text
    assert "qwen4_patch.with_tree_layer_types(ag.create_model_from_path)" in text
    assert "finally:\n        qwen4_patch.restore_layer_types()" in text
    # the default path passes nothing new to the tokenizer or TRL's config
    assert '{"trust_remote_code": True} if RUN.trust_remote_code else {}' in text
    assert '"model_init_kwargs": MODEL_INIT_KWARGS}' in text and "if RUN.trust_remote_code" in text


def test_the_indexer_is_skipped_in_a_tree_packed_forward_only() -> None:
    calls = []

    def original(self, *args, **kwargs):
        calls.append(kwargs)
        return "topk"

    forward = qwen4_patch._skip_indexer(original)
    assert forward(None, hidden_states=1, attention_mask="mask") == "topk" and len(calls) == 1
    assert forward(None, hidden_states=1, attention_mask="mask", tree_kv_index=[0]) is None  # tree-packed
    assert forward(None, hidden_states=1, attention_mask=None, tree_kv_index=[0]) is None
    assert len(calls) == 1
    # no tree keywords, no mask (a padding-free batch): the indexer is not ours to skip
    assert forward(None, hidden_states=1, attention_mask=None) == "topk" and len(calls) == 2

    built = qwen4_patch._topk_mask(lambda config, *, topk_indices, **kw: ("mask", topk_indices))
    assert built("config", topk_indices=None, query_states=1, kv_length=2) is None
    assert built("config", topk_indices=[1], query_states=1, kv_length=2) == ("mask", [1])


def test_ple_context_across_segments_is_counted_and_logged_sparsely(monkeypatch: pytest.MonkeyPatch) -> None:
    qwen4_patch.Stats.reset()
    monkeypatch.setattr(qwen4_patch, "LOG_EVERY", 3)
    logged = [qwen4_patch.Stats.record(segments, ngram_size=3) for segments in (1, 4, 2, 5)]
    assert logged == [True, False, True, False]  # the first forward, then every third
    stats = qwen4_patch.Stats
    assert (stats.forwards, stats.segment_boundaries, stats.context_tokens) == (
        4,
        8,
        16,
    )  # 0 + 3 + 1 + 4 boundaries, 2 ids each
    assert "16 tokens" in stats.line()
    stats.reset()
    assert stats.line().endswith("(0.0 per forward)")


def tree_reference(lengths: list[int], parents: list[int], width: int, dilation: int) -> list[list[int]]:
    """Per packed token, positions `dilation` apart along its root path, -1 before the root."""
    starts = [sum(lengths[:i]) for i in range(len(lengths))]
    rows = []
    for segment, length in enumerate(lengths):
        chain, node = [], segment
        while node != -1:
            chain.append(node)
            node = parents[node]
        for offset in range(length):
            path = [
                p for node in reversed(chain[1:]) for p in range(starts[node], starts[node] + lengths[node])
            ]
            path += list(range(starts[segment], starts[segment] + offset + 1))
            rows.append([path[-1 - k * dilation] if k * dilation < len(path) else -1 for k in range(width)])
    return rows


@pytest.mark.parametrize("dilation", [1, 3])
def test_tree_conv_sources_follow_the_root_path_with_dilation(dilation: int) -> None:
    torch = pytest.importorskip("torch")
    lengths, parents = (
        [7, 4, 5, 2],
        [-1, 0, 0, 1],
    )  # segments 1 and 2 continue segment 0; segment 3 continues 1
    cu = torch.tensor([0, 7, 11, 16, 18])
    sources = qwen4_patch.tree_conv_sources(cu, torch.tensor(parents), 18, 4, dilation)
    assert sources.tolist() == tree_reference(lengths, parents, 4, dilation)
    # a root-only row is the plain causal dilated convolution
    plain = qwen4_patch.tree_conv_sources(torch.tensor([0, 9]), torch.tensor([-1]), 9, 4, dilation)
    assert plain.tolist() == tree_reference([9], [-1], 4, dilation)


def test_tree_conv_sources_compute_the_dilated_convolution() -> None:
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(1, 6, 20, generator=generator)
    weight = torch.randn(6, 4, generator=generator)
    sources = qwen4_patch.tree_conv_sources(torch.tensor([0, 20]), torch.tensor([-1]), 20, 4, 3).long()
    gathered = torch.stack(
        [torch.where(sources[:, k] >= 0, x[0][:, sources[:, k].clamp(min=0)], 0.0) for k in range(4)], -1
    )
    ours = (gathered * weight.flip(-1)[:, None, :]).sum(
        -1
    )  # tap 0 is the current token, which is the kernel's last weight
    padded = torch.nn.functional.pad(x, ((4 - 1) * 3, 0))
    expected = torch.nn.functional.conv1d(padded, weight[:, None, :], groups=6, dilation=3)[0]
    assert torch.allclose(ours, expected, atol=1e-5)


def test_apply_patches_the_transformers_classes_once() -> None:
    pytest.importorskip("torch")
    modeling = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    qwen4_patch.apply()
    first = modeling.Qwen4MoeTextQSAIndexer.forward
    qwen4_patch.apply()
    assert modeling.Qwen4MoeTextQSAIndexer.forward is first
    assert modeling.build_attention_mask_from_topk(None, topk_indices=None) is None


def test_chat_template_switch_follows_the_model_and_the_engine() -> None:
    assert Run1().trl_args()["chat_template_kwargs"] == {"enable_thinking": False}
    qwen4 = grpo.run1_from_env({"AGENTLAB_MODEL": QWEN4_MODEL})[0]
    assert qwen4.trl_args()["chat_template_kwargs"] == {"reasoning_effort": "off"}  # the engine's default
    serve = (ROOT / "scripts/serve_vllm_rocm.sh").read_text()
    assert '{"reasoning_effort": "off"}' in serve


def test_both_reasoning_switches_render_the_same_qwen4_prompt() -> None:
    directory = os.environ.get("AGENTLAB_QWEN4_TOKENIZER")
    transformers = pytest.importorskip("transformers")
    if not directory:
        pytest.skip("AGENTLAB_QWEN4_TOKENIZER (a Qwen4 checkpoint directory) is not set")
    tokenizer = transformers.AutoTokenizer.from_pretrained(directory, trust_remote_code=True)
    chat = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]
    off = tokenizer.apply_chat_template(
        chat, add_generation_prompt=True, tokenize=False, reasoning_effort="off"
    )
    legacy = tokenizer.apply_chat_template(
        chat, add_generation_prompt=True, tokenize=False, enable_thinking=False
    )
    assert off == legacy


def test_model_init_kwargs_dequantize_an_fp8_checkpoint_keeping_its_settings() -> None:
    pytest.importorskip("transformers")
    assert qwen4_patch.model_init_kwargs({"model_type": "qwen4_moe"}) == {}
    assert qwen4_patch.model_init_kwargs({"quantization_config": {"quant_method": "gptq"}}) == {}
    kept = ["lm_head", "model.language_model.layers.0.linear_attn.in_proj_qkv"]
    fp8 = {
        "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128],
        "modules_to_not_convert": kept,
    }  # fmt: skip
    quantization = qwen4_patch.model_init_kwargs({"quantization_config": fp8})["quantization_config"]
    assert quantization.dequantize is True and list(quantization.weight_block_size) == [128, 128]
    assert quantization.modules_to_not_convert == fp8["modules_to_not_convert"]
    assert quantization.activation_scheme == "dynamic"


def test_tree_conv_sources_of_a_padded_row_give_padding_only_itself() -> None:
    torch = pytest.importorskip("torch")
    cu, parents = torch.tensor([0, 5, 8]), torch.tensor([-1, 0])
    sources = qwen4_patch.tree_conv_sources(cu, parents, 12, 4, 3)
    assert sources[:8].tolist() == tree_reference([5, 3], [-1, 0], 4, 3)
    assert sources[8:].tolist() == [[t, -1, -1, -1] for t in range(8, 12)]


def test_default_engine_command_is_unchanged(tmp_path: Path) -> None:
    default = run_serve(tmp_path / "a", {})
    assert default[default.index("run") :] == EXPECTED_QWEN38_RUN
    adapters = run_serve(tmp_path / "b", {"LORA_DIR": "/l", "BRIDGE": "0", "PORT": "8110"})
    assert adapters[
        adapters.index("-v", adapters.index("/m:/model:ro")) : adapters.index(
            "-v", adapters.index("/m:/model:ro")
        )
        + 4
    ]
    assert "172.17.0.1:8110:8000" not in adapters
    qwen4 = run_serve(tmp_path / "c", {"AGENTLAB_MODEL": QWEN4_MODEL, "LORA_DIR": "/l"})
    assert (
        "--trust-remote-code" in qwen4
        and "VLLM_ROCM_USE_AITER=1" in qwen4
        and "--language-model-only" not in qwen4
    )
    assert qwen4[qwen4.index("--served-model-name") + 1] == QWEN4_MODEL


EXPECTED_QWEN38_RUN = [
    "run", "-d", "--name", "agentlab-vllm", "--device", "/dev/kfd", "--device", "/dev/dri/renderD0",
    "--group-add", "7",
    "--group-add", "7", "--security-opt", "no-new-privileges", "--shm-size", "16g", "--memory", "200g",
    "-p", "127.0.0.1:8100:8000", "-p", "172.17.0.1:8100:8000", "-e", "VLLM_API_KEY", "-e", "HF_HUB_OFFLINE=1",
    "-e", "OMP_NUM_THREADS=8", "-v", "/m:/model:ro",
    "vllm/vllm-openai-rocm@sha256:4fcd39b758b660c4e9c345c021e2ea8f0ccdb31e3c32507d676cc3005ae83fba", "/model",
    "--served-model-name", "Qwen/Qwen3.8-27B", "--host", "0.0.0.0", "--port", "8000", "--language-model-only",  # noqa: S104
    "--max-model-len", "131072", "--gpu-memory-utilization", "0.85", "--enable-prefix-caching",
    "--mamba-cache-mode", "align", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml",
    "--reasoning-parser", "qwen3", "--default-chat-template-kwargs", '{"enable_thinking": false}',
    "--override-generation-config", '{"temperature": 0.8, "top_p": 1.0}', "--enable-log-requests",
]  # fmt: skip  # what scripts/serve_vllm_rocm.sh passed to `docker` before the Qwen4 option existed


def run_serve(tmp: Path, env: dict[str, str]) -> list[str]:
    """Run serve_vllm_rocm.sh on a fake sysfs and a fake `docker` that prints its arguments, one per line."""
    pci = tmp / "pci" / "0000:00:00.0"
    drm = tmp / "drm" / "renderD0"
    pci.mkdir(parents=True)
    drm.mkdir(parents=True)
    (pci / "mem_info_vram_used").write_text("0\n")
    (drm / "device").symlink_to(pci)
    script = tmp / "serve.sh"
    text = (ROOT / "scripts/serve_vllm_rocm.sh").read_text()
    script.write_text(
        text.replace("/sys/class/drm", str(tmp / "drm")).replace("/sys/bus/pci/devices", str(tmp / "pci"))
    )
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text('#!/bin/sh\nfor a in "$@"; do echo "$a"; done\n')
    (bin_dir / "getent").write_text('#!/bin/sh\necho "g:x:7:"\n')
    for tool in bin_dir.iterdir():
        tool.chmod(0o755)
    base = {"PATH": f"{bin_dir}:/usr/bin:/bin", "VLLM_API_KEY": "k", "MODEL_DIR": "/m", "RENDER": "renderD0"}
    result = subprocess.run(  # noqa: S603
        ["bash", str(script)],  # noqa: S607
        env={**base, **env}, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


@pytest.fixture(scope="module")
def tiny() -> Any:
    """A small random Qwen4: 3 linear-attention layers, 1 full-attention layer, PLE after layer 1."""
    pytest.importorskip("torch")
    modeling = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    config = pytest.importorskip("transformers.models.qwen4_moe.configuration_qwen4_moe")
    text = {
        "num_hidden_layers": 4, "hidden_size": 64,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "vocab_size": 1000, "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32, "ple_embed_dim": 64, "ngram_vocab_size_base": 1000,
        "ple_layer_ids": [2], "eos_token_id": 1, "bos_token_id": 1,
    }  # fmt: skip
    vision = {"depth": 1, "hidden_size": 32, "num_heads": 2, "intermediate_size": 32, "out_hidden_size": 64}
    return modeling.Qwen4MoeForConditionalGeneration(
        config.Qwen4MoeConfig(text_config=text, vision_config=vision)
    ).eval()


def ple_layer(model: Any) -> Any:
    return next(layer.ple for layer in model.model.language_model.layers if layer.ple is not None)


@contextlib.contextmanager
def patched() -> Iterator[None]:
    qwen4_patch.apply()
    try:
        yield
    finally:
        qwen4_patch.restore()


def reference_tree_conv(
    x: Any, weight: Any, bias: Any, activation: Any, dilation: int = 1, **tree: Any
) -> Any:
    """`tree_causal_conv1d_dilated` on CPU: gather the taps along the path, weigh, activate."""
    import torch

    sources = qwen4_patch.tree_conv_sources(
        tree["tree_cu_seqlens_q"], tree["tree_segment_parents"], x.shape[-1], weight.shape[-1], dilation
    ).long()
    out = 0
    for k in range(weight.shape[-1]):
        taps = torch.where(sources[:, k] >= 0, x[0][:, sources[:, k].clamp(min=0)], 0.0)
        out = out + taps * weight[:, weight.shape[-1] - 1 - k, None]
    return torch.nn.functional.silu(out)[None]


def tree_kwargs(lengths: list[int], parents: list[int]) -> dict[str, Any]:
    import torch

    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    return {
        "tree_cu_seqlens_q": torch.tensor(cu, dtype=torch.int32),
        "tree_segment_parents": torch.tensor(parents, dtype=torch.int32),
        "tree_kv_index": torch.arange(cu[-1]),
    }


def test_the_ple_convolution_follows_the_tree_path_with_its_dilation(
    tiny: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    ple = ple_layer(tiny)
    assert ple.conv1d.dilation[0] == 3
    x = torch.randn(1, 11, ple.conv1d.in_channels, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        whole = ple._short_conv(x, None)  # one sequence, the stock dilated causal convolution
        monkeypatch.setattr(qwen4_patch, "tree_causal_conv1d_dilated", reference_tree_conv)
        with patched():
            root = ple._short_conv(x[:, :6], None, **tree_kwargs([6], [-1]))
            child = ple._short_conv(x, None, **tree_kwargs([6, 5], [-1, 0]))
    assert torch.allclose(root, whole[:, :6], atol=1e-5)
    assert torch.allclose(child, whole, atol=1e-5)  # the child segment sees its parent's tokens, 3 apart
    with torch.no_grad():
        siblings = ple._short_conv(torch.cat([x[:, :6], x[:, 6:]], 1), None)  # no tree keywords: stock path
    assert torch.allclose(siblings, whole, atol=1e-6)


def test_the_ngram_forward_counts_segment_boundaries_and_changes_nothing(tiny: Any) -> None:
    import torch

    ngram = ple_layer(tiny).ple_embedding
    ids = torch.randint(2, 1000, (1, 10), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        before = ngram(ids, None)
        qwen4_patch.Stats.reset()
        with patched():
            plain = ngram(ids, None)
            assert qwen4_patch.Stats.forwards == 0  # no tree keywords: not counted
            counted = ngram(ids, None, **tree_kwargs([4, 3, 3], [-1, 0, 0]))
    assert torch.equal(before, plain) and torch.equal(before, counted)
    stats = qwen4_patch.Stats
    assert (stats.forwards, stats.segment_boundaries, stats.context_tokens) == (1, 2, 4)
    stats.reset()


def test_restore_puts_the_original_methods_back(tiny: Any) -> None:
    from transformers.models.qwen4_moe import modeling_qwen4_moe as modeling

    index = modeling.Qwen4MoeTextQSAIndexer.forward
    mask = modeling.build_attention_mask_from_topk
    with patched():
        assert modeling.Qwen4MoeTextQSAIndexer.forward is not index
        qwen4_patch.apply()  # twice: still one layer of wrapping
    assert (
        modeling.Qwen4MoeTextQSAIndexer.forward is index and modeling.build_attention_mask_from_topk is mask
    )


def test_the_lora_targets_hit_exactly_the_language_models_projections(tiny: Any) -> None:
    import torch

    hit = [
        name
        for name, module in tiny.named_modules()
        if any(peft_matches(target, name) for target in QWEN4_LORA_TARGETS)
    ]
    layer = "model.language_model.layers"
    expected = {f"{layer}.{i}.mlp.shared_expert.{p}_proj" for i in range(4) for p in ("gate", "up", "down")}
    expected |= {
        f"{layer}.{i}.linear_attn.{p}" for i in range(3) for p in ("in_proj_qkv", "in_proj_z", "out_proj")
    }
    expected |= {f"{layer}.3.self_attn.{p}_proj" for p in "qkvo"}
    assert set(hit) == expected and len(hit) == len(expected)
    assert all(isinstance(tiny.get_submodule(name), torch.nn.Linear) for name in hit)
    names = [name for name, _ in tiny.named_modules()]
    assert any("visual" in n for n in names) and not any(
        "mtp" in n for n in names
    )  # the vision tower exists, unhit
    assert not any(w in h for h in hit for w in ("visual", "mtp", "experts", "indexer"))
    assert not any(h.endswith((".mlp.gate", "shared_expert_gate")) for h in hit)  # the routers


def test_trl_accepts_the_layer_types_while_the_trainer_is_built(tiny: Any) -> None:
    allowed = {"full_attention", "sliding_attention", "moe", "mlp"}  # TRL 1.19.0's tree-packing check
    text = tiny.config.get_text_config()
    original = list(text.layer_types)
    assert set(original) - allowed == {
        "linear_attention",
        "indexed_attention",
    }  # refused: not a tree-packable mix
    model = qwen4_patch.with_tree_layer_types(lambda: tiny)()
    assert model is tiny and set(text.layer_types) - allowed == {
        "linear_attention"
    }  # TRL's `{"linear_attention"}` case
    qwen4_patch.restore_layer_types()
    assert text.layer_types == original


@pytest.mark.gpu
def test_the_tree_convolution_kernel_with_dilation_matches_the_reference() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    lengths, parents, pad = [37, 21, 30, 12], [-1, 0, 0, 1], 9
    tree = {k: v.cuda() for k, v in tree_kwargs(lengths, parents).items()}
    n = sum(lengths) + pad
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(1, 128, n, generator=generator).cuda().bfloat16()
    weight = torch.randn(128, 4, generator=generator).cuda().bfloat16()
    for dilation in (1, 3):
        out = qwen4_patch.tree_causal_conv1d_dilated(x, weight, None, "silu", dilation, **tree)
        expected = reference_tree_conv(x.float(), weight.float(), None, "silu", dilation, **tree)
        assert out.shape == x.shape
        real = slice(0, sum(lengths))  # padding tokens only see themselves; their output is not used
        assert torch.allclose(out[..., real].float(), expected[..., real], atol=0.05, rtol=0.05), dilation


def test_a_tiny_fp8_checkpoint_loads_as_bf16_through_model_init_kwargs(tmp_path: Path) -> None:
    """The real path: an FP8 checkpoint with block scales, loaded with the keywords the trainer passes."""
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    modeling = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    config = pytest.importorskip("transformers.models.qwen4_moe.configuration_qwen4_moe")
    text = {
        "num_hidden_layers": 3, "hidden_size": 128,
        "layer_types": ["linear_attention"] * 2 + ["full_attention"],
        "vocab_size": 1000, "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 128, "ple_embed_dim": 64, "ngram_vocab_size_base": 1000,
        "ple_layer_ids": [2], "eos_token_id": 1, "bos_token_id": 1, "num_attention_heads": 2,
        "num_key_value_heads": 1,
    }  # fmt: skip
    vision = {"depth": 1, "hidden_size": 32, "num_heads": 2, "intermediate_size": 32, "out_hidden_size": 128}
    torch.manual_seed(0)
    model = modeling.Qwen4MoeForConditionalGeneration(
        config.Qwen4MoeConfig(text_config=text, vision_config=vision)
    )
    model = model.to(torch.bfloat16)
    model.save_pretrained(tmp_path)
    state = safetensors_torch.load_file(str(tmp_path / "model.safetensors"))
    packed, converted = {}, []
    for key, value in state.items():
        projection = (
            "shared_expert.",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
        )
        if key.endswith(".weight") and ".language_model." in key and any(p in key for p in projection):
            out, inside = value.shape
            blocks = value.float().reshape(out // 128, 128, inside // 128, 128)
            scale = (blocks.abs().amax((1, 3)) / 448.0).clamp(min=1e-12)
            packed[key] = (blocks / scale[:, None, :, None]).reshape(out, inside).to(torch.float8_e4m3fn)
            packed[key.removesuffix(".weight") + ".weight_scale_inv"] = scale
            converted.append(key.removesuffix(".weight"))
        else:
            packed[key] = value
    safetensors_torch.save_file(packed, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    quantization = {
        "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128],
        "modules_to_not_convert": [n for n, _ in model.named_modules() if n and n not in converted],
    }  # fmt: skip
    saved = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**saved, "quantization_config": quantization}))
    kwargs = qwen4_patch.model_init_kwargs(json.loads((tmp_path / "config.json").read_text()))
    loaded = modeling.Qwen4MoeForConditionalGeneration.from_pretrained(
        tmp_path, dtype=torch.bfloat16, device_map=None, **kwargs
    )
    reference = model.model.language_model.layers[2].self_attn.q_proj.weight.float()
    weight = loaded.model.language_model.layers[2].self_attn.q_proj.weight
    assert {p.dtype for p in loaded.parameters()} == {torch.bfloat16}
    assert (weight.float() - reference).abs().max() / reference.abs().max() < 0.1  # FP8 rounding only
