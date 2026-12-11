"""Qwen4-35B-A3B training: plan variant, targets, shell scripts and tree-packing patches (CPU only)."""

import subprocess
from pathlib import Path

import pytest

from agent_harness_lab.training import grpo, qwen4_patch
from agent_harness_lab.training.grpo import QWEN4_LORA_TARGETS, QWEN4_MODEL, Run1

ROOT = Path(__file__).resolve().parents[1]
ENGINE_ARGS = [
    "--logprobs-mode", "processed_logprobs", "--enable-lora", "--max-lora-rank", "32", "--max-loras", "4",
    "--max-model-len", "32768", "--trust-remote-code",
]  # fmt: skip


def test_the_default_model_keeps_the_pre_registered_plan() -> None:
    assert grpo.run1_from_env({}) == (Run1(), {})
    assert grpo.run1_from_env({"MODEL": "", "MODEL_DIR": "/x"}) == (Run1(), {})
    assert grpo.run1_from_env({"MODEL": Run1().model}) == (Run1(), {})
    assert Run1().trust_remote_code is False and Run1().attention_backend == "ROCM_AITER_FA"


def test_the_qwen4_plan_changes_model_targets_context_and_loading() -> None:
    plan, overrides = grpo.run1_from_env({"MODEL": QWEN4_MODEL})
    assert overrides == {}  # a model is not an S0 override
    assert plan.model == QWEN4_MODEL and plan.max_context == 32768
    assert plan.lora_targets == QWEN4_LORA_TARGETS and plan.trust_remote_code
    assert plan.attention_backend is None
    assert plan.lora_rank == Run1().lora_rank and plan.num_generations == Run1().num_generations
    assert grpo.run1_from_env({"MODEL": QWEN4_MODEL, "MAX_STEPS": "3"})[1] == {"max_steps": 3}
    with pytest.raises(ValueError, match="MODEL must be"):
        grpo.run1_from_env({"MODEL": "Qwen/Qwen2-0.5B"})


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
    plan = grpo.run1_from_env({"MODEL": QWEN4_MODEL})[0]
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
    assert '--model "${MODEL:-Qwen/Qwen3.8-27B}"' in env_server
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
            "MODEL": "other/model",
        },
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert result.returncode == 2 and "is not served by this script" in result.stderr


def test_the_trainer_script_builds_the_qwen4_pieces_from_the_plan() -> None:
    text = (ROOT / "scripts/rl/grpo_swe.py").read_text()
    assert "qwen4_patch.apply()" in text and "RUN.model == QWEN4_MODEL" in text
    assert 'AutoTokenizer.from_pretrained("/model", trust_remote_code=RUN.trust_remote_code)' in text
    assert "trust_remote_code=RUN.trust_remote_code,\n        **RUN.trl_args()" in text


def test_the_indexer_is_skipped_in_a_tree_packed_forward_or_without_a_mask() -> None:
    calls = []

    def original(self, *args, **kwargs):
        calls.append(kwargs)
        return "topk"

    forward = qwen4_patch._skip_indexer(original)
    assert forward(None, hidden_states=1, attention_mask=None) is None and calls == []
    assert forward(None, hidden_states=1) is None  # not passed at all
    assert forward(None, hidden_states=1, attention_mask="mask") == "topk" and len(calls) == 1
    assert forward(None, hidden_states=1, attention_mask="mask", tree_kv_index=[0]) is None  # tree-packed
    assert len(calls) == 1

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
