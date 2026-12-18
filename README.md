# AgentHarnessLab

**Reproducible cross-harness agent post-training.** A research framework for evaluating, and later training, one model
under several unmodified agent harnesses. Model-, harness- and hardware-agnostic by design.

> **Pre-alpha, research in progress.** Evaluation runs through Harbor with real models and real harnesses (Pi, OpenCode).
> Training runs: GRPO and rejection-sampling fine-tuning (RFT) with LoRA on AMD MI325X. Results so far, including the null
> ones, are in [RESEARCH_PROGRESS.md](docs/reports/RESEARCH_PROGRESS.md); the plan and every amendment are in
> [swe-grpo-run1.md](docs/plans/swe-grpo-run1.md).

## Status

| Capability | Status |
|---|---|
| Config validation, manifests, result schema, reports (JSONL, Parquet, Markdown) | Implemented, CPU-tested |
| Paired comparison with exact sign test, transfer gain and efficiency ratios | Implemented, CPU-tested |
| Local Harbor task loading, content hashing, leakage audit | Implemented, CPU-tested |
| 12 smoke tasks in Harbor format | Verified: oracle 12/12, nop 0/12 on Harbor 0.25.0 and 0.27.0, local Docker ([details](examples/smoke_tasks/README.md)) |
| Harbor runner | Verified: `agentlab eval` gives oracle 12/12 and nop 0/12 on Harbor 0.25.0 and 0.27.0 |
| Pi and OpenCode through Harbor | Wiring status in [COMPATIBILITY.md](docs/COMPATIBILITY.md); Pi and OpenCode v2 ran with a real model |
| Single-harness RL (TRL AsyncGRPO + LoRA, Pi) | Runs. Qwen3.8-27B: S3c (GRPO from the reference adapter) against the reference +4.3 pp on stratum A, CI [0.0, +8.5], short of the pre-registered +5 pp (against base +16.0 pp, most of it the reference adapter's own gain). Qwen4-35B-A3B: `q4-r1` (fresh LoRA, 24 steps) no improvement shown (-0.7 pp, CI [-5.0, +3.9]) |
| Rejection-sampling fine-tuning (RFT, Pi) | Runs; code in `scripts/rl/rft/`. Qwen4 `q4-rft1`: solve rate +2.1 pp on stratum A, CI [-2.8, +7.1] (no improvement shown); tool calls per task -16.4%, CI [-21.5, -11.5]; median input tokens -45%; not "compact" by the pre-registered rule (a fall of at least 20%); the base arm is not time-paired |
| Joint multi-harness RL (Pi + OpenCode) | One run (`joint-g1`, Qwen3.8, 10 steps, stopped on its duration rule); its dev evaluation found no difference from the reference adapter. Not yet run on Qwen4 |
| Cross-harness evaluation (Pi-trained adapter under OpenCode) | Qwen3.8 reference adapter under OpenCode: +4.2 pp over base on 48 tasks, CI [-8.3, +16.7], not significant. Qwen4: not yet run |
| Adapter merging and the full research comparison | Planned, v0.4 |
| Large MoE models | Qwen4-35B-A3B (MoE) trains with LoRA on one MI325X (dense-attention approximation at training time). Qwen3.8-Flash-Next (a different, larger model): serving works, training blocked on its FP8 kernel ([report](docs/reports/flash-next-feasibility.md)); Qwen4-35B-A3B trains because its FP8 weights are dequantised to BF16 at load (Amendment 13 (c)) |
| AMD MI325X / ROCm training | Runs: GRPO and RFT with LoRA on ROCm (no training effect shown on Qwen4 solve rate) |

## Quick start (no GPU, no Docker, no model)

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer.

```bash
git clone https://github.com/tc3oliver/AgentHarnessLab && cd AgentHarnessLab
uv sync
uv run agentlab eval -c configs/experiments/mock_base.yaml
uv run agentlab eval -c configs/experiments/mock_joint.yaml
uv run agentlab compare runs/base runs/joint
```

Each run directory holds `manifest.json`, `results.jsonl` and `report.md`. The numbers are invented from the seed and
every report says so. Add `--overwrite` to run an experiment again.

Control run on real Harbor (Docker, no model, no GPU; expect 12/12, then 0/12):

```bash
uv sync --extra harbor
uv run agentlab eval -c configs/experiments/smoke_oracle.yaml
uv run agentlab eval -c configs/experiments/smoke_nop.yaml
```

Pi and OpenCode against your own endpoint: [EVALUATION_GUIDE.md](docs/EVALUATION_GUIDE.md).

| Command | Does |
|---|---|
| `agentlab eval -c FILE` | run an evaluation with the mock or the Harbor runner |
| `agentlab compare BASE CANDIDATE` | compare two run directories, paired by task |
| `agentlab validate -c FILE` | check a config |
| `agentlab images -c FILE` | build task images with the harness preinstalled ([details](docs/HARNESS_IMAGES.md)) |
| `agentlab audit --train D.yaml --eval D.yaml` | look for train/evaluation leakage in local datasets |
| `agentlab train -c FILE` | validate a training config, then exit with code 3: not implemented |

## Benchmark any model

A model needs only an id and an OpenAI-compatible endpoint. See [docs/quickstart.md](docs/quickstart.md).

```bash
uv run agentlab benchmark list
uv run agentlab benchmark info --suite general-coding
uv run agentlab benchmark run --suite general-coding --profile quick --model MODEL_ID \
  --base-url http://HOST:8000/v1 --harness pi-reference --mode controlled
uv run agentlab benchmark history --suite general-coding
uv run agentlab compare PAST_RUN_NAME NEW_RUN_NAME
```

`compare` refuses runs that differ in suite, profile, tasks, harness or configuration, and says which.

## Research questions

1. Can one LoRA adapter improve Pi and OpenCode at the same time?
2. Does joint multi-harness RL beat per-harness training followed by adapter merging?
3. Can tool calls, tokens, latency and cost per solved task go down?
4. Do the methods carry over to other model generations?

Transfer, merging and small-scale joint RL have been reported before; see [RESEARCH.md](docs/RESEARCH.md) for what is new here.

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [Research](docs/RESEARCH.md) · [Datasets](docs/DATASETS.md) ·
[Experiments](docs/EXPERIMENTS.md) · [Hardware](docs/HARDWARE.md) · [Roadmap](docs/ROADMAP.md) ·
[Evaluation guide](docs/EVALUATION_GUIDE.md) · [Compatibility](docs/COMPATIBILITY.md) ·
[Upstream facts](docs/UPSTREAM.md) · [Decisions](docs/DECISIONS/README.md) · [Issue drafts](docs/issues/README.md)

## License

Code: [Apache-2.0](LICENSE). Models, datasets and other third-party material keep their own licences
([DATASETS.md](docs/DATASETS.md)); none are included in this repository.
