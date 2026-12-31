# AgentHarnessLab

**Reproducible cross-harness agent post-training.** A research framework for evaluating, and later training, one model
under several unmodified agent harnesses. Model-, harness- and hardware-agnostic by design.

> **Pre-alpha, research in progress.** Evaluation runs through Harbor with real models and real harnesses (Pi, OpenCode).
> Training runs: GRPO and rejection-sampling fine-tuning (RFT) with LoRA on AMD MI325X. Results so far, including the null
> ones, are summarised in [RESEARCH_SUMMARY.md](docs/reports/RESEARCH_SUMMARY.md) (this round is closed; resuming is sized in [NEXT_STEPS.md](docs/reports/NEXT_STEPS.md)) and logged in [RESEARCH_PROGRESS.md](docs/reports/RESEARCH_PROGRESS.md); the plan and every amendment are in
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
| Joint multi-harness RL (Pi + OpenCode) | One Qwen3.8 run (`joint-g1`, 10 steps, stopped on its duration rule) found no difference from the reference adapter. Qwen4 RQ2: a jointly trained adapter (`q4-joint1`) against the weight merge of a Pi adapter and an OpenCode adapter (`q4-merge1`): +7.9 pp on Pi stratum A, CI [+1.4, +14.3] (joint better shown); -2.1 pp on 48 OpenCode tasks, CI [-8.3, +4.2] (no difference shown); by the pre-registered rule, joint training better than the merge, resting on dask/dask only: on a second Pi stratum (63 tasks in 5 other repositories, 2 attempts) the difference was +0.8 pp, CI [-3.2, +4.8], not replicated. Against Qwen4 base the joint adapter shows no difference on either harness (Pi +2.8 pp, CI [-2.8, +8.9]; OpenCode 15 against 16 of 48). One attempt per task, one repository for Pi, a small OpenCode training set (157 rows, 59 tasks), and the two adapters also differ in rank |
| Cross-harness evaluation (Pi-trained adapter under OpenCode) | Qwen3.8 reference adapter under OpenCode: +4.2 pp over base on 48 tasks, CI [-8.3, +16.7], not significant. Qwen4 `q4-rft1` (Pi-trained) under OpenCode: -8.3 pp, CI [-16.7, -2.1], 4 tasks lost and none gained (sign test p = 0.125); fewer calls per trial (median); cost per solved task not lower. No transfer gain shown on Qwen4 |
| Adapter merging and the full research comparison | Merging tool in `scripts/rl/rft/merge_lora.py`; first comparison above (RQ2, Qwen4): joint better shown on Pi stratum A (dask/dask only) and not replicated on stratum B (+0.8 pp, CI [-3.2, +4.8]), no difference shown on OpenCode. Against base the merge shows no difference in solve rate on either harness; its cost per solved task on OpenCode is above base's in a comparison that is not time-paired and has heavy-tailed trials. The full comparison across more models and repeats is planned, v0.4 |
| Firmware benchmarks (BMC, EDK II, coreboot, U-Boot, Zephyr, plus synthetic libpldm tasks) | 139 tasks, graded in a fresh container. Controls on Harbor 0.27.0: reference solutions 139/139, no-op and attack trials 0/49. Host-side tests only, no hardware. No model baseline on the current tasks yet ([details](benchmarks/firmware/README.md)) |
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
# Terminal-Bench needs an open sandbox network and is its own suite: --suite terminal-bench-only
uv run agentlab compare PAST_RUN_NAME NEW_RUN_NAME
```

`compare` refuses runs that differ in suite, profile, tasks, harness or configuration, and says which.
Baselines use `--harness pi-reference` (Pi 1.5.2) so that they compare with each other.

Reproducibility of the general-coding benchmarks:

- Task lists are pinned by commit and by `tasks_hash` per profile. SWE-bench Multilingual tasks build `FROM`
  a mutable `:latest` image; `benchmarks/locks/swebench-multilingual.yaml` holds its digest for the smoke and
  quick tasks, `benchmark run` refuses to start when the tag points at another digest and records the digests in the
  manifest, and `compare` warns when two runs used other digests. Tasks outside smoke and quick are not pinned.
- Residual limits of the SWE-bench Multilingual verifier layer (`verifier_prep: uv-offline`): the uv cache is
  writable by the agent (it is root in the container), so an agent could break the verifier's environment; such
  a trial prints no result and is a `verifier_error`, which `pass@1` leaves out and `strict` counts as a failure
  (both are shown). The dependencies of the layer's own packages are resolved when the image is built, not
  pinned beforehand; the `task_images` hash in the manifest shows when an image changed.
- Quick profiles are chosen by a fixed rule (strata by category or language, hash order), never by looking at
  a model's results. A task the rule picked is replaced by the next task of its stratum when it fails a control or
  a validity check. Terminal-Bench 2.1: `build-cython-ext`, `qemu-alpine-ssh`, `qemu-startup` and
  `torch-pipeline-parallelism` failed the oracle control on Harbor 0.27.0 in our sandbox. SWE-bench Multilingual:
  `apache__druid-15402`, `apache__lucene-12626`, `briannesbitt__carbon-2813` and `caddyserver__caddy-4943` need
  the network at test time (environmental criterion: tasks that fetch dependencies when the verifier runs are
  dropped, which favours vendored dependencies, so the quick list is not repository-balanced and Java is lombok
  only); `jekyll__jekyll-8761` fails the validity rule. Validity rule (applied to all 300 tasks, see
  `agent_harness_lab/benchmark/validity.py`): a task is excluded when a FAIL_TO_PASS test name appears in the gold
  patch but not in the test patch, because an agent could only pass it by guessing the name (a heuristic on names: it cannot judge derived names and its recall on real invalid tasks is not measured, see the catalog notes); it flags
  `jekyll__jekyll-8761` and `jekyll__jekyll-8771`, excluded from every profile via `exclude_task_names`.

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
