# AgentHarnessLab

**Reproducible cross-harness agent post-training.** A research framework for evaluating, and later training, one model
under several unmodified agent harnesses. Model-, harness- and hardware-agnostic by design.

> **Pre-alpha.** Evaluations run through a *mock* runner or through Harbor. The Harbor path is verified with control
> agents and with real harnesses against a *scripted* endpoint. A real model has run only on the
> smoke tasks ([report](docs/reports/overnight-development.md)), and nothing trains.

## Status

| Capability | Status |
|---|---|
| Config validation, manifests, result schema, reports (JSONL, Parquet, Markdown) | Implemented, CPU-tested |
| Paired comparison with exact sign test, transfer gain and efficiency ratios | Implemented, CPU-tested |
| Local Harbor task loading, content hashing, leakage audit | Implemented, CPU-tested |
| 12 smoke tasks in Harbor format | Verified: oracle 12/12, nop 0/12 on Harbor 0.25.0 and 0.27.0, local Docker ([details](examples/smoke_tasks/README.md)) |
| Harbor runner | Verified: `agentlab eval` gives oracle 12/12 and nop 0/12 on Harbor 0.25.0 and 0.27.0 |
| Pi and OpenCode through Harbor | Wiring status in [COMPATIBILITY.md](docs/COMPATIBILITY.md); Pi and OpenCode v2 ran with a real model |
| Single-harness RL (TRL AsyncGRPO + LoRA) | Planned, v0.2 |
| Joint multi-harness RL | Planned, v0.3 |
| Adapter merging and the full research comparison | Planned, v0.4 |
| Large MoE models | Planned, v0.5 |
| AMD MI325X / ROCm training | Unverified |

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
