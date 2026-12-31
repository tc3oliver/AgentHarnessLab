# Issue drafts

Ordered work items. Milestones are described in [../ROADMAP.md](../ROADMAP.md). These are drafts, not filed issues.

| # | Title | Milestone | Depends on | Status (2026-12-31) |
|---|---|---|---|---|
| [001](001-run-harbor-jobs-and-parse-trialresult.md) | Run Harbor jobs (Pi and OpenCode) from an experiment config and parse TrialResult into the result schema | v0.1 | none | done: real Pi and OpenCode runs exist |
| [002](002-pin-and-lock-environment.md) | Pin and lock the serving and training environments | v0.1 | none | open |
| [003](003-run-manifest.md) | Remaining manifest fields | v0.1 | 001 | open |
| [004](004-dataset-splits-and-leakage-audit.md) | Dataset splits and leakage audit | v0.1 | none | partial: repository splits and the audit core exist; near-duplicate check and scale800 mapping do not |
| [005](005-vllm-rocm-serving-ladder.md) | Serve the base model with vLLM on ROCm and pass ladder rungs 0-3 | v0.1 | 002 | done: Qwen3.8-27B is served on one MI325X |
| [006](006-baseline-evaluations-e0-e1.md) | Baseline evaluations E0 and E1 | v0.1 | 001, 003, 004, 005, 019 | partial: E0 done; E1 done for Pi on devbench and for both harnesses on SWE tasks, not in this issue's form |
| [007](007-statistics-and-report.md) | Bootstrap intervals, Holm correction and k-sample scores | v0.1 | none | partial: paired bootstrap exists; Holm correction does not |
| [008](008-efficiency-metrics.md) | Extract efficiency fields from Harbor and ATIF; GPU-hour pricing | v0.1 | 001 | partial: tokens, tool calls and token prices exist; GPU-hour pricing does not |
| [009](009-single-harness-grpo-pi.md) | Single-harness GRPO under Pi (E2) | v0.2 | 006 | done: results in the research summary |
| [010](010-lora-update-path-rocm.md) | LoRA update path on ROCm | v0.2 | 005 | partial: the hot-load round trip works; the 100-update test was not run |
| [011](011-validation-checkpoint-selection.md) | Checkpoint selection on validation only | v0.2 | 004, 007 | open: not checked against the current code |
| [012](012-harness-routing-session-factory.md) | Harness routing session factory | v0.3 | 009 | done: `training/joint.py` |
| [013](013-per-harness-logging-and-weights.md) | Per-harness logging and row-weight controls | v0.3 | 009 | partial: per-harness logging exists; the optional normalisation does not |
| [014](014-joint-training-run.md) | Joint multi-harness training run (E3) | v0.3 | 012, 013, 010, 011 | done: `joint-g1` and `q4-joint1` |
| [015](015-opencode-only-and-merge.md) | OpenCode-only specialist and adapter merge | v0.4 | 014 | partial: `q4-oc1` and `q4-merge1` ran, not at a matched budget |
| [016](016-matched-budget-multiseed-benchmark.md) | Matched-budget multi-seed benchmark (E4) | v0.4 | 015, 007, 006 | open: needs a new GPU budget |
| [017](017-joint-mixed-ablation.md) | Joint-mixed group ablation | v0.4 | 014, 007 | open |
| [018](018-large-moe-flash-next.md) | Qwen3.8-Flash-Next feasibility and reduced benchmark | v0.5 | 016 | done as a documented stop: serving works, training is blocked |
| [019](019-huggingface-and-git-dataset-loaders.md) | Hugging Face and git dataset loaders | v0.1 | none | done for loading |
| [020](020-smoke-task-duration-spec.md) | Smoke task ahl-fix-duration-parse tests more than it states | v0.1 | none | done |

```mermaid
graph TD
  i001["001 run-harbor-jobs-and-parse-trialresult"]
  i002["002 pin-and-lock-environment"]
  i003["003 run-manifest"]
  i019["019 huggingface-and-git-dataset-loaders"]
  i019 --> i006
  i001 --> i003
  i004["004 dataset-splits-and-leakage-audit"]
  i005["005 vllm-rocm-serving-ladder"]
  i002 --> i005
  i006["006 baseline-evaluations-e0-e1"]
  i001 --> i006
  i003 --> i006
  i004 --> i006
  i005 --> i006
  i007["007 statistics-and-report"]
  i008["008 efficiency-metrics"]
  i001 --> i008
  i009["009 single-harness-grpo-pi"]
  i006 --> i009
  i010["010 lora-update-path-rocm"]
  i005 --> i010
  i011["011 validation-checkpoint-selection"]
  i004 --> i011
  i007 --> i011
  i012["012 harness-routing-session-factory"]
  i009 --> i012
  i013["013 per-harness-logging-and-weights"]
  i009 --> i013
  i014["014 joint-training-run"]
  i012 --> i014
  i013 --> i014
  i010 --> i014
  i011 --> i014
  i015["015 opencode-only-and-merge"]
  i014 --> i015
  i016["016 matched-budget-multiseed-benchmark"]
  i015 --> i016
  i007 --> i016
  i006 --> i016
  i017["017 joint-mixed-ablation"]
  i014 --> i017
  i007 --> i017
  i018["018 large-moe-flash-next"]
  i016 --> i018
```
