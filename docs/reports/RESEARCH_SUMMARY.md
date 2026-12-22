# Research summary (2026-12-22)

**Status: closed for this round on 2026-12-22 (owner decision).** No further GPU runs are planned under the current cap. The open readings below stay open; [NEXT_STEPS.md](NEXT_STEPS.md) gives the sizes and costs for resuming.

A short, plain account of what the project has and has not shown so far. It summarises
[RESEARCH_PROGRESS.md](RESEARCH_PROGRESS.md) (the dated log with run directories and commits) and
[swe-grpo-run1.md](../plans/swe-grpo-run1.md) (the pre-registered plan and its amendments). Where this page and the log differ,
the log is right. Readings follow the rules written before the run (paired bootstrap, 10,000 resamples, seed 0, and the words
"improvement / harm / no difference shown", where "no difference shown" is not "no difference"); two things were fixed after seeing data and are marked in the log: the operational details of H3 and the 84,000-token training length limit.

## The four questions ([RESEARCH.md](../RESEARCH.md))

| Question | Where it stands |
|---|---|
| **RQ1** Can one LoRA improve Pi and OpenCode at the same time? | **Not shown under H1** (both lower bounds above 0) for any adapter. Qwen3.8: the Pi-trained reference adapter is +8.5 pp over base on Pi stratum A, CI [+2.1, +14.9], and +4.2 pp under OpenCode, CI [-8.3, +16.7] (no harm, not significant); by the looser operational rule of Amendments 22 and 23 (no harm on either, an improvement on one) it would count as serving both, but it is a different model, it is not one of the joint or merged arms, and it was not trained on OpenCode data. Qwen4: the Pi-trained `q4-rft1` shows harm under OpenCode (-8.3 pp, CI [-16.7, -2.1], 4 tasks lost, none gained); the jointly trained adapter and the merged adapter each show no difference from base on 48 OpenCode tasks (and the joint adapter none on Pi); the OpenCode-only adapter `q4-oc1` read "no difference shown" against a base run from another day, then "harm shown" (the same instability applies to `q4-rft1`'s harm reading, also against a base from another day) (-14.6 pp, CI [-27.1, -4.2]) in a repeat run at the same time as base, an exploratory reading of one arm whose own two runs differ by 7 tasks, so one-attempt OpenCode readings on 48 tasks are unstable. No adapter has been shown to help both harnesses. |
| **RQ2** Does joint training beat training per harness and merging? | **Joint better than the merge on one Pi stratum, not replicated on a second.** Qwen4; the joint adapter used more optimiser steps and a different rank (32 against 64) than the merge (Amendment 23 (h)), and the reading rule is Amendment 23 (e), not H2 of RESEARCH.md (matched budget and a 2 pp margin). Pi stratum A (141 tasks, all dask/dask) +7.9 pp, CI [+1.4, +14.3]; Pi stratum B (63 tasks, 5 other repositories, 2 attempts) +0.8 pp, CI [-3.2, +4.8]; OpenCode (48 tasks) -2.1 pp, CI [-8.3, +4.2]. By the pre-registered rule the answer is "joint training better", and it rests on dask/dask only. "Better" is against the merge only: the joint adapter against base or against `q4-rft1` shows no difference on either Pi stratum. |
| **RQ3** Can cost per solved task fall, not only the solve rate rise? | **Supported in some cells of Qwen4, not in others** (the Qwen3.8 cells are in the log). On Pi stratum A the RFT adapter `q4-rft1` and the joint adapter lower tool calls or tokens on tasks solved by both, without raising cost per solved task; the merge (`q4-merge1`) is not supported there (tool calls per solved task +7.6%). Limits: one repository; three metrics read with "or" and, for `q4-rft1`, a tool-call interval whose upper bound is -1.0, close to 0; the base arm ran on other days and without the LoRA path, so it is not time-paired. Not supported under OpenCode and on Pi stratum B. |
| **RQ4** Does it transfer across model generations? | **Not tested as stated.** Two models (Qwen3.8-27B and Qwen4-35B-A3B) were trained under different arms, so no like-for-like comparison exists yet. |

## What was built and works

- An evaluation stack (Harbor, Pi and OpenCode v2) with no-network verification, a monitoring proxy and `agentlab analyze`.
- Training on one AMD MI325X: GRPO and rejection-sampling fine-tuning with LoRA, including 84,000-token sequences for OpenCode.
- Exact token capture of OpenCode rollouts through the training seam, a LoRA merge tool (`scripts/rl/rft/merge_lora.py`) and
  time-paired evaluation of several adapters served as LoRA modules of the same engines.
- Every run has an ID, a budget and stop rules; failed attempts are kept next to the successful ones.

## What we do not claim

- That any trained adapter is better than its base model in a way that holds across harnesses or repositories.
- That the OpenCode results are stable: the same adapter solved 17 and then 10 of the same 48 tasks in two runs.
- That joint training beats merging in general: one Pi stratum showed it, a second did not, and OpenCode could not separate them.
- That "no difference shown" means no difference. Observed interval half-widths are about 4 to 10 pp (planned resolution on OpenCode about ±12 pp), with one or two attempts per task and
  small training sets (157 OpenCode rows on 59 tasks; 147 Pi rows).
- Anything about other model families, larger models or other harnesses.

## What would change the picture

1. More OpenCode training data and more OpenCode evaluation tasks (the OpenCode side is planned to resolve about ±12 pp and observed half-widths are about 6 pp).
2. A second Pi repository family with a harder base rate (stratum B is easy for the base model, about 64% solved).
3. More repeat runs of the same arm: one repeat now exists (Amendment 25), and its differences from the first run mix day, engine setup and load with sampling noise, so a clean noise estimate still needs same-setting repeats.

Most of these need more GPU hours than remain (cap 200; about 198 used counting working time, about 218 counting engine uptime, because engines sat idle for about 10 h after the last run; the counting rule was not ruled on, and the round was closed instead) and a new amendment. Sizes and costs are in [NEXT_STEPS.md](NEXT_STEPS.md).
