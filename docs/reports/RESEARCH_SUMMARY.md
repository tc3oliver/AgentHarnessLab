# Research summary (2026-12-21)

A short, plain account of what the project has and has not shown so far. It summarises
[RESEARCH_PROGRESS.md](RESEARCH_PROGRESS.md) (the dated log with run directories and commits) and
[swe-grpo-run1.md](../plans/swe-grpo-run1.md) (the pre-registered plan and its amendments). Where this page and the log differ,
the log is right. Every reading uses the rules written before the run: paired bootstrap, 10,000 resamples, seed 0, and the words
"improvement / harm / no difference shown", where "no difference shown" is not "no difference".

## The four questions ([RESEARCH.md](../RESEARCH.md))

| Question | Where it stands |
|---|---|
| **RQ1** Can one LoRA improve Pi and OpenCode at the same time? | **Not shown.** Qwen3.8: the reference adapter (trained on Pi) is +8.5 pp over base on Pi stratum A, CI [+2.1, +14.9], and +4.2 pp under OpenCode, CI [-8.3, +16.7] (not significant). Qwen4: the Pi-trained `q4-rft1` shows harm under OpenCode (-8.3 pp, CI [-16.7, -2.1], 4 tasks lost, none gained); the OpenCode-only adapter, the jointly trained adapter and the merged adapter each show no difference from base on 48 OpenCode tasks (and the joint adapter none on Pi). No adapter has been shown to help both harnesses. |
| **RQ2** Does joint training beat training per harness and merging? | **Joint better on one Pi stratum, not replicated on a second.** Qwen4, same budget class: Pi stratum A (141 tasks, all dask/dask) +7.9 pp, CI [+1.4, +14.3]; Pi stratum B (63 tasks, 5 other repositories, 2 attempts) +0.8 pp, CI [-3.2, +4.8]; OpenCode (48 tasks) -2.1 pp, CI [-8.3, +4.2]. By the pre-registered rule the answer is "joint training better", and it rests on dask/dask only. |
| **RQ3** Can cost per solved task fall, not only the solve rate rise? | **Supported in some cells, not in others.** On Pi stratum A the RFT adapter `q4-rft1` and the joint adapter lower tool calls and tokens on tasks solved by both, without raising cost per solved task (Qwen4 base is the comparison, not time-paired). Not supported under OpenCode and on Pi stratum B. Limits are in the log entries. |
| **RQ4** Does it transfer across model generations? | **Not tested as stated.** Two models (Qwen3.8-27B and Qwen4-35B-A3B) were trained under different arms, so no like-for-like comparison exists yet. |

## What was built and works

- An evaluation stack (Harbor, Pi and OpenCode v2) with no-network verification, a monitoring proxy and `agentlab analyze`.
- Training on one AMD MI325X: GRPO and rejection-sampling fine-tuning with LoRA, including 84,000-token sequences for OpenCode.
- Exact token capture of OpenCode rollouts through the training seam, a LoRA merge tool (`scripts/rl/rft/merge_lora.py`) and
  time-paired evaluation of several adapters served as LoRA modules of the same engines.
- Every run has an ID, a budget and stop rules; failed attempts are kept next to the successful ones.

## What we do not claim

- That any trained adapter is better than its base model in a way that holds across harnesses or repositories.
- That joint training beats merging in general: one Pi stratum showed it, a second did not, and OpenCode could not separate them.
- That "no difference shown" means no difference. The intervals are about ±4 to ±12 pp, with one or two attempts per task and
  small training sets (157 OpenCode rows on 59 tasks; 147 Pi rows).
- Anything about other model families, larger models or other harnesses.

## What would change the picture

1. More OpenCode training data and more OpenCode evaluation tasks (the OpenCode side resolves about ±12 pp today).
2. A second Pi repository family with a harder base rate (stratum B is easy for the base model, about 64% solved).
3. Repeat runs of the same arm, to measure run-to-run noise, which no result here includes.

Each of these needs GPU hours beyond the current cap (200, about 193 used) and a new amendment.
