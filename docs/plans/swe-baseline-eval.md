# Plan: Pi base vs Pi + pi-adapted on the SWE validation carve-out

Pre-registered 2026-12-02, before any run. Status: **planned, not run**. Code `grpo-swe` branch. Experiment
directory (outside git): `/data3/users/oliver/experiments/agentlab/rl/grpo-swe/`.

## Purpose

1. Measure how often Pi (Qwen3.8-27B) solves SWE-style tasks today. GRPO needs groups whose rollouts differ, so a
   base rate near 0 or near 1 means these tasks cannot train anything.
2. Get the reference that every later checkpoint is compared with (same tasks, same sampling, same harness).
3. Re-ask the question of `hard-r2` on a larger, real-world sample: does the reference Pi adapter change the solve rate?

## Data (fixed by construction, not by outcome)

Repository-level validation carve-out, split files `datasets/splits/*-seed20261202-f0.1.json`
(docs/DATASETS.md; the seed is the date and was fixed before the split was looked at).

| Stratum | Source | Rule | Tasks | Repositories | Config |
|---|---|---|---|---|---|
| A, primary | SWE-Gym validation | every task of the carve-out | 145 | dask/dask | `configs/datasets/swegym-val-eval.yaml` (`tasks_hash` `sha256:6cd15f5a…`) |
| B, secondary | SWE-smith-py validation | at most 15 tasks per repository, taken in the order of `sha256("20261202:<task id>")` | 98 | 7 (dask/dask, gweis/isodate, pyparsing/pyparsing, python-openxml/python-docx, tkrajina/gpxpy, weaveworks/grafanalib: 15 each; datamade/usaddress: 8, all it has) | `configs/datasets/swesmith-py-val-eval.yaml` (`sha256:06b1c347…`) |

- Made with `python -m agent_harness_lab.training.selection eval` (selection files in `selections/`, hashed). Re-running
  it gives the same files.
- Why these sizes: A is the whole carve-out, so there is no sampling to argue about. B is capped at 15 per repository so
  that one repository (python-docx has 1,686 of the 3,346 SWE-smith validation tasks) cannot dominate a synthetic-bug stratum; 15 is the number that keeps
  the total near what two conditions can run in the budget (below). Neither number was chosen after seeing a result.
- A and B are reported separately and never pooled: A are real issues, B are injected bugs, and dask appears in both.
- 243 tasks. Pi 1.5.2 (`configs/harnesses/pi-reference.yaml`), Harbor 0.27.0, prebuilt images, `sandbox_network:
  inference_only` (the default).

## Conditions and attempts

| Condition | Config | Model served |
|---|---|---|
| base | `configs/experiments/swe_baseline_base.yaml` | `Qwen/Qwen3.8-27B` `37561816e66b` |
| adapter | `configs/experiments/swe_baseline_adapter.yaml` | same, LoRA module `pi-adapted` (`41396a9f14d9`) |

- 2 attempts per task per condition: 243 × 2 × 2 = **972 trials**. Sampling `temperature 0.8, top_p 1.0, top_k 20,
  thinking off` (as `hard-r2`); the checkpoint evaluation in docs/plans/swe-grpo-run1.md uses exactly these settings.
- Both conditions run **at the same time against one server**, `n_concurrent 32` each, so 64 trials are in flight and
  both see the same load (as `hard-r2`). The runner starts one Harbor job per trial (docs/EVALUATION_GUIDE.md).
- One vLLM server on GPU amd-smi 5 (renderD184), monitoring proxy on :8100 in front of the engine on :8110, same serve
  options as `hard-r2` (AITER attention, `--enable-lora --max-lora-rank 32`). GPU 4 is not used. GPUs 0-3, 6, 7 never.
- Each trial: agent timeout 1800 s (the config's `timeout_s`), the task's own verifier timeout.

## Hypotheses

- **H1 (primary, as in `hard-r2`):** the adapter raises Pi's per-task solve rate on stratum A. Paired by task
  (adapter − base, mean over attempts), bootstrap 95% CI over tasks (10,000 resamples), sign test.
  **Success: CI lower bound > 0.** Otherwise the result is "no difference shown", not "no difference".
- **H2 (descriptive, not a success criterion):** the adapter uses fewer input tokens and tool calls per solved task
  (as seen on devbench). Reported next to H1 because efficiency separated the conditions where solve rate did not.
- **H3 (feasibility for RL):** the base solve rate on A is between 10% and 70%. This decides whether the GRPO plan
  goes on. Stratum B and the training pool are screened separately (swe-grpo-run1.md); A is only the proxy that tells us
  whether to spend that.

## Calibration gate G0 (before the full run)

Run the first 64 trials of each condition (the first tasks of A in selection order), then check:
- 0 egress: the probe of docs/EVALUATION_GUIDE.md run inside one sandbox of each condition fails to reach pypi.org and
  github.com and reaches 172.17.0.1:8100;
- infra errors ≤ 10% of these trials, no verifier errors from a task that passes its oracle;
- throughput: trials per hour with 64 in flight. **Assumption, not a measurement: 250 per hour** (`hard-r2` did about
  100 per hour with 8 in flight on shorter tasks). The run needs 972 trials, so about 4 h on one GPU.
If G0 fails the egress or infra check: stop, fix, repeat G0. If throughput is below 150 per hour, cut in this order and
record it before continuing: stratum B to one attempt; then stratum A to the first 100 tasks in selection order. Never
cut one condition alone.

## Success criteria, stop conditions

- **The baseline is valid** if ≥ 95% of the 972 trials are graded (not infra or verifier errors) in each condition and
  no task has all trials ungraded.
- **Stop** (stop the runs and the server, write what happened): infra errors > 10% of any 100 consecutive trials; the egress
  probe ever succeeds; GPU 5 claimed by another user or any production GPU affected (check `~/HOST.md` and
  `amd-smi` before starting and every hour); more than 6 h of wall time.
- H3 outcomes: base solve rate on A ≥ 90% or ≤ 5% (Wilson 95% interval entirely above 85% or below 8%): stop the
  programme here and report that SWE-Gym validation does not give RL a usable range; do not screen or train.

## Analysis (fixed in advance)

Per condition and stratum: solved / graded with Wilson 95%, per-task rates, tokens and tool calls (median), timeouts.
Paired comparison as in H1, also per stratum B and per repository of B. No pooling of A and B. The analysis script is the
one used for `hard-r2` (`devbench/analysis/analyze.py`) plus the paired bootstrap; its output goes next to the run.
Power, stated as an assumption: if the per-task difference in rate has a standard deviation near 0.3 (hard-r2: about 0.4
over 10 hard tasks), 145 tasks give a standard error near 0.025, so a true difference of about 0.06 is detectable; a
smaller one is not, and B (98 tasks, 7 repositories) is weaker still.

## Artifacts (not in git)

`rl/grpo-swe/baseline/`: `swe-baseline-{base,adapter}` run directories (results, manifest, Harbor traces), the
selection files, the monitor logs (`requests.jsonl`, `samples.jsonl`), the analysis output and this plan's copy. Results are
summarised in a log entry of `docs/reports/RESEARCH_PROGRESS.md` by the lead; this plan does not edit it.

## Before it can run

- Task #13 (RL-safe SWE tasks: no answer in the git history, prebuilt images that run under `inference_only`). Until
  then the validation tasks leak their answer through the image.
- `agentlab images` for the 243 tasks (Pi 1.5.2 layer). The baseline does not need the OpenEnv server.
