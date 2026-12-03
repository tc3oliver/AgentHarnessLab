# Plan: Pi base vs Pi + pi-adapted on the SWE validation carve-out

Pre-registered 2026-12-02, before any run; amended the same day and four times on 2026-12-03, before any run except G0 (see the Amendments below). Status: **planned, not run**. Code `grpo-swe` branch. Experiment
directory (outside git): `${AGENTLAB_EXPERIMENTS_DIR}/rl/grpo-swe/`.

## Amendment 6, 2026-12-03 (before S1; no stratum-B trial has run)

PR #41 found SWE-smith tasks whose problem statement is empty. The agent of such a task gets no task at all, and OpenEnv's lookup by
instruction text makes empty tasks collide. **5 of the 68 stratum-B tasks are empty**: 2 of gweis/isodate and 3 of
python-openxml/python-docx. They are found by a property of the task, not by any result.

- **Stratum B: 68 to 63 tasks** (5 repositories still; isodate 13, python-docx 12, the others unchanged). Nothing replaces the 5,
  as when pyparsing was removed in Amendment 2.
- **Trials:** per condition 141 x 2 + 63 x 1 = 345, 690 in all.
  - The final run of three arms (GRPO plan, Amendment 4) has 3 x 345 = 1,035 trials.
  - The predicted cost changes by under 1 GPU-hour and stays under the cap of 56.
- **The new B selection** (the 68 minus the 5, rule fields `blank_instructions_removed` and `removed_from`): selection hash
  `sha256:4ef9cb40b03c1fa56ef2f1cddac6884cdb284cec27aaaa10a222db3de8f119b5`, `tasks_hash`
  `sha256:488afd87c5a1832e5f159bfd5522c5f7ee999dfd562d38bc9df847424ad031fe`. `configs/datasets/swesmith-py-val-eval.yaml` carries the 63 task
  names and this `tasks_hash`, so `agentlab eval` on stratum B can no longer start a blank task. The selection file stays with the
  experiment files (`selections-v3/eval-swesmith-63.json`).
- **Stratum A, the SWE-Gym pool and the S0 tasks:** none is empty.
- **The SWE-smith pool:** 13 of 60 are empty. They were taken out of S2's staging before any screening (S2 screens 127 tasks).
  The band rule is unchanged.
- **Hypotheses, sampling, criteria and analysis:** unchanged. The new B selection is the existing list of 68 minus these 5.
  It is **not** re-drawn: `--exclude` with the per-repository cap would refill isodate and python-docx from the hash order. The
  rule is written into the selection file's rule field, and the new hash is recorded with the experiment files. The 127 S2 pool
  tasks are formed the same way (the 140 minus the 13).

## Amendment 4, 2026-12-03 (after G0 attempt 3, before S1)

**Decision of the project owner, made after seeing G0 attempt 3:** result quality comes first. The GPU-hour cap is raised so that no
pre-registered cut is needed, and S1 runs in full (700 trials). This is recorded as a decision taken after the G0 result, not as part of
the original design. Hypotheses, sampling, harness, selections, success criteria and analysis are **unchanged**.

- **G0 attempt 3 result** (8 + 8 trials over two engines):
  - **Server criteria:** all pass on both engines. Model-time timeouts were 0 in both conditions. Median decode of turns of 500
    tokens or more was 102.6 and 78.6 tok/s per condition, and 101.5 and 77.0 tok/s per engine. Requests were queued in 0.0% and
    0.1% of samples, with no preemptions.
  - **Tool-time timeouts:** 2 (base) and 1 (adapter), each a tool call that never returned. The tool-time ratio against attempt 2
    was 0.94 and 1.00. Infra errors and verifier start failures were 0.
  - **One criterion fails:** the adapter's p95 trial latency is 1,446 s against 1,080 s (base 683 s). The long trials are tool
    hangs and slow verifiers, not model time. Strictly, "all must hold" fails. **The owner accepted this**, because the latency
    criterion exists to detect a saturated server, and every server criterion passed.
- **Throughput:** r = 41.8 trials per hour per serving GPU by the pre-registered formula (128 trials in 1.53 h on 2 GPUs). The
  wall time is dominated by the drain at the end: 126 trials had finished after 1.03 h (r = 61.2), and the last one ended at
  1.53 h, after a 2,722 s verifier (`dask__dask-6854`). From the trials' own start and end times (Harbor `result.json`), the
  window in which at least 12 of the 16 slots were busy lasted 0.71 h and finished 113 trials, which gives about 80. Both numbers are recorded, and costs are
  predicted with the pre-registered 41.8.
- **Budget:** predicted programme cost at r = 41.8 is (700 + 420 + 700) / 41.8 + 5.0 = **48.5 GPU-hours**.
  - **Cap raised from 32 to 56 GPU-hours** (the prediction plus about 15%).
  - The cuts to S1 and S4 no longer apply.
  - The middle-checkpoint evaluation still runs only if the cost prediction made after S3 stays under 56.
  - The order of work changes (see the GRPO plan's Amendment 4): S1 runs at the end, together with S4. The S4 "fresh base"
    is then S1's base, and the reference arm always runs. That is 700 + 350 = 1,050 trials instead of 700 + 700, so the
    prediction becomes (1,050 + 420) / 41.8 + 5.0 = 40.2 GPU-hours. 48.5 is kept as the conservative figure.
  - If a prediction made after S1 or S2 exceeds 56, the run is reported to the owner and not cut silently.
- **H3 is no longer a gate before training**, because S1 now runs after S3. The feasibility gate before training is G0
  attempt 3's base result on A, 19 of 64 solved (30%; Wilson 95% about 20-42%), inside the 10-70% range, together with the GRPO
  plan's existing band gate (at least 48 band tasks after S2). H3 is still computed on S1 and reported, but stops nothing.
- **Stop conditions unchanged:** the S1 wall limit of 10 h, the rolling-window stops and the hourly GPU check.

## Amendment 3, 2026-12-03 (before S1; only G0 attempts 1 and 2 have run, both failed)

G0 failed twice. Attempt 1 ran 8 + 8 trials on one engine and failed on load. Attempt 2 ran 2 + 2 and failed on timeouts, although
the queue was empty. Attempt 2 measured r = 20.8 per hour. With Amendment 2's trial counts that predicts about 92 GPU-hours, or 61 after every cut
(1,156 trials), so the rule said stop.
The cause is the decode speed of each request, not queueing: 4 of the 5 timed-out trials of attempt 2 spent the whole 1,800 s
generating 37-39k tokens at 16-35 tok/s per stream. Per-stream decode falls with requests in flight: 41, 31, 23 and 20 tok/s at
1-4 in flight, and about 9 at 10-16. The fifth timeout (base `dask-6660`) hung in one tool call for 1,748 s and made 13 model calls
in 52 s.

This amendment changes the serving set-up and how G0 judges load. Hypotheses, sampling, the Pi harness and its 1,800 s timeout,
the selections, the success criteria and the analysis are **unchanged**.

- **Serving.** Two engines, one per GPU, same image and same model and adapter revisions. Changes from the previous set-up:
  `--attention-backend ROCM_AITER_FA` (was `ROCM_AITER_UNIFIED_ATTN`) and
  `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` (the model's own MTP head). All other flags are
  unchanged, and the exact flags and image digests are recorded with the experiment files.

  Measured on a synthetic multi-turn load (prompts with a median of 16-20k tokens, half of the sessions on the LoRA), median
  per-stream decode at 2, 4 and 8 in flight:

  | Set-up | 2 in flight | 4 in flight | 8 in flight |
  |---|---|---|---|
  | Old | 39 | 19 | 11 tok/s |
  | FA only | 51 | 35 | 22 tok/s |
  | FA + MTP 3 | 103 | 65 | 36 tok/s |

  Aggregate output at 8 in flight: 65, 135 and 191 tok/s for the three set-ups. None of the other flags tried did better than FA:
  `--max-num-batched-tokens`, `--max-num-seqs` and `VLLM_ROCM_USE_AITER=1` gave nothing, and the Triton backend reached 17 tok/s at
  8 in flight, below FA's 22.

- **What MTP changes.** Speculative decoding verifies the draft tokens with rejection sampling, so in principle the sampling
  distribution is unchanged, but the output is not bit-identical. At temperature 0, 16 of 20 outputs matched the FA-only engine,
  with a 93.4% token prefix match; the differences are single near-tie tokens late in the output. FA against the old backend gave
  the same 16 of 20. Tool calls parse, and the LoRA, prefix caching and the mamba cache showed no incompatibility. 91k-token prompts
  were tested on FA only. **Not tested:** MTP at 16 in flight, and MTP with very long prompts; G0 attempt 3 is the first
  measurement of both on real trials.

  Both conditions use the same engines, so the paired comparison (H1, H2) is unaffected. Comparisons with numbers from the old
  engine (`hard-r2`, G0 attempts 1-2) are descriptive only. The MTP head drafts for the base model, so its acceptance may be lower
  for the adapter. That changes latency, not tokens or tool calls. Latency and cost per solved task are therefore reported per
  condition, together with the engines' mean acceptance length.

- **Routing.** Both conditions run at the same time through the monitoring proxy with two `--upstream` values. The proxy keeps each
  client IP on one engine (each trial has its own IP), choosing the engine with the fewest active clients, so both conditions are
  spread over both engines and see the same load.

- **Throughput per serving GPU.** r becomes **trials per hour per serving GPU**:
  r = finished trials / (wall hours × number of serving GPUs).
  The cost formula (700 + 420 + 700) / r + 5.0 GPU-hours, the 32 GPU-hour cap (r ≥ 68), the cut order and the "stop if still over
  the cap" rule are **unchanged**; S2 and S4 also run on both engines and are costed the same way.

  The budget stays at two GPUs: S1, S2 and S4 use both as serving GPUs while nothing trains, and S0 and S3 use one for training
  and one for serving.

  Stated before attempt 3: the per-stream numbers above suggest r of about 55-65 per serving GPU at 8 + 8. That is a guess, not
  the measurement. If r is below 68, the cut rule applies as written; the first cut (stratum B of S1; 1,684 trials left) needs r ≥ 63, and every
  cut together (1,156 trials: S1 200, S2 420, S4 536) needs r ≥ 43.

- **G0 attempt 3.**
  - **Load and tasks.** It runs the plan's own load, 8 + 8 trials (16 in flight over two engines, about 8 per engine), on the
    same 64 tasks per condition.
  - **One fallback.** If the server criteria below fail at 8 + 8, G0 may be repeated once at 4 + 4, and r is then the rate at
    4 + 4. No other concurrency is tried.
  - **Early stop.** The early-stop check runs inside the run wrapper: every minute, kill by PID. A monitor that can expire is not
    used.
- **G0 criteria, replacing the timeout criterion.** Timeouts are now split by where the time went (the monitor's model time
  against the agent time):
  - **Model-time timeout:** model time ≥ 50% of the agent phase. Its count is what the old criterion was meant to catch (a slow
    server), and it stays at **≤ 3% of the 64 trials (at most 1)**.
  - **Tool-time timeout:** model time < 50%, e.g. a command that never returns, as in `dask-6660`. This is agent and sandbox
    behaviour that no server change can fix. It is **counted as an unsolved trial** in every analysis and listed by task. It can
    also be a load problem on the host side (16 sandboxes running test suites compete for CPU), so it has its own limit:
    **at most 2 of the 64 trials per condition**. Each trial's tool and sandbox time is compared with the same task and
    condition in attempt 2 (2 + 2). The comparison covers only tasks that finished in both attempts, and needs at least 15 such
    tasks per condition (fewer: reported, not judged). A median ratio above 1.5 is reported as host load and fails G0. A task that hangs in more
    than half of its G0 trials is reported, but is not dropped.
  - **New server criterion:** the median per-request decode speed of turns of at least 500 generated tokens, from the monitor, is
    **≥ 30 tok/s on each engine separately**, so a slow engine cannot hide in the pooled median. At that speed the 37k-token trials of attempt 2 would need about 1,230 s of decode, inside the 1,800 s timeout.

  The other criteria are unchanged: egress, infra errors, latency (median ≤ 450 s, p95 ≤ 1,080 s), queued requests in ≤ 10% of
  samples with no preemptions, verifier start failures, and recording the verifier phase.
- **Stop conditions in S1:** "timeouts > 5% of any 100 consecutive trials" now means **model-time** timeouts. Tool-time timeouts
  have their own stop, at more than 5% of any 100 consecutive trials (host load or a broken sandbox).
- **Slow verifier noted.** The verifier of `dask__dask-6660` takes 771-1,395 s inside the task's own verifier timeout. Nothing
  changes; it lengthens the wall time and so lowers r, and it is not excluded.
- **Also set:** each trial keeps the agent timeout of 1,800 s; the task's own verifier timeout is unchanged.

## Amendment 2, 2026-12-03 (before S1; only G0 has run)

PR #24 found that in SWE-smith-py the gold fix can be read from another copy of the same package elsewhere in the task image (for
pyparsing, pip's vendored copy holds the fixed lines of 13 of the 15 stratum-B tasks verbatim). The check now runs per repository and per
task; repositories with such a copy are excluded from every selection (`configs/datasets/swe-train/vendored_copies.json`, 8 of the 106
SWE-smith-py repositories, 0 of the 9 SWE-Gym ones). Hypotheses, criteria, sampling and analysis are **unchanged**.

- **Stratum A:** unchanged (141 tasks, `a8c4eaf4…`).
- **Stratum B: 83 -> 68 tasks of 5 repositories** (pyparsing removed, nothing replaces it: the validation split has only 6 repositories);
  selection `e693ae89…`, `tasks_hash` `sha256:7593482fc71472ea7e45343de70c955d85443c3c01ca4f204dfd90efa3e3fbeb`.
- **Trials:** per condition 141 x 2 + 68 x 1 = 350, **700 in all** (was 730). The numbers below are updated in place; the cost
  formula of G0 becomes (700 + 420 + 700) / r + 5.0 GPU-hours, still against the 32 GPU-hour cap (r >= 68 per hour); the first cut, stratum B
  of S1, is now 136 trials.
- **Leak gate (new):** all 349 tasks the plans use (A 141, B 68, pools 80 + 60) were checked one by one in their own image (copies of the
  package and the fixed lines anywhere outside the repository) and are clean. **Any other task must pass the same checks (`vendored_copy` and `leak_check`)
  before it is used** (pool extension, re-draws); a task that fails, or whose check ends in `check_error`, is skipped, not replaced by hand. The 13,219 tasks whose patch touches `src/` keep the older purge in their Dockerfiles until the next dataset
  rebuild, which is why this gate is required.
- **G0 so far:** attempt 1 (8 + 8 in flight on one server) failed on load (timeouts 6 and 9 of 64; median 14 requests in flight, 9.5 tok/s
  decode). Attempt 2 runs the same 64 tasks at 2 + 2. If the serving set-up changes (vLLM flags, a second server on the other GPU), G0 is
  repeated on it and its measured r is the one the cut rule uses. Each attempt is recorded with the experiment files.

## Amendment 2026-12-02 (before any run)

After this plan was written, PR #21 rebuilt the SWE tasks and PR #19/#20 changed how trials are networked and graded. Nothing was run
under the first draft. Hypotheses H1-H3, the success criteria, the stop conditions, the sampling and the analysis are **unchanged**; the
sample is re-drawn by the same rule and the numbers below replace the first draft's.

**What changed, and why**
- **Verifier redesign (PR #21).** Every task is graded in a fresh container of its image with no network, from the files the agent changed
  (`[verifier] environment_mode = "separate"`, `[[verifier.collect]]`, `[[artifacts]]`), so a process the agent leaves running cannot touch the
  grading. A trial now starts two sandboxes (the agent's and the verifier's, each with its own egress sidecar).
- **Exclusions (PR #21).** Repositories of other benchmarks, copyleft repositories, tasks whose environment cannot verify, tasks that need a
  rebuild, tasks whose patched file holds the graded tests and others were removed from the dataset (docs/DATASETS.md): SWE-Gym 2,438 → 1,790
  tasks (9 repositories), SWE-smith-py 50,908 → 36,590 (106). The split was drawn again over the new task lists with the same seed and fraction (20261202, 0.1).
- **Unrecorded test ids.** Tasks whose inexact test ids have no recorded node ids are skipped by the RL pools; the evaluation selections
  skip none (`unrecorded_ids_skipped: 0`).

**New sample** (same commands, same seed and per-repository cap, `--dataset` now `out-final`; selection files in `rl/grpo-swe/selections-v2/`)

| | First draft | Now |
|---|---|---|
| A, SWE-Gym validation (dask/dask) | 145 tasks, `6cd15f5a…` | **141** tasks, selection `a8c4eaf4…`, `tasks_hash` `sha256:5678017840abd2f7a75d28e2a140aa75ebd2ab3afea45e88b17f31bd371183f1`; 141 of the 145 are the same tasks, 4 left the dataset |
| B, SWE-smith-py validation | 98 tasks of 7 repositories, `06b1c347…` | **83** tasks of 6, selection `47f148a3…`, `tasks_hash` `sha256:7d43d65cef34080a4da14a58ed6dfddf6eff1f57fe508848d9e5b9f3aae2492c` |
| Validation tasks | 243 | **224** |
| Trials (A twice, B once, two conditions) | 776 | **730** |

How B's 98 became 83: the 15 SWE-smith dask/dask tasks are gone (all 336 SWE-smith dask/dask tasks were removed from the dataset by PR #21's exclusions), and two gpxpy tasks left the dataset, so the next two in hash order replaced them; the other 81 are the same as before. The 83 are: grafanalib,
gpxpy, pyparsing, python-docx and isodate 15 each, usaddress 8. Dask now appears only in A. The stratum split data is in `configs/datasets/*-val-eval.yaml`
(split file hashes `a649c603…` and `27338f71…`).

**Time, budget and concurrency with the verifier container**
- **Throughput: at most 90 trials per hour at 16 in flight.** The first draft's 150 per hour had no measurement behind it. On this GPU the devbench runs
  gave: `hard-r2` (n_concurrent 4 per config, but on the runner before PR #15, where it was not fully effective: vLLM saw a median 4 requests in flight; 200 trials from 02:27Z to 04:56Z) **80.7 per hour**, and `hard-r4` (16 in flight, 200 trials from 14:18Z to 16:31Z) **90.2
  per hour**, with median trials 2.6 to 3.3 times slower than `hard-r2` (284 s and 360 s against about 108 s; `devbench/cfg/hard-r4.PLAN.md`, "Result", and
  `devbench/logs/hard-r2*.time`, `hard-r4*.time`; the first draft's "about 100" for `hard-r2` was wrong). SWE trials have longer contexts than devbench's, and each
  now also starts a verifier container, so the plans assume **at most 90 per hour**.
- **The verifier container's own cost** is measured at about 20 s for the verifier phase plus about 16 s from the end of the agent to its start (the collect step
  and the artifacts), in a trivial rollout of about 42 s in all (two trials, Pi with a scripted endpoint, a prebuilt image, the OpenEnv path of PR #20; the two
  `result.json` files and a note are in `rl/grpo-swe/probe-46s/`; a single short probe, not a distribution). G0 measures it on real tasks.
- **Budget, stated before any run: estimate 25 GPU-hours, hard cap 32 GPU-hours on two GPUs (a trainer GPU and a serving GPU)** (S0 1.0, S1 7.8, S2 4.7, S3 4.0, S4 7.8 = 25.3). This replaces
  the 18.6 decided on 2026-12-02, which rested on the unmeasured 150 per hour; whether the larger figure and the cap are acceptable is for the project owner.
  **G0's measured rate decides the cuts** (the rule is in G0 below). 700 trials at 90 per hour take about **7.8 h**.
- **Networks:** each trial holds two /28s of `runner.trial_subnets` (its own and the verifier's, docs/EVALUATION_GUIDE.md), so 8 in flight per condition are
  16 /28s, and the 16 in flight of the stage are **32** of the 4,096 of `10.231.0.0/16`. The runner checks that many are free before it starts.
  `hard-r4` uses the same pool; the leases are locked per subnet, so the runs do not collide.
- **G0 gains two criteria** (below): the verifier phase is recorded and a verifier that fails to start in more than 3% of the trials fails G0; and the cut rule
  is written in terms of the cap.
- The egress probe of G0 is unchanged; the verifier container has no network at all, which `images.check_network` and the staging enforce.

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
| A, primary | SWE-Gym validation | every task of the carve-out | 141 | dask/dask | `configs/datasets/swegym-val-eval.yaml` (`tasks_hash` `sha256:56780178…`) |
| B, secondary | SWE-smith-py validation | at most 15 tasks per repository, taken in the order of `sha256("20261202:<task id>")` | 83 | 6 (gweis/isodate, pyparsing/pyparsing, python-openxml/python-docx, tkrajina/gpxpy, weaveworks/grafanalib: 15 each; datamade/usaddress: 8, all it has) | `configs/datasets/swesmith-py-val-eval.yaml` (`sha256:7d43d65c…`) |

- Made with `python -m agent_harness_lab.training.selection eval` (selection files in `selections-v2/`, hashed; the first draft's `selections/` are kept for the record). Re-running
  it gives the same files.
- Why these sizes: A is the whole carve-out, so there is no sampling to argue about. B is capped at 15 per repository so
  that one repository (python-docx has the largest share of the 2,758 SWE-smith validation tasks) cannot dominate a synthetic-bug stratum; 15 is the number that keeps
  the total near what two conditions can run in the budget (below). Neither number was chosen after seeing a result.
- A and B are reported separately and never pooled: A are real issues, B are injected bugs.
- 224 tasks, every one graded in a fresh no-network verifier container. Pi 1.5.2 (`configs/harnesses/pi-reference.yaml`), Harbor 0.27.0, prebuilt images, `sandbox_network:
  inference_only` (the default).

## Conditions and attempts

| Condition | Stratum A, 2 attempts | Stratum B, 1 attempt | Model served |
|---|---|---|---|
| base | `configs/experiments/swe_baseline_base.yaml` | `swe_baseline_b_base.yaml` | `Qwen/Qwen3.8-27B` `37561816e66b` |
| adapter | `swe_baseline_adapter.yaml` | `swe_baseline_b_adapter.yaml` | same, LoRA module `pi-adapted` (`41396a9f14d9`) |

- Per condition (141 × 2 + 68 × 1) = 350 trials, **700 in all** (730 before Amendment 2). (The first draft had 2 attempts on both strata, 972 trials; B
  is a guardrail, and one attempt per task is what its size allows.) The runner has one `n_attempts` per run, hence a config
  per stratum. The four runs go one after another per stratum (A pair together, then the B pair together).
- Sampling `temperature 0.8, top_p 1.0, top_k 20, thinking off` (as `hard-r2`); the checkpoint evaluation in
  swe-grpo-run1.md uses exactly these settings.
- Both conditions run **at the same time against one server**, `n_concurrent 8` each, so **16 trials are in flight** and both see
  the same load (as `hard-r2`). The runner starts one Harbor job per trial (docs/EVALUATION_GUIDE.md). The first draft had 64 in
  flight; the GPU is shared (`hard-r4` runs at this level now) and the baseline must not slow other people's work down. This
  stage never runs at the same time as the screening of swe-grpo-run1.md.
- One vLLM server on one GPU (a MI325X; its render node is passed as `RENDER`), monitoring proxy on :8100 in front of the engine on :8110 (repeat `--upstream` to spread one eval over several engines, sticky per client IP), same serve
  options as `hard-r2` (AITER attention, `--enable-lora --max-lora-rank 32`). No other GPU is used.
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

Run the first 64 trials of each condition (the first tasks of A in selection order, 8 in flight each), then **all** of this must
hold, per condition, else stop, fix and repeat G0:
- **egress:** `scripts/rl/egress_probe.py` run inside a sandbox: pypi.org and github.com fail, the forwarder to the endpoint's port answers,
  and the host's own ports (an honest or a forged Host) do not;
- **timeouts ≤ 3%** of the 64 trials, and no verifier or infra errors from a task that passes its oracle (infra errors ≤ 10%);
- **latency:** median trial time ≤ 0.25 × the agent timeout (450 s) and 95th percentile ≤ 0.6 × (1,080 s). Trials that long mean the
  server is saturated, and a timeout is then a measurement of the queue;
- **server load:** from the monitor's `samples.jsonl`, `vllm_queued_requests` above 0 in no more than 10% of samples, and no increase of the
  preemption count;
- **verifier phase:** the median time from the end of the agent to the verifier's result is recorded (the verifier container's start, the collect step and
  the grading), and no trial's verifier fails to start more than 3% of the time;
- **throughput** is measured: trials per hour at 16 in flight (the plans assume at most **90**; see the Amendment). With the measured rate r, the cost of the
  whole programme is predicted as **(700 + 420 + 700) / r + 5.0 GPU-hours** (S1, S2 and S4 on one GPU, plus S0 and S3) and must not exceed the **32 GPU-hour
  cap**, which means **r ≥ 68 per hour**. If it is below that, cut in this order, record it before continuing and predict again: (1) stratum B of S1 (136
  trials; S4 still runs B for the final checkpoint and a fresh base); (2) the second attempt of A in S1 (282 trials); (3) A to the first 100 tasks in selection
  order, in S1 and S4 alike. Never cut one condition alone, never shorten S3 to pay for an earlier stage, and if the prediction still exceeds the cap, stop
  and report instead of running.

## Success criteria, stop conditions

- **The baseline is valid** if ≥ 95% of the 700 trials are graded (not infra or verifier errors) in each condition and
  no task has all trials ungraded.
- **Stop** (stop the runs and the server, write what happened): infra errors > 10% of any 100 consecutive trials; **timeouts > 5% of any
  100 consecutive trials**; the egress probe ever succeeds; the serving GPU claimed by another job (check
  the GPU is idle before starting and every hour); more than 10 h of wall time (S1 is estimated at 7.8 h).
- H3 outcomes: base solve rate on A ≥ 90% or ≤ 5% (Wilson 95% interval entirely above 85% or below 8%): stop the
  programme here and report that SWE-Gym validation does not give RL a usable range; do not screen or train.

## Analysis (fixed in advance)

Per condition and stratum: solved / graded with Wilson 95%, per-task rates, tokens and tool calls (median), timeouts.
Paired comparison as in H1, also for stratum B (first attempts) and per repository of B. No pooling of A and B. The analysis script is the
one used for `hard-r2` (`devbench/analysis/analyze.py`) plus the paired bootstrap; its output goes next to the run.
Power, stated as an assumption: if the per-task difference in rate has a standard deviation near 0.3 (hard-r2: about 0.4
over 10 hard tasks), 141 tasks give a standard error near 0.025, so a true difference of about 0.06 is detectable; a
smaller one is not, and B (68 tasks, 5 repositories) is weaker still.

## Artifacts (not in git)

`rl/grpo-swe/baseline/`: `swe-baseline-{base,adapter}` run directories (results, manifest, Harbor traces), the
selection files, the monitor logs (`requests.jsonl`, `samples.jsonl`), the analysis output and this plan's copy. Results are
summarised in a log entry of `docs/reports/RESEARCH_PROGRESS.md` by the project owner; this plan does not edit it.

## Before it can run

- Budget: part of the full plan of swe-grpo-run1.md, an **estimated 25 GPU-hours with a hard cap of 32** on two GPUs (a trainer GPU and a serving GPU) (the 18.6 decided on 2026-12-02 was re-estimated, see the Amendment). This stage is
  7.8 of them (700 trials at the assumed 90 per hour, one GPU only).
- RL-safe SWE tasks (no answer in the git history, prebuilt images that run under `inference_only`, graded in a fresh container): merged in
  PR #21; the validation tasks no longer leak their answer through the image.
- `agentlab images` for the 224 tasks (Pi 1.5.2 layer). The baseline does not need the OpenEnv server.
