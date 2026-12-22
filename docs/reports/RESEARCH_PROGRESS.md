# Research progress log

A running log, newest first. Every result names its run directory (under
`$AGENTLAB_EXPERIMENTS_DIR`, not in git), config and commit. Large logs, checkpoints and weights are
never committed.

## Current state (2026-12-18)

| Area | Status |
|---|---|
| Evaluation | Harbor runner, prebuilt images, Git and Hugging Face dataset loaders, devbench (30 tasks plus a 10-task hard tier), request-level performance monitoring, sandboxes cut off from the internet by default (`inference_only`), a separate no-network verifier container per trial, a monitoring proxy that balances over several inference upstreams, `agentlab analyze` (solve rate, tokens, latency, GPU-seconds per solved task, paired bootstrap) |
| Models served | Qwen3.8-27B `37561816e66b` with the reference Pi adapter `41396a9f14d9` as a LoRA module, vLLM 0.33.0 ROCm, one MI325X per server |
| Harnesses evaluated with a real model | Pi 1.5.2, OpenCode 2.2.7 (Harbor 0.27.0) |
| Data | SWE-Gym (1,790 tasks, 9 repositories) and SWE-smith-py (36,590 built, 106 repositories; 28,446 once the 8,144 tasks with an empty problem statement are left out) prepared for RL: no answer in the image, graded offline in a fresh container, repositories of other benchmarks and copyleft ones left out, 8 SWE-smith repositories left out because a copy of their package is vendored in the image. The validation strata of the SWE baseline are A (141 tasks) and B (63 tasks, 5 repositories, after Amendment 6); the tasks of the baseline and the pool pass the full leak check |
| SWE baseline | Calibration gate G0 passed on its third attempt (r = 41.8 per serving GPU; the adapter's p95 latency was accepted by the owner); the cap is 56 GPU-hours (Amendment 4). Base and reference ran inside the final three-arm evaluation: **H1 holds on stratum A** (reference +8.5 pp, CI [+2.1, +14.9]); no difference on B |
| Training | S3 (19 steps, fresh LoRA) and S3b showed no measurable difference from base in the final evaluation ([report](swe-grpo-run1-final.md)). **S3c** (GRPO from the reference adapter, 38-task band) ran 15 steps and stopped on its duration rule; the dev gate said go (final 14/36 against the reference's 13/36, CI spanning 0). An **RFT baseline** (2 epochs on the reference's own solved band rollouts) was evaluated on stratum A (below). The stratum A evaluation was interrupted by a host outage (2026-12-04 09:54Z to 2026-12-07) and rerun; **final (282 trials per arm): s3c - reference +4.3 pp, CI [0.0, +8.5] on A and +6.3 pp, CI [+1.6, +12.7] on B; the primary test (at least +5 pp with a CI excluding 0) and the +20% cost guard are not met on A**; s3c - base is +16.0 pp. RFT - reference is -0.7 pp (not significant). OpenCode (48 tasks, one attempt each, file watcher off, 34 of 93 graded trials hit the 1,800 s cap): reference - base +4.2 pp, CI [-8.3, +16.7], not significant. The joint Pi + OpenCode run `joint-g1` stopped on its duration rule after 10 steps; its dev evaluation found no difference from the reference (below). The larger screen is frozen at a 50-task band; S3d was cancelled. See the 2026-12-09 to 2026-12-11 entry |
| Base model | **Qwen4-35B-A3B** since 2026-12-11 (Amendment 13). Base on stratum A: 34.2% (Qwen3.8 base 28.4%, reference 40.1%), median 100 tool calls, 48% of trials use the whole 100-turn budget. Training screen (Pi, 3 attempts per task): stage 1 gives a 12-task band, stage 2 a 26-task band, 38 tasks together (Amendment 14 asks for 16). **S0 (3-step smoke run, fresh LoRA) passed its gate**. **`q4-r1` trained 24 of 24 steps on its fifth attempt (2026-12-16)** with **no improvement shown over Qwen4 base**: -0.7 pp on A, CI [-5.0, +3.9]; 0.0 on B; still about 100 tool calls per trial (below). **`q4-rft1`** (rejection-sampling fine-tuning on Qwen4's own short solved trajectories, Amendment 20): no improvement shown in solve rate (+2.1 pp on A, CI [-2.8, +7.1]), but **fewer calls shown**: tool calls per task -16.4% [-21.5, -11.5], median input tokens -45% on A; not "compact" by the pre-registered 20% rule; H3 supported on A (one repository, base not time-paired), not on B. **Under OpenCode** (48 tasks, time-paired with base): -8.3 pp, CI [-16.7, -2.1], harm shown on 4 tasks, H3 not supported (below) |

## Environment status (2026-12-02)

- **No GPU is reserved for this project.** Before serving, pick an idle GPU (`rocm-smi --showuse --showmemuse`) and pass
  its render node as `RENDER`; `scripts/serve_vllm_rocm.sh` refuses a GPU holding more than 1 GB. Use GPUs that no
  other workload uses, check again before every run, and never use servers that others depend on. Host-specific notes
  (GPU index to render node tables, who uses what) are not kept in this repository.
- **Docker bridge:** Harbor sandboxes and `BRIDGE=1` need the default bridge (`docker0`, normally 172.17.0.1). If
  Harbor sandboxes fail with `bridge docker0 failed`, check `ip link show docker0` first.
- **Cleanup after runs:** stop the monitoring proxy and sampler and the vLLM container when a run ends, and keep
  worktrees on `origin/main` between experiments.
- **Open decisions for the project owner:**
  - a training set with a licence cleared for training. The licence questions on the scale800 and termgrade
    dataset pages (opened 2026-11-25) have no answer as of 2026-12-02;
  - the endpoint key stays as it is (owner's decision, 2026-12-02);
  - Flash-Next: no training for now, v0.5 stays evaluation-only (owner's decision, 2026-12-02).

## Merged pull requests

| PR | What | Merge commit |
|---|---|---|
| #1 | Harbor runner | `d20e0f0` |
| #2 | Prebuilt harness images | `879501a` |
| #3 | Fixes from the first real runs, overnight report | `d7dddbe` |
| #4 | Git and Hugging Face dataset loaders, task-list pins, repository split; smoke task 020 fix | `4d337ee` |
| #5 | devbench, request monitoring, verifier v4, benchmark report, ADR 0009 | `d764ce6` |
| #6 | Rollout harness configs (ADR 0010), proxy path allowlist, LoRA serving options | `a2b51a5` |
| #7 | RL pilot rung 5 record | `11dfdbe` |
| #8 | devbench hard tier (10 tasks) | `bf71b2d` |
| #9 | Flash-Next feasibility note | `cc92fa4` |
| #10 | Environment status and run notes | `8259fcb` |
| #11 | Paired analysis of the first hard-tier evaluation | `63fa7a2` |
| #12 | Record `hard-r2` | `054de3a` |
| #13 | `sandbox_network: inference_only` (default): evaluation sandboxes cut off from the internet | `6f0bc81` |
| #14 | SWE-Gym and SWE-smith-py training dataset configs (prepared, not yet safe for RL) | `a025a9e` |
| #15 | One Harbor job per trial, up to `n_concurrent` at once; a subnet per trial from `trial_subnets` | `3c3934b` |
| #16 | One-port forwarder to the inference endpoint; the sandbox allowlist names the forwarder, not the host | `9f0b790` |
| #17 | Plans and tooling for a SWE baseline eval and a first GRPO run | `27cc8b9` |
| #18 | Record `hard-r3`/`hard-r4`, PRs 11-17, the tablib analysis and the dataset survey | `e6057e3` |
| #19 | Separate no-network verifier container per trial, with its own trial subnet | `f4b7de4` |
| #20 | The GRPO path grades SWE tasks in a separate verifier container (a verifier that started and failed scores 0) | `5813622` |
| #21 | SWE-Gym and SWE-smith-py tasks made safe for RL: no answer in the image, `verify.py` hardening, exclusions, split drawn again | `dd7f6bc` |
| #22 | Plans amended after #21: validation strata 141 / 83, pools 80 + 60; budget re-estimated at 26 GPU-hours (25.9) at most 90 trials per hour, hard cap 32 | `b0842f1` |
| #23 | Record `hard-r4`/`hard-r5` as invalid, the load lesson, PRs 18-22 | `9b8ce96` |
| #24 | SWE-smith repositories whose package is vendored in the image are left out of the selections; the purge matches `src/` layouts; the leak check ignores files the agent already has; `${AGENTLAB_EXPERIMENTS_DIR}` in dataset configs | `9957596` |
| #25 | Monitoring proxy routes requests to several upstreams | `83ed47a` |
| #26 | Internal infrastructure details removed from the public tree | `145d940` |
| #27 | Wording of the merged-PR table | `c6ab837` |
| #28 | Hidden test content that a tracked file has is flagged by size (256 bytes or more), small boilerplate is not | `9f3ff96` |
| #29 | Oracle/nop check for the OpenEnv path and `LLM_URL` for screening | `9e0b6d8` |
| #30 | Duplicate-safe band and a resume that re-runs infra errors | `53c2de5` |
| #31 | `agentlab analyze`: multi-condition comparison with paired bootstrap and GPU-seconds per solved task | `3449fda` |
| #32 | Progress log: the SWE leak work, G0 attempt 1, PRs 23-31 | `ead48d7` |
| #33 | Plan Amendment 3: two-engine serving with `ROCM_AITER_FA` and MTP 3, model-time split of timeouts, decode criterion, r per serving GPU | `08e1d96` |
| #34 | Progress log: G0 attempt 2, the vLLM tuning result, Amendment 3 | `5b2c8c8` |
| #35 | OpenCode v2 seam and multi-root capture check for the OpenEnv server | `253b56b` |
| #36 | S0 readiness: the S0 gate, a record of the engine's arguments, last flag wins, S3 repeats S0's concurrency, `MAX_CONCURRENT_ROLLOUTS` | `74cd58c` |
| #37 | Plan Amendment 4: G0 attempt 3, the cap raised to 56 GPU-hours, training first | `f06fd4f` |
| #38 | What S0 found: OpenEnv admits 20 sessions (its default of 4 rejected 12 of 16 rollouts), a stale policy adapter is refused, the S0 result in the plan | `9d12b00` |
| #40 | The per-rollout call limit raised from 40 to 64 after S0 (Amendment 5) | `2693c9e` |
| #41 | SWE-smith tasks with an empty problem statement are left out by `prepare.py` | `b539c35` |
| #42 | Plan Amendment 6: the 5 empty stratum-B tasks are dropped, B is 63 tasks | `a4866b2` |
| #43 | `selection pool` skips blank instructions and `stage` refuses them | `7e984a5` |
| #44 | Each rollout records how it ended (`ended_on`), step times with a slow-step warning, `selection pool --include-blank` | `1b621c3` |
| #45 | Progress log: G0 attempt 3, S0, Amendments 4 to 6, PRs 34 to 44 | `6381969` |
| #46 | Stratum B validation config without the five blank tasks | `6041dfb` |
| #47 | Plan Amendment 7: S3 starts on the 39-task band | `58ce578` |
| #48 | Plan Amendment 8: S3b, a second run with a larger gradient accumulation | `1861c4d` |
| #49 | `GRAD_ACCUM` override (1 to 8, recorded in `plan.json`), the token-budget gate explained in the RL guide, and a check of the peak rollouts in flight between steps 1 and 3 | `54b40a0` |
| #50 | Amendment 8: S3b starts at gradient accumulation 6, restarts once at 8 if the peak in flight is below 12 | `26acdb7` |
| #51 | Progress log: S2, S3 and the throughput finding | `2863ad6` |
| #52 | Plan Amendment 9: S3b stopped on the duration rule; S3 is the trained arm, S3b an extra arm | `1006e59` |
| #53 | Each rollout records its dispatch time, the overhead outside the agent and the teardown time | `ae4bd92` |
| #54 | Final three-arm evaluation report of GRPO run 1 | `2f0320f` |
| #55 | `INIT_ADAPTER` (GRPO from an existing adapter, bound to the S0 sha1), `SCREEN_MODEL`, plan Amendment 10 (S3c) | `6c73d0f` |
| #56 | `stop_grace_period: 1s` for sandbox and verifier containers (46.0 s to 27.9 s per lifecycle, verdicts unchanged) | `ea401a0` |
| #57 | One GRPO run over several harnesses: (task, harness) rows, per-harness servers, ledger and stop windows, 0-call rollouts dropped from the group | `38ef989` |
| #58 | `screen_swe.py --harness` | `a9996cb` |
| #61 | The frozen S3c dev set (36 SWE-Gym tasks outside the pool and the strata) and the dev-gate rules | `6392757` |
| #62 | `PI_MAX_OUTPUT_TOKENS`: one knob for the OpenEnv server's output cap and Pi's `maxTokens` | `0a06a37` |
| #64 | OpenCode v2 rollouts in OpenEnv: file watcher off in the agent's environment (start-up hang), title and compaction off in training, a FATAL finding makes a rollout not ok | `a2c4e94` |
| #65 | `screen_swe.py --purpose train`: training sampling and seam settings, `capture_refused` recorded | `d639e32` |
| #59 | S0c gate and band record for Amendment 10 (measured headroom) | `08c2f46` |
| #60 | Amendment 11: S3c's three attempts, the evaluation settings (training and dev at 8192, stratum A at the harness default) and the headroom | `5ff7217` |
| #66, #67 | Log updates: S3c start and OpenCode unblock; call-limit and oracle corrections | `432d869`, `c4319fa` |
| #68 | `HarnessConfig.env` passed to the Harbor agent (secrets rejected); `opencode-v2-noweb-nowatch` config | `5f70f20` |
| #69 | Amendment 12: joint runs, S3d, cap 120 GPU-hours | `27c2aae` |
| #84 | Log: Qwen4 screen frozen, S0 gate passed | `a89c0d8` |
| #85 | GPU memory peak logged per log interval | `7bf4b49` |
| #86, #88, #89 | Amendment 15: the first Qwen4 training run `q4-r1`, and how it is started | `af2da1a`, `1639563`, `b00e453` |
| #87 | Engine and OpenEnv stopped when a training run ends (`STOP_SERVICES=1`) | `813d52d` |
| #90 | Qwen4 run limits and stop rules of Amendment 15 | `11f3b60` |
| #91, #92 | Amendments 16 (a corrected v1 check) and 17 (attempt 3 unchanged) | `bd08b89`, `9cec7d5` |
| #93 | Pi's automatic compaction off in the training seam | `47acca1` |
| #94 | Amendment 18: two harness fixes, cap 145 GPU-hours | `30baacf` |
| #95 | A rollout whose adapter a weight sync unloaded (404 on record) is `stale_adapter`, not "no verdict" | `5159a4b` |
| #96 | Amendment 19: the reset cause, attempt 5 | `82293ae` |
| #97, #98 | `q4-r1` logged; its evaluation logged | `ffb8dc5`, `8a6367f` |
| #99 | Amendment 20: rejection-sampling fine-tuning of Qwen4 (`q4-rft1`), cap 160 GPU-hours | `afbbb83` |
| #107 | `q4-rft1` logged | `797311b` |
| #108, #109, #111 | RFT trainer, RFT data pipeline and its `--max-model-calls` option in the repo | `abb3fdf`, `dccb416`, `de64332` |
| #110 | Amendment 21: `q4-rft2` (stopped, see the log) | `02daf4b` |
| #112, #113 | `q4-rft2` stop logged, README status; Amendment 22: `q4-rft1` and Qwen4 base under OpenCode | `728ed71`, `b7f6cbf` |
| — | #63 (an eval-side `maxTokens` option) was closed unmerged | — |

## Log

### 2026-12-22: round closed

The owner closed this round. No GPU run is active and none is planned under the current cap (about 198 GPU-hours by working time, about 218 by engine uptime; the counting rule was not ruled on). All engines are stopped. Final readings are in [RESEARCH_SUMMARY.md](RESEARCH_SUMMARY.md); the planning numbers for resuming are in [NEXT_STEPS.md](NEXT_STEPS.md). Open: RQ2 rests on dask/dask only and was not replicated on stratum B; one-attempt OpenCode readings on 48 tasks are unstable.

### 2026-12-22: OpenCode repeat (Amendment 25): `q4-oc1` against Qwen4 base at the same time, exploratory harm shown, results unstable

**Setup.** `q4-oc1` (the adapter trained on OpenCode data only) and Qwen4 base (the bare model) ran at the same time on the same two engines, on the same 48 frozen OpenCode tasks (task-list sha256 `afb556411019e55fd4914efd5402708f179aae26e2f5b2aebd3db741e42eea77`), one attempt each, 6 in flight per arm, the settings of Amendment 22 (c); the run completed (48 rows per arm, no stop file, no infra errors, no task dropped). The analysis script (`oc_analyze_rep.py`, sha1 `34705a2153618359bd1b15c0465f1eb66b8c75cf`) was fixed before the run.

| | Qwen4 base | `q4-oc1` | Difference [95% CI] | Better / worse / ties |
|---|---|---|---|---|
| Solved (48 tasks, paired, bootstrap 10,000) | 17 (35.4%) | 10 (20.8%) | **-14.6 pp [-27.1, -4.2]** | 1 / 8 / 39 |

- By the pre-registered rule (upper bound below 0) this reads **harm shown**; sign test p = 0.039 (descriptive). Amendment 25 (c) applies: `q4-oc1` was picked as the best arm after the results were read, there is no multiplicity correction, and the 48 tasks have been read several times, so this is an exploratory reading of one arm.
- Cost per solved task rose (tokens 3.38x [1.44, 9.32], tool calls 2.97x [1.41, 6.94]); the per-trial medians are similar, the rise comes from fewer solved tasks and more trials at the 1,800 s cap (10 against 4); all those trials made model calls until the cap.
- **This conflicts with the earlier OpenCode line and both stay.** In Amendment 23's run `q4-oc1` solved 17/48 and read "no difference shown" against the earlier base run (not time-paired). Now it solves 10/48. Against its own earlier run 7 tasks flipped from solved to not solved and none the other way; base against its earlier run flipped 5 (3 up, 2 down). The earlier runs differ from this one in engine settings and load (rank-32 engines, two arms and 8 in flight for the base; three arms plus a Pi evaluation sharing the engines for `q4-oc1`), so these flips are not pure run-to-run noise, and with one repeat per arm they are a rough number only. What caused the drop is not determined.
- **How to read it.** The repeat ran at the same time as base and reads harm; the earlier +2.1 pp line was not time-paired. But it is one repeat, one attempt, and the cause of the drop from 17 to 10 is not determined. The size of the swing in one adapter between two runs also shows that a one-attempt reading on 48 tasks is unstable, so every earlier OpenCode "no difference shown" should be read as "not resolvable at this size", and the same instability applies to the `q4-rft1` harm reading of Amendment 22, which was also against a base run from another day. The OpenCode side of RQ2 (joint against merge, both arms at the same time) is not overturned by this, but it is subject to the same instability. It does not show that OpenCode-only training harms in general: one repository, one attempt per arm, a small training set, and the earlier run of the same adapter was not harmed.
- Effect on RQ1: unchanged in kind (no adapter shown to help both harnesses), with one more reading against the OpenCode-only adapter. Amendment 25 (b)5: no earlier reading is replaced and the RQ2 summary stays.

**Run record and GPU time.** Engines up 16:51:44Z; base ended 18:54Z, `q4-oc1` 19:15Z. The working window, smoke included, is 2.40 h on two GPUs = 4.8 GPU-hours (Amendment 25 estimated about 3.5). The engines then stayed up, idle, until 05:00Z the next morning (about 9.7 h on two GPUs, about 19 GPU-hours of idle uptime, no compute used): the monitor that should have reported the end had a 30-minute limit and expired, and the end was not noticed because the wait condition watched for an analysis file instead of the run manifests. They were stopped by container name, the proxy and samplers by PID. **Two totals, because the counting rule matters:** counting the working window, about 198.0 against the cap of 200; counting engine uptime, as Amendments 23 and 24 did, about 217.7, which is about 17.7 over the cap. The idle part was an operations failure and not research cost, but it exceeds the cap under the registered rule, and whether it is charged to the cap is the owner's decision, not made here. The wall limit was 3 h as in Amendment 25 and was not reached. The lesson: wait for both manifests and stop the engines in the same step. Report: `rl/qwen4/Q4RQ2-OPENCODE-REPEAT.md`.

### 2026-12-21: RQ2 on Qwen4: joint training better shown on Pi stratum A, not replicated on stratum B, no difference shown on OpenCode

**Question (Amendment 23).** With OpenCode trajectories added, is one adapter trained on Pi and OpenCode data together (`q4-joint1`, rank 32) better than the weight merge of the Pi adapter and an OpenCode-only adapter (`q4-merge1`: `q4-rft1` and `q4-oc1`, 0.5 / 0.5, `cat`, rank 64)? A third adapter, `q4-oc1`, was trained on the OpenCode data alone.

**Data.** OpenCode trajectories were collected through the OpenEnv capture seam (exact token ids, completion-only loss mask) on 68 tasks at sampling T 0.8, top_p 1.0, top_k -1 (evaluation keeps top_k 20): 272 attempts, 268 graded (4 refused by the capture seam), 171 of the 268 solved, 157 usable training rows on 59 tasks. A call limit of 100 per attempt was used for collection (a first pilot at 64 calls solved 3 of 12, with 8 of 9 failures at the limit; a second pilot at 100 calls solved 6 of 12). The 84,000-token row length limit was chosen after the second pilot and the memory smokes, so it is post hoc. The joint data is 304 rows (Pi 147, OpenCode 157). Training: LoRA r32 / alpha 64, 40 steps for `q4-oc1` and 76 for `q4-joint1`, peak memory about 246 GB of 262 GB; three rows are above 80,000 tokens. A long-context warning from the GPU library's convolution kernel appeared in the `q4-oc1` log; checked on its own, the convolution op matched its references at every length tested up to 84,000 tokens (that op only, one random input, batch 1; not the whole layer, and no length above 84,000).

**Pi, stratum A (141 tasks, one attempt per arm, the two arms ran at the same time on the same engines).**

| | `q4-joint1` | `q4-merge1` | Difference [95% CI] | Reading |
|---|---|---|---|---|
| Solved | 52/141 (36.9%); 52/140 = 37.1% on the 140 paired tasks (the dropped task is one joint did not solve) | 41/140 (29.3%) | **+7.9 pp [+1.4, +14.3]** | joint better shown |

- Only joint solved 17 tasks, only merge 6; sign test p = 0.035 (descriptive). The lower bound is close to 0 (observed CI half-width about 6 pp), so this is a result just past the pre-registered line, not a large effect. One merge trial is an `infra_error` and was dropped from both arms.
- Not time-paired (base and `q4-rft1` ran on other days, two attempts each): joint against base +2.8 pp [-2.8, +8.9], merge against base -5.0 pp [-10.7, +0.7], joint against `q4-rft1` +0.7 pp, merge against `q4-rft1` -7.1 pp [-13.9, 0.0]; all "no difference shown".
- H3 against base (same rules as before): supported for `q4-joint1` on stratum A (paired medians of tool calls, input and output tokens fall with CIs excluding 0; cost per solved task does not rise), not supported for `q4-merge1` (tool calls per solved task +7.6%).

**Replication on Pi stratum B (Amendment 24, same two adapters, 63 tasks in 5 repositories that are not dask, two attempts per arm, both arms at the same time).**

| | `q4-joint1` | `q4-merge1` | Difference [95% CI] | Reading |
|---|---|---|---|---|
| Solved (63 tasks, mean over 2 attempts) | 63.5% (80/126 trials) | 62.7% (79/126 trials) | +0.8 pp [-3.2, +4.8] | **not replicated** (no difference shown) |

- The run was complete (126 trials per arm, exit code 0, no stop file, no infra errors, no task dropped), so the pre-registered reading applies. Joint only 4 tasks, merge only 3, 2 tasks tied at 0.5; sign test p = 1.0 (descriptive).
- Not time-paired, one attempt each on other days: joint against base +0.0 pp [-6.3, +6.3], merge against base -0.8 pp [-7.1, +5.6], joint against `q4-rft1` -3.2 pp [-9.5, +2.4], merge against `q4-rft1` -4.0 pp [-12.7, +4.0]; all "no difference shown". H3 against base is not supported for either adapter on B (no paired median falls with a CI excluding 0; cost per solved task does not rise).
- **How to read it.** By Amendment 24 the RQ2 summary stays "joint training better", but it now carries "rests on dask/dask only; not seen on stratum B". On these 63 tasks the interval excludes an effect of +7.9 pp, which fits either a chance result on A or an effect specific to dask/dask; this log does not decide between them. B is easy for the base model (about 64% solved against about 34% on A), so a ceiling may hide differences there, and a "not replicated" is not evidence that the A result was wrong.
- Run record: engines up 15:42Z, arms 16:00 to 16:35Z; the third engine had to be started by hand after a container name clash with the stratum A run (its co-location check had passed); the analysis script (sha1 `7c8748acfa9d7df6aa66cab41639aef168df2efc`) was fixed before the run; four wording changes asked for in review (secondary and H3 lines marked "not read" and a "replication: not resolved" line when the primary is not resolvable, an H3 task-set note, a count of tasks with one attempt) were not applied because the primary was resolvable. About 2.6 GPU-hours from engine uptime (two engines 0.91 h and 0.90 h, plus a third engine on a co-located device for 0.83 h), so about 193 in total against the cap of 200. Report: `rl/qwen4/Q4RQ2-PI-EVAL-B.md`.

**OpenCode (48 frozen tasks, one attempt per arm, three arms at the same time).**

| | `q4-oc1` | `q4-joint1` | `q4-merge1` |
|---|---|---|---|
| Solved | 17/48 | 15/48 | 16/48 |

- Primary, joint minus merge: -2.1 pp [-8.3, +4.2], 1 better / 2 worse / 45 ties: **no difference shown** (pre-registered planning resolution about ±12 pp; observed CI half-width about 6 pp). No infra errors.
- Not time-paired, all "no difference shown": each arm against Qwen4 base (16/48); `q4-oc1` minus `q4-rft1` is +10.4 pp [+0.0, +20.8], lower bound exactly 0, so not "improvement shown".
- Cost: only `q4-merge1` against base has a cost-per-solved interval wholly above 1 (tokens 2.64x, tool calls 1.77x). `q4-merge1` had 11 trials at the 1,800 s cap against 6 and 6. Two of them first looked stalled; the session database shows they worked until the cap, and only OpenCode's event stream was incomplete. Result-row call counts of up to about 4 trials are undercounts (grading is not affected), so the `q4-merge1` cost may be slightly understated.

**RQ2 summary by the pre-registered rule.** Pi stratum A shows "joint better", OpenCode shows no difference and nothing opposite, so the rule's answer is **joint training better**; Amendment 24 adds that it rests on dask/dask only (not replicated on stratum B). What this does not say: OpenCode did not separate the arms at 48 tasks and one attempt (observed CI half-width about 6 pp), so "no difference shown" is not "no difference"; the Pi result rests on one harness, one repository (all stratum A tasks are dask/dask), one attempt and an interval whose lower bound is +1.4 pp.

**Confounds.** The two adapters differ in rank (32 against 64) as well as in how the data is combined; the OpenCode collection used top_k -1 and a 100-call limit, evaluation top_k 20 and no call limit; OpenCode rows reach 84,000 tokens against Pi's 32,768; base and `q4-rft1` are not time-paired and have two attempts against one; 157 OpenCode rows on 59 tasks is a small training set; `run.sh` labels the collection run "failed" (it counted 268 graded rows against 272 attempts) although it ended normally.

**Run record.** Both trainings were started on 2026-12-18 (`q4-oc1` was restarted after about one minute with its wall limit raised from 8 h to 10 h, before any result; recorded here, not in Amendment 23, which says 8 h), lost at about step 16 and step 25 when the host was shut down (no checkpoint existed), kept as failed attempts, and rerun from the start on 2026-12-21 with the same data and seed (`q4-oc1` used 7.75 h, `q4-joint1` 9.6 h of their limits). Adapter files: `q4-oc1` sha1 `fde058802ed6cfa117dc8483c41bc5a69a5d0111`, `q4-joint1` `4548c9a0770d960bd8d6258e3214354e8b8d27e2`, `q4-merge1` `1e35be1f6e87cda65917018720e65672259b8a72` (adapter_model files); data sha1 `aae731ee` (`q4-oc1`) and `8cb4c9053f37` (`q4-joint1`). GPU time: about 190.6 GPU-hours including the co-located third GPU, against the cap of 195 (earlier work about 154, an estimate; the lost run about 6.4; the two trainings about 17.4; the shared evaluation engines about 8.6 from approximate start times; the third GPU about 4.2). Reports: `rl/qwen4/Q4RQ2-OPENCODE-EVAL.md`, `rl/qwen4/Q4RQ2-PI-EVAL.md`, `rl/qwen4/RQ2-FEASIBILITY.md`.

### 2026-12-18: `q4-rft1` under OpenCode: harm shown on 4 tasks; H3 supported on Pi stratum A only

**OpenCode (Amendment 22).** `q4-rft1` (the Pi-trained RFT adapter) and Qwen4 base ran at the same time on the same two engines: 48 frozen OpenCode tasks (all dask/dask), one attempt each, OpenCode 2.2.7 with the file watcher off, 1,800 s per trial. Both runs completed; no infra errors and no trials without a model call.

| | Qwen4 base | `q4-rft1` | Difference [95% CI] | Better / worse / ties |
|---|---|---|---|---|
| Solved (48 tasks, paired, bootstrap 10,000) | 16 (33.3%) | 12 (25.0%) | **-8.3 pp [-16.7, -2.1]** | 0 / 4 / 44 |

- By the pre-registered rule (upper bound below 0) this reads **harm shown**. The whole difference is 4 tasks won by base and none by the adapter; the exact sign test on them is p = 0.125, one attempt, one repository.
- Per trial the adapter is cheaper (medians: tool calls 90 to 65, input tokens -26%, output tokens -31%; wall time about equal); both arms have 3 timeouts.
- **H3 under OpenCode: not supported.** On the 12 tasks solved by both, no median falls with a CI excluding 0. Cost per solved task over all 48 has point estimates above 1 with intervals that include 1 (tokens ratio 1.54 [0.86, 2.85], tool calls 1.37 [0.90, 2.25]): the adapter's per-trial medians are lower, but its totals are higher (tokens about 252M against 218M, +15%; tool calls +3%; a heavy tail) and it solved 4 fewer tasks.
- Endings inferred from token counts (OpenCode logs no explicit event): 5 to 6 trials per arm had a step input of 120,000 tokens or more (close to the engine's 131,072-token limit); none of them solved.
- Data note: 16 result rows (5 base, 11 adapter) had null tool and model call counts although the trials ran; they were recounted from OpenCode's event log, whose tool-use counts equal the result rows exactly where both exist (model calls within 1). `agentlab analyze` skips such rows.
- Confounds: the adapter was trained on Pi trajectories only (other system prompt, tools and context management); the LoRA path is slower; no repeat run, so no run-to-run noise was measured; the paired interval resolves about ±12 pp.

**H3 on the existing Pi results (CPU only).** H3 from RESEARCH.md: on tasks solved by both arms, median tool calls or tokens fall with a CI excluding 0, and cost per solved task over all tasks does not rise. The operational details (per-task means, strict "does not rise") were written after the Pi solve rates were known.

| Arm | Stratum | Solved by both | A median falls (CI < 0) | Cost per solved does not rise | H3 |
|---|---|---|---|---|---|
| `q4-rft1` | A | 51 | tool calls, input and output tokens | yes (tokens -27.8%, calls -20.9%) | supported (limits below) |
| `q4-rft1` | B | 37 | none | yes (tokens -37.2%, calls -18.3%) | not supported |
| `q4-r1` | A | 50 | none | no (calls +0.2%, strict reading) | not supported |
| `q4-r1` | B | 37 | none | no | not supported |

Limits of the stratum A reading: all 141 tasks are one repository (dask/dask); the base arm ran on other days and without the LoRA path; three metrics are read with "or", and the tool-call interval's upper bound is -1.0, close to 0.

**Reading for the research questions.** For Qwen4, one Pi-trained adapter does not improve both harnesses (RQ1): on Pi no change in solve rate is shown and calls fall; under OpenCode it solves 4 fewer of 48 tasks and its cost per solved task is not lower. On Qwen3.8 a different adapter (the reference, not RFT) was +4.2 pp [-8.3, +16.7] under OpenCode; this is not the same method on two generations, so it says little about RQ4. Joint against merged training (RQ2) is not run on Qwen4.

GPU time: about 3.3 GPU-hours (engines 1.64 h on 2 GPUs, smoke included). Total about 150.3 against the cap of 160. Reports: `rl/qwen4/Q4RFT1-OPENCODE-EVAL.md`, `rl/qwen4/H3-Q4.md`.

### 2026-12-17: `q4-rft2` stopped; the work goes back to the cross-harness questions

`q4-rft2` (Amendment 21: RFT on the 87 trajectories of 30 model calls or fewer, 3 epochs) passed its smoke and was stopped at 23:58Z after 4 of 33 steps, on the owner's decision. It has no `final/` adapter and is not evaluated; its output is kept as a stopped run. GPU time about 0.2 (smoke about 0.05, 10 minutes of training).

Why: since the base model changed to Qwen4, every training run and evaluation used Pi only, and the work had turned into finding a cheaper Pi adapter. The project's questions are cross-harness (README: one adapter for Pi and OpenCode, joint against merged training, cost, and transfer to another model generation). The next steps are:
- the H3 cost analysis of `q4-rft1` as defined in RESEARCH.md (tasks solved by both arms, and cost per solved task over all tasks) on the existing Pi results, CPU only;
- `q4-rft1` and Qwen4 base under OpenCode, time-paired, to see whether a Pi-trained Qwen4 adapter transfers to the other harness (RQ1, RQ4), under a new amendment within the remaining budget.

Before the repo trainer was used for `q4-rft2`, its GPU smoke on the `q4-rft1` data matched the experiment trainer's one-step result exactly (step-0 negative log-likelihood 0.23952442, gradient norm 0.1252). Total about 147.0 GPU-hours against the cap of 160.

### 2026-12-17: `q4-rft1` (RFT on Qwen4): fewer calls shown, no change in solve rate shown

`q4-rft1` is Amendment 20: supervised fine-tuning of a fresh LoRA on Qwen4's own solved Pi trajectories, chosen short first, after GRPO (`q4-r1`) showed no change. Everything below was fixed in Amendment 20 before any GPU work.

- **Data.** `rft1`'s selection rule with the differences the amendment lists: 384 clean solved trajectories with transcripts (95 from Qwen4 base, 289 from `q4-r1` adapters), none on an evaluation or dev task; exact re-tokenisation with Qwen4's template (99.1% of turns exact on the prompt); at most 4 per task, fewest model calls first. **147 trajectories on 48 tasks** (start floor 100 / 30), median 27 model calls (Qwen4 base on A: 98). 74 trajectories failed re-tokenisation only because their last message was the step-limit notice, not a model turn; dropping that notice would have given 157 on 51 tasks, but the frozen rule was kept (those trajectories all ended at the 64-call limit).
- **Training.** 2 epochs, 38 steps, learning rate 1e-4, one GPU, 1.8 hours, no stop rule near its limit (gradient norm at most 0.10). The smoke checked memory (peak 148 GB), a finite loss, the Qwen4 patch's own log line and dense attention, and a non-zero LoRA `B` after one step. The loss started at 0.175 (the model's own samples) and fell little (epoch means 0.185 and 0.176).
- **Dev screen** (go/no-go, nothing selected): 12 of 36 solved against `qwen4-base-dev`'s 15 (no-go at 9 or fewer), median tool calls 52 against 59: go.

**Primary (A, paired by task, bootstrap 10,000): `q4-rft1` - Qwen4 base = +2.1 pp, 95% CI [-2.8, +7.1]: no improvement shown.** Per-task rates 36.2% against 34.0% (trial rates 102/282 and 96/281); 22 tasks better, 17 worse, 102 tied.

| Pair | Stratum | Difference | 95% CI |
|---|---|---|---|
| q4-rft1 - Qwen4 base | A | +2.1 pp | [-2.8, +7.1] |
| q4-rft1 - Qwen4 base | B | +3.2 pp | [-4.8, +12.7] |
| q4-rft1 - `q4-r1` (context) | A | +2.8 pp | [-1.8, +7.4] |
| q4-rft1 - Qwen3.8 reference adapter (context) | A | -3.9 pp | [-9.2, +1.4] |
| q4-rft1 - Qwen3.8 S3c final (context) | A | -8.2 pp | [-14.2, -2.5] |

**Secondary, compactness (pre-registered in Amendment 20 (d)4), stratum A:**

| | Qwen4 base | q4-rft1 | Change |
|---|---|---|---|
| Tool calls per task (mean of 2 attempts), paired | 83.5 | 69.8 | **-16.4%, CI [-21.5, -11.5]** |
| Trials at the 100-call limit | 136 / 282 (48.2%) | 95 / 282 (33.7%) | -14.5 pp |
| Median tool calls / model calls per trial | 100 / 98 | 72 / 66 | |
| Median input tokens per trial | 2.39M | 1.31M | -45% |

Reading: **"fewer calls shown"** (the upper bound is below 0), **not "compact"** (the rule asks for a fall of at least 20% and a 100-call share of 38% or less; the second holds, the first does not). The solve-rate lower bound (-2.8 pp) is above the -5 pp trade-off line, so the fall in calls did not come at a shown cost in solve rate. On B, input tokens -24% and tool calls -8%. Latency rose (A median 233 s against 176 s), probably the LoRA serving path (single-stream speed in the smoke: 100 against 175 tokens/s), a confound of the serving setup.

Confounds for every table here: the base arm ran on 2026-12-11 and was not repeated, so it is paired by task only and no run-to-run noise was measured; base A was partly resumed after a host outage; the base engine served no LoRA; the adapter was trained on 32,768-token, 64-call trajectories at T 1.0 and is evaluated at 131,072 tokens, 100 calls and T 0.8; it covers part of the model's modules and was trained with the dense-attention approximation; there is no control run, so the fall in calls cannot be attributed to the short-first selection rather than to more Pi-specific exposure.

What this says:
- This is the first Qwen4 adapter for which the pre-registered "fewer calls" test is met: on A, 16.4% fewer tool calls per task, trials ending on the call limit from 48.2% to 33.7% (14.5 pp, 30% fewer), and 45% fewer median input tokens, with no change shown in solve rate (interval -2.8 to +7.1 pp). The same test on `q4-r1` gives -2.5%, CI [-7.3, +2.6] (fewer calls not shown), although its median input tokens on A were 11% lower than base's.
- It is still far from the Qwen3.8 reference's 14 tool calls, and it does not beat the Qwen3.8 reference or S3c final on solve rate; the best adapter in the project remains Qwen3.8 S3c final (44.3% on A).
- The training loss moved little, consistent with data the model already assigns high likelihood to; whether more epochs, a higher learning rate or a stricter length cut would push calls further is not tested and needs a new amendment.

GPU-hours: smoke 0.05, training 1.8, dev screen about 0.6, A/B about 8.4: about 10.9; total about 146.7 against the cap of 160 (Amendment 20 (e)).

### 2026-12-16: `q4-r1` evaluated: no improvement shown over Qwen4 base

The final adapter of `q4-r1` (24 steps, sha1 `1f3b5c45…bfc5`) was evaluated as in Amendment 15 (e): stratum A (141 tasks x 2) and B (63 x 1), Pi, the settings of `qwen4-base-final`, served as a LoRA module; the adapter was checked to change the output before any trial. Run `q4r1-final` (directory `q4r1-eval`; engines 10:47Z to about 15:15Z on two GPUs, about 9 GPU-hours), 345 trials, all graded, no infrastructure error.

**Primary (A, paired by task, bootstrap 10,000): q4r1 - Qwen4 base = -0.7 pp, 95% CI [-5.0, +3.9]: no improvement shown.** Per-task rates 33.3% against 34.0% (trial rates 94/282 = 33.3% and 96/281 = 34.2%); 14 tasks better, 17 worse, 110 tied.

| Pair | Stratum | Difference | 95% CI |
|---|---|---|---|
| q4r1 - Qwen4 base | A | -0.7 pp | [-5.0, +3.9] |
| q4r1 - Qwen4 base | B | +0.0 pp | [-7.9, +7.9] |
| q4r1 - Qwen3.8 reference adapter (context) | A | -6.7 pp | [-12.4, -1.1] |
| q4r1 - Qwen3.8 S3c final (context) | A | -11.0 pp | [-17.0, -5.3] |

Confounds for every table here: the base arm ran on 2026-12-11 and was not repeated, so it is paired by task only and no run-to-run noise was measured; base A was partly resumed after a host outage; the base engine served no LoRA; the adapter was trained at 32,768 tokens, 64 calls and T 1.0 and is evaluated at 131,072 tokens, 100 calls and T 0.8; the adapter covers only part of the model's modules (attention, linear-attention projections and shared experts).

Cost against Qwen4 base (medians per trial; the arms ran at different times, the adapter on a LoRA engine):

| | A: q4r1 / base | B: q4r1 / base |
|---|---|---|
| Model calls | 86 / 98 | 28 / 24 |
| Tool calls | 98 / 100 | 30 / 24 |
| Input tokens | 2.13M / 2.39M | 225k / 157k |
| Latency (s) | 262 / 176 | 73 / 46 |

What this says:
- 24 steps of GRPO from a fresh LoRA showed no change in Qwen4's solve rate (on A a gain of 5 pp or more is excluded; B's interval is about ±8 pp), and did not make it compact: the median trial on A still uses about 100 tool calls (the Qwen3.8 reference uses 14), and 45% of A trials still reach the 100-call limit (base 48%). Model calls and input tokens on A fell by 11 to 12%, but on B input tokens (+43%) and tool calls (+25%) rose by more than 20% (the cost guard of Amendment 15 (e) calls that out; model calls +17%), and latency rose on both, part of which is LoRA serving; no cost gain is claimed.
- The number of calls did not fall in 24 steps; why is not tested, nor whether more steps, a reward for length, or a start from imitation would change it.
- The best adapter in this project remains the Qwen3.8 S3c final (44.3% on A).
- What `q4-r1` did deliver is a training path for Qwen4 that runs 24 steps without an infrastructure stop, after the four defects of the entry below were fixed.

Total about 136 GPU-hours against the cap of 145. Amendment 18 (e) names RFT as the next method if GRPO is not pursued; nothing further is started without the owner.

### 2026-12-14 to 2026-12-16: `q4-r1`, the first full Qwen4 training run, after four stopped attempts

`q4-r1` is GRPO on Qwen4 base with a fresh LoRA (rank 32), Pi only, the 38-task band, 24 steps of two groups of 8 rollouts, learning rate 1e-5, 64 model calls and 32,768 tokens per rollout (Amendment 15). It took five attempts; every failed one is kept with its output and logs.

| Attempt | Steps | Stopped by | Cause | Fixed by |
|---|---|---|---|---|
| 1 | 0 | the v1 logprob check | the check measured engine noise: prompt log-probabilities beyond 2,048 tokens are not reproducible between identical requests | Amendment 16: a check on 2,000-token prefixes and on sampled tokens |
| 2 | 11 | no verdict, 13 of 50 | 10 `no_turns` (connection resets) and 6 rollouts refused after Pi compacted its context | (resets misread as load, Amendment 17) |
| 3 | 6 | no verdict, 11 of 50 | 3 compaction; 8 rollouts whose adapter a weight sync unloaded (404) | Amendment 18: compaction off in training (#93); such rollouts recorded as `stale_adapter` (#95) |
| 4 | 14 | no verdict, 14 of 50 | 14 `no_turns`: stale Docker drop rules in the host firewall for the subnets reached after about 100 rollouts | Amendment 19: the rules removed on the owner's approval, a launch check, a probe that passed on all 4,096 training subnets (Amendment 19 (c) asked for 1,024) |
| 5 | **24 of 24** | — | — | — |

Attempt 5 (`out/q4-r1`, code `82293ae`, 2026-12-16 08:33Z to 10:46Z): 248 rollouts, 235 graded, 5 `stale_adapter`, 8 closed, **0 without a verdict**; no gate came near its limit (sampling log-probability difference 0.024 to 0.043 against 0.181, importance ratio at most 18.7 against 100, gradient norm at most 0.26). Final adapter sha1 `1f3b5c45…bfc5`. The step-11, step-6 and step-14 adapters of attempts 2 to 4 are kept and not evaluated.

What was learned about the harness, beyond this run:
- The capture check refuses a rollout in which Pi compacts its context; training now runs Pi without compaction (a rollout that outgrows the context ends as `context_limit` and is graded; checked on 16 rollouts, 12 of them past 24,000 tokens).
- TRL unloads adapter `v{N-2}` when it loads `v{N}`; a rollout that spans two close weight syncs loses its adapter. It is stale by rule and dropped anyway, so it is no longer counted as an infrastructure failure, but only with the engine's 404 on record.
- The resets that stopped attempt 4 were not load: a dropped connection between the sandbox's egress sidecar and its inference forwarder on subnets that still had leftover per-address drop rules. Reproduced with plain Docker, no GPU. How the rules were left behind is not known. The resets of attempt 2 and those the evaluation runner had rerun as infrastructure errors in the base evaluation look the same (their subnets were not checked).
- Two diagnoses in this period were wrong at first and were corrected in the plan: "all attempt 3 failures were compaction" (8 of 11 were the unloaded adapter) and "the resets are load or timing".

Cost: about 126.9 GPU-hours spent by the end of attempt 5 against a cap of 145 (Amendment 18 (f)); the evaluation of the final adapter (stratum A 141 x 2, stratum B 63 x 1, against `qwen4-base-final`, Amendment 15 (e)) started at 10:50Z (run `q4r1-final`) and added about 8.9. Its result is in the entry above.

### 2026-12-14: Qwen4 training screen frozen; S0 passed its gate (Amendment 14)

The screen and S0 ran on 2026-12-11 and were recorded on 2026-12-14.

Screen: stage 2 (50 tasks, 3 attempts each, 150 graded rows, no infra errors) found 26 tasks with a solve count of 1 or 2 out of 3 (distribution of solved attempts 0/1/2/3 over tasks: 9/11/15/15). Union with the stage 1 band (12 tasks): **38 tasks**. Band hashes (sha256) `8685b91c…4f83` (stage 1), `c5d494ea…d7f2` (stage 2); union index `78847c48…3067cc`.

S0 (`s0-qwen4`, 3 steps, Pi only, 32,768 context, gradient accumulation 2, fresh LoRA with B = 0, rank 32): **gate PASS**, no trigger line. Gate limits were rebased on the measured engine floor F = 0.0905 (standard error 0.0121 from 8 prompts, may overestimate; limit 2F = 0.181, trigger 1.5F = 0.136, importance ratio at most 100). The run would also have passed at the original F = 0.07 (mean over steps 0.0363 against a trigger of 0.105), so the rebase does not decide the outcome.

| Step | `sampling_logp_difference/mean` | importance ratio max | loss | grad norm | trainer `step_s` |
|---|---|---|---|---|---|
| 1 | 0.033 | 4.9 | 0.049 | 0.079 | 62.7 s |
| 2 | 0.039 | 14.3 | 0.037 | 0.083 | 20.1 s |
| 3 | 0.037 | 3.8 | -0.007 | 0.108 | 11.0 s |

The trainer `step_s` excludes waiting for rollouts: `perf/step_s` was 239.6 s and 179.6 s for steps 2 and 3, of which 219 s and 164 s were rollout wait.

What this shows: the Qwen4 trainer (layer-type rewrite, tree convolution, FP8 dequantised load, gradient checkpointing with LoRA) runs three steps mechanically with finite loss; vLLM accepted the dotted `target_modules` and loaded the adapter versions v1 to v4 at runtime; the adapter B norm grew from 0.0704 to 0.0889. Peak GPU memory was about 146 GB in two-minute `amd-smi` samples (no OOM; rows up to 30.6k tokens).

What it does not show, and what is open:
- **No trained-model quality.** Three steps on one fresh adapter say nothing about solve rate. Qwen4 base is 34.2% on stratum A against 40.1% for the Qwen3.8 reference adapter; whether a LoRA trained from scratch can learn the compact behaviour (base median 100 tool calls, capped at the call limit; the 40.1% and 34.2% are different models, not time-matched) is the open question.
- Not done: the logprob comparison of adapter v1 against base and v2 against v1 on fixed prompts; `max_memory_allocated` was not logged (the 146 GB figure includes the allocator cache); the A matrices did not change at three decimals (norm 51.644 at both checkpoints), so gradient flow into A is not shown; the routed experts and MTP are not adapted.
- The FP8 weight load took 14 min 26 s (plan: about 1 min), so every real run needs about 15 minutes of start-up unless a BF16 copy is written.
- Eight rollouts ended with "rollout produced no capture" 14 s after training stopped. They were dispatched for a step that never ran and are a shutdown artifact: their rows have status `closed`, which the stop-rule ledger does not count (the 24 completed rollouts had 0 verifier failures and 0 without verdict). Only a raw count over the last 32 rows of `rollouts.jsonl` would read 25% without verdict, so analysis of a run must leave `closed` rows out.
- Cost: S0 used about 1 GPU-hour; the training engine then sat idle for about 58 hours after the run ended because the run-end event was not acted on, and a screening engine sat idle for about 90 minutes. Real runs need an owner who acts on the run-end event.

Next: Amendment 15 (a Qwen4 training run with its own budget and stop rules) before any real run; none has started.

### 2026-12-11: Qwen4 base measured on stratum A and B; training screen for Qwen4

- **Qwen4-35B-A3B base, no adapter** (stratum A 141 tasks x 2, B 63 x 1; the settings of the Qwen3.8 final evaluation: T=0.8, top_p 1.0, top_k 20, reasoning off, 131,072 context, Pi 1,800 s and 100 turns; one run, nothing tuned; 282 of 282 A trials and 63 of 63 B trials have a verdict, 0 infrastructure errors after the merge of the interrupted run and two reruns by `merge_qwen4.py`, the rule of `merge_resumed.py` carried over: a graded row is never replaced; A has 1 verifier error, so 281 of 282 are graded):
  - **A: 96 of 281 graded solved, 34.2% (Wilson 95% [28.9, 39.9]); B: 40 of 63, 63.5% [51.1, 74.3].** The 15/36 (41.7%) of the 36-task dev run was measured with other settings (T=1.0, 64 calls, 65,536 context, 36 tasks) and is not comparable with A; it is not a failed replication.
  - Against the Qwen3.8 arms (different model and time, not time-paired): Qwen4 - Qwen3.8 base +5.7 pp on A (CI [+0.7, +10.6]); Qwen4 - reference -6.0 pp (CI [-11.0, -1.1]); Qwen4 - s3c-final -10.3 pp (CI [-15.2, -5.3]). On B the differences are within noise.
  - **Cost, medians on A:** 2.39M input tokens, 100 tool calls (capped by the turn limit), 176 s per trial, against 132k, 14 and 65 s for the reference and 1.52M, 83 and 208 s for Qwen3.8 base. 136 of 282 A trials (48%) used the whole 100-turn budget (25 of them solved), as Qwen3.8 base did (43%); the reference and s3c-final did so in 1%.
  - Reading: in cost, Qwen4 base resembles Qwen3.8 base (about half of the trials use the whole turn budget); in solve rate it lies between Qwen3.8 base (higher, CI excludes 0) and the reference (lower). On Qwen3.8 the reference adapter added 11.7 pp and cut median tool calls from 83 to 14. Whether LoRA training can do the same on Qwen4 is the open question; no Qwen4 adapter exists yet.
- **Qwen4 training screen** (Amendment 14): the 38-task Pi band screened with the Qwen4 base through the training seam, 3 attempts each, gave solved counts 0/1/2/3 of 11/6/6/15 tasks: a band of 12, below the floor of 16, so the 50-task larger band is screened next. The first screen attempt failed on a missing engine flag for exact token capture (114 infrastructure errors of 0.4 to 1.4 s each, no result; the rows are kept as the attempt-1 file next to the rerun), and was rerun.
- **Trainer:** pull requests 76 and 79 add Qwen4 support and the model-dependent S0 gate; the dense-attention approximation was measured against the engine's own prefill and decode (Amendment 13). S0 has not run.

### 2026-12-09 to 2026-12-11: stratum A final result, joint Pi + OpenCode run, larger band; model change decided

- **Stratum A, final** (141 tasks x 2 attempts, 282 trials per arm; B 63 x 1; the interrupted base and s3c arms were resumed, the merge rule is in `merge_resumed.py`, raw files untouched; 0 infrastructure errors after the merge):
  - **s3c - reference:** A +4.3 pp (44.3% vs 40.1%), CI [0.0, +8.5], better/worse/tie 22/11/108, sign p = 0.080; B +6.3 pp, CI [+1.6, +12.7], 4/0/59. The pre-set primary test (at least +5 pp with a CI excluding 0) is **not met** on A. The s3c trials in the resumed runs are not time-paired with reference.
  - **Cost guard** (median input tokens, wall time and tool calls within +20% of reference): **failed on A** (+31%, +35%, +29%); met on B (+3%, -11%, 0%).
  - **s3c - base:** A +16.0 pp, CI [+9.9, +22.3]. **reference - base:** +11.7 pp. **RFT - reference:** -0.7 pp, CI [-6.0, +4.6]; **RFT - s3c:** -5.0 pp, CI [-9.9, -0.4], i.e. s3c is higher (the RFT arm ran late and is descriptive).
- **OpenCode evaluation** (48 frozen tasks, single attempt, file watcher off, 34 of 93 graded trials hit the 1,800 s cap): base 25.0% (12/48), reference 29.2% (14/48); +4.2 pp, CI [-8.3, +16.7], not significant. Reference used 0.57M median input tokens against 1.87M and 32 tool calls against 68.
- **Joint Pi + OpenCode run:** S0 passed (3 steps, logp gap 0.008 to 0.019, IS max 6.6). The longer run `joint-g1` stopped itself after 10 steps on the Pi duration rule (median rollout time 631 s over the last 24, limit half of 1200 s), using 4.9 of 8 GPU-hours. Training-time rollouts (not an evaluation): Pi 73/132 solved, OpenCode 48/69. Risks: 35% of OpenCode rollouts ended on the 65,536-token context limit; steps 2, 4 and 9 had almost no valid samples; 77 stale samples dropped. Stability gates held (logp gap 0.010 to 0.015, IS max 7.9). **Pi dev evaluation of the final adapter** (36 frozen dev tasks, one attempt each, run at the same time on two engines): reference 14/36 (38.9%, Wilson 95% [24.8%, 55.1%]), joint-g1-final 14/36; paired difference 0.0 pp, bootstrap CI [-13.9, +13.9], better/worse/tie 4/4/28, sign p = 1.0. No measurable effect of the 10 joint steps on Pi; with 36 tasks the CI is wide (±13.9 pp), so only large differences are excluded. The reference scored 13/36 in the earlier dev gate and 14/36 here (single samples at different times; one task is within noise). The median wall time was longer (229 s against 136 s), while p90 and max were lower (583 s and 976 s against 626 s and 1,228 s). The OpenCode dev check was not run. Per-trial token and tool-call counts were not recorded by the screener, so no cost comparison exists for this run.
- **Larger screen:** 227 tasks passed oracle and nop (34 mypy tasks left out), 3 attempts each by the reference; the frozen band has 50 tasks (27 SWE-Gym, 23 SWE-smith-py). Solves out of 3 (0/1/2/3): SWE-Gym 64/9/18/23, SWE-smith-py 43/9/14/47. S3d was cancelled.
- **Decision:** the base model will change to Qwen4-35B-A3B (Apache-2.0). Adapters trained on Qwen3.8-27B do not carry over; the pipeline, task sets, dev set and analysis do. Next: serving test, base score on the same 36 dev tasks, then a budget request.

### 2026-12-04 to 2026-12-08: S3c result, dev gate, RFT, GPU-time ledger; stratum A interrupted by a host outage

- **S3c** (attempt 3, code `6392757`, init adapter sha1 `322ca5a5`; `rl/grpo-swe/out/s3c`): 04:27 to 07:25Z, 15 optimiser steps, then the duration stop (median agent time of the last 24 rollouts 611 s, above 600 s). This is an evaluated stop class, so `final/` (identical to checkpoint 15) is the primary arm. Stability: loss finite, logp gap 0.011 to 0.017 (gate 0.02), IS max 1.6 to 3.6, grad norm 0.056 to 0.152, 10 to 45 samples and 1 to 6 groups a step. 440 rollouts: 411 graded, 15 without a verdict (3.6%, against 12% in attempt 2 before `PI_MAX_OUTPUT_TOKENS`), 235 solved (57%). The training solve rate shows no trend (by fifths 0.60, 0.61, 0.57, 0.51, 0.57). The weights moved: the B matrices are 8.6% from the init at step 4 and 17% at step 15. The window median wall swung between 77 and 689 s over the run, so the stop reflects the task mix of the last groups (5 of the last 24 rollouts hit the 1,240 s timeout).
- **Dev gate** (36 frozen SWE-Gym tasks outside the pool and strata, all arms at the same time on two engines, 216 rollouts, all graded): base 7, reference 13, s3c step 4 11, step 8 16, step 12 12, final 14. final − reference = +2.8 pp (CI −13.9 to +22.2, 6 wins / 5 losses); final − step 4 = +8.3 pp. Both pre-registered conditions hold, so **go** to stratum A. Read plainly: not worse than the reference, no clear gain, and the checkpoint curve is not monotone. The one clear difference is reference − base = +16.7 pp (CI +5.6 to +30.6), which agrees with the final evaluation.
- **Where S3c's GPU time went** (`analysis/s3c-gpu-time.md`, `analysis/s3c-token-ledger.md`, `token_ledger.py`): trainer busy 24%, waiting for rollouts 75%; engine generating 96%. Of 4.78M generated completion tokens, on one exact base: 37.1% in the loss, 7.8% in consumed samples but outside the loss, 19.9% stale drops, 14.4% zero-std groups, 4.2% closed or unverified, and 16.6% queued, unscored or in flight at the stop. An earlier estimate of 62% "trained" mixed these last lines in and is withdrawn. Agent-side token counts match the engine's (96.3%, with the rest in flight at the stop). The largest levers are the stale drops and the zero-std groups.
- **RFT baseline** (`rl/rft/out/rft1`, run `rft1-20261204T0719Z`, frozen `rft_plan.md`): 2 epochs, 42 steps, from the reference adapter on the reference's own solved band rollouts; 1.84 GPU-hours; epoch losses 0.538 then 0.506; peak 98.5 GB. A first attempt failed in data preparation (a trained span ran one token past its sequence) and is kept. **Not evaluated yet.**
- **Stratum A** (base, reference, s3c-final, the final run's setup, harness default output limit) started at 08:41Z and was **interrupted at 09:54Z**, when the host went down. It came back on 2026-12-07; the cause is not known to us. About half of each arm had finished. These partial results are biased toward fast tasks, so they are not reported as a result. Amendment 10 allows one stratum A run, and this run did not finish, so it is rerun in full, with the partial run kept aside.
- **Load incident:** in the hour before the outage, the host load reached 700 to 880 three times. The cause was oracle/nop verifier containers of the larger screen: each mypy test run forks a worker per host CPU. Those runs were paused, then terminated. From now on, verifier checks run one container at a time.
- **Not run yet:** the OpenCode evaluation of base and reference (48 frozen stratum A tasks; 24 of their images built), the larger reference screen (269 tasks pass the leak gates; oracle/nop partial), S3d, the joint S0 and the joint GRPO run.
- **Next, in order:** rerun stratum A (base, reference, s3c-final), with the RFT dev arm alongside and rft-final added on dev ≥ reference; the OpenCode evaluation; the screen, then S3d (Amendment 12); then the joint S0 and a short joint GRPO run.

### 2026-12-04: S3c from the reference adapter; OpenCode rollouts unblocked

- **Why S3c:** the failure taxonomy of the final evaluation (deterministic rules; 15 randomly drawn trials hand-checked against the raw logs, all agreeing; `final/analysis/taxonomy/`, `handcheck.py`) shows that base and the S3 adapter fail mostly by exhausting the 100-call budget (55% and 54% of failures), while the reference fails mostly by stopping with edits in the right files whose target tests still fail (70% of its failures). S3's behaviour matched base. S3c therefore starts from the reference, and its pre-registered threshold is +5 pp over the reference on stratum A, with the CI excluding 0 and a +20% cost guard (Amendment 10).
- **Where GPU time went in S3** (`analysis/gpu_time.py`): trainer busy 9%, idle waiting for rollouts 89%; engines generating 46%; of the generated tokens, by rollout share, 41% were trained on, 33% were dropped as stale, 19% came from zero-std groups and 8% from closed or unverified rollouts (an estimate apportioned by turns; the exact trained completion tokens are 29% of the engine's output tokens). S3b at GA 6: trainer 27%, engines 70%, 4% stale drops. The "about 350 s outside the agent" figure was an artefact of a windowed gauge; dispatch-to-result overhead is a few seconds (1.3 to 5.8 s in S0c).
- **Band and gate:** the reference screen (534 rollouts) gives a band of 38 tasks (below the 48 floor; proceeded as in Amendment 7). S0c passed on 2 steps: logp gap 0.011 / 0.014, IS max 2.05 / 1.69, median 15 turns (the reference's behaviour).
- **Two failed attempts, kept:** attempt 1 stopped on the no-verdict rule (11 of 50): on the OpenEnv training path, Pi's `maxTokens` was unset (so Pi's default of 4096 applied, and the server capped replies at 4096 too) and long turns were truncated, Pi retried, and the capture no longer matched the trace (`turn_mismatch`). Attempt 2 changed TRL's limit, which does not reach Pi, and was stopped. Attempt 3 runs with `PI_MAX_OUTPUT_TOKENS=8192` (PR #62): 1 no-verdict in its first 118 rollouts, 5 steps in its first hour (Amendment 11).
- **OpenCode:** 0-call hangs were caused by OpenCode 2.2.7 hanging at start when the host refuses new inotify instances; with the file watcher off in the agent's environment, 8 of 8 rollouts started; a call over the budget is answered by the proxy with a terminal assistant message, and OpenCode ends with exit 0 and no findings after exactly 3 model calls at a limit of 3 (4 of 4; `budget_stop_count` 1, no retries), and with compaction off a long conversation keeps one root, while the control with compaction on splits into two roots. All of this is on a scripted endpoint (evidence in `rl/multiharness/OPENCODE-STATUS.md` and `rl/multiharness/ocjoint/`; scope in `docs/RL_GUIDE.md`), not yet on a real engine. 36 of the 38 band tasks have OpenCode images that pass the leak gate (2 pydantic tasks fail it; `rl/multiharness/ocband/`); oracle scores 1 and nop 0 on all 36 (`rl/multiharness/ocband/oracle-nop-results.txt`).
- **Next:** S3c ends around 10:30Z; then the dev curve (base, reference, 3 checkpoints, final; 36 tasks), the dev gate, and, if it passes, the single stratum A evaluation. In the GPU window after it: the OpenCode screen (43 tasks x 3: the 36 band tasks plus 7 earlier OpenCode tasks) and a joint S0.

### 2026-12-03: final three-arm evaluation: H1 holds, the S3 adapter shows no measurable difference from base

- **What:** base, reference, trained (S3) and, on stratum A only, S3b, all paired in one run on two engines. Stratum A
  is SWE-Gym, 141 x 2; stratum B is SWE-smith-py, 63 x 1. Run directories `${AGENTLAB_EXPERIMENTS_DIR}/rl/grpo-swe/final/runs/`,
  analysis `final/analysis/final-final.txt`. Report: [swe-grpo-run1-final.md](swe-grpo-run1-final.md).
- **Result:**
  - **Reference vs base, A:** +8.5 pp (32.4% to 41.1%, CI [+2.1, +14.9], p = 0.015), with 16 tool calls against 79,
    145k input tokens against 1.63M, and 82 s against 226 s median latency.
  - **B:** no difference for any arm. Base solves 68%.
  - **Trained (S3) vs base, A:** -3.9 pp, CI [-9.6, +1.8]. Its behaviour matches base: about 80 tool calls.
  - **S3b vs base, A:** -2.8 pp, also not significant.
  - **Infrastructure:** one error in 1,317 trials.
- **Reading:** no measurable change in solve rate or median behaviour. A regression of up to about 10 points is not
  excluded. This is consistent with, but not shown to be caused by, the small budget (19 steps of 1 to 4 samples) and the
  zero-initialised start. The pipeline itself works end to end.
- **Incident:** the pair-A guard crashed on a slow hourly GPU check, and pair B started early. It was stopped within 6
  minutes and rerun after pair A. Latency from 15:55 to 16:00Z is contaminated; outcomes are unlikely to be affected.
- **Spent:** about 8.0 h of wall time on two GPUs (16 GPU-h). That is under the 31.5 GPU-h predicted, because the
  rate was about 82 trials per GPU-hour (1,317 / 16), against r = 41.8.
- **Next:** S3c, GRPO initialised from the reference adapter, with a band screened under the reference policy
  (Amendment 10). The per-rollout overhead outside the agent was measured: 5-7 s (see the correction below).

### 2026-12-03: S3b stopped on the duration rule (Amendment 9, PR #52)

- S3b (gradient accumulation 6) reached two groups in flight (peak 16). It stopped itself after 5 steps, when the median
  `rollout/duration_s` hit 614 s against the 600 s limit. The agent's own median wall time was 256 s, so an estimated
  350 s per rollout went outside the agent. That is a window mean minus a median, not a measurement. **Correction (2026-12-04):** it was an artefact of the gauge (a mean over log windows that held only stragglers); the measured overhead is 5-7 s a rollout (measured on S3b group 0), so S3b's stop was probably false (its data stand). S3c stops on the agent's own time (Amendment 10).
- By the Amendment 8 fallback, S3 is the trained arm and S3b is an extra, descriptive arm. PR #53 records dispatch,
  overhead and teardown times per rollout, so that the next run can split that time.

### 2026-12-03: S3 throughput finding, Amendment 8 (PRs #48, #50) and the `GRAD_ACCUM` override (PR #49)

- **Finding:** S3 trained at about 9 optimiser steps an hour with 1 to 4 samples a step. The cause is the generator's token allowance in TRL 1.19.0, not the endpoint. New groups start only while the produced plus in-flight tokens stay under
  `max(max_staleness, 1) x gradient_accumulation_steps x token_budget`, here 1 x 1 x 65,536. One group of 8 SWE rollouts is about 200k tokens, so a second group never started: **one group, 8 rollouts, was in flight instead of 16** (S3's own
  mean was 4.4 in flight), and the trainer waited 183 to 1,256 s for each whole group. A group needed 3 to 4 steps to consume, so **about a third of the generated samples were dropped as stale**. A group whose rewards were all equal gave no sample
  and no tokens.
- **Amendment 8 (PRs #48, #50):** S3 is not changed and its result is read as pre-registered. **S3b**, a second training run, uses `GRAD_ACCUM=6` (about 290k to 315k tokens of allowance after the first step, so two groups fit). The rule that decides a
  restart is fixed in advance, before S3b ran: the **peak** number of rollouts in flight between the end of step 1 and the end of step 3, from each rollout's own start and end times, must reach 12; if it does not, S3b is stopped and restarted once at
  `GRAD_ACCUM=8`, the cap. TRL's own `rollout/concurrency` is not used: it is sampled after a group finishes, when nothing runs.
- **Code (PR #49):** `gradient_accumulation_steps` is a `Run1` field (default 1, so S3's value is unchanged); `GRAD_ACCUM` overrides it (1 to 8) and goes to `plan.json`; the trainer logs the peak and the mean in flight when step 4 ends or 460 s
  after step 3, and `scripts/rl/concurrency_check.py` prints the same. The RL guide explains the gate with S3's numbers.
- **Not yet known:** whether GA 6 reaches the peak of 12, and whether the larger step (about one and a half groups of samples) trains as well. Off-policy cost is expected to be no worse than S3's (staleness stays at most 1).

### 2026-12-03: S3, the first trained LoRA (19 steps)

- **What:** S3 trained a LoRA on the 39-task band (Amendment 7), 8 rollouts per task, `max_staleness` 1, gradient accumulation 1, 16 rollouts allowed in flight (about 4.4 on average, see the entry above). Run directory
  `${AGENTLAB_EXPERIMENTS_DIR}/rl/grpo-swe/out/s3` (`summary.json`, `log_history.json`, `rollouts.jsonl`, `plan.json`), code at `58ce578`, adapter and checkpoints kept there, not in git.
- **Result:** **19 steps**; the run stopped itself 15 minutes before the 2 h wall limit, saved, and wrote its log. Logprob gap between sampler and trainer 0.005 to 0.012; importance-sampling ratio (max) 1.40 to 2.13, far from the stop
  threshold of 20; loss finite at every step. **136 rollouts, 121 graded, 53 solved** during training. Ended on: done 64, call limit 63, agent timeout 1, no recorded reason 8 (the 8 rollouts that were closed). 7 further rollouts ended without a verdict.
  Median step time about 240 s over the 18 steps that have one (7 of them took 29 to 41 s, 11 took over 200 s), with the slowest steps (up to 1,294 s) caused by hung tool calls.
- **What this is not:** rewards during training are not an evaluation. They come from the policy that is being changed, on the band chosen because the base policy solves those tasks sometimes, and 53 of 121 says nothing about
  held-out tasks. The effect of S3 is measured only by the final three-arm evaluation.

### 2026-12-03: S2 result: the band is 39 tasks, below 48 (Amendment 7, PR #47)

- **Result:** 381 rollouts, 380 graded. Solved by source: **SWE-Gym 50 of 240 (20.8%)**, **SWE-smith 73 of 140 (52.1%)**. The band (tasks the base policy solves some of the three attempts but not all) has **21 SWE-Gym + 18 SWE-smith = 39 tasks**, below the
  plan's gate of 48.
- **Decision (Amendment 7, PR #47):** the gate is a decision floor, not derived from a result, and is not changed; the amendment records that S3 runs on the 39 tasks rather than on a backup set, and S3's `band-note` carries the band hashes.

### 2026-12-03: S2 started: screening of the pool with the base policy (127 tasks, 64 calls)

- **What:** S2 runs the base policy on the SWE-Gym pool (80 tasks) and the SWE-smith pool (47 tasks: the 60 drawn, minus 13 whose problem statement is empty), three attempts each, on two serving engines, 16 rollouts in flight per engine, to find the band: tasks the
  base solves sometimes but not always (the plan needs at least 48). It runs at 64 model calls per rollout (Amendment 5) and under the same context limit as S3 (65,536). It started on 2026-12-03 and was **still running** when this entry was written; its
  result is not in here yet.
- S3 follows it: stage the band, one serving engine, the trainer on the other GPU, 2 h wall limit, with the `ended_on` and step-time logging of PR #44.

### 2026-12-03: Empty problem statements in SWE-smith (PRs #41, #43), Amendment 6: stratum B is 63 tasks

- **Finding:** S2's staging showed SWE-smith tasks whose `instruction.md` is blank: the agent gets no task at all, and OpenEnv looks tasks up by instruction text, so blank tasks collide. In the built dataset **8,144 of the 36,590 SWE-smith-py tasks** are blank
  (82 of the 106 repositories; none loses all of its tasks; `fvcore` and `boltons` lose about 85%). SWE-Gym has none (0 of 1,790), nor has SWE-rebench (0 of 21,336 rows).
- **Fix:** `prepare.py` leaves such tasks out with a counted reason and refuses to write one (a rebuild gives 28,446 tasks and changes the dataset's `tasks_hash`; the built directories were not rebuilt). `selection pool` skips blank tasks, recorded in the rule
  only when it applies, so other selections keep their hash; `selection pool --include-blank` reproduces a pool drawn before the guard; `selection stage` refuses a selection that holds one, before it writes anything; `selection eval` keeps them.
- **What it hit:** 13 of the 60 tasks of the SWE-smith pool (one each in 13 repositories; they were taken out of S2's staging before any screening) and **5 of the 68 stratum-B tasks** (2 of `gweis/isodate`, 3 of `python-openxml/python-docx`).
- **Amendment 6 (baseline plan):** stratum B goes from 68 to **63 tasks**, with nothing to replace them (found by a property of the task, not by a result; the list is the existing 68 minus the 5, not re-drawn). Per condition 141 x 2 + 63 = 345 trials, 690 in all; the final
  run of three arms 1,035; the predicted cost changes by under 1 GPU-hour.

### 2026-12-03: Plan Amendment 5: 64 model calls per rollout, after S0

- **Why:** in S0 almost every rollout reached the 40-call limit (`rollout/turns_mean` 37.9 to 39.4 in all three steps), so screening and training at 40 calls would work on truncated trajectories while the evaluation (Pi, 1,800 s) has no call limit. The plan allowed S0 only to lower the limit;
  Amendment 5 raises it to **64** (`Run1.agent_step_limit`), for screening and training alike, before S2 and S3 started.
- **Also:** the stop on the median `rollout/duration_s` goes from 0.25 to 0.5 of the agent timeout (300 s to 600 s), because S0's rollouts already took 135 to 158 s at 40 calls. The agent timeout (1,200 s), the context (65,536), the reward, the hyperparameters and the band rule are unchanged.
- **A known risk, now logged:** the prompt gets about 61.4k usable tokens (65,536 minus a turn's 4,096), so some rollouts at 64 calls may end on the context limit. S3 reports how many (`ended_on` in `rollouts.jsonl`, PR #44: `context_limit`, `call_limit`, `agent_timeout`, `agent_error`, `done`,
  taken from OpenEnv's rollout result), and each step logs its time with a warning when it takes more than twice the median (one hung tool call holds its whole group until the 1,200 s timeout).

### 2026-12-03: S0, the training smoke: three attempts, two findings, the gate passed

- **What:** three optimiser steps of the real trainer (TRL async GRPO, LoRA on Qwen3.8-27B, Pi rollouts through OpenEnv, hot-loading each new adapter into the engine) on the first 8 SWE-Gym pool tasks, one GPU for the trainer and one for the engine, MTP on, 16 rollouts in flight.
  A pure mechanics test: a learning signal was not expected (a group of the pool is not a band). The gate is `scripts/rl/s0_gate.py` (PR #36).
- **Attempt 1, failed:** OpenEnv's server admits only `MAX_CONCURRENT_ENVS` rollouts at once, and its default is **4**: with 16 in flight 12 of 16 failed at once ("rollout produced no capture"), 12 of 76 rollouts were graded. `serve_openenv.sh` now sets 20 and refuses below 16 (PR #38).
- **Attempt 2, failed at the first weight sync:** the engine still held the adapter `trl-policy-v1` that attempt 1 had loaded, and vLLM does not load a name twice. `run_grpo_swe.sh` now refuses to start while the engine's `/v1/models` lists a `trl-policy-*` adapter, so the engine is restarted between runs (PR #38).
- **Attempt 3, passed:** `train_runtime` 2,565 s.
  - Loss -0.018 / -0.021 / -0.105 (finite). `sampling_logp_difference/mean` 0.0086 / 0.0063 / 0.0070 (gate 0.02; with MTP the logprobs are the target model's). `importance_sampling_ratio/max` 1.79 / 1.61 / 1.43 (gate 10).
  - `fwd_bwd` 70 / 32 / 32 s; weight sync 1.2 to 1.8 s. **Hot-loading works with MTP on** (`trl-policy-v3` and `v4` listed, a request with `v4` returned).
  - 56 of 64 rollouts graded (the rest closed at the end), 18 solved, 1 agent timeout; duration 135 to 158 s; model calls 39 on average at a limit of 40; forwarded tokens per rollout 13 to 26k, at most 33.5k; vLLM 2 to 4 requests running, queue 0, KV cache at most 4%, no preemption. Four of seven groups had no reward variance.
  - Trainer GPU memory 126.3 GB in the samples taken (they began after step 1). **Step 3 took 33 minutes** because one rollout hung in a tool call until the 1,200 s agent timeout and its group could not be scored before it ended.
  - Cost about **1.5 GPU-hours** against the estimate of 1.0, which goes into the cap prediction.
- **Consequence:** Amendment 5 (above), and S3 runs with `S0_PLAN` set to this run's `plan.json` and the same `MAX_CONCURRENT_ROLLOUTS` (16).

### 2026-12-03: G0 attempt 3 passed, Amendment 4: cap 56 GPU-hours, training first

- **G0 attempt 3** (8 + 8 trials over two engines, FA with MTP 3): server criteria all pass on both engines: 0 model-time timeouts; median decode of turns of 500 tokens or more 102.6 and 78.6 tok/s per condition (101.5 and 77.0 per engine); requests queued in 0.0% and 0.1% of samples,
  no preemptions. 2 (base) and 1 (adapter) tool-time timeouts, each a tool call that never returned; the tool-time ratio against attempt 2 was 0.94 and 1.00; 0 infra errors and 0 verifier start failures.
- **One criterion failed:** the adapter's p95 trial latency was 1,446 s against 1,080 s (base 683 s); the long trials were tool hangs and slow verifiers, not model time. **The project owner accepted this**, since that criterion exists to detect a saturated server.
- **Throughput:** r = **41.8 trials per hour per serving GPU** by the pre-registered formula (128 trials in 1.53 h on two GPUs), dominated by the drain at the end (126 trials were done after 1.03 h, r = 61.2). The predicted programme cost is 48.5 GPU-hours.
- **Amendment 4 (decision of the project owner, after seeing this result):** result quality first. **The cap goes from 32 to 56 GPU-hours**, no cut is needed, S1 and S4 run in full. **Training first:** S0, S2, S3, and then S1 and S4 together at the end (base, reference adapter and trained adapter on the same
  engines at the same time, 5 trials in flight per arm), which removes the drift between two runs. H3 no longer gates training; the feasibility gate is G0's base result on A (19 of 64 solved) and the band gate (at least 48 tasks after S2).

### 2026-12-03: Plan Amendment 3 (PR #33): two-engine serving, model-time split of timeouts, decode criterion, r per serving GPU

Written before S1 and before any G0 attempt on the new set-up; hypotheses, sampling, the Pi harness and its 1,800 s timeout, the selections, the success criteria and the analysis are unchanged.
- **Serving:** two engines, one per GPU, with `--attention-backend ROCM_AITER_FA` and the model's own MTP head (`num_speculative_tokens` 3); all other flags unchanged (tuning entry below).
  Both conditions run at the same time through the monitoring proxy with two upstreams; it keeps each client on one engine (the one with the fewest active clients), so both conditions see the same load.
- **G0 criteria:** the timeout criterion splits by where the time went. A *model-time* timeout (model time at least 50% of the agent phase) stays at 3% of 64 (at most 1). A *tool-time* timeout (a command that
  never returns) is agent and sandbox behaviour: it counts as an unsolved trial and has its own limit of at most 2 per condition, plus a host-load check against attempt 2. New server criterion:
  median per-request decode speed of turns of 500 tokens or more at least **30 tok/s on each engine separately**. The other criteria are unchanged.
- **r per serving GPU:** r = finished trials / (wall hours x serving GPUs); the cost formula, the cap of 32 GPU-hours (r of 68 or more), the cut order and the stop rule are unchanged; the budget stays at two GPUs.
  Stated before attempt 3: the per-stream numbers suggest r of about 55 to 65 per serving GPU at 8 + 8 per engine pair, a guess and not a measurement; below 68 the cut rule applies as written.
- **Attempt 3:** 8 + 8 trials (16 in flight over two engines), the same 64 tasks per condition; one fallback to 4 + 4 if the server criteria fail; the early stop runs inside the run wrapper (a check every minute, kill by PID).
- **Not tested before:** MTP at 16 in flight and with very long prompts. Comparisons with the old engine (`hard-r2`, G0 attempts 1 and 2) become descriptive only; latency and cost per solved task are reported per
  condition together with the engines' mean acceptance length (the MTP head drafts for the base model, so acceptance may be lower for the adapter).

### 2026-12-03: vLLM tuning for SWE-sized trials: `ROCM_AITER_FA` with MTP 3 triples per-stream decode speed at 8 in flight

- **Setup** (`perf/vllm-tune/RESULTS.md`, load generator and raw data there): the vLLM 0.33.0 ROCm image of the baseline, one MI325X, synthetic multi-turn sessions with prompts of a median 16 to 20k tokens
  and half of the sessions on the LoRA, 150 to 240 s per cell with the first 60 s dropped. One run per cell on synthetic text: differences below about 10% are noise, and MTP acceptance on real code may differ.
- **Median per-request decode speed (tok/s) and aggregate output (tok/s), by requests in flight:**

  | Set-up | 2 | 4 | 8 | 16 |
  |---|---|---|---|---|
  | Old (`ROCM_AITER_UNIFIED_ATTN`) | 38.9 / 56.5 | 19.3 / 63.3 | 10.6 / 65.4 | 6.2 / 74.4 |
  | `ROCM_AITER_FA` | 51.2 / 74.5 | 35.1 / 104.0 | 21.7 / 134.7 | 12.7 / 164.2 |
  | FA + MTP 1 | 76.3 / 94.7 | 50.9 / 138.2 | 25.7 / 155.4 | not run |
  | FA + MTP 2 | 92.2 / 98.3 | 59.5 / 164.8 | 32.4 / 180.8 | not run |
  | **FA + MTP 3** | **102.6 / 99.2** | **65.1 / 169.2** | **36.3 / 191.2** | not run |

  FA alone doubles the speed at 8 in flight; MTP 3 on top gives 3.4 times the old speed (36 against 11 tok/s) and 2.9 times the aggregate output. The Triton backend reached 16.6 tok/s at 8 in flight (below FA's 21.7).
  No gain beyond noise from `--max-num-batched-tokens` (4,096 and 32,768), `--max-num-seqs 32` or `VLLM_ROCM_USE_AITER=1`; `--mamba-cache-mode`, `--max-model-len` and
  `--gpu-memory-utilization` were not worth testing (the KV cache holds 17 times the context limit, and CUDA graphs are already full).
- **Correctness (temperature 0, 20 prompts, base and LoRA):** FA against the old backend: 16 of 20 outputs identical, 90.6% prefix-match tokens; MTP 3 against FA: 16 of 20, 93.4% (MTP 2: 16 of 20, 85.9%).
  The differences are single near-tie token flips late in the output, so neither change is bit-exact. Tool calls through the `qwen3_xml` parser were correct on all four set-ups. Prompts of about 91k tokens
  work on FA, base and LoRA. MTP mean acceptance length under load: 2.7 to 3.2 at 3 draft tokens (per position about 0.75 to 0.85, 0.55 to 0.72, 0.42 to 0.63). No errors, and no LoRA, prefix-cache
  or mamba-cache incompatibility with FA or MTP.
- **Not checked:** quality of long real-code outputs, MTP at 16 in flight, MTP with 100k-token prompts. G0 attempt 3 is the first measurement of these on real trials.

### 2026-12-03: SWE baseline calibration gate G0: attempt 1 failed on load, attempt 2 (2 + 2) failed on timeouts, r = 20.8 per hour

- **What:** G0 runs the first 64 tasks of stratum A once per condition (Pi base and Pi with the reference adapter) and checks the gate criteria of
  `docs/plans/swe-baseline-eval.md` before the full baseline. Plan and numbers: `swebase/g0/G0.PLAN.md`, `swebase/g0/analysis-attempt1.txt`.
  Egress probe in a real sandbox before launch: pass (PyPI and GitHub unreachable, only the forwarder to the endpoint answers).
- **Attempt 1, 8 + 8 trials in flight (stopped by the lead after 75 minutes):** failed on load.
  - Trials: base 25 completed, 24 graded (`dask__dask-6660` timed out and its verifier was cancelled by the stop); adapter 33 completed, 33 graded.
  - Timeouts (1,800 s agent limit): 6 of 24 graded trials for base and 9 of 33 for the adapter, against a gate of 3% of 64; no infra or verifier errors.
  - Median trial time 1,439 s (base) and 428 s (adapter), p95 about 1,900 s for both; the gate is a median of 450 s and a p95 of 1,080 s. These are
    lower bounds: only completed trials count, and the slowest ones were cut off by the stop.
  - Throughput: about 47 trials per hour at 16 in flight (58 completed in 1.25 h), a lower bound because trials were still running; it is below the floor of 68 per hour.
  - Server: median 14 requests in flight, 115 tok/s generated in all (about 8 per running request), about 17k prompt tokens per request;
    the queue stayed empty (0% of samples) and there were no preemptions (KV cache at most 18%). The load is compute, not memory: the 14 streams
    share the engine, so a SWE trial takes minutes per turn. The same overload as `hard-r4`.
  - Verifier phase: median about 39 s, start failures 0 of 58; the agent-to-verifier gap is about 16 s.
- **Attempt 2, 2 + 2 trials in flight (stopped after 2 h 44 min, 57 of 128 trials done):** failed on timeouts although the queue was empty.
  Results: `swebase/g0/G0.PLAN.md` ("G0 attempt 2 result"), `analysis-attempt2.txt`, `timeouts-attempt2.txt`.
  - Trials: base 28 started, 27 completed, 26 graded (6 solved); adapter 32 started, 30 completed, 30 graded (13 solved); solve counts are descriptive only. No infra or verifier-start errors.
  - Agent timeouts: base 2 and adapter 3 against a gate of at most 1 of 64 (3%).
  - Median trial time 659 s (base, gate 450 s) and 226 s (adapter); p95 about 1,850 s for both (gate 1,080 s). Lower bounds, as in attempt 1.
  - Server: median 3 requests in flight, queue above 0 in 0% of 4,665 samples, no preemptions, KV cache at most 8%; request time median 5.3 s, p95 42.8 s;
    64 tok/s in all; about 24k prompt and 275 generated tokens per request.
  - **Throughput r = 20.8 trials per hour at 2 + 2** (57 completed in 2.745 h, a lower bound). With Amendment 2's trial counts the programme would cost
    about **92 GPU-hours (61 after every cut of the rule) against the cap of 32**, so the pre-registered rule says stop; this is what Amendment 3 answers.
  - **Where the time went in the five timed-out trials:** four spent the whole 1,800 s generating, 37 to 39k completion tokens in 27 to 68 calls (94 to 100% of the agent phase was model time).
    Prefill was not the problem (first token after 0.5 to 3 s); the **decode speed per stream** was. Median decode speed of turns of 500 tokens or more fell with the load:
    **41 tok/s with 1 request in flight, 31 with 2, 23 with 3, 20 with 4**, and 8 to 9 with 10 to 16 in flight (attempt 1). A trial that needs 37k generated tokens fits in 1,800 s
    only above about 20 tok/s. The adapter writes much longer turns than the base (25 of 620 turns above 2,000 tokens, against 11 of 1,673), which is why it times out on long
    generations while its median trial is the faster one.
  - The fifth (base `dask-6660`) made 13 model calls in 52 s and then waited 1,748 s in one tool call that never returned (a multiprocessing scheduler in the sandbox; Pi has no timeout on a tool call).
    That is agent and sandbox behaviour, not the server.
- **Consequence:** the fix is the per-stream decode speed, which concurrency and the serving set-up decide. The serving tuning is the next entry; Amendment 3 changes the set-up and how G0 judges load.

### 2026-12-03: SWE leak work: vendored copies of the package under test, a purge bug, and every task of the baseline and the pool checked

- **Finding:** in SWE-smith-py the reference fix is the upstream code, so another copy of the package in the image gives it away. pip's `_vendor/pyparsing`
  (versions 3.0.7 and 3.1.0, older than the repository's 3.2.1) is readable in the image, and in each of 13 of the 15 pyparsing tasks of stratum B all or at least
  three quarters of the fixed lines appear verbatim in a vendored copy; the leak check found them, and the question was how far the same thing reaches.
- **Class-level check** (PR #24, `configs/datasets/swe-train/vendored_copy.py`): per repository, find every copy of each top-level package of `/testbed`
  outside it, whatever its version (a same-named directory, bytecode only, a wheel, egg or tarball member, a standard-library twin such as `tomli` and `tomllib`), and the
  fixed lines elsewhere. **8 of 106 SWE-smith repositories are flagged** and left out of the eval and pool selections (typeguard, parso, tomli, tenacity, boltons, dataset, pygments,
  pyparsing); SWE-Gym: 0 of 9. parso and dataset hold an `.egg` copy that the Dockerfile's delete did not reach. The exclusion list is
  `configs/datasets/swe-train/vendored_copies.json`; selections take `--exclude-repos` and record the list.
- **Purge bug found in review:** the Dockerfile deleted installed copies of the fixed files by the repository path only, so for `src/` layouts (13,219 built tasks: 13,194 SWE-smith,
  25 SWE-Gym) nothing was deleted. Fixed in `prepare.py` (it matches both names). The built dataset directories keep the old Dockerfiles until the next rebuild, because rebuilding changes the
  dataset hash. The vendored-copy check no longer trusts the purge: an installed copy is exempt only if the fixed files are gone from it. No selected task image held one.
- **Per-task checks:** two checks ran on every task the baseline and the first pool use (A 141, B 68, SWE-Gym pool 80, SWE-smith pool 60 = 349), each with its own result, kept with the
  experiment files: the vendored-copy check (copies of the package under test and the fixed lines elsewhere in the image; `run_vendored_check.py --selection`) found **0 of 349 flagged**,
  and the full `leak_check` (git history, objects, hidden tests, copies by name; `run_leak_check.py`) passed **349 of 349**. Getting it clean took three fixes to `leak_check.py`: a pure rename in a patch is applied, a fixed file the agent already has is not a leak, and a hidden test whose content a tracked file has is flagged when it is
  256 bytes or more (an expected-output file is an oracle too) and ignored when smaller (one-line boilerplate).
- **Plan Amendment 2:** stratum B goes from 83 to 68 tasks (5 repositories; the validation split has only six, so nothing replaces pyparsing); the SWE-smith pool is 60 tasks of 60 repositories again
  with four repositories replaced; S1 is 700 trials; the throughput floor is r of 68 per hour. Selections: eval B `e693ae89…`, SWE-smith pool `f99992fc…`; A and the SWE-Gym pool are unchanged.
  The rule from now on: any task outside these 349 needs a vendored-copy check and a full leak check before it is used.
- Also in this period: `agentlab analyze` (PR #31) gives the comparison of base, reference adapter and a trained adapter on solve rate, tokens, tool calls, latency and GPU-seconds
  per solved task, and reproduces the `hard-r6` paired result (+0.270, [+0.110, +0.450], p = 0.031).

### 2026-12-02: devbench hard tier with the sandbox cut off from the internet (`hard-r3`, `hard-r4`, `hard-r5` invalid; `hard-r6`: adapter +0.27 [+0.11, +0.45])

- **Why:** in `hard-r1`/`hard-r2` the agents could reach PyPI and GitHub, and base Pi fetched upstream tablib in all 13
  `tablib-dbf-df-ods` trials (see the tablib entry below). PR #13 made `inference_only` the default; `hard-r3` repeats `hard-r2` with it.
  Plan: `devbench/cfg/hard-r3.PLAN.md` (same hypotheses as `hard-r2`).
- **First attempt, started 08:13 UTC and aborted** (`runs/hard-r3-aborted-netpool`, `runs/hard-r3-adapter-aborted-netpool`): Docker's default address
  pools were used up (every trial has its own network, and the host's pools were nearly full). The base run recorded 9 results and its manifest stayed `running`;
  the adapter run recorded 57 and ended `failed` at 08:18:42. Of the 66 results, 61 are infra errors (all say the address pools were exhausted), 4 solved and 1
  failed (all five adapter). Fixed by PR #15 (a /28 per trial from `10.231.0.0/16`, concurrent trials across attempts). `hard-r3.PLAN.md` was amended after
  this attempt and before the rerun (it names PR #15 and `3c3934b`); its hypotheses and success rule were not changed.
- **Rerun** (`runs/hard-r3`, `runs/hard-r3-adapter`, configs `cfg/hard-r3*.yaml`, code `3c3934b`, 09:01-09:50 UTC): 200 trials, no infra or
  verifier errors, so the pipeline works: sandboxes had no internet and the per-trial subnets held up. This code predates the forwarder of PR #16, so every
  port of 172.17.0.1 was still reachable from a sandbox (no internet is still true). **The result is invalid.** Both
  configs were set to `n_concurrent` 64 (128 configured; after PR #15 the slots fill: median 113 requests in flight at vLLM, at most 129) on one vLLM server, and the median trial was about 13 times slower than in `hard-r2` for base (about 8 times for the adapter):

| | Solved / 100 | Unsolved timeouts (trials that hit the 1800 s limit) | Median trial |
|---|---|---|---|
| `hard-r2` base / adapter (`n_concurrent` 4+4, 8 configured; see Load) | 85 / 84 | 0 / 1 (0 / 1) | 108 s / 111 s |
| `hard-r3` base / adapter (`n_concurrent` 64+64, 128 configured) | 54 / 76 | 32 / 16 (36 / 23) | 1405 s / 892 s |

  Some trials hit the limit and were still solved (4 of 36 base, 7 of 23 adapter). A timeout then measures the queue, and the base model, which needs more turns, loses more of them, so the base-versus-adapter gap here
  (22 solved) is mostly that bias. 10 of 10 base and 6 of 10 adapter `tablib-dbf-df-ods` trials timed out. No CI is reported: neither H1 nor H2 is evaluated.
- **Lesson:** `n_concurrent: 64` is a ceiling for the runner, not a number to start a shared single-GPU evaluation with. `hard-r4` and `hard-r5` below
  measured what the server can take (see "Load" below).
- **`hard-r4`** (`devbench/cfg/hard-r4.yaml` and `hard-r4-adapter.yaml`: the `hard-r3` configs with only `n_concurrent` changed, 64 to 8 each, 16 configured; plan
  `devbench/cfg/hard-r4.PLAN.md`; code `3c3934b`, so also before PR #16). Validity gate before any hypothesis: timeouts at most 5% per condition and a median trial
  at most twice that of `hard-r2` (216 s). "Timeouts" means trials that hit the 1800 s limit whatever their outcome, the stricter count (clarification written 14:26 UTC,
  before any relaunch result was read; the threshold is unchanged).
  - **First attempt, stopped:** started 09:51:08 UTC (`runs/hard-r4-aborted-sigterm`, `runs/hard-r4-adapter-aborted-sigterm`). Both processes got SIGTERM
    (rc 143, `logs/hard-r4*-aborted-sigterm.time`) at 10:30:08 UTC. An external SIGTERM, sent to stop an unrelated process whose
    command line matched, hit these processes (the "Restart" section of `hard-r4.PLAN.md`); the project's code did not send it.
    31 base and 36 adapter trials had finished (30 and 33 solved; median 317 s and 232 s). That is a part of the run, not analysed, and not pooled.
  - **Relaunched** 2026-12-02 14:18 UTC (`runs/hard-r4`, `runs/hard-r4-adapter`, the same configs and code).
  - **Result (relaunch finished 16:31 UTC base, 15:56 UTC adapter): INVALID by the gate** (`hard-r4.PLAN.md`, "Result"). Base: 100 trials, 0 infra errors, 4 reached
    1800 s (4.0%, passes), median trial 360 s (fails, above 216 s). Adapter: 100, 0 infra, 4 at 1800 s (passes), median 284 s (fails). Cause: load. vLLM had a median 15
    requests in flight against 4 in `hard-r2`; median request 10.1 s against 4.2 s; decode 9.9 against 25.3 tok/s (`monitor/requests.jsonl`; a recount over the run window
    gives 13, 9.2 s and 10.6 tok/s). Hypotheses not evaluated; the solve counts (66 base, 86 adapter) are descriptive only.
  - The plan file says it was written at 09:55; the file time (09:51:08 UTC) and the launch coincide, and the first result is from 09:53.
- **`hard-r5`** (`devbench/cfg/hard-r5.yaml`, `hard-r5-adapter.yaml`: `hard-r2` exactly, `n_concurrent` 4+4 (8 configured), with the `inference_only` default; plan `cfg/hard-r5.PLAN.md`
  written about 15:40 UTC while `hard-r4` was running; code main `5813622`, which includes PR #16 and #19). Same gate as `hard-r4`, plus infra errors at most 5%.
  - **Result (base 16:31-19:35 UTC, adapter 16:32-18:42 UTC): INVALID by the gate.** Base: 100 trials, 0 infra, 2 at 1800 s, median 222 s (fails by 6 s). Adapter: 100, 0 infra, 2 at
    1800 s, median 163 s (passes). The load was not `hard-r2`'s: median 7 requests in flight against 4, median request 6.3 s against 4.2 s, decode 16.3 against 25.3 tok/s.
  - **Exploratory only, not confirmatory** (`analysis/pair-*.txt`, `analysis/paired.py`, 10,000 resamples, seed 0; the gate failed, so no hypothesis is evaluated). Adapter minus base:
    +0.20, 95% CI [+0.06, +0.38], adapter better on 6 tasks, base on 0, 4 ties, sign test p = 0.031. Base `hard-r5` minus `hard-r2`: -0.19 [-0.37, -0.05] (`tablib-dbf-yaml-rst`
    1.0 to 0.1, `tablib-dbf-df-ods` 0.5 to 0.1). Adapter `hard-r5` minus `hard-r2`: +0.02 [-0.03, +0.07]. Solved: 66 base, 86 adapter (the same totals as `hard-r4`, with different per-task counts).
    Read with the tablib entry below: the base's fall is mostly on the two tablib tasks (-1.3 of the -1.9 task-rate units; the rest is spread over 4 tasks), where its `hard-r2` trials had run `pip`/`git` commands to fetch upstream code; whether that explains it is not known.
- **Load.** "Configured" is `n_concurrent`; "measured" is the median number of requests in flight at vLLM (`monitor/requests.jsonl`). Before PR #15 the runner ran one Harbor job per harness and attempt, ten tasks at a time and
  one job after another, so the configured value was not the actual concurrency: `hard-r2` was configured 4+4 (8) and vLLM saw a median of **4** requests in flight. On one MI325X vLLM, decode falls from 25 tok/s at a median of 4 in flight
  to 16 at **7** (`hard-r5`, configured 4+4) and 10 at **15** (`hard-r4`, configured 8+8 = 16). So an equal `n_concurrent` is not an equal load across PR #15, and a gate on trial time mixes load with the agent's
  behaviour (without internet the agent acts differently, which is what the comparison measures). Combined throughput is roughly flat (+12%): 80.7 trials per hour for `hard-r2` (configured 8) and 90.2 for `hard-r4` (configured 16), each computed as
  200 trials over the combined window from the first start to the last finish in the manifests; each window includes about 35 minutes with one config running alone (base 04:21 and adapter 04:56 for `hard-r2`; adapter 15:56 and base 16:31 for `hard-r4`).
- **`hard-r6`** (plan `devbench/cfg/hard-r6.PLAN.md`, written 19:36 UTC before the run; the same configs with `n_concurrent` 2+2 (4 configured); code `5813622`; the gate is on the server:
  median requests in flight at most 5 and median request time at most 1.5 times `hard-r2`'s (6.3 s), plus infra errors and 1800 s hits at most 5%). It is the confirmatory test; `hard-r5`'s +0.20 was seen before the plan.
  - **Result (base 19:36-23:13 UTC, adapter 19:36-21:59 UTC): gate PASSED.** 0 infra errors in both; 1800 s hits base 1, adapter 0; 5,251 requests in the window, median 2 in flight,
    median request 3.29 s, decode 36.3 tok/s. Median trial 86 s base, 87 s adapter (reported, not gated).
  - **H1 supported:** adapter minus base +0.27, 95% CI [+0.11, +0.45], adapter better on 6 tasks, base on 0, 4 ties, sign test p = 0.031 (`analysis/pair-r6-adapter-vs-base.txt`). Solved 63 base, 90 adapter.
  - **H2 (CI only):** base `hard-r6` minus `hard-r2` -0.22 [-0.39, -0.07] (`tablib-dbf-yaml-rst` 1.0 to 0.2, `tablib-dbf-df-ods` 0.5 to 0.0); adapter +0.06 [-0.01, +0.14].
    Without the internet the base model loses about 0.2 per task, mostly on the two tablib tasks where it had fetched upstream code in `hard-r2` (-1.3 of -2.2 task-rate units; 6 tasks fell, 1 rose); the adapter does not.

### 2026-12-02: why two tablib tasks swing in opposite directions (post hoc analysis of `hard-r1`/`hard-r2`)

- **Question:** `tablib-dbf-df-ods` (base 0/3 then 5/10, adapter 3/3 then 10/10) and `tablib-dbf-yaml-rst` (base 3/3 then 10/10, adapter 2/3 then 4/10).
  Read from the trial logs and verifier output of the 26 Pi trials per task (both rounds pooled, 13 per condition). Full note:
  `devbench/analysis/tablib-swing-2026-12-02.md`. **Noticed after the fact, among 10 tasks and 2 conditions: hypotheses for later work, not findings.**
- **`tablib-dbf-df-ods`** (three bugs: a deleted `DbfHeader.toString`, a deleted `DataFrame(...)` assignment, and the `None` and value branches swapped in
  the ODS export). The local test suite has the failing tests removed, so it stays green whatever the agent does.
  Base 5/13, adapter 13/13. All 8 base failures still had the ODS bug. 7 of the 8 hit Pi's 100-turn limit (the other stopped itself at 83 turns
  and declared the work done). Causes: 4 rewrote the ODS *import* side (the symptom shows on read-back; the bug is in the export), 1 made the
  right edit and lost it with `git stash` at call 75, 3 made no ODS edit. The adapter edited `_ods.py` at calls 10-36 and solved in 17-38 calls.
- **`tablib-dbf-yaml-rst`** (a `pass` in `DbfRecord.__init__`, a deleted `yaml.safe_load` assignment, `lpad = sep - ' '` in the RST grid).
  Base 13/13, adapter 6/13. All 7 adapter failures had DBF and YAML right and the RST `lpad` wrong: `' ' + sep` in 3, `sep` in 3, both `lpad` and
  `rpad` set to `sep` in 1. Base chose `sep + ' '` in all 13. Only that value passes the hidden doctest; the others are plausible and the suite cannot tell.
- **Pattern:** the adapter explores less and commits sooner (15-38 tool calls against 28-114, from `results.jsonl`). That wins where base fails by over-exploring, and loses
  where verifying against the existing tests would have decided: base read `tests/` in 10 of 13 trials on the RST task, the adapter in 1 of 7 failures and 4 of 6 successes.
- **A leak, in both rounds:** the sandbox had internet. Base ran `pip download`, `git clone` or `curl` in 13 of 13 `df-ods` trials and 10 of 13 `yaml-rst` trials (upstream tablib wheels,
  version diffs); the adapter in 1 of 13 and 2 of 13. Upstream was not needed for the RST value (base got it without it too), and the diffs were noisy, so the effect on the
  swing is not known. This is what `inference_only` (PR #13) closes; `hard-r3`/`hard-r4` test the same tasks without it.

### 2026-12-02: training-data survey, and why SWE-Gym plus SWE-smith-py

- **Survey** (read from the dataset cards at pinned revisions, GitHub and Hugging Face APIs; `datasets/dataset-survey-2026-12-02.md`): 16 groups of sets, among them SWE-smith,
  SWE-Gym, R2E-Gym, SWE-rebench v1 and V2, Multi-SWE-RL, Nemotron-SWE and Nemotron-Terminal, Terminal-Lego-15k, LiteCoder, TerminalWorld, FineEnvs MiMo-V2.6, OpenThoughts-Agent,
  endless-terminals and the Terminal-Bench family. Licence first: SWE-Gym (card MIT, GitHub Apache-2.0) and SWE-smith-py (MIT) rank first, FineEnvs second, Terminal-Lego third.
  Not recommended: trajectory sets (SFT), TerminalWorld (benchmark), Multi-SWE-RL (`other` header against a CC0 body), OpenThoughts-Agent (no licence).
  **Card licences and set sizes are as the cards say; they were not re-checked here.** Open in the survey: no repository audit of SWE-rebench or FineEnvs against the
  11 SWE-bench Pro repositories, and no 27B solve rate for any set.
- **Chosen by the owner:** SWE-Gym and SWE-smith-py (PR #14; rules and counts in docs/DATASETS.md). Checked against the data on disk: 2,438 SWE-Gym task directories; 46,778
  SWE-smith-py (50,908 rows less 373 Terminal-Bench 2.1 and 3,757 copyleft); the validation shares (145 of 2,438 = 5.9%, 3,346 of 46,778 = 7.2%) match the first split files.
- **Not safe for RL at first** (docs/DATASETS.md): the answer was readable from git history in the images, and the Dockerfiles and verifiers used the network. PR #21 rebuilt the sets (no
  answer in the image, graded in a separate no-network container); the split was drawn again with the same seed: SWE-Gym 1,790 tasks / 9 repositories (validation 141 of dask/dask), SWE-smith-py
  36,590 / 106 (validation 2,758 of 6 repositories, no dask). Hashes and counts of the first build in this entry's earlier numbers (2,438, 46,778, 145, 3,346) are void.
- **Plans (PR #17, amended by #22):** `docs/plans/swe-baseline-eval.md` and `swe-grpo-run1.md`, not run yet; two GPUs only; the full plan is estimated at 26 GPU-hours (25.9) with a hard cap of 32.

### 2026-12-02: devbench hard tier, Pi base vs adapter with 10 attempts (`hard-r2`)

- **Pre-registered** before the runs in `devbench/cfg/hard-r2.PLAN.md`. Hypothesis: the reference adapter raises Pi's
  per-task solve rate on the hard tier. Success: lower bound of the paired 95% CI above 0.
- **Runs:** `devbench/runs/hard-r2` (base) and `devbench/runs/hard-r2-adapter` (LoRA `pi-adapted`), configs
  `cfg/hard-r2.yaml` and `cfg/hard-r2-adapter.yaml` (as `hard-r1*` with 10 attempts and Pi only). Code `cc92fa4`,
  dataset `devbench-hard` (`sha256:14d0ac9f…`). Both ran on one vLLM server on the serving GPU (AITER), 4 concurrent trials
  each: base 02:27-04:21 UTC, adapter 02:28-04:56 UTC (its last 35 minutes alone). 200/200 trials, 0 infra or verifier errors.

| Pi 1.5.2 with | Solved / 100 | Rate (Wilson 95%) | Input/output tokens per trial (median) | Tool calls, solved (median) | Agent s (median) | Tokens per solved (all trials' tokens / solved) | Timeouts |
|---|---|---|---|---|---|---|---|
| base | 85 | 85% (77-91%) | 192,836 / 2,612 | 24 | 108 | 694,626 | 0 |
| adapter | 84 | 84% (76-90%) | 69,245 / 2,302 | 10.5 | 111 | 142,468 | 1 |

| Task | base | adapter |
|---|---|---|
| hard-jmespath-incomplete-expression | 10/10 | 10/10 |
| hard-jmespath-parse-error-expression | 10/10 | 10/10 |
| hard-markdown-ancestors-html-smarty | 9/10 | 8/10 |
| hard-markdown-setext-meta-registry | 9/10 | 10/10 |
| hard-more-itertools-bucket-validator | 8/10 | 9/10 |
| hard-more-itertools-strictly-n-default | 10/10 | 10/10 |
| hard-semver-cli-compat-deprecated | 10/10 | 10/10 |
| hard-semver-deprecation-message | 4/10 | 3/10 |
| hard-tablib-dbf-df-ods | 5/10 | 10/10 |
| hard-tablib-dbf-yaml-rst | 10/10 | 4/10 |

- **Result: not met, no difference shown.** Paired by task: mean difference -0.01 (adapter minus base), bootstrap
  95% CI [-0.18, +0.15] (10,000 resamples over tasks); adapter better on 3 tasks, base on 3, 4 tied; sign test p = 1.0.
  The `hard-r1` estimate (+0.10 at 3 attempts) did not hold up.
- **The adapter uses fewer tokens, as before** (descriptive, not pre-registered): about a third of the input tokens per
  trial and less than half the tool calls on solved trials. Tokens per solved task are a fifth of the base's, but two
  tasks (`tablib-dbf-df-ods`, `markdown-ancestors-html-smarty`) carry most of the base's tokens; without them the
  ratio is about a third. The adapter used fewer tokens on every task. It did not save time: median agent time is
  the same, and its run took longer (148 against 114 min).
- **Not an average effect but task-specific swings**, in the same direction in both rounds: `tablib-dbf-df-ods`
  (base 0/3 and 5/10, adapter 3/3 and 10/10) and `tablib-dbf-yaml-rst` (base 3/3 and 10/10, adapter 2/3 and 4/10).
  This was noticed after the fact, so it is a hypothesis for later work, not a finding.
- **What it means for Phase B/C:** on this tier, solve rate cannot show an improvement from a harness-specific
  adapter. Efficiency (tokens and tool calls per solved task) does separate the conditions and should be a primary
  metric next to solve rate in later adapter comparisons.

### 2026-11-26/27: devbench hard tier, first evaluation (`hard-r1`, `hard-r1-adapter`)

- **Question:** does the hard tier stop saturating, and does it separate Pi from OpenCode or Pi base from Pi with the
  reference adapter?
- **Runs:** `devbench/runs/hard-r1` (base model, Pi and OpenCode `opencode-v2-noweb`, config `cfg/hard-r1.yaml`) and
  `devbench/runs/hard-r1-adapter` (Pi with LoRA `pi-adapted`, `cfg/hard-r1-adapter.yaml`). Dataset `devbench-hard`
  (`sha256:14d0ac9f…`), 10 tasks × 3 attempts per condition, 90 trials, 0 infra or verifier errors. Code `bf71b2d` and
  `92aa996`; nothing under `benchmarks/`, `configs/`, `src/` or `examples/` differs between the two. One vLLM server
  on the serving GPU (AITER, the adapter loaded in both runs). Analysis: `devbench/analysis/analyze.py`, plus a per-task paired
  bootstrap (10,000 resamples over tasks) and a sign test.

| Condition | Solved of 30 attempts | Solve rate (Wilson 95%) | Input/output tokens per trial (median) | Tool calls, solved (median) | Timeouts |
|---|---|---|---|---|---|
| OpenCode, base | 23 | 77% (59-88%) | 533,627 / 2,969 | 22 | 1 |
| Pi, base | 22 | 73% (56-86%) | 271,804 / 2,774 | 25 | 1 |
| Pi, adapter | 25 | 83% (66-93%) | 57,782 / 2,528 | 12 | 1 |

- **Pi adapter vs Pi base, paired by task:** mean difference +0.10, bootstrap 95% CI [-0.07, +0.33]; adapter better on
  2 tasks, base better on 1, 7 tied; sign test p = 1.0. Almost all of the difference is one task,
  `hard-tablib-dbf-df-ods` (0/3 → 3/3). **No difference shown.** The adapter does use about a fifth of the input tokens
  and half the tool calls (same direction as on the original 30 tasks, where it used a third of the input tokens).
- **OpenCode vs Pi (both base), paired by task:** mean difference +0.03 (OpenCode minus Pi), bootstrap 95% CI
  [-0.17, +0.23]; OpenCode better on 2 tasks, Pi on 1, 7 tied; sign test p = 1.0. **No difference shown.** OpenCode used about twice Pi's input tokens.
- **The tier no longer saturates:** 73-83% against 124/126 and 59/60 for test-repair and refactoring on the original
  tier. Per-task rates range from 0/3 to 3/3, but with 3 attempts per task the CIs are too wide to separate conditions.
- `report.md` pass@1 (first attempts only) is 80% for both base harnesses and 70% for the adapter; on 10 first
  attempts that is one task, and it is not used for comparisons.
- **Follow-up:** `hard-r2`, pre-registered on 2026-12-02 before it ran (`devbench/cfg/hard-r2.PLAN.md`): Pi base and Pi
  adapter, 10 attempts per task each, both at the same time on one server; success only if the paired CI lower bound
  is above 0.

### 2026-11-26: Flash-Next feasibility probes (Phase D)

Full note: [flash-next-feasibility.md](flash-next-feasibility.md). One GPU, artifacts in `flashnext/`.
- **Serving with LoRA:** works on one GPU, but only with the Triton FP8 MoE backend. With LoRA on, vLLM refuses the
  AITER MoE backend at startup.
  - An identity adapter matches the base model exactly (Δ logprob 0.0).
  - A random adapter shifts log-probs by up to 0.20, so the adapter is really applied.
  - Decode speed (warm, one 92-token request): 114 tok/s base, 73 tok/s with the adapter.
- **Training step:** blocked. The FP8 checkpoint loads in the trainer image (169.4 GiB on one GPU). The forward pass
  fails, because transformers' fine-grained FP8 kernel comes from the `kernels` Hub loader, which we do not install
  (same policy as pilot rung 2).
- **Recommendation:** v0.5 stays evaluation-only until a reviewed, vendored FP8 kernel exists.

### 2026-11-26: devbench hard tier (10 tasks), built, not yet evaluated

The original 30 tasks saturate. Test-repair and refactoring were solved in 124/126 and 59/60 trials across all five
conditions (`devbench/analysis/combined.md`). The hard tier adds 10 tasks (`configs/datasets/devbench-hard.yaml`):
5 bug-fix tasks with one single-hunk patch and 1 hidden fail-to-pass test each, and 5 multi-file tasks with 3
patches in 3 files each. They cover 5 repositories, 2 tasks each.
- **Selection by construction only.** No model was run on candidates. The rules were fixed first, applied to the
  validated SWE-smith pool, and the list was frozen. Only oracle and nop checks could exclude a task. Choosing by
  model failure would bias later base-vs-adapter comparisons. The rules are in `benchmarks/devbench/README.md`.
- **Checks:** oracle 10/10 and nop 0/10 (`check_task.sh`). The rebuild of all 40 tasks is deterministic.
  `devbench.yaml` now lists its 30 tasks with the unchanged hash, so earlier results stay comparable.
- **Review** found one rule violation, which was fixed: a patch in a function already used by an original task.
  It also found instructions that named internal modules. These now name only the public API.

### 2026-11-26: RL pilot rung 5, three async GRPO steps through OpenEnv

TRL 1.19.0 `HarnessAsyncGRPOTrainer` (image `agentlab-trainer:trl1.19.0-openenv0.14.0`) on the trainer GPU with Qwen3.8-27B
plus a fresh LoRA. Rollouts come from vLLM on the serving GPU through OpenEnv 0.14.0 (Pi harness, Docker sandbox, capture proxy
on the Docker bridge as in rung 4). Script and log: `rl/grpo-pilot/` (`grpo_pilot.py`, `run.sh`, `pilot.log`).
Adapters and `log_history.json`: `rl/adapters/grpo-pilot/`. OpenEnv server log: `rl/openenv/serve.log`.

- **Hypothesis:** the stack completes GRPO steps end to end. This rung tests plumbing, not learning.
- **Data:** this repository's 12 smoke tasks (Apache-2.0), as in rung 4.
- **Settings:**
  - 4 generations per task, 3 steps, lr 1e-6, temperature 1.0, `max_staleness` 1;
  - LoRA r 32, alpha 64, on `q,k,v,o,gate,up,down`;
  - `agent_timeout_sec` 600, 30 agent steps, 90-minute wall limit (not enforced, see below).
- **Reward:** the verifier's 0/1 plus 0.3 × clip(1 − tool calls / 15, 0, 1) when solved. Without the bonus, every
  group of 4 on the smoke tasks scored the same and gave no advantage. Rewards above 1 come from this bonus.
- **Criteria:** three optimiser steps, each followed by an adapter sync that vLLM serves (`trl-policy-v1..v3`),
  token capture on every rollout, finite loss, no crash. **Met.**

| Step | Loss | Grad norm | Reward (rollout mean) | Group std | IS ratio min / mean / max | Clip region | Sync |
|---|---|---|---|---|---|---|---|
| 1 | −0.111 | 0.069 | 1.110 | 0.167 | 0.27 / 1.000 / 2.82 | 0.10 % | 1.02 s |
| 2 | −0.128 | 0.073 | 1.152 | 0.155 | 0.48 / 1.000 / 4.47 | 0.11 % | 0.97 s |
| 3 | −0.130 | 0.053 | 1.099 | 0.164 | 0.29 / 1.000 / 1.62 | 0.09 % | 1.12 s |

- 51–68 trained samples per step (about 92k–98k trained tokens out of 127k–131k forwarded), 25–26 minutes per
  step for steps 2 and 3, 105 minutes of training time in total (`train_runtime`).
- Rollout drift tokens were 0 in all three logged steps. Staleness was at most 1. The final summary row of
  `log_history.json` (drift max 261, mean 0.96) also counts the rollouts cancelled at shutdown.
- The OpenEnv server probed each adapter (v1, v2, v3) as `capture_level=tokens rollout_type=train`.
- 4 rollouts failed with `rollout produced no capture`. All 4 came after `Stopping AsyncRolloutWorker`: they were
  in flight when training ended and were cancelled. None failed during the three steps.
- The rewards do not show learning, and three steps at lr 1e-6 are not expected to. Most of the signal is the
  tool-call bonus. Mean group std is 0.16, because the smoke tasks are nearly always solved. A real run needs a
  training set with a licence cleared for training and a solve rate well below 1.
- **Workarounds** (in `grpo_pilot.py`, none in TRL or OpenEnv):
  - TRL's async trainer calls the vLLM dev routes `/server_info`, `/pause` and `/resume`. vLLM serves those only
    in dev mode, unauthenticated, so dev mode stays off. The pilot returns a fixed server info and makes
    pause/resume no-ops. That is safe here only because LoRA sync is a hot-load, not an in-place weight write.
  - Tree attention uses the image's own `flash_attn` 2.8.3 instead of the Hub kernel (rung 2).
  - The LoRA targets name the language-model projections explicitly. `all-linear` also matches the vision tower,
    whose modules vLLM rejects.
- **Wall limit not enforced:** `timeout 5400 docker run ...` killed only the Docker client at 90 minutes, and the
  container trained on past the 90-minute limit, to 105 minutes of training time. This is the same mistake as the round 2 wrapper. `run.sh` now runs
  `timeout` inside the container (`--init`, entrypoint `timeout -s TERM -k 60 $LIMIT python3 ...`, checked: exit
  124 on a 2 s limit). A host watchdog also runs `docker stop` LIMIT + 300 s after launch. Every later training
  or eval container needs its limit enforced the same way.
- **OpenEnv quirk:** a session's `api_key` overrides the server's own. TRL's factory passes an empty one by
  default, so the capability probe got a 401. The server then cached the endpoint as `capture_level=text`
  (evaluation only), and every rollout came back untrainable. Passing the key fixes the probe. The cache lasts as
  long as the server, so the server has to be restarted after a failed probe.

### 2026-11-26: RL pilot rung 4, one OpenEnv Pi rollout with token capture

OpenEnv 0.14.0 (resolves Harbor 0.25.0) in its own venv, Docker sandbox, vLLM on the serving GPU with
`--return-tokens-as-token-ids --logprobs-mode processed_logprobs` (AITER backend). Data: this repository's smoke
task `ahl-csv-aggregate` (Apache-2.0). Training sources (scale800, termgrade) stay blocked on their licence
questions (DATASETS.md), and devbench is never trained on. Output `rl/openenv/rollout-pi-0.json`.

- **Criterion:** a graded rollout that is trainable (`rollout_type: train`, token ids and log-probs on every turn).
  **Met:**
  - reward 1.0, 4 turns, 72 s, capture level `tokens`;
  - 897 trainable tokens, each turn with prompt and completion token ids, per-token log-probs and a loss mask;
  - the ATIF trajectory check matches.
- **Security fix needed on a multi-user host:** OpenEnv's capture proxy binds `0.0.0.0` (hard-coded in
  `CaptureServer.start`), and `--expose direct` advertises `127.0.0.1`, which a Docker sandbox cannot reach.
  `rl/openenv/rollout_bridge.py` wraps the CLI. It binds the proxy and advertises it on the Docker bridge gateway
  (172.17.0.1), reachable from local containers but not from other machines, and refuses any expose mode other
  than `direct`, since `gradio` (the default) and `cloudflare` open public tunnels. OpenEnv itself is unmodified.
  OpenEnv keeps the real endpoint key in its own process; the agent gets a per-rollout session id instead.

### 2026-11-26: RL pilot rung 3, LoRA hot-load round trip, trainer to vLLM

Trainer on the trainer GPU (`rl/parity/lora_roundtrip.py`), vLLM on the serving GPU (AITER backend, `scripts/serve_vllm_rocm.sh` with
the new `LORA_DIR`, which enables `/v1/load_lora_adapter`), sampling script `rl/parity/rt_vllm.py`. Adapters are in
`rl/adapters/rt-step{1,2}`, not in git.

- **Hypothesis:** an adapter saved by the trainer (PEFT, r 32, all linear) can be hot-loaded and replaced by name in
  vLLM, and vLLM's log-probs of its own samples match the trainer's.
- **Criteria:** the replacement takes effect immediately, and the mean absolute log-prob difference is < 0.05.
  **Met:**
  - Two adapters were trained to visibly different behaviour: one on code with "The answer to everything is 42",
    the other on "The capital of France is Berlin".
  - After `unload` and `load` under the same name, vLLM's completions switched at once, from "Paris" to "Berlin".
    The prompts were 5-7 tokens, shorter than a cache block, so a stale prefix cache after a same-name swap is not
    excluded. TRL avoids the question by loading every version under a new name.
  - On 4 prompts × 48 sampled tokens at temperature 1, the trainer's log-probs (TRL tree-attention path) against
    vLLM's:

    | Adapter | Mean abs diff | Max abs diff | Importance ratio range |
    |---|---|---|---|
    | step 1 | 0.007 | 0.20 | 0.82-1.10 |
    | step 2 | 0.012 | 0.20 | 0.82-1.14 |
- The first attempt trained both adapters on the same text, so they were indistinguishable on the sampled tokens
  and could not show that the swap took effect. The second adapter was retrained on different text.
- The trainer forward needs `use_cache=False` on the tree path (otherwise transformers' recurrent cache update
  fails).

### 2026-11-26: RL pilot rung 2, local FlashAttention and 27B LoRA steps up to 64k tokens

the trainer GPU, image `agentlab-trainer:trl1.19.0`, no network. Scripts and outputs are in `rl/parity/`.

- **Attention kernel:** TRL 1.19.0's tree attention fetches `kernels-community/aiter-flash-attn` from the Hub at
  run time, but the image has no `kernels` package. We use the image's own ROCm `flash_attn` 2.8.3 instead, with no
  binary downloaded at run time. `fa_parity.py` (`fa-gpu4.jsonl`), varlen, causal, 24 query and 4 KV heads, head
  dim 256, against fp32 SDPA:
  - output 0.20-0.21%, dq 0.27-0.28%, dk 0.33%, dv 0.32% at 1k, 8k and 16k tokens;
  - 64k forward and backward finite in 0.78 s.
- **LoRA steps** (`lora_step.py`, `lora-gpu4-v2.jsonl`):
  - setup: Qwen3.8-27B in bf16, LoRA r 32 on all linear layers (233M trainable), gradient checkpointing, TRL tree
    attention and tree Gated DeltaNet and conv, chunked loss, AdamW;
  - **criterion:** one finite forward, backward and optimizer step at 64k tokens on one GPU. **Met**, on random
    tokens in a single tree segment: this shows memory and numerics, not multi-branch tree packing.

  | Tokens | Step s | Peak GB |
  |---|---|---|
  | 4k (first step, includes warm-up) | 46 | 65 |
  | 16k | 16 | 75 |
  | 32k | 26 | 93 |
  | 64k | 52 | 132 |

  Loss on random tokens is 12.4, about ln(vocabulary size), as expected.
- **First attempt failed:** out of memory at 16k tokens, 182 GB at 4k. The test left the model in eval mode, so
  gradient checkpointing was off, and it built full-vocabulary fp32 logits. Both are fixed in the script.
  TRL's trainer scores only sampled tokens.

### 2026-11-26: RL pilot rung 1, kernel parity on gfx942

Image `agentlab-trainer:trl1.19.0` (`rl/trainer-image/Dockerfile`: the vLLM 0.33.0 ROCm image plus
`trl[peft]==1.19.0`, `peft==0.22.0`), the trainer GPU, no network. Script `rl/parity/kernel_parity.py`, output
`rl/parity/parity-gpu4.jsonl`.

- **Hypothesis:** TRL's tree kernels give correct forward and backward results on MI325X at the model's shapes.
  **Criterion:** relative error at bf16 level (< 1%) against PyTorch fp32 references, deterministic gradients.
  **Met** at 1k, 8k and 32k tokens:
  - causal conv (10240 channels, width 4): forward 0.17%, dx 0.27%;
  - Gated DeltaNet (48 heads, dims 128): forward 0.41%, gradients 0.38-0.48%;
  - identical gradients over 10 repeats;
  - attention backward at head dim 256 finite at 32k tokens (0.25 s, 23 GB peak).
- Risk for the next rung: without `flash-linear-attention`, transformers runs Gated DeltaNet in its PyTorch
  reference implementation, which is slow.

### 2026-11-26: attention backend, paired on devbench

Run `devbench/runs/devbench-r4-aiter`, config `devbench/cfg/devbench-r4-aiter.yaml`. It is round 2 with
`--attention-backend ROCM_AITER_UNIFIED_ATTN`, and nothing else changed. Analysis:
`devbench/analysis/devbench-r4-aiter-vs-default.md`.

- **Hypothesis:** the faster backend does not change task success. **Criterion:** the paired difference CI
  contains 0 for both harnesses. **Met**, and decision 0009 adopts AITER:

  | Harness | Default solved / 90 | AITER | Paired difference (95% CI) | Median agent s |
  |---|---|---|---|---|
  | Pi | 74 | 75 | +1.1 [-7.8, +10.0] | 139 → 54 |
  | OpenCode | 80 | 78 | -2.2 [-11.1, +6.7] | 266 → 115 |

- **OpenCode's round-2 timeouts were not hidden successes.** With AITER, OpenCode had 3 timeouts and 7 wrong
  answers. Round 2 had 10 timeouts and no wrong answers, so the solve rate is the same. The faster model fails
  mostly the same tasks sooner, plus a few single failures on tasks it had always solved.
- Pi's tool time rose to 47% of agent time, all from five trials with commands that never returned (Pi has no
  command timeout). OpenCode had two runs that ended when the model called the Web Search tool; Harbor recorded one
  as infra. Both behaviours are in COMPATIBILITY.md.

### 2026-11-26: Pi base vs the reference Pi adapter on devbench

Run `devbench/runs/devbench-r3-adapter`, config `devbench/cfg/devbench-r3-adapter.yaml`. It is the same as round 2
(seed, sampling, images, 1800 s budget, attention backend), with served model `pi-adapted` (adapter `41396a9f14d9`)
and Pi only. It is paired against round 2's Pi trials. Analysis: `devbench/analysis/devbench-r3-adapter-vs-base.md`.

| Pi 1.5.2 with | Solved / 90 | Rate (Wilson 95%) | pass@1 | Median agent s | Median tokens in per trial | Mean tool calls (solved) | Tokens per solved |
|---|---|---|---|---|---|---|---|
| base | 74 | 82% (73-89%) | 80% | 139 | 91k | 20.1 | 573k |
| adapter | 80 | 89% (81-94%) | 83% | 72 | 28k | 8.9 | 121k |

- **Hypothesis:** the Pi-specific adapter improves Pi on unseen repositories. **Success criterion:** a paired
  difference whose CI excludes 0. **Not met:**
  - the adapter is better on 6 tasks, the base on 2, and 22 are tied;
  - mean difference +6.7 points, bootstrap 95% CI [-2.2, +15.6], sign test p = 0.29.
- **The efficiency difference is large and consistent:**
  - the adapter makes less than half as many tool calls per solved task;
  - it uses a third of the input tokens per trial;
  - it uses 4.7 times fewer tokens per solved task;
  - it has half the median wall time.

  Failed adapter trials are cheap: 14 turns and 147k input tokens, against 77 turns and 1.73M for the base. The
  adapter gives up or finishes early instead of looping.
- The adapter regresses on `tablib-dbf-export` (0/3, base 2/3) and wins on `markdown-bogus-declaration`,
  `markdown-md-in-html-hr` and `more-itertools-distinct-permutations` (3/3 each, base 1/3).
- With 19 tasks solved 3/3 under both conditions, devbench cannot resolve a gain of this size. More hard tasks are needed before
  adapter comparisons (Phase B/C) are run on it.

### 2026-11-26: devbench round 2 (30 tasks × 2 harnesses × 3 attempts)

Run `devbench/runs/devbench-r2`, config `devbench/cfg/devbench-r2.yaml` (config hash `bd1edd4e…`), code `6045cb6`
(verifier v4), base model, temperature 0.8, 1800 s per trial, 4 concurrent, default attention backend. Analysis:
`devbench/analysis/devbench-r2.md` (`analysis/analyze.py`).

| Harness | Solved / trials | Rate (Wilson 95%) | pass@1 | Failures | Median agent s | Mean tokens in/out (solved) | Mean tool calls (solved) |
|---|---|---|---|---|---|---|---|
| Pi 1.5.2 | 74 / 90 | 82% (73-89%) | 80% | 14 wrong, 2 timeout | 139 | 195k / 2.2k | 20 |
| OpenCode 2.2.7 | 80 / 90 | 89% (81-94%) | 90% | 10 timeout, 0 wrong | 266 | 630k / 3.8k | 29 |

- Infra, verifier and agent errors: 0 of 180.
- Paired by task: OpenCode is better on 6 tasks, Pi on 2, and 22 are tied. Mean difference +6.7 points, bootstrap
  95% CI [-1.1, +14.4], sign test p = 0.29. **No significant difference between the harnesses.**
- **Every OpenCode failure is a wall-clock timeout**, and on the hardest tasks there were only 30-45 model calls in
  1800 s. OpenCode's prompts are longer (median maximum prompt 24k tokens, against 8k for Pi), and under the
  default attention backend decode slows with context (median request 8.8 tok/s for OpenCode, against 15.8 for
  Pi). The OpenCode failures therefore measure serving speed at least as much as the harness. The backend run
  (Next, item 3) tests this.
- A failed Pi trial costs 8.8 times the input tokens of a solved one (1.73M against 195k) and makes 77 model calls
  on average.
- Task tools account for 4% of agent time for both harnesses; the rest is model time.
- 19 tasks are solved in every attempt by both harnesses, so the set is too easy to separate adapters well. Hard
  tasks: `more-itertools-seekable-index` (0/6), `markdown-bogus-declaration` (1/6), `more-itertools-distinct-permutations` (2/6).
- The 4-hour wrapper in `run.sh` would have cut the run off (it took 6 h 46 min). The wrapper process was
  stopped by hand and the evaluation continued unaffected. The limit is now 12 hours.

### 2026-11-26: devbench and the decode slowdown

- **devbench built** (`benchmarks/devbench`, decision 0007): 30 tasks from six MIT/BSD repositories, SWE-smith
  procedural bugs plus hand-written refactorings. Checks before any model run:
  - `check_task.sh` reference solution scores 1 and nop 0 on all 30, with the reference number of passing tests.
  - Harbor 0.27.0 oracle 30/30 and nop 0/30 (`devbench/runs/devbench-oracle`, `devbench-nop`).
  - Repository overlap with scale800, SWE-smith, SWE-bench, SWE-bench Pro and part of SWE-Gym: none.
- **Verifier hardened in three review rounds.** The first version could be passed without a fix:
  - a planted `conftest.py`;
  - in src-layout repositories, a `sitecustomize.py` under `/app/src`. This was confirmed by experiment: it turned
    every fail-to-pass test into a pass.

  - in the jmespath tasks, a module at `/app/unittest.py` shadowing the test runner.

  All three are blocked in verifier v4 (commit `6045cb6`), with adversarial checks. Three round-2 runs started on
  older verifiers were stopped and are archived, not used: `devbench-r2-aborted-verifier-v1`, `-v2` and `-v3`.
- **Round 1** (`devbench/runs/devbench-r1`, first 10 tasks, verifier v1, one attempt):
  - Pi 1.5.2 solved 8/10. Both failures used all 100 turns: `markdown-processing-instruction` and
    `more-itertools-windows-module`.
  - OpenCode 2.2.7 solved 10/10.
  - Infra and verifier errors: 0 of 20.
  - Task tools ran 0-48 s per trial, against 38-1032 s of model time (proxy join, `perf.jsonl`).
- **Decode slowdown explained** (decision 0008, `devbench/perf-attn/results.md`):
  - vLLM's default `ROCM_ATTN` falls back to a Triton paged-decode kernel for this model. Single-request decode is
    69 tok/s at 0.8k tokens of context and 7.6 tok/s at 61k.
  - `ROCM_AITER_UNIFIED_ATTN` gives 78 and 46 tok/s at the same context lengths.
  - A control on a second GPU without LoRA reproduced the slow numbers exactly.
  - The quality effect of switching is not measured yet.
- **RL research** (`rl/rl-research-2026-11-26.md`). TRL 1.19.0 (2026-11-25):
  - `AsyncGRPOTrainer` is stable.
  - It accepts vLLM < 0.35.
  - LoRA syncs to vLLM through `/v1/load_lora_adapter`.

  OpenEnv 0.14.0 validates Pi and OpenCode v1 rollouts; its Harbor extra still resolves Harbor 0.25.0 (fastmcp
  conflict). Untested on gfx942: TRL's tree Gated DeltaNet and conv kernels, and the attention backward at head
  dim 256.

### 2026-11-25: first real runs

See [overnight-development.md](overnight-development.md): smoke tasks 11/12 for both harnesses, prebuilt images,
base vs adapter on smoke (no difference shown).

## Next

1. ~~More hard tasks~~ (10-task hard tier built); ~~evaluate it~~ (`hard-r1`: no difference shown at 3 attempts);
   ~~`hard-r2`, 10 attempts per task, Pi base vs adapter~~ (no difference in
   solve rate; the adapter uses about a third of the input tokens).
2. Harness configs for rollouts (decision 0010): OpenCode web tools denied (`opencode-v2-noweb.yaml`); Pi unmodified.
3. RL pilot (ran on two GPUs; next time use any two idle GPUs, see Environment status):
   - ~~kernel parity~~ (passed);
   - ~~27B LoRA steps at 16k, 32k and 64k tokens~~ (passed, 132 GB at 64k);
   - ~~LoRA hot-load round trip~~ (passed);
   - ~~one OpenEnv Pi rollout~~ (passed; capture proxy bound to the Docker bridge);
   - ~~three GRPO steps~~ (passed; plumbing only, no learning signal on the smoke tasks).
4. A training set with a licence cleared for training and a solve rate well below 1. Scale800 and termgrade are
   still blocked on their licence questions (DATASETS.md); no answer as of 2026-12-02.
