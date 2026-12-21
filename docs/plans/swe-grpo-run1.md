# Plan: first GRPO run on SWE-Gym and SWE-smith-py training tasks

Pre-registered 2026-12-02, before any run; amended the same day, nine times on 2026-12-03 and 04 and once on 2026-12-08 and twice on 2026-12-11 (Amendments 2-4 before any training, 5 after S0, 7 after S2, 8 during S3, 9 after S3b, 10 after the final evaluation, 11 after S3c's first attempts, 12 before the joint runs and S3d, 13 before Qwen4 training, 14 before Qwen4's first training smoke, 15 to 19 around `q4-r1`, 20 for `q4-rft1`, 21 for `q4-rft2`, 22 for the OpenCode evaluation of `q4-rft1`; see below). Status (2026-12-11; the 2026-12-08 text follows, and Amendment 13 supersedes its last sentence): **S0, S2, S3, S3b, the final evaluation, S3c (stopped on its duration stop at step 15, Amendment 11) and its dev curve (gate: go) have run; the stratum A rerun after the host outage of 2026-12-04 is in progress, with RFT (`rft1`, trained) on A as a descriptive fourth arm; the OpenCode band of 18 tasks is staged; joint S0 (Amendment 12) is next**. As of 2026-12-11: stratum A and B are final, joint S0 and joint-g1 have run, S3d is cancelled, and the base model changes to Qwen4 (Amendment 13). Code: `scripts/rl/`,
`src/agent_harness_lab/training/{selection,grpo}.py` (branch `grpo-swe`). Experiment directory (outside git):
`${AGENTLAB_EXPERIMENTS_DIR}/rl/grpo-swe/`. The baseline this is compared with:
[swe-baseline-eval.md](swe-baseline-eval.md).

## Amendment 25, 2026-12-21 (a time-paired OpenCode repeat: `q4-oc1` against Qwen4 base, and a run-to-run noise measure; no new cap; written before it runs)

Numbers marked "estimate" are planning figures, not measurements. Nothing in this amendment has been run on a GPU.

**(a) Why.** Two gaps remain in the OpenCode results. First, Qwen4 base on OpenCode was never run at the same time as the new adapters (Amendment 22's base is from another day), so every OpenCode comparison with base is "not time-paired". Second, no result here includes run-to-run noise, which decides how much a 48-task, one-attempt reading can mean. The best OpenCode arm so far is `q4-oc1` (17/48 against base 16/48; +10.4 pp [+0.0, +20.8] over `q4-rft1`, not read as an improvement). The lead decided this on 2026-12-21 under the owner's standing instruction (2026-12-18) not to stall; it does not change the research questions. It costs about 3.5 GPU-h, inside the remaining budget, so the cap stays 200.

**(b) Design (frozen).**
1. **Arms.** `q4-oc1` (adapter_model sha1 `fde058802ed6cfa117dc8483c41bc5a69a5d0111`, loaded as a LoRA module) and Qwen4 base (the bare model on the same engines), run at the same time, the same 48 frozen tasks (`rl/opencode-eval/subset.json`, sha256 of the id list `afb556411019e55fd4914efd5402708f179aae26e2f5b2aebd3db741e42eea77`: the first 48 task ids of stratum A in sorted order), one attempt each, 6 in flight per arm, on the engines of Amendment 23 (d) (`--enable-lora --max-lora-rank 64 --max-loras 3`, 131,072 context, `--max-num-seqs 32`; base is the bare model on the same LoRA-enabled engine), the settings of Amendment 22 (c) and 23 (d): OpenCode 2.2.7 with the file watcher off, 1,800 s, T 0.8, top_p 1.0, top_k 20, reasoning off, 131,072 context, seed 0.
2. **Primary (time-paired).** `q4-oc1` minus base, per task solved or not, bootstrap over tasks, 10,000 resamples, seed 0, percentile 95% CI: lower bound above 0 "improvement shown", upper bound below 0 "harm shown", otherwise "no difference shown" (resolution about ±12 pp). A task with an infra or verifier error in either arm is dropped from both and listed; more than 6 dropped tasks, or a run that does not complete (a stop rule, the wall limit of 3 h, the cap), reads "not resolvable" and is not restarted to get a different outcome (one complete rerun only for a cause that is not the arms, written to the log before any rerun result is read).
3. **Noise measure (descriptive, no reading, no interval).** For each arm, the task-by-task agreement with its own earlier run (`q4-oc1` in the run of Amendment 23, base in the run of Amendment 22): both solved, neither, flips each way, with the counts, and the difference in solved count. The earlier runs differ in more than the day: Amendment 22 used rank-32 engines, 8 in flight per arm and two arms; Amendment 23 used rank-64 engines with three LoRA slots, 6 in flight per arm, three arms and a Pi evaluation sharing the engines. The flip counts therefore mix day, engine setup and load with sampling noise, they are not pure run-to-run noise, and with one repeat per arm they are a rough number, not an interval; this is stated with them.
4. **Stop rules.** As in Amendment 23 (f)7, per arm (infra errors, trials with no model call, no requests seen), wall 3 h, /data3 below 150 GB.
5. **Effect on earlier readings.** The new reading is additional and replaces none: the earlier "not time-paired" OpenCode lines of Amendment 23 stay as they are, whatever the new reading says. `q4-oc1` has no Pi evaluation, so RQ1's "serves both" cannot be met by it and RQ1 stays unchanged; the RQ2 summary stays as it is.

**(c) Limits, stated before the run.** `q4-oc1` was picked as the best OpenCode arm after the OpenCode results were read, with no correction for multiple comparisons, and the 48 tasks have been read several times (Amendment 23 (h)); an "improvement shown" here is an exploratory reading of one arm and does not show that the adapter works. One attempt per arm on 48 tasks, all in one repository (dask/dask). The 48 tasks were excluded from the training pool (Amendment 23 (b) 2), so there is no task overlap with the adapter's training data. Base and adapter share engines and so share load, which time-pairs them but can slow both.

**(d) Budget.** Estimate from the earlier OpenCode run (96 trials in 1.64 h of two engines = 3.3 GPU-h with its smoke): about 3.5 GPU-h from engine uptime, with a smoke of 2 tasks per arm included. Used so far about 193.2; projection about 196.7. The wall limit is 3 h (expected 1.6 to 2 h), so the worst case is 6 GPU-h of engines, 199.2, inside the cap of 200, which stays; if the run reaches it, it stops and is reported ("not resolvable"). Engines are stopped as soon as the arms end.

## Amendment 24, 2026-12-21 (replicate the RQ2 Pi comparison on stratum B; cap 195 raised to 200; written before it runs)

Numbers marked "estimate" are planning figures, not measurements. Nothing in this amendment has been run on a GPU.

**(a) Why.** Amendment 23's Pi primary read "joint better shown" for `q4-joint1` against `q4-merge1` (+7.9 pp, CI [+1.4, +14.3], 141 tasks, one attempt each), but all 141 stratum A tasks are from one repository (dask/dask) and the lower bound is 1.4 pp above 0. The same two adapters are evaluated on stratum B (`swesmith-py-val-eval`: 63 tasks, 5 repositories, none of them dask) to see whether the reading holds on other repositories. No training, no new adapter. The lead decided this on 2026-12-21 under the owner's standing instruction (2026-12-18) not to stall at a budget cap; it does not change the research questions.

**(b) Design (frozen).**
1. **Arms.** `q4-joint1` (adapter_model sha1 `4548c9a0770d960bd8d6258e3214354e8b8d27e2`) and `q4-merge1` (`1e35be1f6e87cda65917018720e65672259b8a72`), as LoRA modules on the same engines at the same time, Pi harness, Amendment 23 (d) 2's settings and the stop rules of its Pi run (arm guard: infra errors, no-model-call trials, no requests seen, /data3 below 150 GB), with a wall limit of 4 h for the whole run (the script's default of 14,400 s; the estimated wall is 1.2 to 1.5 h, for the arms alone).
2. **Tasks.** Stratum B as in `swe-baseline-eval.md` after the empty-task fix (68 tasks selected on 2026-12-02, 5 empty ones removed, 63 left): selection hash `sha256:4ef9cb40b03c1fa56ef2f1cddac6884cdb284cec27aaaa10a222db3de8f119b5`, 63 tasks. **Two attempts per arm** (252 trials), chosen before any run: with 63 tasks one attempt resolves only about ±12 pp, and B's trials are about 2.5 times cheaper than A's.
3. **Primary (time-paired).** `q4-joint1` minus `q4-merge1`; a task's rate in an arm is the mean over its graded attempts (0, 0.5 or 1); bootstrap over tasks (the task is the resampling unit), 10,000 resamples, seed 0, percentile 95% CI; the same readings as Amendment 23: lower bound above 0 "joint better shown", upper bound below 0 "merged better shown", otherwise "no difference shown". An attempt with an infra or verifier error is dropped; a task is dropped (from both arms, and listed) only if one arm has no graded attempt left for it. If more than 6 tasks (about 10%) are dropped, or the run does not complete (a stop rule, the wall limit, the cap, or an arm stopped by its guard), the primary reads "not resolvable": finished trials are described but not read, and the run is not restarted to get a different outcome (one complete rerun is allowed only for a cause that is not the arms; the cause is written to the log before any result of the rerun is read, and the first run's trials are kept as a failed attempt). When the primary reads "not resolvable", B adds no note, Amendment 23's summary stays as it is, and the replication is recorded as "not resolved".
4. **Replication reading and the RQ2 summary.** Only B's reading counts, not its point estimate. "Replicated" if B reads "joint better shown"; "not replicated" if B reads "no difference shown" (a negative point estimate with an interval that includes 0 is still "not replicated"); "reversed" if B reads "merged better shown". Amendment 23's RQ2 summary stays as it is, with Pi stratum A as the Pi primary; B only adds a note. Replicated: the note says the Pi reading held on a second set of repositories. Not replicated: the answer "joint training better" is kept but must carry "rests on dask/dask only; not seen on stratum B", and the note says that B's low discrimination (see (c)) means this is not evidence that the A result was wrong. Reversed: the answer becomes "harness- or repository-dependent".
5. **Secondary, labelled NOT TIME-PAIRED.** Each arm against Qwen4 base and against `q4-rft1` on B (one attempt each on other days, so their per-task rates are 0 or 1 and the new arms' 0, 0.5 or 1, a scale difference stated with every table); readings "improvement / harm / no difference shown". H3 as in Amendment 23. Secondary lines never change the primary reading.

**(c) Known limits, stated before the run.** Stratum B is much easier for the base model (about 64% solved against about 34% on A), so a ceiling effect can hide a difference. The tasks are synthetic (SWE-smith style), five small repositories, 63 tasks. Base and `q4-rft1` have one attempt on B, so the secondary lines are noisy and not time-paired. The result says nothing about OpenCode. Because of the ceiling, "not replicated" may be low discrimination and not evidence against A. The analysis script (`pi-eval-b/analyze_rq2_pi.py`, labels fixed to 5 non-dask repositories and 2 attempts, and re-run as a dry run before the arms start) has its sha1 recorded in the log before the run.

**(d) Budget.** GPU hours are counted from engine uptime, as in Amendment 23's outcome (stratum A: two engines up about 4.3 h = about 8.6 GPU-h for 282 Pi trials and 144 OpenCode trials). Estimate for B: 252 trials of about 35 GPU-seconds each (derived from A's trial and call counts, not measured on B) is about 2.5 GPU-h, plus engine start, probes and the wall tail about 1 GPU-h: about 3.5 (image building is CPU and not counted); as a check, a wall of 1.2 to 1.5 h on two engines is 2.4 to 3 GPU-h, and engine start, probes and the tail bring it to about 3.5. Used so far about 190.6 (Amendment 23's outcome), projection about 194. Worst case: the 4 h wall limit on two engines is 8 GPU-h, which with about 1 GPU-h of start and probes gives about 199.6, still inside 200; the engines are stopped as soon as the arms end. The cap goes from 195 to 200. If the run reaches 200 it stops and is reported. Engines are the two used before, the third only if the co-location check passes.

## Amendment 23, 2026-12-18 (RQ2 on Qwen4: an OpenCode RFT adapter, joint RFT against a merge; cap 175, raised to 185 after pilot 1, then to 195 before training; written before it runs)

Numbers marked "estimate" are planning figures, not measurements. Nothing in this amendment has been run on a GPU.

**(a) Why.** Amendment 22 found that `q4-rft1`, trained on Pi trajectories only, solved 4 fewer of the 48 OpenCode tasks than Qwen4 base (-8.3 pp, CI [-16.7, -2.1], "harm shown"; sign test on the 4 discordant tasks p = 0.125). One Pi-trained adapter therefore does not serve both harnesses on Qwen4 (RQ1). On the owner's decision of 2026-12-18 (do RQ2, cap raised from 160 to 175), this amendment asks RQ2 on Qwen4 with the method that has worked mechanically, rejection-sampling fine-tuning: is one adapter trained on both harnesses' data (**joint**) different from two single-harness adapters merged (**merged**), on each harness? No Qwen4 OpenCode training data exists, so it is collected first.

**(b) OpenCode data (frozen before training).**
1. **Capture.** The existing OpenCode evaluation logs do not hold OpenCode's system prompt or tool schemas, so they cannot be turned into exact training data (CPU check, 2026-12-18). Rollouts are collected through the OpenEnv capture path that `joint-g1` used, which records the engine's prompt and completion token ids per model call. The repo change that writes these turns to file and reads them in `scripts/rl/rft/rft_data.py` is merged before any GPU step. Because token ids come from the engine, no re-render is needed. Instead, each kept trajectory must be single-rooted, meaning every call's prompt extends the previous call's prompt and completion, and each completion's length must equal the engine's count.
2. **Tasks.** The 68 tasks of the Qwen4 Pi screen that Qwen4 solved at least once in 3 attempts (38 mid-band and 30 at 3 of 3), all from the train side. Strata A and B, the dev set, the 48 OpenCode tasks and validation repositories are left out, and the overlap is checked by task id and must be zero. Missing OpenCode images are built first (CPU only).
3. **Rollouts.** Qwen4 base through the OpenEnv training seam's OpenCode v2 configuration (the one `joint-g1` used), with Amendment 22 (c)'s sampling except top_k: T 0.8, top_p 1.0 (top_k: see the correction below), reasoning off, 131,072 context, 1,800 s per trial. Two engines, graded offline as in training. Where the seam differs from Amendment 22's evaluation setup (tool settings, call limit, context handling), the differences are written into the run manifest before collection and reported. Note that in `joint-g1` many OpenCode rollouts ended at the context limit. **Correction (2026-12-18, before any rollout was graded):** the OpenEnv training seam refuses any `top_k` other than -1 (`ValueError: training sampling requires top_k=-1`, capture smoke attempt 2), so collection uses T 0.8, top_p 1.0 and **top_k -1** (no top-k cut). The evaluations in (d) keep Amendment 22 (c)'s top_k 20. The training data is therefore sampled slightly more broadly than the evaluation; this is reported with the confounds in (h). Compaction leaves no explicit event in OpenCode; a compacted trajectory breaks the single-root check of step 1 and is dropped there.
4. **Selection.** The selection rule is Amendment 20 (b) 1, 2 and 4: reward 1, no flags, no model call that ended in an error, no compaction (detected by the single-root check), at most 4 per task, fewest model calls first, at most 32,768 tokens. Step 3 is replaced by the single-root check above.
5. **Floor.** If fewer than 60 trajectories or fewer than 20 tasks pass, no adapter is trained. The lead then reports and asks the owner.

**(c) Adapters (no search).** Every training run uses Amendment 20 (c) unchanged: fresh LoRA rank 32, alpha 64, the ten Qwen4 suffixes, completion-only loss, 2 epochs, 8 trajectories per step, learning rate 1e-4 cosine with 3 warm-up steps, seed 0, the same smoke checks, stop rules and 3-hour wall limit (except as changed in (f)2). The trainer is `scripts/rl/rft/run_rft.sh`.
- **`q4-oc1`**: the OpenCode data of (b) only.
- **`q4-joint1`**: the union of `q4-rft1`'s Pi data (`rft_data.jsonl`, sha1 `ebebdc62…`, unchanged) and the OpenCode data of (b), shuffled with seed 0, with the source recorded per row. It runs 1.4 to 2 times the optimiser steps of each single-harness adapter, depending on how much OpenCode data passes. That is part of the joint method here and is a confound reported in (h).
- **`q4-merge1`**: `q4-rft1` and `q4-oc1` merged by concatenation (PEFT `cat`: the A and B matrices concatenated along rank, so the delta is exactly 0.5 · Δ_rft1 + 0.5 · Δ_oc1, rank 64). The weights 0.5 / 0.5 are fixed here and not searched, following the reported `cat` result in `docs/UPSTREAM.md`. The merge script and its CPU identity test are merged before use. A GPU smoke must show that vLLM loads the rank-64 module and that the adapter check reads `ADAPTER_ACTIVE`.

**(d) Evaluation (time-paired within each harness).**
1. **OpenCode:** `q4-oc1`, `q4-joint1` and `q4-merge1` on the 48 frozen tasks, one attempt each, run at the same time on the same two engines with the settings of Amendment 22 (c). The smoke and stop rules of Amendment 22 (c) and (e) apply per arm. Base and `q4-rft1` are taken from Amendment 22 (2026-12-18, other run).
2. **Pi:** `q4-joint1` and `q4-merge1` on stratum A (141 tasks), **one attempt each**, run at the same time with the settings of `qwen4-base-final`. Base and `q4-rft1` (2 attempts) are taken from earlier runs. For pairing against them, their per-task solve rate is the mean over their attempts. No dev screen and no stratum B, for budget.

**(e) Analysis (paired by task, bootstrap 10,000, seed 0; readings as Amendment 22 (d)).**
- **Primary (RQ2):** `q4-joint1` minus `q4-merge1`, separately under OpenCode (48 tasks) and under Pi (A, 141 tasks). Within each harness both arms run at the same time.
  - A lower bound above 0 reads "joint better shown".
  - An upper bound below 0 reads "merged better shown".
  - Otherwise the reading is "no difference shown".
  - Estimated resolution: about ±12 pp under OpenCode and about ±8 pp on A (one attempt).
- **Secondary, labelled not time-paired:** each new arm minus base, per harness. `q4-oc1` minus base and minus `q4-rft1` under OpenCode (did OpenCode data help OpenCode). `q4-joint1` and `q4-merge1` minus `q4-rft1` on A (does adding OpenCode data cost Pi).
- **RQ1 reading:** an adapter "serves both" only if neither harness reads "harm shown" against base and at least one reads "improvement shown". With these sample sizes a null is "not resolvable", not "no effect".
- **H3 on each new arm against base, per harness:** read as Amendment 22 (d) and descriptive. Solved counts are reported next to it, and endings by type are reported.
- **Counting:** as in Amendment 22 (d).
- **RQ2 summary across the two primaries.** Joint or merged is called better only if one harness shows it and the other does not show the opposite. If one harness shows "joint better" and the other "merged better", the answer is "harness-dependent". If neither shows a difference, the answer is "no difference shown at this resolution".

**(f) Gates and stop rules.** Each gate below that fails stops the run there; the lead reports and asks.
1. **Capture smoke.** On 2 tasks the turns are written, single-rooted and match the engine's counts.
2. **Pilot.** The 12 mid-band tasks that already have images, one attempt each. If fewer than 4 are solved, the run stops. At about 240 trials and about 80% of solved trajectories kept, the floor of 60 needs a solve rate of about 31% or more (superseded by the pilot 1 note below).
   **Pilot 1 result and second pilot (2026-12-18, owner's decision after the gate failed).**
   - Pilot 1 solved 3 of 12, below the gate of 4. Two settings drove this: the seam's default limit of 64 model calls per rollout, which 8 of the 9 failures used up (one of them rejected for low trajectory coverage at 64 calls); and the 32,768-token length limit, which one of the 3 solved trajectories exceeds (44,812 tokens), so only 2 of 12 were usable.
   - On the owner's decision, two collection settings change. The model call limit is raised to **100**, the turn budget of the Pi runs. The trajectory length limit of (b) 4 is raised to **49,152 tokens** (superseded by the pilot 2 note below: 84,000), but only if a one-step training smoke on a trajectory of that length fits in GPU memory; otherwise it stays at 32,768. The smoke runs alongside pilot 2 (see (g)); pilot 2's usable count is read only after the smoke has fixed the length limit.
   - **Pilot 2** runs 12 tasks with these settings, one attempt each. The tasks are the first 12 by task id of the 26 mid-band tasks that pilot 1 did not use, chosen before any rollout of pilot 2.
   - The gate is at least 4 of 12 solved **and** at least 4 of 12 usable, where usable means solved, single-rooted and within the length limit. At about 180 collection trials (longer rollouts at 100 calls, within the same 7 GPU-hours), a usable rate of one third reaches the floor of 60. If the gate fails, RQ2 stops; the lead reports and the owner decides whether to continue.
   - Pilot 2's rollouts count as collection data. Pilot 1's rollouts, made under the 64-call limit, are not used.
   - No third pilot.
   **Pilot 2 result and the length limit (2026-12-18, decided after pilot 2's lengths were seen).**
   - Pilot 2 solved 6 of 12, so the solve half of the gate passes. One solved trajectory has 2 agent roots and is excluded. The other five are 30k, 53k, 54k, 62k and 84k tokens, so only 1 fits under 49,152 and the usable half fails at the planned limit. **Without the post-hoc limit below, pilot 2 had 1 usable trajectory and the gate failed; it passes only because of the limit chosen after seeing the lengths (the fifth usable trajectory is 83,951 tokens against the limit of 84,000).** No third pilot remains.
   - Under the owner's instruction not to stop at limits that a setting can fix, the lead ran two one-step training smokes on real trajectories, one per GPU at the same time. At 62,099 tokens the peak was 203.7 GB. At 83,951 tokens the peak was 245.2 GB, out of 262 GB. Both passed the smoke checks. At 84k, a MIOpen convolution kernel reported a work size above its limit and fell back without failing.
   - **The length limit of (b) 4 is set to 84,000 tokens.** That is the longest length shown to fit, and it was chosen after seeing pilot 2's lengths. Under it pilot 2 has 5 usable trajectories, so the gate passes (at least 4 solved and at least 4 usable).
   - Training time grows with length. The 84k step took about 400 s including load. The estimate in (g) is therefore replaced: `q4-oc1` about 3 to 6 GPU-hours and `q4-joint1` about 4 to 8 (7 to 14 together, against 4.0 to 5.5), and the two long smokes add about 0.4. The projected total becomes about 177.8 to 184.8, inside 185 with little margin. Under the owner's decision the lead re-projects before each stage and records any overrun here, without stopping.
   - If a training run goes out of memory on a row (the 84k smoke left about 17 GB free), the length limit falls back to 62,099 (the other length that passed), the usable count is recomputed, the floor of (b) 5 is re-read, and training restarts once.
   - **Training wall limit (2026-12-18, before training).** Amendment 20 (c)'s 3-hour wall limit does not fit trajectories of about 40k tokens on average. The estimate comes from measured throughput: 765 tokens/s for `q4-rft1`, 355 tokens/s at 62k and 286 tokens/s at 84k. The estimate is from `rq2/estimate.py`, log-linear in length between these points. On the interim data (84 OpenCode rows, mean 41k tokens; joint 231 rows) it gives `q4-oc1` 4.6 hours and `q4-joint1` 6.1 hours for 2 epochs. For the final data, expected at 110 to 140 OpenCode rows, it gives about 6 to 8 and 8 to 10 hours; the final figure is recomputed and logged when the data is frozen. The wall limits are set to **8 hours for `q4-oc1` and 12 hours for `q4-joint1`**, and epochs are not cut. The two trainings run at the same time on the two experiment GPUs. With training at 14 to 18 GPU-hours instead of 7 to 14, the projected total is about 184.8 to 188.8, and up to about 190.8 if both trainings reach their wall limits. **Under the owner's decision not to stop at limits, the cap of this amendment is raised again, from 185 to 195**, and the stop rule of (g) reads against 195.
   - Confound added to (h): the OpenCode data is much longer than the Pi data (32,768-token limit), so `q4-oc1` and `q4-joint1` train on longer sequences. This is reported.
3. **Collection.** Collection stops at 7 GPU-hours (estimate after pilot 1: about 180 trials at the 100-call limit, about 2.6 per task) or when every task has 4 attempts.
4. **Floor.** The floor of (b) 5 must be met.
5. **Training.** The stop rules of Amendment 20 (c).
6. **Merge smoke.** As in (c).
7. **Evaluation.** The stop rules of Amendment 22 (e) per arm, for both harnesses.

**(g) Budget.** About 150.3 GPU-hours were used before this amendment (Amendment 22 about 3.3). The amendment was written with a cap of 175 and a projection of 173.2 to 174.3. **Owner's decision (2026-12-18, after pilot 1): do not stop at the cap; optimise and use the GPUs in parallel. The cap of this amendment is raised from 175 to 185.** Current estimates:

| Stage | GPU-hours (estimate) |
| --- | --- |
| Capture smoke (3 attempts) and pilot 1 | 0.6 (used) |
| Pilot 2 | 0.5 |
| Length smoke | 0.2 |
| Collection | at most 7 |
| Two trainings and their smokes | 4.0 to 5.5 at up to 49,152 tokens (`q4-rft1` trained 147 rows of at most 32,768 tokens in 1.77 h); **replaced after pilot 2 by 7 to 14 at up to 84,000 tokens, plus 0.4 for the long smokes** |
| Merge smoke | 0.1 |
| OpenCode evaluation, 3 arms | 5 (Amendment 22 measured 3.3 for 2 arms) |
| Pi A, 2 arms × 141 | 6.9 (about 88 GPU-s per trial, as `q4-rft1`'s A/B) |

The projection was about 174.6 to 176.1 at the cap of 185, then 177.8 to 184.8 after pilot 2. **The current cap is 195.** After the training estimate in (f)2 the projection is 184.8 to 188.8, and 190.8 in the worst case, inside 195. Before every stage the lead projects the total; if the projection is above 195, that stage does not start and the lead reports. Stages that do not depend on each other run at the same time:
- The length smoke runs on a third, shared GPU next to other resident services (at least 20 GB kept free; ours stopped if their load starts or free memory drops below 10 GB), while pilot 2 runs on the two experiment GPUs. Pilot 2's usable count is read only after the smoke has fixed the length limit.
- The two trainings run at the same time, one per experiment GPU.
- The OpenCode and Pi evaluations share the two experiment GPUs and the shared GPU where memory allows.

**(h) Confounds and not claimed.**
- `q4-joint1` sees more optimiser steps and more data than either single adapter.
- The OpenCode training data runs up to 84,000 tokens per trajectory, far longer than the Pi data (at most 32,768), so `q4-oc1` and `q4-joint1` train on longer sequences, unlike the Pi component of `q4-merge1`.
- Collection caps a rollout at 100 model calls and uses the seam's other settings; the OpenCode evaluation has no call limit. The training data therefore favours trajectories that finish within 100 calls, while evaluated OpenCode runs can be longer.
- The OpenCode training data is sampled at T 0.8, top_p 1.0, top_k -1, because the training seam requires the full vocabulary. The evaluations use top_k 20, so the adapters are trained on slightly broader samples than they are evaluated on.
- `q4-merge1` is rank 64 and `q4-joint1` rank 32, so their capacity differs; the 0.5 / 0.5 weights also halve each component's delta.
- Every engine in this amendment runs with `--max-lora-rank 64` to load the merged module, unlike the rank-32 setting of the earlier runs. This changes the engines' memory and speed, not the arithmetic of a rank-32 adapter.
- The merge weights are one fixed choice.
- The base and `q4-rft1` arms are from earlier runs on both harnesses, and the Pi base arm ran without the LoRA path.
- Stratum A and the 48 OpenCode tasks have been read before: this is the third and fourth Qwen4 adapter on A (after `q4-r1` and `q4-rft1`), and the second to fourth on the 48 tasks. No choice between `q4-joint1` and `q4-merge1` is made from them beyond the pre-registered primary, and none of them is tuned on them.
- One attempt per task and one repository (dask/dask) on A and on the 48.
- The OpenCode training data comes from tasks screened under Pi.
- Not claimed: that the result holds for GRPO, other merge weights, other models or other harnesses.

## Amendment 22, 2026-12-18 (`q4-rft2` stopped; back to the cross-harness questions: `q4-rft1` and Qwen4 base under OpenCode; written before it runs)

Numbers marked "estimate" are planning figures, not measurements. Nothing in this amendment has been run on a GPU.

**(a) Why.** Since Amendment 13 every Qwen4 run trained and was evaluated under Pi only. The project's questions are cross-harness (README; RESEARCH.md RQ1 to RQ4). On the owner's decision of 2026-12-17, `q4-rft2` (Amendment 21) was stopped after 4 of 33 steps (no adapter, not evaluated; about 0.2 GPU-hours), and the remaining budget goes to the question Amendment 21 did not ask: does `q4-rft1`, trained on Pi trajectories only, change anything under OpenCode? This is the Pi-to-OpenCode transfer half of RQ1 for Qwen4, and the first data for RQ4 (the same method on another model generation). Amendment 21 (c) to (e) no longer apply.

**(b) Arms and pairing.** Qwen4 base (`qwen4`) and `q4-rft1` (`q4rft1`, sha1 `41ac2924…350e`) served from the same two LoRA engines and run **at the same time**, 8 trials in flight per arm, the tasks in the same order. This removes the day and engine-configuration confounds of the Pi evaluation (the base arm on another day, without LoRA). What remains: the LoRA path is slower (median wall +32% to +49% under Pi), and under the 1,800 s cap that can turn into more timeouts for the adapter arm, which affects the solve rate, not only latency; it is reported through timeouts per arm. The two arms share the engines and compete for them. One attempt per task, no repeat. No Qwen4 OpenCode run exists, so the base arm is new.

**(c) Tasks and settings.** The 48 frozen OpenCode tasks of the Qwen3.8 OpenCode evaluation (2026-12-08; one attempt each), OpenCode v2 2.2.7 with the file watcher off, Harbor 0.27.0, 1,800 s per trial, T 0.8, top_p 1.0, top_k 20, reasoning off, 131,072 context. Differences from the Pi evaluation: OpenCode has no turn limit, only the 1,800 s timeout (in the Qwen3.8 run 34 of 93 graded trials hit it); Qwen4's tool-call parser has not run with OpenCode; OpenCode sets no context limit for an unknown model id, so compaction or `context_limit` endings may occur. **Smoke first:** 2 tasks per arm, at most 600 s each; it must show model calls and tool calls in both arms, no tool-call markup left in assistant text, and graded verdicts. A failed smoke stops here and the lead reports.

**(d) Analysis (no tuning, nothing selected).**
- **Primary:** `q4-rft1` minus base under OpenCode, paired by task, bootstrap 95% CI (10,000, seed 0): lower bound above 0 reads "improvement shown"; upper bound below 0 reads "harm shown"; otherwise "no difference shown". With 48 tasks and one attempt the interval is about ±12 pp (estimate), so only a difference of about 15 pp or more can show; a smaller effect is reported as not resolvable here, not as "no effect".
- **Secondary, H3 as RESEARCH.md defines it:** on tasks solved in both arms, the paired change in median tool calls or in tokens must fall with a CI excluding 0; and cost per solved task over all 48 tasks must not rise, read as the ratio `q4-rft1` / base of tokens per solved task and of tool calls per solved task having a point estimate of at most 1, reported with its bootstrap interval (an interval that lies wholly above 1 means it rose). The H3 reading uses tokens and tool calls only; GPU-seconds per solved task is reported but not used, because the slower LoRA path biases it against the adapter arm. Solved counts are reported next to it, so a fall in cost bought by more failures is not read as support. With an estimated 8 to 12 tasks solved by both, this is descriptive.
- **Counting:** timeouts count as graded failures. A task with an infrastructure error in either arm is dropped from both arms for the paired analyses; the count of such tasks is reported, and a second table counts infrastructure errors as unsolved.
- **Also reported:** endings by type (timeout, `context_limit`, compaction), per arm.

**(e) Stop rules.** In either arm, more than 10 infrastructure errors or more than 3 trials with no model call among its first 30: that arm stops and the lead reports. If 30 minutes after launch the engines have seen no request from an arm (OpenCode has hung before with live processes and no calls), that arm stops and the lead reports. A wall limit of 5 hours. The network check of Amendment 19 (c) before launch.

**(f) Budget.** Before this amendment about 147.0 GPU-hours (Amendments 20 and 21, with `q4-rft2`'s 0.2). This amendment: smoke and engine start about 0.5, the two arms about 6.3 (estimate from the Qwen3.8 OpenCode run's measured wall, 0.42 slot-hours per trial, scaled by 1.25 for LoRA), planning high 9.2: total about 154 to 156; worst case at the 5-hour wall limit on two GPUs (10) plus 0.5 is about 157.5, **inside the cap of 160**. A second attempt per task (6 to 9 more) is not part of this amendment.

**(g) Not claimed.** That RFT on Pi helps or harms OpenCode unless (d) shows it; that a null result means no effect (the sample resolves only large effects); anything about joint training or merging (RQ2), which no Qwen4 run has addressed.

## Amendment 21, 2026-12-17 (`q4-rft1` showed fewer calls but not "compact"; a stricter short-first run, `q4-rft2`; written before it runs)

Numbers marked "estimate" are planning figures, not measurements. Nothing in this amendment has been run on a GPU.

**(a) Why.** `q4-rft1` (Amendment 20) met the pre-registered "fewer calls" test on stratum A (tool calls per task -16.4%, CI [-21.5, -11.5]; trials at the 100-call limit 48.2% to 33.7%; median input tokens -45%) with no change shown in solve rate (+2.1 pp, CI [-2.8, +7.1]), but not the "compact" rule (a fall of at least 20%). Its training data had a median of 27 model calls and 41% of it was above 30. On the owner's decision of 2026-12-17 ("q4-rft2: stricter short trajectories"), `q4-rft2` asks whether training only on the shortest solved trajectories, for one more epoch, moves calls further without losing solve rate.

**(b) Data.** Amendment 20 (b) unchanged (filters, exclusions, exact re-tokenisation, at most 4 per task, fewest calls first, at most 32,768 tokens), on the same 384 transcripts, with **one added filter before the per-task cap: at most 30 model calls**. Counted on CPU from the verified rows of the repo pipeline before this amendment: **87 trajectories on 33 tasks** (32 from Qwen4 base, 55 from `q4-r1` adapters), 285,704 trained tokens. (The owner's option quoted 88 on 34 from the inventory before re-tokenisation; 87 on 33 is the count after it.) The repo pipeline reproduced `q4-rft1`'s verification (287 of 384 rows pass) and its dataset row for row (147 rows on 48 tasks, same sorted sha1). Built with the repo pipeline (`scripts/rl/rft/rft_data.py`, with a `--max-model-calls` option added for this, tested, in a separate pull request) and recorded with its sha1. **If fewer than 60 trajectories or 25 tasks pass, the run does not start.** 15 of `q4-rft1`'s 48 tasks have no trajectory of 30 calls or fewer and drop out; the data is a subset of `q4-rft1`'s pool, not new data.

**(c) Training.** Amendment 20 (c) unchanged (fresh LoRA rank 32, alpha 64, the ten Qwen4 suffixes, completion-only loss, 8 trajectories per step, learning rate 1e-4 cosine with 3 warm-up steps, seed 0, the smoke checks, the stop rules, the 3-hour wall limit), with **one change: 3 epochs instead of 2** (about 33 optimiser steps, against `q4-rft1`'s 38 on more data). The trainer is the repo's `scripts/rl/rft/run_rft.sh` (pull request #108); its smoke on the GPU reproduced the experiment version's one-step result exactly (step-0 negative log-likelihood 0.239524, gradient norm 0.125158). No other value changes and nothing is searched.

**(d) Evaluation.** Amendment 20 (d) unchanged: adapter check; dev screen (36 tasks, settings of `qwen4-base-dev`, no-go at 9 or fewer solved); then stratum A (141 x 2) and B (63 x 1) with the settings of `qwen4-base-final`. **Primary:** `q4-rft2` minus Qwen4 base on A, paired by task, bootstrap 95% CI; lower bound above 0 reads "improvement shown". **Secondary:** the compactness rule of Amendment 20 (d)4 against base, unchanged ("fewer calls shown" if the upper bound of the relative change in tool calls per task is below 0; "compact" if also a fall of at least 20% and at most 38% of A trials at the 100-call limit), and the trade-off clause. **Also reported, paired by task:** `q4-rft2` minus `q4-rft1` on solve rate and on tool calls.
- **Repeated use of stratum A and dev.** This is the third Qwen4 adapter read on A (after `q4-r1` and `q4-rft1`) and the second RFT variant, and the second use of the dev set as a go/no-go. Both are reported with their intervals; neither is called the better one from A unless the paired `q4-rft2` minus `q4-rft1` interval excludes 0, and any later choice between them is labelled as made on A. No third variant is read on A under this amendment.

**(e) Budget.** Before this amendment about 146.7 GPU-hours (Amendment 20's run about 10.9), plus the repo trainer's smoke about 0.05: about 146.8. This amendment: smoke at most 0.1, training at most 3 (estimate about 1.3), dev about 0.6, A/B about 8.4 (as `q4-rft1`): about 157 to 159 (worst case about 159), **inside the cap of 160 of Amendment 20 (e)**. If the projected total at the start of A/B is above 160, A/B does not start and the lead asks the owner.

**(f) If something fails.** As Amendment 20 (f).

**(g) Not claimed.** That shorter data caused any difference between `q4-rft1` and `q4-rft2` (the data, its size and the epoch count change together); that either variant beats the Qwen3.8 adapters; transfer to other harnesses.

## Amendment 20, 2026-12-17 (`q4-r1` showed no improvement; rejection-sampling fine-tuning of Qwen4, `q4-rft1`; written before it runs)

Numbers marked "estimate" are planning figures, not measurements. Nothing in this amendment has been run on a GPU.

**(a) Why.** `q4-r1` (Amendment 15, attempt 5, 24 steps) showed no improvement over Qwen4 base on stratum A (-0.7 pp, 95% CI [-5.0, +3.9]) or B (0.0 pp), and the median trial on A still used about 100 tool calls; 45% of A trials reached the 100-call limit. On the owner's decision of 2026-12-17 (RFT, with a budget increase), the next method is rejection-sampling fine-tuning, the method of `rft1`: supervised fine-tuning of a LoRA on Qwen4's own solved trajectories, chosen short first. The question is whether imitating Qwen4's own short successes moves it toward fewer calls (the Qwen3.8 reference adapter solved 40.1% of A with a median of 14 tool calls; GRPO did not move Qwen4 there) without losing solve rate. No GRPO run on Qwen4 is planned under this amendment.

**(b) Data (frozen before training).** A CPU inventory (2026-12-16) found 384 clean solved Qwen4 trajectories with full transcripts on 53 tasks, none of them in strata A or B (204 task ids) or the dev set; median 35 model calls, 38% at 30 or fewer. The 384 transcripts (95 from the screen, 289 from `q4-r1` attempts 2 to 5) were copied from temporary storage to the experiment directory with a checksum manifest on 2026-12-16 (384 of 384 checksums match); Pi's session logs hold the system prompt and the tool schemas needed for step 3. The selection is `rft1`'s rule with these differences, nothing else changed:
1. reward 1, valid reward, no `forbidden` or `suspicious` flag, no agent exception except a timeout after a graded pass (as `rft1`); **added:** no model call that ended in an error (for example a 404 or a reset), no `stale_adapter` or `closed` row, no compaction step;
2. never a task of strata A or B, of the guard sets or of the dev set, never a validation repository (as `rft1`); the overlap is checked by task id and must be zero;
3. exact re-tokenisation (as `rft1`: every assistant turn's prompt must have the engine's prompt token count, the renders must be prefixes of the last one, a completion may differ from the engine's count by at most 2 tokens); **different:** Qwen4's chat template with reasoning off, as the engine served it (a render without that setting does not match the engine's counts and fails the check);
4. at most 4 per task, at most 32,768 tokens per trajectory (as `rft1`); **different:** ranked by fewest model calls, then fewest tokens (`rft1` ranked by agent turns, which in Pi are model calls);
5. **different, sources:** `rft1` kept only the reference adapter's trials and checked that its `v1` rollouts ran the reference weights; that check does not apply here. The sources are Qwen4 base (the training screen) and the `q4-r1` adapters at various steps of attempts 2 to 5 (289 of 384, about three quarters); `q4-r1`'s final adapter was not distinguishable from the base on A. The source of every selected trajectory is recorded and reported.
The inventory estimates 174 trajectories on 53 tasks before step 3. **If fewer than 100 trajectories or fewer than 30 tasks pass, the run does not start** and the lead reports.

**(c) Training (frozen; no search).** A fresh LoRA on Qwen4 base (rank 32, alpha 64, the ten projection suffixes of Amendment 13 (c), as `q4-r1`), loss on the model's own tokens only (completion mask, as `rft1`), 2 epochs, 8 trajectories per optimiser step (about 44 steps for 174 trajectories), learning rate 1e-4 with a cosine schedule and 3 warm-up steps, seed 0, the trainer image and the Qwen4 patch of `q4-r1` (Amendment 13 (c)), one GPU, no network.
- **Learning rate.** `rft1`'s 2e-5 continued an adapter already trained on this behaviour, and `q4-r1`'s 1e-5 is a policy-gradient rate; neither fits supervised training of a LoRA from zero (`B = 0`). 1e-4 is at the lower end of the usual range for supervised LoRA training (TRL's and PEFT's examples use 1e-4 to 2e-4) and was chosen once, here, without a run. The risk is that it is too low or too high to change the behaviour in about 44 steps; the checks below make either readable.
- **Smoke first** (the longest trajectory, one optimiser step), which must show: peak memory recorded and inside the GPU; a finite loss; the Qwen4 patch applied, shown by its own log line (`qwen4 tree-packing patches applied: ...`, emitted at INFO level by the smoke script; `q4-r1`'s logs do not hold this line, so it is not assumed) and by a check in the script that the attention implementation is the dense one; `SFTTrainer` running on Qwen4 (`rft1` ran it on Qwen3.8 only); at least one LoRA `B` matrix non-zero after the step.
- **Recorded during training (sanity, not gates):** the loss of the first step (on the model's own samples it should be close to their mean negative log-likelihood, which is logged from the same batch at step 0); the loss by step (expected to fall); the gradient norm.
- **Stop rules:** loss or gradient norm not finite; gradient norm above 50 for 3 steps; wall limit 3 hours. The final adapter is the result; no intermediate checkpoint is evaluated.

**(d) Dev screen, then evaluation (no tuning).**
1. **Adapter check**, before any trial: outputs at T=0 differ from the base's (as for `q4-r1`).
2. **Dev screen** (as in the owner's decision): the 36 frozen dev tasks, one attempt, the settings of `qwen4-base-dev` (Amendment 13; T=1.0, 65,536 context, 64 calls), on the adapter engine. It is a go/no-go for the A/B evaluation, not a selection: there is one adapter and nothing is chosen. **No-go** if the adapter solves 9 or fewer of 36 (`qwen4-base-dev` solved 15; the base arm is not time-paired) — the adapter is then reported as damaging and A/B is not run. Its median tool calls and its share at the 64-call limit are reported against the base's 59 and 14 of 36.
3. **A/B evaluation** as Amendment 15 (e), unchanged: the final adapter on stratum A (141 x 2) and B (63 x 1) with the settings and task lists of `qwen4-base-final`, served as a LoRA module. **Primary:** `q4-rft1` minus `qwen4-base-final` on A, paired by task, bootstrap 95% CI (10,000): lower bound above 0 reads "improvement shown", otherwise "no improvement shown" with the interval. B with its interval, not a gate.
4. **Secondary, compactness (pre-registered here, because it is the aim of (a)):** on A, the per-task mean of tool calls (two attempts), paired by task against base, bootstrap 95% CI of the relative change. "Fewer calls shown" if the upper bound is below 0; "compact" if, in addition, the point estimate is a fall of at least 20% and the share of A trials at the 100-call limit falls by at least 20% of base's 48% (to 38% or less). A fall in calls with a solve-rate interval whose lower bound is below -5 pp is reported as a trade-off, not as a gain.
5. Cost against base as before (model calls, input tokens, wall time per trial), a rise above 20% called out. Context, not criteria: `q4-r1` (2026-12-16), the Qwen3.8 reference adapter and S3c final. The confounds of Amendment 15 (e) apply and are stated with every table.

**(e) Budget.** Before this amendment about 135.8 GPU-hours (training of `q4-r1` about 126.9, its evaluation about 8.9). This amendment: smoke at most 0.3, training at most 3 (estimate 1 to 2; `rft1` used 1.8 on Qwen3.8), dev screen about 0.5 (estimate; the base dev run took about 0.33 on an engine without LoRA), evaluation about 9 (what `q4-r1`'s used on a LoRA engine): about 147 to 149. **The cap is raised to 160 GPU-hours** on the owner's decision of 2026-12-17 (RFT with a budget increase of about 15). A second training run or a learning-rate search needs a new amendment.

**(f) If something fails.** One change at a time, no blind rerun. Out of memory in the smoke: the trajectory length cap may drop to 24,576 tokens once, recorded here before the full run. A stop rule during training, a failed smoke check or a failed adapter check: the lead reports and the owner decides. An infrastructure failure in the evaluation: the evaluation's own resume rule.

**(g) Not claimed.** That RFT helps before (d) says so; that the effect, if any, comes from the short-first selection rather than from more Pi-specific exposure (no control run); transfer to other harnesses. Training uses the dense-attention approximation of Amendment 13 (c) against the engine's sparse attention (S0's trainer-against-engine gap on sampled tokens was 0.033 to 0.039); for supervised training this means the loss is computed on a slightly different model than the one served, and no claim is made that the gap is harmless beyond what the evaluation shows.

## Amendment 19, 2026-12-16 (q4-r1 attempt 4 stopped on the no-verdict rule; the resets explained and removed; attempt 5 replaces the exit rule)

**(a) What happened.** Attempt 4 (Amendments 15, 16 and 18; both fixes of Amendment 18 (c) merged, the check of 18 (d), run `q4r1-a18d-1`, passed: 16 of 16 rollouts with a verdict, 12 past 24,000 tokens, no compaction step) trained 14 of 24 steps and stopped at 04:26Z on 2026-12-16 on the rule "more than 20% of the last 50 rollouts without a verdict" (14 of 50). No gate was exceeded (sampling log-probability difference 0.019 to 0.050 against 0.181; importance ratio at most 35.5 against 100; gradient norm at most 0.18). Of 160 rollouts, 127 were graded, 14 had no verdict, 11 were `stale_adapter` (two groups whose adapter was unloaded, each with the engine's 404s on record; not counted, as Amendment 18 (c)2 provides; this is the first use of that path on the real server) and 8 were closed. No rollout failed on compaction. The step-14 adapter is kept as a failed run and is not evaluated.

**(b) Diagnosis.** All 14 rollouts without a verdict were `no_turns`, the agent made no model call (tasks 13 to 17; tasks 0 to 12 had none); in the 9 whose agent logs were read (tasks 13 to 15), every call was reset after about 15 s. The `no_turns` of attempt 2 (Amendment 17 (b)) and 14 resets in the base evaluation (rerun there as infrastructure errors) look the same and are consistent with the cause below, but their subnets were not checked. Cause, shown without a GPU:
- In a failing rollout, the sandbox's egress sidecar could not open a connection to the rollout's inference forwarder (`dial ... i/o timeout` after 15 s), so the forwarder saw no connection; in a passing rollout of the same task, it did. This held for every rollout of tasks 14 to 17 whose sidecar logs were kept.
- The host's firewall held 15 per-address drop rules that Docker installs for container addresses, left behind for networks that no longer existed. They covered addresses in 15 of the rollout subnets that the training server leases in order from the start of its range at every launch. A new rollout given one of those subnets lost the packets to that address. Each launch reaches those subnets after about 100 rollouts (70 to 80 minutes): in attempts 2 and 4 the first `no_turns` was the 105th or 106th rollout, and from task 13 on the rollouts that leased one of those subnets failed; attempt 3 (72 rollouts) did not get there.
- With plain Docker (a network on the same subnet, a forwarder and a client), the 9 subnets of the failing rollouts that were tested failed every time and 6 subnets without a rule passed every time.
- The 15 subnets were first leased on 2026-12-11 (their lease files); when and how the rules were left behind is not shown by any log and was not reproduced (five ways of tearing down, including 16 in parallel, left none).
The earlier reading of these resets as a load or timing problem (Amendment 17 (b)) was wrong.

**(c) Changes.** The 15 rules were removed on the owner's approval (2026-12-16), after a backup of the firewall state; rules for live networks and other address ranges were not touched. Before attempt 5 starts, the firewall must hold no stale rule for the training range, and the same plain-Docker probe has to pass on the 9 subnets that failed and on the first 1,024 subnets of the lease order (attempt 4 had used about 320 in 14 steps). Before each launch, the operator runs a read-only check that refuses to start while any such stale rule exists for the training range (it needs administrator rights to read, so it is an operator step, not part of the training server). Nothing in the experiment changes.

**(d) Attempt 5 and the exit rule.** On the owner's decision of 2026-12-16 (fix the network and run again), **this replaces the exit rule of Amendment 18 (e)**: attempt 5 is Amendment 15 as amended by 16 and 18 (c), started from scratch with `STOP_SERVICES=1`. The GPU check of Amendment 18 (d) is not repeated (no harness code changed); the subnet probe of (c) replaces it for this defect. If attempt 5 stops before 24 steps for an infrastructure reason, there is no attempt 6 on this authority: the lead reports with the evidence and the owner decides (RFT as in Amendment 18 (e) or otherwise). A stop on a gate or a gradient rule is reported and the owner decides, as before.

**(e) Budget.** Before this amendment about 118.7 (Amendment 18 (f)). The check of 18 (d) used 0.20 GPU-hours and attempt 4 about 3.5 (engine 02:47:08Z to 04:32:41Z, trainer from 02:50:30Z): about 122.4. Attempt 5 6 to 9 and its evaluation about 7.7: total about 136 to 139, inside the cap of 145 of Amendment 18 (f).

**(f) Not claimed.** That no other cause of resets exists; that the stale rules will not come back (the launch check is there to catch them); that attempt 5 trains well.

## Amendment 18, 2026-12-16 (q4-r1 attempt 3 stopped on the no-verdict rule; two harness defects fixed; attempt 4 with an exit rule)

**(a) What happened.** Attempt 3 (Amendment 17, unchanged settings; the checks of Amendment 16 passed) trained 6 of 24 steps and stopped at 05:34Z on 2026-12-14 on the rule "more than 20% of the last 50 rollouts without a verdict" (11 of 50). No gate was exceeded. Of 72 rollouts, 53 were graded, 11 had no verdict and 8 were closed at the end. The step-6 adapter is kept as a failed run and is not evaluated, for the reason given for attempt 2 in Amendment 17 (a).

**(b) Diagnosis (logs only, no GPU).** All 11 rollouts without a verdict were rejected by the capture check as `turn_mismatch`, but there were two causes:
- **3 (tasks 4 and 7): Pi's automatic context compaction**, the case of Amendment 17 (b). The trajectory has one compaction step that the intercepted calls do not have. The training seam already switches compaction off for OpenCode; it did not for Pi.
- **8 (all of task 6): the adapter they were sampled from was unloaded while they ran.** The 8 rollouts started on `trl-policy-v4`. Two weight syncs came 29 s apart (`v5` at 05:21:52Z, `v6` at 05:22:21Z), and the trainer keeps only the current and the previous adapter loaded, so loading `v6` removed `v4`. Their next model calls got 404 ("model `trl-policy-v4` does not exist", 32 such errors in the engine log), Pi retried and gave up, and the shortened trajectory failed the capture check.
A first reading by the lead had put all 11 down to compaction; that was wrong, and fixing compaction alone would have left 8 of 50 (16%) to recur at the next pair of close syncs. With `max_staleness` 1, a rollout that spans two syncs has staleness 2 and is dropped by the trainer even when it finishes (the trainer log of attempt 3 has 21 lines "dropping stale sample (staleness=2, max=1)"). So these 8 rollouts were never going to be trained on; the defect is that they counted as failures. The `no_turns` resets of attempt 2 did not occur in attempt 3 (0 of 72); their cause is still not known.

**(c) Changes (two pull requests with tests, reviewed and merged before the run).**
1. Pi's automatic compaction is off in the training seam only (evaluation unchanged). A rollout that reaches the context limit ends there and is graded on the state of the repository, like one that reaches the 64-call limit.
2. **A change to the stop rule, registered here.** When a rollout ends without a verdict, the ledger asks the engine which adapters it serves; if the rollout's policy adapter (`trl-policy-*`) is no longer served **and** the rollout's own record shows a 404 for that adapter name, the rollout is recorded as `stale_adapter` in `rollouts.jsonl` and left out of the windows of the no-verdict and `verifier_failed` rules, as `closed` rows are (Amendment 15 (c)). Rollouts are not cut short and TRL is not changed (after the 404 Pi gives up within seconds). Everything else still counts: a failure without that 404 (for example a reset) even if the adapter was retired meanwhile, a failure while the adapter is still served, an engine that cannot be asked, a model that is not a policy adapter. Tests with a fake engine that loads and unloads as TRL does pin both sides: the 8 rollouts of the task 6 case count 0, and the same case without the check stops at 11 of 50. `stale_adapter` rows are reported in every table of the run.
Apart from (c)2, these change the harness, not the experiment: settings, the other stop rules, the checks of Amendment 16 and the evaluation of Amendment 15 (e) stay. With compaction off, the bias of Amendment 17 (e) changes form: long rollouts are no longer dropped but end at the context limit; they are expected to score mostly 0 (not measured).

**(d) Before the run: a short check (at most 0.5 GPU-hours per run of the check).** Through the training seam on the base, one group of 8 rollouts each of tasks 4 and 7 (where compaction happened). Pass: every rollout has a verdict; at least one rollout passes 24,000 tokens of context (about where compaction started before) with no compaction step in its trajectory; and any that reaches the context limit ends as `context_limit` and is graded. If no rollout passes 24,000 tokens, the check has not tested the fix and is repeated once on the same tasks; if it still does not, the lead reports before any run. The unload case of (c)2 needs two close syncs and is covered by a unit test with a fake engine, not on the GPU. On a fail, no run; the lead reports.

**(e) Attempt 4 and the exit rule.** This supersedes Amendment 17 (d) (no attempt 4) and, for this run, the one-restart rule of Amendment 15 (g). Attempt 4 is Amendment 15 as amended by 16 and this one, started from scratch with `STOP_SERVICES=1`. **If it stops before 24 steps for an infrastructure reason** (no-verdict or `verifier_failed` rules, a crash), **there is no further GRPO attempt on Qwen4**: the next step is rejection-sampling fine-tuning (RFT) of Qwen4 on its own solved trajectories, the method of `rft1`, evaluated as in Amendment 15 (e), under a new amendment (owner's decision of 2026-12-16). A stop on a gate or a gradient rule is reported and the owner decides.

**(f) Budget.** Before this amendment about 116.9 (Amendment 17 (d)). Attempt 3 used 1.8 GPU-hours (engine 04:38:50Z to 05:35:05Z, trainer from 04:43:44Z): about 118.7. This amendment: check at most 0.5 (1.0 if it is repeated), attempt 4 6 to 9, evaluation about 7.7: total about 133 to 136.5. **The cap is raised to 145 GPU-hours** on the owner's decisions of 2026-12-15 ("修 Pi 壓縮後重跑", fix Pi compaction and rerun, raising the cap to about 145) and 2026-12-16 (fix both defects and rerun). An RFT run under (e) needs its own budget line in its amendment.

**(g) Not claimed.** That the resets of attempt 2 will not return; that attempt 4 trains well; that the stale rollouts would have been useful training data.

## Amendment 17, 2026-12-14 (q4-r1 attempt 2 stopped on the no-verdict rule after 11 steps; attempt 3 runs unchanged)

**(a) What happened.** Attempt 2 of `q4-r1` (the first with the corrected v1 check of Amendment 16, which passed: 0.0 on the 2,000-token prefixes, 0.126 on the sampled tokens) trained 11 of 24 steps and stopped at 03:50Z on the rule "more than 20% of the last 50 rollouts without a verdict" (13 of 50). No gate was exceeded in any step (sampling log-probability difference 0.024 to 0.050 against 0.181; importance ratio at most 18.1 against 100; gradient norm 0.03 to 0.09; peak allocated memory about 150 GB). The adapter of step 11 exists but is not evaluated: an evaluation costs about 7.7 GPU-hours, and the training log does not justify it: the mean reward of the first, second and last 40 graded rollouts is 0.475, 0.525 and 0.525, but the task mix differs between those blocks (tasks are served in index order), so this is not a measure of learning. This attempt is kept as a failed run.

**(b) Diagnosis (no GPU for the first part; 0.25 GPU-hours for the rerun).** Of 144 rollouts, 16 had no verdict because the capture was rejected before the verifier:
- **10 `no_turns` (7%).** The agent made 0 successful model calls: every call to the capture proxy failed with `ECONNRESET` after about 15 s, three retries, about 75 to 100 s in all. All 10 were in four tasks (conan-10213, conan-13403, conan-14795, hydra-2189), none in tasks 0 to 12. Run alone on the base with 4 in flight (12 rollouts), these four tasks had no `no_turns` and no reset. So it is not the tasks; a load or timing cause (8 rollouts in flight, the trainer, a weight sync about every 5 minutes) is likely, but that load pattern was not rebuilt and the cause is not shown.
- **6 `turn_mismatch` (4%).** Each of these trials has one extra Pi context-compaction step in its trajectory (23.6K to 31.3K tokens before it, close to the 32,768-token context); the interception and Pi's own per-call usage agree and do not include it, so the capture check calls the trajectory inconsistent. This reproduced once in the rerun. The check is right to refuse such rows; it means very long rollouts are dropped.
- The engine did not refuse requests (all 12 adapter loads returned 200; the 400 errors are over-long prompts, for example 33,273 tokens against 32,768).

(Task 17's 8 rollouts were closed at the end of the run, not graded; 3 of their trials also show resets at closing.)

**(c) Decision.** The rule did what it is for and stays as it is (Amendment 15 (c)): infrastructure failures are not hidden by loosening it. The cause of the resets is not known, and a change made without evidence would be a guess, so **attempt 3 is Amendment 15 unchanged** (same settings, stop rules, checks of Amendment 16, evaluation and cap logic), started from scratch (the 11-step adapter is not used as a start: it would change what the run is). Tasks are served in index order, so attempt 3 reaches the same four tasks at about the same point and the resets may come back; the compaction rejections (about 4%, structural) use up part of the 20% allowance every time. Additions that do not change the run: the full `finding` text and the trial logs of every rollout without a verdict are copied out before the next run starts; connection events of the capture proxy are logged if that needs no change to it (the resets left no record on its side); and the run owner reports each stop event in the same step it is read.

**(d) Budget and what happens next.** The total before this amendment was about 113 plus the v1 launch and diagnosis (0.75): about 113.8. Attempt 2 used 2.83 GPU-hours of trainer and engine and the rerun 0.25: about 116.9. Attempt 3 is 6 to 9 and the evaluation about 7.7, so the total ends at about 130.6 to 133.6, inside the cap of 135 with little room. **If attempt 3 stops for any reason before its 24 steps, there is no attempt 4 on this authority** (about 1.4 GPU-hours remain under the cap, too little for another run): the lead reports, and the owner decides whether to raise the cap and what to change (for example fewer rollouts in flight, which no evidence supports yet).

**(e) Not claimed, and a bias.** That the resets are caused by load, that the compaction rows would have been good training data, or that any Qwen4 adapter is better than the base. Rejecting the compaction rollouts (those near the context limit) leaves the training data tilted toward shorter rollouts; this is part of what the run measures, not a defect that was fixed.

## Amendment 16, 2026-12-14 (the v1 check of Amendment 15 (d)2 was invalid; q4-r1 stopped on it and is relaunched with a corrected check)

**(a) What happened.** `q4-r1` was launched on 2026-12-14 and the trainer was stopped by the v1 check of Amendment 15 (d)2 before step 1: the mean absolute difference between adapter `v1` and the base on the 8 floor prompts was 0.851 against a limit of 0.181. No step was trained, no adapter was written. This is kept as a failed launch; the amendment's rule (stop, diagnose, no blind rerun) was followed.

**(b) Diagnosis (engine only, about 0.08 GPU-hours, nothing else changed).**
- The saved `v1` is the base: 500 tensors, B norm exactly 0.
- The check measures noise, not the adapter. The same base request sent twice gives a mean difference of 0.845; base against a zero adapter gives 0.843.
- On the 6,808-token prompt, the prompt log-probabilities of two identical requests are exactly equal for the first 2,048 positions and differ from position 2,049 on (mean 0.74 to 0.97, about 22% of tokens by more than 1 nat; low-probability tokens swing most). Base against a zero adapter is 0.0 exactly at 512, 1,024 and 2,048 tokens and 0.0098, 0.347, 0.461 and 0.628 at 2,100, 3,000, 4,096 and 6,808. Prefix caching is not the cause (salting the cache changed nothing). The pattern fits a non-deterministic top-k of the sparse attention beyond its 2,048-token budget; that is an inference, not shown on the engine side. This is one prompt; the finding is thin.
- On sampled tokens no adapter effect shows: for 300 tokens sampled at T=1 from the first floor prompt, the prefill log-probabilities of base and zero adapter differ by 0.087 to 0.089, and the decode log-probabilities differ from the prefill ones by 0.111 to 0.143 (above the floor F = 0.0905 and below 2F = 0.181). This is one prompt. S0's trainer-against-engine gap on sampled tokens (0.033 to 0.039) points the same way.
- So the engine's **prompt log-probabilities beyond 2,048 tokens are not reproducible between identical requests**. To our knowledge the training path does not use them (the policy gap is measured on sampled tokens), but this was not checked against everything the trainer requests. The 2,048-position budget of the sparse selection was already known (Amendment 14 (b)2 and `docs/RL_GUIDE.md`); Amendment 15 (d)2 did not apply it, which was a design error of that check, not a new finding about the engine. It also means the Qwen4 engine's sampled outputs are not reproducible even with a fixed seed, one more difference between the arms of Amendment 15 (e), which already ran at different times.

**(c) The check, replaced.** Amendment 15 (d)2 is replaced by two checks run once after `v1` is loaded; either failing stops the run before step 2 and is treated as a defect of the weight sync:
1. **Equivalence at short length:** the prompt log-probabilities of the base and `v1` on the first 2,000 tokens of each of the 8 floor prompts (the token count includes the chat template and special tokens): mean absolute difference at most 0.001 (expected 0.0). Before it is used, the same check is run base against base on the same truncated prompts; if that does not give at most 0.001, the check is not used and the lead decides. Exactness up to 2,048 positions was shown on one prompt only.
2. **Sampled tokens:** from floor prompts 0 to 3, sample 300 tokens from the base at T=1, top_p 1, top_k off, seed 0 (one sample per prompt), then score those same continuations by prefill under the base and under `v1`: mean over the 4 prompts and 300 tokens of the absolute difference between the two, at most 2F = 0.181 (the one-prompt value was 0.087 to 0.089, about the floor). The expected value is noise, so this check only catches a severe error.
Nothing else in Amendment 15 changes: the settings, stop rules and evaluation stand, and so does the budget figure apart from the addition below. The budget grows by the failed launch and the diagnosis: the engine ran from 01:35:52Z and the trainer from 01:37:13Z until both were stopped at 01:56:35Z (0.35 + 0.32 = 0.67 GPU-hours), the diagnosis engine 02:13Z to 02:17:50Z (0.08), together about 0.75 GPU-hours, which still leaves the total inside the cap of 135.

**(d) Not claimed.** That sparse attention is the cause of the non-reproducibility; that the sampled-token floor of 0.09 holds on long contexts other than those measured; that a run that passes these checks trains well.

## Amendment 15, 2026-12-14 (the first real Qwen4 training run, `q4-r1`; written before it runs)

Numbers marked "estimate" are planning figures, not measurements. Nothing in this amendment has been run on a GPU.

**(a) What the run is for.** S0 (Amendment 14) passed its gate on three steps: it showed that the Qwen4 trainer runs, not that training helps. `q4-r1` is the first run meant to produce an adapter that is evaluated. The question is whether GRPO on Qwen4 base moves it toward the compact behaviour the Qwen3.8 reference adapter had. Qwen4 base is 34.2% on stratum A, uses a median of 100 tool calls, and 48% of its trials use the whole 100-turn budget; the Qwen3.8 reference adapter solved 40.1% with a median of 14 tool calls. There is no Qwen4 reference adapter, so the LoRA starts from zero (`B = 0`, the first policy equals the base). The training limit of 64 model calls per rollout (the evaluation allows 100 turns) is the pressure toward fewer calls: a rollout that reaches it is still graded, on the state of the repository at that point, so one that spends its calls without finishing the fix scores 0. Whether that is enough is what the run tests. Qwen3.8's S3, a fresh LoRA trained for 19 steps, showed no measurable difference from its base, and the same empty result is possible here. Failure is a result and is kept.

**(b) Settings: S0's, with three changes.** Same engine image and flags, trainer image, model, LoRA (rank 32, alpha 64, the ten projection suffixes of Amendment 13 (c)), Pi as the only harness, task set (the frozen 38-task union `staged-band-qwen4`, index sha256 `78847c48…3067cc`), learning rate 1e-5, 8 generations per task, 8 rollouts in flight, 32,768 tokens of context, 64 model calls, 1,200 s agent timeout, 8,192 output tokens per call, `max_staleness` 1, reasoning off. Changes:
1. **Steps and group count:** 24 steps with gradient accumulation 4. S0's accumulation of 2 gave one group of 8 rollouts per step (two micro-batches per group), so 4 gives two groups, 16 rollouts, per step: about 384 rollouts in all, about 10 per task (and fewer trained on, since groups with equal rewards have no advantage and stale samples are dropped; S0 dropped 6). The step count is fixed; it is not extended on a good curve, and a stop rule ends it earlier. (Amendment 14 wrote "6 groups" for S0; S0 ran 3 groups of 8, one per step.)
2. **Wall limit 16,200 s (4.5 hours)** including about 15 minutes of weight load (S0 took 14 min 26 s); `stop_margin_s` 900. Estimate for the training itself: S0's steps 2 and 3 took 180 to 240 s each at one group per step, so about 400 s at two groups, about 2.7 hours for 24 steps.
3. **Checkpoints:** save at step 10 and at the end (`final/`), not every 2 steps.
No other value is tuned; the learning rate and the group size stay as in S0 and are not searched on this run.

**(c) Gate and stop rules.** The S0 gate with the floor measured for S0 (F = 0.0905: `sampling_logp_difference/mean` limit 2F = 0.181, trigger 1.5F = 0.136; `importance_sampling_ratio/max` at most 100) now acts as a stop rule: the run stops if the mean exceeds 2F in 2 steps in a row or the ratio max exceeds 100 in 2 steps in a row. The rules of Run 1 carry over: loss or gradient norm not finite; gradient norm above 50 for 3 steps; all groups with equal rewards for 3 steps; more than 20% of the last 50 rollouts without a verdict; more than 5% with `verifier_failed`; median agent wall time of the last 48 rollouts above 600 s; the wall limit. By reading the code, the stop-rule ledger already leaves rollouts with status `closed` (dispatched for a step that never runs) out of its windows (`_finish("closed", None)` records no verdict); S0's 8 such rows did not count toward the 20% rule. This is pinned by a unit test in the pre-launch change of (d)1, and analysis of `rollouts.jsonl` must leave those rows out too. On any stop the trainer saves the current weights as `final/` (the stop handler does this, as in S3c) and the result is described as it is; a stop before step 10 leaves no earlier checkpoint.

**(d) Before the run, and at its end.**
1. **Run-end handling.** S0's engine sat idle for about 58 hours because the run-end event was not acted on. The run script stops the engine and OpenEnv when the trainer exits, and a test pins that rollouts with status `closed` are not counted by the ledger (one small pull request with tests, merged before launch); the run owner reports the end within 15 minutes and releases the GPUs. The cleanup is opt-in (`STOP_SERVICES=1`, so the older flows that reuse one engine are unchanged); `q4-r1` is started with `STOP_SERVICES=1` and with `OPENENV_PID_FILE` set in the environment of the OpenEnv server, which writes its own process id to that file before it starts. One owner for the run; processes are stopped by process id or container name only.
2. **Logprob check, once.** After adapter `v1` is loaded (equal to the base), compare its log-probabilities with the base's on the eight prompts of the floor measurement: the mean absolute difference must be at most 2F = 0.181 (the floor itself, 0.0905, is what the engine differs from itself by). If it is higher, the run stops before step 2 and the weight sync is treated as a defect. This was not done in S0.
3. **Memory record.** The trainer logs `max_memory_allocated` at every step (S0 had only coarse GPU memory samples).
4. A dry read of the run script's environment, ports, the sandbox subnet and the engine arguments, as for S0; a one-rollout smoke through the training seam.

**(e) Evaluation (after the run, no tuning).** The final checkpoint (`final/`) on stratum A (141 tasks, 2 attempts) and stratum B (63 tasks, 1 attempt), with the settings and the task lists of `qwen4-base-final` (T=0.8, top_p 1.0, top_k 20, reasoning off, 131,072 context, Pi 1,800 s and 100 turns), served as a LoRA module on the same engine image. The step-10 checkpoint is not evaluated unless the run stopped before `final/` could be written. The dev set is not used and nothing is chosen from it.
- **Comparison base:** `qwen4-base-final` (reused, one run, not time-paired with the adapter run; this is stated in every table). A fresh base arm alongside the adapter (about 7.7 GPU-hours) is not planned; the owner may ask for it.
- **Primary:** final minus base on stratum A, paired by task, bootstrap 95% CI over tasks (10,000 resamples): lower bound above 0 reads "improvement shown"; otherwise "no improvement shown" with the interval. This is Run 1's criterion against the base, not Amendment 10's stricter test against an adapter (at least +5 pp with a CI excluding 0), because there is no Qwen4 adapter to beat; a gain below 5 pp is reported as small. Stratum B is reported with its interval; with 63 tasks it cannot show a regression below about 10 pp, so it is not a gate.
- **Differences between the arms** (confounds, stated in every table): the base arm ran on an engine without LoRA, the adapter arm needs it enabled; the two runs are not simultaneous; the base arm was partly resumed after a host outage.
- **Cost guard (reported):** median input tokens, wall time and tool calls per trial against base; the training aim is a fall, and a rise of more than 20% is called out.
- **Also reported:** the gap to the Qwen3.8 reference adapter (40.1% on A) as context, not as a criterion; training reward and solve rate by step; the share of rollouts that end on the 64-call limit by step.
- **Not claimed even on success:** transfer to other harnesses or benchmarks; that the approach beats the Qwen3.8 reference adapter unless the paired interval says so; that RL, not extra Pi-specific exposure, did it (no control run).

**(f) Budget.** Training at most 2 GPUs x 4.5 h = 9 GPU-hours (estimate about 6), logprob check 0.1, evaluation of the final on A and B about 7.7 (what the base arm used). Total about 14 to 17.

| Item | GPU-hours |
|---|---|
| Committed total of Amendment 13 (with the base evaluation at its 9 budget) | about 110 |
| Base evaluation, actual 7.7 instead of 9 | about -1.3 |
| Qwen4 screen (stage 1 retry and stage 2) | about 3 |
| S0 (trainer 0.47, engine 0.55, probes) | about 1.2 |
| **Spent and committed before this run** | **about 113** |
| This run: training 6 to 9, logprob check 0.1, evaluation about 7.7 | 14 to 17 |
| **Total** | **about 127 to 130** |

Idle engine time after S0 (about 58 hours on one GPU, about 90 minutes on another) is not counted in the total but is recorded here; the run-end handling of (d)1 is there to stop it happening again.

**The cap is raised to 135 GPU-hours** for this run and nothing else, on the same basis as Amendments 4, 10 and 12: the project owner's standing decisions, "不要因為那個時間卡到成果 就放寬就好 成果品質優先" (2026-12-03: don't let the time hold back the results, just relax it; result quality first) and "我當然同意 你只要朝目標 快速達到目的" (2026-12-04: of course I agree, just head for the goal and reach it quickly). The GPUs are local, so there is no external cost. The lead reports the new total to the owner when the run is launched; if the owner says stop, the run stops at its last checkpoint and the figures stay as recorded. A second run or a second evaluation arm needs a new amendment and a new decision on the cap.

**(g) If something fails.** One change at a time, no blind rerun. A gate or stop-rule stop: the lead reports and a new amendment decides. Out of memory: no change of `max_context` or completion length without an amendment. Infrastructure failure: the existing rule, one restart, then the lead decides. No mixed groups for 3 steps: stop and report; the selection is not changed in this run.

**(h) Not claimed.** That training helps on Qwen4, that the dense-attention approximation is adequate beyond S0's three steps, or that any Qwen4 adapter is better than the base until the evaluation of (e) says so.

## Amendment 14, 2026-12-11 (Qwen4 S0: the first training smoke on Qwen4-35B-A3B; written before it runs)

Numbers marked "estimate" are planning figures, not measurements. Nothing in this amendment has been run on a GPU.

**(a) What S0 is for.** Amendment 13 fixed the base model, the trainer changes (pull request #76) and the gate. S0 is the first time any of that runs together: a 3-step run with a fresh LoRA, one harness (Pi), 32,768 tokens of context. It decides whether the Qwen4 trainer works mechanically and whether the dense-attention approximation stays inside the gate; it does not produce an adapter to evaluate.

**(b) Gate (Amendment 13 (d), unchanged, with one step added before S0).**
1. `sampling_logp_difference/mean` at most 2F in every step, F = 0.07; an S0 mean above 1.5F is a decision trigger for the faithful sparse-attention option, not a failure; `importance_sampling_ratio/max` at most 100; finite loss; the adapter served; no stale policy adapter.
2. **Floor measurement first.** On four real prompts taken from the task screen below (about 8k, 16k, 24k and 30k tokens), with the engine only: score each prompt once by prefill and once by sampling (decode) at the trainer's sampling settings (T=1, top_p 1, top_k off), 1,000 sampled tokens each, and take the mean absolute log-probability difference over sampled tokens, averaged over the four prompts (F_measured). If it differs from 0.07 by more than 20%, the two limits become 2 x F_measured and 1.5 x F_measured (the multiples are not changed) and are recorded in the launch record before S0 starts. The sparse selection of the engine is not deterministic above 2,048 tokens, so a single prompt is not a floor (per-sequence range 0.04-0.10 in the earlier measurement).
3. The gate script will take its two limits from the plan (Qwen3.8: 0.02 and 10; Qwen4: the values above), so one script serves both; that change is a separate pull request and lands before S0.

**(c) Tasks: a small Qwen4 screen first.** The 38-task Pi band and the 50-task big band were selected with the Qwen3.8 reference adapter. Qwen4 base solved 41.7% of the 36 dev tasks (Qwen3.8 base 19.4%, the reference 36.1%), so many band tasks may now be solved in every attempt, and a GRPO group with equal rewards has zero advantage. S0 must see mixed groups to show that the LoRA receives gradients. Plan:
- Stage 1: the 38 band tasks, 3 attempts each with the base model through the training seam (64 calls, 1,200 s, 8,192 output tokens, T=1.0; the training values: Run 1's limits and S3c's `PI_MAX_OUTPUT_TOKENS=8192`), two engines, or one if two are not free. Estimate 1.0-2.0 GPU-hours (the dev run of 36 tasks, 1 attempt, took about 0.33).
- Band rule as before: 0 < solved < 3. S0 consumes 6 groups (3 steps of gradient accumulation 2, one group of 8 rollouts each), and some groups will have equal rewards, so **at least 16 tasks must pass**; then they are the S0 task set. Otherwise Stage 2: the 50 big-band tasks, same settings, about 1.3-2.6 GPU-hours more, and the union is used. If the union still has fewer than 16 tasks, S0 does not start: the lead reports and a new amendment decides.
- The selection is frozen with its hash before S0 starts and is the starting point for the training run that follows. No task of the dev set, strata A and B, or any evaluation set is used.
- Not done in S0: a screen of the rest of the training pool (more than 6 GPU-hours, decided in the training amendment).

**(d) Launch settings.** One GPU for the engine, one for the trainer (the same pair of devices throughout; nothing else runs on them).
- Engine: the pinned nightly image used for the Qwen4 evaluations (by digest), `--trust-remote-code`, the `qwen4` tool-call and reasoning parsers, reasoning off by default chat-template kwargs, `--max-model-len 32768`, `--enable-lora --max-lora-rank 32 --max-loras 4`, `--logprobs-mode processed_logprobs`, `--max-num-seqs 16`, AITER on, `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`. The run script refuses an engine that lacks `--logprobs-mode`, `--enable-lora`, `--max-lora-rank`, `--max-loras`, `--max-model-len` or `--trust-remote-code`; the launch script, not the run script, is responsible for the rest (parsers, `--max-num-seqs`, AITER, the image digest, the runtime-update variable).
- Trainer: the Qwen4 trainer image (transformers 5.27.0), `USE_HUB_KERNELS=NO`, the FP8 checkpoint dequantized to bf16 on load, LoRA rank 32 and alpha 64 on the ten projection suffixes of Amendment 13 (c), a fresh adapter (`B = 0`, so the first policy equals the base), no init adapter (Qwen4 has no reference adapter).
- Run settings: 3 steps, wall limit 5,400 s, 8 rollouts in flight (one group), gradient accumulation 2, 32,768 tokens of context, otherwise Run 1 (8 generations per task, learning rate 1e-5, 4,096 completion tokens per turn, 64 model calls per rollout, 1,200 s agent timeout, the same as the screen above). Reasoning is off in the trainer's chat template (`reasoning_effort: off`, equal to the engine's default; the two renderings were compared once by hand in the trainer image with the real Qwen4 tokenizer, and the test that repeats this runs only when the tokenizer path is set).
- Stop rules, Pi only: the no-verdict rule (20% of the last 50 rollouts), the verifier-failed rule (5% of the last 50), the duration stop (median agent wall time of the last 48 rollouts above half the agent timeout), and the wall limit. S0 has at most about 48 rollouts (6 groups of 8), so the 50-rollout window never fills and the 48-rollout window at best just fills; the wall limit may then be the only stop that can act, and the stability gate of (b) is read after every step. OpenCode does not take part; the joint rules are not used.
- One operator for the run; processes are stopped by process id only; the host-load rules of the earlier screens apply (log-only guard, with a stop only after a long, severe overload).

**(e) What S0 verifies** (each with its pass condition; none of these has run on a GPU):
1. The trainer builds without the layer-type refusal (Qwen4's full-attention layers are named `indexed_attention` by transformers; the script rewrites the config while TRL checks it and restores it).
2. FP8-to-bf16 dequantization at load: all parameters bf16 except the n-gram table (which stays FP8), about 92 GB.
3. The Triton tree convolution with dilation: the GPU test of the pull request runs first (about a minute, a few MB), then the first optimiser step.
4. Peak memory at 32,768 tokens below 230 GB (estimate 120-150 GB).
5. LoRA under gradient checkpointing: finite gradient norm above zero at step 1 (only B has a gradient while B = 0), A also non-zero from step 2, B grows from step 1 to 2.
6. Weight sync: `trl-policy-v1` (equal to the base: same log-probabilities within the floor), then v2 and v3, each loaded by the engine and listed; v2 differs from v1. This also settles whether the engine accepts the dotted `target_modules` that PEFT writes (the earlier probes used bare names).
7. The PLE counter appears in the log, greater than zero and equal to what the segment boundaries imply (at most 2 tokens of a segment start take their n-gram ids from the neighbouring segment).
8. The gate of (b). 9. Step time, rollout wall time, no-verdict rate (for the training plan).

**(f) If something fails.** One change at a time, no blind rerun; the run owner reports and stops.
- Engine refuses dotted `target_modules`: write bare names into the saved adapter config (same weights) and rerun S0, no new screen.
- Tree-convolution kernel fails or is wrong on this hardware: the torch reference path of the tests becomes a slow fallback (small pull request); S0 then runs as many steps as fit.
- Out of memory at 32,768 tokens: find which of logits or MoE temporaries; any lower `max_context` or completion length needs an amendment; the plan value is not changed silently.
- Gate between 1.5F and 2F: recorded, read as the trigger of Amendment 13 (d), discussed before any further run. Above 2F: treated as a defect first (sync, dilation, layer types), the faithful sparse option is not evaluated before the defects are excluded. Ratio above 100: reported, not relaxed without an amendment.
- No mixed groups: a task-selection problem, not a trainer problem; S0 stops at its 3 steps, the lead reports, and a new amendment decides the selection (the step count is not extended).
- Infrastructure failure: the existing rule, one restart, then the lead decides.

**(g) Budget.** Estimates: screen Stage 1 1.0-2.0 (Stage 2, if needed, 1.3-2.6), floor measurement 0.1-0.3, S0 itself at most 3 (two GPUs, 1.5 hours wall limit). Total 4.1-5.3 without Stage 2, up to about 8 with it. Amendment 13 puts the committed total at about 110 of 120; S0 stays inside the cap. A second S0 is decided separately. The run records its own GPU time.

**(h) Not claimed.** That training works on Qwen4, that the dense approximation is adequate (S0's gate and the floor decide), or that any Qwen4 adapter exists or is better than the base.

## Amendment 13, 2026-12-11 (the base model changes to Qwen4-35B-A3B; written before any Qwen4 training)

**(a) Decision and what it cancels.** The project owner decided on 2026-12-11 to use Qwen4-35B-A3B (Apache-2.0; FP8 weights served as the local checkpoint) as the base model, in their words:
"不用比 4 vs 3.8 吧 我就是要用4" (no need to compare 4 against 3.8; I want to use 4). Qwen3.8 is no longer the model to improve; its results stay as the record of what the pipeline did there.
Adapters trained on Qwen3.8-27B do not load on Qwen4; the task sets, strata, dev set, harness settings, analysis code and stop rules carry over.
Cancelled before they ran: **S3d** (about 12 GPU-hours; it was written for Qwen3.8) and the **OpenCode dev check** of joint-g1 (about 1 GPU-hour, with the build of its images).
The joint-g1 run ended on its own duration stop at step 10 (4.9 of 8 GPU-hours); its Pi dev evaluation, run at the same time as a fresh reference arm, found no difference (14/36 each, paired difference 0.0 pp, CI [-13.9, +13.9]); the reference scored 13/36 in the earlier dev curve and 14/36 in that run, two independent single samples.

**(b) Qwen4 base, before any training.** The training gain on Qwen4 can only be read against its own base, so the base is measured first, with the settings of the final Qwen3.8 evaluation:
- **Dev (done, `qwen4-base-dev`):** the 36 frozen dev tasks, one attempt, the dev screener settings (T=1.0, top_p 1.0, top_k off), reasoning off on the engine, 65,536 context, no adapter. Result: **15/36 (41.7%, Wilson 95% [27.1, 57.8])**; no infrastructure error, no tool-call markup left in assistant text (0 of 1,733 model calls; a call the parser dropped silently is not measured); median input tokens 753,776 and median 59 tool calls per trial, 14 of 36 trials reached the 64-call limit. On the same 36 tasks Qwen3.8 base had 7/36, the reference 13/36 and joint-g1 14/36; these are different models at different times, not a paired comparison, and 36 tasks do not separate Qwen4 from the reference.
- **Stratum A and B (`qwen4-base-final`, running):** stratum A (141 tasks x 2) and B (63 tasks x 1), the same task lists and the settings of the Qwen3.8 final evaluation (T=0.8, top_p 1.0, top_k 20, reasoning off on the engine, 131,072 context, Pi 1,800 s and 100 turns). One run, no tuning, failures kept. The first attempt stopped on the infrastructure rule (11 infrastructure errors in 100 consecutive trials, with the host saturated by other work: the container runtime timed out creating containers); it is kept, and the unfinished trials are rerun with the earlier merge rule (a graded row is never replaced). Budget about 9 GPU-hours (about 2.6 spent when it first stopped).
- The tool-call parser and reasoning parser are Qwen4's own; the serving image is a pinned nightly because vLLM 0.35.0 does not recognise the `qwen4_moe` configuration.

**(c) Trainer changes (pull request #76).** Existing pipeline cannot train Qwen4: the trainer image's transformers did not know `qwen4_moe`, the tree-packed attention path treated Qwen4's sparse attention as dense, and the short convolution of the n-gram embedding lost its dilation in tree mode. The change adds a trainer image with a newer transformers, a patch for these two points, LoRA targets for the full-attention, linear-attention and shared-expert projections (not the routed experts, router or indexer), an FP8-to-BF16 dequantize at load, and a model switch whose default keeps the Qwen3.8 behaviour unchanged. The approximation is dense attention at training time against sparse attention at inference time.

**(d) The S0 gate for Qwen4 replaces the Qwen3.8 numbers.** Measured on one model with three prompts per length: the engine's own prefill differs from its decode by 0.063 (8k) and 0.069 (32k) in mean absolute log-probability, so the Qwen3.8 limit of 0.02 cannot be met by any trainer. With the floor F = 0.07:
1. `sampling_logp_difference/mean` at most **2F = 0.14** in every step (it catches a broken run; it does not certify the approximation).
2. A decision trigger, not a gate: an S0 mean above **1.5F = 0.105**, read against a floor measured on S0's own length mix, re-opens the faithful sparse attention option (training with the exact sparse selection of the engine, instead of the dense approximation; it needs a separate implementation and its own amendment). Dense attention measured 0.076 at 8k and 0.105 at 32k (1.2 and 1.5 times the floor).
3. `importance_sampling_ratio/max` at most **100** instead of 10, provisionally (even the engine's prefill reaches a single-token ratio of about 5 on 3,000 tokens); a recalibration after S0's step 1 needs its own amendment before the next run.
4. The floor is measured on S0's real prompts before S0, and if it differs from 0.07 by more than 20%, items 1 and 2 are rescaled with the same multiples (2 and 1.5), recorded in the amendment that launches S0. Finite loss, the adapter served and no stale policy adapter are unchanged.
The multiples are judgement, anchored on the Qwen3.8 precedent; the study used base weights and code text, not agent traces.

**(e) Budget.** Planned total of Amendment 12: about 116.1 GPU-hours. After the cancellation of S3d (12) and the actual use of joint S0 (about 0.7 of 1.5), joint-g1 (4.9 of 8) and its dev evaluation (about 1.3 of 2; the OpenCode dev check is already left out of this figure), the committed total is about 99.5. The Qwen4 work so far adds about 1 (serving and parity probes), 0.7 (dev) and up to 9 (stratum A and B), about 110 in all. **The cap stays at 120.** A Qwen4 training run is decided in its own amendment before it is launched, with its S0, budget and stop rules; if it would take the total above 120, that is decided then, on the basis of the owner's standing decisions quoted in Amendment 12.

**(f) What this amendment does not claim.** That Qwen4 is better than Qwen3.8 (not measured on paired data), that dense training attention is good enough (S0 decides), or that any Qwen4 adapter exists.

## Amendment 12, 2026-12-08 (before joint S0, joint-g1 and S3d; written after the OpenCode band screen)

**(a) Budget: the cap is raised again.** Amendment 11 projected about 65.4 of the 70 GPU-hours. Since then, or decided now:

| Item | GPU-hours | Status |
|---|---|---|
| Amendment 11's projection (spent before S3c, S3c, dev curve, stratum A/B) | about 65.4 | projection |
| Stratum A, the part lost to the host outage (2026-12-04, 08:41-09:54Z on two GPUs) | about 2.4 | spent |
| Stratum A rerun after the outage (2026-12-08), including the resumed base and S3c arms | about 15 | in progress |
| RFT (`rft1`) | 1.8 | spent |
| Big band screen | about 3 | partly spent |
| OpenCode evaluation, base and reference on 48 stratum A tasks, one co-located engine | about 3.2 | spent (2026-12-08) |
| OpenCode band screen, one co-located engine | about 1.8 | spent (2026-12-08) |
| Joint S0 | about 1.5 | planned |
| Joint-g1 | about 8 | planned |
| Joint-g1's evaluation (Pi dev set and OpenCode dev check) | about 2 | planned |
| S3d | about 12 | planned |
| **Total** | **about 116.1** | |

**The cap for S0-S4 plus S3c, S3d and the joint runs is raised to 120 GPU-hours**; no item is cut. Basis: the project owner's standing decisions, in their words:
"不要因為那個時間卡到成果 就放寬就好 成果品質優先" (2026-12-03: don't let the time hold back the results, just relax it; result quality first) and
"我當然同意 你只要朝目標 快速達到目的" (2026-12-04: of course I agree, just head for the goal and reach it quickly). The GPUs are local, so there is no external cost.
Each run records its own GPU time; a run that would take the total above 120 is decided before it is launched.

**(b) The joint run (Pi and OpenCode v2 in one GRPO run).** One LoRA, groups per (task, harness), as in `docs/RL_GUIDE.md` ("Joint runs").
- **Tasks.** Pi: the reference band of Amendment 10, 38 tasks (`staged-band-ref`). OpenCode: **18 tasks**, the OpenCode band, from a screen of the reference adapter with OpenCode 2.2.7
  through the training seam (purpose `train`: file watcher, session title and compaction off; 64 calls, 1,800 s, `PI_MAX_OUTPUT_TOKENS=8192`, temperature 1.0) on the 43 tasks of the
  reference band that pass the OpenCode image gates plus 7 earlier OpenCode check tasks, 3 attempts each, same band rule (0 < solved < 3).
  Screen: 75 of 129 rollouts solved (58%); per task 10 never, 6 once, 12 twice, 15 every time; median agent wall 234 s; no infrastructure error.
  Selections: `ocband-train-band-ref-swegym` 6 (`sha256:9faf7373...`), `ocband-train-band-ref-swesmith` 5 (`sha256:295a7b0e...`), `ocband-train-band-ref-ext-swegym` 5 (`sha256:49755ee0...`),
  `ocband-train-oc2only-swegym` 1 (`sha256:2159fcae...`), `ocband-train-oc2only-swesmith` 1 (`sha256:78c25967...`); staged in `staged-oc-band` from the screened task directories (the same images).
  Both bands are below the floor of 48, as before; they are used as they are.
- **Shares** `HARNESS_SHARES="pi=38 opencode-v2=18"`, proportional to the band sizes, so no task of either band is dropped.
- **Start** from the reference Pi adapter (`INIT_ADAPTER`, as S3c). Per-harness limits: Pi as Run1 (1,200 s, 64 calls); OpenCode 1,800 s and 64 calls (`joint_s0.sh`'s defaults).
- **Joint S0** (run ID `joint-s0`, `joint_s0.sh`: 3 steps, 3 h wall limit). **Gates:** `s0_gate.py` as before (finite loss, `sampling_logp_difference/mean` at most 0.02,
  `importance_sampling_ratio/max` at most 10, the policy adapter served); per harness from `harness_steps.jsonl` and `rollouts.jsonl`: no OpenCode rollout without model calls,
  `no_verify` under 20% per harness, no `call_limit` or `agent_timeout` majority for OpenCode, and the median agent wall of each harness under half its own timeout. The token share against the sample share
  per harness is read out, not gated. A failure means no joint-g1, reported as it is.
- **Joint-g1** (run ID `joint-g1`), only after S0 passes: `S0_PLAN` = joint S0's plan, the same init adapter, `MAX_CONCURRENT_ROLLOUTS` = S0's decision, GA 6, **wall limit 4 h** (8 GPU-hours on two GPUs), `max_steps` 40.
  **Stop conditions:** those of S3c (Amendment 10), per harness where they are per harness: the no-verdict (20%) and verifier-failed (5%) windows over the last 50 rollouts of a harness,
  and the duration stop on the median agent `wall_s` of a harness's last 24 rollouts against half of its own timeout (600 s Pi, 900 s OpenCode); plus the stability stops and the wall limit.
- **Evaluation.** The Pi dev set of Amendment 10 (36 tasks, screener, the dev settings) with base, reference and joint-g1's `final/`; and an **OpenCode dev check**: the same 36 tasks through the
  screener with OpenCode (purpose `eval`), reference and joint-g1, once their OpenCode images pass the image gates. The claim this can support is small: whether joint training keeps
  the Pi dev rate and moves the OpenCode dev rate, on 36 single attempts per arm. Stratum A is not run for joint-g1 under this amendment.
- **Known gap.** In the OpenCode screen, 3 of 129 rollouts had more than one conversation root although title and compaction were off; the trainer refuses such captures (2.3%). Not a gate; counted in S0.

**(c) S3d, briefly (pending).** GRPO from the reference adapter on the big band (size TBD; the screen is not finished), with **`max_staleness` 2** and `PI_MAX_OUTPUT_TOKENS=8192`.
Why: S3c's token ledger puts 19.9% of the generated tokens in stale drops and 14.4% in groups with zero reward spread; only 37.1% were trained on. The design note on S3c's data
recommends `max_staleness` 2 first (the engine already has the `--max-loras` it needs); dropping or keeping a group whole (or recomputing advantages over the kept part) only if tail drops still appear;
a turn cap above 8192 or a prompt-side change only after the evaluation says what fails. A larger band addresses the zero-spread share.
Stop conditions as in Amendment 10, except the **duration stop: the median agent `wall_s` over the last 48 rollouts** (6 groups) against half the timeout, not 24: the 24-rollout window stopped S3c
at step 15 on its task mix (611 s). Budget about 12 GPU-hours (6 h on two GPUs). Its gate (S0d) and evaluation are written before it runs.

**(d) Infrastructure note.** On 2026-12-08 some evaluation trials (3 of 96 in the OpenCode evaluation, and aborted arms elsewhere) failed at start with
`network_mode='allowlist' is not supported`: Harbor 0.27.0's egress kernel probe (`docker.py:_egress_control_kernel_support`) runs a probe container with a 30 s timeout and reports no support when it times out under host load.
The timeout was raised to 300 s in the tool environment's Harbor install (a local patch, not in this repository). Those trials are infrastructure errors, not results.

## Amendment 11, 2026-12-04 (S3c: attempt 1 stopped on the no-verdict rule; the cause, and attempt 3)

**Chronology.**
- **Attempt 1** (02:40-03:13Z, code `6c73d0f`, GA 6, 16 in flight, 6 h limit, band of 38 tasks) stopped itself after 2 optimiser steps on the infrastructure rule: 11 of the last 50 rollouts had no verdict. Directory kept: `out/s3c-attempt1-infra-stop-turn-mismatch`.
  Training itself was healthy: step 1 / step 2: 50 and 26 samples from 6 and 4 groups, `sampling_logp_difference/mean` 0.0132 / 0.0115, `importance_sampling_ratio/max` 2.15 / 2.89, grad norm 0.069 / 0.096; 42 of 90 graded rollouts solved.
- **The cause was not infrastructure.** 12 of 118 rollouts were `no_verify` (8 ended on their own with exit code 1, 4 on the 1,200 s agent timeout). Every one carries the fatal finding `turn_mismatch: per-call completion tokens disagree`, and 11 of the 12 include a call cut at **4096 tokens**: Pi's default `maxTokens` for a custom provider (the `models.json` that OpenEnv's `InterceptPi` writes sets none) and the OpenEnv capture server's default cap,
  which clamps each request to the smaller of the session's and the server's limit. A truncated turn makes Pi retry; Pi's trace and the intercepted calls then differ, the capture is refused, and the rollout is neither verified nor trained on.
- **Attempt 2** (03:29-04:22Z, code `92cbafd`) tried `MAX_COMPLETION_LENGTH=8192`, the trainer's own limit. It was **inert** for a Pi rollout: every request the engine saw still had `max_tokens=4096`, and 19 of 132 rollouts were again `no_verify`. The rule's own record, `STOP_INFRA`, says "11 of the last 50 rollouts had no verdict": it fired while the run was being stopped by hand (no `STOPPED` file was written). Directory kept: `out/s3c-attempt2-no-verify-12pct`. That override is not in the code.
- **Attempt 3** (04:26:55Z, code `6392757`, main with PR #62) sets one knob, `PI_MAX_OUTPUT_TOKENS=8192`, which sets the OpenEnv server's `--max-output-tokens` and Pi's `maxTokens` in the sandbox's `models.json`, so both caps agree. Verified at the start: the server log line `pi: maxTokens 8192 in the sandbox's models.json`, and the engine's request log, whose first requests carried `max_tokens=8192` (the server's own `--max-output-tokens` argument was not read with `ps`).
  `plan.json` of attempt 3 still records `max_completion_length` 4096 and no `PI_MAX_OUTPUT_TOKENS`: the 8192 is shown only by the server log line and the engine's request log. **Follow-up:** the trainer records the server's cap in `plan.json`.
  Everything else is the plan of Amendment 10 (init adapter, GA 6, 16 in flight, 6 h limit, band of 38, the no-verdict rule unchanged). Result: 15 of 440 rollouts `no_verify` (3.6%). It stopped itself at 07:25Z on the duration stop after 15 steps (3 of the 6 h): the median agent `wall_s` of its last 24 rollouts was 611 s, above 600 s; `final/` is the primary arm, labelled "stopped at step 15" (as `checkpoint-15`).

**Settings for S3c's evaluations (decided by the lead, 2026-12-04).** The per-turn output limit differs between paths, so each evaluation says which it uses:
- **Training (attempt 3) and the dev runs** (screener, OpenEnv path): Pi `maxTokens` **8192** (`PI_MAX_OUTPUT_TOKENS=8192`), for every arm. The dev gate is a relative comparison inside one run under one setting.
- **Stratum A and B (`agentlab eval`):** the harness default, which is **16384** per turn (reported from joint-impl's trial of the `agentlab eval` path with the runner's Harbor 0.27.0; 16384 is not a constant in Harbor's `pi.py`, so it is Pi's own default, to be confirmed from the stratum A run's request log), for every arm, exactly as the earlier final evaluation ran. It stays comparable with those numbers, and S3c's stratum A numbers are never compared with dev numbers.
- The earlier note that the final evaluation's Pi also ran at 4096 was wrong: the 4096 exists only on the OpenEnv path.

**Beyond the pre-registered restart.** Amendment 10 allowed one infrastructure restart. The 2 further attempts are the lead's decision under the project owner's standing directions (result quality ahead of the budget, GPU use and merges within scope authorised), recorded here, not re-derived.
**Cost, honestly (G0 not counted):** spent before S3c's preparation 27.3 GPU-hours; the preparation (gate, screen) about 8.9; S3c attempt 1 about 1.5, attempt 2 about 1.9, attempt 3 about 6.2 (04:21-07:30Z on two GPUs; the plan allowed 12) = **about 45.8**. Still to come: the dev curve about 7 and the stratum A/B evaluation about 12.6 = **about 65.4 against the cap of 70, a headroom of about 4.6 GPU-hours** (Amendment 10's headroom of about 2.2, computed before S3c ran with the planned 12 GPU-hours of training, is superseded by this total, which uses S3c's actual 9.6).
If the dev gate says go, the evaluation runs as planned; a further S3c attempt would exceed the headroom and is the project owner's decision before it is launched.

## Amendment 10, 2026-12-03 (after the final evaluation, before S3c)

**What the final evaluation found** (the final run on SWE-Gym stratum A, 141 tasks x 2 attempts, pair A with 4 arms (base, reference, S3, and S3b as a descriptive extra), plus stratum B with 3):
- **H1 holds:** the reference Pi adapter against base on SWE-Gym +8.5 pp, 95% CI [+2.1, +14.9], p = 0.015, at about a fifth of the tool calls
  (median 16 against 79).
- **S3 and S3b show no measurable change in solve rate or median behaviour:** S3 against base -3.9 pp, CI [-9.6, +1.8] (a regression of up to about 10 points is not excluded, nor is a small gain); S3b -2.8 pp. Both behave like base (about 80 tool calls
  a trial). Nineteen steps (S3) and five (S3b) of a fresh LoRA at learning rate 1e-5 are what was run.

**S3c, a third training run.** Same GRPO, but it **starts from the reference Pi adapter** instead of from a fresh LoRA, and it is judged against that adapter.
- **Hypothesis.** S3c solves more of SWE-Gym stratum A than the reference adapter. **Primary:** S3c minus reference on A, paired by task,
  paired bootstrap (10,000 resamples, seed 0). **Success threshold (pre-registered):** the difference is at least +5 pp and the 95% CI excludes 0
  (lower bound above 0). **Cost guard:** the median input tokens per trial and the median trial wall time are each at most +20% of the reference's. **Reading:** a result that meets the threshold and the guard is "useful"; one that meets the threshold but fails the guard is reported as "solve gain at higher cost", not as useful; one that misses the threshold is "not shown". **Guardrail:** stratum B (63 tasks, 1 attempt): S3c minus
  reference with a CI entirely below -0.05 is a regression. S3c against base is reported too. **Baseline = the reference adapter.** Not primary: tool calls, tokens, latency.
- **The start.** `INIT_ADAPTER` (`run_grpo_swe.sh`; `grpo_swe.py`) copies the reference adapter's tensors (`harness-hub/Qwen3.8-27B-pi-adapted`,
  revision `41396a9f14d9c1a1bf5bee4fb89e9dddadaeae7e`, rank 32, alpha 64, the seven projections) into the trainer's trainable LoRA before step 1.
  Its settings are checked against the plan (they are equal: rank, alpha, targets, no dropout, no DoRA, no rank pattern); every tensor is compared after the copy and a
  missing, extra or different one stops the run before step 1. TRL's cold sync at the start publishes these weights as `trl-policy-v1`, so the engine serves what the trainer holds at step 0.
  plan.json records the path and the sha1 of the weights.
- **Gate before any long run (S0 again, as a smoke).** `SMOKE=1 MAX_STEPS=3` from the init adapter on the first 8 pool tasks (**deviation:** the first attempt did that on the bokeh tasks and gave no optimiser step in 85 minutes, so the gate was run on the first 8 SWE-Gym tasks of the reference band instead), then `s0_gate.py`:
  the trainer-vs-vLLM `sampling_logp_difference/mean` at most 0.02 and `importance_sampling_ratio/max` at most 10 on every step, a finite loss, the adapter served. The readout also gives the **median `n_turns` of the step-1 rollouts** (`s0_gate.py`, from `rollouts.jsonl`), expected near the reference's 16, not base's 80: a value of 40 or more (towards base's 80) is printed as a warning, not a gate number, and is read before S3c: it suggests the engine did not serve the init adapter's behaviour. This run is S0c
  and its `plan.json` is the S0 plan that S3c binds to. A failure means no S3c (reported as it is), not a relaxed gate.
  **Result (2026-12-04): passed on 2 optimiser steps** (the run was stopped after step 2 because the next group of a hung rollout was 20 minutes away; S0c's 8 tasks are the first 8 SWE-Gym tasks of the reference band; the median `n_turns` of its 46 rollouts was 15, as the reference's 16, not base's 80).
  The 512 adapter tensors were compared after the copy (the trainer log line `init adapter /init-adapter loaded: 512 tensors, all trainable`, `${AGENTLAB_EXPERIMENTS_DIR}/rl/grpo-swe/logs/s0c-train.log`); step 1 / step 2: loss 0.131 / -0.573 (finite), `sampling_logp_difference/mean` **0.0107 / 0.0136** (gate 0.02),
  `importance_sampling_ratio/max` **2.05 / 1.69** (gate 10), grad norm 0.22 / 0.23, 7 and 1 samples, `trl-policy-v3` served and answered. An earlier attempt on the S0 bokeh tasks gave no optimiser step in 85 minutes
  (reference-solved groups are all 0 or all 1 and train nothing), so it was stopped and the gate was repeated on band tasks.
  **The weights changed:** the L2 norm of (S0c's final adapter minus the init), computed in a CPU container (`${AGENTLAB_EXPERIMENTS_DIR}/rl/grpo-swe/analysis/s0c-weight-delta.txt`, script `weight_delta.py`), is about 5.8-6.0% of the init's on the B matrices and 0.2-0.34% on the A matrices (total 0.193, all finite).
- **Band, with the reference policy.** The S2 band (39 tasks) was built from the base policy's outcomes, and the reference solves about 41% of SWE-Gym, so it is the wrong difficulty.
  The cheapest valid screen is the **same screen with the reference policy** (`screen_swe.py` with `SCREEN_MODEL=pi-adapted`, an engine on each GPU with the module loaded (**deviation:** it ran on train-mode engines, 65,536 context and temperature 1.0 as S3c trains, with `pi-adapted` loaded at runtime, not on eval-mode engines), 3 attempts, 16 in flight per
  engine, 64 model calls, the same band rule: solved at least once and not every time in at least 3 graded attempts):
  - **Tasks:** the 127 pool tasks of S2 (80 SWE-Gym, 47 SWE-smith with a problem statement) plus the 51 SWE-Gym extension tasks that passed the vendored-copy and leak checks
    (of the 54 checked before a guard stopped that check; staged by `extend_pool.py stage`). The SWE-smith extension is not checked and is left out. The leak gate is unchanged: no eval task, no vendored copy of a fix.
  - **Result (2026-12-03 23:38Z to 2026-12-04 01:35Z):** 534 rollouts (381 pool, 153 extension), served by the engines in train mode (65,536 context, temperature 1.0), `pi-adapted` loaded at runtime (sha1 of the weights `322ca5a5...`).
    The pool: 129 of 381 solved (33.9%; base in S2 was 20.8% on SWE-Gym and 52.1% on SWE-smith, 39.9% and 26.1% by engine); 29 tasks solved every time, 70 never, **28 in the band**.
    **The band is 38 tasks:** SWE-Gym pool 18 (`sha256:420aca36...`), SWE-smith pool 10 (`sha256:befc2cd5...`), SWE-Gym extension 10 (`sha256:b77fbb1b...`). It is staged in `staged-band-ref`.
  - **Cost, measured:** 2.0 h of wall time on two GPUs (about 4 GPU-hours, not 1.5): the screen ran slower than estimated, and the cause was not measured (the engines' queue was empty; overhead outside the agent is 1-6 s a rollout in S0c's `rollouts.jsonl`).
  - **Floor and reading:** the band should have at least 48 tasks. It has 38, below the floor as in Amendment 7 (39 tasks, which S3 and S3b used). S3c runs on what the screen gives, the count is reported, and it is not extended again.
- **Throughput settings.** `gradient_accumulation_steps` 6, `max_concurrent_rollouts` 16 (two groups in flight; **S3c runs at 16.** The lead approved 24 for the engine-idle reasons of perf-impl's tables, but the message crossed with the launch and S3c was not restarted for it, since a restart costs more than it gains), the other values of S3 (learning rate 1e-5, reward, 8 rollouts a group, 64 calls). **The wall limit is 6 h for S3c** (12 GPU-hours on 2 GPUs; S3's was 2 h), and `stop_margin_s` is unchanged. `run_grpo_swe.sh` accepts `LIMIT` up to 21600 without `SMOKE=1` only when the S3c binding holds (`INIT_ADAPTER` set and its sha1 equal to the S0c plan's); otherwise the limit stays at the plan's.
  S3b showed two groups in flight is reached with GA 6 (peak 16). **GA is at least 6.** The GPU-time tables (`${AGENTLAB_EXPERIMENTS_DIR}/rl/grpo-swe/analysis/s3-gpu-time.md`) show why:
  the S3 trainer was busy 9% of the time with 33% of samples dropped as stale, and S3b's 4%; the trainer waits for rollouts, so a larger GA costs little.
- **Stop conditions: those of S3, with one change to the duration stop, in force from S0c on.** The run stops when the median agent `wall_s` (from `rollouts.jsonl`) over the last 24 rollouts (3 groups of 8, about 3 steps) is above 0.5 x the agent
  timeout (600 s); TRL's `rollout/duration_s` is no longer used. **Why:** the S3b stop at 614 s was read as about 350 s of overhead outside the agent. The follow-up found that the gauge was a mean over log
  windows that held only stragglers (the rollouts that finished in those windows were the slow ones), and that the real overhead is 5-7 s a rollout (perf-impl's analysis, `${AGENTLAB_EXPERIMENTS_DIR}/perf/rollout-overhead/`: for group 0 of S3b, the time from dispatch to result was `wall_s` plus 5-7 s); S3b's stop was therefore probably false, and S3b's data stand as reported.
  The overhead (`overhead_s` plus `close_s` in `rollouts.jsonl`) is logged for every rollout and is not a stop. If the agent-time rule trips, S3c stops and is reported, and the rule is not changed again.
  The other stop conditions (non-finite loss, `grad_norm`, importance ratio, groups all equal, wall limit) are those of S3.
- **Which adapter is evaluated.** Always S3c's `final/`, by the reason the run stopped (`stop_reason` and the ledger):
  - **The signal is used up or the time is:** the wall limit, the agent-time duration stop, or `frac_zero_std_groups` at 1.0 for 3 steps (every group had the same rewards). `final/` is evaluated as the primary arm, labelled with the step at which the run stopped.
  - **Stability:** the importance ratio above 20 for 2 steps, `grad_norm` above 50 for 3 steps, or a non-finite loss or `grad_norm`. No primary evaluation; the last checkpoint before the violation is descriptive only.
  - **Infrastructure (`STOP_INFRA`, the no-verdict or verifier-failed windows):** the run is not evaluated and is kept as a failed attempt. One restart is allowed, within the headroom of the budget below (about 2.2 GPU-hours, below): its `LIMIT` is at most about 4,000 s (2.2 GPU-hours on 2 GPUs is 3,960 s); anything beyond that is the project owner's call.
  - There is no minimum step count. The planned `max_steps` is 40 (the plan's ceiling); the wall limit, 6 h for S3c (below), normally ends the run first.
- **Dev set and order of evaluation.** **Frozen, 2026-12-04: 36 SWE-Gym tasks, selection hash `sha256:f576c3fafa6d33d0b4de39c84850541f0ebca885e9de40d74a22684349d8b937`.**
  - **Draw:** `selection.sample` (kind `pool`) on the train half of the repository split (split file `sha256:a649c603d9609557a138f3653eb783390a62c0f81a11ed5b6802ea268cf5cd4d`), seed 20261202 (the pool's), 6 tasks per repository in hash order, tasks with unrecorded test ids left out as for the pool: 45 tasks of 8 repositories.
    Excluded before the draw: the training pool, every task drawn for its extension (80, whether or not it passed), and strata A and B. Stratum A is of the validation half (another repository) and B of SWE-smith-py, so there is no overlap; the draw asserts it.
  - **Checks, as for the pool:** the vendored-copy and fixed-lines check (no task flagged) and the leak check in the task's image (7 of 45 failed: one dvc task and six pydantic tasks, each with git directories outside the repository, such as a pre-commit cache). Then the oracle and nop check through the OpenEnv path with separate verifiers (logs: `${AGENTLAB_EXPERIMENTS_DIR}/rl/grpo-swe/selections-v3/dev/oracle/nop.log`, `oracle.log` and `oracle-rerun.log`): nop 38 of 38 score 0; gold 36 of 38 score 1, and two (`pandas-dev__pandas-52251`, `python__mypy-12417`) score 0 again on a rerun. Failed tasks are skipped, never replaced by hand.
  - **The list:** 36 tasks of 7 repositories (conan 6, hydra 6, moto 6, dvc 5, pandas 5, mypy 5, bokeh 3; no pydantic). It has no reference screen, so the dev run includes a reference arm.
  - **Not `agentlab eval`, and not its settings:** the dev set is of the train half, which `agentlab eval` refuses, so the dev run goes through the screener (`screen_swe.py`, purpose `eval`), as the S2 screens did, with **training-like sampling for every arm**:
    temperature 1.0 with full-vocabulary sampling, 64 calls, a 1,200 s agent timeout, and **Pi `maxTokens` 8192** (the server's `--max-output-tokens` and Pi's `models.json`, one knob `PI_MAX_OUTPUT_TOKENS=8192`, as S3c attempt 3 trains; `run_dev.sh` sets it explicitly).
    These are not the stratum A evaluation's settings (temperature 0.8, 1,800 s). The dev gate is a relative comparison inside one dev run under one setting, so this is acceptable; absolute dev rates are not comparable with stratum A.
  - **Engines:** every arm runs on **both** engines. The tasks are split in two fixed halves (hash order of `20261202:<task id>`, the first 18 are half A, the other 18 half B), engine 0 runs half A and engine 1 half B for every arm, so no comparison between arms is confounded by the engine.
  1. **Dev run:** one paired run of base, the reference, and the S3c checkpoints (three intermediate and `final/`), 1 attempt each, on the dev set only. **Checkpoint rule (pre-registered):** of the K saved intermediate checkpoints (`final/` excluded) in step order, the three evaluated are those at indices ceil(K/4), ceil(K/2) and ceil(3K/4) (1-based); if K is below 3, all of them. "The earliest evaluated checkpoint" below is the first of these.
  2. **Gate to stratum A:** **go** if (`final` minus reference on dev) is at least 0, **or** (`final` minus the earliest evaluated S3c checkpoint) is at least +5 pp. Otherwise **no-go**: the report gives the dev curve and states "S3c not evaluated on stratum A: dev gate failed", no stratum A run happens, and the failure analysis comes next.
  3. **Stratum A** then runs once, for the final reference against S3c (and base). Nothing is re-tuned on A or B.
- **Behavioural secondary (not primary).** From `taxonomy.py` (`${AGENTLAB_EXPERIMENTS_DIR}/rl/grpo-swe/final/analysis/taxonomy/`): the share of trials that ran tests before stopping, and the share of "stopped, right files, target fails".
  **Drift guard:** median model calls above 32, or a call-limit share of failed trials above 20%, is reported as drift.
- **Evaluation protocol: the final run's.** Three arms at the same time on both engines, base, reference (`pi-adapted`) and S3c (module `s3c`, `--max-loras 2`), stratum A 141 x 2 and stratum B 63 x 1, n_concurrent 5 per arm,
  the same `guard_s1.py` stop rule (this time with the extra-check timeout fix of the final run), compared with `compare.sh` (pairs base:reference, base:s3c, reference:s3c).
- **Budget for S3c.** 12 GPU-hours of training, about 7 GPU-hours for the dev-set curve, and the stratum A/B evaluation (about 12.6 below). Run ID: `s3c`. These replace the "training about 4.2" below.
  The total is then about 27.3 + 1.5 + 1.5 + 12 + 7 + 12.6 = **about 61.9 GPU-hours, above the previous cap of 56**.
  **The cap for S0-S4 plus S3c is raised to 70 GPU-hours, and no item is cut.** Basis: the project owner's standing decision of 2026-12-03 to put result quality ahead of the budget and to raise caps rather than cut quality (as at Amendment 4 of the baseline plan, 32 to 56),
  and their decision of 2026-12-04 authorising GPU use, training and merges within scope without asking again. The GPUs are local, so there is no external cost. The headroom was about 8.1 GPU-hours (70 - 61.9). The S0c gate (two attempts) and the screen together cost about 8.9 GPU-hours against the 3.0 planned, so it is **about 2.2 GPU-hours** (8.1 - 5.9): one S3c infrastructure restart of at most about 4,000 s on two GPUs (2.2 x 3,600 / 2 = 3,960 s). This is the accounting before S3c ran;
  a second restart, or anything beyond that, is decided before it is launched.
- **Cost.** Spent on S0-S3b and the final run, G0 not counted (Amendment 9's convention): S0 1.7, S2 3.8, S3 3.7, S3b about 2.1 (it stopped after about 1 h), the final run 16.0 (8.0 h on two GPUs, against 31.5 predicted at r = 41.8: the three adapter arms are shorter than base) = **about 27.3 GPU-hours**.
  Spent on S3c's preparation (2026-12-03 and 04): the gate, two attempts, about 3.0 + 1.9 = 4.9, and the screen about 4.0, together **about 8.9** (the plan said 3.0), so about 36.2 in all (the dev-set budget above is not yet spent).
  S3c adds: S0c gate about 1.5, screening about 1.5, training about 4.2, evaluation about 12.6 (1,035 trials at the final run's measured 82 trials per GPU-hour; 24.8 at the old r = 41.8) = **about 19.8, a total of about 47.1** (the older estimate; the Budget bullet above replaces its training line, and the cap is now 70).
  With the old rate for the evaluation it would be 59.3: the evaluation therefore starts only if the prediction after S3c, from the measured rate, is below the cap of 70; if not, the project owner decides before launch (stratum B can be dropped for all three arms and reported as not run).
- **Not changed:** the reward, the leak gate, the stop rule of the evaluation, the hypotheses H1-H3 (H1 is answered above). S3 and S3b stay as reported. Not changed either: nothing of S3c is read against S3 or S3b.
- **Review:** `rl-reviewer` reviews this amendment and the code (PR for `INIT_ADAPTER`) before any GPU launch.

## Amendment 9, 2026-12-03 (after S3b stopped, before any evaluation of a trained adapter)

**S3b stopped on a stop condition.** It ran 5 optimiser steps at GA 6 and stopped itself when the median `rollout/duration_s`
over the last 3 steps (614 s) exceeded half the 1,200 s agent timeout. Its final adapter was saved.
- Two groups were in flight (a peak of 16 between steps 1 and 3), which is what Amendment 8 aimed for.
- **The cause is not yet determined.** The agent's own time was not slower than in S2: the median `wall_s` in `rollouts.jsonl`
  is about 256 s, against 216-262 s in S2. TRL's `rollout/duration_s` runs from dispatch to completion, so the extra 350 s or so
  lies outside the agent's timer (sandbox start, verifier, or waiting for a slot). It is examined before the final run reads
  its latency numbers, since that run also has 16 trials in flight.

**The pre-registered fallback applies: the trained arm of the final comparison is S3's final adapter**, labelled as such. The
optional extra arm for S3 is therefore dropped.

**Added before any evaluation:** S3b's final adapter is evaluated on stratum A only, as a **descriptive** extra arm (not part of
the hypotheses), in the place the S3 extra arm would have had.
- n_concurrent is 4 per arm in the A pair (base, reference adapter, S3 as trained, S3b as descriptive: 16 in flight). The B pair
  keeps three arms at 5 each.
- The cost is about 6.7 GPU-hours. Spent so far on S0-S3b: about 13.4 GPU-hours (S0 1.7, S2 3.8, S3 3.7, S3b about 4.2). The
  final run with the extra arm (1,317 trials at r = 41.8) is about 31.5, for a total of about 45 against the cap of 56.
- Its result is read as "what 5 steps at GA 6 did", never as the trained arm.

## Amendment 8, 2026-12-03 (during S3; written after reading S3's training log to diagnose throughput, before any S3 evaluation)

**Finding while S3 runs.** S3 trains, but only about 9 optimiser steps an hour, with 2-3 samples a step. The cause is in TRL
1.19.0's async generator, not in the endpoint:
- **Token allowance.** New groups start only while produced plus in-flight tokens stay under
  `max(max_staleness, 1) x gradient_accumulation_steps x token_budget` = 1 x 1 x 65,536.
- **Only one group in flight.** A group of 8 SWE rollouts is about 200k tokens, so a second group never starts: 8 rollouts are in
  flight instead of 16, and the trainer waits for each whole group (183-1,256 s per wait).
- **Wasted samples.** About a third of the generated samples are then dropped as stale, because a group takes 3-4 steps to
  consume.

The full analysis, with TRL line references, is with the experiment files.

**S3 is not changed.** It runs to its wall limit as pre-registered, and its result is read as such.

**S3b, a second training run after S3** (added here, before any S3 evaluation; this text replaces an earlier GA 4 draft of the
same day):
- **Same as S3:** band (the 39 tasks of Amendment 7), hyperparameters, reward, concurrency (16), 2 h wall limit and stop
  conditions. It starts fresh from the base model.
- **One change:** `gradient_accumulation_steps` **6** instead of 1. `max_staleness` stays at 1, so the off-policy gap is no larger
  than in S3.
  - **The allowance after step 1.** After each step TRL resets the allowance to `max(max_staleness, 1)` x the tokens that step
    consumed. S3's packed rows are 70-80% full, so GA 4 would give about 190-210k, about one group of about 200k. GA 6 gives about
    290-315k, so a second group can start while the first is in flight.
  - **This is also an optimisation change.** The effective batch is about 6 times S3's with the same learning rate (1e-5), so
    there are fewer optimiser steps an hour, each on more data.
- **A formal check on steps 2 and 3.** For each rollout, take the interval `[time - wall_s, time]` from `rollouts.jsonl`; the
  check is the **peak** number of rollouts in flight between the end of step 1 and the end of step 3.
  - **Below 12** means a second group never overlapped the first. S3b is then stopped and restarted once at GA 8, the cap of the
    override, and the change is recorded. A GA 8 run is then run to
    its end whatever its peak, and reported as it is. The check is computed when step 4 ends (or 460 s, the p90 rollout duration,
    after step 3 if step 4 has not come), so that rollouts still running at the end of step 3 are counted.
  - **Why not the time average.** It is pulled down by the slow tail of each group: S3's first group of 8, started together,
    averages only 3.5 over its own span. So a threshold of 12 on the average could not be met even with full overlap.
  - **S3 for reference:** a peak of 8 in that window, with averages of 3.4 to 5.2. The measured peak, the average and the trained
    samples per hour are reported.
- **Step-counted rules:** the stop conditions (grad norm, `frac_zero_std_groups`, median duration, IS ratio) and `save_steps` keep
  their values. Each step now holds about 6 times the data and takes longer, and with several groups per step,
  `frac_zero_std_groups` = 1 becomes much rarer.
- **Purpose:** S3b is the run whose adapter goes into the final comparison as "trained".
  - **If S3b fails** (diverges, trips a stop condition, or leaves no final or last saved checkpoint), the trained arm is S3's
    final adapter, labelled as such. This rule is fixed now, not chosen after seeing results.
  - **If neither has a checkpoint,** the comparison is reported as "no trained result".
  - **S3's adapter** is evaluated on stratum A only, to show what the throughput fix bought, and only if the cost prediction after
    S3b stays under the cap of 56 GPU-hours.
- **Cost:** about 4 GPU-hours, as S3; a restart at GA 8 adds the time spent before it (about 0.5-1 GPU-hour).

## Amendment 7, 2026-12-03 (after S2, before S3)

**S2 result.** 127 pool tasks, 3 attempts each, at 64 model calls:
- 381 rollouts, of which 380 were graded and 1 was an infra error.
- Solved by source: SWE-Gym 50 of 240 graded (20.8%), SWE-smith 73 of 140 (52.1%; the one infra error was a SWE-smith rollout).
  By engine the result files differ (69 of 173 and 54 of 207) only because the hash split gave the two halves different shares of
  SWE-smith tasks.
- Median duration 216-262 s, p90 about 460 s.
- **Band: 21 of 80 SWE-Gym tasks and 18 of 47 SWE-smith tasks, 39 in all, below the floor of 48.** The SWE-smith pool has 60
  tasks; 47 were screened, and the 13 with an empty problem statement were left out (the band log counts against 60).
  Selections: SWE-Gym `sha256:2d524ef7caba5ca3f95070c3228252eea10a8d3bf12315df9f001e99086254cb`, SWE-smith
  `sha256:12697857a0bfa5fbc1aa9d833d8f1e2018a13c64ed2effa1338a02b583153282`. The pre-registered next step
  is to extend the pool once and screen the extension.

**Decision (lead, under the owner's standing direction of 2026-12-03 to get training results early and put result quality ahead of
schedule rules):** S3 starts **now on the 39-task band**, and the pool extension runs in parallel without the GPUs.
- **Why the floor can give way:** the floor of 48 exists so that a 2 h run does not go over the same tasks too often. With 39
  tasks, each task comes round about 25% more often. That is a smaller risk than spending another 1.5-2 h of screening before any
  training. The extension's images also come from a shared registry whose anonymous pull quota was exhausted earlier today, so its
  timing is uncertain.
- **The extension still runs:** `extend_pool.py` draw and check run in parallel, at low pull rate and without GPUs. Its screening
  and any band tasks it adds are meant for a second training run or a continuation. **Neither is pre-registered:** either one needs
  its own amendment and is not read as part of S3 or of the hypothesis. S3 itself is not changed while it runs.
- **Not changed:** hypotheses, hyperparameters, reward, the band rule (solved at least once, not every time, in at least 3 graded
  attempts), the S0-fixed concurrency (16), the 2 h wall limit and every stop condition.
- **How the result is read:** S3's comparisons against base and the reference adapter are unchanged. The report states that the
  band had 39 tasks, below the planned 48.

## Amendment 5, 2026-12-03 (after S0, before S2 and S3)

S0 showed that almost every rollout reached the 40-call limit: `rollout/turns_mean` was 37.9 to 39.4 in all three steps. Screening
and training at 40 calls would therefore work on truncated trajectories, while the evaluation (Pi, 1,800 s) has no call limit. The
plan let S0 only lower this limit; it is raised here, before S2 and S3, so that both use the same value.

- **Model calls per rollout:** 40 changes to **64** (`Run1.agent_step_limit`), and applies to screening and training alike.
  - The agent timeout stays at 1,200 s, and the context stays at 65,536.
  - The usable prompt is about 61.4k tokens (65,536 minus the 4,096 `max_completion_length` of a turn). Linear in turns, 64 calls
    give a mean of about 21-43k and at most about 55k. S3 reports how many rollouts end on the context limit; if many do, 64 is too
    many for the band.
  - At 40 calls the mean forwarded context was 13-26k tokens (at most 33.5k), so 64 calls should fit. A rollout that reaches the
    context limit ends like any other truncated rollout and is graded on what it did.
- **Duration stop:** the median `rollout/duration_s` threshold changes from 0.25 to **0.5** of the agent timeout (300 s to 600 s),
  because S0's rollouts already took 135-158 s at 40 calls.
- **Not changed:** the reward (the verifier's verdict, also for truncated rollouts), the hyperparameters, the band rule and the
  other stop conditions.
- **A known risk:** one hung tool call holds its whole group until the 1,200 s timeout; in S0 it stretched step 3 to 33 min. S3 logs
  the step time. The 2 h wall limit and the self-stop margin (1.2 times the longest step) bound the damage.

## Amendment 4, 2026-12-03 (before any training)

The project owner raised the cap from 32 to 56 GPU-hours, putting result quality first. See the baseline plan's Amendment 4: the
G0 attempt 3 result, r = 41.8 per serving GPU, and a predicted 48.5 GPU-hours. S1 and S4 run without cuts. Hypothesis,
hyperparameters, reward, band rule and stop conditions are **unchanged**. S3 stays at its 2 h wall limit.

**Order of work changed (owner, 2026-12-03): training first.** The aim is to learn early whether training works, before
spending GPU-hours on the baseline. The stages and their gates are unchanged; only their order changes.
1. **S0 now**, as a pure mechanics smoke: trainer on one GPU, one serving engine on the other.
   - Its 8 tasks are the first 8 of the SWE-Gym pool in selection order, not band tasks, since S2 has not run.
   - S0 tests the trainer, the rollouts, hot-loading, the logprob gate and memory. A learning signal is not expected from it.
2. **S2** on both engines, then **S3** on the band.
3. **S1 and S4 together** at the end: base, reference adapter and trained adapter run at the same time on the same engines,
   which removes the cross-run drift between S1 and S4.
   - **Load:** about 16 trials in flight in total, so n_concurrent 5 per arm with three arms.
   - **Configs:** the S1 configs and the S4 trained arm.
   - **Comparisons:** H1 (adapter against base) and the S4 comparisons are then paired within one run.
   - **If S3 gives no usable checkpoint** (diverged, or a stop condition fired): S1 still runs with base and reference adapter
     at 8 + 8, to answer H1.
- **S0 limits of this order.** S0 runs on the first 8 SWE-Gym pool tasks, not band tasks. The `max_concurrent_rollouts` and
  40-call limits it sets may therefore be optimistic, since band tasks may run longer. If rollouts in S3 run longer, the existing
  stop condition on median rollout duration applies.
- **Feasibility gate before training:** G0 attempt 3's base result on A, 19 of 64 (about 30%), plus the band gate (at least 48
  tasks). H3 on S1 is reported afterwards and no longer gates training.

**S0 result (2026-12-03).** S0 passed its gate on the third attempt: `scripts/rl/s0_gate.py` with the loaded policy adapter, hot-loading with MTP on. Three steps on the first 8 SWE-Gym pool tasks,
16 rollouts in flight, `train_runtime` 2,565 s. The numbers are mechanics, not learning: a group of the pool is not a band.
- **Steps 1 / 2 / 3:** loss -0.018 / -0.021 / -0.105 (finite); `sampling_logp_difference/mean` 0.0086 / 0.0063 / 0.0070 (gate 0.02, pilot about 0.007); `importance_sampling_ratio/max` 1.79 / 1.61 / 1.43 (gate 10);
  `fwd_bwd` 70 / 32 / 32 s; weight sync 1.2 to 1.8 s. The adapter was served after step 1 (`trl-policy-v3` and `v4` listed, one request with `v4` returned).
- **Rollouts:** 56 graded of 64 (the other 8 were closed at the end), 18 solved, 1 agent timeout. Duration 135 to 158 s; model calls 39 on average with the limit at 40, so **almost every rollout reached the 40-call limit**;
  completion 2.5 to 7.6k tokens per rollout (all turns together); forwarded tokens per rollout 13 to 26k on average, 33.5k at most (limits: 60k median, 250k one rollout). vLLM: 2 to 4 requests running, queue 0, KV cache at most 4%, no preemption.
  Four of the seven groups scored had zero reward variance and gave no training sample (counted from `rollouts.jsonl`, 56 graded rollouts in groups of 8; `log_history` records only the trained group of each step).
- **Memory:** 126.3 GB on the trainer GPU in the samples taken (they began after step 1, so step 1's peak is not in them; the pilot saw 132 GB at 64k).
- **Step 3 took 33 minutes** (`step_s` 1,971 s, 1,934 s of it waiting for rollouts) because **one rollout hung in a tool call until the 1,200 s agent timeout** and its group could not be scored before it ended. In S3 a hung tool call stretches
  a step the same way; the stop condition on median rollout duration does not see it.
- **Cost:** S0 used about **1.5 GPU-hours** against the estimate of 1.0 (the two failed attempts below add about 0.2). Per the plan the actual figure goes into the cap prediction before S3.
- **What the failed attempts found:** the OpenEnv server admits only `MAX_CONCURRENT_ENVS` rollouts (default 4), so 16 in flight failed 12 of 16 at once; `serve_openenv.sh` now sets 20 (refuses below 16). A training run on an engine that already holds
  `trl-policy-v<N>` dies at the first weight sync ("already been loaded"); `run_grpo_swe.sh` now refuses to start while `/v1/models` lists a `trl-policy-*` adapter, so the engine is restarted between runs.
- **For S3:** `max_concurrent_rollouts` stays 16 (nothing queued, 2 to 4 running); S3 runs with `S0_PLAN` set to this run's `plan.json` and `MAX_CONCURRENT_ROLLOUTS=16`.

## Amendment 3, 2026-12-03 (before any training)

These follow from the baseline plan's Amendment 3, which changes the serving set-up. Hypothesis, hyperparameters, reward, band
rule and the S3 stop conditions are **unchanged**.

- **Serving.** All serving uses the new engines: `ROCM_AITER_FA` plus MTP speculative decoding with 3 tokens. S1, S2 and S4 use two
  engines behind the proxy. S0 and S3 use one serving engine (the other GPU trains). Its `--max-model-len 65536`, LoRA hot-loading
  and the safeguards are as before.
  - **Hot-loading.** S0 checks that hot-loading an adapter works with speculative decoding on.
  - **Fallback.** If hot-loading fails with MTP, serving for S0 and S3 falls back to FA without MTP, and the fallback is recorded.
    The rollouts are still sampled from the policy, because speculative decoding keeps the sampling distribution.
  - **Logprobs.** S3's importance ratio uses the logprobs vLLM returns (`logprobs_mode: processed_logprobs`). With speculative
    decoding these must still be the target model's, and this is not verified for this vLLM version. **New S0 gate:**
    `sampling/sampling_logp_difference/mean` ≤ 0.02 (pilot about 0.007) and `importance_sampling_ratio/max` ≤ 10 (pilot at
    most 4.47) on every S0 step. Otherwise serving falls back to FA without MTP and S0 is repeated.
  - **Concurrency on one engine.** S3 puts 16 rollouts on one engine, a load that was never measured with MTP (FA alone gave
    13 tok/s per stream at 16 in flight). S0 is expected to lower `max_concurrent_rollouts`, and it may only lower it.
    The override is `MAX_CONCURRENT_ROLLOUTS=<n>` (n below 16; a larger value is refused). **S3 uses the value S0 decided**: the script requires `S0_PLAN=<S0's plan.json>` for any run
    without `SMOKE=1` and refuses it unless `MAX_CONCURRENT_ROLLOUTS` is set and equals the `max_concurrent_rollouts` there (also when S0 kept 16). It is written to S3's `plan.json` with the overrides, and the S0 report names it before S3 is launched.
  - **S0 checklist.** Before S3, S0 shows: a finite loss on every step; the logprob gate above; the hot-load check, which is `scripts/rl/s0_gate.py --adapter <name>`
    (the engine lists the policy adapter in `/v1/models` after the steps and one request with it returns); the sandbox allowlist; the token limits;
    and the engine's actual arguments in `serving.json` (the run is refused if they differ from the plan). If the hot-load check or the logprob gate fails
    with MTP, the **FA-only fallback** applies: the engine is restarted without `--speculative-config`, the fallback is recorded, and S0 is repeated (every repeat starts with an engine restart, so adapters of the earlier attempt are gone).
- **Costs.** r is trials or rollouts per hour **per serving GPU**. The cost formula, cap and cut order are unchanged.
- **S0 limits.** `SMOKE=1 MAX_STEPS=3 LIMIT=10800`: 3 training steps, then stop, and a container wall limit of 10,800 s. `SMOKE=1` alone sets no step count;
  the script refuses `MAX_STEPS` or `LIMIT` without it.
  - The 3 h limit is a ceiling for a hang, not the estimate. S0 stays estimated at 1.0 GPU-hours.
  - If S0 takes longer than 1 h, its actual GPU-hours go into the cap prediction before S3. S3 is not shortened to pay for it.

## Amendment 2, 2026-12-03 (before any training)

PR #24 excludes 8 SWE-smith-py repositories whose package also exists elsewhere in the task image (a readable copy of the gold fix; see
the baseline plan's Amendment 2). Hypothesis, criteria, hyperparameters, stop conditions and the band rule are **unchanged**.

- **SWE-Gym pool:** unchanged (80 tasks of 8, `c50cad1d…`).
- **SWE-smith-py pool:** 60 tasks of 60 repositories, re-drawn by the same rule with the exclusions:
  `sha256:f99992fc766a0cb094cc73d2e755ce27f0623a0f57b7bf67fbbf7f8eead17953` (was `f9c1a2b0…`). typeguard, parso, tomli and pygments
  left; exceptiongroup, sqlparse, gunicorn and monkeytype came in. The pool is still 140 tasks of 68 repositories.
- **Stratum B** for the guardrail evaluation: 68 tasks of 5 repositories (was 83 of 6).
- **Leak gate:** the 140 pool tasks were checked one by one and are clean. The one allowed pool extension (next tasks in hash order) must
  pass the same per-task check (`vendored_copy` and `leak_check`) before screening; a task that fails, or whose check ends in `check_error`, is skipped, not replaced by hand.
- **Budget note:** S1 and S4 at 7.8 h each make the estimate 25.3 GPU-hours (cap 32 unchanged). The middle-checkpoint evaluation
  (stratum A, 282 trials, about 3.1 h at 90 per hour) is not in the cost formula; it runs only if the predicted total with it stays under
  the cap, and it is the first thing cut otherwise.
- Selection files: `selections-v3/` in the experiment directory (`selections-v2/` kept).

## Amendment 2026-12-02 (before any run)

After this plan was written, PR #21 rebuilt the SWE tasks and PR #19/#20 changed how rollouts are networked and graded. Nothing was run under the
first draft. The hypothesis, the success criteria, the hyperparameters, the stop conditions already listed (plus the one below) and the band rule
are **unchanged**; the pools are re-drawn by the same rule and the numbers in this document are the new ones.

**What changed, and why**
- **Verifier redesign (PR #21).** The task is graded in a fresh, no-network container of its image, fed only the files the agent changed
  (`environment_mode = "separate"`, collect + artifacts), by a `verify.py` that owns `reward.json` (`reward`, `forbidden`, `suspicious`). The agent's
  container cannot touch the grading. Under `inference_only` the network of both containers is closed (PR #16 forwarder to the capture proxy only).
- **Exclusions (PR #21).** Other benchmarks' repositories, copyleft repositories, tasks that cannot verify or need a rebuild and others are removed
  (docs/DATASETS.md): SWE-Gym 1,790 tasks / 9 repositories (train 1,649 / 8, validation 141 / dask/dask), SWE-smith-py 36,590 / 106 (train
  33,832 / 100). The split was drawn again with the same seed and fraction (20261202, 0.1); the old hashes are void.
- **Tasks with unrecorded test ids** (`unrecorded_ids`) are skipped by the pools (465 SWE-Gym and 385 SWE-smith candidates) because their verifier would
  have to guess the tests.

**New pools and strata** (same rules and seed; `rl/grpo-swe/selections-v2/`)

| | First draft | Now |
|---|---|---|
| SWE-Gym pool, 10 per repository | 100 tasks of 10 repositories, `8e39a93e…` | **80** tasks of 8, `sha256:c50cad1dc8f6d9a810fb2dfe18c4eb912988b1350426cf0d7d14fa5a0e560907` |
| SWE-smith-py pool, 1 per repository, first 60 by hash | 60 tasks, `fd1f17dd…` | **60** tasks of 60, `sha256:f9c1a2b05edc4689c67abf15ac55a38510cdd98538279b320d1dbf23d3543dbe` |
| Pool | 160 tasks, 70 repositories | **140** tasks, 68 repositories (61 of the 100 SWE-Gym tasks are again in the pool) |
| Screening | 480 rollouts | **420** |
| Stratum A (baseline) | 145 | **141** (`tasks_hash` `sha256:56780178…`) |
| Stratum B (baseline) | 98 (7 repositories) | **83** (6; the dask/dask smith tasks no longer exist, see the baseline plan) |

The band gate of 48 tasks is **not changed** (it is a decision floor, not derived from a result): with 140 tasks it now needs a band of 34% of the
pool instead of 30%, and the one extension by the next tasks in hash order is still allowed.

**What the RL path does now (PR #20)**
- Every rollout gets two /28s of `trial_subnets` (the agent's and the verifier's) and its own hard-linked copy of the staged task (`TrialNetworks`); so
  with 16 rollouts in flight, 32 /28s.
- A verifier that **started and failed** (no reward file, parse error, timeout, a failed download or upload) is reward 0 with `verifier_failed` 1, decided by
  state, not dropped; a verifier that never started is unscored. The evaluation runner keeps `verifier_error` unscored on purpose (docs/RL_GUIDE.md).
- **New stop condition:** more than 5% of the last 50 rollouts with `verifier_failed` stops the run (`STOP_INFRA`): it can be infrastructure as much as the policy.
- `<out>/rollouts.jsonl` has one line per rollout (`status`, `reward`, `forbidden`, `suspicious`, `verifier_failed`, `exit_code`, `task_index`); the training reward
  is `reward` alone, `suspicious` and `forbidden` are for analysis (`forbidden` already makes `reward` 0 inside `verify.py`).

**Time and budget.** The first draft assumed 150 trials or rollouts per hour at 16 in flight, with nothing measured behind it. On this GPU the devbench runs gave
80.7 per hour (`hard-r2`, a median 4 requests in flight on vLLM) and 90.2 per hour (`hard-r4`, 16 in flight, median trials 2.6 to 3.3 times slower; `devbench/cfg/hard-r4.PLAN.md`,
`devbench/logs/hard-r2*.time`, `hard-r4*.time`), SWE contexts are longer and every trial now also starts a verifier container (about 20 s of verifier phase and 16 s of
collect before it, in a trivial rollout of about 42 s measured twice in `rl/grpo-swe/probe-46s/`, a short probe). The plans therefore assume **at most 90 per hour**.
S1 and S4 are 700 trials (730 before Amendment 2), 7.8 h each at 90 per hour; S2 is 420 rollouts, 4.7 h; with S0 and S3 the total is an **estimate of 25 GPU-hours (25.3) with a hard cap of 32 GPU-hours on
two GPUs (a trainer GPU and a serving GPU)**, replacing the 18.6 decided on 2026-12-02 (whether this is acceptable is for the project owner). The measured rate of the baseline's G0 decides the cuts: the
prediction is (700 + 420 + 700) / r + 5.0 and must stay under the cap, i.e. r ≥ 68 per hour (rule and cut order in the baseline plan).

## Hypothesis

H: a LoRA trained with GRPO on Pi rollouts of SWE training tasks raises Pi's solve rate on the held-out SWE-Gym
validation tasks (stratum A of the baseline: 141 dask/dask tasks) above the base model's.

This is the first run that is meant to improve the model. The pilot (rungs 1-5) proved the plumbing on 12 smoke tasks and
showed no learning, by design.

## Hardware and budget

One GPU for the trainer and one for vLLM (`HIP_VISIBLE_DEVICES` and the render node of each are set in the environment). Nothing else is used. Check both are idle before every stage (`amd-smi`).

Stage sizes are in trials; the times assume **at most 90 trials or rollouts per hour with 16 in flight** (150 in the first draft; measured devbench rates were 80.7 and 90.2 per hour, see the
Amendment), to be replaced by the measurement of the baseline's gate G0. The GPU is shared with other people's work and with `hard-r4`, so no stage runs at the 64 in flight of the first draft,
and the stages run one after another: S1 and S2 never overlap.

| Stage | Size | GPUs | Wall | GPU-hours |
|---|---|---|---|---|
| S0 smoke: 3 training steps on 8 band tasks; step time, rollout length, memory | 3 steps | trainer + serving | 0.5 h | 1.0 |
| S1 baseline ([plan](swe-baseline-eval.md)): base and adapter, A twice, B once | 700 trials | serving | 7.8 h | 7.8 |
| S2 screening of the pool (3 attempts) | 420 rollouts | serving | 4.7 h | 4.7 |
| S3 training (2 h wall limit, stops itself 15 min earlier) | | trainer + serving | 2 h | 4.0 |
| S4 final checkpoint **and a fresh base** on A twice, B once, same server, same time | 700 trials | serving | 7.8 h | 7.8 |
| **Total (estimate; hard cap 32)** | | | | **25.3** |

**Decision (project owner, 2026-12-02): the full plan, 18.6 GPU-hours** at the then assumed 150 per hour; re-estimated before any run at **25 GPU-hours with a hard cap of 32** (see the Amendment; to be confirmed by the project owner). That is above the 8-12 first asked for; it was
chosen knowing that. Kept for reference, the smaller option:
- **Reduced plan, 17.1 GPU-hours:** S1 base only on A twice (282 trials, 3.1 h); S2 on the SWE-Gym half of the pool only (80 tasks, 240
  rollouts, 2.7 h); S0 and S3 as above; S4 on A only (564 trials, 6.3 h). Drops the adapter question (H1 of the baseline plan),
  stratum B and the SWE-smith tasks from training.
If the measured throughput predicts more than the cap, the cut order of the baseline plan applies first, and S3 is never shortened to
pay for an earlier stage.

## Data

Training tasks come only from the **train** part of the repository split (`datasets/splits/*-seed20261202-f0.1.json`), which
shares no repository with the validation carve-out (docs/DATASETS.md): SWE-Gym train has 8 repositories (1,649 tasks),
SWE-smith-py train 100 (33,832 tasks). The RL-safe tasks of PR #21 are required (no answer in the git history; prebuilt
images; `inference_only`).

1. **Pool** (rule fixed now, by hash, not by outcome), `training.selection pool`, seed 20261202:
   - SWE-Gym: 10 tasks of each of the 8 repositories = 80 tasks (`selections-v2/pool-swegym.json`, `sha256:c50cad1d…`);
   - SWE-smith-py: 1 task of each of 60 repositories (the 60 first in the hash order of repository names) = 60 tasks
     (`pool-swesmith.json`, `sha256:f9c1a2b0…`).
   140 tasks, 68 repositories, no more than 10 per repository. Fixed by construction so that no repository, and none
   of the 1,649 + 33,832, can dominate. Tasks with unrecorded test ids are skipped (465 and 385 candidates).
2. **Screening** (S2): the base model, 3 attempts per pool task, 420 rollouts, 16 in flight at most, through the same OpenEnv server, harness
   and sandbox policy as training (`scripts/rl/screen_swe.py`, `purpose=eval`, temperature 1.0, full vocabulary, the
   training sampling). `agentlab eval` is not used: it rejects train splits, correctly.
3. **Band** (S2 → S3), rule fixed now: keep a task if it was solved at least once and not every time among its ≥ 3 graded
   attempts (`training.selection band`). Only these give GRPO groups whose rewards differ. Selecting training tasks by
   outcome is allowed because they are training data; the validation tasks are never screened.
4. **Gate:** fewer than **48** band tasks → do not train. Extend the pool once, by the next tasks in hash order
   (`--exclude` the first pool; same rule), screen those, and look again; if still below 48, stop and report. The
   number is a floor chosen so that a 2 h run does not go over the same tasks many times; it assumes a step rate that S0
   measures, and it is not derived from a result.

## What is trained

| | |
|---|---|
| Model | Qwen3.8-27B `37561816e66b`, bf16, a **new** LoRA (not continued from `pi-adapted`) |
| LoRA | rank 32, alpha 64, dropout 0.0 (PEFT default), targets q,k,v,o,gate,up,down by name (as the reference adapter; `all-linear` matches the vision tower and vLLM rejects it) |
| Why rank 32 | vLLM is started with `--max-lora-rank 32` for `pi-adapted`; the same server then loads the new adapter without a restart |
| Trainer | TRL 1.19.0 `HarnessAsyncGRPOTrainer`, image `agentlab-trainer:trl1.19.0-openenv0.14.0` |
| Rollouts | Pi 1.5.2 from the prebuilt task image, through an OpenEnv 0.14.0 server on the Docker bridge with token capture; Harbor 0.27.0 (see below) |
| Group | `num_generations` 8 rollouts per task |
| Sampling | temperature 1.0, `top_p` 1, `top_k` off (the trainer needs the full-vocabulary policy), thinking off, 4,096 tokens per model turn |
| Limits per rollout | 64 model calls (40 before Amendment 5), 1,200 s agent time, context ≤ 65,536 tokens (vLLM `--max-model-len 65536` for S3) |
| Optimiser | AdamW, learning rate **1e-5**, constant, grad-norm clip 1.0 (TRL default), `max_staleness` 1 |
| Concurrency | `max_concurrent_rollouts` **16** (as the 16 in flight the stage times above assume; S0 checks that vLLM and the sandboxes keep up, see its gate) |
| Steps | `max_steps` 40 as a ceiling; the 2 h wall limit normally ends the run first |
| Checkpoints | every 2 steps (`save_steps 2`), LoRA only; the run also saves `final/` and `log_history.json` when it stops |
| Seed | 0 |

Reasons, with their status:
- **Learning rate 1e-5** is a judgement, not a result: the pilot's 1e-6 is a conservative plumbing value, and 1e-5 to 5e-5 is the
  usual range for LoRA RL. It is not tuned (no budget for it). The stop conditions below catch a divergence. If the
  run diverges, a second run at 3e-6 is a new plan, not an edit of this one.
- **Model calls per rollout: 40** (raised to 64 by Amendment 5, after S0). The packed rollout grows with the square of the turns, and OpenEnv warns above 250,000 trainable
  tokens. S0 measures forwarded tokens per rollout; if the median is above 60,000 or any rollout is above 250,000, the limit
  goes down (30) before S3. S0 may only lower it, never raise it.
- **Context 65,536:** the longest sequence the trainer was shown to fit on one GPU (pilot rung 2).
- **A step is not a fixed number of rollouts** in TRL's async trainer (the pilot's steps trained 51-68 rollouts from 15-30
  groups); S0 measures minutes per step and rollouts per step, and the plan's step count is then a forecast, not a promise.

## Reward

The task's own verifier, 0 or 1 (`training.grpo.verifier_reward`), nothing else. No tool-call or length bonus (the pilot's
0.3 efficiency term existed to break ties on saturated smoke tasks; here the band tasks have no ties, and a length term would
train for short runs, not correct ones). A rollout with no verdict (sandbox or verifier failure) is dropped, never scored 0.
Advantages are TRL's group-relative ones.

## Safeguards (kept from the pilot, plus one)

- Wall limit enforced inside the container (`timeout -s TERM -k 60` as the entrypoint, `--init`) **and** by a host watchdog that
  runs `docker stop` at limit + 300 s (`scripts/rl/run_grpo_swe.sh`). `timeout` around `docker run` alone is not a limit.
- `--security-opt no-new-privileges`, `HF_HUB_OFFLINE=1`, read-only mounts (model, scripts, source, tasks), only the output
  directory writable, memory cap, no secrets in arguments. vLLM without `VLLM_SERVER_DEV_MODE` (the dev routes are
  unauthenticated); the trainer script stubs `server_info`/`pause`/`resume` as in the pilot.
- **The trainer container is on the host network** because vLLM listens on loopback (the sandbox-facing proxy refuses
  LoRA admin paths). It needs no outbound access, but this does not enforce that; moving vLLM to an internal network is not done.
- **What a sandbox can reach.** OpenEnv 0.14.0 resolves Harbor 0.25.0, which has no network policy, so its venv uses
  `harbor==0.27.0` (checked: `build_trial_config` and `Trial.create` work). The server applies the evaluation runner's network to **every
  rollout** (PR #16: a one-port forwarder `ahl-inference-fwd` to the capture proxy as the only allowed host, the agent's URL rewritten to
  it, a /28 of `trial_subnets` per rollout); tasks are staged with `[environment] network_mode = "allowlist"`, `allowed_hosts =
  ["ahl-inference-fwd"]` and without their `solution/`; `serve_openenv.py` makes OpenEnv use the harness installed in the prebuilt image
  (`skip_install`), because nothing can be installed under the allowlist.
- **Measured** with OpenEnv's own functions and an oracle agent (docs/RL_GUIDE.md has the table), agent and verifier phase: pypi.org and
  github.com fail; the proxy's port through the forwarder answers; host listeners on 172.17.0.1, on 0.0.0.0 and on 127.0.0.1 answer nothing,
  with an honest or a forged Host; a forged Host to the forwarder's own port number reaches the capture proxy only. The env server (:8200)
  listens on 127.0.0.1 only (task API, rollouts with any `llm_url`, the task browser that reads staged `tests/`); the trainer and the screener
  run on the host network and reach it there. The probe must pass before S2 and S3. **Not verified end to end:** a full Pi rollout
  through this server; S0 is the first.

## Evaluation

Validation is never used for training or for choosing the task pool.
- **Primary:** the **final checkpoint** (`out/<name>/final`, else the last saved step) on stratum A, with the baseline's
  configuration (same 141 tasks, 2 attempts, sampling 0.8 / top_k 20, Pi 1.5.2, `inference_only`), served as a LoRA module on
  the S1 server. **A fresh base run goes alongside it** (S4): the same tasks, the same server build, at the same time and with the
  same concurrency (8 each), and the comparison is against that run, not against S1's base, whose load and time differ. S1's base is
  for feasibility (H3) and the adapter question only.
- Choosing a checkpoint by its validation score would use validation for selection with no data left to confirm it, so the final
  checkpoint is the one that counts. A middle checkpoint (the one nearest half of the steps trained) is evaluated on stratum A only,
  with the same fresh base, and reported as exploratory.
- Stratum B (68 SWE-smith validation tasks) for the final checkpoint as a guardrail, not as a criterion.

## Success criteria

- **Success:** paired by task over stratum A, final checkpoint minus base, bootstrap 95% CI over tasks (10,000 resamples):
  **lower bound > 0**. Same rule as `hard-r2`. If not met, the report says "no improvement shown", with the interval.
- **Guardrail (reported, not gating):** stratum B paired difference; a CI entirely below −0.05 is called a regression.
- Descriptive: training reward and solve rate by step, tokens per solved task, tool calls, timeouts.
- **Not claimed even on success:** transfer to other harnesses or benchmarks; that RL, not the extra Pi-specific exposure, did
  it (no control run).

## Stop conditions

During S3 (`PlanStop` after every log and step, `training.grpo.stop_reason` and `RewardLedger`; the wall limit is the hard stop):
- loss or grad norm NaN or infinite;
- grad norm above 50 for 3 steps in a row;
- importance-sampling ratio (max) above 20 for 2 steps in a row;
- every group's rewards equal (`frac_zero_std_groups` = 1) for 3 steps in a row;
- more than 20% of the last 50 rollouts without a verdict: stop, fix, restart as a new run. Counted by the session factory, so that every
  outcome reaches the ledger, not only those TRL scores: a session that cannot be created, a rollout call that fails or exits non-zero,
  no reward from the server, a rollout whose capture is rejected (a timed out agent is still graded, so it is a verdict). The ledger writes
  `STOP_INFRA` (it runs in TRL's rollout worker) and the trainer's callback sees the file; 40% of sandboxes failing to start trips it
  after 50 rollouts (unit-tested with a fake factory);
- more than 5% of the last 50 rollouts with `verifier_failed` (the verifier started and failed, scored 0, see docs/RL_GUIDE.md): stop, and
  look at the verifier and the infrastructure before blaming the policy;
- median `rollout/duration_s` over the last 3 logged steps above 0.5 times the per-rollout limit (600 s of 1,200 s; 0.25 before Amendment 5): the endpoint or the
  sandboxes are saturated at 16 in flight;
- **time:** `max(15 min, 1.2 times the longest step so far)` before the 2 h wall limit the run stops itself, saves `final/` and writes
  `log_history.json`, so that a step that starts at that point still ends before the wall; the container's `timeout` (SIGTERM at the limit, then
  SIGKILL after 60 s) and the host watchdog stay as the hard stops. On SIGTERM the handler writes `log_history.json` and then saves the
  adapter to `final/` (some hundreds of MB, well inside the 60 s; it runs in the main thread, so it may include a half-finished step, and if
  saving fails the adapter is the last checkpoint, at most 2 steps old);
- the egress probe succeeds, or one of the two GPUs is claimed by another job.
  The last checkpoint at the stop is kept and described as it is.
Before S3: S0 must show a finite loss and a vLLM-served adapter after step 1, the sandbox allowlist, the stated token limits, and that 16 in flight is
sustainable: agent timeouts at most 3% of the rollouts, `rollout/vllm_queued_requests` above 0 in no more than 10% of the logged steps, and the median
`rollout/duration_s` below the stop threshold (half of the 1,200 s limit since Amendment 5). S0 may lower `max_concurrent_rollouts`, never raise it.
Whether TRL's async trainer honours `should_training_stop` and `should_save` is untested until S0; the container limits cover it if it does not.

## Open points (not settled by reading code)

- **Where the adapters go.** TRL publishes the adapter to disk and calls vLLM's `/v1/load_lora_adapter` with a path, so vLLM must see the trainer's
  output directory at the same path. `run_grpo_swe.sh` mounts `$EXP/out` at `/adapters`; vLLM must be started with
  `LORA_DIR=$EXP/out BRIDGE=0 scripts/serve_vllm_rocm.sh ... --enable-lora --max-lora-rank 32 --max-loras 4 --max-model-len 65536`
  (`BRIDGE=0`: the key must not be reachable from sandboxes). Same layout as the pilot; untested with this script until S0.
- **Which key.** The OpenEnv server reads the endpoint key from `OPENENV_LLM_API_KEY` (`openenv/harbor/runner.py`); `serve_openenv.sh` sets it from
  the same file as `AGENTLAB_API_KEY`. Without it the server's probe of vLLM gets a 401 (seen once, with another server on
  127.0.0.1:8110). The trainer and the factory use `AGENTLAB_API_KEY`.
- **Versions.** The trainer image has `trl 1.19.0` and `openenv 0.14.0`, and the mounted `OpenEnv/envs` checkout is tag `v0.14.0`; the
  server venv has `openenv 0.14.0` and `harbor 0.27.0` (one `fastmcp` conflict reported by `uv pip check`). Checked by version
  numbers, not by running a rollout.

## Artifacts (not in git)

`rl/grpo-swe/`: `selections-v2/` (hashed task lists; the first draft's `selections/` are kept), `staged-*` (staged task directories), `out/<name>/` (checkpoints, `log_history.json`,
`STOPPED` with the reason if a condition fired), `screen/` (screening `results.jsonl`), `logs/` (trainer, OpenEnv server, vLLM),
the evaluation run directories and the analysis. Adapters are not committed. Hash and path of the final adapter are written
into the log entry.

## Order of work (the RL-safe tasks of PR #21 have landed)

1. Build prebuilt images for the 224 validation tasks and the 140 pool tasks (`agentlab images`).
2. Serve vLLM on the serving GPU (AITER, `--enable-lora --max-lora-rank 32`, the monitoring proxy). Run G0 of the baseline and the egress probe.
3. S1: both baseline configs (8 in flight each). Then, not at the same time, S2: the OpenEnv server with the staged pool
   (`serve_openenv.sh`), `MODE=screen run_grpo_swe.sh`; `training.selection band` → `selections/band.json`; check the 48-task gate.
4. S0: stage the band (`stage`), smoke-train 3 steps, read `log_history.json`; check the call limit against the measured rollout sizes (40, raised to 64 by Amendment 5).
5. S3: restart vLLM with `--max-model-len 65536` and `LORA_DIR`; `run_grpo_swe.sh`; watch the stop conditions.
6. S4: restart vLLM with the S1 settings (131072 context) and the checkpoint as a LoRA module, run the baseline config for it and for the base together (8 in flight each), analyse, write the log entry.
