# SWE GRPO run 1: final three-arm evaluation

Status, 2026-12-03: **complete.** Every arm graded its full stratum. No stop condition fired; the guard itself failed once, and pair B was rerun (see Incident). Plan:
[docs/plans/swe-grpo-run1.md](../plans/swe-grpo-run1.md) (Amendments 8 and 9 decide the arms), with
[docs/plans/swe-baseline-eval.md](../plans/swe-baseline-eval.md) for the strata and H1.

## Setup

- **Model:** Qwen3.8-27B at `37561816e66b`, on vLLM 0.33.0 ROCm, two engines with one MI325X each (FA plus MTP 3), all
  adapters loaded as LoRA modules. Harness: Pi 1.5.2.
- **Arms:**
  - **base:** no adapter.
  - **reference:** the reference Pi adapter `41396a9f14d9`.
  - **trained:** S3's final adapter, 19 GRPO steps from a fresh LoRA on the 39-task band. It is the trained arm by the
    Amendment 8 fallback, because S3b stopped on the duration rule.
  - **extra:** S3b's final adapter, 5 steps at gradient accumulation 6. Descriptive only, stratum A only.
- **Strata, never pooled:**
  - **A:** SWE-Gym validation, 141 tasks x 2 attempts.
  - **B:** SWE-smith-py validation, 63 tasks x 1 attempt.
- **Pairing:** all arms of a pair ran at the same time on the same engines, so every comparison is paired within one
  run. Bootstrap: 10,000 resamples, seed 0, per task; sign test per stratum.
- **Run directories:** `${AGENTLAB_EXPERIMENTS_DIR}/rl/grpo-swe/final/runs/`; analysis in `final/analysis/final-final.txt`.

## Results

### Solve rates and cost per arm

| Arm | Stratum | Graded | Solve rate (Wilson 95%) | Latency med / p95 s | Input tok med | Tool calls med | GPU-s / solved |
|---|---|---|---|---|---|---|---|
| base | A | 281 (1 infra) | 32.4% (27.2-38.1) | 226 / 561 | 1,629k | 79 | 135 |
| reference | A | 282 | **41.1%** (35.5-47.0) | 82 / 835 | 145k | 16 | 97 |
| trained (S3) | A | 282 | 28.7% (23.8-34.3) | 228 / 665 | 1,592k | 81 | 221* |
| extra (S3b) | A | 282 | 29.8% (24.8-35.4) | 236 / 555 | 1,933k | 94 | 146 |
| base | B | 63 | 68.3% (56.0-78.4) | 47 / 289 | 88k | 18 | 32 |
| reference | B | 63 | 63.5% (51.1-74.3) | 8 / 227 | 14k | 4 | 31 |
| trained (S3) | B | 63 | 63.5% (51.1-74.3) | 45 / 277 | 65k | 15 | 31 |

\* GPU-seconds are the run's wall time, split over the runs in flight. The trained arm of pair A finished last, so its
share is inflated by the tail. Read the token and tool-call columns for cost.

### Paired differences (candidate minus baseline, per task)

| Baseline | Candidate | Stratum | Difference | 95% CI | Better / worse / ties | p (sign) |
|---|---|---|---|---|---|---|
| base | reference | A | **+8.5 pp** | [+2.1, +14.9] | 34 / 16 / 91 | 0.015 |
| base | reference | B | -4.8 pp | [-11.1, +1.6] | 1 / 4 / 58 | 0.375 |
| base | trained | A | -3.9 pp | [-9.6, +1.8] | 15 / 21 / 105 | 0.405 |
| base | trained | B | -4.8 pp | [-12.7, +1.6] | 1 / 4 / 58 | 0.375 |
| reference | trained | A | **-12.4 pp** | [-18.1, -7.1] | 9 / 36 / 96 | <0.001 |
| reference | trained | B | 0.0 pp | [-6.3, +6.3] | 2 / 2 / 59 | 1.000 |
| base | extra | A | -2.8 pp | [-8.2, +2.5] | 18 / 24 / 99 | 0.441 |
| trained | extra | A | +1.1 pp | [-3.9, +6.0] | 19 / 15 / 107 | 0.608 |

## Findings

1. **H1 holds on stratum A.** The reference adapter solves 8.5 points more of SWE-Gym than base (p = 0.015). It also
   uses a fifth of the tool calls and a tenth of the input tokens, and its median latency is 82 s against 226 s. On
   stratum B, which base already solves at 68%, there is no difference.
2. **The first trained LoRA shows no measurable change in solve rate or median behaviour.**
   - **Solve rate:** S3 against base on stratum A is -3.9 pp, CI [-9.6, +1.8]. A regression of up to about 10 points
     is not excluded, and neither is a small gain.
   - **Behaviour:** S3's medians match base, about 80 tool calls and 1.6M input tokens per trial, against the
     reference's 16 and 145k.
   - **Why:** this is consistent with, but not shown to be caused by, the small training budget (19 steps of 1 to 4
     samples, Amendment 8) and the zero-initialised start. One run gives no dose-response evidence.
   - **S3b** (5 steps) is the same.
3. **The training path works end to end.** The adapter trained, saved, hot-loaded and served through MTP without
   errors. The trainer-sampler log-probability gap stayed at 0.005 to 0.012. Of the 1,317 trials, one
   ended on an infrastructure error (base, stratum A) and 1,316 were graded.

## Incident

At 15:51Z, the pair-A guard crashed: its hourly GPU check exceeded a 60 s timeout, and the exception was not
handled. The driver read the guard's exit as the end of pair A, and started pair B early.

- **Fix:** pair B was stopped within 6 minutes, its partial runs were moved aside, and it ran again after pair A, from
  scratch.
- **Guard changes:** the check is faster. A timeout of the check is now retried, and the guard stops the runs after
  three failures in a row; a failing check still stops them at once.
- **Effect on the data:** from 15:55Z to 16:00Z, pair A shared the engines with about 15 more trials in flight.
  Latency in that window is contaminated. Outcomes are unlikely to be affected (about 5 minutes of an 8-hour run),
  but more trials in flight could have caused extra timeouts, and that is not checked.

## Next

**S3c starts GRPO from the reference adapter instead of a fresh LoRA** (Amendment 10, to be written), with the band
screened under the reference policy. The reasons:

- The reference is the strongest arm.
- Its rollouts are about a third of the length, so a step costs far less.
- The comparison that matters is now reference against reference plus RL.

The overhead of each rollout outside the agent was estimated at about 350 s in S3b, from a window mean minus a median.
**Correction:** that was an artefact of the gauge (a mean over log windows that held only stragglers), not a measurement.
The measured overhead is 5-7 s a rollout (group 0 of S3b: dispatch to result was `wall_s` plus 5-7 s), so S3b's duration
stop was probably false; its data stand as reported. S3c reads the agent's own time instead (Amendment 10).
