# Plan: first GRPO run on SWE-Gym and SWE-smith-py training tasks

Pre-registered 2026-12-02, before any run. Status: **planned, not run**. Code: `scripts/rl/`,
`src/agent_harness_lab/training/{selection,grpo}.py` (branch `grpo-swe`). Experiment directory (outside git):
`/data3/users/oliver/experiments/agentlab/rl/grpo-swe/`. The baseline this is compared with:
[swe-baseline-eval.md](swe-baseline-eval.md).

## Hypothesis

H: a LoRA trained with GRPO on Pi rollouts of SWE training tasks raises Pi's solve rate on the held-out SWE-Gym
validation tasks (stratum A of the baseline: 145 dask/dask tasks) above the base model's.

This is the first run that is meant to improve the model. The pilot (rungs 1-5) proved the plumbing on 12 smoke tasks and
showed no learning, by design.

## Hardware and budget

GPU amd-smi 4 (renderD168, HIP 5) for the trainer, GPU amd-smi 5 (renderD184, HIP 7) for vLLM. Nothing else; GPUs 0-3, 6
and 7 are never used. Check both are idle before every stage (`~/HOST.md`, `amd-smi`).

| Stage | GPUs | Wall | GPU-hours (cap) |
|---|---|---|---|
| S0 smoke: 3 training steps on 8 band tasks, measure step time, rollout length, memory | 4 + 5 | 0.5 h | 1.0 |
| S1 baseline eval ([plan](swe-baseline-eval.md)) | 5 | ≤ 2.5 h | 2.5 |
| S2 screening of the training pool (640 rollouts, shares S1's server and time) | 5 | ≤ 1.5 h | 1.5 |
| S3 training | 4 + 5 | ≤ 2 h (enforced) | 4.0 |
| S4 evaluation of the final checkpoint (+ the step-24 one on stratum A) | 5 | ≤ 2.5 h | 2.5 |
| **Total** | | | **11.5** (budget 8-12) |

S1 and S2 run at the same time on one server, so their wall time overlaps; the GPU-hours are counted per stage as if they did
not. Throughput is an assumption (250 trials per hour at 64 in flight) until the baseline's calibration gate G0 has
measured it; if it is lower, the cut order of the baseline plan applies and S2 goes from 4 attempts to 3 (`--min-graded
3`). S3 is never shortened to pay for an earlier stage.

## Data

Training tasks come only from the **train** part of the repository split (`datasets/splits/*-seed20261202-f0.1.json`), which
shares no repository with the validation carve-out (docs/DATASETS.md): SWE-Gym train has 10 repositories (2,293 tasks),
SWE-smith-py train 117 (43,432 tasks). Task #13's RL-safe images are required (no answer in the git history; prebuilt
images; `inference_only`).

1. **Pool** (rule fixed now, by hash, not by outcome), `training.selection pool`, seed 20261202:
   - SWE-Gym: 10 tasks of each of the 10 repositories = 100 tasks (`selections/pool-swegym.json`, `sha256:8e39a93e…`);
   - SWE-smith-py: 1 task of each of 60 repositories (the 60 first in the hash order of repository names) = 60 tasks
     (`pool-swesmith.json`, `sha256:fd1f17dd…`).
   160 tasks, 70 repositories, no more than 10 per repository. Fixed by construction so that no repository, and none
   of the 2,293 + 43,432, can dominate.
2. **Screening** (S2): the base model, 4 attempts per pool task, 640 rollouts, through the same OpenEnv server, harness
   and sandbox policy as training (`scripts/rl/screen_swe.py`, `purpose=eval`, temperature 1.0, full vocabulary, the
   training sampling). `agentlab eval` is not used: it rejects train splits, correctly.
3. **Band** (S2 → S3), rule fixed now: keep a task if it was solved at least once and not every time among its ≥ 4 graded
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
| Limits per rollout | 40 model calls, 1,200 s agent time, context ≤ 65,536 tokens (vLLM `--max-model-len 65536` for S3) |
| Optimiser | AdamW, learning rate **1e-5**, constant, grad-norm clip 1.0 (TRL default), `max_staleness` 1 |
| Concurrency | `max_concurrent_rollouts` 32 |
| Steps | `max_steps` 40 as a ceiling; the 2 h wall limit normally ends the run first |
| Checkpoints | every 8 steps (`save_steps 8`), LoRA only |
| Seed | 0 |

Reasons, with their status:
- **Learning rate 1e-5** is a judgement, not a result: the pilot's 1e-6 is a conservative plumbing value, and 1e-5 to 5e-5 is the
  usual range for LoRA RL. It is not tuned (no budget for it). The stop conditions below catch a divergence. If the
  run diverges, a second run at 3e-6 is a new plan, not an edit of this one.
- **Model calls per rollout: 40.** The packed rollout grows with the square of the turns, and OpenEnv warns above 250,000 trainable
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
- **The sandboxes cannot reach anything but the capture proxy.** OpenEnv 0.14.0 resolves Harbor 0.25.0, which has no network
  policy. The OpenEnv venv therefore uses `harbor==0.27.0` (checked: `build_trial_config` and `Trial.create` work; the plan for
  the trial is an allowlist with 172.17.0.1 for the agent, the verifier and setup). Tasks are staged with
  `[environment] network_mode = "allowlist"`, `allowed_hosts = ["172.17.0.1"]` (`training.selection stage`), and
  `serve_openenv.py` makes OpenEnv use the harness installed in the prebuilt image (`skip_install`), because nothing can be
  installed under the allowlist. The egress probe of the evaluation guide must pass inside a sandbox of the server before S2
  and S3 (pypi.org and github.com fail, 172.17.0.1:8300 connects). **Not verified end to end:** a full rollout through
  this server; S0 is where it is first run.

## Evaluation

Validation is never used for training or for choosing the task pool.
- **Primary:** the **final checkpoint** (last saved step) on stratum A, with the baseline's configuration (same 145 tasks, 2
  attempts, sampling 0.8 / top_k 20, Pi 1.5.2, `inference_only`), served as a LoRA module on the S1 server. The baseline's base
  results are the comparison; the baseline and the checkpoint are run on the same server build and not necessarily at the same
  time, which the report states.
- Choosing a checkpoint by its validation score would use validation for selection with no data left to confirm it, so the final
  checkpoint is the one that counts. The step-24 checkpoint (if the run got that far) is evaluated on stratum A only and reported
  as exploratory.
- Stratum B (98 SWE-smith validation tasks) for the final checkpoint as a guardrail, not as a criterion.

## Success criteria

- **Success:** paired by task over stratum A, final checkpoint minus base, bootstrap 95% CI over tasks (10,000 resamples):
  **lower bound > 0**. Same rule as `hard-r2`. If not met, the report says "no improvement shown", with the interval.
- **Guardrail (reported, not gating):** stratum B paired difference; a CI entirely below −0.05 is called a regression.
- Descriptive: training reward and solve rate by step, tokens per solved task, tool calls, timeouts.
- **Not claimed even on success:** transfer to other harnesses or benchmarks; that RL, not the extra Pi-specific exposure, did
  it (no control run).

## Stop conditions

During S3 (checked after every logged step by `training.grpo.stop_reason`; the wall limit is the hard stop):
- loss or grad norm NaN;
- grad norm above 50 for 3 steps in a row;
- importance-sampling ratio (max) above 20 for 2 steps in a row;
- every group's rewards equal (`frac_zero_std_groups` = 1) for 3 steps in a row;
- infra errors (no verdict) above 20% of rollouts over any 50 rollouts: stop, fix, restart as a new run;
- the egress probe succeeds, any production GPU is affected, GPU 4 or 5 is claimed by another user, or the 2 h wall limit.
  The first checkpoint at the stop is kept and described as it is.
Before S3: S0 must show a finite loss and a vLLM-served adapter after step 1, the sandbox allowlist, the stated token limits.
The trainer's own callback (`PlanStop`) ends the run on the conditions above; whether TRL's async trainer honours
`should_training_stop` is untested until S0, and the container wall limit covers the case where it does not.

## Artifacts (not in git)

`rl/grpo-swe/`: `selections/` (hashed task lists), `staged-*` (staged task directories), `out/<name>/` (checkpoints, `log_history.json`,
`STOPPED` with the reason if a condition fired), `screen/` (screening `results.jsonl`), `logs/` (trainer, OpenEnv server, vLLM),
the evaluation run directories and the analysis. Adapters are not committed. Hash and path of the final adapter are written
into the log entry.

## Order of work once task #13 has landed

1. Build prebuilt images for the 243 validation tasks and the 160 pool tasks (`agentlab images`).
2. S1 and S2 together: serve vLLM on GPU 5 (AITER, `--enable-lora --max-lora-rank 32`), the monitoring proxy, the OpenEnv server
   with the staged pool (`serve_openenv.sh`), run G0 of the baseline, then both baseline configs and the screening
   (`MODE=screen run_grpo_swe.sh`). `training.selection band` → `selections/band.json`, check the 48-task gate.
3. S0: stage the band (`stage`), smoke-train 3 steps, read `log_history.json`; check the 40-call limit against the measured rollout sizes.
4. S3: restart vLLM with `--max-model-len 65536`; `run_grpo_swe.sh`; watch the stop conditions.
5. S4: serve the final checkpoint as a LoRA module on the S1 server, run the baseline config for it, analyse, write the log entry.
