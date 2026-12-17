# RL on SWE tasks: how to run it

Status: code and plans are in the repository; nothing here has been run on GPUs yet. The pre-registered plans are
[swe-baseline-eval.md](plans/swe-baseline-eval.md) and [swe-grpo-run1.md](plans/swe-grpo-run1.md); this page is the
mechanics. Pilot record (rungs 1-5): `docs/reports/RESEARCH_PROGRESS.md`.

## Pieces

| Piece | Where | Needs |
|---|---|---|
| Task samples and staging | `python -m agent_harness_lab.training.selection` (`eval`, `pool`, `band`, `stage`) | the repository's venv; no GPU, no Docker (Docker only for `stage --harness`) |
| Plan constants, reward, stop rules | `src/agent_harness_lab/training/grpo.py` (standard library only) | nothing; imported by the trainer container from a read-only mount |
| OpenEnv server | `scripts/rl/serve_openenv.sh` (`serve_openenv.py`) | venv `rl/openenv-venv` with `openenv[harbor]==0.14.0` and `harbor==0.27.0`; vLLM on 127.0.0.1:8110 |
| Screening | `MODE=screen scripts/rl/run_grpo_swe.sh` (`screen_swe.py`) | the trainer image, the OpenEnv server; no GPU device |
| Training | `scripts/rl/run_grpo_swe.sh` (`grpo_swe.py`) | trainer image, trainer on one GPU, vLLM on another |

## Task samples

A split file (`agentlab split`) says which repositories are train and which are validation. `selection` turns it into hashed,
reproducible task lists:

    python -m agent_harness_lab.training.selection eval --dataset configs/datasets/swegym-train.yaml \
      --split-file $SPLITS/swegym-train-seed20261202-f0.1.json --part validation --seed 20261202 \
      --out selections/eval-swegym.json --out-dataset configs/datasets/swegym-val-eval.yaml

- `eval` and `pool` order each repository's tasks by `sha256("<seed>:<task id>")` and take `--per-repo` of them (and `--max-repos`
  repositories, ordered by the same hash of the name). `eval` can also write a dataset config (`task_names` plus the pinned
  `tasks_hash`) that `agentlab eval` accepts. The split file must be of the dataset in the config (name and `tasks_hash`).
- `pool` skips tasks whose `tests/config.json` has `"unrecorded_ids": true` (SWE-Gym 473, SWE-smith 385 of the generated tasks): some of their test ids are
  truncated or non-ASCII, the verifier matches those by prefix, and a parametrised case that goes missing would be covered by its siblings, which an optimising
  policy can exploit. `--include-unrecorded` draws them anyway; `eval` always keeps them. **TODO:** a task becomes eligible once an oracle pass has recorded the exact
  nodeids (`configs/datasets/swe-train/record_expansions.py` writes `expansions.json`, `prepare.py` puts them into `tests/config.json` and drops the mark); the
  screening oracle run can do that, then the dataset is regenerated and its `tasks_hash` re-pinned.
- `band` reads screening `results.jsonl` files and keeps the pool tasks solved sometimes but not always (`--min-graded`, default 3), and checks that the pool came from the same split file.
- `stage` writes `NNNN__<task id>` directories in selection order, each task with `[environment] network_mode = "allowlist"` and
  the allowed host (default `ahl-inference-fwd`, the forwarder of the sandbox network; `--host` replaces it), without `solution/`, optionally from prebuilt images (`--harness`). It accepts several
  `--dataset`/`--selection` pairs, refuses validation selections unless `--allow-validation`, and checks each selection against its dataset config's name
  and `tasks_hash`. A task with its own network keys or a compose file is refused.
- The two validation configs and the selections of the plan are in `configs/datasets/swe*-val-eval.yaml` and in the experiment
  directory `rl/grpo-swe/selections/`. They reproduce byte for byte from the split files.
  The SWE-smith pool drawn before the guard against blank instructions (`f99992fc…`) reproduces byte for byte with `selection pool --include-blank`; without the flag a pool skips
  blank tasks and is a different draw (`blank_instructions_skipped` in its rule). S2 did not use either: its 127 tasks are the SWE-Gym pool (80) plus `f99992fc…` minus its 13 blank tasks (47), not a re-draw.

## The OpenEnv server and the sandbox network

OpenEnv 0.14.0 depends on Harbor 0.25.0, which has no network policy, so the evaluation guide's `inference_only` cannot be applied
through it. The server therefore runs in a venv where `harbor==0.27.0` replaces it:

    uv venv --python 3.12 $VENV && . $VENV/bin/activate
    uv pip install "openenv[harbor]==0.14.0" && uv pip install "harbor==0.27.0"

`uv pip check` then reports one conflict (`fastmcp` 4 against OpenEnv's `<4`); it does not matter for the parts used here, which
are checked: `openenv.harbor.rollout.build_trial_config` builds a 0.27.0 `TrialConfig` and `Trial.create` accepts it, the trial
network plan of a staged task is the allowlist `[ahl-inference-fwd]` for setup, agent and verifier, and `serve_openenv.py`'s wrapper gives
Pi `skip_install=True` (`InterceptPi`). Not checked: a complete rollout and the server's start-up against a live vLLM.

`serve_openenv.py` is the pilot's bridge wrapper plus that: the **env server (:8200, task API, rollouts with any `llm_url`, the task
browser that reads staged `tests/`) listens on 127.0.0.1 only**, because the trainer and the screener are on the host network
and a sandbox must not reach it; the capture proxy (:8300) is the only listener on the Docker bridge; nothing listens on 0.0.0.0;
any argument starting with `--expose` or `--host` is refused (`--expose=gradio` and a repeated `--expose` included; the wrapper adds `--expose direct` itself) (`training/serve_args.py`, tested; the wrapper was also run against
the real OpenEnv: its `openenv` argv has `--host 127.0.0.1` and a listener that asks for 0.0.0.0 gets the bridge address).
Staged copies have no `solution/`. Environment: `OPENENV_HARBOR_AGENT_VERSIONS='{"pi": "1.5.2"}'` and `OPENENV_LLM_API_KEY`
(the endpoint key; without it OpenEnv's probe of vLLM gets a 401). Restart the server after a failed probe: it caches the tier.

### What a sandbox can reach (measured 2026-12-02, Harbor 0.27.0, docker, after PR #16)

The sidecar filters by address, so naming 172.17.0.1 would open every host port bound to it or to 0.0.0.0. The evaluation runner
therefore reaches the endpoint through a one-port forwarder in the trial network (docs/EVALUATION_GUIDE.md, "Sandbox network"). The
OpenEnv path does the same: `serve_openenv.py` wraps OpenEnv's `build_trial_config` and `_run_trial` so that **each rollout** gets
(`training/openenv_net.py`)
- a /28 of `$TRIAL_SUBNETS` (default 10.231.0.0/16), leased until the rollout ends, so rollouts do not draw on Docker's default pools;
- the evaluation runner's compose overlay (`networks.overlay`): the forwarder `ahl-inference-fwd` (`gost -L tcp://:8300/172.17.0.1:8300`,
  `cap_drop: ALL`, read-only, no-new-privileges, 128 MB), and the subnet, nothing else;
- the agent's URL rewritten from `http://172.17.0.1:8300/...` to `http://ahl-inference-fwd:8300/...`; the staged task allows only
  `ahl-inference-fwd` (`stage --host`, the default). An address endpoint must be `http://`; anything else is refused.

Measured by driving OpenEnv's own functions (`build_trial_config` as patched, then `Trial.create` and `_run_trial`) with an oracle agent in
place of Pi, so Harbor's trial, sidecar and forwarder were real, the model and a full Pi rollout were not.
`scripts/rl/egress_probe.py` ran inside the sandbox, in the agent phase and in the verifier phase (identical):

| From the sandbox | Result |
|---|---|
| pypi.org, github.com | fail |
| `ahl-inference-fwd:8101` (forwarder to a listener on 172.17.0.1:8101, the capture proxy's place) | **answered HTTP 200** |
| `ahl-inference-fwd:8102` (a port it does not forward) | no answer |
| 172.17.0.1:8101, own Host header | no answer |
| 172.17.0.1:8102 (listener on 0.0.0.0), own Host | no answer; the listener logged no request |
| 172.17.0.1:8102, forged `Host: ahl-inference-fwd`, `...:8102` or `...:8101` | no answer |
| 172.17.0.1:8200 (listener on 127.0.0.1, the env server's place) | no answer |
| 172.17.0.1:8101, forged `Host: ahl-inference-fwd` (with or without port) | answered, **by the capture proxy's own port** |

The last row is the one that needs reading: a forged Host reaches only the forwarder's port number. The data fit the sidecar dialling the
*name* in the Host header with the original destination port (an inference, not read from its code): the forwarder listens on that one
port, so a forged name leads to the forwarder and to the same upstream, and on every other port to nothing. It adds no exposure beyond
the capture proxy, which the sandbox is meant to reach.

**What remains:** DNS names still resolve; the sidecar closes anything but TCP, DNS and ICMP. A named (not address) endpoint would
open every port of the address it resolves to: use the address. A listener bound to the **same port number** on another address of this
host is not tested (the data say the name, not the address, decides). The old "about 40 ports reachable" residual of the first draft
of this page was the host-address allowlist, and is gone for rollouts and for `agentlab eval`.

### Oracle and nop through the OpenEnv path, no model

`scripts/rl/openenv_oracle_check.py STAGED oracle|nop --out DIR [--solutions-root DIR] [--concurrency N]` (venv of `serve_openenv.sh`) imports
`serve_openenv`, so the trial config, the per-rollout /28s, the forwarder, the separate verifier and the hard-linked task copies are the
real ones, and runs each staged task with Harbor's `oracle` (solve.sh) or `nop` agent instead of Pi. Oracle must give reward 1 and
nop reward 0, with `verifier_failed` and `forbidden` 0 and no exception (a broken verifier scores 0 and must not pass as a nop). It needs no GPU and no model
endpoint. The staged directory is copied to `OUT/staged` first and never modified; the script adds `solution/` to the copy.

### OpenCode v2 rollouts (run end to end against a scripted endpoint, not yet on a model)

**Measured with a scripted vLLM-shaped endpoint (`training/scripted_endpoint.py`, driven by `scripts/rl/openenv_scripted_check.py`; no GPU):** the real
`serve_openenv.py`, 12 prebuilt OpenCode 2.2.7 images of S3 band tasks (leak and vendored-copy gates 12/12; oracle 12/12 reward 1, nop 12/12 reward 0
through the OpenEnv path), rollouts with `purpose=train`. Findings of that run:

- **The 0-call hang.** Some of the first OpenCode rollouts made no model call and ran into the agent timeout (`opencode.log`: one `cli starting` line and nothing
  after it). When the host refuses new inotify instances, OpenCode 2.2.7 hangs at start instead of failing, because its file watcher needs one. Fix: the seam
  disables the file watcher in the agent's environment (`OPENCODE_DISABLE_FILEWATCHER=1` and `OPENCODE_FILEWATCHER_DISABLE=1` as `agent_env`; `env` would set them in the
  server process). In the real path: control (no variable) 0 of 8 rollouts started, with the variables and the title switch below 8 of 8, with 1 agent root, 0 auxiliary
  roots, 2 turns each, token ids and logprobs aligned, exit code 0, no findings. A fatal finding can no longer come with exit code 0 (`fatal_means_not_ok`, applied to every
  harness).
- **Compaction and title are switched off when training** (`compaction.auto` and `.prune` false; `agent.title.disable`): one conversation root, and the
  title request no longer costs a model call. Evaluation (`purpose=eval`) keeps them.
- **Pi's automatic compaction is switched off when training** (`compaction.enabled` false in the sandbox's `~/.pi/agent/settings.json`, written by `training/pi_agent.py` only for a rollout with a training sampling; `serve_openenv.py` registers it at start and logs it). Pi's summary call is a model call that the capture does not count, so a rollout that compacted failed the capture check (`turn_mismatch`). Without it a conversation that outgrows the engine's context is expected to end at the proxy's context budget (`context_limit`) and be graded (not yet verified on a real engine). Evaluation behaves as before (same behaviour; the agent class is ours, its `setup` writes nothing extra without the flag). The server refuses to start if the switch cannot be installed.
- **Scope of the evidence.** All of this ran against a scripted endpoint, not a real engine. The 8 of 8 starts; the call limit (scenario `loop`, step limit 3: the proxy refuses call 4 and OpenCode ends cleanly in about a minute, exit 0, `ok`, one agent root, `budget_stop_count` 1, `ended_on` `call_limit`, no findings, 4 of 4 rollouts); and the compaction switch, on a scripted conversation with a small model context (with `compaction.auto` on, a summary request starts a second root and the rollout fails; off, one root over 10 turns). Compaction off has **not** been verified with a long conversation on a real engine, and Pi's switch (`compaction.enabled` false) has not yet been verified on a real engine either (Amendment 18 (d)). `openenv_scripted_check.py` records `ended_on` and `budget_stop_count` of each rollout in its evidence file.



OpenEnv 0.14.0 has a seam for OpenCode v1 only. `serve_openenv.py` registers `opencode-v2` (`training/opencode_v2.py`) **only when `ENABLE_OPENCODE_V2=1`** is set, replaces any seam of that name that a later OpenEnv ships (the deny policy must win) and logs at startup which seam serves `pi`, `opencode` and `opencode-v2`: the same provider block as v1 under a provider that is not
named `openai`, and, when training, hard-deny policies for `task`, `question`, `webfetch` and `websearch` (v1's `tools` switch does not exist in v2; the tool ids were read from the
2.2.7 binary and the policy form from Harbor's `disable_web_search`). `OPENENV_HARBOR_AGENT_VERSIONS` pins `opencode-v2` to 2.2.7. Its status is `untested`: no OpenCode rollout has gone through the
server yet, and one staged task has one harness image, so stage OpenCode tasks with `--harness configs/harnesses/opencode-v2-noweb.yaml` in a directory of their own.

**Capture check.** OpenEnv keeps auxiliary calls (session titles) out of the training turns. A train rollout of an OpenCode harness whose *agent* turns come from more than one conversation
root (a compaction replaces the history by a summary, or a subagent runs) is marked unusable by `reject_multi_root`: a `[FATAL multi_root_agent_capture]` finding and `ok=False`. The existing path
then drops it: `wait_for_completion` returns 1, `to_training_trace` refuses a capture with fatal findings, and the trainer scores the rollout as unscorable, never as 0. The Pi path is not
touched. A rejected rollout is a lost sample (the group baseline excludes it); the server log says why. Compaction is switched off when training (`compaction.auto` and `prune` false), so a rejection should be rare; the rate of
rejections is the thing to read in the first real rollouts: a rejected rollout's row in `rollouts.jsonl` has `status: no_verify`, the `harness`, the server's `error` and the `[FATAL ...]` `finding`, so a `STOP_INFRA` caused by them can be diagnosed. `plan.json` of a training run records the `harness`.

**Two cautions.** The deny policy sits in the seam's `training_kwargs` only, so it applies when a rollout asks for training. A screening of OpenCode (`purpose=eval`) would run without it: put the policy into `kwargs` too before any OpenCode screening. And the OpenEnv test of `tests/test_opencode_v2.py` needs the OpenEnv venv, which CI does not have: it is skipped there and has to be run by hand (the repository venv and the OpenEnv venv do not mix; run the test file with the OpenEnv venv's Python and a stand-in for `pytest.importorskip` and `pytest.raises`, or install `pytest` into a copy of that venv).

### Screening on two engines (S2)

The screening (`MODE=screen run_grpo_swe.sh`) is the base policy only, so it needs no LoRA admin path and can go straight to an engine
(`LLM_URL=http://127.0.0.1:8110`) or through the monitoring proxy. With two engines (one per GPU) do **not** put both behind the sticky proxy:
all OpenEnv traffic comes from the OpenEnv server's one address, so sticky routing would send the whole screening to one engine. Instead run
one OpenEnv server per engine and split the pool in two halves by hash order:

- `MAX_CONCURRENT_ENVS` (default 20, refused below 16) is how many rollouts an OpenEnv server admits at once; OpenEnv's own default is 4, and with it 16 rollouts in flight fail at once with "rollout produced no capture". `ENV_PORT` / `CAPTURE_PORT` (defaults 8200 / 8300) give the second server its own ports (8201 / 8301), `LLM_URL` points each server and
  its screener at its own engine, and each half has its own staged directory, so overlays and per-rollout task copies do not collide.
  Subnet leases are host-wide file locks, so two servers draw /28s from `trial_subnets` without clashing (16 in flight per engine need 32 /28s each).
- Each screener writes its own file (`out/screen-s2-a.jsonl`, `-b`); `training.selection band --results` takes both.
- OpenEnv starts with `LLM_URL` at an engine directly (the default is the engine on :8110, the pilot's setup): the engine has no path
  allowlist, the probe is `GET /v1/models` and chat completions with the key from `OPENENV_LLM_API_KEY`, and the capture proxy forwards chat completions
  with the token-id parameters to it. The monitoring proxy would also pass this (it allows those paths) but is not needed.
- A screening has no GPU of its own to protect: its wall limit defaults to 12 h (`LIMIT`) and it resumes where a result file ends.

### Grading in a separate verifier container

A task with `[verifier] environment_mode = "separate"` (the SWE training tasks) is graded by Harbor in a fresh container of
the task image with no network, fed only what `[[verifier.collect]]` and `[[artifacts]]` handed over. OpenEnv runs a real Harbor
`Trial`, so this works in the GRPO path unchanged (checked with OpenEnv 0.14.0, Harbor 0.27.0, Pi, a scripted endpoint: the
collected file is in `/logs/artifacts` of the verifier container, and a multi-key `reward.json` comes back in `result.rewards`).
What this repository adds, as in the evaluation runner (docs/EVALUATION_GUIDE.md, "Concurrency and trial networks"):

- **The verifier's network comes from our pool too.** The one OpenEnv process runs many trials, so the subnets cannot be
  variables of a per-job process. `TrialNetworks.prepare_trial` leases two /28s for such a trial and gives it a copy of the staged
  task (hard links to the same files, its own `task.toml` naming the two subnets, written as a new file: the staged original is
  never edited). The copies live next to the staged tasks (`<staged>.trials`, or `$OVERLAY_DIR`) so that they are hard links; a
  prebuilt verifier image is not rebuilt per rollout (no build or pull in the trial log). The subnet scan is cached for 15 s: it runs
  `docker network inspect` and `ip route` on the one event loop. Checked: main in `10.232.80.0/28`, verifier in `10.232.80.16/28`; both networks, the copy, the overlay and the
  leases are gone after the trial. `selection stage` stages these tasks with `verifier_subnet=True`.
- **The error policy is the runner's:** `override_error_policy` makes Harbor still grade after the four errors it may only have
  guessed (`NOT_VERIFIED`, tested equal to the runner's list).
- **A verifier that started and failed is reward 0 with `verifier_failed` 1, not a dropped rollout**, decided by state: Harbor keeps
  only the first exception of a trial and grades after agent errors, so the rule is "the verifier phase began (`result.verifier` has a
  start time) and there is no verifier result", whatever the first exception was (reward file missing or empty, unparseable, timeout, a
  failed download of its output or upload of the artifacts the agent controls). Dropping it would let a policy avoid the penalty by
  producing what crashes the verifier. Only a verifier container that could not be started (`EnvironmentStartTimeoutError`, "Docker
  compose command failed") stays unscored; infrastructure that looks like the policy's doing is what the 5% stop is for. The flags are
  read from the server's reward dict, which Harbor reads from the `reward.json` that `verify.py` writes (Harbor prefers it to
  `reward.txt`), never from the agent's transcript. **The evaluation runner
  does the opposite on purpose:** it reports `verifier_error` and does not score it, because measurement should not invent a
  zero while training should not reward crashing the verifier.
- **The verifier's flags** (`forbidden`: forbidden paths in the diff, reward 0; `suspicious`: suspicious added lines, reward
  unchanged; written by the task's `verify.py` in `reward.json` next to `reward`) are logged per rollout in
  `<out>/rollouts.jsonl` (`status`, `reward`, `forbidden`, `suspicious`, `verifier_failed`, `exit_code`, `task_index`, `error`; `status` is
  `graded`, `no_reward`, `create_failed`, `wait_failed`, `no_verify` (the capture was refused), `stale_adapter` (Qwen4 runs: the capture was refused and the rollout's findings record a 404 for a `trl-policy-v{N}` that `/v1/models` no longer lists (the OpenEnv server writes a `[WARN] model_not_served` finding from the capture proxy's log, `training/model_not_served.py`; a reset or no model call is not a 404), because TRL's weight sync unloads `v{N-max_staleness-1}` when it loads a new version; the trainer drops such a sample as stale anyway, so it is logged with its `model` and not counted as no verdict; a failure with the adapter still served, or an engine that cannot be asked, still counts) or `closed` (the trainer was stopping)), and in the
  screening rows. Training reward is `reward` alone.
- **Stop condition:** more than 5% of the last 50 rollouts with `verifier_failed` stops the run (`STOP_INFRA`): it can be the
  infrastructure as much as the policy.

## Running

Order and gates are in swe-grpo-run1.md. In short:

    selection pool ...                       # once per source; selections are hashed files
    selection stage --dataset gym.yaml --selection pool-swegym.json --dataset smith.yaml --selection pool-swesmith.json \
      --harness configs/harnesses/pi-reference.yaml --out $EXP/staged-pool     # needs prebuilt images (task #13)
    scripts/rl/serve_openenv.sh $EXP/staged-pool
    MODE=screen scripts/rl/run_grpo_swe.sh $EXP/staged-pool screen-pool        # writes $EXP/out/screen-pool.jsonl
    # another harness: SCREEN_HARNESS=opencode-v2 (an OpenEnv server and a staged directory of that harness; its rows carry `harness`; limits from HARNESS_AGENT_TIMEOUT_SEC / HARNESS_AGENT_STEP_LIMIT)
    selection band --dataset ... --split-file ... --pool pool-swegym.json --results $EXP/out/screen-pool.jsonl --out band-gym.json
    selection stage ... --out $EXP/staged-band && scripts/rl/serve_openenv.sh $EXP/staged-band
    scripts/rl/run_grpo_swe.sh $EXP/staged-band grpo-swe-run1

`run_grpo_swe.sh` keeps what the pilot proved: the wall limit runs inside the container (`timeout` as the entrypoint, `--init`) and a
host watchdog stops the container at the limit plus 300 s; `--security-opt no-new-privileges`; `HF_HUB_OFFLINE=1`; read-only
mounts; vLLM without dev routes. The trainer container uses the host network (vLLM is on loopback): that is not enforced to be
quiet. `LIMIT` (seconds, default `Run1.wall_limit_s` = 7200; the trainer stops itself, saves and writes its log 15 minutes before), `ATTEMPTS`
(default 3) and `CONCURRENCY` (screening, default 16, refused above 16) are environment variables. vLLM for training (S0 and S3), one command, with placeholders for what is specific to the host:

```bash
PORT=8110 BRIDGE=0 LORA_DIR=$EXP/out RENDER=<render node of an idle GPU> MODEL_DIR=<base model> VLLM_API_KEY=<key> \
scripts/serve_vllm_rocm.sh --enable-lora --max-lora-rank 32 --max-loras 4 --max-model-len 65536 \
  --attention-backend ROCM_AITER_FA \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --logprobs-mode processed_logprobs
```

`--logprobs-mode processed_logprobs` is not vLLM's default (`raw_logprobs`, checked in the 0.33 image: `--logprobs-mode` takes `raw_logits`,
`raw_logprobs`, `processed_logits` or `processed_logprobs`); the trainer's `SERVER_INFO` states it, so the engine must be started with it. If hot-loading
an adapter or the logprob gate fails with MTP, serve without the `--speculative-config` line (FA only) and repeat S0. The trainer writes adapters to
`/adapters/<name>`, which vLLM sees at the same path.

Repeated flags follow argparse: the last one wins (`serve_vllm_rocm.sh` sets `--max-model-len 131072`, the command above appends 65536), and the engine check reads the last. Before training, `run_grpo_swe.sh` reads the engine (`ENGINE_NAME`, default `agentlab-vllm`) with `docker inspect`, writes its image, entrypoint, arguments and render
nodes (not its environment or mounts; the value of any flag with `key` or `token` in its name is hidden) to `$EXP/out/<name>/serving.json`, and refuses the run if the arguments lack the flags above or `--enable-lora`. It also refuses an engine that already serves a `trl-policy-*` adapter (restart the engine between runs: vLLM does not load a name twice) and a
`TRAIN_RENDER` that holds 1 GB of VRAM or more, or that is the engine's GPU. `MAX_CONCURRENT_ROLLOUTS=<n>` lowers the rollouts in flight (default 16, never raised); S0 decides `n`,
which goes to `plan.json` with the other overrides. `GRAD_ACCUM=<1..8>` sets the micro-batches per optimiser step (see "Why S3 ran one group at a time"). An S3 run (no `SMOKE=1`) must set `S0_PLAN=<S0's plan.json>` and the same `n` in `MAX_CONCURRENT_ROLLOUTS` (even when S0 kept 16, so it is set on purpose); the script refuses it otherwise.

After the S0 smoke, `scripts/rl/s0_gate.py $EXP/out/<name> --adapter <served adapter name> --url http://127.0.0.1:8110` (the adapter name is required: the name the trainer's hot-load published) checks the trainer's `log_history.json` and the engine: every logged step
has a finite `loss`, `sampling/sampling_logp_difference/mean` at most 0.02 and `sampling/importance_sampling_ratio/max` at most 10; `/v1/models` lists the policy
adapter and one request with it returns (hot-load with the engine's settings). It exits non-zero on any failure and prints each one. **Restart the engine before re-running S0**: adapters loaded by the first attempt stay loaded under their names and a re-run could pass on them.

## Joint runs (Pi and OpenCode in one GRPO run)

One LoRA, rollouts of two harnesses, groups per (task, harness). Off unless `JOINT_HARNESSES` is set; without it the run is the Pi-only run above, unchanged.

- Servers: one OpenEnv server and one staged directory per harness (a staged task has one image, hence one harness). Pi is the script's own `OPENENV_URL STAGED` argument; the others are `JOINT_HARNESSES="opencode-v2=http://127.0.0.1:8201|<staged dir as served>"` (space-separated `name=url|split`). Start the second server with `ENV_PORT`, `CAPTURE_PORT` and `ENABLE_OPENCODE_V2=1`.
- Rows: two per task, whose prompt starts with `[harness:NAME]`. TRL sends the session factory only the prompt, so `training/joint.py` strips the tag before the instruction lookup and routes to that harness's factory. Nothing depends on TRL's group counter, so a resumed run routes the same way. A TRL group is one row repeated: one harness per group, advantage standardised within it.
- Ratio: `HARNESS_SHARES="pi=1 opencode-v2=1"` is the share of groups (default equal; the harness with fewer rows sets the scale, so with equal shares and unequal task counts, say 39 and 20, both keep 20 and the rest are dropped with a warning, and `plan.json` `kept_tasks` lists the kept `task_index` per harness; a lighter share gets a seeded subset of its tasks, the order is a deterministic weighted round-robin). Per step, `harness_steps.jsonl` in the output directory (and the log) gives samples and trainable tokens per harness and their shares; compare the token share with the sample share, since a slower harness uses more of each.
- Per harness: `HARNESS_AGENT_TIMEOUT_SEC`, `HARNESS_AGENT_STEP_LIMIT` (default `Run1`), and the stop windows `HARNESS_STOP_WINDOW`, `HARNESS_NO_VERDICT_LIMIT`, `HARNESS_VERIFIER_FAILED_LIMIT` (default 50, 0.2, 0.05), all `name=value` lists. The median-duration stop (Amendment 10, for every run) is per harness in a joint run: the median agent `wall_s` from `rollouts.jsonl` over its last `duration_window * num_generations` rollouts against half of that harness's own timeout, not the median of TRL's `rollout/duration_s` (a tail measure of a step, which includes teardown and queueing). `plan.json` names the rule (`duration_rule`). `rollouts.jsonl` rows carry `harness` and `tokens`; a rollout with 0 tokens (the agent never called the model) is status `no_model_calls` and counts in its harness's no-verdict window, and its reward is None (TRL leaves it out of the group mean and std), not as a graded sample (`harness_steps.jsonl` counts them per harness). In practice a rollout whose agent made no model call usually ends as `no_verify` when the agent exits non-zero (the capture has the FATAL finding `no_turns`, so TRL drops it); with exit 0 and a FATAL finding TRL stops the rollout worker (`openenv_harness.py:288`), not as `no_model_calls`, which covers the rarer case where the capture is accepted; `plan.json` lists the harnesses.

## Why S3 ran one group at a time (token-budget gate)

TRL's async trainer does not count "steps ahead". The generator starts a new group of `num_generations` rollouts only when

    produced_tokens + rollouts_in_flight * mean_tokens_per_rollout  <  consumed_tokens + lookahead
    lookahead = max(max_staleness, 1) * gradient_accumulation_steps * num_processes * token_budget

`token_budget` defaults to the engine's `--max-model-len` (65536). The check runs only at the start of a group, and a group is
scored only when its slowest rollout ends. `max_staleness` is a separate rule: a sample whose policy is more than
`max_staleness` optimiser steps older than the trainer's is dropped when the trainer takes it. The log line "generation is max_staleness steps
ahead" is printed whenever fewer than `max_concurrent_rollouts` are in flight, whatever the cause.

S3 (2026-12-03, `max_staleness=1`, GA 1): lookahead was 1 * 1 * 65536 = 65,536 tokens, but one group is 8 rollouts of about 25k tokens, 200k.
So a second group never started: 8 rollouts were in flight, not 16, and the trainer waited 183 to 1256 s for each group (`qsize=0`). A
group's 8 samples took 3 to 4 steps to consume (2 to 3 samples fit one 65536-token row), so the last ones were 2 versions old and were dropped
(about 19 of 56 samples). A group whose rewards were all equal gave no sample and no tokens. Result: 8 steps in 56 minutes.

`INIT_ADAPTER=<host directory of a LoRA>` starts from that adapter instead of a fresh one (S3c, plan Amendment 10): mounted read-only at `/init-adapter`, checked against the plan's rank, alpha and targets, copied into the trainable adapter before step 1 and compared tensor by tensor (a mismatch stops the run), recorded in `plan.json` with the sha1 of the weights; TRL's cold sync serves the same weights at step 0 as `trl-policy-v1`. An S3c run (no `SMOKE=1`) must set the same `INIT_ADAPTER` as its S0: `run_grpo_swe.sh` refuses it unless the sha1 of the weights equals `init_adapter.sha1` in `S0_PLAN` (and refuses an `INIT_ADAPTER` after an S0 from a fresh LoRA). The duration stop reads the agent's own time (median `wall_s` of the last 24 rollouts above half the agent timeout), not TRL's `rollout/duration_s`; `overhead_s` and `close_s` are logged, not a stop. `PI_MAX_OUTPUT_TOKENS=<n>` (one knob for `serve_openenv.sh`: the server's `--max-output-tokens`, default 4096, and, read by `serve_openenv.py`, Pi's per-turn output budget (`maxTokens` in the sandbox's `models.json`; OpenEnv writes none, so Pi uses 4096 and cuts long turns); unset: 4096 for both, as before.`SCREEN_MODEL=<module>` makes `MODE=screen` screen a served LoRA module (for example `pi-adapted`) instead of the base model.
`GRAD_ACCUM=<1..8>` sets `gradient_accumulation_steps` (default 1, the pre-registered value; allowed without `SMOKE=1`; written to
`plan.json` under `plan` and `overrides`). The formula above is only the first lookahead. **After every optimiser step TRL resets it to
`max(max_staleness, 1)` times the tokens that step consumed** (`async_grpo_trainer.py`, end of `training_step`), which is `GRAD_ACCUM` rows
filled to about 0.7 to 0.8 of 65,536 (S3's `batch/row_fill_frac`). So GA 4 is about 190k to 210k, roughly one group (200k): the second group
starts only when the queue has been drained a little, and 1 to 2 groups run. GA 6 is about 290k to 315k: group A in flight is 200k, so B starts;
with both in flight the estimate is 400k and a third waits, which is 16 rollouts. One step is then 6 micro-batches (about one and a half groups of
samples), each still at most 65,536 tokens, so memory per micro-batch is unchanged. If the mean tokens per rollout rises above about 36k, GA 6
blocks the second group too: use 8.

The trainer logs `rollouts in flight between the end of step 1 and the end of step 3` once, when step 4 ends or 460 s after step 3 ends, whichever
comes first, so that the rollouts still running at the end of step 3 are counted (a warning when the peak is below 12), and `scripts/rl/concurrency_check.py $EXP/out/<name>` prints the same afterwards: the **peak** number of rollouts in flight, with the
mean beside it. Each rollout in `rollouts.jsonl` ran from `time - wall_s` to `time`; the step end times come from `step_times.jsonl`
(`end_time` per step, epoch seconds). Step 1 is left out because it runs on the larger initial allowance. The script exits 1 when the peak is below 12 (Amendment 8:
restart once with `GRAD_ACCUM=8`; S3b starts at 6) and exits 2 when `plan.json`, `step_times.jsonl` or `rollouts.jsonl` cannot be read or the run has
not reached step 3; it takes the plan, including `max_concurrent_rollouts`, from `plan.json`, never from the defaults. TRL's `rollout/concurrency`
is not usable here: it is sampled after a group finishes, when nothing is running, so it reads 0.0 or is absent in S0 and S3. S3's first steps ran about 3 in flight on average. Also watch `sample/dropped_stale_count` (near 0) and `batch/samples_per_row`. Raising `max_staleness`
instead also raises the lookahead, but it needs `--max-loras` of `max_staleness + 2` on the engine (the run script requires 4) and accepts samples up to that
many versions old.

## What S3 logs besides the trainer's own log

- `out/<name>/rollouts.jsonl` has one row per rollout. Besides the reward and the verifier's flags it says **why the agent stopped** (`ended_on`): `agent_timeout`, `context_limit` (vLLM answered 400 because the prompt plus the output exceeded the
  served context; OpenEnv's capture proxy ends the rollout with a budget stop and records `context_budget_exhausted`, and Harbor grades what the agent had done), `call_limit` (the model-call budget: a budget stop, or as many turns as the limit), `agent_error` or `done`, with `n_turns`,
  `budget_stops` and `wall_s` from the same result. It is read from OpenEnv's rollout result by the exception type and the fixed beginnings of OpenEnv's own findings, never from text the agent could have written; logging a step cannot stop a run (an error there is logged and ignored).
- Each row also has `dispatch` (seconds since the epoch, taken when the factory is asked for the rollout's session, before the sandbox is started), `close_s` (how long closing
  the session took: the sandbox teardown) and, when the result carries a `wall_s`, `overhead_s` = (`time` - `dispatch`) - `wall_s`. The row is **written when the session has been closed**, so `time`
  is after the teardown; the ledger still counts the verdict at `verify`, so no stop rule waits for it. A rollout whose session is never closed has a verdict but no row.
  `overhead_s` therefore covers: the sandbox start-up (counted from before the session exists), whatever the server's own clock inside the rollout body did not (admission, the verifier's
  start-up, collecting the result) and the teardown (`close_s`). It does **not** cover the short gap between TRL creating the rollout's task and our factory being called, or TRL's own
  work after our `close` returns, so it is a little below TRL's `rollout/duration_s` minus `wall_s`. A negative `overhead_s` means the dispatch time is wrong. It changes no rule.
  Because `time` is written after the teardown, an in-flight count built from these rows should take `dispatch` as a rollout's start and `time - close_s` as its end (the peak check of `scripts/rl/concurrency_check.py` still reads `time - wall_s`, the agent's own interval).
- The duration stop reads TRL's `rollout/duration_s`, which is **per rollout**, measured from the moment the trainer dispatched it to the moment it got the result, but **logged as a gauge: the mean of the rollouts that finished in that logging window**, not a median and not a group value. The stop takes the median of the
  last three logged values. In S3b that was 238, 614 and 771 s for steps 2, 4 and 5 against a `wall_s` median of 256 s, so the stop reads a larger and noisier number than `wall_s`.
- After every optimiser step the trainer logs `step N: step_s=... median_so_far=...` (the step time includes the wait for rollouts), a warning when a step takes more than twice the median of the steps before it (log only, never a stop), and
  how the rollouts so far ended; `out/<name>/step_times.jsonl` keeps one line per step with the same counts.
- When the trainer container has ended, `run_grpo_swe.sh` (MODE=train) can stop what the run used: `STOP_SERVICES=1` stops the engine container `ENGINE_NAME` by name and the OpenEnv server whose PID is in the file `OPENENV_PID_FILE` (optional; set `OPENENV_PID_FILE=<path>` in the environment of `serve_openenv.sh`, which writes its own PID there just before its `exec` (the exec keeps the PID; `$!` of a backgrounded `setsid` can be a dead parent). The PID is signalled only if it is above 1, it is the current user's, and its command line is an interpreter (python, bash, sh, setsid, env) running `serve_openenv.sh` or `serve_openenv.py`, which is what the script's `exec python -I serve_openenv.py` leaves; `tail serve_openenv.log` does not match). It works when the trainer finished, failed, was stopped or the script got TERM/INT/HUP, and not when the run was refused before the container existed or `docker run` itself failed. Unset, both are kept, because S0 to S3 reuse one engine. A `run-end` line (time, container, exit code, what happened to the engine and OpenEnv) goes to the log and to `out/<name>/run-end.log`. The q4-r1 launch command of Amendment 15 sets `STOP_SERVICES=1`.
- A Qwen4 run (`AGENTLAB_MODEL=Qwen/Qwen4-35B-A3B`) without `SMOKE=1` (Amendment 15, q4-r1) may set `MAX_STEPS` up to 24 and `LIMIT` up to 16200; it still needs `S0_PLAN` and the S0 concurrency. For Qwen4 the plan saves every 10 steps, stops when `importance_sampling_ratio/max` is above 100 or `sampling_logp_difference/mean` is above 2F for 2 steps in a row (F comes from `SAMPLING_FLOOR`, which a Qwen4 run without `SMOKE=1` must set: the measured floor is used when it differs from 0.07 by more than 20%, else 0.07, the same `effective_floor` as `s0_gate.py`, and the log prints which; q4-r1 sets 0.0905, so 2F = 0.181; the limit 2F is written to `plan.json` as `logp_gap_limit`), and the duration stop looks at the last 48 rollouts (6 groups). Qwen3.8 keeps its own limits (importance ratio 20, 24 rollouts).
- Every `log_history.json` entry also carries `perf/max_memory_allocated_gb` and `perf/max_memory_reserved_gb` (10^9 bytes): the GPU memory peak of that log's interval, reset after each log. The first interval includes the transient of the model load (and, for Qwen4, the FP8 dequantization), so read the later entries for the steady peak.

## Training Qwen4-35B-A3B (dense approximation)

Unverified end to end: no training step has run yet. `AGENTLAB_MODEL=Qwen/Qwen4-35B-A3B` switches `run_grpo_swe.sh`, `serve_openenv.sh` and `serve_vllm_rocm.sh`
to Qwen4-35B-A3B (a mixture of experts with 3B active parameters, 10 sparse-attention and 30 gated-DeltaNet layers); unset, everything stays as it was.

- **Plan.** `Run1` with `model`, `lora_targets` (full-attention q/k/v/o, linear-attention `in_proj_qkv`/`in_proj_z`/`out_proj`, the shared expert's
  gate/up/down; not the routed experts, the router, the indexer or the vision tower), `max_context` 32768, no required `--attention-backend` and `--trust-remote-code`.
  The engine needs `--trust-remote-code`, the `qwen4` tool-call and reasoning parsers and `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` (set by `LORA_DIR`).
- **Image.** `scripts/rl/Dockerfile.trainer-qwen4` adds transformers 5.27.0; the trainer runs with `USE_HUB_KERNELS=NO`.
- **Sparse attention.** Tree packing attends along each sample's own path with a varlen kernel that takes neither a mask nor indices, so the sparse-attention
  indexer's selection would be computed (over the packed row as one sequence) and thrown away. `training/qwen4_patch.py` skips the indexer in a tree-packed
  forward, so those layers attend densely. At most 2048 tokens per query the two are the same function; above that the trainer sees
  a different attention than the engine samples with. Measured on sampled tokens (mean |log-prob difference| to the engine, one model, one set of
  sequences): at 8k tokens 0.065 sparse and 0.076 dense, at 32k 0.066 and 0.105, against 0.063 and 0.069 between the engine's own prefill and decode
  (its sparse selection is not deterministic above 2048 tokens). A gate of 0.02 on this number cannot be met by any implementation, so Qwen4 needs a gate derived from that floor.
- **Per-layer embedding.** TRL's tree convolution ignores a dilation, so the patch runs this layer's convolution along the sample's tree path with its
  own dilation. Its n-gram context (2 previous ids) at the first tokens of a segment still comes from the neighbouring segment of the packed row;
  `Stats` counts these tokens and the trainer logs the count.

## RFT data

`scripts/rl/rft/rft_data.py` turns solved Pi trajectories into the dataset of a rejection-sampling fine-tuning (RFT) arm: token ids of the whole
chat as the engine saw it, with a mask that is 1 only on the model's own tokens. It needs no GPU and no network; `verify` and `check` need
`transformers` and the model's tokenizer (the trainer image has both). The rule is Amendment 20 (b) of `docs/plans/swe-grpo-run1.md`
(`--profile qwen4`, the default); `--profile rft1` is the Qwen3.8 variant (`enable_thinking` off, completion tolerance -1 to 2, none of the
filters added in Amendment 20).

Input is a directory of Harbor trial directories and a `manifest.tsv` (trial, task, source, model_calls, prompt_tokens, completion_tokens, trajectory_sha256).
Every path, task list and model directory is an argument; nothing is read from the environment.

```bash
rft_data.py select --transcripts TRIALS --out candidates.jsonl --report candidates_report.json \
    --exclude final-evaluation=eval_ids.txt --exclude dev=dev_ids.txt --exclude-repo SOME_REPO --allowed training_ids.txt \
    [--ledger "attempt 2=run2/rollouts.jsonl" --ledger-tasks staged/index.json]
rft_data.py verify --model-dir MODEL --transcripts TRIALS --candidates candidates.jsonl --out verified.jsonl --workers 8 --trust-remote-code
rft_data.py build  --verified verified.jsonl --report candidates_report.json --out-dir out   # rft_data.jsonl, rft_selection.json
rft_data.py check  --data out/rft_data.jsonl --report candidates_report.json --model-dir MODEL --trust-remote-code
```

- **select** keeps a trajectory if the reward is 1 and valid, there is no `forbidden` or `suspicious` flag, the agent had no exception other than a
  timeout after a graded pass, no model call ended in an error, there is no compaction step, and (when a ledger is given) its ledger row, matched by task
  and finish time, is `graded`. A task in an exclusion list (one id per line; ids are compared after dropping the prefix and turning `.` into `-`),
  a repository named by `--exclude-repo` or a task outside `--allowed` is rejected, and the manifest's tasks that are in an exclusion list are reported (that list is expected to be non-empty). Profile `qwen4` refuses to run without `--exclude` or `--allowed`. What must be empty is the overlap of the *selection* with the exclusion lists: `build` and `check` stop with an error if a dataset task is in them.
- **verify** re-renders each Pi session (system prompt and tool schemas are in the session log) with the chat template and the switch the engine
  served, and checks every assistant turn: the prompt has the engine's exact input token count, the completion's count differs from the engine's by at most 2,
  and every render is a prefix of the last, so one sequence carries the trajectory. `--drop-synthetic-tail` (sensitivity only) removes the message the
  proxy writes when its budget ends, which has no usage and is not a model sample.
- **build** keeps at most `--cap` (4) trajectories per task, fewest model calls first, then fewest tokens, none above `--max-tokens` (32768), and, with `--max-model-calls N` (default: no limit), none with more than N model calls (dropped before the cap; the limit and the count removed go into `rft_selection.json`), writes
  `rft_data.jsonl` (`input_ids`, `completion_mask`, `trained_spans`, the trial and its source) and `rft_selection.json` (per-task counts, source split,
  rejection reasons with counts, per-turn exactness, the sha1 of the dataset). It exits 2 below the floor (100 trajectories, 30 tasks by default).
  Rows are in task order, so the same input gives the same file byte for byte.
- **check** reads the dataset again without rendering it: masks hold only 0 and 1 and equal their spans, every row has a span, each span ends in the stop token, the first token is never trained, no row is over `--max-tokens`, no task is in the exclusion lists of the `select` report. It does not repeat the re-tokenisation check; `build` also stops if `verify` ran with another `--profile` than `select`.

The repo build reproduces the q4-rft1 dataset row for row (147 rows, 48 tasks; the sha1 of the sorted rows matches, `7a489909...`); the file order differs from the one used for training, so a retrain shuffles differently.

`tests/test_rft_data.py` covers the selection order and cap, the filters and exclusions, the span and mask logic and the prefix and tolerance
checks with a toy chat template; the real tokenizer path is exercised only when run on data.

## RFT training

`scripts/rl/rft/train_rft.py` fine-tunes a LoRA on selected solved trajectories (rejection-sampling fine-tuning, supervised, no rollouts), one GPU in the
trainer image, no network. `scripts/rl/rft/run_rft.sh` starts it in a container. Data rows hold `input_ids`, `trained_spans` (the model's own tokens)
and `n_tokens`; the loss is the next-token cross-entropy on those tokens only (TRL `SFTTrainer`, `completion_only_loss`).

```bash
MODEL_DIR=/path/to/model RFT_DATA=/path/to/rft_data.jsonl TRAIN_RENDER=renderD128 SMOKE=1 scripts/rl/rft/run_rft.sh   # smoke first
MODEL_DIR=/path/to/model RFT_DATA=/path/to/rft_data.jsonl TRAIN_RENDER=renderD128 scripts/rl/rft/run_rft.sh           # full run
```

Output goes to `$OUT_ROOT/$NAME` (default `runs/rft/rft`, `-smoke` for the smoke). `DRY_RUN=1` prints the run record and the docker command and starts nothing.
Defaults are the frozen configuration of the Qwen4 run: LR 1e-4 cosine with 3 warm-up steps, 2 epochs, 8 trajectories per step, at most 32,768 tokens,
seed 0, wall limit 10,800 s (`LR`, `EPOCHS`, `BATCH`, `MAX_TOKENS`, `WARMUP`, `SEED`, `WALL_S`). `ALLOWED_RENDERS` restricts the render node (set it on a shared host: the idle check alone does not keep a run off a GPU someone is about to use, and the script warns when it is empty),
`INIT_ADAPTER` (with `EXPECT_ADAPTER_SHA1`) starts from an existing LoRA instead of a fresh one.

- **Qwen4-35B-A3B.** A fresh LoRA (rank 32, alpha 64, `QWEN4_LORA_TARGETS`) on the bf16-dequantised model, loaded as in the GRPO trainer. TRL's `SFTTrainer`
  has no tree packing and Qwen4 refuses `flash_attention_2`, so the script runs plain sequences with `sdpa` and makes the sparse-attention indexer return
  nothing: dense causal attention, the approximation of the section above, applied to every forward.
- **Safeguards.** The GPU must be idle (under 1 GB of VRAM); an existing `final/` is never overwritten and a non-empty output directory is refused; `run.json`
  records the config, the image id, the source commit and the sha1 of the data, the selection, both scripts and the Qwen4 patch.
- **Smoke** (`SMOKE=1`: the longest trajectory, one optimiser step, warm-up 0 because with warm-up the only update has learning rate 0 and `lora_B` stays 0).
  It fails loudly on: peak memory not logged, a non-finite loss, the patch line `qwen4 tree-packing patches applied` missing, attention not dense, no
  `lora_B` non-zero after the step, the step-0 NLL missing, collator labels differing from the completion mask, or any module or parameter off the GPU
  (`device_map="auto"` offloads silently when a model does not fit; `device_map.json` records the placement).
- **Full run.** Logs the mean NLL of the first batch before any update (`step0_nll.json`), loss, gradient norm and memory per step (`metrics.jsonl`), and writes
  `result.json`. It stops on a non-finite loss or gradient norm, a gradient norm above 50 for 3 steps in a row, or the wall limit (`stopped.json`, no `final/`).
  `final/` is the result; no intermediate checkpoint is kept.
- **Tested** (`tests/test_rft_train.py`, CPU): the completion mask and the labels the collator must keep, the stop rules, the step-0 NLL, the device-placement check, the run
  record, and `run_rft.sh` with a stand-in `docker` (dry run, smoke arguments, the refusals). The model, the memory and the step time are not: only a run shows them.

## What is tested

`tests/test_selection.py` (sampling, hashing, split checks, band rule, staging and its refusals, the command line, on small fixtures),
`tests/test_grpo_plan.py` (reward, pre-registered values, the stop rules including time and the no-verdict ledger, the container scripts compile
and import only names that exist, the shell scripts parse and keep the safeguards, the S0 gate and the engine checks), `tests/test_serve_args.py` (the env server's bind address and
the refused options, the egress probe against a local server), `tests/test_images.py` (staging with `allowed_hosts`), `tests/test_rft_data.py` (the RFT data pipeline on toy sessions). Dry runs on the real data (no
model): the validation selections and dataset configs, the two pools, and `stage` of both pools (140 tasks, 17 MB, after the amendment of the plans) all work.
Config validity of `AsyncGRPOConfig(**Run1().trl_args())` was checked inside the trainer image on CPU. Everything that needs a
GPU, vLLM or a sandbox running a rollout is untested.
