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
| Training | `scripts/rl/run_grpo_swe.sh` (`grpo_swe.py`) | trainer image, GPU amd-smi 4, vLLM on GPU 5 |

## Task samples

A split file (`agentlab split`) says which repositories are train and which are validation. `selection` turns it into hashed,
reproducible task lists:

    python -m agent_harness_lab.training.selection eval --dataset configs/datasets/swegym-train.yaml \
      --split-file $SPLITS/swegym-train-seed20261202-f0.1.json --part validation --seed 20261202 \
      --out selections/eval-swegym.json --out-dataset configs/datasets/swegym-val-eval.yaml

- `eval` and `pool` order each repository's tasks by `sha256("<seed>:<task id>")` and take `--per-repo` of them (and `--max-repos`
  repositories, ordered by the same hash of the name). `eval` can also write a dataset config (`task_names` plus the pinned
  `tasks_hash`) that `agentlab eval` accepts. The split file must be of the dataset in the config (name and `tasks_hash`).
- `band` reads screening `results.jsonl` files and keeps the pool tasks solved sometimes but not always (`--min-graded`, default 3), and checks that the pool came from the same split file.
- `stage` writes `NNNN__<task id>` directories in selection order, each task with `[environment] network_mode = "allowlist"` and
  the allowed host (default 172.17.0.1; `--host` replaces it), without `solution/`, optionally from prebuilt images (`--harness`). It accepts several
  `--dataset`/`--selection` pairs, refuses validation selections unless `--allow-validation`, and checks each selection against its dataset config's name
  and `tasks_hash`. A task with its own network keys or a compose file is refused.
- The two validation configs and the selections of the plan are in `configs/datasets/swe*-val-eval.yaml` and in the experiment
  directory `rl/grpo-swe/selections/`. They reproduce byte for byte from the split files.

## The OpenEnv server and the sandbox network

OpenEnv 0.14.0 depends on Harbor 0.25.0, which has no network policy, so the evaluation guide's `inference_only` cannot be applied
through it. The server therefore runs in a venv where `harbor==0.27.0` replaces it:

    uv venv --python 3.12 $VENV && . $VENV/bin/activate
    uv pip install "openenv[harbor]==0.14.0" && uv pip install "harbor==0.27.0"

`uv pip check` then reports one conflict (`fastmcp` 4 against OpenEnv's `<4`); it does not matter for the parts used here, which
are checked: `openenv.harbor.rollout.build_trial_config` builds a 0.27.0 `TrialConfig` and `Trial.create` accepts it, the trial
network plan of a staged task is the allowlist `[172.17.0.1]` for setup, agent and verifier, and `serve_openenv.py`'s wrapper gives
Pi `skip_install=True` (`InterceptPi`). Not checked: a complete rollout and the server's start-up against a live vLLM.

`serve_openenv.py` is the pilot's bridge wrapper plus that: the **env server (:8200, task API, rollouts with any `llm_url`, the task
browser that reads staged `tests/`) listens on 127.0.0.1 only**, because the trainer and the screener are on the host network
and a sandbox must not reach it; the capture proxy (:8300) is the only listener on the Docker bridge; nothing listens on 0.0.0.0;
`--expose` other than `direct` and any `--host` are refused (`training/serve_args.py`, tested; the wrapper was also run against
the real OpenEnv: its `openenv` argv has `--host 127.0.0.1` and a listener that asks for 0.0.0.0 gets the bridge address).
Staged copies have no `solution/`. Environment: `OPENENV_HARBOR_AGENT_VERSIONS='{"pi": "1.5.2"}'` and `OPENENV_LLM_API_KEY`
(the endpoint key; without it OpenEnv's probe of vLLM gets a 401). Restart the server after a failed probe: it caches the tier.

### What a sandbox can reach (measured 2026-12-02, Harbor 0.27.0, docker)

`scripts/rl/egress_probe.py` run in a sandbox, agent phase and verifier phase alike: pypi.org and github.com fail. The allowlist
is the address 172.17.0.1, not a port, and the egress sidecar decides on the HTTP `Host` (or TLS name) of the first bytes after it
accepted the connect (so a connect always "succeeds"):

| From a sandbox | Result |
|---|---|
| HTTP to a listener bound to 172.17.0.1 | answered |
| HTTP to a listener bound to 0.0.0.0, via 172.17.0.1 | **answered** |
| HTTP to a listener bound to 127.0.0.1 (where the env server is), via 172.17.0.1 | no answer |
| HTTP to a closed port of 172.17.0.1 | no answer |
| 127.0.0.1 inside the sandbox | its own loopback, refused |

So everything on the host bound to 0.0.0.0 or 172.17.0.1 is reachable over HTTP from every sandbox, in training and in the `inference_only`
evaluations alike. On this host that was (2026-12-02, `ss -ltn`): 172.17.0.1: 8100 (monitoring proxy). 0.0.0.0 and [::]: 22, 80, 111, 443,
4000, 5000, 5433, 6333, 6334, 6379, 8081, 8181, 8500, 8600, 8813, 8902, 8903, 9010, 9011, 15432, 16333, 16479, 18002, 18303, 18403, 19100,
21200, 23306, 26379, 29000, 29001, 29380-29385, 29443. Not closed by anything in this repository; a host firewall rule on
`docker0` for those ports would close it. The measurement used throwaway listeners on 8101 and 8102; an earlier draft of the probe also sent one connect and one request each to port 22 and to the monitoring proxy on 8100, and nothing else.

## Running

Order and gates are in swe-grpo-run1.md. In short:

    selection pool ...                       # once per source; selections are hashed files
    selection stage --dataset gym.yaml --selection pool-swegym.json --dataset smith.yaml --selection pool-swesmith.json \
      --harness configs/harnesses/pi-reference.yaml --out $EXP/staged-pool     # needs prebuilt images (task #13)
    scripts/rl/serve_openenv.sh $EXP/staged-pool
    MODE=screen scripts/rl/run_grpo_swe.sh $EXP/staged-pool screen-pool        # writes $EXP/out/screen-pool.jsonl
    selection band --dataset ... --split-file ... --pool pool-swegym.json --results $EXP/out/screen-pool.jsonl --out band-gym.json
    selection stage ... --out $EXP/staged-band && scripts/rl/serve_openenv.sh $EXP/staged-band
    scripts/rl/run_grpo_swe.sh $EXP/staged-band grpo-swe-run1

`run_grpo_swe.sh` keeps what the pilot proved: the wall limit runs inside the container (`timeout` as the entrypoint, `--init`) and a
host watchdog stops the container at the limit plus 300 s; `--security-opt no-new-privileges`; `HF_HUB_OFFLINE=1`; read-only
mounts; vLLM without dev routes. The trainer container uses the host network (vLLM is on loopback): that is not enforced to be
quiet. `LIMIT` (seconds, default `Run1.wall_limit_s` = 7200; the trainer stops itself, saves and writes its log 15 minutes before), `ATTEMPTS`
(default 3) and `CONCURRENCY` (screening, default 16, refused above 16) are environment variables. vLLM for training: `LORA_DIR=$EXP/out BRIDGE=0
scripts/serve_vllm_rocm.sh ... --enable-lora --max-lora-rank 32 --max-loras 4 --max-model-len 65536`; the trainer writes adapters to `/adapters/<name>`, which
vLLM sees at the same path.

## What is tested

`tests/test_selection.py` (sampling, hashing, split checks, band rule, staging and its refusals, the command line, on small fixtures),
`tests/test_grpo_plan.py` (reward, pre-registered values, the stop rules including time and the no-verdict ledger, the container scripts compile
and import only names that exist, the shell scripts parse and keep the safeguards), `tests/test_serve_args.py` (the env server's bind address and
the refused options, the egress probe against a local server), `tests/test_images.py` (staging with `allowed_hosts`). Dry runs on the real data (no
model): the validation selections and dataset configs, the two pools, and `stage` of both pools (160 tasks, 20 MB) all work.
Config validity of `AsyncGRPOConfig(**Run1().trl_args())` was checked inside the trainer image on CPU. Everything that needs a
GPU, vLLM or a sandbox running a rollout is untested.
