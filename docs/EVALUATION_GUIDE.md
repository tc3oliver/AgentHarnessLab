# Evaluating Pi and OpenCode on a real endpoint

Status: Qwen3.8-27B was run on the smoke tasks with Pi 1.5.2 and OpenCode 2.2.7
([report](reports/overnight-development.md)). These runs check the pipeline; they are not a benchmark.

## Before you start

1. **An endpoint you may use.** Never point an evaluation at a production server: agents issue many long requests
   and change its cache and latency. Use dedicated GPUs, and check that they are free first.
   Pick an idle GPU (`rocm-smi --showuse --showmemuse`) and pass its render node as `RENDER` to `scripts/serve_vllm_rocm.sh`.
2. Harbor in the version the config names: `uv sync --extra harbor` for 0.25.0, or any other environment through
   `runner.command`.
3. Docker. Without [prebuilt images](HARNESS_IMAGES.md) every trial downloads and installs the harness.

## Sandbox network

`runner.sandbox_network` decides what a trial's sandbox can reach. It is written to the run manifest
(`runtime.sandbox_network` and the config) and defaults to `inference_only`. A manifest from before the option counts as `open`.

- `inference_only`: every task is staged with `[environment] network_mode = "allowlist"` and the job allows one host,
  the one in `inference.agent_base_url` (or `base_url`), or, when that is an IPv4 address, a forwarder for its one port (below). Harbor 0.27.0 applies the baseline to the agent and to the verifier, so
  the network is never reopened and a process the agent leaves running cannot fetch anything during grading. PyPI, GitHub
  and the rest of the internet are unreachable, so an agent cannot download the upstream source or fix of a task (some
  devbench trials did this before the option existed). Needs Harbor 0.27.0 and docker's egress sidecar (an extra container with
  `NET_ADMIN` and `NET_RAW`, not privileged; Harbor builds it on first use). Harbor refuses a trial whose environment cannot
  enforce an allowlist; it is not a guarantee beyond what is listed below.
- `open`: no restriction. Required for Harbor 0.25.0, which cannot restrict the network.

Checked before the run starts: a task that sets any network key in `task.toml` (`network_mode`, `allowed_hosts`,
`allow_internet`, in any section), has a compose file or a separate verifier environment (`[verifier.environment]`,
`verifier.environment_mode`, which would not inherit the allowlist) is refused, as is a `Dockerfile` or compose file in `tests/`
(Harbor would build the verifier from it, with whatever network it asks for), in every mode, and so is a harness that installs itself
(`pi`, `opencode` without `runner.prebuilt`), because the install needs the network. The task verifiers must not need it
either; the devbench ones do not.

Staged copies of the tasks (including `tests/` and `solution/`, which Harbor needs at trial time) are in
`<run>/harbor/tasks/<harness>/<dataset>/<task>`, one per harness, dataset and task, shared by all attempts and concurrent trials. The agent never sees them.

When the endpoint is an IPv4 address (the docker gateway, say `http://172.17.0.1:8100/v1`), the sidecar would allow every
port of that address, because it filters by address. So the allowlist names a forwarder instead of the host: the trial's
compose overlay (which we generate, one per trial, never from a task) adds a service `ahl-inference-fwd` to the trial
network, `inference.agent_base_url` is rewritten to `http://ahl-inference-fwd:<port>/...` for the agent, and the job allows
only `ahl-inference-fwd`. The forwarder is the sidecar's own image (already on the host, nothing is pulled) running
`gost -L tcp://:<port>/<ip>:<port>`: one fixed upstream, `cap_drop: ALL`, read-only filesystem,
`no-new-privileges`, 128 MB, 64 pids, not privileged. It is on the trial network but outside the sidecar's network
namespace, so the sandbox can open connections to it and nothing else about it. The sandbox gets no extra capability; the
sidecar still has `NET_ADMIN` and `NET_RAW` and nothing more. Nothing on the host changes (no iptables or nft rule, no
daemon setting, no interface). The address endpoint must be `http://`: a certificate cannot name the forwarder, so
`https://` with an address is refused before the run starts. The forwarder is restarted if it dies (`restart:
unless-stopped`), and its name is not one a host search domain would plausibly resolve.

Tested with Harbor 0.27.0 and a probe that sends data and reads the answer, in the agent phase and in the verifier phase,
with live listeners on 172.17.0.1:18998 and the endpoint port: the endpoint port through the forwarder answers HTTP 200.
Against 172.17.0.1 on 18998 and on other ports of the host (SSH and common service ports), nothing answered for a plain request, for raw TCP with
`Host: ahl-inference-fwd` and `Host: ahl-inference-fwd:<port>`, nor for a TLS ClientHello with SNI `ahl-inference-fwd`
(the sidecar closed each connection). The same for the forwarder on any other port, and for PyPI and GitHub. Other
destinations are not enumerated: that the sidecar ignores a forged Host or SNI was observed on these, not proved.

What the allowlist does not stop (checked with Harbor 0.27.0 on docker):
- DNS names still resolve.
- A TCP connect to any host succeeds, because the sidecar accepts it, but no data flows. Do not test with a bare connect.
- Other protocols than TCP, DNS and ICMP are rejected.
- With a named endpoint, every port of the address it resolves to is reachable (see above). Use an address endpoint.

## Concurrency and trial networks

`runner.n_concurrent` trials run at once, whatever their harness, task or attempt: the runner starts one Harbor job
per trial and a freed slot takes the next trial immediately. A job's files are
`<run>/harbor/<harness>-attempt<N>-<dataset>-<task>.{config.json,log}` and the job directory of the same name; names that
would end up in one directory after cleaning (`a b` and `a_b`) are refused before the run starts. Results still map to
(harness, task, attempt).

- **Cost.** Each job is a Harbor process: about 90 MB resident (peak, measured with 30 at once: 2.7 GB in total), so
  `n_concurrent: 64` is about 6 GB of host memory plus the sandboxes.
- **Images.** With prebuilt images (`runner.prebuilt`) nothing is built. Otherwise Harbor builds a task's image in its first
  trial, so the other trials of that task wait until that trial's sandbox is up, and then start together.
- **Shutdown.** On an error, Ctrl-C or SIGTERM every Harbor gets SIGTERM at once and they share one deadline (120 s); what is
  left is killed. Further signals are ignored while it cleans up. A trial's subnet is given back only when its process group is gone.
- **Endpoint and failures.** The endpoint is checked after a trial, at most every 60 s. Five jobs in a row that give no
  result, or whose sandbox cannot be started, stop the run.

Harbor gives each trial a docker network, and Docker takes its address from the daemon's default pools. A busy host can
use them up ("all predefined address pools have been fully subnetted"). With Harbor 0.27.0 on docker, the trials therefore take
one /28 each from `runner.trial_subnets` (default `10.231.0.0/16`, 4096 slots) through a compose overlay that
the runner writes (`<run>/harbor/networks/`). It sets the address range of the trial's default network and nothing else; tasks with
their own compose files are still refused. The Docker daemon is not reconfigured.

A task that grades in a fresh container (`[verifier] environment_mode = "separate"`) has a second network, the verifier's, and
Harbor does not give that container the job's overlay. For such a task (and only when `trial_subnets` is set) the staged copy
gets `environment/docker-compose.yaml` with one fixed content, a default network whose subnet is `${AHL_SUBNET}`, and each of
its two environments gets its own value through its `env` table: `[environment.env]` reads `AHL_MAIN_SUBNET` and
`[verifier.environment.env]` reads `AHL_VERIFIER_SUBNET`, which the runner sets in the environment of that trial's Harbor
process from two leased /28s. The job's overlay then carries only the forwarder. A task's own compose file, `[environment.env]`
or `[verifier.environment]` is still refused. Such a trial holds two slots, so the pool check counts two for each separate-verifier
trial among the `n_concurrent` that could run together (one for the others, devbench among them). Checked with Harbor 0.27.0
(`docker network inspect` during grading): main in the first /28, verifier in the second, both networks and both leases gone
after the trial and after a SIGTERM of the runner.

- Pick a range that no network or route on the host uses: `ip route` and `docker network inspect $(docker network ls -q)`.
  Slots that overlap one are skipped, checked again each time a slot is leased, and the run stops before it starts if fewer than
  `n_concurrent` remain.
- Slots are taken in turn, not lowest first. If a trial's sandbox cannot start (Harbor's "Docker compose command failed"), its
  subnet is not used again in that run.
- A slot is leased with a file lock while a trial uses it. The lock is named after the subnet and lives in
  `/tmp/agentlab-subnet-locks` (fixed, mode 1777, not `$TMPDIR`), so runs on one host that use the same /28 never share it, even
  with different pools. Runs of other users on the same machine need that directory to be writable for them; otherwise the run stops with an error.
  Nothing outside agentlab knows about these locks: another tool that creates networks in the range is only noticed by
  the check above.
- Harbor removes a trial's network when the trial ends. `trial_subnets: null` leaves the choice to Docker; Harbor 0.25.0 always does.
- The sandbox still reaches the endpoint on the docker gateway (172.17.0.1) from these subnets.

## 1. Serve the model

Flags for `Qwen/Qwen3.8-27B` follow the reference adapter card; the ROCm build was run on one MI325X with vLLM
0.33.0 (`scripts/serve_vllm_rocm.sh`, pinned image). The server must listen on an address that containers can reach, and must require a key.

```bash
export VLLM_API_KEY="$AGENTLAB_API_KEY"   # not --api-key: arguments are visible in ps
vllm serve Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
  --host "$DOCKER_GATEWAY" --port 8000 \
  --language-model-only --max-model-len 131072 \
  --enable-prefix-caching --mamba-cache-mode align \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --override-generation-config '{"temperature": 0.8, "top_p": 1.0}'
```

`DOCKER_GATEWAY` is the host address seen from a container, usually 172.17.0.1. Set both `base_url` and `agent_base_url`
in the config to an address that works from the host and from the sandbox respectively.

For the reference adapter add `--enable-lora --max-lora-rank 32 --lora-modules pi-adapted=<path>` and set
`inference.served_model: pi-adapted`. Naming the base model with an adapter configured is rejected.

## 2. Check in this order

| Step | Command | Pass |
|---|---|---|
| 1 | `agentlab eval -c configs/experiments/smoke_oracle.yaml` | 12/12 |
| 2 | `agentlab eval -c configs/experiments/smoke_nop.yaml` | 0/12 |
| 3 | `uv run --extra harbor pytest -m docker` | all pass: real harnesses, scripted endpoint |
| 4 | `baseline.yaml` with one task and only Pi | one graded trial, tokens and tool calls not null |
| 5 | the same with only OpenCode | as above |
| 6 | `baseline.yaml` | 24 trials, at most 5% ungraded |
| 7 | step 6 again under another name | read the spread before trusting any difference |

In steps 4 and 5 also check the server log: model name, temperature, and that thinking is off.

## 3. Read the result

`report.md` shows pass@1 with error counts. Smoke results only show that the pipeline works; they are not a benchmark.
Raw traces are in `<run>/harbor/` and are ignored by git.

To compare conditions (a base model, a reference adapter, a trained adapter) use `agentlab analyze`:

```bash
agentlab analyze base=runs/base-A base=runs/base-B adapter=runs/adapter-A adapter=runs/adapter-B \
  --pair base:adapter --gpus 1 --shared --requests monitor/requests.jsonl --json analysis.json -o analysis.txt
```

Runs with the same `LABEL=` pool into one condition; every table is per condition **and dataset**, so strata are
never pooled. Per row: graded trials, infrastructure and verifier errors, timeouts, solve rate with a Wilson 95%
interval, median and p95 trial latency, median input and output tokens, tool calls and model calls, USD per
solved task (when every trial reports a cost) and GPU-seconds per solved task. GPU-seconds are a run's wall time
(manifest start to finish) times `--gpus`; with `--shared`, runs that overlap in time split the GPUs, so
concurrent conditions on one server are charged 1/k each. `--shared` assumes that runs which overlap in time
use the same GPUs; a run with no end time counts as running until the latest end in the set (the output says
so). A trial's GPU time is the run's time over all its trials, so filtering with `--attempts first` or
`--harness` does not inflate GPU-seconds per solved task. A run that did not complete is shown with its status
and its wall time ends where it stopped. `--pair BASE:CANDIDATE` adds, per dataset, the per-task difference in
solve rate (all graded attempts, or `--attempts first`), a percentile bootstrap over tasks (10,000 resamples,
seed 0, 2.5 and 97.5 percent) and the exact two-sided sign test on the tasks that differ; tasks graded on one
side only, or whose task hash differs, are dropped and listed with the reason. The tables show per condition and
per pair the tasks with no graded trial (every trial an infra or verifier error, or with `--attempts first` no
graded first attempt): a comparison is valid only when there are none. `--by-repository` adds one pair per
repository, taken from the task id (`owner__name-...`). Two run directories of one condition must not hold the
same task and attempt: the command refuses. `--requests` adds, per run, the completion
requests the monitoring proxy saw between the run's start and end (runs that share a server overlap). The
two-run `agentlab compare` keeps its own pairing of first attempts.

## Site-specific settings

Nothing machine-specific is committed. Paths and devices come from the environment:

| Variable | Used by | Meaning |
|---|---|---|
| `AGENTLAB_EXPERIMENTS_DIR` | `configs/datasets/*.yaml` (`source.path`, under `datasets/out-final/`), run notes in `docs/` | where run directories, logs, weights and the generated task directories live (not in git) |
| `RENDER`, `MODEL_DIR`, `VLLM_API_KEY` | `scripts/serve_vllm_rocm.sh` | render node of an idle GPU, model directory, endpoint key |
| `EXP`, `MODEL_DIR`, `OPENENV_ENVS_DIR`, `TRAIN_RENDER`, `AGENTLAB_API_KEY` or `AGENTLAB_API_KEY_FILE` | `scripts/rl/run_grpo_swe.sh` | work directory, base model, OpenEnv `envs` checkout, trainer GPU, endpoint key |
| `VENV`, `AGENTLAB_API_KEY` or `AGENTLAB_API_KEY_FILE` | `scripts/rl/serve_openenv.sh` | virtualenv with openenv and harbor, endpoint key |

A `${VAR}` in a local dataset's `source.path` is expanded when the dataset is loaded (the config keeps the placeholder, and `selection eval --out-dataset` writes it back unexpanded); an unset or empty variable is a configuration error.
