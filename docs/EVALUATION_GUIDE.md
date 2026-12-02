# Evaluating Pi and OpenCode on a real endpoint

Status: Qwen3.8-27B was run on the smoke tasks with Pi 1.5.2 and OpenCode 2.2.7
([report](reports/overnight-development.md)). These runs check the pipeline; they are not a benchmark.

## Before you start

1. **An endpoint you may use.** Never point an evaluation at a shared production server: agents issue many long requests
   and change its cache and latency. Use dedicated GPUs, and check that they are free first.
   On mi325 no GPU is reserved for this project: pick an idle one
   ([environment status](reports/RESEARCH_PROGRESS.md#environment-status-2026-12-02)).
2. Harbor in the version the config names: `uv sync --extra harbor` for 0.25.0, or any other environment through
   `runner.command`.
3. Docker. Without [prebuilt images](HARNESS_IMAGES.md) every trial downloads and installs the harness.

## Sandbox network

`runner.sandbox_network` decides what a trial's sandbox can reach. It is written to the run manifest
(`runtime.sandbox_network` and the config) and defaults to `inference_only`. A manifest from before the option counts as `open`.

- `inference_only`: every task is staged with `[environment] network_mode = "allowlist"` and the job allows one host,
  the one in `inference.agent_base_url` (or `base_url`). Harbor 0.27.0 applies the baseline to the agent and to the verifier, so
  the network is never reopened and a process the agent leaves running cannot fetch anything during grading. PyPI, GitHub
  and the rest of the internet are unreachable, so an agent cannot download the upstream source or fix of a task (some
  devbench trials did this before the option existed). Needs Harbor 0.27.0 and docker's egress sidecar (an extra container with
  `NET_ADMIN` and `NET_RAW`, not privileged; Harbor builds it on first use). Harbor refuses a trial whose environment cannot
  enforce an allowlist; it is not a guarantee beyond what is listed below.
- `open`: no restriction. Required for Harbor 0.25.0, which cannot restrict the network.

Checked before the run starts: a task that sets any network key in `task.toml` (`network_mode`, `allowed_hosts`,
`allow_internet`, in any section), has a compose file or a separate verifier environment (`[verifier.environment]`,
`verifier.environment_mode`, which would not inherit the allowlist) is refused, and so is a harness that installs itself
(`pi`, `opencode` without `runner.prebuilt`), because the install needs the network. The task verifiers must not need it
either; the devbench ones do not.

Staged copies of the tasks (including `tests/` and `solution/`, which Harbor needs at trial time) are in
`<run>/harbor/tasks/<harness>/<dataset>/<task>`, one per harness, dataset and task, shared by all attempts and concurrent trials. The agent never sees them.

What the allowlist does not stop (checked with Harbor 0.27.0 on docker):
- It allows an address, not a port: every port on the gateway (172.17.0.1) is reachable, including SSH and any other host service.
- DNS names still resolve.
- A TCP connect to any host succeeds, because the sidecar accepts it, but no data flows. Do not test with a bare connect.
- Other protocols than TCP, DNS and ICMP are rejected.
Bind the endpoint to a dedicated address or add a firewall rule if other host services must stay out of reach.

## Concurrency and trial networks

`runner.n_concurrent` trials run at once, whatever their harness, task or attempt: the runner starts one Harbor job
per trial and a freed slot takes the next trial immediately. A job's files are
`<run>/harbor/<harness>-attempt<N>-<dataset>-<task>.{config.json,log}` and the job directory of the same name. Each job is a
Harbor process, so `n_concurrent: 64` means 64 of them; results still map to (harness, task, attempt).
Every 60 s at most, and after a trial, the endpoint is checked; five jobs in a row without a result stop the run.

Harbor gives each trial a docker network, and Docker takes its address from the daemon's default pools. A shared host can
use them up ("all predefined address pools have been fully subnetted"). With Harbor 0.27.0 on docker, the trials therefore take
one /28 each from `runner.trial_subnets` (default `10.231.0.0/16`, 4096 slots) through a compose overlay that
the runner writes (`<run>/harbor/networks/`). It sets the address range of the trial's default network and nothing else; tasks with
their own compose files are still refused. The Docker daemon is not reconfigured.

- Pick a range that no network or route on the host uses: `ip route` and `docker network inspect $(docker network ls -q)`.
  The run skips slots that overlap one and stops if fewer than `n_concurrent` remain.
- A slot is leased with a file lock (`$TMPDIR/agentlab-subnet-locks`) while a trial uses it, so runs on one host never share a
  slot. Two runs need a range with room for both.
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
