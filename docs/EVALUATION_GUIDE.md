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

`runner.sandbox_network` decides what the agent can reach from its sandbox. It is written to the run manifest
(`runtime.sandbox_network` and the config) and defaults to `inference_only`:

- `inference_only`: the agent phase gets Harbor's `allowlist` network policy with one entry, the host of
  `inference.agent_base_url` (or `base_url`). PyPI, GitHub and the rest of the internet are unreachable, so an agent cannot
  download the upstream source or fix of a task (some devbench trials did this before the option existed). Needs Harbor 0.27.0
  and the docker environment's egress sidecar (an extra container with `NET_ADMIN` and `NET_RAW`, not privileged; Harbor builds
  it on first use). Harbor refuses to start a trial if the environment cannot enforce the policy, so a run never falls back to open.
- `open`: no restriction. Required for Harbor 0.25.0, which cannot restrict the network.

Installing the harness (without prebuilt images) and the verifier run with the task's own network setting, which is open unless
`task.toml` says otherwise. A task that sets `[agent] network_mode` or `allowed_hosts` is refused under `inference_only`.

What the allowlist does not stop (checked with Harbor 0.27.0 on docker): the whole gateway address, not one port, is
reachable (SSH and any other host service on 172.17.0.1 connect); DNS names still resolve; TCP to other hosts is accepted and
then dropped, so a plain connect succeeds but no data flows. Do not rely on the sandbox to hide other services on the host.
Use a dedicated bind address or firewall rule for the endpoint if that matters.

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
