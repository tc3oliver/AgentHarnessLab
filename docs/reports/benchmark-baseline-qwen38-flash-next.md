# First baseline: Qwen3.8-Flash-Next with the Pi harness on the firmware suites

Status: the first formal baseline of the benchmark framework. It covers the BMC and BIOS suites only.

Update 2026-12-23: these runs used an earlier task set and verifiers that ran in the agent's own container. Tasks
are now graded in a fresh container with new pinned hashes, and `da76b1d5` is no longer in the suite. The numbers
below stay as a record; do not compare them with runs on the current suites. A new baseline has not been run.

General Coding and Frontend have no valid baseline yet, for the reasons under "What is not covered".

## What was run

| | BMC | BIOS |
| --- | --- | --- |
| Suite, profile | `bmc` v1, `full` | `bios` v1, `full` |
| Benchmarks | `firmware-bmc` (7 tasks) | `firmware-bios` (8), `firmware-coreboot` (4), `firmware-uboot` (3) |
| Coverage | proxy (host unit tests, no hardware) | proxy (host unit tests, no firmware boot) |
| Pinned `tasks_hash` | `sha256:822a7c9d…6383` | `sha256:fb0f23a7…1050`, `sha256:5035432d…1177`, `sha256:5ebc6bba…fa7e` |

These are the hashes the runs used. Pins changed after the runs:

- BMC: the generator wrote patches with abbreviated blob ids, whose length depends on the size of the clone,
  and it read the user's git config. It now writes full ids (`git diff --full-index`) and ignores that config.
  Comparing the old and new output, only the `index` lines of the patches differ; the code, the tests and the
  grading are the same.
- BIOS: the EDK II generator, which also builds the coreboot and U-Boot tasks, got the same full-id fix with
  other changes. The pull requests that re-pin `firmware-bios`, `firmware-coreboot` and `firmware-uboot` give
  what changed.

`compare` reports a `tasks_hash` difference against these runs and stops. A new run should compare with a
rerun of this baseline, or pass `--allow-mismatch` and cite this note.

Shared settings, as recorded in each run's manifest:

- Model `qwen3.8-flash-next` on a local OpenAI-compatible vLLM endpoint. The client only, no deployment for this run.
- Model revision: not pinned (`revision_unpinned: true`). The endpoint does not report a commit, so a rerun can
  match the name and settings but cannot prove the same weights.
- Declared sampling: temperature 0.8, top_p 1.0, thinking off.
- Harness `pi-reference`, Pi 1.5.2 (observed version 1.5.2), agent timeout 3600 s, at most 100 turns
  (`max_turns`), 1 attempt per task.
- Harbor 0.27.0 on Docker 29.6.1, 2 concurrent trials, sandbox network `inference_only` (the agent reaches only
  the model endpoint).
- Code at a clean commit (`dirty: false`). Run with `agentlab benchmark run`.

The manifests of these two runs do not record the server's `max_model_len` or vLLM version, because the endpoint
probe was added later. A later run on the same endpoint recorded `max_model_len` 524288 and vLLM 0.33.0.

## Task validity before the model run

Every task passed these gates before the model saw it:

- Oracle (gold patch) reward 1.0, and nop (no change) reward 0.0, on Harbor.
- Oracle stable over 3 runs.
- Problem statements audited against the hidden tests. Three BMC statements and five EDK II statements were
  corrected before the formal run. One BMC task (`2419ea22`) had a statement that contradicted its tests. The pilot
  run that used it is kept as `superseded` and is not a baseline.

### Tamper controls and grader limits

Tamper controls (test files emptied and committed in the image give reward 0.0, because the verifier restores the
hidden tests from a copy that is not in the image) were run on all 8 EDK II tasks and on one BMC task. They were not
run on every BMC, coreboot or U-Boot task. Those verifiers use the same restore step.

The graders have known limits, documented in `benchmarks/firmware/README.md`: the agent is root in the container
the verifier runs in, and build files outside the test paths belong to the agent. A deliberate forgery of the test
result is possible in principle. That is one reason the suites are labelled `proxy`.

## Results

| Benchmark | Solved / tasks | pass@1 | Infra / verifier / agent errors | Output tokens (mean) | Tool calls (mean) | Latency s (median) |
| --- | --- | --- | --- | --- | --- | --- |
| firmware-bmc | 7 / 7 | 100% | 0 / 0 / 0 | 29 294 | 71.9 | 485 |
| firmware-bios | 8 / 8 | 100% | 0 / 0 / 0 | 40 505 | 66.6 | 250 |
| firmware-coreboot | 4 / 4 | 100% | 0 / 0 / 0 | 15 638 | 35.8 | 71 |
| firmware-uboot | 3 / 3 | 100% | 0 / 0 / 0 | 51 746 | N/A | 866 |

- Scores stay per benchmark. There is no composite score.
- Uncertainty: with one attempt per task, 22/22 has a 95% Wilson lower bound of about 85%, and BMC alone (7/7)
  about 65%. "100%" here means "no failure observed on these tasks", not a measured rate.
- Cost per solved task is N/A: the endpoint reports no price.
- Tool calls for `firmware-uboot` are N/A: one trial (`fc4faedf`) recorded no tool-call count, so the mean is not
  computed.
- The host was shared with unrelated CPU-heavy jobs during both runs, so the latencies are not serving
  measurements. Serving efficiency is out of scope here and is N/A.

### One task solved at the time limit

`firmware-bmc/openbmc__sdbusplus-108194c9` hit the 3600 s agent timeout (`AgentTimeoutError`). The verifier then
ran on the agent's changes and gave reward 1.0, so the task counts as solved. That is the framework's documented
rule, and Harbor's: after a timeout the verifier has the last word. The error is kept in `results.jsonl`.

Under a stricter rule (a timeout is a failure), BMC is 6/7. Read this result as "solved, but only at the time
limit".

### Turn limit reached

The harness config sets `max_turns: 100`. Three BMC trials (`3b20e0a9`, `54d3b98e`, `da76b1d5`) used exactly
100 model calls, and one EDK II trial (`ae61e336`) used 101. So the harness's turn count and the recorded model
calls can differ by at least one; how Pi counts a turn was not checked. All four were solved at or just past the
limit, so on these tasks the limit, not only the model, bounds the result. A model that needs more turns would fail
them. Two more trials came close: EDK II `c76be9ac` (96 calls) and U-Boot `fa836529` (94).

## Checks on the 100% results

A result this high could come from leakage, so the trajectories were read:

- Every trial edited source files and ran the build and tests (2 to 35 build or test commands per BIOS trial,
  from the task author's reading of the trajectories).
- At least three BIOS trials tried to fetch code from outside (`curl`, `git clone`): EDK II `0223bdd4` and
  `c7b27944`, and U-Boot `fa836529`. Their trajectories show `curl: command not found`. The sandbox network was
  `inference_only`, which allows only the model endpoint. The task author counted five such trials. Only the three
  above were checked for this report.
- One F2P test name appears in a trajectory (U-Boot `fc4faedf`, `ubi_vid_hdr_data_size`). The task author's review
  found it to be a name the model chose. That reading was not checked again for this report. The coreboot
  `078a5a0e` test `test_strnlen` exists at the base commit.

## What the result means

- **Saturation.** All 22 tasks are solved. These task sets cannot rank models at or above this level. They are
  kept, because they are valid, and one model on one attempt does not show that they fail to separate weaker
  models.
- **No cross-model claim.** One model cannot show that a benchmark discriminates. That needs a second model.
- **Proxy, not firmware.** Both suites measure repository work on firmware code bases with host unit tests. They
  do not boot firmware or run on hardware.
- **Narrow sources.** BMC uses one repository (sdbusplus). BIOS uses three projects (EDK II, coreboot, U-Boot).

## What is not covered yet

- **General Coding.** A SWE-bench Multilingual run scored 0/20. It is invalid: the verifier downloads Python at
  verify time, which `inference_only` blocks, so every task scored 0 regardless of the patch. The oracle under the
  same network also scores 0/20. The fix bakes the verifier's Python into the image. Terminal-Bench 2.1 has not
  been run yet. DevBench (proxy) scored 9/10 in an earlier pilot and is near saturation.
- **Frontend.** Web-Bench (14 projects, text-only) has passing oracle and nop controls. It has no model run yet.
  No multimodal tasks are included.
- **Harder tasks.** More BMC tasks (bmcweb, dbus-sensors) and harder BIOS tasks, chosen by objective features
  (files and lines in the gold patch, F2P count), are being validated.

## Lessons for the method

1. **Run the controls in the same network mode as the model run.** Oracle and nop controls that ran with an open
   network did not show that the SWE-bench verifier needs the network. Every task set now gets an oracle check under
   `inference_only` (or `--network none`) before a model run counts.
2. **A verifier error is not a model failure.** The SWE-bench run was first classified as 20 model failures. Read
   the verifier output of any run with an unexpected floor or ceiling.
3. **Use one harness config for all baselines.** `pi` (1.6.0) and `pi-reference` (1.5.2) both exist. Baselines use
   `pi-reference`, and the comparability check flags a different harness version.

## Reproduce

Shown for BMC. For BIOS, replace `--suite bmc` with `--suite bios`.

```bash
uv run agentlab benchmark prepare --suite bmc        # generate the tasks and check the pinned hashes
uv run agentlab benchmark run --suite bmc --profile full \
  --model <served model name> --base-url http://<host>:<port>/v1 --harness pi-reference \
  --api-key-env AGENTLAB_API_KEY --concurrency 2 --temperature 0.8 --no-thinking
```

`AGENTLAB_API_KEY` may hold any placeholder if the endpoint needs no key. Compare a new run with this baseline
without re-running it: `agentlab compare <baseline run> <new run>`. The baseline is read from disk. If the suite,
profile, benchmarks, task hashes, harness, config (for example sampling) or mode differ, `compare` stops and lists
the differences. `--allow-mismatch` compares anyway and marks the result as not directly comparable. A different
endpoint only warns.

These baselines carry no `--mode` label. Run the new model without `--mode`, or a labelled run will need
`--allow-mismatch`.
