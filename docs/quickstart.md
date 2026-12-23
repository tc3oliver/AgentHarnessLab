# Quick start: benchmark a model and compare it with history

Needs Docker, Harbor and an OpenAI-compatible endpoint. A model is described by its id and the endpoint
only. For a check without a GPU or Docker, see the mock quick start in the README.

## 1. Look

```bash
uv run agentlab benchmark list                       # suites, benchmarks, profiles
uv run agentlab benchmark info --suite general-coding
```

### Which suite

| Suite | What it checks | First-time step |
|---|---|---|
| `general-coding` | SWE-bench Multilingual, devbench (Terminal-Bench is `terminal-bench-only`) | none |
| `bmc` | BMC / embedded Linux repository tasks (24), plus a spec-driven task | `benchmark prepare --suite bmc` |
| `bios` | EDK II, coreboot, U-Boot sandbox, Zephyr native_sim host tests | `benchmark prepare --suite bios` |
| `frontend` | Web-Bench projects, browser end-to-end tests | `python benchmarks/frontend/tools/make_tasks.py --out benchmarks/frontend/generated/tasks` (no `prepare` step) |
| `synthetic-firmware` | libpldm code removed from the real repository; never part of `firmware`, scored apart | `benchmark prepare --suite synthetic-firmware` |

`prepare` clones the pinned sources and generates the tasks (they are gitignored; frontend has its own generator, see `benchmarks/frontend/README.md`), and a run refuses a task set
whose hash differs from the catalog pin. Run it once per checkout: `uv run agentlab benchmark prepare --suite bmc`
(add `--cache DIR` to reuse existing clones). The `firmware` suite is `bmc` and `bios` together; their scores stay
separate per benchmark and there is no composite score. Firmware tasks are graded in a fresh container that receives only
the agent's `/app` (Harbor keeps that copy under the trial's `artifacts/`, so plan disk space), and fail closed: a missing config, a changed protected file or a symlink gives 0.0 with a stage in
`details.json`. Residual risk is listed in `benchmarks/firmware/README.md`.

## 2. Run

```bash
uv run agentlab benchmark run --suite general-coding --profile quick \
  --model MODEL_ID --base-url http://HOST:8000/v1 --harness pi-reference \
  --mode controlled --name my-model-quick --dry-run     # drop --dry-run to run
```

`pi-reference` (`configs/harnesses/pi-reference.yaml`) is the harness the published baselines use. A run with
another harness config, such as `pi`, is a different harness to `compare`.

`general-coding` runs under the default `inference_only` sandbox network. Terminal-Bench tasks need an open network, so
they are a separate suite with the same options: `--suite terminal-bench-only`. A run has one network mode, so the
two are never mixed; scores are reported per suite.

The sandbox cannot reach `localhost` (`sandbox_network` defaults to `inference_only`). If the endpoint is
local, add `--agent-base-url http://ADDRESS_REACHABLE_FROM_THE_SANDBOX:8000/v1`.

Result: `runs/my-model-quick/` with `manifest.json`, `results.jsonl` (one line per trial) and `report.md`. The manifest records the run's `pid` and `host` (the machine's name) so a run still marked `running` can be
checked for being alive; `host` is not copied into reports, so do not publish `manifest.json` without looking at it.

`--mode` is a label you declare, never inferred:

- `controlled`: every model runs with the same harness and settings. Compare these with each other.
- `native`: each model runs with its own recommended settings (`--temperature`, `--top-p`, `--thinking`,
  `--server-arg KEY=VALUE`). Compare native runs with native runs only. Sampling and serving settings may
  differ between them; suite, profile, tasks and harness may not.

## 3. Compare with history

```bash
uv run agentlab benchmark history --suite general-coding --profile quick   # name, model, date, solve rate, hash
uv run agentlab compare OLD_RUN_NAME my-model-quick                        # names are looked up in runs/
uv run agentlab compare OLD_RUN_NAME my-model-quick --jsonl cmp.jsonl -o cmp.md
```

Runs with no `--mode` label compare only with other unlabelled runs; a labelled run against an unlabelled one
needs `--allow-mismatch`. A name is looked up under `--runs` first; if a directory of the same name also
exists in the current directory, `compare` stops as ambiguous (pass a path such as `./NAME`). `history` prints
the directory name, which is what `compare` resolves. The past run is read from disk and is not run again. `--runs DIR` changes where names are looked up.

If the runs are not comparable, `compare` stops and lists each difference by kind (`suite`, `profile`,
`benchmarks`, `tasks_hash`, `harness`, `config`, `mode`), for example
`config: sampling: base {...} / candidate {...}`. `--allow-mismatch` compares anyway, with a warning that
lists the same differences and is repeated at the top of the `-o` report.

## What the report contains

- Paired pass@1 per dataset and harness, new and lost tasks, exact sign test (existing).
- Wilson 95% interval for each side and a paired bootstrap interval for the difference. `n/a` when no graded
  task is shared.
- Failure classes per run, from the recorded outcome: Model (verifier rejected the work), Harness, Infra,
  Invalid (verifier failed), Timeout, Resource (budget). `Tool` is never assigned because no recorded field
  separates a tool failure; `unclassified` is an outcome the table does not know.
- Infra and verifier errors are not counted as failures of the model.
- No single leaderboard score is produced.

## What the endpoint reports

At the start of a real run the manifest records `endpoint`: from `GET {base_url}/models` the entry of the
served model (`max_model_len`, `owned_by`, `root`), from `GET {origin}/version` the server version, and the
time. The probe sends no API key and no headers. An endpoint that needs a key (HTTP 401), is unreachable or
answers something else is recorded as `unavailable: <reason>` with null fields; nothing is filled in.
`tool_calling` per harness is the `tool_calling` option of the harness config, or null when it declares none.
`compare` lists a different `max_model_len` or server version as an `endpoint` warning; it never blocks.

## Known gaps

- A stopped `benchmark run` cannot be resumed: rerun it with `--overwrite`. Training has its own resume.
- No HTML report.
