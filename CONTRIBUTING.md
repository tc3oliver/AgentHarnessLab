# Contributing

```bash
uv sync --all-groups
uv run ruff format . && uv run ruff check . && uv run mypy && uv run pytest
```

- Core modules must be testable on CPU with mocks. Mark tests that need a GPU with `gpu` and tests that need Docker with
  `docker`; neither runs in default CI. GPU tests get their own manually
  triggered workflow together with the first GPU test; they must never run on pull requests.
- Do not merge a stub that looks finished. Raise `FeatureNotImplementedError` until the feature works and is tested.
- Check a third-party API in its source or official docs before using it, and record the version in `docs/UPSTREAM.md`.
- Describe capabilities as Verified, Planned or Unverified. "Verified" needs a command and its result.
- Never commit model weights, datasets, execution traces, credentials, or hidden tests and solutions of a benchmark.
- Do not train on smoke tasks, validation tasks or public benchmarks.
- Do not publish internal infrastructure or operations information; see "What must not be published" below.
- Sign off commits (`git commit -s`). Contributions are licensed under Apache-2.0.

Architecture changes need an ADR in `docs/DECISIONS/`.

## What must not be published

This repository is public. Reproducibility needs the hardware model (for example AMD MI325X), GPU count and memory, driver,
ROCm, vLLM and image versions or digests, model and adapter revisions, configs, sampling settings, results and their analysis.
It does not need the details of the machine they ran on. Do not commit:

- **Failures and changes of a site:** hardware faults, service outages, equipment moves or migrations, and who was told what.
- **Allocation records:** which person, team or service uses which GPU or host, reservations, quotas, and GPU index to
  render-node tables of a specific machine.
- **Internal names:** host names, service, container and network names of a site, account and user names, e-mail addresses,
  ticket or chat references, and non-essential network topology (ports and addresses of other services).
- **Real paths:** absolute paths of a machine's data disks or home directories, and local checkout or worktree paths.
  Use `${AGENTLAB_EXPERIMENTS_DIR}`, `${AGENTLAB_DATASETS_DIR}`, `MODEL_DIR`, `RENDER` and similar variables or placeholders.
- **Secrets:** keys, tokens and files that hold them (see above).

Write host-specific constraints as configuration (for example `HIP_VISIBLE_DEVICES`, the `RENDER` node, resource limits) and keep
the site's own notes in `docs/local/` or in a `*.local.md` file; both are git-ignored. Keep the research facts when you remove
an operational detail: say "an external SIGTERM stopped the run", not who sent it from which host.

Before a pull request run `scripts/check_public_info.sh`. It scans tracked files for generic patterns (data-disk and home paths,
worktree paths, host notes files, GPU assignments by index, e-mail addresses) and also reads one regular expression per line from the
ignored `docs/local/denylist.local.txt`, where you put your own site's terms. CI runs it without that file. It cannot replace a read of
your diff. Git history and the text of pull requests stay public: do not rely on a later edit to remove something.
