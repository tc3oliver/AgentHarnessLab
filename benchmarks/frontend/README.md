# frontend: Web-Bench projects as Harbor tasks

Browser-verified frontend tasks from [Web-Bench](https://github.com/bytedance/web-bench) (ByteDance, Apache-2.0),
pinned to one upstream commit. Text-only: no screenshots or images in any prompt. Verification is deterministic
(upstream Playwright specs in headless Chromium); no LLM or VLM judge.

## What one task is

One Harbor task per Web-Bench project (HTML/CSS/JS, no build step). The agent starts from the project's `src-init`
(upstream's reference output of the project's `init` request) and gets all change requests `task-1 ... task-N`
(20 per project) in one instruction, to apply in order. The verifier runs upstream's `task-N.spec.js` files on the
final `/app/src`.

Reward = share of the `task-N` spec files whose tests all pass; 0 if the init spec (the starting state's checks)
no longer passes. Per-spec results are in `/logs/verifier/details.json`.

**Proxy, not a Web-Bench score.** Upstream runs the requests one at a time and tests after each step; this
benchmark gives them together and tests the end state once. The reference solution passes every spec in the end
state, so the protocol is consistent, but numbers are not comparable with published Web-Bench results.
Deviations from upstream's Playwright setup: test timeout 8 s and expect timeout 3 s (upstream production
30 s / 5 s) so a failing run ends in minutes, 1 retry, 2 workers.

## Parts

| Part | Where |
|---|---|
| Pinned revision, archive sha256, project list | `projects.yaml` |
| Generator | `tools/make_tasks.py` (`--fill-hash` prints the archive sha256) |
| Verifier (copied into each task) | `tools/verify.py` |
| Generated Harbor tasks (not committed) | `generated/tasks/ahl-fe-webbench-<project>/` |

```bash
python benchmarks/frontend/tools/make_tasks.py --out benchmarks/frontend/generated/tasks
```

Upstream data is downloaded at generation time and checked against the sha256; it is never committed. The image
holds the starting `src` only: tests, the reference solution and the upstream licence live in `tests/` and
`solution/`, which the agent does not see.

## Licence, attribution, contamination

- The upstream repository is Apache-2.0 (copy in each task's `tests/UPSTREAM_LICENSE`). The published task
  descriptions (Hugging Face dataset `bytedance-research/Web-Bench`) are CC-BY-4.0. Both are attributed here:
  Xu, Mao, Guan, Feng, "Web-Bench: A LLM Code Benchmark Based on Web Standards and Frameworks", arXiv:2505.07473
  (2025), https://github.com/bytedance/web-bench.
- Contamination risk is high: upstream's reference solutions (`projects/*/src`) and the tests are public.
- Profiles follow a fixed rule, not results: project names sorted alphabetically; quick = every second one from the
  first, smoke = the first two of quick, full = all.

## Image

`node:22-bookworm-slim` (digest-pinned), Node packages from the committed `node/package-lock.json` (`npm ci`:
`@playwright/test` 1.57.0, `serve` 14.2.4), Chromium headless shell (the build Playwright 1.57.0 pins) and python3 (for
the verifier)
(about 1.2 GB per image, layers shared across the tasks). Tasks use `cpus = 2`, 4 GB memory, no GPU.

## Grader integrity and what is not covered

The agent runs as root in the same container, so the verifier cannot assume the image is untouched. Before running,
`tests/verify.py` compares every file of `/opt/wb/node_modules` and the `node` binary with
`tests/node_modules.manifest.json` (built by the generator from `npm ci` on the lockfile inside the pinned Node
image, so the host OS and npm version do not matter) and gives reward 0 on any difference; Playwright is started
with that binary and a fixed `PATH`; a missing init spec result counts as failure; `@web-bench/test-util` is
shipped in `tests/` and copied in, never read from the image; a timeout is reward 0. Controls (`--network none`, nop
plus the change): an edited Playwright `expect` implementation (calculator, form, esmodule) and `/usr/local/bin/node`
replaced by a script that prints "passed" (calculator) both score 0, stage `tampered`.

Not covered (residual weaknesses): system libraries, the Chromium binary and python3 itself can still be altered; the agent can also leave processes running. The check is a guard against
casual tampering, not a sandbox.

## Reproducibility

Pinned: source tree (`tree_sha256` over sorted path and content, independent of archive compression), base image
digest, npm packages by lockfile, Chromium by the Playwright version. Not pinned: apt packages (Playwright system
libraries and python3 come from the base image's current Debian mirrors) and npm registry availability. The
generator needs `docker` and the npm registry (the verifier manifest is built by `npm ci` in the pinned Node image);
regenerate and compare `agentlab benchmark pin`
output to check a checkout. There is no `agentlab benchmark prepare` step: that mechanism clones a repository and
runs a generator per task spec, and this generator downloads an archive instead.

## Not included

Web-Bench's framework projects (React, Vue, Svelte, Angular, Next, bundler and backend projects) need dependency
installs and a build step per project, and `tailwind` (needs its vendored `assets/` script) and `pull-loading` (screenshot specs) were left out.
`bom` was dropped: its starting `src-init` already fails upstream's own init spec and passes 5 task specs, so
the nop control would not be clean. They can be added to `projects.yaml` once their image builds are validated with oracle and nop.
