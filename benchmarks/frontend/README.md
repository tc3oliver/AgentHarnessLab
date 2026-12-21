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

The agent runs as root in the same container and Harbor does not clean up between the agent and the verifier, so
the verifier cannot assume the container is untouched. What `tests/test.sh` and `tests/verify.py` do, in order:

1. `test.sh` starts `/usr/bin/python3 -B -I -S` through `env -i PATH=/usr/bin:/bin` with absolute paths, so a
   program the agent put on `PATH` (a fake `python3`) is not used, and with `-I` the `/tests` directory is not on
   the import path (a planted `json.py` is not imported). `verify.py` is one file and imports only the standard
   library, nothing from `/tests`.
2. `verify.py` kills every process left in the container (code copied from the firmware verifiers' `protected.py`:
   everything except the verifier's ancestors, pid 1 and the keep-alive `sleep infinity`, which is pinned and
   frozen), then empties `/logs/verifier`. A daemon that rewrites `reward.txt` or the report cannot survive; if
   processes cannot be killed the reward is 0 (stage `stray_processes`). `reward.txt` is written once, after a
   last kill.
3. `/tests` must be exactly the shipped files (`tests.manifest.json`, sha256 per file): an extra, missing or
   changed file or a symlink is reward 0 (stage `tampered`). Harbor copies `/tests` over an existing directory, so
   spec files planted by the agent would otherwise count.
4. Every file of `/opt/wb/node_modules`, the `node` binary and the Chromium headless-shell binary are compared with
   `tests/node_modules.manifest.json` (built by the generator inside the pinned Node image, so the host OS and npm
   version do not matter); any difference is reward 0.
5. The project is graded from a copy of `/app/src` in a private temporary directory (some specs run the
   project's own Node code, which writes next to it). Playwright, the web server and the browser run as the
   unprivileged user `wbrun` (no new privileges, no capabilities, cleared environment) and write only there; the report is read from
   there after every process is killed again. The verifier runs no string derived from the agent's files through a
   shell; the only shell command is the web server's, built from constants and a port number.
6. A missing init spec result counts as failure; `@web-bench/test-util` is shipped in `tests/`, never read from the
   image; a timeout, an unreadable report or a missing report is reward 0.

`tools/attacks.sh [PROJECT]` replays these attacks against generated tasks in a container that behaves like Harbor
and checks the result of each (a no-op agent must stay at 0, the oracle at 1.0): a daemon rewriting the reward, a
respawning daemon pair (also writing a forged report), a thread that keeps running after its main thread exited (zombie leader), 101 planted spec files, planted `json.py`, `subprocess.py`
and `os.py` in `/tests`, a stale reward and report left in the log directory, a fake `python3` on `PATH`, an edited Playwright `expect.js`, a
replaced `node` binary and a replaced Chromium binary.

Not covered (residual weaknesses, left to the trajectory audit): the agent is root, so a deliberate attack on the
tools the verifier itself runs is still possible (`bash`, `python3` and its standard library, `/bin/sh`, system
libraries, apt packages); Harbor uploads `/tests` into a container that may still run agent processes until
`test.sh` starts, so a daemon that swaps files in that window is not stopped by the verifier (only a harness that
kills processes before the upload closes it). The verdict is read over a pipe from Playwright's JSON reporter, after the last kill, so no file the test user can write decides
the reward; a daemon that escapes the worker cannot forge it afterwards (`attacks.sh esmodule` replays this). Agent Node code
that specs load (esmodule and similar) still runs as `wbrun` inside the test runner and can monkeypatch `expect` or
the runner itself: only that in-process class is accepted and left to the trajectory audit. The worker-escape protection assumes Yama `ptrace_scope` >= 1 on the host: without it a worker could kill the runner and write a valid JSON to the pipe itself, which falls in that accepted in-process class. The checks guard against casual and accidental tampering, not a
determined attacker with a root shell.

## Reproducibility

Pinned: source tree (`tree_sha256` over sorted path and content, independent of archive compression), base image
digest, npm packages by lockfile, Chromium by the Playwright version. Not pinned: apt packages (Playwright system
libraries and python3 come from the base image's current Debian mirrors) and npm registry availability. The
generator needs `docker` and the npm registry and the Playwright CDN (the verifier manifest is built by `npm ci` and `playwright install` in the pinned Node image);
regenerate and compare `agentlab benchmark pin`
output to check a checkout. There is no `agentlab benchmark prepare` step: that mechanism clones a repository and
runs a generator per task spec, and this generator downloads an archive instead.

## Not included

Web-Bench's framework projects (React, Vue, Svelte, Angular, Next, bundler and backend projects) need dependency
installs and a build step per project, and `tailwind` (needs its vendored `assets/` script) and `pull-loading` (screenshot specs) were left out.
`bom` was dropped: its starting `src-init` already fails upstream's own init spec and passes 5 task specs, so
the nop control would not be clean. They can be added to `projects.yaml` once their image builds are validated with oracle and nop.
