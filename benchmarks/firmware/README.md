# firmware: repository tasks from public BMC and BIOS history

Executable, hidden-test tasks built from real upstream commits (SWE-bench style): the agent gets a rewritten
problem statement and the repository at the parent commit; the verifier applies the commit's test changes,
builds, and runs them. Reward 1.0 only if every fail-to-pass test passes and every pass-to-pass suite still passes.

Unit tests only. No hardware, no QEMU boot: a pass here is **not** evidence of working on real hardware.

| Part | Where |
|---|---|
| Task metadata (committed) | `tasks/<id>/task.yaml`, `problem.md`, `p2p.txt` |
| Generated Harbor tasks (not committed) | `generated/tasks/<id>/` |
| Generator | `tools/make_task.py` (`--fill-hash` first, to pin the upstream archive) |
| Fail-to-pass discovery | `tools/discover_f2p.sh` |
| Pass-to-pass derivation (3 runs, flaky suites drop out) | `tools/derive_p2p.sh` |
| Verifier | `tools/verify.py` and `tools/meson_audit.py` (copied into each task) |

Upstream source is never stored here; the image downloads the base-commit archive and checks its sha256. The
gold commit is not in the image. Upstream licences: OpenBMC repositories Apache-2.0, EDK II BSD-2-Clause-Patent.

Admission rule: oracle must solve it and nop must not, on Harbor, before the task enters a profile. Method and
yield estimates: [docs/reports/firmware-benchmark-feasibility.md](../../docs/reports/firmware-benchmark-feasibility.md).

## Generate the tasks

`generated/` is not committed, so a fresh checkout skips `firmware-*` in `agentlab benchmark run` ("tasks not
generated"). Generate them with one command:

```bash
uv run agentlab benchmark prepare --suite bmc   # clones upstream into .cache/benchmark-sources, then checks the pins
```

Each catalog entry lists its `prepare:` steps (upstream repository, generator script, task spec glob). The command
clones each repository once, runs the generator for every task spec, and fails if a profile's `tasks_hash` differs
from the pinned one. Adding a generated benchmark means adding its steps to the entry, not to this README.

The verifier replaces every file under the task's test paths with the pristine base-commit copy it ships in
`tests/base_tests.tar.gz` (uploaded after the agent finished), so tests the agent edited or committed do not count.

## What the grader does not defend against

The agent and the verifier share one container and the agent is root (Harbor runs the verifier in the agent's
environment). The verifier restores the hidden test files from a copy that is not in the image. The build files
are the agent's, so before building it walks the file system (lstat, symlinks never followed) and compares
every protected path (`tools/protected.py`: meson.build, meson options, subprojects/, wraps, Makefiles, CMake
files, ...), untracked and git-ignored files included, with the base: the upstream blob ids and modes pinned
in `config.json`, and for files the image build added (vendored subprojects) the image commit recorded in
`/opt/fw-base-ref` (one root commit; a ref that is not a root commit is refused). It hashes the raw bytes
itself and reads only object data from git, with the system and global git config off and fsmonitor, hooks
and attributes overridden, so skip-worktree, assume-unchanged, clean filters and git config cannot hide or
run anything. A protected path that was modified, added, deleted, replaced by a symlink (or under one) or
given another mode, unless the gold patch itself modifies it, gives reward 0.0 with stage `tampered`;
`details.json` lists the paths, so a legitimate alternative solution that is flagged can be audited. Paths
under the test paths are restored and not compared. A `config.json` without the `protected` section gives
stage `config_error`. Repository code also runs during the build and the test run (meson `run_command` generators, custom
targets, agent code linked into a test), and could leave a daemon that restores a file, swaps a built binary
or rewrites the reward later. The verifier therefore first kills every process left in the container
except its own ancestors and the container's `sleep infinity` keep-alive (freeze with SIGSTOP, then SIGKILL,
until none is left; kernel threads are told apart by `PF_KTHREAD`, not by an empty command line, and a zombie is skipped only if it is the sole thread of its process, so a zombie leader whose other threads still run is killed; Harbor 0.27.0 does not clean up before it runs the verifier; outside a container it
refuses with stage `env_error`). The keep-alive is pinned once, at the start: the oldest `sleep infinity`
child of pid 1 that started within 2 s of pid 1, with no `LD_*` variable, no non-system file mapped and no
`/etc/ld.so.preload`; it is stopped with SIGSTOP and never continued (a stopped child keeps the container up
and none of its threads can run), and every lookalike is killed. If pid 1 or the keep-alive do not check
out, or `kernel.yama.ptrace_scope` is 0, the verifier stops with `env_error`: what keeps a root process in
the container from writing into pid 1 is Yama (scope 1 allows ptrace of descendants only), not
CAP_SYS_PTRACE. It then makes `/app`, `/tests` and `/logs/verifier` root-owned and not
writable by others, empties `/tmp`, `/var/tmp`, `/dev/shm` and `/home/fwbuild`, and runs configure, build
and every test run as the unprivileged user `fwbuild` (created in the Dockerfile) with a cleared
environment, no supplementary groups, `no_new_privs` and an empty capability bounding set, so a setuid or
file-capability binary planted earlier cannot give it root. Its only writable path is a fresh `build/`.
After each such step it kills every process except the verifier's ancestors and the keep-alive (not only
those owned by `fwbuild`; stage `env_error` if anything survives) and, in `finish()`, once more before
it writes `reward.txt` and `details.json` as root. `test.sh` starts the verifier as `env -i PATH=/usr/bin:/bin /usr/bin/python3 -I -S /tests/verify.py`, so a
planted `/usr/local/bin/python3` or a `/tests/json.py` is never used. Harbor merges its upload into `/tests`,
so before it imports anything the verifier (standard library only) checks that `/tests` holds exactly the
shipped files: the sha256 of each is in a `MANIFEST` filled in by `make_task.seal_tests`, and an extra file
(also a `__pycache__`), a changed file or a symlink is stage `tampered`. A stack can add exact tokens or token
pairs to the compile and link allow-lists with `extra_allowed` in `config.json` (for example
`["-U_FORTIFY_SOURCE"]` or `["-x", "assembler-with-cpp"]`, no patterns); the ones used are listed in
`details.json` as `extra_allowed_used`. Right after configure the verifier records the sha of
every `*.ninja` file, `meson-info/` and `meson-private/` and makes them root-owned and read-only, so a
reconfigure during the build fails and any replacement (stage `tampered`, `build/<file>`) is detected before
the verifier trusts anything. Every test executable and the objects of its own test sources are then deleted
and rebuilt by the verifier as `fwbuild`: only the compile commands of those objects and the link command
from `ninja -t commands` run (ninja never builds, so no generator or reconfigure runs), and each command must
be a plain compiler or linker under `/usr/bin` with no shell wrapper, script or `meson --internal`. The
compile flags of the test objects are an allow-list (known `-W`/`-O`/`-std`/`-f` flags, `-I`/`-isystem` under
`/app` or `/usr`, `-include` only of a restored test file; `-B`, `-wrapper`, `-specs`, `-fplugin`, `@file`,
`-x`, `--sysroot`, `-U` and the rest are refused), also for a plan edited while `meson setup` ran, and the
gtest header check reads the compiler's own depfile, not `.ninja_deps`. `ld.so --list` then resolves every
library of each test executable as the build user: gtest and gmock must come from `/usr`, every other
library under `build/` must be an audited library target (its sha is rechecked before the run); a test executable or build library with `DT_AUDIT` or `DT_DEPAUDIT`
is refused. The verifier treats everything under `build/` (introspection JSON, `*.ninja`) as untrusted data:
the root-owned verifier runs no shell string at all, `meson introspect` and `ninja -t commands` run as
`fwbuild`, and a target is used only if its output is a plain path (`[\w./+-]`) and an output of the frozen
`build.ninja`. The
executables are audited and their sha recorded right after that, before any test runs; then `build/` is made
root-owned and read-only (`meson-logs/` included), so a test cannot drop a library or object into
it later, and the libraries are resolved again right before each test run. Test executables never run as the
build user and `meson test` is not used: the verifier (root) runs each pass-to-pass test of `meson introspect
--tests` and each F2P executable itself, as a child, as a second unprivileged user `fwtest` (`setpriv` with no new
privileges and no capabilities, cleared environment, a private D-Bus session bus, an argument vector and no shell
string). The verdict is the exit status the verifier reads from its own child, and the output goes to an anonymous
file it opened, so no log, report or file that test code, a library linked into it or a daemon it leaves behind
can write is read as a result (F2P of the meson stacks also reads a gtest XML report from the fresh
`/home/fwtest`, but only together with exit status 0 and the pass line); everything left running is killed
after each test. Tests run in a fresh `/home/fwtest` as their working directory, because some tests create scratch
directories in the current directory. A binary or a test
object swapped or forged during the build step is gone. The sha of an audited executable is rechecked right before it runs, a test binary must be an ELF file, and
the raw-hash snapshots of the restored tests and protected files (taken after the restore, compared after
the build, the test run and the F2P run; stage `tampered`) stay as a second line. What is left: repository
code that runs inside a step and rewrites a generated header or an object of agent (non-test) library code while that step runs, which
the audit of link lines and `main` only partly covers; agent code
linked into the test binary that prints a pass in-process, including agent headers that redefine gtest macros
for the whole test binary; and the root-phase risks below (a `/etc/ld.so.preload` written during the root phase
counts as a toolchain change; the verifier refuses a non-empty one only as a check on the keep-alive).
Other residual risk: as root, during its own phase, the agent could change the toolchain or the kernel
settings of the container, or build a new root commit that reproduces every pinned blob and also
holds its own extra protected file, point `/opt/fw-base-ref` at it (a commit that misses a pinned blob is
refused) and so slip in a file the upstream base does not have, or replace tools the verifier runs; read
the trajectory of a solved task that touches `/opt`, `.git` or `/usr`.
After building it also audits every executable whose result it trusts (the F2P executables and the test
executables behind the P2P suites) with `tools/meson_audit.py`, using what meson and ninja report: exactly one
target has the output name and that exact path is run; its sources are test files; its link line has only known
flags, its own objects and libraries from the build or system directories; no build-dir library and no object
compiled from a non-test source defines `main`; its test objects are compiled without `-include` or macros that
redefine gtest and include the system gtest headers. A stand-in executable (an overridden `gtest`/`gmock`
dependency, a `main` added to a source library, a same-named custom target) gets reward 0. A command that times
out counts as failed. It does not stop an agent that deliberately
replaces system tools (`python3`, `git`, `meson`) or patches the compiler during its own root phase (background processes
that rewrite `reward.txt` are killed before and after every step). Treat a solved task with an unusually small diff or an agent trajectory that touches
build files, `/usr` or `/logs` as suspect and read the trajectory.

## Repositories and per-repo build profiles

A task without a `build` key in `task.yaml` is an sdbusplus task and uses the original template (output unchanged, the
catalog hashes depend on it). Other OpenBMC meson/gtest repositories set:

```yaml
build:
  profile: openbmc-meson        # Dockerfile template with gcc-15, meson, distro Boost/gtest/nlohmann-json
  apt_extra: [libzstd-dev]      # packages on top of the common set
  setup: meson setup build ...  # configure command run by the verifier and by discover_f2p.sh
  vendored:                     # pinned archives unpacked into the source tree (sha256 checked), instead of
    - {repo: openbmc/sdbusplus, commit: <sha>, sha256: <sha256>, dest: subprojects/sdbusplus}  # `revision = HEAD` wraps
  prepare: [cd /app && meson subprojects download libgpiod]   # optional RUN lines (wrap-file downloads are hash pinned)
```

Vendored projects are pinned to the last upstream commit before the committer date of the base commit.
`tools/verify_meson.py` replaces `verify.py` for these tasks.
The build runs `ninja -j 4`: with the default job count (cores + 2) parallel bmcweb compiles exceed the 16 GiB container limit and the kernel OOM-kills one, which shows up as `build_failed` on some runs only. When a build fails the verifier keeps the `FAILED`/`error:` lines in `details.json`.
Resource limit per task: 8 CPUs and 16 GiB (`task.toml`), one build at `-j 4`. Four such tasks at once (4 x 16 GiB) ran without OOM kills on the validation host (stress test: four concurrent oracle verifies of bmcweb-1a972a35, 4/4 graded 1.0, OOMKilled=false, run as `docker run -d --cpus 8 --memory 16g -v <task>/tests:/tests:ro -v <task>/solution:/solution:ro <image> bash -c 'bash /solution/solve.sh; bash /tests/test.sh'` x 4); with the default job count two or three of four concurrent builds of the same task were OOM-killed (two runs of the experiment) (`docker inspect` OOMKilled=true on the g++ of `redfish-core/src/redfish.cpp`; per-container results of the default-job-count run are in `/data3/users/oliver/experiments/agentlab/bmc-expand-runs/oom-stress/stress{1..4}.out`: two of four graded 1.0, two `build_failed`). A command that exceeds its time limit counts as failed (exit 124, `timeout` in the output), it does not crash the verifier. Size concurrency as tasks x 16 GiB of host memory. The sdbusplus tasks use `verify.py` and are not affected.
Besides the rules of `verify.py` it runs each F2P executable (the introspected path of the one executable target
with that name, not a file found by name under `build/`) with `--gtest_output=xml` to a fresh random path and
requires that report to list the case as run without failure, so an executable that prints the pass line and exits
early fails. An F2P executable may link library code outside the test paths (dbus-sensors) when the meson file
that defines it is under the test paths. Residual risk, in addition to the section below: library code that is
linked into such an executable (or `add_project_arguments` in the root `meson.build`, which the agent controls)
can still forge both the pass line and the XML report; read the trajectory of an unexpectedly easy solve.

Environment notes: bmcweb builds with `-Db_lto=false` (LTO objects in the static library lack a symbol table with plain
`ar`, which showed up as undefined Boost asio symbols); bases older than the Boost 1.90 upgrade (2026-03-25) do not build
with the distro Boost; dbus-sensors needs libgpiod 1.x (wrap), and Docker's default seccomp profile blocks io_uring, so
the nvidia-gpu suite cannot pass in a container and is left out of pass-to-pass.

## Difficulty rule (`difficulty_estimate`)

From the gold patch only, never from any model result: `hard` = at least 3 gold files or more than 60 changed gold
lines; `medium` = 2 gold files, or 16-60 changed lines, or at least 3 fail-to-pass cases; otherwise `easy`.
