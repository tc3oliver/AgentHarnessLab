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
| EDK II (BIOS/UEFI) variant | `tools/make_edk2_task.py`, `tools/verify_edk2.py`, `tools/discover_edk2.sh`, `tools/fetch_source_edk2.py`; `derive_p2p.sh` is reused. Generated into `generated/bios-tasks/` |

EDK II tasks (`stack: edk2-host`): the image holds the base-commit archive plus the git submodules the host DSC
needs (pinned by gitlink commit), `gcc`, `nasm`, `iasl`. The verifier builds BaseTools and the task's host-test
DSC (`-b NOOPT`, built with AddressSanitizer) and runs every GoogleTest case in its own process, so an ASan abort
fails only that case. Test ids are `binary::Suite.Case`. Leak detection is off (`detect_leaks=0`). cmocka-based
binaries (UnitTest framework) are run once and read from the XML report cmocka writes.

Author an EDK II task (generating the pinned set is `uv run agentlab benchmark prepare --suite bios`; the commands below are for adding or checking a task, with `generated/bios-tasks/` filled by `prepare` or by hand):

```bash
python tools/make_edk2_task.py tasks/<id> --clone <edk2-clone> --fill-hash   # once: pin the archive sha256
tools/discover_edk2.sh generated/bios-tasks/<id>   # fail-to-pass candidates
tools/derive_p2p.sh generated/bios-tasks/<id> 3    # pass-to-pass from 3 runs, flaky cases drop out
tools/tamper_control.sh generated/bios-tasks/<id>  # emptied tests and headers must not survive
```

Upstream source is never stored here; the image downloads the base-commit archive and checks its sha256. The
gold commit is not in the image. Upstream licences: OpenBMC repositories Apache-2.0, EDK II BSD-2-Clause-Patent.

Admission rule: oracle must solve it and nop must not, on Harbor, before the task enters a profile. Method and
yield estimates: [docs/reports/firmware-benchmark-feasibility.md](../../docs/reports/firmware-benchmark-feasibility.md).

## Generate the tasks

`generated/` is not committed, so a fresh checkout skips `firmware-*` in `agentlab benchmark run` ("tasks not
generated"). Generate them with one command:

```bash
uv run agentlab benchmark prepare --suite bmc   # (or `--suite bios`) clones upstream into .cache/benchmark-sources, then checks the pins
```

Each catalog entry lists its `prepare:` steps (upstream repository, generator script, task spec glob). The command
clones each repository once, runs the generator for every task spec, and fails if a profile's `tasks_hash` differs
from the pinned one. Adding a generated benchmark means adding its steps to the entry, not to this README.

The verifier replaces every file under the task's test paths with the pristine base-commit copy it ships in
`tests/base_tests.tar.gz` (uploaded after the agent finished), so tests the agent edited or committed do not count.

## What the grader does not defend against

The agent is root in its own container. It is not graded there: every firmware task sets
`[verifier] environment_mode = "separate"` and declares `/app` as its only artifact, so Harbor copies `/app` out,
stops the agent's container, starts a new one from the same image, puts `/app` into it and only then uploads
`/tests` and runs the verifier. No process, tool, library, environment or file outside `/app` that the agent left
behind takes part in the grading. (In a shared container this cannot be fixed from inside: a root process that waits
for `/tests/verify.py` can kill it and write `reward.txt` itself.) A verifier run in the agent's own container,
by hand or by a runner that ignores `environment_mode`, does not have this protection. The per-step process
controls below were written for a shared container; they still matter for processes that the repository's own build
and tests start, and are kept as a second line. Harbor keeps the collected `/app` under the trial's `artifacts/`,
so plan disk space for it.

The verifier restores the hidden test files from a copy that is not in the image. The build files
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
under the test paths are restored and not compared. Every tree object read from `/app/.git` is hashed again. Before the
first build step the repository's own config, hooks and attributes are replaced by a minimal config, since build
scripts call git. A Kconfig or defconfig the gold patch changes may be edited, but not with a new line that holds
`$` or a `source`. An
ordinary build in `/app` is not tampering: the empty `subprojects/.wraplock` and meson build directories of another
name are skipped, and `__pycache__` directories the image does not have are deleted before anything runs. A `config.json` without the `protected` section gives
stage `config_error`. Repository code also runs during the build and the test run (meson `run_command` generators, custom
targets, agent code linked into a test), and could leave a daemon that restores a file, swaps a built binary
or rewrites the reward later. The very first thing every verifier does, before it reads or trusts anything in `/tests`, is that kill, from a small stdlib-only boot block (`tools/boot_block.txt`, copied into each verifier by `tools/sync_boot.py` and checked by `tests/test_firmware_boot.py`): a root daemon left behind cannot outlive the first line, so an early exit (a planted file in `/tests`, an exception) cannot be overwritten with 1.0 afterwards. Every uncaught exception ends in 0.0 written after another kill, a kernel thread is recognized by `PF_KTHREAD` and never by an empty command line, and a zombie is skipped only if it has no other thread. The helpers are run from the very bytes that were hashed (`boot_load`: no import system, no `__pycache__`; the interpreter runs with `-B`), so a file swapped between the hash check and its use, or a forged `.pyc`, is never used. `/tests` must hold exactly the shipped regular files and directories (a link, FIFO, socket, device or an extra or empty directory is `tampered`). The hidden test patch is applied by `protected.apply_patch`, never by `git apply` run in `/app`: the agent owns `/app/.git/config`, `.git/info/attributes` and `.gitattributes`, so a plain `git apply` would run the agent's `filter.*.clean` command as root. The patch bytes are read once through `boot_read` and fed on stdin to git run against its own empty bare repository, with no global, system or attributes config, no template, no hooks, no lazy fetch, and everything is killed afterwards. The verifier then kills again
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
`details.json` as `extra_allowed_used`. While configure runs, every file the agent
added and every script it changed is out of the tree (`protected.AgentFilesAside`): meson imports python modules
with `/app` as working directory, so an added `inflection.py` could otherwise rewrite the plan before it is frozen.
Tasks whose gold patch changes a `meson.build` are therefore not admitted. Right after configure the verifier records the sha of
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
after each test. `/tmp`, `/var/tmp` and `/dev/shm` are emptied after the build and before every test, so nothing an earlier step or test left there reaches a later one. A test environment (from `meson introspect`) that sets `LD_*`, `GCONV_PATH`, `LOCPATH`, `NLSPATH`, `HOSTALIASES`, `BASH_ENV` or `ENV` gives reward 0.0 with stage `tampered`; the one accepted exception is meson's own `LD_LIBRARY_PATH` when every entry is inside the (read-only) build directory, and the library audit resolves with that same value. A file the verifier reads from the test user's home (the gtest XML report) is read only if it is a plain file of at most 1 MiB. Tests run in a fresh `/home/fwtest` as their working directory, because some tests create scratch
directories in the current directory. A binary or a test
object swapped or forged during the build step is gone. The sha of an audited executable is rechecked right before it runs, a test binary must be an ELF file, and
the raw-hash snapshots of the restored tests and protected files (taken after the restore, compared after
the build, the test run and the F2P run; stage `tampered`) stay as a second line. What is left: repository
code that runs inside a step and rewrites a generated header or an object of agent (non-test) library code while that step runs, which
the audit of link lines and `main` only partly covers; agent code
linked into the test binary that prints a pass in-process, including agent headers that redefine gtest macros
for the whole test binary. That is the accepted residual risk. Changes to the
toolchain, `/etc/ld.so.preload`, `/opt/fw-base-ref` or any other path outside `/app` stay in the agent's container
and do not reach the grading one.
After building it also audits every executable whose result it trusts (the F2P executables and the test
executables behind the P2P suites) with `tools/meson_audit.py`, using what meson and ninja report: exactly one
target has the output name and that exact path is run; its sources are test files; its link line has only known
flags, its own objects and libraries from the build or system directories; no build-dir library and no object
compiled from a non-test source defines `main`; its test objects are compiled without `-include` or macros that
redefine gtest and include the system gtest headers. A stand-in executable (an overridden `gtest`/`gmock`
dependency, a `main` added to a source library, a same-named custom target) gets reward 0. A command that times
out counts as failed. Treat a solved task with an unusually small diff, or a trajectory that touches build files, as suspect and read
the trajectory.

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
Resource limit per task: 8 CPUs and 16 GiB (`task.toml`), one build at `-j 4`. Four such tasks at once (4 x 16 GiB) ran without OOM kills on the validation host (stress test: four concurrent oracle verifies of bmcweb-1a972a35, 4/4 graded 1.0, OOMKilled=false, run as `docker run -d --cpus 8 --memory 16g -v <task>/tests:/tests:ro -v <task>/solution:/solution:ro <image> bash -c 'bash /solution/solve.sh; bash /tests/test.sh'` x 4); with the default job count two or three of four concurrent builds of the same task were OOM-killed (two runs of the experiment) (`docker inspect` OOMKilled=true on the g++ of `redfish-core/src/redfish.cpp`; per-container result of the default-job-count run: two of four graded 1.0, two `build_failed`). A command that exceeds its time limit counts as failed (exit 124, `timeout` in the output), it does not crash the verifier. Size concurrency as tasks x 16 GiB of host memory. The sdbusplus tasks use `verify.py` and are not affected.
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

### EDK II task set (`firmware-bios`)

Contamination risk is judged against a model whose training data ends in 2026-06: commits from 2026-07 on are
`low`, earlier ones `medium` (2025 to 2026-06) or `high` (older). Range tasks take `base` and `gold` from two
related commits (fix and test landed separately upstream).

| Task | Area | Runner | Commit date | Contamination | Difficulty |
|---|---|---|---|---|---|
| `edk2__edk2-9bf69ed7` | NetworkPkg Dhcp6Dxe option bounds | GoogleTest | 2026-05-30 | medium | easy |
| `edk2__edk2-c76be9ac` | NetworkPkg IScsiDxe RootPath parser | GoogleTest | 2026-08-06 | low | easy |
| `edk2__edk2-2d7db606` | NetworkPkg Ip6Dxe extension headers | GoogleTest | 2026-09-09 | low | medium |
| `edk2__edk2-ae61e336` | MdeModulePkg DXE/PEI core, resource HOB v2 | GoogleTest | 2026-07-28 | low | medium |
| `edk2__edk2-c7b27944` | SecurityPkg Tpm2 measured boot, PE image event size | cmocka | 2024-01-12 | high | medium |
| `edk2__edk2-ad45ea45` | UefiCpuPkg MmSaveStateLib OOB write (range) | cmocka | 2026-11-03 | low | medium |
| `edk2__edk2-046b1471` | StandaloneMmPkg MmCommunicationDxe overflow (range) | GoogleTest | 2026-08-24 | low | easy |
| `edk2__edk2-0223bdd4` | FmpDevicePkg capsule depex DECLARE_LENGTH | cmocka | 2023-12-19 | high | medium |

Tamper control: `tools/tamper_control.sh <generated task>` commits emptied test files in the image and runs the
verifier with no solution. Expected: reward 0.0 and the real tests run (`graded` with fail-to-pass failures);
for `c7b27944`, whose tests need the new API, the result is `build_failed` on the restored pristine tests.
cmocka binaries (UnitTest framework) are run once and parsed from `[ OK ]`/`[ FAILED ]` lines; their test ids
are the test descriptions.

Fail-to-pass validity: stage of the verifier at base plus `test.patch` (hidden tests applied, no fix). `graded` means
the tests build and the fail-to-pass cases fail at run time, so nop = 0 reflects the missing fix. `build_failed` means the
tests need new symbols; `problem.md` names them.

| Task | Stage at base + test.patch | Fail-to-pass |
|---|---|---|
| `9bf69ed7` | graded | 4 fail at run time |
| `c76be9ac` | graded | 1 fails at run time |
| `2d7db606` | graded | 3 fail at run time |
| `ae61e336` | graded | 1 fails at run time |
| `c7b27944` | build_failed | needs `SanitizePeImageEventSize()` (named in `problem.md`) |
| `ad45ea45` | graded | 2 fail at run time |
| `046b1471` | graded | 2 fail at run time |
| `0223bdd4` | graded | 1 fails at run time |

Grading integrity: before `test.patch`, the verifier restores `UnitTestFrameworkPkg` (with the GoogleTest, cmocka
and subhook submodules) `MdePkg/Test` and `BaseTools` (build tools and `tools_def` templates; `Conf/*.txt` is regenerated) from
`tests/base_trusted.tar.gz`, then every file under `test_paths` from
`tests/base_tests.tar.gz`. GoogleTest cases are judged from gtest's JSON report and cmocka cases from the XML
file cmocka writes, never from stdout; a timeout anywhere gives reward 0 with `details.json`.

Threat model, edk2: the verifier trusts the restored framework, tests and toolchain. The code under test is the only
agent-controlled code that runs inside the test processes, so it can still corrupt its own process (for example write
a forged report): verdicts are read from gtest JSON and cmocka XML written through restored code, not from stdout,
which closes the simple forgery but is not a sandbox. Quick profile rule: only tasks with contamination `low` or
`medium`, spread over distinct areas; smoke is the two easiest `low` tasks in different areas. The rule does not use
any baseline outcome.

Licences: the task images contain third-party submodules (OpenSSL, mbedTLS, cmocka, GoogleTest, subhook, brotli,
MIPI SyS-T) under their own licences, fetched at build time by pinned commit. None is committed here.

## Hash history of `firmware-bios`

The baseline run `baseline-qwen38-flash-next-bios-full` (code `5a76253`) was made on the first pinned set, `firmware-bios` `fb0f23a7bded9507d3d9b0eedd731cbc2e3071b0c7780f3ba28eeac057e61050`. The pins
changed afterwards for these reasons only: (1) the generator writes full blob ids in `gold.patch` and
`test.patch`, so the bytes no longer depend on the size of the clone that produced them (a fresh full clone gave
different abbreviated ids than a blobless one); (2) the generator ignores user and system git configuration;
(3) the edk2 verifier skips `Build` and `Conf` only at the tree root. The task sources, statements and test
content are unchanged by (1) and (2); (3) changes `verify.py` in every task. The bios suite version is 2 for this
reason.

## coreboot (boot firmware, GPL-2.0-only)

Four tasks from public coreboot history, stack `coreboot-host` in `tools/make_edk2_task.py`, verifier
`tools/verify_coreboot.py`. Generate with
`uv run agentlab benchmark prepare --suite bios`.
The image fetches the base commit archive (sha256-checked) plus the `3rdparty/vboot` and `3rdparty/cmocka`
submodules by commit; the GPL-2.0-only source is never committed. `tests/` and the cmocka submodule are restored
from pristine tarballs before the hidden patch is applied, and verdicts are read from the cmocka XML report.
Oracle 4/4 and nop 0/4 on Harbor 0.27.0; tamper control scores 0.0 on all four.

| task | area | date | contamination |
| --- | --- | --- | --- |
| coreboot-d34d28b2 | EFI variable store lookups | 2026-11 | low |
| coreboot-ef8bad34 | SPD cache region size | 2026-10 | low |
| coreboot-406ad763 | AMD MADT disabled domains | 2026-10 | low |
| coreboot-078a5a0e | strnlen pointer overflow | 2024-08 | high (not in quick) |
| coreboot-6a803d8d | fw_config override mask: new API across lib, coreboot table, libpayload and 4 mainboards (17 files) | 2026-09 | low |

Rejected: `558950509` (the new test is built only when the AMD openSIL sources, absent from the archive, are
present, so it never runs); `b3caf8046` (the test reads the changed struct field, so the statement would have to
name it).

U-Boot sandbox: `verify_uboot.py` and the `uboot-sandbox` stack are drafted. `sandbox_defconfig` builds in about
a minute, but `ut all` aborts in the bootdev and bootflow suites on this host (dlmalloc assertion), so only
per-suite `ut <suite>` runs are usable and no U-Boot task is admitted yet.

Residual risk (coreboot and U-Boot): the root `Makefile`, `Makefile.mk` and everything under `src/` (or `lib/`,
`drivers/`) are agent-controlled and are built into the test binaries, so a solution could add a stand-in test
binary that writes a forged cmocka XML report or `ut` output. Only `tests/` (coreboot, plus the cmocka
submodule) or `test/` and `include/test/` (U-Boot) are restored. The verdicts are read from files and process
output the binaries produce, so this is a proxy, not a sandboxed grader. Controls: `tools/tamper_control.sh`
(emptied test files score 0.0), `tools/mutation_control.sh` (a deliberately wrong fix that satisfies the
fail-to-pass tests must still score 0.0 through pass-to-pass; recorded for coreboot-ef8bad34, coreboot-078a5a0e
and u-boot-c1958b5f), and a generator guard that refuses to write a task whose `config.json` pass_to_pass differs
from `p2p.txt`.

## Stability (oracle x3, nop x1, Harbor 0.27.0, n_concurrent 2, 8 CPUs)

| dataset | tasks | oracle runs | oracle result | wall time per oracle run | nop |
| --- | --- | --- | --- | --- | --- |
| firmware-bios (edk2) | 8 | 3 | 8/8 each, no flaky task | 143-146 s | 0/8 |
| firmware-coreboot | 4 | 3 | 4/4 each, no flaky task | 38-40 s | 0/4 |
| firmware-uboot | 3 | 3 | 3/3 each, no flaky task | 129-133 s | 0/3 |

Pass-to-pass lists come from three runs of the gold tree (intersection). The U-Boot `dm` suite has about 18 tests
that fail on this host (they need disk images that the Python test harness creates); they fail in every run and so
are in neither list. U-Boot `ut all` aborts in the bootdev/bootflow suites, so the verifier runs one `ut <suite>`
per configured suite (`lib`, `dm`); the bootstd suites are not used.

## U-Boot sandbox (GPL-2.0-or-later)

Three tasks (stack `uboot-sandbox`, verifier `tools/verify_uboot.py`): lmb allocation limit, UBI last-LEB size of
static volumes, UBI VID header `data_size`; all 2026-11, contamination low. Not admitted. Observed: `7cf8ccaf7` (the bootstd suite aborts on this host, so its test cannot be graded
reliably); `3158b8443` (its test is in the `image` suite, which lists no tests in the sandbox build, so it would
need an SPL build). Not evaluated, no verdict on their quality: `3d09ec64e`, `c3c81951f` (from the diff stat, the
test change adjusts expected values or the test itself) and `300cdfa08`.

## edk2 candidates not admitted in this round

BaseLib, BasePeCoffLib, UefiLib and the variable drivers (`aedcaa3d`, `c95233b8`, `6278bbb8`, `f4243d57`,
`f24679c8`, `741ef9ce`, `0049ac17`): the upstream fix commits carry no host test and no later commit adds one, so
a hidden test would have to be written by us; skipped.

## What a ~20-task quick profile would still need

- 8 to 10 more low/medium-risk tasks across more areas: edk2 has 6 eligible today, coreboot 3, U-Boot 3 (12 total).
- U-Boot tasks outside `lib` and `dm` (needs the bootstd suite to run stably on this host, or an SPL build).
- coreboot tasks beyond `tests/` unit tests (for example the AMD openSIL tests need vendor sources that are not in
  the archive).
- Fix-and-test pairs in edk2 BaseLib, PE/COFF, FV and variable code, as upstream adds host tests there.

### Hash history of `firmware-coreboot` and `firmware-uboot`

The baseline used coreboot `sha256:5035432d00b78a0ff39dace3c579a554aa1bf84782da3fdf41fd1503626b1177` and U-Boot
`sha256:5ebc6bbab7766650e1f710360c988af940ba0c45b4b254fcacfbada28d9afa7e`, made before the generator was independent
of the clone. Current pins (full profile):

- `firmware-coreboot` (current): `sha256:0aad5375e450de6bcbdf96d6382aa1c001746a8e976976bc63bbcb2d6530d23f`, for the
  same reasons as `firmware-bios` (full blob ids in the patches; no user or system git configuration) plus
  `config.json` carrying `ut_commands` only for U-Boot.
- `firmware-uboot` (current): `sha256:466fb8fbcfa61bbcac00a05939ae61fd0c70ee67e91c4e56bec62dd3552b649c`. It changed twice:
  to `sha256:ea14ff51643f8b649dc0af43baea0775bd7cebced49b866c7842908b72668809` for those reasons, then to the current
  value because `verify_uboot.py`, which is copied into every U-Boot task, now reads `ut_commands` with a default.
  The smoke and quick pins moved the same way.

Other pins pushed during review (intermediate states) are not listed. Task sources, statements and test content did
not change.

### Control results

Harbor 0.27.0, no model, manifests `dirty: false`. Run directories are under `bios-edk2-*` in the experiments root.

| Check | EDK II (8) | coreboot (4, on #81) | U-Boot (3) |
| --- | --- | --- | --- |
| oracle | 8/8 (`runs16`, commit `beb88fa`) | 4/4 (`runs16`, `beb88fa`) | 3/3 (`runs19`, `65406c9`) |
| nop | 0/8 (`runs16`, `beb88fa`) | 0/4 (`runs16`, `beb88fa`) | 0/3 (`runs19`, `65406c9`) |
| tamper control (`tools/tamper_control.sh`: emptied tests, `#error` in framework headers) | 0.0 on 7 of 8 with real test output; `c7b27944` stops at `build_failed` (its tests need a new API), so its 0 does not exercise the restore logic and is not counted as a passed tamper check | 0.0 on all 4, tests ran (`beb88fa` verifier) | 0.0 on all 3, tests ran (`65406c9` verifier) |
| mutation control (`tools/mutation_control.sh`) | not run | `ef8bad34`, `078a5a0e` | `c1958b5f` |

(`beb88fa` and `65406c9` are the commits the runs were made on; later rebases of the same content changed the hashes.)

### coreboot-6a803d8d (harder task)

Selected by objective features: the gold diff touches 17 files (library, public header, coreboot table, libpayload,
four mainboards), 14 fail-to-pass cases and 465 pass-to-pass cases. At base plus the hidden tests the unit-test
build fails (`build_failed`: the tests use the new API), so every F2P case is graded at gold only; the F2P set is
the two test binaries the commit changes (`fw_config-test`, 8 cases; `coreboot_table-test`, 6 cases). The six
`coreboot_table-test` cases mostly pass by compiling against the new struct field, so they add little signal; the
discriminating cases are the eight `fw_config-test` ones. The statement gives the behaviour and the names the tests
use; the four mainboard edits, the libpayload copy of the structure and the field position are not graded.

Controls on the dataset (5 coreboot tasks): oracle 5/5 and nop 0/5 (`bios-edk2-runs21`, run on commit `f387e38`, `dirty: false`), oracle x3
stable at 65-73 s per run.

Tamper control, two methods:

- `tools/tamper_control.sh` (emptied tests): 0.0 but `build_failed`. This is uninformative for this task: the build
  fails before any test runs, so it does not show that the restore logic works.
- `tools/tamper_gold.sh` (new): apply the gold patch in the image, replace `tests/lib/fw_config-test.c` with an
  emptied file, a `#error` file or a stand-in that exits 0, commit, run the verifier. Results: emptied 1.0, `#error`
  1.0, exit-0 stand-in 1.0 (all graded, 14 F2P and 465 P2P pass: the restore brought the real test back). The same
  exit-0 stand-in on the unpatched tree scores 0.0 (`build_failed`).

### Candidates rejected in this round

| Candidate | Reason |
| --- | --- |
| coreboot `a94e409019` (acpi package count location) | One F2P case; the test reads the new `package.width` field of the returned struct, so the statement would have to name an internal field, and the case adds little signal. |
| coreboot `e25e29977f3` (efivars store initializer) | 456 source lines and 25 test cases covering interrupted-write recovery, exact-fit stores and block layout; a fair statement would need the whole specification, which gives the implementation away. |
| U-Boot `9ab7163710d39` (interconnect DM tests) | The commit adds test infrastructure (a sandbox driver, device-tree nodes, defconfig options) and the tests for it; there is no product-code fix to ask for. |
| U-Boot `3b748d780a3` (sandbox SPI EEPROM emulator and test) | Same shape: the source part is a sandbox emulator added together with its test. |
| U-Boot `f252d228be2b` (FIT signing of config image references) | The test is a Python vboot test (`test/py`), not a `ut` suite; it needs mkimage, openssl and a pytest run, which the U-Boot verifier does not run. |

## Series tasks (method B)

A series task takes the base from the parent of the first commit of a series and the gold from the whole series: the
source and configuration changes become `gold.patch`, the series' test changes become the hidden `test.patch`. The
fail-to-pass cases are those that fail with the base source plus the series' enabling configuration and pass with
the full gold. The series is recorded in `task.yaml` under `source.series`.

| Task | Series | F2P / P2P | Evidence it is one series |
| --- | --- | --- | --- |
| `u-boot__u-boot-f3c13366` | `51abacb8d` (binop validation and heap overrun), `2b4cf320c` (tests), `8c16a9aa2` (docs), `f3c133668` (enable binop in sandbox); full ids in `task.yaml` | 5 / 16 | Merge commit `709a97a05df66e394f40d249105d0baade46f107` ("Merge tag 'efi-2027-01-rc2'", a custodian pull request) lists the four commits; `git log 51abacb8d^..f3c133668` contains only them. Supporting: one author, consecutive commits, the test commit refers to the previous commit. |
| `u-boot__u-boot-0ba7fd7e` | `bf6310133` ... `0ba7fd7e9`, eight commits (virtio queue release and transport fixes, MAINTAINERS, test); full ids in `task.yaml` | 1 / 568 | Merge commit `0ddc8d91d3f97e22ae636359a6848382783a2bad` ("Merge patch series \"virtio: Fix virtqueue teardown and probe cleanup\"", Link: https://lore.kernel.org/r/20261015111328.1269775-1-bin.meng@processmission.com); `git log 0ddc8d91d^1..0ddc8d91d^2` lists exactly these eight. F2P `dm::virtio_remove` fails at base plus the tests and passes at gold. |

For `f3c13366` the command is not built in `sandbox_defconfig` at base, so at base plus the tests none of the seven
binop tests exists. With only the defconfig change applied (command built, old source) five of them fail
(`binop_env`, `binop_invalid`, `binop_overrun`, `binop_print`, `binop_short`) and two pass (`binop_ops`,
`binop_mem`); those five are the fail-to-pass cases and the two others are pass-to-pass. The statement gives the
error-message formats and the output layout, because the tests compare them.

Controls on the dataset (5 U-Boot tasks): oracle 5/5 and nop 0/5 on `d565e28` (`bios-edk2-runs27`, `dirty: false`, status completed; the current head differs from it only in README lines). Oracle x3 stable (`runs24-s*`, made on the tree that became `da20381`, before the statement edits that `d565e28` added, which did not touch the verifier or the tests): 193-195 s per run for 5 tasks, against 144-164 s per run for the earlier 4 tasks (`runs22-s*`); the difference is the added virtio task (its build and a full `dm` suite run); I did not time it separately. Offline: for each of the two series tasks the verifier, run with `docker run --network none` on the gold tree, scores 1.0. Tamper:
`tools/tamper_gold.sh` on `test/cmd/binop.c` (binop) and `test/dm/virtio_device.c` (virtio) with an emptied file, a `#error` file and an exit-0 stand-in scores 1.0
on the gold tree (the restored test ran); the same stand-in on the unpatched tree scores 0.0; `tamper_control.sh`
scores 0.0 with real test output.

## Zephyr (platform and MCU firmware, Apache-2.0)

`firmware-zephyr` (stack `zephyr-native-sim`, `tools/verify_zephyr.py`, generated into `generated/zephyr-tasks/`)
puts the Zephyr RTOS next to the BIOS and bootloader benchmarks: Zephyr is the firmware of the MCUs and platform
controllers beside them (embedded controllers, modems, Bluetooth controllers). A task is a `tests/` change and
a source fix that Zephyr merged in one commit; the verifier builds the test with `twister` for the `native_sim`
board (host gcc, 32-bit, no Zephyr SDK) and runs it. Reward 1.0 only if every fail-to-pass twister test case
passes and every pass-to-pass case still passes; ids are twister test case identifiers.

**Candidate rule (fixed before anything was run).** Every non-merge commit on Zephyr `main` up to
`d136fb1bb1c5f45e6706904bc9ded9aa8d9f03cb` (2026-12-17), committed on or after 2025-07-01, that changes at least
one file under `tests/` and one to ten C or C++ sources outside tests, taken in sha256 order of the full commit id
(1454 candidates). No model result is used to order or select. `tools/admit_zephyr.py` runs each candidate
(base + the commit's test changes, and the commit itself, 3 runs each, 4 CPUs, 12 GiB) and keeps a JSON record
with the reason for every rejection; `zephyr-candidates.tsv` lists the 127 candidates examined for the first twenty
tasks (ranks 0 to 126) with their verdicts. Scope set by the lead for this version: tests that run on `native_sim`
and need no west module (no `modules/`, so no mbedTLS or HAL).

- Fail-to-pass: the test case is executed and `failed` at base in all 3 runs and `passed` at the commit in all 3.
  A case that twister reports as `blocked` (not run because an earlier case failed) is not fail-to-pass.
- Pass-to-pass: `passed` in all 6 runs. A case whose status differs between runs is excluded (none occurred).
- A candidate whose base does not build with the new tests (new API used by the test) is rejected, because no
  test case is executed and fails; it is a possible later extension.
- Rejected before building: the commit touches the test framework or twister (restored by the verifier).
- Every candidate that passes these checks is built, in sha256 order. Two were first set aside by judgement
  (`236a852f40a1`, a statement of about ten rules, and `c45194bb349e`, a feature built on 3 ms timing); no objective,
  measurable threshold separates them from the tasks already admitted (the source size and the timing sensitivity
  of other tasks are in the same range), so they were not excluded and are built in their sha256 position.

Outcome for the 127 candidates (the twentieth task is rank 126): 20 built, 29 not runnable on `native_sim`
(filtered by `platform_allow` or `depends_on`), 21 no case executed and failed at base (the base does not build
with the new tests, or every case is blocked), 19 need west modules (Kconfig or build refers to `modules/`;
deferred), 14 build-only tests (nothing runs), 13 tests that do not fail at base, 4 without a twister test
directory (bsim, build_all), 4 build errors at the commit, 2 touching a trusted path, 1 with nothing executed at the
commit. The first run of this admission lost 12 candidates to a Python 3.14 start-method problem in twister (see the
environment note); they were re-run after the fix, none of them was admitted.

**Profiles.** `full` is every admitted candidate, in sha256 order (20). `quick` is taken in the same order with at
most two tasks per area until 20 are reached or the candidates run out; the area is the first directory under
`tests/` of the task's FIRST test directory, as listed in `task.yaml` (`lib`, `drivers`, `bluetooth`, `net`,
`subsys`, `kernel`, `boards`; `461bdacc` lists `tests/boards/espressif/i2s` first, so its area is `boards`, not
`drivers`).
This gives 13 tasks, not 20: `net` and `subsys` have more than two candidates, and the rest are over the cap. Nothing is filtered by contamination: the
candidate pool already starts at 2025-07-01, and the cutoff rule used for the other benchmarks (2026-07) is not
applied here. `smoke` is the first two tasks of `quick` in quick order (`670f6ff3`, `236a852f`). The rules are fixed; they are
not adjusted by results. `tests/test_firmware_profiles.py` re-derives `smoke`, `quick` and `full` from the task
metadata with these rules and compares them with the catalog.

| Task | Date | Area | F2P / P2P |
|---|---|---|---|
| `zephyrproject-rtos__zephyr-670f6ff3` | 2026-11-16 | lib: sys: spsc: fix previous element indexing | 1 / 8 |
| `zephyrproject-rtos__zephyr-236a852f` | 2026-12-04 | drivers: modem: cellular: report a registration status change only | 6 / 149 |
| `zephyrproject-rtos__zephyr-c8d3b336` | 2026-11-03 | bluetooth: Bluetooth: AICS: Clear the busy flag when a discovery subscription fai | 10 / 1 |
| `zephyrproject-rtos__zephyr-c92117d3` | 2026-09-30 | net: net: http: server: fix truncated HTTP/1 header names and Content-Type | 4 / 74 |
| `zephyrproject-rtos__zephyr-995cb90f` | 2026-12-04 | drivers: modem: cellular: allow signal queries while awaiting dial | 1 / 17 |
| `zephyrproject-rtos__zephyr-15da895c` | 2026-10-21 | subsys: rtio: executor: drop mempool flags from a terminated multishot CQE | 4 / 114 |
| `zephyrproject-rtos__zephyr-bbbc0a01` | 2026-11-20 | lib: sys: linear_range: keep window value comparisons signed | 1 / 6 |
| `zephyrproject-rtos__zephyr-41e5c949` | 2026-10-08 | subsys: ec_host_cmd: spi_stm32: prevent DMA race on unexpected CS toggles | 2 / 0 |
| `zephyrproject-rtos__zephyr-c45194bb` | 2026-12-09 | subsys: mgmt: ec_host_cmd: usb: wake host on suspend with pending event | 9 / 41 |
| `zephyrproject-rtos__zephyr-cf574798` | 2026-10-07 | net: net: ipv6: mld: never report the link-scope all-nodes group | 15 / 33 |
| `zephyrproject-rtos__zephyr-48d6721c` | 2026-11-24 | subsys: cmsis_rtos_v2: fix static thread control block reuse | 1 / 35 |
| `zephyrproject-rtos__zephyr-0f62e16c` | 2026-09-10 | net: net: tcp: cap the derived window sizes at their 16 bit range | 2 / 75 |
| `zephyrproject-rtos__zephyr-d33aa342` | 2026-08-03 | net: net: mdns_responder: answer multi-question compressed DNS-SD queries | 15 / 100 |
| `zephyrproject-rtos__zephyr-ff5ee5b9` | 2026-12-15 | net: net: ptp: Fix MANAGEMENT_ERROR_STATUS TLV length without display text | 3 / 90 |
| `zephyrproject-rtos__zephyr-f50da8ed` | 2026-11-28 | net: net: tcp: Split SACK into a receiving and a sending side | 12 / 451 |
| `zephyrproject-rtos__zephyr-109b5e65` | 2026-11-03 | bluetooth: Bluetooth: AICS: Do not hold the busy flag for the description write | 10 / 0 |
| `zephyrproject-rtos__zephyr-9d0ef3cb` | 2026-10-29 | net: net: http: server: Reject frames too short for their fields | 2 / 92 |
| `zephyrproject-rtos__zephyr-a08e6b95` | 2026-09-07 | kernel: kernel: sem: do not wake pollers on reset | 6 / 22 |
| `zephyrproject-rtos__zephyr-61bc4451` | 2025-10-01 | kernel: kernel: essential work queue should not stop | 1 / 2 |
| `zephyrproject-rtos__zephyr-461bdacc` | 2026-12-04 | boards: drivers: i2s: align devicetree aliases | 45 / 0 |

Nineteen of the twenty commits are dated 2026-08 to 2026-12, after the model cutoff (2026-06); only `61bc4451` is
from 2025-10. `41e5c949`, `109b5e65` and `461bdacc` have no pass-to-pass case (new or fully renamed test directories),
so the wrong-fix mutation control does not apply to them; `c8d3b336` and `61bc4451` have one and two. Difficulty is
easy to medium: one to three source files for most; `461bdacc` is a mechanical rename of devicetree aliases in 177
files (the statement lists the mapping), `236a852f` and `c45194bb` have long statements that list every graded
rule.

**Environment.** Ubuntu image pinned by digest, apt packages from the distribution, every Python package pinned
(`ZEPHYR_PIP` in `tools/make_edk2_task.py`, including transitive ones), `gcc-multilib` for the 32-bit `native_sim`.
The image holds the base-commit archive (checked by sha256) and a `git init` of that import only, so no upstream
history and no solution is in the image. Two shims are needed for Zephyr at these commits on Ubuntu 26.04
(Python 3.14): `PYTHONPATH` carries a `sitecustomize.py` that restores the `fork` start method (3.14 defaults to
`forkserver`, which cannot pickle twister's state), and `ZEPHYR_MODULES` points to an empty module (the
build of older commits, seen on 2026-03 and 2026-05, fails at Kconfig when no module is present at all). Neither provides any real module;
tests that need mbedTLS or a HAL still fail to build and are rejected. The verifier restores `tests/`, `scripts/`
(twister), `subsys/testsuite/` and the ztest headers from the base commit before applying the hidden test patch.
Resources per trial: 4 CPUs, 12 GiB; a trial takes about 15 to 60 s to verify, and with `n_concurrent: 4` the ten
tasks of the first version took about 155 s.

**Controls** (Harbor 0.27.0, no model, `n_concurrent: 4`, commit `07ead06`, `dirty: false` on every run, 20 tasks):

| Run | Result |
|---|---|
| oracle | 20/20 (`bios-edk2-zfin2-o1`, 300 s), 20/20 (`o2`, 304 s), 20/20 (`o3`, 308 s) |
| nop | 0/20 (`bios-edk2-zfin2-nop1`, 383 s including the image builds) |

The first version of this benchmark (ten tasks, commit `42d267e`, `bios-edk2-zfin-*`) gave oracle 10/10 three times
(154-156 s) and nop 0/10. A still earlier run (`zruns1`, `28ff5a5`) scored 0.0 for every task because the generated
`tests/verify.py` was an empty file; that run is not a result.

The controls ran on `07ead06`; later commits only change this README. Offline: each task's verifier, run with
`docker run --network none` on the gold tree, scores 1.0 (20/20). Tamper: `tools/tamper_gold.sh` on the main test
file of each task with an emptied file and with an exit-0 stand-in scores 1.0 on the gold tree (20/20; the restored
test ran), and the same stand-in on the unpatched tree scores 0.0 (20/20). Twister and ztest tampering (deleting
`scripts/twister`, overwriting `subsys/testsuite/ztest/src/ztest.c` and `include/zephyr/ztest_test.h`) on the
unpatched `670f6ff3` tree is restored and scores 0.0 at stage `graded`. Wrong-fix mutations score 0.0 through
pass-to-pass: `15da895c` (the gold patch plus clearing the buffer flags of every CQE; 4 fail-to-pass and 8
pass-to-pass cases fail), `a08e6b95` (the gold patch plus `k_sem_give()` no longer waking pollers; 2 and 4) and
`9d0ef3cb` (the gold patch plus rejecting every padded frame; 0 fail-to-pass and 5 pass-to-pass fail). Reproduce
with `tools/mutation_control.sh` and `tools/tamper_gold.sh` (`FW_CPUS=4`). Per-task verify times were not recorded
separately; the whole 20-task oracle run takes about 5 minutes.

Two fresh clones of the final head ran `agentlab benchmark prepare --suite bios`; all four benchmarks (EDK II,
coreboot, U-Boot, Zephyr) matched their pinned hashes in both (see the PR for the head).

Residual risks: the candidates are all recent, so the set will not be a contamination test for older models; most
of the fixes are small, and an agent that reads the touched subsystem finds them quickly (no real-model run was made
for this benchmark); native_sim runs are timing-sensitive for a few tests (`rtio`, modem), which is why every
case is kept only if it was stable in 3 runs; tests that need west modules and base-build failures are not covered.

The grader limits of the top of this file apply here too: grading runs in a fresh container, so changes to
`/opt/venv`, `/opt/zephyr-pysite` or the host toolchain do not reach it, but the test binaries contain the agent's
code. This is a proxy; read the trajectory of a solved task with an unusually small diff.

## Build-input protection for EDK II, coreboot, U-Boot and Zephyr

The four host-built benchmarks use the same guard as the meson tasks (`tools/protected.py`): `config.json` always
has a `protected` section (the regexes of the stack, the files of them that the gold patch itself changes, and the
upstream blob ids), the Dockerfile ends with `protected.FINALIZE` after a root commit made with `git add -A -f`,
and `tests/verify.py` runs, in this order, `kill_strays`, the protected-path check (stage `tampered`, or
`config_error` if the section is missing), the restore of trusted and test paths, `prepare_sandbox`, then every
build and test command as the `fwbuild` user followed by `kill_build_user`. The raw-hash snapshot of the restored
tests and protected files is compared after the build and after the test run (stage `tampered`, `step` says which).
Before the build the verifier deletes every directory the protected check skips (`build*`, `Build*`,
`twister-out*`), so none of them can hold a hook; `make_edk2_task.py` refuses a task whose upstream tree tracks a
path under such a name.

"Makefiles" means every name GNU make reads (`GNUmakefile`, `makefile`, `Makefile`), at any depth.

| Stack | Protected regexes (besides the stack's trusted and test paths, which are restored) | Writable by the build user |
|---|---|---|
| EDK II | `edksetup.sh`, `*.dsc`, `*.dec`, `*.fdf`, `*.mk`, Makefiles, `.pytool/`, `*.ci.yaml` | `Build/`, `Conf/.cache`, `Conf/BuildEnv.sh`, `Conf/.AutoGenIdFile.txt` |
| coreboot | Makefiles, `*.mk`, `site-local/`, `util/`, `*.sh`/`*.py`/`*.pl`/`*.awk`, Kconfig, `configs/` | `build/` |
| U-Boot | Makefiles, `*.mk`, `scripts/`, the Python tools under `tools/` (binman, dtoc, ...), `*.sh`/`*.py`/`*.pl`/`*.awk`, source files under `arch/sandbox/`, Kconfig, `configs/` | `build/` (out-of-tree, `make O=/app/build`) |
| Zephyr | `CMakeLists.txt`, `*.cmake`, `cmake/`, `share/`, Kconfig, `*defconfig*`, `west.yml`, `module.yml`, source files under `boards/native/`, `soc/native/`, `arch/posix/`, `drivers/console/`, `lib/os/printk*` | `build/` (twister `--outdir`), `.cache/` |

Stack details. EDK II: the verifier, as root, builds `BaseTools/Source/C` from the restored BaseTools with a
cleared environment and sources the protected `edksetup.sh` to write `Conf/`, so `BaseTools/` and `Conf/` are
root-owned; only the four paths above are handed to `fwbuild`, and the GoogleTest binaries run one at a time (each
call ends with the kill loop). U-Boot: ignored files in the tree are removed with `git clean -fdX` first (an honest
in-tree build leaves hundreds), then it is built out of tree so the source tree stays read-only. Zephyr: twister
builds and runs each test in one process, so the executables cannot be fixed between the two phases (`--build-only`
followed by `--test-only` does not produce `zephyr.exe`); afterwards every `zephyr.exe` must still be an ELF file.
coreboot and U-Boot record the sha of the test executable right after the build and check it before every run.

Narrow spots, deliberate: `arch/sandbox/` in U-Boot and the Zephyr native-board directories are protected only for
source-like files, because the helper refuses a tracked symlinked directory under a protected pattern
(`arch/sandbox/dts/include/dt-bindings`). A U-Boot host tool compiled from agent sources (`lib/`, `tools/*.c`) runs as
`fwbuild` during the build and cannot write tests, `/tests` or `/logs`; the test objects are then rebuilt, and the
link must contain them (coreboot: every test executable links a rebuilt test object). EDK II
has no unprotected path that executes repository code during the build. In Zephyr two kinds of file outside
`scripts/` could: devicetree bindings (`dts/bindings/`, loaded with a yaml loader that builds python objects) and
scripts anywhere in the tree. Both are restored from the image's version before the build, so an edit to them has no
effect on the grade (attack: `tools/attacks/zephyr_bindings.sh`). twister couples configure and build, so
`build.ninja` can only be fixed after both: a further kind of file that runs code while building would have to be
added to that list. Still open: a compiled
executable that forges its own verdict (the build step's output) and root-phase tampering, as above.
