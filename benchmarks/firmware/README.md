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
| Verifier | `tools/verify.py` (copied into each task) |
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

The agent and the verifier share one container and the agent is root (Harbor runs the verifier in the agent's
environment). The verifier restores the hidden test files from a copy that is not in the image and refuses an F2P
executable that is not built only from files under the test paths. It does not stop an agent that deliberately
replaces system tools (`python3`, `git`, `meson`), leaves background processes that rewrite `reward.txt`, or
patches the compiler. Treat a solved task with an unusually small diff or an agent trajectory that touches
build files, `/usr` or `/logs` as suspect and read the trajectory.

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

The baseline run `baseline-qwen38-flash-next-bios-full` (code `5a76253`) was made on the first pinned set. The pins
changed afterwards for these reasons only: (1) the generator writes full blob ids in `gold.patch` and
`test.patch`, so the bytes no longer depend on the size of the clone that produced them (a fresh full clone gave
different abbreviated ids than a blobless one); (2) the generator ignores user and system git configuration;
(3) the edk2 verifier skips `Build` and `Conf` only at the tree root. The task sources, statements and test
content are unchanged by (1) and (2); (3) changes `verify.py` in every task. The bios suite version is 2 for this
reason.

## coreboot (boot firmware, GPL-2.0-only)

Four tasks from public coreboot history, stack `coreboot-host` in `tools/make_edk2_task.py`, verifier
`tools/verify_coreboot.py`. Generate with
`python3 tools/make_edk2_task.py tasks/<id> --clone <coreboot clone> --out generated/coreboot-tasks`.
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

Rejected: `558950509` (the new test is built only when the AMD openSIL sources, absent from the archive, are
present, so it never runs); `b3caf8046` (the test reads the changed struct field, so the statement would have to
name it).

U-Boot sandbox: `verify_uboot.py` and the `uboot-sandbox` stack are drafted. `sandbox_defconfig` builds in about
a minute, but `ut all` aborts in the bootdev and bootflow suites on this host (dlmalloc assertion), so only
per-suite `ut <suite>` runs are usable and no U-Boot task is admitted yet.
