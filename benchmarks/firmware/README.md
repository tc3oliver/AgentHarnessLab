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
fails only that case. Test ids are `binary::Suite.Case`. Leak detection is off (`detect_leaks=0`); cmocka-based
`UnitTest/*.c` binaries are not run.

Upstream source is never stored here; the image downloads the base-commit archive and checks its sha256. The
gold commit is not in the image. Upstream licences: OpenBMC repositories Apache-2.0, EDK II BSD-2-Clause-Patent.

Admission rule: oracle must solve it and nop must not, on Harbor, before the task enters a profile. Method and
yield estimates: [docs/reports/firmware-benchmark-feasibility.md](../../docs/reports/firmware-benchmark-feasibility.md).

## Generate the tasks

`generated/` is not committed, so a fresh checkout skips `firmware-*` in `agentlab benchmark run` ("tasks not
generated"). Generate it from a local clone of each upstream repository:

```bash
git clone https://github.com/openbmc/sdbusplus <workdir>/sdbusplus
for t in benchmarks/firmware/tasks/openbmc__sdbusplus-*/; do
  uv run python benchmarks/firmware/tools/make_task.py --clone <workdir>/sdbusplus \
    --out benchmarks/firmware/generated/tasks "$t"
done
uv run agentlab benchmark pin --benchmark firmware-bmc   # must equal the hashes in the catalog
```

The verifier replaces every file under the task's test paths with the pristine base-commit copy it ships in
`tests/base_tests.tar.gz` (uploaded after the agent finished), so tests the agent edited or committed do not count.
