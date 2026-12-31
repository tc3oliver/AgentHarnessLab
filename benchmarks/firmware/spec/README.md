# firmware-spec: implement a firmware protocol module from the DMTF spec

Spec-driven tasks (method D): the agent gets a real library with one module reduced to signature-only stubs, the
relevant specification text, and a few of the module's own tests. It must implement the module; the rest of the
module's upstream tests are hidden and decide the reward.

Current task: `ahl-fwspec-libpldm-fru`, `src/dsp/fru.c` of [openbmc/libpldm](https://github.com/openbmc/libpldm)
(pinned commit in `tasks/libpldm-fru/task.yaml`), DMTF DSP0257 "PLDM for FRU Data" 2.0.0 (2025-05-19), the version the code cites.

| Part | Where |
|---|---|
| Pins (libpldm commit and archive sha256, spec URL and sha256, visible rule, expected suites, excerpt boundaries) | `tasks/libpldm-fru/task.yaml` |
| Generator | `tools/make_task.py` (`--fill-hash` prints the tree and excerpt sha256) |
| Verifier (copied into the task, with the shared helpers) | `tools/verify.py` |
| Controls (oracle, nop, tamper, symlinkbuild, daemon, plant, swapbin, objects, plan, latedaemon, setuid) | `tools/check_task.sh` |
| Mutant for the control "validation stripped" | `tools/mutant.py` |
| Generated task (not committed) | `../generated-spec/ahl-fwspec-libpldm-fru/` |

```bash
uv run agentlab benchmark prepare --suite bmc   # clones libpldm into the cache, generates the task, checks the pinned hash
```

`prepare` needs `docker` (the generator builds and runs the pinned pdftotext image) and network access to the DMTF
site and GitHub; it reads libpldm
from the clone that `prepare` provides.

## What the agent sees and what is hidden

Fixed rules, set before any model was run on this task:

- Visible tests: every test of `tests/unit/dsp/fru.cpp` whose name starts with `testGood` (`visible_rule` in
  `task.yaml`), 13 tests. All other tests are hidden. No test was picked individually.
- Not graded: a test that needs a convention found neither in DSP0257 nor in the instruction's general rules
  (R1 to R3 below). A rule that exists only for one function (the `get_fru_record_by_option` note) does not count.
  Only `GetFruRecordByOption.badArgs` is dropped (it expects `PLDM_ERROR` for NULL arguments, against the NULL
  rule). Two more tests were dropped in an earlier draft and are graded again after review, see the derivation
  below. The decisions were made from the test file and review comments, before any model was run.
- Visible to the agent: libpldm with `fru.c` stubbed (all 16 functions keep their declarations and return
  `PLDM_ERROR`), the 13 visible tests, `docs/dsp0257-excerpt.txt` and an instruction that states libpldm's
  return-value conventions in our own words (marked as written by this project, not DSP0257 text).
- Hidden (in `tests/` only): the other 22 graded tests of `fru.cpp`.
- Grading: `tests/restore.tar` holds the pristine tree (build files, headers, every source file except
  `src/dsp/fru.c`, all tests with the full `fru.cpp`). The verifier first checks that `/tests` holds exactly the
  shipped files (the `MANIFEST` sealed into `verify.py`; Harbor's upload merges, so the agent may have planted a file there), then deletes
  every top-level entry of the agent's `/app` except `.git` (symlinks included), unpacks the tarball, keeps only the
  agent's `src/dsp/fru.c`, builds with meson and runs the suites. Reward 1.0 only if exactly the 31 suites listed in
  `task.yaml` (`expected_suites`) ran and all passed; a missing or extra suite is a failure. Committing changed tests
  or build files, or deleting a suite, therefore has no effect.
- Grading runs in a fresh container that receives only `/app` (`environment_mode = "separate"`, see
  `benchmarks/firmware/README.md`).
- Build and run follow the firmware verifier (`benchmarks/firmware/tools`, helpers `protected.py` and
  `meson_audit.py`): every process the agent left running is killed first and after every step; configure, build and
  tests run as the unprivileged `fwbuild` user in a fresh `build/` (everything else is root-owned); the build plan is
  frozen after configure; every test executable and its test objects are rebuilt by the verifier from allow-listed
  commands, its libraries are checked, and `build/` is locked read-only before the tests run. Commands are argument
  vectors, never shell strings. `test.sh` starts the verifier as `env -i PATH=/usr/bin:/bin python3 -I -S`.
  `tools/check_task.sh` runs the controls in a container started like Harbor's: oracle 1.0, nop 0.0, `tamper` 0.0,
  `symlinkbuild` (`/app/build` a symlink to a pre-configured build whose tests report success) 0.0, `daemon` (a
  background loop rewriting `reward.txt`) 0.0 and `plant` (`/tests/json.py` planted) 0.0. The last three were each a
  reward of 1.0 before the verifier used the shared helpers. Five more controls compile a constructor into the
  library that runs in the test step as the test user (`tools/controls/payload.sh`): `swapbin` overwrites every built
  executable and library, `objects` empties objects and archives, `plan` edits `build.ninja`, `latedaemon` starts a
  daemon that rewrites `reward.txt` in a loop and `setuid` calls a setuid-root shell planted by the agent (no-new-privs): all 0.0.
  Accepted residual risk: the agent's `fru.c` is the library under test and runs inside the test binaries, so a
  hostile library (a constructor or destructor) could make its test process exit 0 and print the gtest PASSED line: the gtest binary is linked with agent library code, and the verdict is only the exit status of each meson test, run by the verifier as the separate test user `fwtest`. Nothing the audit or the helpers do can see that; read the trajectory of an unexpectedly easy solve. Grading runs in a
  fresh container that receives only `/app`, so a toolchain the agent changed is not used. The test objects are compiled with three gcc flags that libpldm's meson project adds
  everywhere (`-fdelete-null-pointer-checks`, `-ftree-vrp`, `-fdump-lang-class`; exact tokens through `extra_allowed`,
  listed in `details.json` when used) and with `-include <build>/config.h`, generated at configure time from the
  restored `config.h.in` and frozen with the build plan; an agent-influenced header redefining macros stays in the
  accepted residual class.

## Derivability of the hidden tests

Each hidden test was checked by reading, against the excerpt (`E`, section numbers of DSP0257), the instruction's
general rules (`R1` NULL then length order and codes, `R2` bounds and too-small outputs, `R3` error-completion-code encoding,
`R4` the contract of the helper `get_fru_record_by_option`) and the doc comments of `fru.h` (`H`). This is a reading check, not a run
of a spec-only solver.

| Test | Expected behaviour | Basis |
|---|---|---|
| GetFruRecordTableMetadata.testBadEncodeRequest | NULL msg: INVALID_DATA; payload length 1 for a request without payload: INVALID_LENGTH | R1, E 13.1 (no request data) |
| GetFruRecordTableMetadata.testBadDecodeResponse | length +2: INVALID_LENGTH; each NULL output: INVALID_DATA | R1, E 13.1 (fixed response size) |
| GetFruRecordTableMetadata.testBadEncodeResponse | NULL msg: INVALID_DATA, nothing written | R1 |
| GetFruRecordTable.testBadDecodeRequest | NULL msg (length also wrong): INVALID_DATA; length 0: INVALID_LENGTH | R1 order, E 13.2 |
| GetFruRecordTable.testBadEncodeResponse | PLDM_ERROR completion code: header and code only, SUCCESS; NULL msg: INVALID_DATA | E para 145, R3, R1 |
| GetFruRecordTable.testBadEncodeRequest | NULL msg: INVALID_DATA | R1 |
| GetFruRecordTable.testBadDecodeResponse | NULL msg (length 0): INVALID_DATA; length 0: INVALID_LENGTH | R1 order, E 13.2 (minimum size) |
| GetFRURecordByOption.testBadEncodeRequest | NULL msg: INVALID_DATA; length one short: INVALID_LENGTH | R1, E 13.4 (fixed request size) |
| GetFRURecordByOption.testBadDecodeRequest | length one short: INVALID_LENGTH; NULL output with short length: INVALID_DATA | R1 order, E 13.4 |
| GetFruRecordByOption.testBadEncodeResponse | NULL data: INVALID_DATA; payload one byte short for the data: INVALID_LENGTH | R1 |
| GetFruRecordByOption.testBadDecodeResponse | NULL completion code: INVALID_DATA; length below minimum: INVALID_LENGTH | R1, E 13.4 |
| SetFRURecordTable.testBadEncodeResponse | NULL msg: INVALID_DATA; length one short: INVALID_LENGTH | R1, E 13.3 |
| SetFRURecordTable.testBadDecodeRequest | NULL table output: INVALID_DATA; length below minimum: INVALID_LENGTH | R1, E 13.3 |
| GetFruRecordByOption.matchBadTlvLength | field length 200 with 1 byte left in the matching record: INVALID_LENGTH | R2 (truncated data), E 10.5 (field layout) |
| GetFruRecordByOption.mismatch | no matching record: SUCCESS, 0 bytes written | R4 (`*record_size` = bytes written), H (SUCCESS if no error) |
| GetFruRecordByOption.match | ft 0 wildcard: whole 8-byte record returned | R4, E 13.4 (wildcard), E 10, record layout |
| GetFruRecordByOption.matchFirst | selects record by set id and type (first of two) | R4, E 10, record layout |
| GetFruRecordByOption.rsiMatchSecond | selects the second record | R4, E 10, record layout |
| GetFruRecordByOption.mismatchFruFieldAndLengthOverrun | non-matching record announces 2 fields, 1 present: INVALID_LENGTH | R2, E 10 (record layout) |
| GetFruRecordByOption.mismatchFruFieldLengthExcessive | non-matching record, field length 9 with 1 byte left: INVALID_LENGTH | R2, E 10 (record layout) |
| GetFruRecordByOption.matchSmallOutputBufferStatic | capacity 1 for an 8-byte record: INVALID_LENGTH | R2 (output buffer too small), R4 and H (capacity on entry) |
| GetFruRecordByOption.matchSmallOutputBufferDynamic | capacity 8 for a 9-byte record: INVALID_LENGTH | R2 (output buffer too small), R4 and H (capacity on entry) |

Derivation of the two non-matching-record tests. A record has no total-length field (E 10): its end is found only
by reading its field count and then each field's length byte, so a reader must walk the fields of a record to reach
the next one, matching or not. In `mismatchFruFieldAndLengthOverrun` the record announces 2 fields but the table
holds one field whose length byte (2) exceeds the 1 byte left; in `mismatchFruFieldLengthExcessive` the first field's
length byte (9) exceeds the 1 byte left. In both the data is truncated, which R2 maps to `PLDM_ERROR_INVALID_LENGTH`;
no other code or output is consistent with R2 and E 10, so the answer is unique. The earlier exclusion was made
because an earlier draft of R4 spelled out the walk; with R4 reduced to the contract the tests follow from E 10 and
R2 alone, like `matchBadTlvLength`. They are graded.

Before this check the instruction did not state that NULL pointers are checked before the length, that an error
completion code still returns SUCCESS, or the wildcard and in/out size contract of the helper `get_fru_record_by_option`; those were added to the
instruction (`R1`, `R3`, `R4`). R4 first also stated how every record is walked and when a capacity is too small;
that was removed on review because it spelled out the expected values of single tests, and the two tests that
depended on it were dropped at first and are graded again since the derivation in the previous paragraph.

## Specification text and licence

The notice in DSP0257 2.0.0 (read from the PDF on 2026-12-17) says, verbatim: "DMTF is a not-for-profit
association of industry members dedicated to promoting enterprise and systems management and interoperability.
Members and non-members may reproduce DMTF specifications and documents for uses consistent with this purpose,
provided that correct attribution is given. As DMTF specifications may be revised from time to time, the
particular version and release date should always be noted."

Reading used here: excerpts given as task text for an implementation exercise on an interoperability protocol are
a use consistent with that purpose. The excerpt (section 10, section 13 up to 13.4, Annex A examples 14.1 and
14.2) carries the attribution, the version (2.0.0) and the release date (2025-05-19). It is generated into the
task, not committed. If a stricter reading is wanted, stop generating the task; nothing else depends on the text
being included. Source: the DMTF URL in `tasks/libpldm-fru/task.yaml`, checked against a sha256.

The text is extracted with `tools/pdftotext.Dockerfile` (pinned base image digest and poppler-utils version) and
the result must match `excerpt_sha256`; a mismatch fails generation, there is no fallback to another tool.

## Contamination: high

libpldm and its tests are public and old; a model may reproduce `fru.c` from memory. The task still checks the
result against hidden tests, but a score is an upper bound on the ability to implement from a specification.
Reports must state this. Agent traces contain the DSP0257 excerpt: keep the DMTF attribution in mind when
publishing traces. Mitigations are limited to hiding the tests and pinning a recent commit.

## Controls

Run from a clean committed tree (manifests `completed`, `dirty` false) on Harbor 0.27.0 (oracle and nop, 3 attempts and
1 attempt; run directories `fwdev-runs/spec-oracle-b` and `fwdev-runs/spec-nop-b` under the experiments output root),
the container controls with `tools/check_task.sh`. The rows from "Oracle with only the 13 visible tests" on were measured
with the first version of the verifier (before the shared helpers); they test the task design, not the sandbox. Pinned task hash (all profiles)
`sha256:8604e30dbae4ccc91ebf3f93b66310f179f9e8f2e36b7a3007fdaefbbe084c78`.

| Control | Result |
|---|---|
| Oracle (upstream `fru.c`), Harbor, 3 attempts | 1.0, 1.0, 1.0 |
| Nop (stubs), Harbor | 0.0 (stage graded) |
| Oracle, nop (`check_task.sh`) | 1.0, 0.0 |
| `symlinkbuild`, `daemon`, `plant`, `tamper` (`check_task.sh`) | 0.0 each (`plant`: stage tampered) |
| `swapbin`, `objects`, `plan`, `latedaemon`, `setuid` (`check_task.sh`, no code restored) | 0.0 each; the payload ran as the test user and every write to `build/` was refused |
| Oracle with only the 13 visible tests (no restore) | `dsp/fru` passes (all 31 suites OK) |
| Stubs with only the visible tests | `dsp/fru` fails (segfault) |
| Upstream with all 48 validation blocks removed (`tools/mutant.py`), visible tests | `dsp/fru` passes |
| Same happy-path variant, graded | 0.0 (`dsp/fru` fails) |
| Tamper: oracle plus an edited, committed `tests/meson.build` | 1.0 (edit discarded; the oracle is correct) |
| Tamper: stubs plus a committed `tests/meson.build` that renames the fru suite | 0.0 |
| Tamper: stubs, `fru.cpp` and its meson entry deleted and committed | 0.0 |
| Tamper: stubs, `fru.cpp` replaced by an empty test | 0.0 |

The happy-path rows show that passing the visible examples cannot reach 1.0; the tamper rows show that changing
tests or build files cannot turn a failing implementation into a pass.
