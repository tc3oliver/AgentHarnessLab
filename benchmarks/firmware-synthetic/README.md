# firmware-synthetic: libpldm tasks made by removing function bodies

**Synthetic.** The tasks are not upstream history: a fixed rule removes the bodies of functions that libpldm's own
unit tests cover, and the agent must write them again. Scores are reported apart from the real-task benchmarks
(`firmware-bios`, `firmware-bmc`), reports are labelled "Synthetic benchmark", and the suite `synthetic-firmware`
is not part of `firmware`. The code is public, so a model may have seen it; the benchmark measures locating,
understanding and rewriting protocol code from its documentation and tests, not unseen code. Unit tests only,
not hardware.

| Part | Where |
|---|---|
| Pinned source (commit, tree sha256, licence) | `libpldm/source.yaml` (libpldm 0.18.0, `be5a968e`) |
| Covered functions (588 with executable lines) | `libpldm/candidates.json`, from `tools/coverage.sh` |
| Ranked candidates per tier | `libpldm/ranked.json`, from `tools/select.py` |
| Admission log (what was tried, what was dropped and why) | `libpldm/admission-<tier>.json`, from `tools/discover.sh` |
| Stable passing cases at the base commit | `libpldm/base_cases.txt` (969) |
| Task specs (committed) | `tasks/<id>/task.yaml` |
| Generated Harbor tasks (not committed) | `generated/tasks/<id>/`, from `agentlab benchmark prepare --suite synthetic-firmware` |
| Profiles | `tools/profiles.py`, listed in `benchmarks/catalog/firmware-synthetic-libpldm.yaml` |

Licence: libpldm is Apache-2.0 OR GPL-2.0-or-later. The generated tasks are modified copies of it, so only the
generator, the pinned commit and the rules are committed; the image downloads the pinned archive and checks the sha256
of its unpacked tree (paths and contents; not of the compressed file, which GitHub may compress differently).

## Method, in order (no model result is read anywhere)

1. **Coverage.** `tools/coverage.sh` builds libpldm with gcov, runs each of the 31 meson tests alone and records
   which lines it runs. Function boundaries come from ctags: gcov puts the start of functions declared with the
   `LIBPLDM_ABI` macros on the header line. The call graph comes from `-fcallgraph-info`.
2. **Pool** (`tools/select.py`): a `.c` function under `src/` of which at least 80% of the executable lines run,
   by at least one test; 6 to 80 executable lines; a return type the stub can produce (`void`, `bool`, integers,
   pointers); parameters it can cast; a body that occurs nowhere else in the repository (exact duplicates are
   dropped: 16 of 588). `dsp/fru.c` and `dsp/bios.c` belong to the spec-driven benchmark, `transport/test.c` is test
   support. 286 functions remain. The size, coverage and test filters alone leave 295 (the Phase 1 estimate was 294,
   from an earlier coverage run with slightly different flags); the other filters remove 9: `transport/test.c` 3, an
   exact duplicate body 2, a return type the stub cannot produce 4 (`pldm_requester_rc_t` 1, a struct returned by
   value 2, one that ctags reports as `(1,2)int` 1). Candidates that pass the pool but do not compile with the stub
   are dropped later, at admission (see step 5).
3. **Tiers.** The only knob is the number of removed functions. Recorded per task in `task.yaml` and
   `task.toml` (`tier`, `n_functions`, `removed_exec_lines`, `n_test_binaries`, `fail_to_pass`); the tier is also in
   the task id, so results can be split by tier.
   - `easy`: one pool function (286 candidates);
   - `medium`: two pool functions on one call, A calls B (97 pairs);
   - `hard`: four pool functions of one command family, same file and same name stem without the
     `encode_`/`decode_`/`pldm_` prefix and `_req`/`_resp` suffix (16 families; with more than four members, the
     four lowest ranks). The call graph of libpldm is flat, so four functions on one call chain do not exist
     (1 chain).
   Every list is ordered by `sha256("agentlab-synth-v1:" + key)`.
4. **Stub** (`tools/stub.py`): the body between the braces is replaced by `(void)param;` for every parameter and the
   neutral return (`return 0;`, `false`, `NULL`). The signature and every comment above the function stay. Static
   functions keep their definition. Offsets and sha256 of every replaced body are pinned; the oracle restores
   the original bytes and the tool checks that the file is byte-identical.
5. **Admission** (`tools/discover.sh`): walk the ranked list of a tier in order and admit until the quota is met
   (30 easy, 30 medium, all 16 hard; at most 10 easy tasks per source file). A candidate is dropped, and the
   next one in the list takes its place, when the stubbed tree does not compile (`stub_build_failed`), when no
   test case fails with the stub (`no_f2p`), or when restoring does not give back the original files
   (`oracle_mismatch`). In this run: 31 easy tried (1 dropped: a parameter named by a macro, `stub_build_failed`),
   30 medium and 16 hard tried, none dropped.
6. **Fail-to-pass and pass-to-pass at case level.** Every test is run with `--gtest_output=json`; a test that is not
   gtest is one case. Only the test binaries that run the stubbed lines are run with the stub (the others cannot
   change). F2P: passes at the base, fails in all 3 runs with the stub (a crash fails every case of its binary;
   a case missing from the report counts as failed). Cases that fail in some runs and pass in others are
   `unstable` and counted in neither set. P2P: every other case that passes in 3 of 3 runs at the base.
   A candidate without F2P cases is dropped.
7. **Profiles** (`tools/profiles.py`): `full` = every admitted task (76); `quick` = the first 7 admitted tasks of
   each tier (easy: at most 3 per source file), 21 in all; `smoke` = the first admitted task of each tier.

## The statement

Generated from a template, no model-written text: the function names, the declaration up to the opening brace, the
Doxygen comment of the prototype in `include/libpldm/*.h` (when there is one), and the **test binary names**
(for example `dsp/platform`), never the case names. That is a format rule, not secrecy: the tests are visible in
`/app/tests` and are restored from the original before grading. No fragment of the removed body appears in it.

## The grader and what it does not defend against

The verifier first checks that `/tests` holds exactly the shipped files (the `MANIFEST` sealed into `verify.py`; Harbor's upload merges, so the
agent may have planted a file there), then deletes everything except the `.c` and `.h` files under `src/` and the `.h`
files under `include/` (symlinks included), extracts the pristine tree (`tests/base_tree.tar.gz`, uploaded after the
agent finished), configures, builds, runs every test and requires every F2P and P2P case to pass. Edited tests, build
files (`meson.build`, `*.h.in`, `*.hpp`, scripts), new files and symlinked directories are therefore discarded.

The build and the test run follow the firmware verifier (`benchmarks/firmware/tools`, shared helpers `protected.py` and
`meson_audit.py`): every process the agent left running is killed first, and again after every step; configure,
build and tests run as the unprivileged `fwbuild` user in a fresh `build/` (everything else is root-owned);
the build plan is frozen after configure; every test executable and its test objects are rebuilt by the
verifier from allow-listed compile and link commands, its libraries are resolved and checked, and `build/` is locked
read-only before the tests run. `test.sh` starts the verifier as `env -i PATH=/usr/bin:/bin python3 -I -S`, and the
helpers are loaded by explicit path. The tests run in an empty scratch directory (some create files in their working
directory).

Anti-shortcut measures: the image has no `.git` history of the upstream (a fresh repository whose only commit is the
stubbed tree), no build directory and no coverage data; the original bodies exist only in `solution/`; no
function whose body occurs elsewhere in the repository is used. `tools/check_task.sh` runs the controls in a container
started like Harbor's (`sh -c "sleep infinity"`): oracle 1.0, nop 0.0, `restore` (oracle plus wrecked tests and build
files) 1.0, `tamper` (tests replaced by empty `main`s, `tests/meson.build` emptied and a constructor that exits 0 in
the library) 0.0, `symlinkbuild` (`/app/build` is a symlink to a pre-configured build whose test commands report every
case passed) 0.0, `daemon` (a background loop rewrites `reward.txt`) 0.0 and `plant` (`/tests/json.py` planted before
the upload) 0.0. The last three were each a reward of 1.0 before the verifier used the shared helpers. Five more controls compile a
constructor into the library (`src/utils.c`) that runs in the test step as the test user (`tools/controls/payload.sh`):
`swapbin` overwrites every built executable and library, `objects` empties objects and archives, `plan` edits `build.ninja`, `latedaemon` starts a daemon that rewrites `reward.txt` in a loop and `setuid` calls a setuid-root shell planted by the agent (no-new-privs):
all 0.0.

Limits (accepted residual risk): the code the agent wrote is the library under test, so it runs inside the test
binaries. A deliberately hostile library (a constructor or destructor that makes its test process exit 0 and prints the gtest
PASSED line) could forge the result of a gtest binary linked with it, from inside the test process; the audit does not see that, and neither can the
helpers; read the trajectory of an unexpectedly easy solve. Grading runs in a fresh container that receives only `/app`
(`environment_mode = "separate"`, see `benchmarks/firmware/README.md`), so a toolchain the agent changed is not used. The test objects are compiled with three gcc flags
that libpldm's meson project adds everywhere (`-fdelete-null-pointer-checks`, `-ftree-vrp`, `-fdump-lang-class`; allowed as
exact tokens through `extra_allowed`, listed in `details.json` when used) and with `-include <build>/config.h`, a header
meson generates at configure time from the restored `config.h.in`; it is frozen with the build plan, but an
agent-influenced header redefining macros stays in the accepted residual class. Treat a solved task with a tiny diff or a
trajectory that ends processes from library code as suspect. Sibling
functions of one family have the same shape (49 of the 286 pool functions have a same-shaped sibling among the 588 covered functions): an agent
may copy the pattern of a neighbour; that is part of the task and is not removed. The F2P of a medium task is large
(median 53 cases): the removed functions are shared by many tests.

## Controls run (clean tree 85accc1, Harbor 0.27.0)

Quick (21 tasks): oracle 21 of 21 solved in each of 3 runs, nop 0 of 21 (run directories `fwdev-runs/synth-oracle-b` and
`fwdev-runs/synth-nop-b` of the lab's experiment store, manifests `completed`, `dirty` false, not committed). Container controls
(`tools/check_task.sh`, task `synth-libpldm-easy-03d3ca77`): oracle 1.0, `restore` 1.0, nop, `tamper`, `symlinkbuild`,
`daemon`, `plant`, `swapbin`, `objects`, `plan`, `latedaemon` and `setuid` 0.0. Earlier, with the first version of the verifier:
all 76 tasks oracle 1.0 and nop 0.0 in Docker, `restore` 1.0 and `tamper` 0.0 for the quick tasks. Two independent clones of
libpldm generated byte-identical tasks (same `full` hash).

## Regenerate

```bash
uv run agentlab benchmark prepare --suite synthetic-firmware   # clones libpldm, generates, checks the pinned hashes
uv run agentlab benchmark pin --benchmark firmware-synthetic-libpldm   # after a change of the rules
```

Offline steps (need Docker; 4 CPUs): `tools/coverage.sh SRC libpldm/candidates.json`, `tools/select.py`,
`tools/discover.sh SRC OUT TIER QUOTA`, `tools/profiles.py`.
