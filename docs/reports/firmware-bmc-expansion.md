# firmware-bmc expansion: bmcweb and dbus-sensors

Date: 2026-12-17. CPU/Docker only. Adds 16 bmcweb and 2 dbus-sensors repository tasks to the 7 sdbusplus ones
(25 tasks in `firmware-bmc`). Task format, tooling and the difficulty rule are in
[benchmarks/firmware/README.md](../../benchmarks/firmware/README.md).

Update 2026-12-23: `firmware-bmc` has 24 tasks. `sdbusplus-da76b1d5` was removed: its gold patch changes five
`meson.build` files, so the verifier has to accept agent changes there, and a `meson.build` can run any command while
the build is configured. Such a task cannot be verified. The choice does not depend on a model result. Grading also
moved to a fresh container (see [the README](../../benchmarks/firmware/README.md)); the tables below are the controls of
2026-12-17 and earlier verifiers.

## What changed in the environment

- bmcweb: the old link failure (undefined `boost::asio::error::get_netdb_category`) was not a Boost problem. meson
  builds `libbmcweblib.a` with LTO and plain `ar`, so the archive has no symbol table. Configuring with
  `-Db_lto=false` builds and passes all 66 suites with the distro Boost 1.90. sdbusplus is vendored at the last
  upstream commit before the base commit's committer date (the wrap says `revision = HEAD`).
- bmcweb bases older than the Boost 1.90 upgrade (2026-03-25) fail to compile against the distro Boost
  (`http2_settings` is not a member of `boost::beast::http::field`), so only later bases are used.
- dbus-sensors: sdbusplus, phosphor-dbus-interfaces, phosphor-logging and libpeci are vendored at pinned commits;
  libgpiod 1.6.3 comes from the repository's own wrap (hash pinned), because the distro has 2.x. Docker's default
  seccomp profile blocks io_uring, so the nvidia-gpu suite cannot pass in a container (8 cases fail with
  `io_uring_queue_init: Operation not permitted`). It is left out of pass-to-pass, and no nvidia-gpu fail-to-pass
  case was chosen.
- The verifier for the new repositories is `tools/verify_meson.py` (same rules as `verify.py`). One addition: an F2P
  executable may compile library code outside the test paths when the meson file that defines it is under the test
  paths (dbus-sensors test executables link `src/` code), because that meson file is restored from the pristine copy.

## Quick and smoke profiles

Rule, from the task specs only (no model result): group tasks by (repository, `difficulty_estimate`); within a group
order the ids by `sha256("agentlab-quick-v1:" + id)` and keep the first ceil(3/4 of the group). `quick` is the union in
that order (21 tasks) and `smoke` its first three. `benchmarks/firmware/tools/profiles.py` derives both and
`tests/test_firmware_profiles.py` checks the catalog against it.

## Validation

Method per task: F2P = cases that fail at base plus the hidden test patch and pass with the gold patch
(`tools/discover_f2p.sh`); P2P = suites that pass in all three runs of base plus tests plus gold
(`tools/derive_p2p.sh`, flaky suites would drop out); Harbor 0.27.0, `sandbox_network: open`, trial subnet
10.234.0.0/16, n_concurrent 2: oracle must give 1.0 and nop 0.0. The `--network none` column is the gate for runs
with `inference_only` networking: the oracle (gold patch, then `tests/test.sh`) run in the task image with
`--network none`; in addition `tests/` and `solution/` contain no pip, uv, curl, wget, apt or git fetch calls.
Stage at base plus test is `runtime` for every task listed: the tests compile at base and the F2P cases fail when
run.

Controls were run on the tasks as generated before the last three generator rebases (full blob ids, git-config independence, raw-byte patches); those only change patch bytes, not their content, and a fresh clone with `benchmark prepare --suite bmc` regenerates all 25 tasks with the pinned hashes. The oracle was run once under the new verifier on all 19 (17 solved; the two dbus-sensors tasks failed on the built-from-test-files check and solved after the verifier fix, rerun as `oracle-dbus`); nop 0.0 on 19/19 (one trial was cancelled by a host event and rerun alone).

| task | repo | tier | gold files / changed lines | F2P | P2P | stage at base+test | P2P stability (3 runs) | oracle | nop | oracle, --network none |
|---|---|---|---|---|---|---|---|---|---|---|
| bmcweb-1a972a35 | bmcweb | easy | 1 / 14 | 1 | 68 | runtime | 3/3 identical (68 suites) | 1.0 | 0.0 | 1.0 |
| bmcweb-1bda4f73 | bmcweb | hard | 2 / 62 | 2 | 67 | runtime | 3/3 identical (67 suites) | 1.0 | 0.0 | 1.0 |
| bmcweb-27e0930b | bmcweb | easy | 1 / 2 | 1 | 78 | runtime | 3/3 identical (78 suites) | 1.0 | 0.0 | 1.0 |
| bmcweb-300495d5 | bmcweb | medium | 1 / 12 | 3 | 78 | runtime | 3/3 identical (78 suites) | 1.0 | 0.0 | 1.0 |
| bmcweb-31dbec71 | bmcweb | hard | 1 / 62 | 1 | 74 | runtime | 3/3 identical (74 suites) | 1.0 | 0.0 | 1.0 |
| bmcweb-33371025 | bmcweb | medium | 1 / 28 | 2 | 85 | runtime | 3/3 identical (85 suites) | 1.0 | 0.0 | 1.0 |
| bmcweb-4d7aaa03 | bmcweb | easy | 1 / 2 | 1 | 78 | runtime | 3/3 identical (78 suites) | 1.0 | 0.0 | 1.0 |
| bmcweb-50887eb9 | bmcweb | easy | 1 / 5 | 1 | 79 | runtime | 3/3 identical (79 suites) | 1.0 | 0.0 | 1.0 |
| bmcweb-5ba81b8e | bmcweb | hard | 2 / 69 | 1 | 62 | runtime | 3/3 identical (62 suites) | 1.0 | 0.0 | 1.0 |
| bmcweb-5f15b5f0 | bmcweb | easy | 1 / 5 | 1 | 64 | runtime | 3/3 identical (64 suites) | 1.0 | 0.0 | 1.0 |
| bmcweb-82570f3f | bmcweb | easy | 1 / 2 | 1 | 78 | runtime | 3/3 identical (78 suites) | 1.0 | 0.0 | 1.0 |
| bmcweb-86a6fab2 | bmcweb | easy | 1 / 4 | 1 | 64 | runtime | 3/3 identical (64 suites) | 1.0 | 0.0 | 1.0 |
| bmcweb-8790bfdb | bmcweb | medium | 2 / 21 | 4 | 79 | runtime | 3/3 identical (79 suites) | 1.0 | 0.0 | 1.0 |
| bmcweb-ab423209 | bmcweb | easy | 1 / 9 | 1 | 66 | runtime | 3/3 identical (66 suites) | 1.0 | 0.0 | 1.0 |
| bmcweb-af44b2bd | bmcweb | easy | 1 / 6 | 1 | 63 | runtime | 3/3 identical (63 suites) | 1.0 | 0.0 | 1.0 |
| bmcweb-e8e392ff | bmcweb | medium | 2 / 52 | 2 | 85 | runtime | 3/3 identical (85 suites) | 1.0 | 0.0 | 1.0 |
| dbus-sensors-57637408 | dbus-sensors | easy | 1 / 8 | 1 | 5 | runtime | 3/3 identical (5 suites) | 1.0 | 0.0 | 1.0 |
| dbus-sensors-6f8b760f | dbus-sensors | medium | 1 / 6 | 3 | 5 | runtime | 3/3 identical (5 suites) | 1.0 | 0.0 | 1.0 |

Per-run suite counts are logged for all 18 tasks; in every task all three runs returned the same suite set, so no suite was dropped as flaky (nine bmcweb tasks were re-derived with counts logged and matched the committed lists). P2P counts include the
suite of the changed test file (it passes with the gold patch). Tier rule and F2P/P2P method as above.

## Candidates screened and not included

| Candidate | Reason |
|---|---|
| bmcweb 64fe802, 77bc4d1 | base predates the Boost 1.90 upgrade; does not compile against the distro Boost |
| bmcweb 762a7418 | the hidden tests only check the `@odata.type` version strings (`v1_1_0`); the new properties and schema files in the statement are untested, so a correct implementation could not be told from a wrong one. Dropped |
| bmcweb d7744fe | all tests already pass at base plus tests: no F2P |
| bmcweb dbc915a, 8b09939 | the changed test binary prints no gtest result with or without the gold patch (`NOGTEST`); not investigated |
| bmcweb 60a0de1, ee00e47, c910864 | refactors whose tests only assert a changed return type or constructor shape: no behaviour a statement could specify |
| bmcweb 5d4a41f, 904d2df, c9e31be, 33d7d41, ae2305a, e7df55c, f8a4e24, 25219b3, c846fb5, 741c1c1, 908cff0, bb662f2 | base plus tests does not compile (new API in the tests); F2P has to be picked by hand from the cases that pass with gold and the statement has to name the API. Held for a later change |
| dbus-sensors e2fa03e | tests already pass at base plus tests: no F2P |
| dbus-sensors 60cb7bf, 36a6386, 2fe5571, 393c0f7, 7c81d42 | base plus tests does not compile (new API), nvidia-gpu: held. Their suite also cannot pass in a container (io_uring) |
| phosphor-host-ipmid | one commit with tests since 2026-03 (346c88f, a feature whose tests need a new API); its dependency chain (phosphor-logging, phosphor-dbus-interfaces, sdeventplus, stdplus) is not worth one task. Not attempted |

## Known limits

- Several easy tasks change a constant or one call (27e0930b, 4d7aaa03, 82570f3f); their statements give the exact
  expected values.
- Pass-to-pass is suite level. For dbus-sensors it is 5 suites, because nvidia-gpu cannot pass in a container.
