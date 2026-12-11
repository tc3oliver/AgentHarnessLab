# Firmware repository-level benchmark: feasibility study

Date: 2026-12-11. Scope: CPU/Docker only (no GPUs used). Repos: tianocore/edk2, tianocore/edk2-platforms, openbmc/openbmc, openbmc/bmcweb, openbmc/phosphor-host-ipmid, openbmc/sdbusplus, openbmc/dbus-sensors, openbmc/webui-vue.

Working copies and artefacts: `<workdir>/` (blobless shallow clones `--shallow-since=2024-10-01`, scripts `yield.py`, `pipeline/sdbusplus/`, `pipeline/bmcweb/`).

## 1. Recommendation (short)

1. Start with **openbmc/sdbusplus** (pilot, proven end-to-end) and **openbmc/bmcweb** (highest yield, needs one more day of environment work). Add **dbus-sensors** and **phosphor-host-ipmid** as small extras with the same Docker base. These four share one toolchain (gcc-15, meson, ninja, libsystemd, gtest, dbus-daemon).
2. **edk2** is the second wave: real host-based unit tests exist (GoogleTest/cmocka, ~79 GoogleTest sources, 11+ `*HostTest.dsc`), BSD-2-Clause-Patent, but the environment is heavier (BaseTools, submodules, a ~1.1 GB compressed official container) and many bug-fix commits do not touch a test that runs in CI. Not run in this study; estimates are marked as such.
3. **Drop for now**: edk2-platforms (almost no host tests; its only unit test was moved to edk2), openbmc/openbmc (bitbake recipes; tests are upstream-layer subtree bumps; build or QEMU boot takes hours), webui-vue (works, vitest is cheap, but only ~1 candidate per 2 years).
4. Contamination: all repos are public and old commits are in any pretraining crawl. Use a rolling post-cutoff window (see section 6) and store author and committer dates per task.
5. Expect the verifier to fit in 10 minutes only if the image bakes every dependency (no network, no wrap fetch at build time). Measured for sdbusplus: about 70 s per task.

## 2. Per-repo summary

Counts are from `git log --no-merges --since=2024-12-11` on the default branch (author date) using path filters (see "Method"). "src+test" = commit touches at least one test file and at least one non-test file. "fix-ish" = subject matches a bug-fix keyword list and not typo/format/clang-tidy/docs. src+test is an upper bound for any F2P-capable task (feature commits with tests also give F2P tests); fix-ish is a lower bound for bug-fix tasks. "Est. usable" is my judgement after reading examples and is NOT verified by running each one.

| Repo | Licence (LICENSE file) | Commits in window | src+test | fix-ish | Est. usable tasks / 2 y | Test mechanism without hardware | Verifier time (measured / est.) |
|---|---|---|---|---|---|---|---|
| edk2 | BSD-2-Clause-Patent (`License.txt`) | 3718 | 61 | 6 | 20-40 (est.) | Host-based: GoogleTest and cmocka built via `stuart_ci_build` / `HostTest.dsc`; OVMF boot under QEMU (heavy, not needed) | est. 5-15 min incl. BaseTools (not measured) |
| edk2-platforms | BSD-2-Clause-Patent | 850 | 8 | 1 | 0-2 | None meaningful; "Test" dirs are firmware test-point libs, not host tests | n/a |
| openbmc/openbmc | Apache-2.0 for the meta layer; vendored layers carry their own (OE core: MIT) | 5824 | 40 | 1 | 0-3 | bitbake build, QEMU romulus/ast2600 boot, robot tests | hours (not attempted) |
| bmcweb | Apache-2.0 | 739 | 118 | 16 | 40-60 (est.) | meson + GoogleTest, 84 test files, no hardware | est. 5-10 min (configure verified; link not reached, see 4.2) |
| phosphor-host-ipmid | Apache-2.0 | 229 | 11 | 0 | 2-5 | meson + gtest | est. 2-4 min |
| sdbusplus | Apache-2.0 | 159 | 47 | 5 | 15-25 (est.) | meson + gtest/gmock, 51 test sources, needs a D-Bus daemon | measured 59-68 s per task |
| dbus-sensors | Apache-2.0 | 296 | 60 | 4 | 10-20 (est., mostly nvidia-gpu and mctp features) | meson + gtest under `src/tests/` | est. 2-5 min |
| webui-vue | Apache-2.0 | 106 | 8 | 1 | 1-5 | vitest (migrated from jest 2026-01-08, commit `e5b9cca`), 23 spec files | est. npm ci 1-2 min + tests <1 min (not run) |

Method: `<workdir>/yield.py <repo> '<test-path-regex>' <n>`; regexes per repo: edk2 `/UnitTest/|/Test/|HostTest|GoogleTest|InternalUnitTest`, bmcweb `^test/`, sdbusplus/host-ipmid `^test/|/test/`, dbus-sensors `src/tests/`, webui-vue `\.spec\.|\.test\.|tests/`. Known limitations: keyword filter misses fixes whose subject has no keyword; path filter counts test-only helper edits; clones are shallow from 2024-10-01 so earlier history was not examined.

## 3. Evidence per repo

### 3.1 openbmc/sdbusplus (pilot)

- Build: meson (`>=1.1.1`), `cpp_std=c++23`. Tests use `<flat_map>`, which needs libstdc++ 15: gcc-14 on Ubuntu 24.04 fails with `flat_map: No such file or directory`. Ubuntu 26.04 (gcc-15.2) works.
- `subprojects/*.wrap` use `revision = HEAD` (googletest, nlohmann_json, stdexec). This is not reproducible and needs network at build time; the image must pin them (done: distro gtest/json, stdexec v0.11.0 headers baked in, no wrap fetch).
- Tests need a D-Bus bus: `sdbusplus::bus::new_bus()` opens the system bus. Fix: `dbus-run-session` plus `DBUS_SYSTEM_BUS_ADDRESS=$DBUS_SESSION_BUS_ADDRESS`. Without it about 20 suites fail with `org.freedesktop.DBus.Error.FileNotFound`.
- Hidden dependency not declared in `meson.build`: `python3-jsonschema` (needed by `tools/sdbusplus/event.py`).
- Flakiness: the async/fdio suites need inotify instances. With the host limit `fs.inotify.max_user_instances=128` also used by other processes, `test_fdio*`, `test_mutex` failed intermittently (seen in about 3 of 7 runs across base and base+test.patch, up to 5 fdio_timed suites plus `test_fdio` and `test_mutex` at once) and passed in the others; the 128 limit was observed and not changed. P2P lists must be derived from several repeated runs and flaky suites excluded or retried.
- Examples (SHA, date, verdict):
  - `2419ea22e434` 2026-03-10 "fix /= "" creating invalid object path": qualifies, proven below. Pure C++ unit tests, 3 F2P tests.
  - `54d3b98e3c0d` 2026-06-16 "exception: handle sd_bus_error ownership properly": qualifies (test `test/exception/sdbus_error.cpp` uses the mock; a memory-ownership bug may only fail under ASan, so check F2P really fails without sanitizer).
  - `3b20e0a917c7` 2026-06-12 "async: aserver: handle invalid enums": qualifies (new test `test_aserver_invalid_enum.cpp` plus `test/meson.build`; the test file must be added by the test patch, so base fails at build/run time).
  - Not qualifying: `1ddd408f1bd8` 2026-11-12 "Fix typos using typos tool" (touches a test but is not behavioural).

### 3.2 openbmc/bmcweb

- 84 test sources under `test/` (`test/meson.build` lists them), meson `>=1.3.0`, C++23, Boost 1.90 (wrap), nghttp2 >=1.66, openssl, zstd, tinyxml2, CLI11, libpam, systemd (`systemd.pc`), sdbusplus (wrap, `revision = HEAD`), gtest.
- Environment attempt (see 4.2): after adding `libpam0g-dev systemd-dev libnghttp2-dev libzstd-dev libtinyxml2-dev libcli11-dev libboost-all-dev` and vendoring sdbusplus at a fixed commit into `subprojects/`, meson configure passed and 188 compile steps started. Link failed for `bmcweb` and the gtest binaries: `undefined reference to boost::asio::error::get_netdb_category()` (also `get_addrinfo_category`, `get_misc_category`). bmcweb builds Boost asio with `BOOST_ASIO_SEPARATE_COMPILATION` and `BOOST_ASIO_NO_DEPRECATED`; the distro Boost 1.90 package is not a drop-in. Forcing the bundled `boost.wrap` (cmake tarball, sha256 matches) failed: the wrap has no meson.build and meson's cmake subproject path does not work for it ("Subproject exists but has no meson.build file"). Not resolved. Likely fix, untested: build Boost 1.90 from the tarball with its own cmake/b2 into `/usr/local` in the image (this is what upstream's CI base image does), then keep distro packages for the rest.
- Examples:
  - `ab4232093264` 2026-06-23 "Fix event log timestamp parse error": qualifies. Changes `redfish-core/src/event_log.cpp` (+9/-1) and adds 11 lines to `test/redfish-core/include/event_log_test.cpp`. Pure parser, no D-Bus. Split prepared in `pipeline/bmcweb/patches/` (not run to completion).
  - `77bc4d135782` 2026-03-17 "Fix collection Members io_error regression": qualifies. Header-only fix plus 17 test lines in `collection_test.cpp`.
  - `e8e392ffa9d7` 2026-12-03 "http2: fix heap use-after-free from re-entrant memSend": borderline. UAF may not make a plain gtest fail without ASan, and the commit is 8 days old (outside any model's training data, good for contamination, but not yet stable).
  - Not qualifying: `3577e44683a5` 2025-08-19 "Fix includes" (build hygiene, no behaviour change).

### 3.3 openbmc/phosphor-host-ipmid

- meson, gtest. Needs phosphor-logging, phosphor-dbus-interfaces, sdeventplus, stdplus, sdbusplus (all openbmc libs), boost (context, coroutine). Dependency chain is the main cost: each library must be built or installed at a pinned commit in the image.
- Only 229 commits in window and 11 src+test, none are bug fixes by keyword. Examples: `346c88f` 2026-07-20 "Add specific-length vector unpack" (feature + `test/message/unpack.cpp`, qualifies as feature task), `879c1d8` 2025-07-03 "remove IPMI_CC" (refactor, F2P unclear), `4b0e494` 2026-09-01 "fix spelling" (no).

### 3.4 openbmc/dbus-sensors

- meson, tests under `src/tests/` (nvidia-gpu, MCTP). 60 src+test commits but mostly large nvidia-gpu feature commits where the test file is new.
- Examples: `e2fa03e12b21` 2026-07-08 "mctp: fix object_path encapsulation" (qualifies, `src/tests/test_MCTPReactor.cpp`), `5763740` 2026-10-30 "mctp: accept an I3C address published as bytes" (qualifies, `test_MCTPEndpoint.cpp`), `60cb7bf4009a` 2026-08-13 "nvidia-gpu: avoid PDI error bindings in controls" (qualifies if the mock-based test fails at base). Not verified by build; dependencies as for host-ipmid plus boost/asio.

### 3.5 openbmc/webui-vue

- vitest (`npm test` = `vitest run`), `engines.node >=18.18`, 23 spec/test files for 209 source files: low coverage means few F2P tests. No `.nvmrc`.
- Examples: `313d15cf9f14` 2025-08-18 "Fix Unit tests and useI18n() misuse" (test infra fix, F2P unclear), `c4a26d2` 2026-04-10 "ProfileSettings: show current session privilege" (feature + spec, qualifies), `75b0203` 2025-12-21 "Migrate Vuelidate v1 to v2" (migration; test changes track the API, weak problem statement). Jest to vitest migration (`e5b9cca`, 2026-01-08) means tasks before that date need a different runner.

### 3.6 openbmc/openbmc

- Meta layers and recipes. The 40 src+test commits are mostly subtree updates of vendored upstream layers (`test_mbox.py`, `bb/tests/fetch.py`, `oeqa/...`), not firmware bug fixes. The only own-test commit seen: `1006e2b17a00` 2026-05-21 "meta-google: usb-network: argument safety check" (shell test `usb_network_test.sh`, run via a recipe test). Verification via bitbake or QEMU romulus/ast2600 needs tens of GB and hours; not attempted. Not suitable for a 10-minute verifier.

### 3.7 tianocore/edk2

- Host-based test infrastructure: `UnitTestFrameworkPkg` (cmocka, GoogleTest, subhook as git submodules), host DSCs such as `MdePkg/Test/MdePkgHostTest.dsc`, `NetworkPkg/Test/NetworkPkgHostTest.dsc`, `SecurityPkg/Test/SecurityPkgHostTest.dsc`, `CryptoPkg/Test/CryptoPkgHostUnitTest.dsc`, `UefiCpuPkg/Test/UefiCpuPkgHostTest.dsc` (11 found). 79 `GoogleTest*.cpp` sources. CI runs `stuart_ci_build -c .pytool/CISettings.py` with the HostUnitTest plugin (CISettings lists `GoogleTestLib/googletest`). Targets DEBUG/RELEASE/NOOPT.
- Toolchain: `pip-requirements.txt` pins `edk2-pytool-library~=0.23`, `edk2-pytool-extensions~=0.31`, antlr4, regex, pefile; Python 3.12; official CI container `ghcr.io/tianocore/containers/fedora-43-test:b562821` (manifest inspected: 9 layers, 1.13 GB compressed; uncompressed size not measured). Pull was started but stopped; no edk2 build or test was run in this study.
- Gotchas found from commit inspection: (a) the test being fixed may not be part of any CI DSC at the base commit (`6d127c21406c` 2026-06-14 "ManageabilityPkg: Fix IPMI vulnerabilities and memory leak": the commit message says the unit tests had syntax errors, so at base the test does not even compile; F2P would be "compiles and passes", a weak signal); (b) leak or memory-safety fixes (`114f4df41bdc` 2026-12-07 mbedtls leaks) fail only under LeakSanitizer/ASan, so the harness must build with sanitizers and treat sanitizer exit as failure; (c) submodules (openssl, mbedtls, etc.) make the checkout large; use `stuart_setup`/`stuart_update` on only the needed packages, and bake them into the image.
- Examples: `2d7db606364e` 2026-09-09 "NetworkPkg/Ip6Dxe: Fix allocation and packet memory safety" (adds `GoogleTest/Ip6OptionGoogleTest.cpp`, +46 lines; qualifies, multi-bug commit so the problem statement needs careful rewriting); `c76be9ac2cef` 2026-08-06 "NetworkPkg/IScsiDxe: Validate DHCPv6 RootPath fields" (GoogleTest, qualifies); `6d127c21406c` (borderline as above).
- OVMF boot under QEMU is possible (`qemu-system-x86_64 -bios OVMF.fd`, TCG, no KVM needed) but needs a full platform build (10-30 min est.) and yields boot/no-boot signals only; recommended as an optional second-stage check, not the primary verifier.

### 3.8 tianocore/edk2-platforms

- Only 8 src+test commits in window; the "Test" paths are `MinPlatformPkg/Test/Library/TestPoint*` (firmware test points, not host tests) and an AMD override copy. The one real unit test (`Features/ManageabilityPkg/.../IpmiBlobTransferTestUnitTests.c`) was moved to edk2 (`3688e3d` 2026-04-28 "Manageability: Delete ManageabilityPkg"). Build-only checks would be the sole oracle (cross compilers per platform, hours); not a fit.

## 4. Pipeline proof (sdbusplus, one task, in Docker)

Task: `openbmc/sdbusplus` commit `2419ea22e434912c1795b1d87ab90eb31115105b` (2026-03-10, "fix /= "" creating invalid object path"), base `d2628163bca238bbbca5e65643d2748ecbe307f8`. Patch split: `gold.patch` = `src/message/native_types.cpp` (+8/-2), `test.patch` = `test/message/native_types.cpp`, `test/message/types.cpp` (+10/-2).

### 4.1 Result (all runs executed; logs in `pipeline/sdbusplus/run_all.log`)

| State | Build | Tests | F2P suites | Outcome |
|---|---|---|---|---|
| base | 23 s | 34 s | passes (old behaviour) | 47 suites; 42 OK, 5 `fdio_timed` suites failed from the inotify limit (flaky, see 3.1) |
| base + test.patch | 23 s | 44 s | `MessageTypes.ObjectPathOperatorSlash`, `MessageTypes.ObjectPathOperatorSlashEqual`, `MessageFormatting.EmptyFormat` FAIL | 45 OK, 2 suites FAIL (exactly the touched ones) |
| base + test.patch + gold.patch | 23 s | 44 s | all pass (`test-message_types` 12 passed, `test-message_native_types` 14 passed) | 47/47 suites OK |

- F2P = the 3 gtest cases above; P2P = every other gtest/suite that passes in both base+test and base+test+gold (45 suites), minus suites observed flaky.
- Wall time per verification, container start to result: 59-68 s (build 23 s with 128 cores, tests 34-44 s serial; `meson test --num-processes 1` because parallel runs exhaust inotify). Fits the 10-minute budget with large margin even at 4 cores (est. build 2-3 min).
- Image: `fwbench-sdbusplus:base`, 1.06 GB, build 2m17s (apt + stdexec clone), base `ubuntu:26.04`.

### 4.2 Exact commands

```bash
cd <workdir>/pipeline/sdbusplus
# repo/ is a detached worktree of sdbusplus at the base SHA
git -C ../../sdbusplus worktree add --detach $PWD/repo d2628163bca238bbbca5e65643d2748ecbe307f8
git -C ../../sdbusplus diff d2628163bca2 2419ea22e434 -- src  > patches/gold.patch
git -C ../../sdbusplus diff d2628163bca2 2419ea22e434 -- test > patches/test.patch
docker build -t fwbench-sdbusplus:base .          # Dockerfile in that dir
./verify.sh                                       # base
./verify.sh test.patch                            # base + tests  (expect F2P fail)
./verify.sh test.patch gold.patch                 # base + tests + gold (expect all pass)
./run_all.sh                                      # all three, with timings
```

Dockerfile essentials (full file in repo dir): `FROM ubuntu:26.04`; apt: `g++-15 gcc-15 meson ninja-build pkg-config git libsystemd-dev dbus dbus-bin dbus-daemon libgtest-dev libgmock-dev nlohmann-json3-dev libboost-dev python3-{mako,yaml,inflection,jsonschema}`; stdexec v0.11.0 cloned, headers copied to `/usr/local/include`, a `stdexec.pc` pkg-config file written. `inner.sh` (runs in the container, repo mounted read-only and copied to `/tmp`): `meson setup build -Dtests=enabled -Dexamples=disabled -Dwarning_level=1 -Dwerror=false`, `ninja -C build`, then `dbus-run-session -- sh -c 'DBUS_SYSTEM_BUS_ADDRESS=$DBUS_SESSION_BUS_ADDRESS meson test -C build --no-rebuild --num-processes 1 --print-errorlogs'`.

Dead ends hit on the way (each cost a rebuild; all now in the Dockerfile): gcc-14 lacks `<flat_map>`; stdexec has no meson/cmake install path usable by the wrap (copy headers + `.pc`); `cmake --install` of stdexec needs `make` and network (CPM); missing `python3-jsonschema`; no D-Bus daemon; `dbus-run-session` needs `dbus-bin`; `dbus-daemon` fails as a non-root uid without a passwd entry (run as root in the container, source mounted read-only, so no root-owned files land on the host; a first attempt with a bind-mounted writable tree left root-owned files that needed a container to delete).

### 4.3 bmcweb attempt (not completed)

Commit `ab4232093264` (parent worktree prepared, `test.patch` 11 lines, `gold.patch` 9 lines). Image `fwbench-bmcweb:base` (3.1 GB, built on top of the sdbusplus image). Progress: dependency discovery solved, meson configure OK, 188-step build started and compiled most objects; link of `bmcweb` and gtest binaries failed on Boost asio error-category symbols (see 3.2). So the F2P/P2P loop for bmcweb is NOT proven. Time spent about 40 min; expect another half day to pin Boost.

## 5. Toolchains and images (summary)

| Stack | Needed | Image size | Notes |
|---|---|---|---|
| openbmc C++ libs (sdbusplus, host-ipmid, dbus-sensors) | gcc-15, meson, ninja, libsystemd, gtest/gmock, nlohmann-json, boost, python mako/yaml/inflection/jsonschema, dbus-daemon, stdexec | 1.06 GB (measured) | one base image, per-repo thin layer |
| bmcweb | the above + boost 1.90 built as upstream does, nghttp2>=1.66, openssl, zstd, tinyxml2, CLI11, libpam, systemd-dev | 3.1 GB with distro boost-all (measured); link failed | pin boost; vendor sdbusplus at a SHA |
| edk2 host tests | gcc, nasm, iasl (acpica), python 3.12 + edk2-pytool, make, git submodules (cmocka, googletest, subhook, openssl/mbedtls as needed), lcov | official container 1.13 GB compressed (manifest; not pulled fully) | estimate only |
| webui-vue | node >=18.18 (use 20 or 22), npm ci | about 400 MB node image + node_modules (est.) | not run |
| openbmc/openbmc | bitbake, 50+ GB build tree, QEMU | n/a | out of scope |

## 6. Contamination and date policy

- All eight repos are public on GitHub; every commit older than a model's training cutoff may be memorised, including the gold patch. Gerrit review text is also public.
- Record per task: `author_date`, `committer_date`, merge date, and the repo HEAD date at collection time. Today is 2026-12-11; the candidate pools above span 2024-12 to 2026-12-07.
- Policy: build a "fresh" split containing only tasks whose commit date is later than the newest cutoff of any model under evaluation (for a model with a June 2026 cutoff, only commits from July 2026 onward are clean; in this study that is roughly 40-50 percent of the strict-fix candidates for sdbusplus and bmcweb, e.g. `54d3b98e3c0d`, `3b20e0a917c7`, `e8e392ffa9d7`). Keep an "older" split for training signal and label it as possibly contaminated. Refresh monthly; the window slides forward and old tasks migrate to the older split.
- Mitigation beyond dates: rewrite problem statements (do not paste commit messages, they often contain the fix and `Tested:` lines), strip `Change-Id`, and do not give the agent `.git` history after the base commit.

## 7. Licensing and redistribution

- edk2, edk2-platforms: BSD-2-Clause-Patent (SPDX in headers; `License.txt`). Redistribution of patches and metadata is allowed with copyright notice retained; the "Patent" clause grants a patent licence to recipients. Submodules have their own licences (openssl Apache-2.0, mbedtls Apache-2.0/GPL-2.0+ dual, cmocka Apache-2.0, googletest BSD-3, brotli MIT, libspdm BSD-3 and others). Do not redistribute submodule trees; reference by SHA.
- openbmc repos (bmcweb, sdbusplus, host-ipmid, dbus-sensors, webui-vue): Apache-2.0 per `LICENSE`. Commit messages contain contributor names and corporate email addresses in `Signed-off-by`; strip or hash them in released metadata. The openbmc/openbmc umbrella repo vendors layers with other licences (MIT, GPL for some recipes/patches).
- Recommended: ship task metadata plus a script that fetches the upstream commit by SHA (do not bundle upstream source), keep our own rewritten problem statement, and include `NOTICE` with repo, SHA and licence per task. I am not a lawyer; confirm with legal before external release.

## 8. Proposed task schema (`task.toml`)

```toml
schema_version = 1
id = "openbmc__sdbusplus-2419ea22"          # <org>__<repo>-<short sha of gold commit>
split = "fresh"                              # fresh | older ; see contamination policy

[source]
repo = "https://github.com/openbmc/sdbusplus"
base_commit = "d2628163bca238bbbca5e65643d2748ecbe307f8"
gold_commit = "2419ea22e434912c1795b1d87ab90eb31115105b"
author_date = "2026-03-10"
committer_date = "2026-03-10"
license = "Apache-2.0"
collected_at = "2026-12-11"
upstream_review_url = ""                     # optional, Gerrit/PR link; not shown to the agent

[problem]
statement_file = "problem.md"                # rewritten, no commit message, no fix hints
category = "bugfix"                          # bugfix | feature | refactor
language = ["c++"]
difficulty_estimate = "easy"                 # by gold patch size and files touched
gold_files = ["src/message/native_types.cpp"]

[patches]
gold = "gold.patch"                          # non-test files, hidden from the agent
test = "test.patch"                          # applied by the verifier before running

[environment]
image = "fwbench-sdbusplus:base"
image_digest = "sha256:..."                  # pin by digest
dockerfile = "Dockerfile"
network = false
needs_dbus_session = true
cpu = 4
memory_mb = 4096
setup = ["meson setup build -Dtests=enabled -Dexamples=disabled -Dwarning_level=1 -Dwerror=false"]
build = "ninja -C build"
test_cmd = "dbus-run-session -- sh -c 'DBUS_SYSTEM_BUS_ADDRESS=$DBUS_SESSION_BUS_ADDRESS meson test -C build --no-rebuild --num-processes 1'"
timeout_s = 600

[tests]
runner = "gtest"                             # gtest | cmocka | vitest | stuart_hostbased
fail_to_pass = [
  "test-message_types::MessageTypes.ObjectPathOperatorSlash",
  "test-message_types::MessageTypes.ObjectPathOperatorSlashEqual",
  "test-message_native_types::MessageFormatting.EmptyFormat",
]
pass_to_pass_file = "p2p.txt"                # derived: passes in base+test and base+test+gold in N>=3 runs
flaky_excluded = ["test_fdio*", "test_mutex"]   # inotify-limit sensitive, see report 3.1
sanitizers = []                              # e.g. ["address","leak"] for UAF/leak tasks

[validation]
repeat_runs = 3
base_f2p_fail = true                         # recorded by the build pipeline
gold_f2p_pass = true
gold_p2p_pass = true
last_validated = "2026-12-11"
timings_s = { build = 23, test = 44, wall = 68 }
```

Verifier rule: reward = 1 only if every F2P test passes and every P2P test still passes after applying the agent's patch on top of base + `test.patch`; test files in `test.patch` must be restored/overwritten before grading to prevent the agent from editing tests. Admission of a task into the benchmark requires the three validation booleans above (base F2P fails, gold passes, P2P stable over 3 runs).

## 9. Next steps (ordered)

1. Productise the sdbusplus pipeline: script that, from a SHA, splits patches by path, derives F2P/P2P from 3 repeated runs, writes `task.toml`. Run it over all 47 sdbusplus src+test commits to get a real (not estimated) yield number. Half a day.
2. Fix bmcweb Boost (build Boost 1.90 from the tarball in the image), prove `ab4232093264`, then batch the 118 candidates. One day.
3. Reuse the base for dbus-sensors and phosphor-host-ipmid (add phosphor-logging/pdi/stdplus/sdeventplus at pinned SHAs). One day each.
4. edk2 pilot: pull the official container, check out one GoogleTest task (`c76be9ac2cef` or `2d7db606364e`), run `stuart_ci_build` for one package with `-t NOOPT TOOL_CHAIN_TAG=GCC`, record time. Decide after measuring.
5. Skip edk2-platforms, openbmc/openbmc, and defer webui-vue.

## 10. Caveats

- Yield counts are heuristic and not run per commit; only one task (sdbusplus) was executed end to end.
- bmcweb build was not completed; edk2, host-ipmid, dbus-sensors, webui-vue were analysed from source and git history only; their timings are estimates and are marked as such.
- The test suite flakiness (inotify limit) is a property of the host sysctl; on a dedicated verifier host it may not appear, but the P2P derivation should still repeat runs.
