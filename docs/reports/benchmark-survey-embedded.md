# Embedded / Firmware / Kernel Benchmark Survey

Date of survey: 2026-12-11. Method: GitHub API and raw files, Hugging Face dataset cards, arXiv abstract pages. Anything I could not confirm from a primary source is marked **unverified**. Numbers are quoted from the source named next to them; I did not run any benchmark.

Target domains: BIOS/UEFI/EDK II, BMC/OpenBMC, Embedded Linux (Yocto, drivers, Device Tree, Kconfig). Task format assumed: Harbor-style (Dockerfile + instruction + tests that write a reward).

## 0. Headline finding

No benchmark found covers BIOS/UEFI/EDK II or OpenBMC. Searches for "UEFI / EDK II / OpenBMC / BitBake benchmark" returned nothing relevant (see section 4). So no candidate is DIRECT for BIOS or BMC. For Embedded Linux, only Live-kBench (kernel crash repair) is a DIRECT-ish hit, and only for the kernel-debugging slice. Everything else is PROXY.

## 1. Comparison table

Legend: Class = DIRECT / PROXY for the named domain. Verify = how the reward is computed. Level = suitable as model-level (single-shot prompt to code) or agent-level (multi-step in a workspace). Cost = integration cost to Harbor format (L/M/H).

| Benchmark | Size (verified) | Domain | Verify | Level | Env shipped | HW needs | Licence | Last commit | Class | Cost | Recommendation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| EmbedEval | README says 309 cases (219 public + 48 private; arithmetic inconsistent); git tree has 251 public case dirs; 51 are `embedded-linux` | Zephyr (190 dirs), Linux drivers (16), Yocto (12), U-Boot (4), userspace/netw/OTA, DT, Kconfig, ESP-IDF, STM32 | Mixed per case: regex checks (L0/L3) on all; compile + `native_sim`/QEMU + hidden Ztest on a subset. Embedded-Linux/Yocto cases are regex only per README | Model-level (agent mode exists) | Dockerfile for Zephyr + STM32; optional | None (simulators) | Apache-2.0 | 2026-12-11 (v0.2.0) | PROXY (Embedded Linux, partial) | M | Integrate now, Zephyr/hidden-test subset only; regex-only cases as secondary |
| RealEmbedBench | Paper claims 5,142 samples; repo ships 4 JSON files (1,426 / 3,026 / 80 / 610) | Embedded application-layer C (RTOS-level, cross-OS translation) | **Unverified** (repo has `dataset_with_tests.json`, method undocumented) | Model-level | No | Unknown | None stated (no LICENSE) | 2026-07-14 (single commit) | PROXY (weak) | H | Skip (revisit if licence + harness appear) |
| EmbedBench (EmbedAgent) | 126 cases, one split | Arduino / ESP32 / Pico: coding, circuit design, migration | Wokwi virtual-circuit simulation with test vectors | Model-level | No | Wokwi simulator (hosted service, **access terms unverified**) | HF dataset Apache-2.0; GitHub repo has no licence file | 2026-01-22 | PROXY (weak, MCU hobby platforms) | M-H | Skip (later only if Wokwi runs offline) |
| Live-kBench | Paper: 534 bugs (initial release); HF `bugs` subset: 1,452 rows | Linux kernel crash repair from syzbot | Patched kernel built and crash reproducer re-run in VMs (kGym); plus LLM-judge equivalence and file/function IoU localization | Agent-level | Yes: kEnv Docker images, but needs a kGym build/run service | Large build farm; kGym service endpoint required | HF dataset MIT; kGymSuite MIT; live-kbench repo has no LICENSE file in root | 2026-09-14 (branch `oss-releases`) | DIRECT (Embedded Linux kernel debugging) | H | Later (pilot a small subset) |
| EmbedGym-Bench | Paper: 598 tasks, 6 MCU-framework pairs (count from abstract; not re-counted) | Arduino/AVR, ESP32-S3 (QEMU), nRF52840 (Renode), Zephyr, ESP-IDF | Hidden timed hardware-state assertions on emulated MCU | Agent-level | Yes: Docker images on ghcr, run scripts | None (emulators) | AGPL-3.0 (README badge; GitHub detection says NOASSERTION) | 2026-11-30 | PROXY | M | Integrate now as pilot (best fit for Harbor among MCU benches), check AGPL first |
| IoT-SkillsBench | 42 Zephyr tasks (nRF52840) among three platform pairs | Arduino, ESP-IDF, Zephyr | Compile, then behavior check on real board | Agent-level | Partial | **Physical boards** | Apache-2.0 | 2026-07-09 | PROXY | H | Skip (needs hardware) |
| Closed-loop embedded agents (Carrasco et al.) | 5 tasks | ESP32 control loops | Hidden evaluator + simulated plant on simulated ESP32 | Agent-level | Docker dir present | None | None found | 2026-04-14 | PROXY | M | Skip (5 tasks); borrow the feedback-regime design |
| kBenchSyz / kGym | 279 bugs original (later revision reports 504; paper-level only) | Linux kernel crash repair | Crash reproduction in kGym | Agent-level | Superseded by Live-kBench stack (kGymSuite) | kGym service | MIT (kGymSuite) | 2026-05-08 | DIRECT (kernel) | H | Skip (use Live-kBench instead) |
| RGym | 143 syzbot bugs (paper) | Linux kernel repair, local Docker + QEMU | Reproducer in QEMU | Agent-level | Paper says Docker+QEMU; **no repo found** | Commodity host | Unverified | n/a | DIRECT (kernel) | H | Skip until code is released |
| DriveBench (AutoDriver) | Paper: 235 validated cases (from 612), v5.10 to v6.10 | Linux driver maintenance across kernel API changes | Build, QEMU boot, runtime tests (paper); **no release link found** | Agent-level | Unverified | None expected | Unverified | n/a | DIRECT (Linux drivers) | H | Skip until artifact is located |
| CoEvoBench | 316 tasks (202 commits, 268 modules), v6.19 to v7.2 | Linux driver adaptation | Agreement with developer reference patch; build outcomes | Model-level | No release found | None | Unverified | n/a | DIRECT-ish (drivers), weak oracle | H | Skip |
| OSS-Bench | 3 projects (php-src, git, redis; 10,534 / 10,592 / 5,145 functions) | General C projects | Build, project tests, ASan/UBSan | Model-level | Beta | None | Unverified | 2026-08-30 | PROXY (not embedded) | M | Skip for domain; reuse the method |

## 2. Per-benchmark notes

### 2.1 EmbedEval

Sources: https://github.com/Ecro/embedeval (README, `LICENSE`, `cases/`), GitHub API metadata.

- **Size and coverage.** README badge and text say 309 cases (219 public + 48 private held-out); these do not add up, and the README platform table totals about 179 while the category heading says 24 in one place and 23 in another. I counted the git tree on 2026-12-11: 251 case directories under `cases/` (zephyr 190, embedded-linux 51, esp-idf 5, stm32-hal 4, freertos 1). Embedded-linux breakdown: linux-driver 16, yocto 12, linux-userspace 8, networking-kernel 5, ota-swupdate 4, boot-uboot 4, ota-rauc 2. Device Tree (8) and Kconfig (8) cases are Zephyr-flavoured. Treat the 309 headline as unverified; use the tree.
- **Verification.** Five layers (static regex, compile, run on `native_sim`/QEMU with a 10 s timeout, regex heuristics, mutation tests of the checks). README states no LLM judge. Compile and run layers are skipped unless `EMBEDEVAL_ENABLE_BUILD` is set. Per README table, Linux kernel and Yocto cases are graded at L0 and L3 only, i.e. regex over generated text, not a kernel build or BitBake run. I read `yocto-001`: its checks look for strings such as `md5=` and `${D}`. This is string match, so a recipe that parses can fail and an invalid recipe can pass. Newer Zephyr cases use hidden Ztest suites with seeded-bug negatives, which is much stronger.
- **Grader strength (own numbers).** README reports its grader catches 57.8% of a held-out set of seeded violations; value and print-text holes are "open by design". a frontier-model score of 95.7% on 309 cases (maintainer-reported) is near ceiling, so discrimination is low for frontier models (README says the same).
- **Level.** Single-file, single-shot generation; `agent` and `bugfix` modes exist but are the author's own loop.
- **Environment.** `Dockerfile`, `docker-compose.yml`, `docker/stm32/`; default mode needs no Docker. Python 3.12+, uv.
- **Hardware.** None.
- **Contamination and leakage.** Public cases include `reference/main.c` next to the prompt, so answers are in the repo; README says 48 private cases are in a separate repo (not inspected) and offers `--after-date` and content hashes. README admits many cases were written by Claude agents, so traps that other model families hit may be missing. Cases created 2026-03 onward, so training-set overlap is plausible for any model trained after that.
- **Licence.** Apache-2.0 (LICENSE file present).
- **Maintenance.** Created 2026-03-23, last push 2026-12-11, 254 commits, tags v0.1.0 and v0.2.0, 14 stars. Single maintainer; check quality drifts (README documents repeated audits that changed scores).
- **Harbor integration.** Each case already has prompt + checks + reference. Convert: instruction = `prompt.md`; Dockerfile = Zephyr SDK image; test = run `embedeval` check for one case against `/workspace/src/main.c`; reward = pass/fail. Cost is moderate because the check harness is Python with the `embedeval` package. Start with the ~88 cases graded by hidden tests (README figure) to avoid regex gaming.
- **Class and recommendation.** PROXY for Embedded Linux (regex-only Yocto/driver slice is weak evidence), DIRECT for nothing. **Integrate now**, restricted to hidden-test Zephyr cases plus the Yocto/Kconfig/Device Tree cases flagged as secondary and not scored as primary.

### 2.2 RealEmbedBench

Sources: https://github.com/huangyujun1215/RealEmbedBench (README, file listing via API).

- **Size.** README: paper-level 5,142 samples (1,426 generation, 3,026 completion, 80 state machine, 610 cross-OS pairs). The repo ships four JSON files with those counts plus `dataset_with_tests.json` (about 2 MB).
- **Domain.** "Application-layer" embedded C; README says explicitly not low-level driver or hardware-in-the-loop. Therefore not BIOS/BMC/driver.
- **Verification.** Not documented. The test file suggests function-level tests but I could not confirm how they run, which toolchain, or which OS. Unverified.
- **Environment, HW.** No Docker, no QEMU, no instructions.
- **Contamination.** Samples derive from real open-source project code ("project context"), which is likely in pretraining data. No leakage discussion.
- **Licence.** None stated; GitHub reports no licence. Cannot redistribute or safely vendor.
- **Maintenance.** One commit, 2026-07-14, 0 stars. The paper itself could not be located from the README (no link). Unverified.
- **Integration cost.** High: need to reverse-engineer the test runner per project.
- **Class and recommendation.** PROXY (weak). **Skip.**

### 2.3 EmbedBench (EmbedAgent)

Sources: https://huggingface.co/datasets/xhwl/EmbedBench, https://github.com/icip-cas/EmbedAgent, https://arxiv.org/abs/2506.11003.

- **Size.** 126 rows, single split, about 707 kB. Fields: id, problem, diagram, sketch, test.
- **Domain.** Arduino, ESP32, Raspberry Pi Pico: programming, circuit design, cross-platform migration. Hobby MCU level; nothing on Linux, firmware stacks, or build systems.
- **Verification.** Virtual circuit simulation on Wokwi with test cases. Whether Wokwi runs offline/in a container without an account or token is unverified.
- **Level.** Model-level (paper also tests compiler feedback and RAG).
- **Environment.** Repo contains README, dataset, eval scripts, paper appendix; no Docker.
- **Contamination.** Golden code and tests are in the public dataset; manually built but 2025 release, so leakage is plausible.
- **Licence.** HF card Apache-2.0; the GitHub repo has no licence file (API returns null).
- **Maintenance.** Last commit 2026-01-22, 9 stars, paper at ICSE '26 per search summary (unverified beyond the arXiv ID).
- **Integration cost.** Medium-high due to Wokwi dependence and circuit diagrams as input.
- **Class and recommendation.** PROXY (weak). **Skip.**

### 2.4 Live-kBench

Sources: https://github.com/ARiSE-Lab/live-kbench (branch `oss-releases`), https://arxiv.org/abs/2602.02690, https://huggingface.co/datasets/live-kbench/live-kbench, https://github.com/ARiSE-Lab/kGymSuite, project page https://www.cs.columbia.edu/~junfeng/papers/live-kbench/.

- **What it is.** ICML 2026 paper "Outrunning LLM Cutoffs: A Live Kernel Crash Resolution Benchmark for All" (arXiv v3 revised 2026-06-17). A continuously updating pipeline: crawl fresh syzbot bugs, run an agent in the kEnv container, score patch.
- **Size.** Paper: initial release Live-kBench-2512 with 534 bugs. HF card: `bugs` subset 1,452 rows, 231 MB. The relation (probably the evaluated subset vs everything crawled) is not stated; unverified.
- **Verification.** Three metrics: (1) crash resolution: patched kernel built and reproducer re-run across VM instances by kGym, verdicts `notReproduced / reproduced / compilationError / timeout`; (2) LLM-judge equivalence with developer patch (5 votes); (3) file/function IoU. Only (1) and (3) are objective. Use (1) as the reward; treat (2) as diagnostic, never primary. Note (1) rewards "plausible" patches: paper says about 74% plausible but only about 20% equivalent to developer fixes, so a reproducer-only reward can pass wrong fixes.
- **Level.** Agent-level (SWE-agent, mini-SWE-agent, OpenHands wrappers; stateless and stateful modes; stateful feedback gives +29% per project page, 25% per another abstract version, the figures differ across versions).
- **Environment.** kEnv Dockerfiles (`docker/kenv.Dockerfile`, per-agent images). But reward needs a kGym service (distributed kernel build and VM reproduction) via `KGYM_ENDPOINT`; I did not find a local/QEMU-only mode in this repo. RGym's paper says kGym depends on GCP (secondhand, unverified for current release).
- **Hardware.** No special hardware, but heavy compute: kernel builds per patch plus VMs.
- **Contamination.** Designed against it: bugs are scraped continuously, and the paper reports up to 25% higher equivalent-patch rate on pre-cutoff bugs, which is a useful contamination probe. Risk for us: dataset rows include syzbot report, reproducer and (via git) the fix, so a frozen snapshot loses the "live" benefit and the upstream fix is public. Duplicates with kBenchSyz expected (same source, same team); not checked.
- **Licence.** HF dataset MIT; kGymSuite MIT. The live-kbench repo root has no LICENSE file I could find on `oss-releases`; vendored SWE-agent/OpenHands carry their own licences. Treat repo licence as unverified.
- **Maintenance.** Created 2026-05-07, last push 2026-09-14, 11 stars; default branch is `oss-releases` rather than main. README mentions a public leaderboard at karena.io and a dashboard marked "coming soon" in the same file.
- **Integration cost.** High. Per task: Dockerfile with kernel tree at the parent commit, instruction = syzbot report + reproducer, test = build + run reproducer in QEMU. The kGym backend would need to be replaced by a self-hosted QEMU+syzkaller-repro runner (RGym-style) to fit a self-contained Harbor task; syz reproducers also need a syzkaller build. Per-task build time of a full kernel is the real cost.
- **Class and recommendation.** DIRECT for Embedded Linux kernel debugging (not for BIOS/BMC). **Later**: pilot 10 to 20 bugs with a QEMU-only verifier before committing.

### 2.5 EmbedGym-Bench

Sources: https://github.com/functions-lab/EmbedGym (README, tree), https://arxiv.org/abs/2611.21845 (submitted 2026-11-16).

- **Size.** Paper abstract: 598 tasks across 6 MCU-framework pairs (not re-counted from `tasks/`).
- **Verification.** Hidden timed test vectors / hardware-state assertions on emulated MCUs: avr8js (AVR), QEMU (ESP32-S3), Renode (nRF52840), plus peripheral models and an analog circuit simulator. Objective, no LLM judge.
- **Level.** Agent-level (runner `eval/run_agent.py`, grader `eval/grade.py`).
- **Environment.** Docker (buildx), prebuilt ghcr images `embedgym-env-{arduino,espidf,zephyr}`, sim, esp-cloud. Node >= 22.18, Python >= 3.11, an OpenRouter key for runs. A "Demo: coming soon" badge exists. Very new (one month), expect churn.
- **Hardware.** None.
- **Contamination.** Tasks have hidden tests but reference firmware sits in `tasks/<name>/`; new (Nov 2026) so low overlap with training data for now.
- **Licence.** README badge and LICENSE header: AGPL-3.0. Fine for internal evaluation; do not redistribute modified task bundles without legal review.
- **Maintenance.** Last push 2026-11-30.
- **Integration cost.** Medium: the grader is a Dockerised simulator, so a task is "Zephyr env image + firmware workspace + `grade.py` call". Multi-container (sim + env) is the awkward part for single-Dockerfile Harbor tasks.
- **Class and recommendation.** PROXY (MCU firmware, not Linux/BIOS/BMC), but best objective embedded-C-with-simulator candidate. **Integrate now as a pilot** (Zephyr-only subset first).

### 2.6 IoT-SkillsBench

Sources: https://github.com/iot-agent/iot-skillsbench, https://arxiv.org/abs/2603.19583.

- 42 Zephyr tasks on nRF52840 (Arduino Nano 33 BLE Rev2) among three platform pairs (ATmega2560/Arduino, ESP32-S3/ESP-IDF, nRF52840/Zephyr). Each attempt labelled compile failure, behavior failure, behavior correct. Real hardware in the loop, so unusable in a headless Harbor run. Apache-2.0. Last push 2026-07-09. **Skip.**

### 2.7 Closed-loop evaluation of LLM agents for embedded software

Sources: https://arxiv.org/abs/2610.11447, https://github.com/jgcarrasco/closed_loop_evaluation_agents_embedded.

- 5 ESP32 control tasks (tank fill, thermal chamber, pressure interlock, mixing tank, filter tank), hidden evaluator with plant models, four feedback regimes, 420 runs in the paper. Simulator is not named in the abstract; the repo has `sim/` and `docker/`. No licence found. Last push 2026-04-14. Too small to be a benchmark on its own. **Skip**; reuse the "visible self-test vs hidden grader" regime idea.

### 2.8 kBenchSyz / kGym, RGym, DriveBench, CoEvoBench

- **kGym / kBenchSyz.** https://arxiv.org/abs/2407.02680 reports 279 bugs; baseline 0.72% (unassisted) and 5.38% (assisted) pass rates. Code in https://github.com/ARiSE-Lab/kGymSuite (MIT). Superseded by Live-kBench stack, which reuses it. CrashFixer (about 49% with file-level localization assistance, per search summary) is an agent, not a benchmark; I did not open its paper. **Skip**, covered by Live-kBench.
- **RGym.** https://arxiv.org/abs/2511.15757, NeurIPS 2025 workshop paper. 143 syzbot bugs, Docker + QEMU local runs, best 43.36% pass with GPT-5 Thinking (paper's own number). I found no repository. This is the closest to a Harbor-friendly kernel-repair design; watch for a release.
- **DriveBench / AutoDriver.** https://arxiv.org/abs/2511.18924 (v1, 2025-11-24). 235 validated cases from 612 candidates, kernel v5.10 to v6.10; abstract promises public release but gives no URL I could verify. AutoDriver reached 56.4% compilation success on 55 cases, with QEMU boot checks. **Unverified** whether data exists publicly.
- **CoEvoBench.** https://arxiv.org/abs/2611.24269 (2026-11-18). 316 tasks (134 build-breaking, 182 build-compatible), v6.19 to v7.2, scored against developer reference patch; no release link on the abstract page. Reference-patch agreement is a weak oracle for Linux drivers. **Skip.**

### 2.9 OSS-Bench

Source: https://github.com/oss-bench/oss-bench, https://arxiv.org/abs/2505.12331. Generator that rewrites functions in php-src, git, redis and scores by build, project tests and sanitizers. Not embedded, README says beta. Value is the method: the same recipe (mutate real function, build, run project tests, sanitizer) could be applied to EDK II (host-based unit tests exist) or OpenBMC daemons. **Skip** as data; **idea to keep** for building our own BIOS/BMC tasks.

## 3. Domain-level coverage verdict

| Domain | DIRECT candidates | PROXY candidates | Gap |
|---|---|---|---|
| BIOS / UEFI / EDK II | none found | EmbedEval (C firmware idioms, Zephyr), OSS-Bench method | Build own tasks: EDK II host-based unit tests (`HostBasedUnitTestRunner`) or OVMF boot in QEMU as verifier. Not verified in this survey; confirm tooling before planning. |
| BMC / OpenBMC | none found | EmbedEval Yocto cases (regex only) | Build own tasks: bitbake recipe parse (`bitbake -p`) and QEMU `romulus`/OpenBMC image boot. Tooling not verified here. |
| Embedded Linux | Live-kBench (kernel crash repair); DriveBench/CoEvoBench if released | EmbedEval embedded-linux slice (51 dirs, regex), EmbedGym (MCU) | Yocto/Device Tree/Kconfig objective checks do not exist in any benchmark found. Zephyr DT/Kconfig cases in EmbedEval are the nearest. |

## 4. Searches that found nothing

Queries run: "benchmark LLM Yocto BitBake recipe OR OpenBMC OR UEFI EDK II code generation", "LLM benchmark firmware bootloader OR device tree OR Kconfig generation", "benchmark LLM Linux kernel driver generation compile verification QEMU". Results gave only the benchmarks above, OSS-Bench, DevGen (ACL 2026 demo: QEMU device model generation from drivers; a tool, not a benchmark, not inspected), and GPU "KernelBench"-family papers (MultiKernelBench, KernelGenBench), which are GPU compute kernels, not Linux kernel work, so I excluded them. Search tool is US-only and snippet-based, so absence is not proof; a GitHub topic search for "edk2 llm benchmark" would be a cheap follow-up.

## 5. Recommended order

1. **Now.** EmbedEval hidden-test Zephyr subset (cheap, Apache-2.0, already Docker-able) and EmbedGym-Bench Zephyr pilot (objective, emulated, AGPL review needed). Both are PROXY; label results as such.
2. **Later.** Live-kBench pilot with a self-hosted QEMU verifier (DIRECT for kernel debugging); revisit RGym and DriveBench when code appears.
3. **Skip.** RealEmbedBench, EmbedBench, IoT-SkillsBench, closed-loop (5 tasks), CoEvoBench, OSS-Bench data.
4. **Build.** BIOS (EDK II) and BMC (OpenBMC/Yocto) tasks in-house; no external benchmark covers them. Use the EmbedEval case layout (prompt, reference, hidden tests, seeded-bug negatives) as the template, and never rely on regex-only or LLM-judge graders as primary reward.

## 6. Caveats

- EmbedEval's own headline counts are internally inconsistent; I used the git tree. Its leaderboard was produced by the maintainer's pipeline and I did not reproduce it.
- Live-kBench reward needs infrastructure I did not run; the cost estimate is from the README, not an experiment.
- arXiv abstract pages were summarised by a fetch tool; for DriveBench, CoEvoBench and EmbedGym release status, "no link on abstract page" is not proof that no artifact exists.
