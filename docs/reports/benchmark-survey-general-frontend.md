# Benchmark survey: general coding, frontend / UI / browser (as of 2026-12-11)

Scope: SWE-bench Live, SWE-bench Multilingual, SWE-bench Multimodal, Webdev-Bench, Terminal-Bench, LiveCodeBench, plus frontend / screenshot-to-code / browser-agent benchmarks. Focus is objective verification and cost of integrating into Harbor's task format (`task.toml` + `instruction.md` + `environment/Dockerfile` + `tests/test.sh` writing a reward).

Method: primary sources only (GitHub API and READMEs, HF dataset cards/metadata, arXiv abstracts, project sites), read 2026-12-11. Anything I could not confirm is marked **unverified**. Numbers are quoted as found; discrepancies between sources are called out, not resolved.

Rule applied: LLM/VLM-as-judge must not be the primary success signal. Benchmarks whose official score is judge-based are marked "judge-primary" and rated accordingly.

## 1. Comparison table

Legend: Level = M (model-level, single-turn generation) / A (agent-level, needs a repo/browser/shell loop). Harbor = state of Harbor support in `harbor-framework/harbor` (adapters dir + `registry.json`, read 2026-12-11).

| Benchmark | Size / domain | Verification | Level | Environment | Special HW | Contamination control / dates | Licence | Maintenance | Harbor status | Recommendation |
|---|---|---|---|---|---|---|---|---|---|---|
| SWE-bench Live (Python) | HF: test 1000, lite 300, verified 500, full 1888; Python OSS issues | F2P/P2P unit tests in per-instance Docker | A | Per-instance Docker (RepoLaunch-built). Image size unverified | None | Monthly refresh (README: +50 verified issues/month to test); lite/verified frozen. Python data "through Aug 2025" as of Sep 2025 note; HF repo last modified 2026-11-03 | MIT (repo + HF) | Active (repo pushed 2026-11-24) | **No adapter, no registry entry** found | Later (moderate cost; SWE-bench adapter is reusable) |
| SWE-bench Live MultiLang | 1,077 instances, 431 repos, 8 langs (C, C++, Go, JS, Rust, Java, TS, C#); each split >100 | Same | A | Per-instance Docker | None | Grown over time (README news 2026-08-21); HF last modified 2026-11-24 | MIT | Active | **None** | Integrate now (best contamination story among SWE-style sets) |
| SWE-bench Live Windows | 66 instances, 48 repos | Same (PowerShell) | A | Windows containers | Windows host | n/a | MIT | Active | None | Skip (Windows containers) |
| SWE-bench Multilingual | 300 tasks, 42 repos, 9 langs (C, C++, Go, Java, JS, TS, PHP, Ruby, Rust) | F2P + P2P tests | A | Base + instance images from SWE-bench; prebuilt | None | Static (2025 snapshot); contamination likely rising | Repo MIT; dataset card licence not stated (unverified) | Maintained via SWE-bench repo (pushed 2026-09-18) | **Adapter + registry `swebench_multilingual` (300 tasks)** | Integrate now (already exists) |
| SWE-bench Multimodal (v2) | 480 test tasks (v1 had 517); JS/TS visual repos (carbon, etc.). HF card text says 612 / 510 test / 102 dev while viewer shows 580 / 480 / 100 | F2P/P2P tests; v2 says test split + tooling open source, flaky tests removed | A (needs vision model; images in issue) | Prebuilt Docker, rebuilt 2026-09-01 | None (browser in image) | Static; created_at 2015-2023 (old, likely seen) | Repo MIT; dataset licence not stated; site "all rights reserved" footer. Treat as unverified | Active (v2 released 2026-09-01) | **No adapter.** Harbor PR #3490 "packages visual assets for SWE-bench Multimodal" and RFC #4031 "images in task instructions" are open | Later (blocked on image-in-instruction support) |
| Webdev-Bench | 40 composite tasks, 188 requirements, 1,125 checklist items (HF viewer: 193 rows); Vite+React seeds; prd/brownfield/replicate | **Model-based verifier drives the running app in a browser, grades 0-3** | A | Seed projects with `start.sh` on port 3000 | None | Paper 2026 (arXiv 2610.23104); no date/version control found | Tasks/seeds MIT; reference design images third-party, research-only | New; no code repo linked | None | Skip as primary. Judge-primary. Maybe reuse the seed projects with our own Playwright tests |
| Terminal-Bench (current: 4.1) | Domain: terminal/CLI tasks across many fields. Full count unverified (main branch `tasks/` has 54 dirs; 2.0 had 89). 4.1 also ships a CPU-only subset of 63 tasks | Per-task test script writes reward in container | A | Per-task Docker, Harbor-native | Some tasks need GPU (inferred from separate CPU-only dataset; exact tasks unverified) | Continuous benchmark with tagged releases (3.0.0 2026-07-23, 4.0.0 2026-08-26, 4.1.0 2026-11-03); reward-hacking hardening | Apache-2.0 | Very active (pushed 2026-12-09) | **Native** (`harbor run -d terminal-bench/terminal-bench@4.1.0`); registry.json also lists terminal-bench 2.0 (89), terminal-bench-pro (200) | Integrate now (already runs on Harbor) |
| LiveCodeBench | Latest release_v6: 1,055 problems (May 2023 - Apr 2025), LeetCode/AtCoder/Codeforces, Python. Also execution and test-output-prediction tracks | Hidden tests per problem (functional + stdin) | M | Python sandbox in runner. Trivial | None | Time-windowed by problem release date; filter by `--start_date`. Last release v6 (Apr 2025) | Code MIT; dataset HF tag "cc" without variant (unverified) | **Stale**: repo last push 2025-07-16, no release after v6 | **Adapter + registry `livecodebench` 6.0 (100 tasks)**. README text says "May 2023 - Mar 2024" which is the v1 window (stale doc) | Integrate now for model-level, with date filter; note window ends Apr 2025 so 2026 models are likely contaminated |
| Design2Code | 484 real webpages (+80 Design2Code-Hard), screenshot to HTML | **Automatic similarity metrics** (block-match, text, position, colour, CLIP) plus human eval. No functional tests | M (single-turn, multimodal) | Playwright for screenshots | None | Static 2024; HF last modified 2024-03 | Repo MIT; dataset ODC-By | Repo last push 2024-11 (stale) | None | Skip as primary (similarity metrics, not pass/fail; saturating) |
| WebGen-Bench | 101 test instructions, 647 UI test cases; train 6.7k. 21 app types | Official: **WebVoyager VLM agent** operates the app and grades test cases (judge-primary) | A | Node + Selenium + Chromium | VLM endpoint needed | Paper 2025-05; HF 2025-09 | HF MIT; GitHub repo licence not declared | Repo pushed 2026-07 | **Adapter + `webgen_bench` (101 tasks)**; not in registry.json; oracle solutions incomplete; parity run only | Later, only if we replace the VLM verifier with deterministic Playwright checks (otherwise judge-primary) |
| Web-Bench (ByteDance) | 50 projects x 20 sequentially dependent tasks = 1,000 tasks; web standards + frameworks (React, Vue, Svelte, Angular, Next, Tailwind, Three.js, etc.) | Per-task e2e tests (repo projects carry `playwright.config.js`, `test/`) | A (agent-style; paper's best was 25.1% pass@1 with their agent) | Docker image `maoyiweiebay777/web-bench` plus docker-compose | None | May 2025 release, no refresh found | Repo Apache-2.0; HF dataset CC-BY-4.0 | Last push 2026-04-30 | None | Integrate now (best fit: deterministic Playwright, 1,000 tasks) |
| FrontendBench | 148 prompt+test pairs, 5 levels, categories incl. games, web UI, charts | Puppeteer + Jest in sandbox; LLM only used to build data; 90.54% agreement with human experts | M | Node + Puppeteer | None | arXiv 2506.13832 (2025). **Data release: "will be released soon", no URL or licence found** | unverified | unverified | None | Skip until data is public |
| WebApp1K | 1,000 React problems, test-driven | Jest/RTL tests | M | Node | None | 2024 | unverified | unverified | None | Skip (old, likely saturated) |
| DesignBench | 900 webpage samples, React/Vue/Angular/vanilla; generation, edit, repair | Mixed (screenshot similarity + code metrics, **not fully verified**) | M | Browser | None | 2025 | Repo licence not found | Repo pushed 2026-07 | None | Skip / watch |
| ArtifactsBench (Tencent) | Visual artifact generation | MLLM-judge with screenshots (reported; **unverified** in this pass) | M | n/a | n/a | 2025 | "Other" | Last push 2025-12 | None | Skip (judge-primary) |
| VISTA | 18 apps, 126 web pages, 576 Android screens, 8,487 annotated components; design-to-full-stack-app | Executable evaluator locates components and probes interactions | A | Web + Android | Android emulator for mobile half | arXiv 2605.26144 (2026) | Repo exists (kaboider/VISTA_Bench), licence unverified | New | None | Watch (promising, early) |
| WebUIProof | 219 tasks (149 general + 70 3D sim) | Executable interaction tests run by a UI-agent harness (VLM-driven plan-act-observe, Playwright) | A | Headless browser | None | arXiv 2610.02617 (2026); no code URL found | unverified | unverified | None | Skip (agent/VLM in the verification loop, no release) |
| CATTest (CATJudge) | 102 AI-generated web apps with annotated bugs | Bug-finding by VLM agents (it benchmarks the tester, not the generator) | A | Browser | VLM | arXiv 2609.00081 | repo github.com/SleepyWithoutCoffee/CATJudge | New | None | Skip (different task) |
| WebArena-Verified | 812 tasks (Hard subset 258); self-hosted sites (shopping, GitLab, Reddit, CMS, maps) | **Deterministic evaluators** on agent response + network trace; LLM-judge removed; offline trace replay | A (browser agent) | Docker images; optimized images "up to 92% smaller" per README (absolute size unverified) | None | Verified release Dec 2025; original WebArena Apache-2.0 | Apache-2.0 | Last push 2026-03 | None | Later (best objective browser-agent set; needs multi-container sites) |
| WebArena (original) / VisualWebArena | 812 / 910 tasks | Mixed (some LLM-fuzzy matching in original) | A | Heavy multi-site Docker/AMI | None | 2023-24 | Apache-2.0 / MIT | VWA last push 2024-11 | None | Skip (use Verified) |
| BrowserGym / AgentLab | Framework + wrappers for WebArena, WorkArena, MiniWoB | n/a | A | Python/Playwright | None | n/a | NOASSERTION per GitHub API | Active (pushed 2026-11) | None | Reference only |
| OSWorld | Desktop computer-use tasks | Execution-based checkers | A | VM images | VM / KVM | n/a | unverified | n/a | **Adapter `osworld` exists** | Out of scope (not web/UI-code) |

## 2. Model-level vs agent-level

Model-level (single prompt in, code out, score by hidden tests or similarity):
- LiveCodeBench (code generation, execution prediction, test-output prediction).
- Design2Code (screenshot to HTML, similarity metrics).
- FrontendBench, WebApp1K, DesignBench, ArtifactsBench (single-turn generation of a page; verification differs).

Agent-level (needs a repo, shell, or browser and multiple steps):
- All SWE-bench variants (Live, Multilingual, Multimodal), Terminal-Bench, Web-Bench (sequential 20-task projects), WebGen-Bench, Webdev-Bench, VISTA, WebArena family.

Note: Harbor's LiveCodeBench adapter turns the model-level benchmark into an agent task (agent writes a solution file, may run public tests via `check_solution.py`, final hidden-test run). That is a different protocol from the official single-turn pass@1, so scores are not directly comparable to published LiveCodeBench numbers (the adapter README's parity claims should be checked before relying on them).

## 3. Open-source harnesses for model-level runs

| Harness | Licence | OpenAI-compatible endpoint | Maintenance (GitHub API / releases, read 2026-12-11) | Relevant coverage |
|---|---|---|---|---|
| lm-evaluation-harness (EleutherAI) | MIT | Yes: `models/openai_completions.py` (local-completions / local-chat-completions style), plus vLLM/SGLang/LiteLLM backends | Very active: pushed 2026-12-09, latest release v0.4.13 (2026-08-31) | `humaneval`, `mbpp`, `code_x_glue` tasks. **No LiveCodeBench task found** in `lm_eval/tasks` |
| inspect_ai (UK AISI) | MIT | Yes (provider system incl. OpenAI-compatible endpoints; confirm exact provider string per docs) | Very active: pushed 2026-12-11, latest 0.3.297 (2026-12-09) | Framework with sandboxing. `inspect_evals` (MIT, pushed 2026-12-09) includes `livecodebench_pro` (C++, LightCPVerifier sandbox), `swe_bench`, `mind2web`, `osworld`, `browse_comp`, `humaneval`, `mbpp`, `bigcodebench`, `ds1000`, `gaia`. **No plain LiveCodeBench** |
| LiveCodeBench official runner (`lcb_runner`) | MIT | Yes for OpenAI (`oai_runner.py` uses the OpenAI client); custom base URL not confirmed in what I read, vLLM runner present | **Stale**: last push 2025-07-16 | The only official runner for the time-windowed LiveCodeBench; supports date window flags |
| evalplus | Apache-2.0 | Yes: README documents `--backend openai` and `--base-url` for compatible servers | Low activity: last push 2025-10-02, last release v0.3.1 (2024-10-20) | HumanEval+, MBPP+, EvalPerf. Saturated benchmarks |
| bigcode-evaluation-harness | Apache-2.0 | Primarily HF `transformers` generation; OpenAI-compatible support not confirmed (unverified) | **Stale**: last push 2025-07-22 | Many older code tasks (HumanEval, MBPP, DS-1000, ...) |
| opencompass | Apache-2.0 | Yes (API models) per project design; not re-verified here | Very active (pushed 2026-12-11) | Large suite incl. code sets (not checked in detail) |
| simple-evals (OpenAI) | MIT | OpenAI-style | Pushed 2026-04-22; reference implementations, low activity | Small set |

Recommendation for reuse: do not rebuild generation/scoring plumbing. For model-level code: inspect_ai (+ inspect_evals) is the most maintained general harness with sandboxing; lm-evaluation-harness for static-completion tasks. For LiveCodeBench specifically, the official runner is stale but small; either use it pinned to a commit with the date filter, or use Harbor's existing adapter (agent-style protocol).

## 4. Harbor facts

- Harbor: `harbor-framework/harbor`, Apache-2.0, ~7.9k stars, pushed 2026-12-11, latest release v0.28.0 (2026-12-04). README calls it "the official harness for Terminal-Bench-2.0"; Terminal-Bench repo (Apache-2.0, `harbor-framework/terminal-bench`) now publishes tagged datasets on Harbor Hub and is run via `harbor run -d terminal-bench/terminal-bench@<version>`.
- Task format seen in adapters: `task.toml`, `instruction.md`, `environment/Dockerfile`, `solution/solve.sh`, `tests/test.sh` (+ helpers).
- Adapters present (relevant): `swebench` (Verified, 500), `swebench_multilingual` (300), `swebenchpro` (731), `swesmith`, `swtbench`, `multi-swe-bench`, `livecodebench`, `webgen_bench`, `bigcodebench_hard`, `evoeval`, `humanevalfix`, `ds1000`, `featbench`/`featurebench`, `osworld`, `aider_polyglot`, `deveval`, `autocodebench`.
- `registry.json` entries (relevant): `swebench-verified` 500, `swebench_multilingual` 300, `swebenchpro` 731, `livecodebench` 6.0 (100 tasks only, a sample), `terminal-bench` 2.0 (89), `terminal-bench-pro` 200, `deveval` 63, `bigcodebench-hard-complete` 145. `webgen_bench` has an adapter but no registry entry.
- **Not found** in Harbor adapters or registry: SWE-bench Live (any split), SWE-bench Multimodal, Webdev-Bench, Web-Bench, Design2Code, FrontendBench, WebArena/VisualWebArena/Mind2Web. I searched PRs for "swe-bench-live" and "design2code/web-bench/frontend/webarena" and found no adapter PR (open PRs #3490 and #4031 only concern multimodal assets/images). Absence from the repo is not proof nobody has an unmerged fork.
- Vision gap: Harbor RFC #4031 (open) proposes images inside `instruction.md`; until merged, screenshot-in-prompt tasks (Multimodal, Design2Code-style) cannot be expressed cleanly.

## 5. Integration cost notes (Harbor)

| Benchmark | Work needed | Estimate |
|---|---|---|
| SWE-bench Live MultiLang / Python | Copy `swebench_multilingual` adapter pattern. Use per-instance images from the dataset, F2P/P2P from the record, same `test.sh` reward. Must keep agent from reading `test_patch`/F2P (SWE-bench-Live rule). Prefer instances created after model cutoff | Low-medium (days) |
| SWE-bench Multimodal | Adapter easy (same as SWE-bench); images in instruction blocked on RFC #4031 or require agent-side file access to assets | Medium, blocked |
| Web-Bench | One Harbor task per project (20 tasks sequential) or per task with prior tasks pre-applied. Dockerfile from repo's Node/Rush toolchain plus Playwright browsers; `test.sh` runs the project's Playwright tests and maps to reward. Browser binaries make images large (size unverified) | Medium |
| WebGen-Bench | Adapter exists. Replace VLM WebVoyager verifier with deterministic Playwright scripts per `ui_instruct` (647 cases) to satisfy the no-judge rule; this is real authoring work | High |
| Webdev-Bench | Seeds + checklist exist, verifier is model-based. Would need hand-written Playwright assertions | High, skip |
| WebArena-Verified | Multi-container site environment per task; Harbor tasks are one-container oriented | High |
| LiveCodeBench | Done in Harbor (sample of 100 registered; adapter can generate all versions). Add date filter for contamination | Low |
| Terminal-Bench | Done | None |

## 6. Recommendations

Integrate now:
1. Terminal-Bench 4.1 (native Harbor; includes CPU-only 63-task subset for our GPU-free sandbox runs).
2. SWE-bench Multilingual (adapter and registry exist).
3. SWE-bench-Live MultiLang (new adapter; monthly-growing, MIT, per-language splits; main contamination hedge).
4. Web-Bench (Playwright e2e, 1,000 tasks, Apache-2.0 repo, CC-BY-4.0 data; main frontend signal with objective checks).
5. LiveCodeBench via existing adapter or official runner (model-level), restricted by release date; treat as contamination-prone for models trained after Apr 2025.

Later:
- SWE-bench-Live Python (after MultiLang adapter works), SWE-bench Multimodal (after Harbor image-in-instruction lands), WebArena-Verified (deterministic, but multi-container), WebGen-Bench (only with a Playwright verifier replacing WebVoyager), VISTA (watch).

Skip:
- Webdev-Bench, ArtifactsBench, WebUIProof, CATTest (judge-primary or VLM in the loop), Design2Code (similarity metrics only, 2024), FrontendBench (data not released), WebApp1K (old), Windows split of SWE-bench-Live.

## 7. Caveats and unverified items

- Docker image sizes for SWE-bench Live, SWE-bench Multilingual/Multimodal, Web-Bench, WebArena-Verified: not measured. Only WebArena-Verified's relative claim ("up to 92% smaller") was seen.
- Dataset licences unverified: SWE-bench Multilingual and Multimodal cards (no tag), LiveCodeBench (tag "cc"), WebGen-Bench GitHub repo (no licence file detected by GitHub API), FrontendBench, VISTA, WebUIProof.
- SWE-bench Multimodal size conflict: HF card text 612 (510 test), HF viewer 580 (480 test), swebench.com v2 480 tasks (v1 517). Use the 480 v2 figure for local evaluation.
- Terminal-Bench 4.x total task count not confirmed (the hub page timed out). A news summary from tbench.ai (fetched via a summarizing tool) and GitHub release notes agree on versions 3.0 (Jul 2026), 4.0 (Aug 2026), 4.1 (Nov 2026).
- Harbor's LiveCodeBench adapter README states the dataset window as "May 2023 - Mar 2024" for the latest version, contradicting the LiveCodeBench README (v6: May 2023 - Apr 2025, 1,055 problems). Treat the adapter README as stale; check the generated tasks.
- Several arXiv papers from 2026 (VISTA, WebUIProof, CATTest, others in search results such as AnimWeb-Bench, UI2App, Cookie-Bench, PlayCoder) were seen only as abstracts or snippets; I did not inspect their repos or data.
- Web-Bench and FrontendBench verification details come from the repo layout (`playwright.config.js`) and paper HTML respectively; the Web-Bench arXiv abstract itself does not state the test framework.

## 8. Sources

- SWE-bench Live: https://github.com/microsoft/SWE-bench-Live ; https://huggingface.co/datasets/SWE-bench-Live/SWE-bench-Live ; https://huggingface.co/datasets/SWE-bench-Live/MultiLang ; https://huggingface.co/datasets/SWE-bench-Live/Windows
- SWE-bench (Multilingual, Multimodal, sb-cli): https://github.com/SWE-bench/SWE-bench ; https://www.swebench.com/multilingual.html ; https://www.swebench.com/multimodal.html ; https://huggingface.co/datasets/SWE-bench/SWE-bench_Multimodal
- Webdev-Bench: https://huggingface.co/datasets/Roy-DOU/Webdev-Bench ; https://arxiv.org/abs/2610.23104
- Harbor: https://github.com/harbor-framework/harbor (adapters/, registry.json, PR #4031, PR #3490)
- Terminal-Bench: https://github.com/harbor-framework/terminal-bench (releases v3.0.0, v4.0.0, v4.1.0) ; https://github.com/harbor-framework/terminal-bench-2-1 ; https://www.tbench.ai/news
- LiveCodeBench: https://github.com/LiveCodeBench/LiveCodeBench ; https://huggingface.co/datasets/livecodebench/code_generation_lite ; https://arxiv.org/abs/2403.07974
- Design2Code: https://github.com/NoviScl/Design2Code ; https://huggingface.co/datasets/SALT-NLP/Design2Code-hf ; https://arxiv.org/abs/2403.03163
- WebGen-Bench: https://github.com/mnluzimu/WebGen-Bench ; https://huggingface.co/datasets/luzimu/WebGen-Bench ; https://arxiv.org/abs/2505.03733
- Web-Bench: https://github.com/bytedance/web-bench ; https://huggingface.co/datasets/bytedance-research/Web-Bench ; https://arxiv.org/abs/2505.07473
- FrontendBench: https://arxiv.org/abs/2506.13832 ; DesignBench: https://arxiv.org/abs/2506.06251 ; WebApp1K: https://arxiv.org/abs/2408.00019 ; ArtifactsBench: https://github.com/Tencent-Hunyuan/ArtifactsBenchmark
- VISTA: https://arxiv.org/abs/2605.26144 ; WebUIProof: https://arxiv.org/abs/2610.02617 ; CATTest: https://arxiv.org/abs/2609.00081
- WebArena: https://github.com/web-arena-x/webarena ; https://github.com/ServiceNow/webarena-verified ; https://github.com/web-arena-x/visualwebarena ; https://github.com/ServiceNow/BrowserGym
- Harnesses: https://github.com/EleutherAI/lm-evaluation-harness ; https://github.com/UKGovernmentBEIS/inspect_ai ; https://github.com/UKGovernmentBEIS/inspect_evals ; https://github.com/evalplus/evalplus ; https://github.com/bigcode-project/bigcode-evaluation-harness ; https://github.com/open-compass/opencompass ; https://github.com/openai/simple-evals
