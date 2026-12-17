# firmware-spec: implement a firmware protocol module from the DMTF spec

Spec-driven tasks (method D): the agent gets a real library with one module reduced to signature-only stubs, the
relevant specification text, and a few of the module's own tests. It must implement the module; the rest of the
module's upstream tests are hidden and decide the reward.

Current task: `ahl-fwspec-libpldm-fru`, `src/dsp/fru.c` of [openbmc/libpldm](https://github.com/openbmc/libpldm)
(pinned commit in `tasks/libpldm-fru/task.yaml`), DMTF DSP0257 "PLDM for FRU Data" 2.0.0 (2025-05-19), the version the code cites.

| Part | Where |
|---|---|
| Pins (libpldm commit and archive sha256, spec URL and sha256, visible tests, excerpt boundaries) | `tasks/libpldm-fru/task.yaml` |
| Generator | `tools/make_task.py` (`--fill-hash` prints the tree and excerpt sha256) |
| Verifier (copied into the task) | `tools/verify.py` |
| Mutant for the control "validation stripped" | `tools/mutant.py` |
| Generated task (not committed) | `../generated-spec/ahl-fwspec-libpldm-fru/` |

```bash
uv run agentlab benchmark prepare --suite bmc   # clones libpldm into the cache, generates the task, checks the pinned hash
```

`prepare` needs `docker` (the generator builds and runs the pinned pdftotext image) and network access to the DMTF
site and GitHub; it reads libpldm
from the clone that `prepare` provides.

## What the agent sees and what is hidden

- Visible: libpldm with `fru.c` stubbed (all 16 functions keep their declarations and return `PLDM_ERROR`), 9 of the
  35 graded tests of `tests/unit/dsp/fru.cpp` (the good-path examples), `docs/dsp0257-excerpt.txt` and an instruction.
- Hidden (in `tests/` only, copied in by the verifier): the other 26 graded tests of `fru.cpp` (error handling, length
  checks, truncated tables, small output buffers). Test files the agent changes are restored before grading.
- The instruction states libpldm's return-value conventions (NULL arguments, length errors, bounds rules) in our own
  words, because the hidden tests check specific error codes that DSP0257 does not define.
- Reward 1.0 only if every libpldm unit suite builds and passes, including the complete `dsp/fru` suite.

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
Reports must state this. Mitigations are limited to hiding the tests and pinning a recent commit.

## Controls

Run from a clean committed tree on Harbor 0.27.0 (oracle, nop) and with `docker run --network none` (the rest,
oracle three times for stability). The numbers are in the pull request that added this benchmark.

| Control | Expected |
|---|---|
| Oracle (upstream `fru.c`) | 1.0 |
| Nop (stubs) | 0.0, the stub builds and `dsp/fru` fails |
| Oracle with only the visible tests | `dsp/fru` passes |
| Stubs with only the visible tests | `dsp/fru` fails |
| Upstream with all validation blocks removed (`tools/mutant.py`) | visible tests pass, graded reward 0.0 |

The last row shows that passing the visible examples (a happy-path implementation) cannot reach 1.0.
