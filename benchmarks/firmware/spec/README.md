# firmware-spec: implement a firmware protocol module from the DMTF spec

Spec-driven tasks (method D): the agent gets a real library with one module reduced to signature-only stubs, the
relevant specification text, and a few of the module's own tests. It must implement the module; the rest of the
module's upstream tests are hidden and decide the reward.

Current task: `ahl-fwspec-libpldm-fru`, `src/dsp/fru.c` of [openbmc/libpldm](https://github.com/openbmc/libpldm)
(pinned commit in `spec.yaml`), DMTF DSP0257 "PLDM for FRU Data" 2.0.0 (2025-05-19), the version the code cites.

| Part | Where |
|---|---|
| Pins (libpldm commit and archive sha256, spec URL and sha256, visible tests, excerpt boundaries) | `spec.yaml` |
| Generator | `tools/make_task.py` (`--fill-hash` prints the archive sha256; needs `pdftotext`) |
| Verifier (copied into the task) | `tools/verify.py` |
| Mutant for the control "validation stripped" | `tools/mutant.py` |
| Generated task (not committed) | `../generated-spec/ahl-fwspec-libpldm-fru/` |

```bash
python benchmarks/firmware/spec/tools/make_task.py --out benchmarks/firmware/generated-spec
```

## What the agent sees and what is hidden

- Visible: libpldm with `fru.c` stubbed (all 16 functions keep their declarations and return `PLDM_ERROR`), 9 of the
  36 tests of `tests/unit/dsp/fru.cpp` (the good-path examples), `docs/dsp0257-excerpt.txt` and an instruction.
- Hidden (in `tests/` only, copied in by the verifier): the other 27 tests of `fru.cpp` (error handling, length
  checks, truncated tables, small output buffers). Test files the agent changes are restored before grading.
- The instruction states libpldm's return-value conventions (NULL arguments, length errors, bounds rules) in our own
  words, because the hidden tests check specific error codes that DSP0257 does not define.
- Reward 1.0 only if every libpldm unit suite builds and passes, including the complete `dsp/fru` suite.

## Specification text and licence

The DSP0257 copyright notice says members and non-members may reproduce DMTF specifications for uses consistent
with promoting interoperability, with correct attribution and the version and release date noted. The excerpt
(section 10, the commands of section 13 up to 13.4, Annex A examples 14.1 and 14.2) carries that attribution and is
generated into the task, not committed. Source: the DMTF URL in `spec.yaml`, checked against a sha256.

## Contamination: high

libpldm and its tests are public and old; a model may reproduce `fru.c` from memory. The task still checks the
result against hidden tests, but a score is an upper bound on the ability to implement from a specification.
Reports must state this. Mitigations are limited to hiding the tests and pinning a recent commit.

## Controls

Validated on Harbor 0.27.0 (oracle, nop) and with `docker run --network none` (the rest). The numbers are in the
pull request that added this benchmark.

| Control | Expected |
|---|---|
| Oracle (upstream `fru.c`) | 1.0 |
| Nop (stubs) | 0.0, the stub builds and `dsp/fru` fails |
| Oracle with only the visible tests | `dsp/fru` passes |
| Stubs with only the visible tests | `dsp/fru` fails |
| Upstream with all validation blocks removed (`tools/mutant.py`) | visible tests pass, graded reward 0.0 |

The last row shows that passing the visible examples (a happy-path implementation) cannot reach 1.0.
