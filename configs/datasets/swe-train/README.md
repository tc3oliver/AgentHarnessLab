# SWE-Gym and SWE-smith-py training sets

Training sources chosen by the project owner after the dataset survey (docs/DATASETS.md has the rules, licences
and counts). The task directories are generated, not stored in git:

| Config | Source (pinned) | Tasks | Repositories |
|---|---|---|---|
| `swegym-train.yaml` | `SWE-Gym/SWE-Gym` @ `bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb` | 2,438 | 11 |
| `swesmith-py-train.yaml` | `SWE-bench/SWE-smith-py` @ `77cab9055d42ab4a5c25c89a8f937096db13558e` | 46,778 (50,908 minus exclusions) | 124 (of 131) |
| `*-train-sample.yaml` | five tasks of five repositories of the above | 5 each | 5 |

Adapters: `harbor-framework/harbor` @ `a24266b4c248cfe73c33f9d30aa939e087e54131` (`adapters/swegym`,
`adapters/swesmith`, Apache-2.0 repository licence; the adapters carry no licence file of their own).

## Files

- `exclusions.json`: pinned dataset revisions and the repositories removed from train, in four groups:
  `swe_bench_pro` (the 11 test repositories), `terminal_bench_2_1` (every GitHub repository named in a
  Terminal-Bench 2.1 task file; only `bottlepy/bottle` occurs in the data), `devbench` (the six devbench
  repositories plus `lark-parser/lark`, which was a devbench candidate) and `copyleft` (six repositories whose licence at HEAD or at the
  task commit is GPL or LGPL; chardet is 0BSD at HEAD but LGPL at its task commit; removed as a precaution, the
  owner can decide to put them back).
- `repo-licenses.tsv`: licence of each of the 132 repositories (11 + 131, ten shared): at HEAD (GitHub API,
  else the licence file) and from the licence files at the task commit (SWE-smith: its commit; SWE-Gym: the
  oldest and newest base commit), classified by keyword. Checked 2026-12-02.
- `prepare.py`: builds the task directories (below).

## Rebuild

Needs Python with `datasets==4.0.0 pandas pyarrow tomli_w toml swebench swesmith==0.0.6` (a separate venv; the
project does not depend on them), the two Hugging Face snapshots at the pinned revisions in a directory
`HF_ROOT/SWE-Gym__SWE-Gym` and `HF_ROOT/SWE-bench__SWE-smith-py`, and a checkout of harbor at the pinned commit.

    python -I prepare.py --harbor HARBOR --hf HF_ROOT --out OUT            # full sets
    python -I prepare.py --harbor HARBOR --hf HF_ROOT --out OUT --sample 5 # the sample

The output was identical on two runs (same `tasks_hash`). The configs point at
`/data3/users/oliver/experiments/agentlab/datasets/out-full/...`; change `source.path` on another machine, the
`tasks_hash` still has to match.

## What the script changes

- Drops tasks of excluded repositories (counts in `OUT/manifest.json`).
- Adds `repository` (`owner/name`), `source`, `source_revision` and `repository_license_at_head` to `[metadata]`
  of every `task.toml`. The adapters write none of the first (SWE-smith writes `swesmith/owner__name.<sha>`), and
  the leakage audit and `agentlab split` read it.
- SWE-Gym: runs tests as `pytest -rA --color=no -p no:pretty` (the adapter ran a bare `pytest`, so its verifier
  never saw FAIL_TO_PASS and the oracle scored 0).
- SWE-smith: replaces `.` with `-` in task directory names (Harbor 0.25.0 builds an invalid Docker tag when the
  32nd character is `.`; 1,966 tasks); writes the exact patch into `solution/solve.sh` (the adapter strips it and
  corrupts 7,080 patches); and points the adapter at the pinned `SWE-smith-py` snapshot instead of the monolithic
  `SWE-bench/SWE-smith` at an unpinned revision.

Oracle 5/5 and nop 0/5 on both samples with Harbor 0.25.0 (results in docs/DATASETS.md).

## Known behaviour of the converted tasks

- **The agent can read the answer from git history** in both sources (details in docs/DATASETS.md). Not fixed here.
- Verifiers and Dockerfiles of both adapters use the network (`apt-get`, `uv`, `git fetch`), so the tasks run only
  with `runner.sandbox_network: open` today. The default `inference_only` needs Harbor 0.27.0 and prebuilt images and
  is untested with these tasks. The oracle and nop checks ran on Harbor 0.25.0.
- The SWE-smith adapter names the image `jyangballin/swesmith.x86_64.*`; the dataset says
  `swebench/swesmith.x86_64.*`. For the one image checked, both resolve to the same digest.
- Run Harbor with `-n 2` or less on the shared host (Docker address pools run out).
