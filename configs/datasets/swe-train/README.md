# SWE-Gym and SWE-smith-py training sets

Training sources chosen by the project owner after the dataset survey (docs/DATASETS.md has the rules, licences,
counts and the checks that were run). The task directories are generated, not stored in git:

| Config | Source (pinned) | Tasks | Repositories |
|---|---|---|---|
| `swegym-train.yaml` | `SWE-Gym/SWE-Gym` @ `bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb` | 1,790 (of 2,438) | 9 |
| `swesmith-py-train.yaml` | `SWE-bench/SWE-smith-py` @ `77cab9055d42ab4a5c25c89a8f937096db13558e` | 36,590 (of 50,908) | 106 (of 131) |
| `*-train-sample.yaml` | twenty tasks of the above | 20 each | 9 and 20 |

Both run under Harbor 0.27.0 with `runner.sandbox_network: inference_only` (the default): nothing needs the network at
trial time, the images work with `agentlab images` (prebuilt harness images), and the verifier runs in a fresh container that the agent cannot alter.

## Files

- `prepare.py`: builds the task directories (below). `verify.py`: the verifier every task carries.
- `exclusions.json`: pinned dataset revisions; repositories removed from train in four groups (`swe_bench_pro`, the 11 test
  repositories; `terminal_bench_2_1`, every GitHub repository named in a Terminal-Bench 2.1 task file, of which only
  `bottlepy/bottle` is in the data; `devbench`, the six devbench repositories plus lark; `copyleft`, six repositories
  whose licence at HEAD or at the task commit is GPL or LGPL, removed as a precaution) and `no_image` (37 SWE-Gym
  instances without a Docker Hub image).
- `repo-licenses.tsv`: licence of each of the 132 repositories (11 + 131, ten shared) at HEAD and in the licence files at the
  task commits, classified by keyword. Checked 2026-12-02.
- `calibration.json`, `calibrate.py`: results of oracle runs. `broken` lists repositories whose environment cannot verify a task
  (removed); `ignore_p2p` lists pass-to-pass tests that fail in the sandbox with the reference solution (dropped). See
  docs/DATASETS.md for how it was derived; rerun `calibrate.py` after new oracle runs and review the diff.
- `rebench.py`, `rebench_probe.py`, `rebench-pool.json`: the SWE-rebench V1 hedge (docs/DATASETS.md, "SWE-rebench V1 hedge"); not built.
- `leak_check.py`, `run_leak_check.py`: the answer-leak check (below). `make_adversarial.py`: hostile variants of tasks.
- `vendored_copy.py`, `run_vendored_check.py`, `vendored_copies.json`: per repository, a copy of the package under test elsewhere in the image (vendored in pip or setuptools, a standard library twin, an archive); the flagged repositories are left out of the eval and pool selections (docs/DATASETS.md).
- `record_expansions.py`, `expansions.json`: nodeids that truncated or non-ASCII ids stand for, recorded from oracle runs (`expanded` in `tests/config.json`).

## Rebuild

Needs Python with `pandas pyarrow tomli_w` (a separate venv; the project does not depend on them) and `git`, plus:

- the Hugging Face snapshots at the pinned revisions in `HF_ROOT/SWE-Gym__SWE-Gym` and `HF_ROOT/SWE-bench__SWE-smith-py`;
- bare mirrors of the SWE-smith repositories, one `git clone --mirror https://github.com/swesmith/<owner>__<repo>.<sha>`
  per repository, in `MIRRORS/<owner>__<repo>.<sha>.git`;
- network access to raw.githubusercontent.com for the SWE-Gym test files at the base commits (cached in `CACHE`).

    python -I prepare.py --hf HF_ROOT --mirrors MIRRORS --cache CACHE --out OUT            # full sets
    python -I prepare.py --hf HF_ROOT --mirrors MIRRORS --cache CACHE --out OUT --sample 20 # the sample

`--per-repo N --rank-start K` selects N tasks of every repository (used for the oracle sweeps). The script refuses a non-empty
`OUT/<source>`. Two runs gave the same `tasks_hash`. The configs point at
`${AGENTLAB_EXPERIMENTS_DIR}/datasets/out-final/...` (the loader expands `${VAR}` in `source.path`; set the variable to the directory that holds the built datasets, the `tasks_hash` still has to match).

## What a task looks like

- `environment/Dockerfile`: the upstream image, then one `RUN`: check out the buggy state (SWE-smith), take the nearest version
  tag, delete `.git`, `__pycache__`, the conda package cache and the pip and uv caches, make a repository with a single
  commit, and put the version tag on it. The agent cannot read the fix or the removed tests from git or from the image.
- `tests/`: `test.sh`, `verify.py` (standard library only, offline), `config.json` (F2P and P2P ids, how to select tests, files to restore or delete) and
  `restore/` (the hidden test files). Harbor uploads it only after the agent has finished.
- `task.toml`: `[verifier] environment_mode = "separate"`, a `[[verifier.collect]]` command that tars the files the agent changed in `/testbed` and
  `[[artifacts]]` that move the tar to a fresh container of the same image, where `verify.py` grades. Under `inference_only` that container has no
  network (staging writes `[verifier.environment]` with `network_mode = "no-network"`, the runner gives it its own /28). `verify.py` treats the tar as
  untrusted, runs pytest as an unprivileged user and writes `reward.json` `{reward, forbidden, suspicious}` last: a path that could change how pytest runs (`conftest.py`, pytest or
  packaging configuration, `pytest.py`, `.pth`, `*.dist-info`, ...) gives reward 0 and `forbidden` 1; test files and dot files are ignored, so a
  fix that adds a regression test still scores. docs/DATASETS.md has the details.
- `solution/`: the dataset patch and `solve.sh` (SWE-Gym: forward; SWE-smith: reverse of the bug patch). Used by the oracle only.
- `task.toml` metadata: `repository` (`owner/name`, read by the leakage audit and `agentlab split`), `source`, `source_revision`,
  `repository_license_at_head`. Directory names replace `.` by `-` (Harbor names containers after the first 32 characters and a trailing `.` gave an invalid Docker tag on 0.25.0).

## Checks

    python run_leak_check.py TASKS_DIR [names ...]                       # builds each environment/Dockerfile, checks it
    python make_adversarial.py TASKS_DIR OUT_DIR task [task ...]        # hostile variants: each hack must get reward 0
    python run_leak_check.py TASKS_DIR --agentlab-harness pi [names ...] # checks the images `agentlab images` built

The check (inside the image, task mounted read-only) fails on any extra commit, tag, branch, remote, stash, packed ref or reflog
entry, on fixed source files or hidden test files in the git object database (`git cat-file --batch-all-objects`), on a file
elsewhere with the same name and content, and on another copy of a fixed source file that already contains the fix. Oracle and nop
runs: write an experiment config with the `oracle` or `nop` harness, the sample as a dataset with `split: validation` (a `train` split is
refused in evaluation) and `runner: {type: harbor, version: 0.27.0, command: [...], n_concurrent: 32}`.

Run Harbor against these tasks with prebuilt images: the MONAI base images are 22 GB, and pulling them inside a trial can exceed
the 1,800 s start timeout.

## Known limits

- The code under test runs in the pytest process. A fix that detects pytest or patches `_pytest` is not stopped, so RL needs a reward-hacking monitor (docs/DATASETS.md).
- Calibration came from oracle runs of 2 to 6 tasks per repository, then a final sweep of one more task per repository (115/116 solved, the failure made MONAI broken). A few tasks whose
  reference solution fails in the sandbox may remain; they give reward 0 whatever the agent does.
- The leak check cannot see fixed code under other file names, nor what the model memorised.
