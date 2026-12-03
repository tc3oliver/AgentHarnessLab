"""Build the Harbor task directories for the SWE-Gym and SWE-smith-py training sets.

Not part of the package: it needs `pandas`, `pyarrow` and `tomli_w` (see README.md in this directory) and
`git`. It reads the pinned Hugging Face snapshots, drops every task of an excluded repository and writes
Harbor
tasks whose agent-visible repository is one commit with no history, tags or other branches, and whose verifier
needs no network. Everything the verifier needs beyond that (the test files) lives in the task's `tests/`
directory,
which is uploaded only after the agent has finished.

    python prepare.py --hf HF_ROOT --mirrors MIRRORS --cache CACHE --out OUT [--sample N] [--only SOURCE]

Inputs besides the snapshots: for SWE-smith, bare mirrors of `github.com/swesmith/<owner>__<repo>.<sha>`
(`git clone --mirror`, one directory `<owner>__<repo>.<sha>.git` each) in MIRRORS; for SWE-Gym, the
test files at each base commit, downloaded from raw.githubusercontent.com into CACHE.
Refuses to run if OUT/swegym or OUT/swesmith-py already holds files; nothing is overwritten.

Output: OUT/swegym/<task>/ and OUT/swesmith-py/<task>/ (Harbor task directories) and OUT/manifest.json.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd


HERE = Path(__file__).resolve().parent
GYM_DIR = "SWE-Gym__SWE-Gym"
SMITH_DIR = "SWE-bench__SWE-smith-py"
SMITH_ID = re.compile(r"^swesmith/(?P<owner>.+?)__(?P<name>.+)\.[0-9a-f]{8}$")
SMITH_PYTEST = ["--disable-warnings", "--tb=no", "-o", "cache_dir=/tmp/pytest-cache"]
GYM_PYTEST = ["-p", "no:pretty", "--tb=no", "--disable-warnings", "-o", "cache_dir=/tmp/pytest-cache"]
GIT_IDENTITY = ["-c", "user.name=swe-train", "-c", "user.email=swe-train@invalid"]


def excluded_repositories() -> dict[str, str]:
    """Lower-cased `owner/name` -> reason."""
    groups = json.loads((HERE / "exclusions.json").read_text(encoding="utf-8"))["groups"]
    return {repo.lower(): group for group, repos in groups.items() for repo in repos}


def repository_of(repo: str) -> str:
    """`owner/name` from a SWE-Gym repo or a `swesmith/owner__name.<sha>` image-repo key."""
    match = SMITH_ID.match(repo)
    return f"{match['owner']}/{match['name']}" if match else repo


def read(root: Path, columns: list[str]) -> pd.DataFrame:
    import pandas as pd

    files = sorted((root / "data").glob("*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)


def pick_sample(frame: pd.DataFrame, n: int, per_repo: int | None = None, start: int = 0) -> list[str]:
    """n tasks spread over the repositories: the first task of each repository (ordered by a hash of the
    name), then the second of each, and so on, until n are chosen. With `per_repo`, the tasks of rank
    `start` to `start + per_repo - 1` of every repository instead (n is ignored)."""
    frame = frame.assign(
        key=frame["repository"].map(lambda r: hashlib.sha256(r.encode()).hexdigest()),
        task=frame["instance_id"].map(lambda i: hashlib.sha256(i.encode()).hexdigest()),
    ).sort_values(["key", "task"])
    frame = frame.assign(rank=frame.groupby("repository").cumcount())
    if per_repo:
        return sorted(frame[(frame["rank"] >= start) & (frame["rank"] < start + per_repo)]["instance_id"])
    return sorted(frame.sort_values(["rank", "key"]).head(n)["instance_id"])


def no_image() -> dict[str, list[str]]:
    data = json.loads((HERE / "exclusions.json").read_text(encoding="utf-8"))["no_image"]
    return {k: v for k, v in data.items() if isinstance(v, list)}


COMPILED = (".pyx", ".pxd", ".pxi", ".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh")


def needs_build(patch: str) -> bool:
    """The reference patch changes compiled sources, so the package would have to be rebuilt after it."""
    return any(m["b"].endswith(COMPILED) for m in DIFF_FILE.finditer(patch))


@functools.lru_cache(maxsize=1)
def _verifier() -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location("swe_train_verify", HERE / "verify.py")
    if spec is None or spec.loader is None:
        raise SystemExit("verify.py cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def touches_protected(patch: str) -> bool:
    """The reference patch changes a file the verifier refuses to take from an agent (tests, conftest.py,
    pytest or packaging configuration, ...), so the reference solution itself would be graded forbidden."""
    module = _verifier()
    return any(module.denied(m["b"]) and not module.JUNK.search(m["b"]) for m in DIFF_FILE.finditer(patch))


def patches_a_test_file(patch: str, ids: list[str]) -> bool:
    """The reference patch changes a file that also holds graded tests (doctests in a source file, a README):
    the verifier never takes such a file from the agent, so the reference solution would not be applied."""
    tested = {i.split("::")[0] for i in ids}
    return any(m["b"] in tested for m in DIFF_FILE.finditer(patch))


def calibration() -> dict[str, Any]:
    """Results of the oracle runs (calibrate.py): repositories whose environment cannot verify a task, and
    pass-to-pass tests that fail in the sandbox even with the reference solution."""
    path = HERE / "calibration.json"
    if not path.exists():
        return {"broken": {}, "ignore_p2p": {}}
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def empty_statement(text: object) -> bool:
    """A problem statement that is missing, empty or only whitespace: the agent would get no task, and
    OpenEnv looks tasks up by their instruction text, so such tasks collide."""
    return not isinstance(text, str) or not text.strip()


def select(
    root: Path,
    exclude: dict[str, str],
    sample: int | None,
    source: str = "",
    per_repo: int | None = None,
    start: int = 0,
) -> tuple[list[str], dict[str, int]]:
    frame = read(root, ["instance_id", "repo", "patch", "FAIL_TO_PASS", "PASS_TO_PASS", "problem_statement"])
    frame["repository"] = frame["repo"].map(repository_of)
    lower = frame["repository"].str.lower()
    counts: dict[str, int] = {"total": len(frame)}
    gone = lower.isin(exclude)
    for reason in sorted(set(exclude.values())):
        counts[f"excluded:{reason}"] = int((gone & (lower.map(exclude) == reason)).sum())
    no_img = frame["instance_id"].isin(no_image().get(source, [])) & ~gone
    counts["excluded:no_image"] = int(no_img.sum())
    broken = lower.isin({r.lower() for r in calibration()["broken"].get(source, [])}) & ~gone & ~no_img
    counts["excluded:broken_environment"] = int(broken.sum())
    pr_mirror = frame["instance_id"].str.contains(r"\.pr_\d+$", regex=True) & ~gone & ~no_img & ~broken
    counts["excluded:pr_mirror"] = int(pr_mirror.sum())
    compiled = frame["patch"].map(needs_build) & ~gone & ~no_img & ~broken & ~pr_mirror
    counts["excluded:needs_build"] = int(compiled.sum())
    protected = frame["patch"].map(touches_protected) & ~gone & ~no_img & ~broken & ~pr_mirror & ~compiled
    counts["excluded:protected_paths"] = int(protected.sum())
    so_far = gone | no_img | broken | pr_mirror | compiled | protected
    holds_tests = (
        frame.apply(
            lambda r: patches_a_test_file(r["patch"], list(r["FAIL_TO_PASS"]) + list(r["PASS_TO_PASS"])),
            axis=1,
        )
        & ~so_far
    )
    counts["excluded:patched_file_holds_tests"] = int(holds_tests.sum())
    empty = frame["problem_statement"].map(empty_statement) & ~so_far & ~holds_tests
    counts["excluded:empty_problem_statement"] = int(empty.sum())
    kept = frame[~(so_far | holds_tests | empty)]
    counts["kept"] = len(kept)
    chosen = bool(sample or per_repo)
    ids = pick_sample(kept, sample or 0, per_repo, start) if chosen else sorted(kept["instance_id"])
    for iid in ids:  # ids become directory names below
        if Path(iid).name != iid or iid in {"", ".", ".."}:
            raise SystemExit(f"refusing instance_id {iid!r}: not a plain directory name")
    return ids, counts


def licences() -> dict[str, str]:
    table: dict[str, str] = {}
    for line in (HERE / "repo-licenses.tsv").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            repo, spdx = line.split("\t")[:2]
            table[repo.lower()] = spdx
    return table


# ------------------------------------------------------------
# Files every task needs
# ------------------------------------------------------------

DOCKERFILE = """FROM {image}

WORKDIR /testbed

# The agent's repository is one commit with the buggy state: no history, tags, other branches, reflog or
# stash, so the fix cannot be read from git. The conda package cache goes too: it can hold a later release
# of the package under test, fix included. The nearest version tag is put back on the one commit because
# packages that take their version from git (pandas, versioneer) otherwise report 0+untagged. Everything
# is done at build time; trials need no network. Installed copies of the files the fix changes are deleted too
# (the base conda environment can carry a later release of the package: boltons, for example).
RUN set -eu; \\
{checkout}    tag=$(git describe --tags --abbrev=0 2>/dev/null || true); \\
    find . -name __pycache__ -type d -prune -exec rm -rf {{}} + ; rm -rf .pytest_cache .git; \\
    rm -rf /opt/miniconda3/pkgs /root/.cache/pip /root/.cache/uv /root/.conda/pkgs; \\
{purge}    git init -q -b main; git add -A; \\
    git {identity} commit -q -m "Initial commit"; \\
    if [ -n "$tag" ]; then git tag "$tag"; fi; \\
    mkdir -p /logs
"""


def purge(patch: str) -> str:
    """Shell lines that delete installed copies (and their bytecode) of the Python files a patch changes."""
    names = sorted({m["b"] for m in DIFF_FILE.finditer(patch) if m["b"].endswith(".py")})
    safe = [n for n in names if re.fullmatch(r"[A-Za-z0-9_./-]+", n)]
    # A src layout installs `src/pkg/x.py` as `site-packages/pkg/x.py`: delete under both names.
    safe = sorted({n for rel in safe for n in (rel, rel.removeprefix("src/"))})
    expression = []
    for rel in safe:
        folder, _, name = rel.rpartition("/")
        for root in ("site-packages", "dist-packages"):
            expression.append(f'-path "*/{root}/{rel}"')
            expression.append(
                f'-path "*/{root}/{folder + "/" if folder else ""}__pycache__/{name[:-3]}.*.pyc"'
            )
    if not expression:
        return ""
    joined = " -o ".join(expression)
    roots = "/opt /usr /root /home /var"
    return f"    find {roots} -xdev -type f \\( {joined} \\) -delete 2>/dev/null || true; \\\n"


SMITH_CHECKOUT = "    git fetch -q origin; git checkout -q {instance_id}; \\\n"

TEST_SH = """#!/bin/bash
# Offline verifier: see /tests/verify.py. Reward goes to /logs/verifier/reward.txt.
mkdir -p /logs/verifier
source /opt/miniconda3/bin/activate
conda activate testbed
python /tests/verify.py
"""


COLLECT = (
    "mkdir -p /logs/artifacts; cd /testbed || exit 0; "
    "root=$(git rev-list --max-parents=0 HEAD 2>/dev/null | tail -n 1); "
    '{ git diff --name-only --no-renames -z --diff-filter=AMT "$root" 2>/dev/null; '
    "git ls-files -o --exclude-standard -z 2>/dev/null; } | sort -z -u | "
    "grep -zvE '(^|/)(__pycache__|\\.pytest_cache|\\.hypothesis|\\.mypy_cache|\\.ruff_cache|\\.tox)(/|$)"
    "|\\.py[co]$|\\.egg-info(/|$)|(^|/)\\.coverage[^/]*$' | "
    "tar --null -T - -cf /logs/artifacts/changes.tar 2>/dev/null; "
    'git diff --name-only --no-renames -z --diff-filter=D "$root" 2>/dev/null | tr "\\0" "\\n" '
    "> /logs/artifacts/deleted.txt; true"
)
"""What the agent's container hands to the verifier: the files changed since the first commit, as a tar
file, and the names of deleted ones. The agent controls this output and can only make it smaller or
different, which is a submission like any other: nothing from the agent's container is run by the verifier."""


def task_toml(source: str, iid: str, repository: str, revision: str, licence: str | None, heavy: bool) -> str:
    import tomli_w

    meta: dict[str, Any] = {
        "benchmark": source,
        "instance_id": iid,
        "repository": repository,
        "source": source,
        "source_revision": revision,
        "difficulty": "hard",
        "category": "debugging",
    }
    if licence:
        meta["repository_license_at_head"] = licence
    task = {
        "schema_version": "1.0",
        "task": {"name": f"swe-train/{source.split('/')[-1].lower()}__{iid.lower()}"[:120]},
        "metadata": meta,
        "verifier": {
            "timeout_sec": 3000.0,
            # Graded in a fresh container of the task image (no network under inference_only); the agent's
            # container only hands over the files it changed.
            "environment_mode": "separate",
            "collect": [{"command": COLLECT, "timeout_sec": 600.0}],
        },
        "artifacts": [
            {"source": "/logs/artifacts/changes.tar", "destination": "changes.tar"},
            {"source": "/logs/artifacts/deleted.txt", "destination": "deleted.txt"},
        ],
        "agent": {"timeout_sec": 3000.0},
        "environment": {
            "build_timeout_sec": 1800.0,
            "cpus": 2,
            "memory_mb": 8192 if heavy else 4096,
            "storage_mb": 10240,
        },
    }
    return tomli_w.dumps(task)


def expansions_for(instance_id: str) -> dict[str, list[str]] | None:
    """Nodeids recorded at gold time for ids pytest cannot select exactly (record_expansions.py)."""
    path = HERE / "expansions.json"
    if not path.exists():
        return None
    # recorded under the task directory name: lower case, dots turned into dashes
    data = json.loads(path.read_text(encoding="utf-8")).get(instance_id.lower().replace(".", "-"))
    return data if isinstance(data, dict) else None


def write_task(
    out: Path,
    name: str,
    *,
    toml: str,
    problem: str,
    dockerfile: str,
    config: dict[str, Any],
    restore: dict[str, bytes],
    solution_name: str,
    solution: str,
    solve: str,
) -> None:
    if empty_statement(problem):
        raise SystemExit(f"{name}: the problem statement is empty (select() leaves such tasks out)")
    task = out / name
    for sub in ("environment", "tests", "solution"):
        (task / sub).mkdir(parents=True)
    (task / "task.toml").write_text(toml, encoding="utf-8")
    (task / "instruction.md").write_text(dedent(problem).strip() + "\n", encoding="utf-8")
    (task / "environment" / "Dockerfile").write_text(dockerfile, encoding="utf-8")
    (task / "tests" / "test.sh").write_text(TEST_SH, encoding="utf-8")
    (task / "tests" / "test.sh").chmod(0o755)
    shutil.copyfile(HERE / "verify.py", task / "tests" / "verify.py")
    expanded = expansions_for(config["instance_id"])
    verifier = _verifier()
    ids = config["FAIL_TO_PASS"] + config["PASS_TO_PASS"]
    unrecorded = any(verifier.problematic(i) and i not in (expanded or {}) for i in ids)
    config = dict(
        config,
        restore=sorted(restore),
        **({"expanded": expanded} if expanded else {}),
        **({"unrecorded_ids": True} if unrecorded else {}),
    )
    (task / "tests" / "config.json").write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
    for rel, data in restore.items():
        target = task / "tests" / "restore" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (task / "solution" / solution_name).write_text(solution, encoding="utf-8")
    (task / "solution" / "solve.sh").write_text(solve, encoding="utf-8")
    (task / "solution" / "solve.sh").chmod(0o755)


# ------------------------------------------------------------
# SWE-smith-py
# ------------------------------------------------------------


PYTEST_ID = re.compile(r"^[^\s:.][^\s:]*\.py::")


def selection(ids: list[str]) -> str:
    """`files` if every id is a plain `path.py::name` (pytest gets the files), else the whole suite."""
    return "files" if all(PYTEST_ID.match(i) for i in ids) else "all"


def p2p(ids: Any, repository: str) -> list[str]:
    """Pass-to-pass tests minus those that fail in the sandbox with the reference solution."""
    ignored = set(calibration()["ignore_p2p"].get(repository.lower(), []))
    return [i for i in ids if i not in ignored]


def git(git_dir: Path, *args: str) -> bytes:
    done = subprocess.run(["git", f"--git-dir={git_dir}", *args], capture_output=True, check=False)  # noqa: S603, S607
    if done.returncode:
        raise RuntimeError(
            f"git {' '.join(args)} in {git_dir.name}: {done.stderr.decode(errors='replace')[:300]}"
        )
    return done.stdout


def smith_restore(mirror: Path, iid: str) -> tuple[dict[str, bytes], list[str]]:
    """Test files the F2P-removal commit deleted or changed (restored from its parent), and files it added."""
    ref = f"refs/heads/{iid}"
    subject = git(mirror, "log", "-1", "--format=%s", ref).decode().strip()
    if subject != "Remove F2P Tests":
        raise RuntimeError(f"{iid}: last commit is {subject!r}, not 'Remove F2P Tests'")
    listing = git(mirror, "diff-tree", "--no-commit-id", "--name-status", "-r", "-z", f"{ref}^", ref).split(
        b"\0"
    )
    restore: dict[str, bytes] = {}
    delete: list[str] = []
    for status, path in zip(listing[0::2], listing[1::2], strict=False):
        rel = path.decode()
        if status == b"A":
            delete.append(rel)
        else:
            restore[rel] = git(mirror, "cat-file", "blob", f"{ref}^:{rel}")
    return restore, delete


def build_smith(
    hf: Path, mirrors: Path, out: Path, ids: list[str], revision: str
) -> tuple[list[str], list[str]]:
    frame = read(
        hf / SMITH_DIR,
        ["instance_id", "patch", "FAIL_TO_PASS", "PASS_TO_PASS", "image_name", "repo", "problem_statement"],
    )
    rows = frame.set_index("instance_id")
    table = licences()

    def prepare(iid: str) -> tuple[str, dict[str, bytes], list[str]] | str:
        row = rows.loc[iid]
        mirror = mirrors / f"{row['repo'].split('/')[1]}.git"
        try:
            restore, delete = smith_restore(mirror, iid)
        except RuntimeError as exc:
            return str(exc)
        patched = {m["b"] for m in DIFF_FILE.finditer(row["patch"])}
        if patched & (set(restore) | set(delete)):
            # SWE-smith deletes whole files that hold F2P tests, doctest-bearing source files included; the
            # agent
            # would not see the buggy source at all, and restoring it would overwrite the agent's fix.
            return f"{iid}: the F2P removal commit touches a patched source file"
        return iid, restore, delete

    names: list[str] = []
    skipped: list[str] = []
    with ThreadPoolExecutor(8) as pool:
        for result in pool.map(prepare, ids):
            if isinstance(result, str):
                skipped.append(result)
                continue
            iid, restore, delete = result
            row = rows.loc[iid]
            repository = repository_of(row["repo"])
            # Harbor names containers after the first 32 characters of the task directory and strips only `_-`
            # from them; a prefix ending in `.` gives an invalid Docker image name (1,966 of 46,778 tasks).
            name = iid.lower().replace(".", "-")
            patch = row["patch"]
            write_task(
                out,
                name,
                toml=task_toml(
                    "SWE-bench/SWE-smith-py", iid, repository, revision, table.get(repository.lower()), False
                ),
                problem=row["problem_statement"],
                dockerfile=DOCKERFILE.format(
                    purge=purge(patch),
                    image=row["image_name"],
                    checkout=SMITH_CHECKOUT.format(instance_id=iid),
                    identity=" ".join(GIT_IDENTITY),
                ),
                config={
                    "instance_id": iid,
                    "FAIL_TO_PASS": list(row["FAIL_TO_PASS"]),
                    "PASS_TO_PASS": p2p(row["PASS_TO_PASS"], repository),
                    "selection": selection(list(row["FAIL_TO_PASS"]) + list(row["PASS_TO_PASS"])),
                    "pytest_args": SMITH_PYTEST,
                    "delete": delete,
                },
                restore=restore,
                solution_name="bug_patch.diff",
                solution=patch,
                solve="#!/bin/bash\nset -euo pipefail\ncd /testbed\ngit apply -R /solution/bug_patch.diff\n",
            )
            names.append(name)
    return names, skipped


# ------------------------------------------------------------
# SWE-Gym
# ------------------------------------------------------------

DIFF_FILE = re.compile(r"^diff --git a/(?P<a>.+?) b/(?P<b>.+)$", re.MULTILINE)


def patch_files(patch: str) -> list[tuple[str, str, bool, bool]]:
    """(path after, path before, is_new, is_deleted) for each file a patch touches."""
    result = []
    for part in re.split(r"(?m)^(?=diff --git )", patch):
        match = DIFF_FILE.match(part)
        if match:
            header = part.split("\n@@")[0]
            result.append(
                (match["b"], match["a"], "\nnew file mode" in header, "\ndeleted file mode" in header)
            )
    return result


def fetch_base(repo: str, commit: str, path: str, cache: Path) -> bytes:
    target = cache / repo.replace("/", "__") / commit / path
    if target.exists():
        return target.read_bytes()
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"
    with urllib.request.urlopen(url, timeout=60) as response:
        data: bytes = response.read()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return data


def apply_patch(files: dict[str, bytes], patch: str, work: Path) -> dict[str, bytes]:
    """Apply `patch` to `files` in a scratch directory and return the changed files."""
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for rel, data in files.items():
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_bytes(data)
    (work / "p.diff").write_text(patch, encoding="utf-8")
    done = subprocess.run(
        ["git", "apply", "--unsafe-paths", "--directory=.", "p.diff"],  # noqa: S607
        cwd=work,
        capture_output=True,
        check=False,
    )
    if done.returncode:
        raise RuntimeError(f"test patch does not apply: {done.stderr.decode(errors='replace')[:300]}")
    return {after: (work / after).read_bytes() for after, _, _, deleted in patch_files(patch) if not deleted}


def gym_restore(rec: Any, cache: Path, scratch: Path) -> tuple[dict[str, bytes], list[str]]:
    touched = patch_files(rec["test_patch"])
    base = {
        before: fetch_base(rec["repo"], rec["base_commit"], before, cache)
        for _, before, new, _ in touched
        if not new
    }
    after = apply_patch(base, rec["test_patch"], scratch)
    delete = [before for new_path, before, _, deleted in touched if deleted or new_path != before]
    return after, delete


def build_gym(hf: Path, cache: Path, out: Path, ids: list[str], revision: str) -> tuple[list[str], list[str]]:
    frame = read(
        hf / GYM_DIR,
        [
            "instance_id",
            "repo",
            "base_commit",
            "patch",
            "test_patch",
            "FAIL_TO_PASS",
            "PASS_TO_PASS",
            "problem_statement",
        ],
    )
    rows = frame.set_index("instance_id")
    table = licences()
    scratch_root = cache / "scratch"

    def prepare(iid: str) -> tuple[str, dict[str, bytes], list[str]] | str:
        try:
            restore, delete = gym_restore(rows.loc[iid], cache, scratch_root / iid)
        except (RuntimeError, urllib.error.URLError) as exc:
            return f"{iid}: {exc}"
        shutil.rmtree(scratch_root / iid, ignore_errors=True)
        return iid, restore, delete

    names: list[str] = []
    skipped: list[str] = []
    with ThreadPoolExecutor(16) as pool:
        for result in pool.map(prepare, ids):
            if isinstance(result, str):
                skipped.append(result)
                continue
            iid, restore, delete = result
            row = rows.loc[iid]
            image = "xingyaoww/sweb.eval.x86_64." + iid.replace("__", "_s_").lower()
            name = iid.lower()
            write_task(
                out,
                name,
                toml=task_toml(
                    "SWE-Gym/SWE-Gym", iid, row["repo"], revision, table.get(row["repo"].lower()), True
                ),
                problem=row["problem_statement"],
                dockerfile=DOCKERFILE.format(
                    image=image, checkout="", identity=" ".join(GIT_IDENTITY), purge=purge(row["patch"])
                ),
                config={
                    "instance_id": iid,
                    "FAIL_TO_PASS": list(row["FAIL_TO_PASS"]),
                    "PASS_TO_PASS": p2p(row["PASS_TO_PASS"], row["repo"]),
                    "selection": selection(list(row["FAIL_TO_PASS"]) + list(row["PASS_TO_PASS"])),
                    "pytest_args": GYM_PYTEST,
                    "delete": delete,
                },
                restore=restore,
                solution_name="solution.diff",
                solution=row["patch"],
                solve=(
                    "#!/bin/bash\nset -euo pipefail\ncd /testbed\n"
                    "git apply --whitespace=nowarn /solution/solution.diff"
                    " || patch --fuzz=5 -p1 < /solution/solution.diff\n"
                ),
            )
            names.append(name)
    return names, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", type=Path, required=True)
    parser.add_argument("--mirrors", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--sample", type=int, default=None, help="only this many tasks, spread over repositories"
    )
    parser.add_argument("--per-repo", type=int, default=None, help="this many tasks of every repository")
    parser.add_argument("--rank-start", type=int, default=0, help="with --per-repo: skip this many")
    parser.add_argument("--only", choices=["swegym", "swesmith-py"], default=None)
    args = parser.parse_args()
    revisions = json.loads((HERE / "exclusions.json").read_text(encoding="utf-8"))["revisions"]
    exclude = excluded_repositories()
    manifest: dict[str, Any] = {"revisions": revisions, "sources": {}}
    for name, root in (("swegym", GYM_DIR), ("swesmith-py", SMITH_DIR)):
        if args.only not in (None, name):
            continue
        target = args.out / name
        if target.exists() and any(target.iterdir()):
            raise SystemExit(f"{target} is not empty; use a new --out directory (nothing is overwritten)")
        target.mkdir(parents=True, exist_ok=True)
        ids, counts = select(args.hf / root, exclude, args.sample, name, args.per_repo, args.rank_start)
        if name == "swegym":
            names, skipped = build_gym(args.hf, args.cache, target, ids, revisions[name])
        else:
            names, skipped = build_smith(args.hf, args.mirrors, target, ids, revisions[name])
        manifest["sources"][name] = {"counts": counts, "tasks": len(names), "skipped": skipped}
        print(name, counts, len(names), "skipped", len(skipped))
        for line in skipped[:10]:
            print("  skipped:", line, file=sys.stderr)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
