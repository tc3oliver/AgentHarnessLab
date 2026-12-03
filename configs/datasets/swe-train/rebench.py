"""Hedge training set: Harbor task directories from SWE-rebench V1 (`nebius/SWE-rebench`, split `test`).

Not part of the package: it needs `pandas` and `pyarrow` to read the parquet files, `tomli_w` to write tasks, `git`, and
the GitHub CLI (`gh`, authenticated) for the licence check. It reuses the helpers of `prepare.py` (the verifier, the
Dockerfile logic, the task layout), so a SWE-rebench task is graded like a SWE-Gym task: offline, in a fresh container,
from the files the agent changed.

    python rebench.py candidates --hf HF_ROOT --cache CACHE --out CANDIDATES.json [--pool 120]
    python rebench.py build      --hf HF_ROOT --cache CACHE --candidates CANDIDATES.json --layouts LAYOUTS.json --out OUT
    python rebench.py inner      --layouts LAYOUTS.json --instance ID --script leak_check.py     # the SWE_TRAIN_INNER line

`candidates` is metadata only (no image is pulled, no task written): it applies the exclusions below, checks every
repository's licence against the GitHub API, and draws the pool of `--pool` tasks, one per repository, repositories in the
order of sha256("20261202:<repository>") and tasks in the order of sha256("20261202:<task id>") (the rule of
`training.selection`). `build` writes the Harbor tasks of the drawn ids.

The images of SWE-rebench are not SWE-Gym's: they are built by Nebius' own harness (conda in `/opt/conda`, the harness and
its environment removed at the end) and hold `/swebench_instance.json`, which carries the reference patch and the test
patch, and `/issue.md`. The Dockerfile here deletes both. Where the repository, the conda root and the environment are
inside each image is NOT assumed: `rebench_probe.py` reads them from **every image of the pool** (the layout is a property of
an image, not of a repository) into a LAYOUTS file, and `build` refuses to write a task whose image has no verified layout.
The layout is stored in the task (`tests/config.json`, key `layout`) and drives its Dockerfile, its `test.sh` and the
`SWE_TRAIN_INNER` line of the leak and vendored-copy checks (`rebench.py inner`).
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SOURCE = "nebius/SWE-rebench"
SEED = 20261202
REVISION = "89cdfbab4ab1bd8f5a658bb212d1b63624f4f881"
"""The Hugging Face commit of nebius/SWE-rebench that every number in docs/DATASETS.md refers to."""
DATA_DIR = "nebius__SWE-rebench"

# Licences accepted: row `license_name` after normalisation, and GitHub's SPDX id, must both be one of these.
PERMISSIVE = {
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Unlicense",
    "CC0-1.0",
    "0BSD",
    "BSD-2-Clause-Patent",
    "PostgreSQL",
    "ZPL-2.1",
}
_PATTERNS: list[tuple[str, str]] = [
    (r"^(mit|mit license|mit license\.?|expat license|mit/x consortium license)$", "MIT"),
    (r"^apache(-| )?(license )?(2\.0|2)?( license)?$|^apache license 2\.0$|^apache-2\.0$", "Apache-2.0"),
    (r"bsd.*2.?clause.*patent", "BSD-2-Clause-Patent"),
    (
        r"^(bsd 2-clause.*|bsd-2-clause|bsd 2-clause license|bsd-2 license|bsd 2-clause license|simplified bsd.*)$",
        "BSD-2-Clause",
    ),
    (
        r"^(bsd 3-clause.*|bsd-3-clause|bsd-3|bsd3 license|bsd-3 clause|bsd license \(3 clause\)|3-clause bsd license|"
        r"modified bsd license|revised bsd license|new bsd license|bsd 3-clause license|bsd|bsd license)$",
        "BSD-3-Clause",
    ),
    (r"^isc( license)?$", "ISC"),
    (r"^the unlicense$|^unlicense$", "Unlicense"),
    (r"^(creative commons zero.*|cc0 1\.0 universal)$", "CC0-1.0"),
    (r"^postgresql license$", "PostgreSQL"),
    (r"^zope public license 2\.1$", "ZPL-2.1"),
]


def normalise_license(name: str | None) -> str | None:
    """SPDX id for a row's `license_name`, or None when it is not one of the permissive licences above.

    Dual-licence strings ("Apache License 2.0 or MIT License") are accepted only if every alternative is permissive.
    BSD 4-clause, MPL, AFL and anything unrecognised are None (excluded, not guessed).
    """
    if not name:
        return None
    text = re.sub(r"[\s-]*dual[\s-]*licen[cs]e", "", name.strip().lower())
    parts = [p.strip() for p in re.split(r"\s+(?:or|and)\s+|/", text) if p.strip()]
    if len(parts) > 1 and all(normalise_license(p) for p in parts):
        return normalise_license(parts[0])
    if "4-clause" in text or "4 clause" in text:
        return None
    for pattern, spdx in _PATTERNS:
        if re.search(pattern, text):
            return spdx
    return None


# SWE-bench Verified (500 tasks of 12 repositories); the whole repositories are excluded, as SWE-Gym's exclusions do.
SWE_BENCH_VERIFIED = (
    "astropy/astropy",
    "django/django",
    "matplotlib/matplotlib",
    "mwaskom/seaborn",
    "pallets/flask",
    "psf/requests",
    "pydata/xarray",
    "pylint-dev/pylint",
    "pytest-dev/pytest",
    "scikit-learn/scikit-learn",
    "sphinx-doc/sphinx",
    "sympy/sympy",
)
# The validation carve-out (docs/DATASETS.md): stratum A and stratum B repositories.
VALIDATION = (
    "dask/dask",
    "datamade/usaddress",
    "gweis/isodate",
    "pyparsing/pyparsing",
    "python-openxml/python-docx",
    "tkrajina/gpxpy",
    "weaveworks/grafanalib",
)


@functools.lru_cache(maxsize=1)
def _prepare() -> Any:
    spec = importlib.util.spec_from_file_location("swe_train_prepare", HERE / "prepare.py")
    if spec is None or spec.loader is None:
        raise SystemExit("prepare.py cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("swe_train_prepare", module)
    spec.loader.exec_module(module)
    return module


def exclusion_groups() -> dict[str, str]:
    """Lower-cased repository -> reason: the shared groups of exclusions.json plus validation and SWE-bench Verified."""
    groups = json.loads((HERE / "exclusions.json").read_text(encoding="utf-8"))["groups"]
    table = {repo.lower(): group for group, repos in groups.items() for repo in repos}
    table.update({repo.lower(): "validation" for repo in VALIDATION})
    table.update({repo.lower(): "swe_bench_verified" for repo in SWE_BENCH_VERIFIED})
    return table


def order(key: str) -> str:
    return hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()


def draw(rows: list[dict[str, Any]], pool: int, per_repo: int = 1) -> list[str]:
    """`per_repo` tasks of each of the first `pool // per_repo` repositories in hash order (training.selection.choose)."""
    by_repo: dict[str, list[str]] = {}
    for row in rows:
        by_repo.setdefault(row["repo"], []).append(row["instance_id"])
    repos = sorted(by_repo, key=order)[: pool // per_repo]
    chosen = []
    for repo in sorted(repos):
        chosen += sorted(by_repo[repo], key=order)[:per_repo]
    return chosen


def is_pytest(row: dict[str, Any]) -> bool:
    config = row.get("install_config") or {}
    return str(config.get("log_parser", "")).startswith("parse_log_pytest") and "pytest" in str(
        config.get("test_cmd", "")
    )


def screen(rows: list[dict[str, Any]], prep: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Rows that pass every exclusion that needs no network, and how many each one removed (in this order)."""
    exclude = exclusion_groups()
    counts: dict[str, int] = {"total": len(rows)}
    kept = list(rows)

    def drop(reason: str, test: Any) -> None:
        nonlocal kept
        gone = {id(r) for r in kept if test(r)}
        counts[f"excluded:{reason}"] = len(gone)
        kept = [r for r in kept if id(r) not in gone]

    drop("no_image", lambda r: not r.get("docker_image"))
    for reason in sorted(set(exclude.values())):
        drop(reason, lambda r, reason=reason: exclude.get(r["repo"].lower()) == reason)
    drop("licence_not_permissive", lambda r: normalise_license(r.get("license_name")) not in PERMISSIVE)
    drop("not_pytest", lambda r: not is_pytest(r))
    drop("no_fail_to_pass", lambda r: len(r["FAIL_TO_PASS"]) == 0)
    drop(
        "test_ids_not_path_name",
        lambda r: not all("::" in i for i in list(r["FAIL_TO_PASS"]) + list(r["PASS_TO_PASS"])),
    )
    drop("needs_build", lambda r: prep.needs_build(r["patch"]))
    drop("protected_paths", lambda r: prep.touches_protected(r["patch"]))
    drop(
        "patched_file_holds_tests",
        lambda r: prep.patches_a_test_file(r["patch"], list(r["FAIL_TO_PASS"]) + list(r["PASS_TO_PASS"])),
    )
    counts["kept"] = len(kept)
    return kept, counts


def draw_verified(
    rows: list[dict[str, Any]], pool: int, lookup: Callable[[str], str | None]
) -> tuple[list[str], dict[str, int]]:
    """The pool (one task per repository, repositories in hash order) with each repository's licence checked on GitHub.

    The row's licence and GitHub's SPDX id must agree (dual licences and "Other" disagree: the repository is skipped, not
    guessed). Repositories are looked up one by one in hash order and the walk stops once `pool` repositories are accepted,
    so only about `pool` GitHub requests are made.
    """
    by_repo: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_repo.setdefault(row["repo"], []).append(row)
    stats = {"repositories_examined": 0, "repositories_rejected_by_github": 0}
    accepted: list[dict[str, Any]] = []
    for repo in sorted(by_repo, key=order):
        if len(accepted) >= pool:
            break
        stats["repositories_examined"] += 1
        spdx = {normalise_license(r["license_name"]) for r in by_repo[repo]}
        if spdx != {lookup(repo)}:
            stats["repositories_rejected_by_github"] += 1
            continue
        accepted.append(by_repo[repo])
    ids = draw([r for group in accepted for r in group], pool)
    return ids, stats


class GitHubError(RuntimeError):
    """`gh api` failed for a reason that says nothing about the repository (network, rate limit, authentication)."""


def github_spdx(repo: str, attempts: int = 3) -> str | None:
    """SPDX id GitHub reports for a repository (`gh api repos/<repo>`), None when GitHub definitely has none.

    Definite answers: a licence id; no licence (`null` or NOASSERTION); HTTP 404 (the repository is gone). Any other failure
    is retried with a pause and then raised as GitHubError, never turned into "no licence".
    """
    import time

    last = ""
    for attempt in range(attempts):
        done = subprocess.run(  # noqa: S603
            ["gh", "api", f"repos/{repo}", "--jq", ".license.spdx_id"],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode == 0:
            value = done.stdout.strip()
            return None if value in {"", "null", "NOASSERTION"} else value
        last = (done.stderr or done.stdout).strip()
        if "HTTP 404" in last:
            return None
        time.sleep(2 * (attempt + 1))
    raise GitHubError(f"{repo}: {last[:200]}")


def github_lookup(
    cache: Path, fetch: Callable[[str], str | None] | None = None
) -> Callable[[str], str | None]:
    """repository -> SPDX id as GitHub reports it (metadata only), cached in `cache`: only definite answers are cached."""
    known: dict[str, str | None] = json.loads(cache.read_text()) if cache.exists() else {}

    def lookup(repo: str) -> str | None:
        if repo not in known:
            known[repo] = (fetch or github_spdx)(repo)  # raises GitHubError: nothing is cached
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(known, indent=1, sort_keys=True) + "\n")
        return known[repo]

    return lookup


# ------------------------------------------------------------
# Tasks
# ------------------------------------------------------------

DOCKERFILE = """FROM {image}

WORKDIR {repo_dir}

# The agent's repository is one commit with the buggy state: no history, tags or other branches, so the fix cannot be read
# from git. SWE-rebench's own harness left `/swebench_instance.json` in the image (the reference patch, the test patch and the
# fail-to-pass list of the task) and `/issue.md`: both are deleted. The conda package cache goes too (it can hold a later
# release of the package under test), and so do installed copies of the files the fix changes. Everything is done at build
# time; trials need no network.
RUN set -eu; \\
    rm -f /swebench_instance.json /issue.md; \\
    tag=$(git describe --tags --abbrev=0 2>/dev/null || true); \\
    find . -name __pycache__ -type d -prune -exec rm -rf {{}} + ; rm -rf .pytest_cache .git; \\
    rm -rf {conda_root}/pkgs /root/.cache/pip /root/.cache/uv /root/.conda/pkgs; \\
{purge}    git init -q -b main; git add -A; \\
    git {identity} commit -q -m "Initial commit"; \\
    if [ -n "$tag" ]; then git tag "$tag"; fi; \\
    mkdir -p /logs{link}
"""

TEST_SH = """#!/bin/bash
# Offline verifier: see /tests/verify.py. Reward goes to /logs/verifier/reward.txt.
mkdir -p /logs/verifier
source {conda_root}/bin/activate
{activate}python /tests/verify.py
"""


def require_layout(layouts: dict[str, Any], iid: str) -> dict[str, Any]:
    """The verified layout of this task's image, or SystemExit: nothing is assumed about an image nobody has looked into."""
    layout = layouts.get(iid)
    if not isinstance(layout, dict) or layout.get("verified") is not True:
        raise SystemExit(f"{iid}: no verified layout (run rebench_probe.py on this image); refusing to build")
    for key in ("repo_dir", "conda_root"):
        if not layout.get(key):
            raise SystemExit(f"{iid}: the layout has no {key}")
    return layout


def inner(layout: dict[str, Any], script: str) -> str:
    """The shell line that runs `script` (leak_check.py or vendored_copy.py) in an image of this layout: SWE_TRAIN_INNER."""
    activate = f"conda activate {layout['env']}; " if layout.get("env") else ""
    return (
        f"source {layout['conda_root']}/bin/activate; {activate}"
        f"SWE_TRAIN_REPO={layout['repo_dir']} python /{script}"
    )


def dockerfile(row: dict[str, Any], layout: dict[str, Any], prep: Any) -> str:
    link = "" if layout["repo_dir"] == "/testbed" else f"; ln -sfn {layout['repo_dir']} /testbed"
    return DOCKERFILE.format(
        image=row["docker_image"],
        repo_dir=layout["repo_dir"],
        conda_root=layout["conda_root"],
        purge=prep.purge(row["patch"]),
        identity=" ".join(prep.GIT_IDENTITY),
        link=link,
    )


def test_sh(layout: dict[str, Any]) -> str:
    activate = f"conda activate {layout['env']}\n" if layout.get("env") else ""
    return TEST_SH.format(conda_root=layout["conda_root"], activate=activate)


def build(
    rows: dict[str, dict[str, Any]],
    ids: list[str],
    out: Path,
    cache: Path,
    revision: str,
    layouts: dict[str, Any],
) -> tuple[list[str], list[str]]:
    prep = _prepare()
    layout_of = {iid: require_layout(layouts, iid) for iid in ids}  # before anything is written
    scratch = cache / "scratch"
    names: list[str] = []
    skipped: list[str] = []
    for iid in ids:
        row = rows[iid]
        layout = layout_of[iid]
        try:
            restore, delete = prep.gym_restore(row, cache, scratch / iid)
        except Exception as exc:
            skipped.append(f"{iid}: {exc}")
            continue
        name = iid.lower()
        f2p, p2p = list(row["FAIL_TO_PASS"]), list(row["PASS_TO_PASS"])
        prep.write_task(
            out,
            name,
            toml=prep.task_toml(
                SOURCE, iid, row["repo"], revision, normalise_license(row["license_name"]), True
            ),
            problem=row["problem_statement"],
            dockerfile=dockerfile(row, layout, prep),
            config={
                "instance_id": iid,
                "FAIL_TO_PASS": f2p,
                "PASS_TO_PASS": p2p,
                "selection": prep.selection(f2p + p2p),
                "pytest_args": prep.GYM_PYTEST,
                "delete": delete,
                "layout": {k: layout[k] for k in ("repo_dir", "conda_root", "env")},
            },
            restore=restore,
            solution_name="solution.diff",
            solution=row["patch"],
            solve=(
                f"#!/bin/bash\nset -euo pipefail\ncd {layout['repo_dir']}\n"
                "git apply --whitespace=nowarn /solution/solution.diff"
                " || patch --fuzz=5 -p1 < /solution/solution.diff\n"
            ),
        )
        (out / name / "tests" / "test.sh").write_text(test_sh(layout), encoding="utf-8")
        names.append(name)
    return names, skipped


def image_size_mb(image: str) -> int | None:
    """Compressed size of a public Docker Hub image from its manifest (anonymous token, metadata only: no layer is pulled), or
    None if the image or its tag does not exist."""
    import urllib.error
    import urllib.request

    repo, _, tag = image.partition(":")
    try:
        url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
        with urllib.request.urlopen(url, timeout=30) as response:
            token = json.load(response)["token"]
        request = urllib.request.Request(
            f"https://registry-1.docker.io/v2/{repo}/manifests/{tag or 'latest'}",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.docker.distribution.manifest.v2+json",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
            manifest = json.load(response)
    except (urllib.error.URLError, KeyError, ValueError):
        return None
    return sum(layer["size"] for layer in manifest.get("layers", [])) // 1_000_000


# ------------------------------------------------------------
# Command line
# ------------------------------------------------------------

COLUMNS = [
    "instance_id", "repo", "base_commit", "patch", "test_patch", "problem_statement", "FAIL_TO_PASS",
    "PASS_TO_PASS", "license_name", "docker_image", "install_config",
]  # fmt: skip


def read_rows(root: Path) -> list[dict[str, Any]]:
    import pandas as pd

    files = sorted((root / "data").glob("test-*.parquet"))
    frame = pd.concat([pd.read_parquet(f, columns=COLUMNS) for f in files], ignore_index=True)
    rows = frame.to_dict("records")
    for row in rows:
        row["FAIL_TO_PASS"] = [str(i) for i in row["FAIL_TO_PASS"]]
        row["PASS_TO_PASS"] = [str(i) for i in row["PASS_TO_PASS"]]
        for key in ("license_name", "docker_image"):  # a missing value reads as NaN
            if not isinstance(row[key], str) or not row[key]:
                row[key] = None
        if not isinstance(row["install_config"], dict):
            row["install_config"] = {}
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("candidates", "build"):
        p = sub.add_parser(name)
        p.add_argument(
            "--hf", type=Path, required=True, help="directory holding nebius__SWE-rebench/data/test-*.parquet"
        )
        p.add_argument("--cache", type=Path, required=True)
    images = sub.add_parser(
        "images", help="check that the images of a candidates file exist and say how big they are"
    )
    images.add_argument("--candidates", type=Path, required=True)
    sub.choices["candidates"].add_argument("--out", type=Path, required=True)
    sub.choices["candidates"].add_argument("--pool", type=int, default=120)
    sub.choices["build"].add_argument("--candidates", type=Path, required=True)
    sub.choices["build"].add_argument("--out", type=Path, required=True)
    sub.choices["build"].add_argument(
        "--layouts", type=Path, required=True, help="rebench_probe.py output: instance id -> verified layout"
    )
    inner_cmd = sub.add_parser("inner", help="print the SWE_TRAIN_INNER line for one image's layout")
    inner_cmd.add_argument("--layouts", type=Path, required=True)
    inner_cmd.add_argument("--instance", required=True)
    inner_cmd.add_argument("--script", choices=["leak_check.py", "vendored_copy.py"], required=True)
    args = parser.parse_args()
    if args.command == "inner":
        print(inner(require_layout(json.loads(args.layouts.read_text()), args.instance), args.script))
        return
    if args.command == "images":
        document = json.loads(args.candidates.read_text())
        for entry in document["pool"]:
            entry["image_compressed_mb"] = image_size_mb(entry["image"])
        args.candidates.write_text(json.dumps(document, indent=1) + "\n")
        sizes = [e["image_compressed_mb"] for e in document["pool"]]
        print(
            f"{sum(s is not None for s in sizes)} of {len(sizes)} images exist, {sum(s or 0 for s in sizes)} MB compressed"
        )
        return
    root = args.hf / DATA_DIR
    revision = REVISION
    rows = read_rows(root)
    if args.command == "candidates":
        kept, counts = screen(rows, _prepare())
        lookup = github_lookup(args.cache / "github-licenses.json")
        ids, stats = draw_verified(kept, args.pool, lookup)
        by_id = {r["instance_id"]: r for r in kept}
        listing = [
            {
                "instance_id": i,
                "repo": by_id[i]["repo"],
                "image": by_id[i]["docker_image"],
                "base_commit": by_id[i]["base_commit"],
                "license_row": by_id[i]["license_name"],
                "license_github": lookup(by_id[i]["repo"]),
            }
            for i in ids
        ]
        document = {
            "source": SOURCE,
            "revision": revision,
            "seed": SEED,
            "counts": {**counts, **stats},
            "pool": listing,
        }
        args.out.write_text(json.dumps(document, indent=1) + "\n")
        print(document["counts"], len(listing), "drawn")
        return
    layouts = json.loads(args.layouts.read_text())
    ids = [c["instance_id"] for c in json.loads(args.candidates.read_text())["pool"]]
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty; use a new --out directory (nothing is overwritten)")
    args.out.mkdir(parents=True, exist_ok=True)
    names, skipped = build({r["instance_id"]: r for r in rows}, ids, args.out, args.cache, revision, layouts)
    print(len(names), "tasks written,", len(skipped), "skipped")
    for line in skipped:
        print("  skipped:", line, file=sys.stderr)


if __name__ == "__main__":
    main()
