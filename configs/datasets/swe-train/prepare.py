"""Build the Harbor task directories for the SWE-Gym and SWE-smith-py training sets.

Not part of the package: it needs `datasets`, `swebench`, `swesmith==0.0.6` and `toml`, which the project does
not depend on (see README.md in this directory). It reads the pinned Hugging Face snapshots and the pinned
harbor-framework/harbor checkout, runs the harbor adapters in-process, drops every task of an excluded
repository, and adds the `repository` metadata that the leakage audit and `agentlab split` need.

    python prepare.py --harbor HARBOR_CHECKOUT --hf HF_ROOT --out OUT [--sample N]

Refuses to run if OUT/swegym or OUT/swesmith-py already holds files; nothing is overwritten.

Output: OUT/swegym/<task>/ and OUT/swesmith-py/<task>/ (Harbor task directories) and OUT/manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd


HERE = Path(__file__).resolve().parent
GYM_DIR = "SWE-Gym__SWE-Gym"
SMITH_DIR = "SWE-bench__SWE-smith-py"
SMITH_ID = re.compile(r"^swesmith/(?P<owner>.+?)__(?P<name>.+)\.[0-9a-f]{8}$")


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


def pick_sample(frame: pd.DataFrame, n: int) -> list[str]:
    """First task of each of the first n repositories, ordered by a hash of the repository name."""
    frame = frame.assign(key=frame["repository"].map(lambda r: hashlib.sha256(r.encode()).hexdigest()))
    frame = frame.assign(task=frame["instance_id"].map(lambda i: hashlib.sha256(i.encode()).hexdigest()))
    first = frame.sort_values(["key", "task"]).drop_duplicates("repository").head(n)
    return sorted(first["instance_id"])


def select(root: Path, exclude: dict[str, str], sample: int | None) -> tuple[list[str], dict[str, int]]:
    frame = read(root, ["instance_id", "repo"])
    frame["repository"] = frame["repo"].map(repository_of)
    dropped = frame[frame["repository"].str.lower().isin(exclude)]
    counts = {
        f"excluded:{reason}": int((dropped["repository"].str.lower().map(exclude) == reason).sum())
        for reason in sorted(set(exclude.values()))
    }
    counts["total"] = len(frame)
    kept = frame.drop(dropped.index)
    counts["kept"] = len(kept)
    ids = pick_sample(kept, sample) if sample else sorted(kept["instance_id"])
    for iid in ids:  # ids become directory names below
        if Path(iid).name != iid or iid in {"", ".", ".."}:
            raise SystemExit(f"refusing instance_id {iid!r}: not a plain directory name")
    return ids, counts


def annotate(task_dir: Path, repository: str, source: str, revision: str, licence: str | None) -> None:
    """Add the fields the loader and the audit read; keep everything else the adapter wrote."""
    import tomli_w

    path = task_dir / "task.toml"
    task: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
    meta = task.setdefault("metadata", {})
    meta["repository"] = repository
    meta["source"] = source
    meta["source_revision"] = revision
    if licence:
        meta["repository_license_at_head"] = licence
    path.write_text(tomli_w.dumps(task), encoding="utf-8")


def licences() -> dict[str, str]:
    table: dict[str, str] = {}
    for line in (HERE / "repo-licenses.tsv").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            repo, spdx = line.split("\t")[:2]
            table[repo.lower()] = spdx
    return table


class _Versions(dict[str, Any]):
    def get(self, version: str, default: Any = None) -> Any:
        return {"test_cmd": "pytest -rA --color=no -p no:pretty"}


class _Specs:
    """swebench has no entry for any SWE-Gym repository, so the adapter would run a bare `pytest`.

    Its verifier reads per-test PASSED lines, which pytest prints only with -rA (and colour codes break its
    line match on dask, hence --color=no, and the pydantic images' pytest-pretty plugin replaces the report,
    hence -p no:pretty); without them FAIL_TO_PASS is never seen and the oracle scores 0
    (observed on moto, dask and pydantic). Entries swebench does have are kept.
    """

    def __init__(self, real: Any) -> None:
        self.real = real

    def get(self, repo: str, default: Any = None) -> Any:
        return self.real.get(repo) or _Versions()


def build_gym(harbor: Path, hf: Path, out: Path, ids: list[str], revision: str) -> list[str]:
    sys.path.insert(0, str(harbor / "adapters" / "swegym"))
    utils = importlib.import_module("utils")
    utils.MAP_REPO_VERSION_TO_SPECS = _Specs(utils.MAP_REPO_VERSION_TO_SPECS)
    adapter = importlib.import_module("adapter")
    converter = adapter.SWEGymToHarbor(out, dataset=str(hf / GYM_DIR))
    repos = {r["instance_id"]: r["repo"] for r in converter.loader.all_records()}
    table = licences()
    done, failures = converter.generate_many(ids, name_fn=str.lower, overwrite=True)
    if failures:
        raise SystemExit(f"swegym conversion failed: {failures[:3]}")
    for iid in ids:
        annotate(out / iid.lower(), repos[iid], "SWE-Gym/SWE-Gym", revision, table.get(repos[iid].lower()))
    return [p.name for p in done]


def fix_solution(task_dir: Path, patch: str) -> None:
    """Write the exact patch into solution/solve.sh.

    The adapter writes `patch.strip()`, which drops a final whitespace-only context line. The patch is then
    corrupt and the oracle fails (7,080 of 50,908 patches; seen on line_profiler).
    """
    path = task_dir / "solution" / "solve.sh"
    text = path.read_text(encoding="utf-8")
    start = text.index("<< '__SOLUTION__'\n") + len("<< '__SOLUTION__'\n")
    end = text.index("\n__SOLUTION__", start)
    body = patch[:-1] if patch.endswith("\n") else patch
    path.write_text(text[:start] + body + text[end:], encoding="utf-8")


def build_smith(harbor: Path, hf: Path, out: Path, ids: list[str], revision: str) -> list[str]:
    from datasets import load_dataset  # imported late: the adapter patches it below

    sys.path.insert(0, str(harbor / "adapters" / "swesmith" / "src"))
    module = importlib.import_module("swesmith_adapter.adapter")
    local = str(hf / SMITH_DIR)

    def local_load(name: str, *args: Any, **kwargs: Any) -> Any:
        if name != "SWE-bench/SWE-smith":
            raise ValueError(f"unexpected dataset {name}")
        return load_dataset(local, *args, **kwargs)

    module.load_dataset = local_load
    adapter = module.SWESmithAdapter(task_dir=out, overwrite=True, task_ids=ids)
    adapter.run()
    table = licences()
    names = []
    for iid in ids:
        repo = repository_of(adapter.task_loader.load(iid).repo)
        # Harbor names containers after the first 32 characters of the task directory and strips only `_-`
        # from them; a prefix ending in `.` gives an invalid Docker image name (1,966 of 46,778 tasks).
        # The Dockerfile and the verifier use `instance_id` from the task files, not the directory name.
        fix_solution(out / iid.lower(), adapter.task_loader.load(iid).patch)
        safe = (out / iid.lower()).rename(out / iid.lower().replace(".", "-"))
        annotate(safe, repo, "SWE-bench/SWE-smith-py", revision, table.get(repo.lower()))
        names.append(safe.name)
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harbor", type=Path, required=True)
    parser.add_argument("--hf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=None, help="only this many tasks, one per repository")
    parser.add_argument("--only", choices=["swegym", "swesmith-py"], default=None)
    args = parser.parse_args()
    revisions = json.loads((HERE / "exclusions.json").read_text(encoding="utf-8"))["revisions"]
    exclude = excluded_repositories()
    manifest: dict[str, Any] = {"revisions": revisions, "sources": {}}
    for name, root, build in (
        ("swegym", GYM_DIR, build_gym),
        ("swesmith-py", SMITH_DIR, build_smith),
    ):
        if args.only not in (None, name):
            continue
        target = args.out / name
        if target.exists() and any(target.iterdir()):
            raise SystemExit(f"{target} is not empty; use a new --out directory (nothing is overwritten)")
        ids, counts = select(args.hf / root, exclude, args.sample)
        names = build(args.harbor, args.hf, args.out / name, ids, revisions[name])
        manifest["sources"][name] = {"counts": counts, "tasks": len(names)}
        print(name, counts, len(names))
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
