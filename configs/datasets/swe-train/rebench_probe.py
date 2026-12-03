"""Read the layout of SWE-rebench images and write the LAYOUTS file that `rebench.py build` takes.

    python rebench_probe.py --candidates rebench-pool.json --out LAYOUTS.json [--only ID ...] [--keep]
    python rebench_probe.py --image IMAGE --base-commit SHA --instance ID --out LAYOUTS.json     # one image

This PULLS every image it probes (one at a time, removed again unless `--keep`; about 1.3 GB each for the sample read
when this was written) and runs one short command in it with no network. A layout is a property of an image: the repository
directory, the conda root and the environment that has pytest are read from each of them, and the output maps the instance
id to its layout. A probe FAILS (nothing is written for that image) if:

- no git repository is at the task's base commit, or no conda environment has pytest;
- there is a git repository, or a `.git` of any kind, anywhere else on the file system;
- `/`, `/root` or `/tmp` hold something that is not on the lists of ordinary names below (a stray patch, an issue,
  an instance file): the two files the Dockerfile deletes (`/swebench_instance.json`, `/issue.md`) are reported in
  `leaks_in_image` and are the only exceptions. Review a refused name, then pass it with `--allow NAME`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

PROBE = r"""
find / -xdev \( -path /proc -o -path /sys -o -path /dev \) -prune -o -name .git -print 2>/dev/null | while read -r g; do
  d=$(dirname "$g"); echo "GITDIR $d $(git -C "$d" rev-parse HEAD 2>/dev/null || echo none)"
done
for r in /opt/conda /opt/miniconda3 /root/miniconda3 /usr/local/conda; do [ -x "$r/bin/conda" ] && echo "CONDA $r"; done
for r in /opt/conda /opt/miniconda3; do for e in "$r"/envs/*; do [ -d "$e" ] && echo "ENV $r $(basename "$e") $([ -x "$e/bin/pytest" ] && echo pytest || echo nopytest)"; done; done
for r in /opt/conda /opt/miniconda3; do [ -x "$r/bin/pytest" ] && echo "BASEPYTEST $r"; done
for d in / /root /tmp; do echo "LS $d $(ls -A "$d" 2>/dev/null | tr '\n' ' ')"; done
"""

LEAK_FILES = {"/swebench_instance.json": "swebench_instance.json", "/issue.md": "issue.md"}
ORDINARY = {
    "/": {
        "bin", "boot", "dev", "etc", "home", "lib", "lib32", "lib64", "libx32", "media", "mnt", "opt", "proc", "root",
        "run", "sbin", "srv", "sys", "tmp", "usr", "var", ".dockerenv",
    },
    "/root": {
        ".bashrc", ".profile", ".bash_history", ".cache", ".conda", ".condarc", ".config", ".local", ".npm",
        ".wget-hsts", ".viminfo", ".gitconfig", ".pip", ".cargo", ".rustup",
    },
    "/tmp": set(),  # noqa: S108
}  # fmt: skip


def parse(output: str, base_commit: str, allow: set[str] | None = None) -> dict[str, Any]:
    """The layout from the probe's output. Raises ValueError for every refusal in the module docstring."""
    allow = allow or set()
    gitdirs: list[tuple[str, str]] = []
    conda: list[str] = []
    envs: list[tuple[str, str, bool]] = []
    base_pytest: list[str] = []
    listing: dict[str, list[str]] = {}
    for line in output.splitlines():
        kind, _, rest = line.partition(" ")
        parts = rest.split()
        if kind == "GITDIR" and len(parts) == 2:
            gitdirs.append((parts[0], parts[1]))
        elif kind == "CONDA":
            conda.append(rest)
        elif kind == "ENV" and len(parts) == 3:
            envs.append((parts[0], parts[1], parts[2] == "pytest"))
        elif kind == "BASEPYTEST":
            base_pytest.append(rest)
        elif kind == "LS" and parts:
            listing[parts[0]] = parts[1:]
    at_base = [d for d, head in gitdirs if head == base_commit]
    if not at_base:
        raise ValueError(f"no git repository at {base_commit[:12]} (found {[d for d, _ in gitdirs]})")
    repo = at_base[0]
    elsewhere = [d for d, _ in gitdirs if d != repo]
    if elsewhere:
        raise ValueError(f"a .git outside the repository {repo}: {elsewhere}")
    top = "/" + repo.strip("/").split("/")[0]
    leaks = [path for path, name in LEAK_FILES.items() if name in listing.get("/", [])]
    unexpected = []
    for folder, names in listing.items():
        ok = (
            ORDINARY.get(folder, set()) | allow | {top.lstrip("/")}
            if folder == "/"
            else ORDINARY.get(folder, set()) | allow
        )
        unexpected += [
            f"{folder.rstrip('/')}/{n}"
            for n in names
            if n not in ok and f"{folder.rstrip('/')}/{n}" not in leaks
        ]
    if unexpected:
        raise ValueError(f"unexpected entries (review, then --allow NAME): {sorted(unexpected)}")
    root = conda[0] if conda else "/opt/conda"
    with_pytest = [(r, e) for r, e, ok in envs if ok and r == root]
    env = with_pytest[0][1] if with_pytest else None
    if env is None and root not in base_pytest:
        raise ValueError(f"no environment with pytest under {root} (envs: {envs})")
    return {
        "verified": True,
        "repo_dir": repo,
        "conda_root": root,
        "env": env,
        "leaks_in_image": leaks,
        "listing": {k: sorted(v) for k, v in listing.items()},
    }


def probe_image(image: str, base_commit: str, allow: set[str], keep: bool) -> dict[str, Any]:
    done = subprocess.run(  # noqa: S603
        ["docker", "run", "--rm", "--network", "none", "--entrypoint", "bash", image, "-c", PROBE],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        if done.returncode:
            raise ValueError(f"probe failed: {done.stderr[-400:]}")
        return parse(done.stdout, base_commit, allow)
    finally:
        if not keep:
            subprocess.run(["docker", "rmi", image], capture_output=True, check=False)  # noqa: S603, S607


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--candidates", type=Path, help="rebench-pool.json: probe every image of the pool")
    parser.add_argument("--image")
    parser.add_argument("--base-commit")
    parser.add_argument("--instance")
    parser.add_argument("--only", nargs="*", default=None, help="instance ids (with --candidates)")
    parser.add_argument(
        "--allow", action="append", default=[], help="a name in /, /root or /tmp that is fine"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()
    if args.candidates:
        jobs = [
            (e["instance_id"], e["image"], e["base_commit"])
            for e in json.loads(args.candidates.read_text())["pool"]
        ]
        if args.only is not None:
            jobs = [j for j in jobs if j[0] in set(args.only)]
    elif args.image and args.base_commit and args.instance:
        jobs = [(args.instance, args.image, args.base_commit)]
    else:
        parser.error("give --candidates, or --image, --base-commit and --instance")
    layouts: dict[str, Any] = json.loads(args.out.read_text()) if args.out.exists() else {}
    failures = {}
    for iid, image, base in jobs:
        if layouts.get(iid, {}).get("verified"):
            continue  # done in an earlier run
        try:
            layouts[iid] = probe_image(image, base, set(args.allow), args.keep)
            print("ok", iid, layouts[iid]["repo_dir"], layouts[iid]["env"], flush=True)
        except ValueError as exc:
            failures[iid] = str(exc)
            print("REFUSED", iid, exc, flush=True)
        args.out.write_text(json.dumps(layouts, indent=1) + "\n")
    if failures:
        raise SystemExit(f"{len(failures)} of {len(jobs)} images refused; the others are in {args.out}")


if __name__ == "__main__":
    main()
