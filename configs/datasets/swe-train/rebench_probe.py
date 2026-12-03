"""Read the layout of ONE SWE-rebench image and write the LAYOUT file that `rebench.py build --layout` takes.

    python rebench_probe.py IMAGE BASE_COMMIT --out LAYOUT.json [--keep]

This PULLS the image (about 1.3 GB for the sample read when this was written) and runs one short command in it with no
network. It looks for the directory that is a git repository at BASE_COMMIT, the conda root, the conda environments, and
whether `/swebench_instance.json` (which holds the reference patch) is there. It is the first thing to run when the hedge is
used; nothing else in `rebench.py` knows where the repository is. The image is removed afterwards unless `--keep`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

PROBE = r"""
for d in /testbed /workspace /app /repo /src /code /project /home/* /opt/*; do
  if [ -d "$d/.git" ]; then echo "GITDIR $d $(git -C "$d" rev-parse HEAD 2>/dev/null)"; fi
done
for r in /opt/conda /opt/miniconda3 /root/miniconda3 /usr/local/conda; do [ -x "$r/bin/conda" ] && echo "CONDA $r"; done
for r in /opt/conda /opt/miniconda3; do for e in "$r"/envs/*; do [ -d "$e" ] && echo "ENV $r $(basename "$e") $([ -x "$e/bin/pytest" ] && echo pytest || echo nopytest)"; done; done
[ -e /swebench_instance.json ] && echo "LEAK /swebench_instance.json"
[ -e /issue.md ] && echo "LEAK /issue.md"
for r in /opt/conda /opt/miniconda3; do [ -x "$r/bin/pytest" ] && echo "BASEPYTEST $r"; done
"""


def parse(output: str, base_commit: str) -> dict[str, Any]:
    """The layout from the probe's output; raises ValueError if the repository at BASE_COMMIT cannot be found."""
    repos, conda, envs, leaks, base_pytest = [], [], [], [], []
    for line in output.splitlines():
        kind, _, rest = line.partition(" ")
        parts = rest.split()
        if kind == "GITDIR" and len(parts) == 2:
            repos.append((parts[0], parts[1]))
        elif kind == "CONDA":
            conda.append(rest)
        elif kind == "ENV" and len(parts) == 3:
            envs.append((parts[0], parts[1], parts[2] == "pytest"))
        elif kind == "LEAK":
            leaks.append(rest)
        elif kind == "BASEPYTEST":
            base_pytest.append(rest)
    at_base = [d for d, head in repos if head == base_commit]
    if not at_base:
        raise ValueError(f"no git repository at {base_commit[:12]} (found {[d for d, _ in repos]})")
    root = conda[0] if conda else "/opt/conda"
    with_pytest = [(r, e) for r, e, ok in envs if ok and r == root]
    env = with_pytest[0][1] if with_pytest else None
    if env is None and root not in base_pytest:
        raise ValueError(f"no environment with pytest under {root} (envs: {envs})")
    return {"verified": True, "repo_dir": at_base[0], "conda_root": root, "env": env, "leaks_in_image": leaks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("base_commit")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()
    done = subprocess.run(  # noqa: S603
        ["docker", "run", "--rm", "--network", "none", "--entrypoint", "bash", args.image, "-c", PROBE],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        raise SystemExit(f"probe failed: {done.stderr[-400:]}")
    layout = parse(done.stdout, args.base_commit)
    args.out.write_text(json.dumps(layout, indent=1) + "\n")
    print(layout)
    if not args.keep:
        subprocess.run(["docker", "rmi", args.image], capture_output=True, check=False)  # noqa: S603, S607


if __name__ == "__main__":
    main()
