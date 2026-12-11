# ruff: noqa: E501
"""Build a Harbor task directory for one EDK II host-based unit test task.

    python make_edk2_task.py TASK_DIR --clone PATH_TO_EDK2_CLONE --out OUT_DIR [--fill-hash]

Same contract as make_task.py (task.yaml, problem.md, p2p.txt; upstream source is downloaded by the image
and checked against a sha256) with an EDK II toolchain: BaseTools, the git submodules the host tests need
(pinned by commit from the base commit's gitlinks) and `tests/verify_edk2.py`, which builds the host test
DSCs with ASan and runs every GoogleTest case in its own process.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from make_task import TASK_TOML, UBUNTU, archive_sha256, write_base_tests

HERE = Path(__file__).resolve().parent
DEFAULT_SUBMODULES = [
    "UnitTestFrameworkPkg/Library/GoogleTestLib/googletest",
    "UnitTestFrameworkPkg/Library/CmockaLib/cmocka",
    "UnitTestFrameworkPkg/Library/SubhookLib/subhook",
    "BaseTools/Source/C/BrotliCompress/brotli",
    "MdeModulePkg/Library/BrotliCustomDecompressLib/brotli",
    "MdePkg/Library/MipiSysTLib/mipisyst",
]

DOCKERFILE = """\
FROM {ubuntu}
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \\
      build-essential gcc g++ make nasm acpica-tools uuid-dev python3 git ca-certificates \\
    && rm -rf /var/lib/apt/lists/*
COPY fetch_source.py /tmp/build/fetch_source.py
RUN python3 /tmp/build/fetch_source.py {repo} {base} {sha256} /app && rm -rf /tmp/build
RUN set -e; sub() {{ mkdir -p "/app/$1" && git -C "/app/$1" init -q && git -C "/app/$1" fetch -q --depth 1 "$2" "$3" \\
      && git -C "/app/$1" checkout -q FETCH_HEAD && rm -rf "/app/$1/.git"; }}; \\
{subs}
WORKDIR /app
RUN git init -q && git add -A \\
 && git -c user.name=fwbench -c user.email=fwbench@example.invalid commit -qm "Initial import" \\
 && git config --global --add safe.directory /app
"""


def split_patches(clone: Path, base: str, gold: str, test_re: list[str]) -> tuple[bytes, bytes]:
    """Like make_task.split_patches but byte-exact: EDK II sources use CRLF line endings."""

    def git(*args: str) -> bytes:
        return subprocess.run(["git", "-C", str(clone), *args], check=True, capture_output=True).stdout

    files = git("diff", "--name-only", base, gold).decode().split()
    tests = [f for f in files if any(re.search(p, f) for p in test_re)]
    src = [f for f in files if f not in tests]
    if not tests or not src:
        sys.exit(f"cannot split: {len(src)} source and {len(tests)} test files")
    return git("diff", "--binary", base, gold, "--", *src), git("diff", "--binary", base, gold, "--", *tests)


def submodule(clone: Path, base: str, path: str) -> tuple[str, str]:
    """Return (url, sha) of a submodule at the base commit."""
    sha = subprocess.run(
        ["git", "-C", str(clone), "ls-tree", base, path], check=True, capture_output=True, text=True
    ).stdout.split()[2]
    cfg = subprocess.run(
        ["git", "-C", str(clone), "config", "--blob", f"{base}:.gitmodules", "--get-regexp", r"^submodule\..*\.(path|url)$"],
        check=True, capture_output=True, text=True,
    ).stdout.splitlines()  # fmt: skip
    entries = {line.split()[0]: line.split()[1] for line in cfg}
    for key, value in entries.items():
        if key.endswith(".path") and value == path:
            return entries[key[: -len(".path")] + ".url"], sha
    sys.exit(f"{path} not found in .gitmodules at {base}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir", type=Path)
    ap.add_argument("--clone", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fill-hash", action="store_true")
    a = ap.parse_args()
    meta = yaml.safe_load((a.task_dir / "task.yaml").read_text())
    src = meta["source"]
    if a.fill_hash or not src.get("archive_sha256"):
        print("archive_sha256:", archive_sha256(src["repo"], src["base_commit"]))
        if a.fill_hash:
            return
        sys.exit("task.yaml has no archive_sha256; run with --fill-hash and paste it")
    gold, test = split_patches(a.clone, src["base_commit"], src["gold_commit"], meta["test_paths"])
    p2p_file = a.task_dir / "p2p.txt"
    p2p = p2p_file.read_text().splitlines() if p2p_file.exists() else []
    out = a.out / meta["id"]
    if out.exists():
        shutil.rmtree(out)
    for d in ("environment", "solution", "tests"):
        (out / d).mkdir(parents=True)
    r = meta["resources"]
    (out / "task.toml").write_text(
        TASK_TOML.format(
            name=meta["id"], domain=meta["domain"], category=meta["category"], repo=src["repo"],
            base=src["base_commit"], gold=src["gold_commit"], license=src["license"], date=src["author_date"],
            n_f2p=len(meta["tests"]["fail_to_pass"]), n_p2p=len(p2p), vt=r["verifier_timeout_s"],
            at=r["agent_timeout_s"], cpus=r["cpus"], mem=r["memory_mb"],
        )
    )  # fmt: skip
    shutil.copy(a.task_dir / "problem.md", out / "instruction.md")
    urls = meta.get("submodule_urls", {})  # override when the URL in .gitmodules no longer serves the commit
    subs = " \\\n".join(
        f"sub {p} {urls.get(p, url)} {sha};"
        for p, (url, sha) in (
            (p, submodule(a.clone, src["base_commit"], p)) for p in meta.get("submodules", DEFAULT_SUBMODULES)
        )
    )
    (out / "environment" / "Dockerfile").write_text(
        DOCKERFILE.format(
            ubuntu=UBUNTU, repo=src["repo"], base=src["base_commit"], sha256=src["archive_sha256"], subs=subs
        )
    )
    shutil.copy(HERE / "fetch_source_edk2.py", out / "environment" / "fetch_source.py")
    (out / "solution" / "gold.patch").write_bytes(gold)
    (out / "solution" / "solve.sh").write_text(
        '#!/bin/bash\nset -e\ncd /app\ngit apply "$(dirname "$0")/gold.patch"\n'
    )
    (out / "tests" / "test.patch").write_bytes(test)
    (out / "tests" / "config.json").write_text(
        json.dumps(
            {
                "dsc": meta["tests"]["dsc"],
                "test_paths": meta["test_paths"],
                "no_werror": bool(meta["tests"].get("no_werror")),
                "fail_to_pass": meta["tests"]["fail_to_pass"],
                "pass_to_pass": p2p,
            },
            indent=2,
        )
        + "\n"
    )
    write_base_tests(a.clone, src["base_commit"], meta["test_paths"], out / "tests" / "base_tests.tar.gz")
    shutil.copy(HERE / "verify_edk2.py", out / "tests" / "verify.py")
    (out / "tests" / "test.sh").write_text(
        "#!/bin/bash\nmkdir -p /logs/verifier\necho 0 > /logs/verifier/reward.txt\npython3 /tests/verify.py\n"
    )
    for f in ("solution/solve.sh", "tests/test.sh"):
        (out / f).chmod(0o755)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
