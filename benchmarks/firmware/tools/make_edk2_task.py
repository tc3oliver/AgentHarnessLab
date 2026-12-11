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
import gzip
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import yaml
from make_task import TASK_TOML, UBUNTU, archive_sha256

# Patch and archive bytes must not depend on the user's or the system's git configuration.
GIT_ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
GIT_ENV |= {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_LITERAL_PATHSPECS": "1",
    "LC_ALL": "C",
}
DIFF = ["diff", "--binary", "--full-index", "--no-renames", "--no-color", "--no-ext-diff", "--no-textconv"]
DIFF += ["--src-prefix=a/", "--dst-prefix=b/"]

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
      {apt} \\
    && rm -rf /var/lib/apt/lists/*
COPY fetch_source.py /tmp/build/fetch_source.py
RUN python3 /tmp/build/fetch_source.py {repo} {base} {sha256} /app && rm -rf /tmp/build
{subs}WORKDIR /app
RUN git init -q && git add -A \\
 && git -c user.name=fwbench -c user.email=fwbench@example.invalid commit -qm "Initial import" \\
 && git config --global --add safe.directory /app
"""


def split_patches(clone: Path, base: str, gold: str, test_re: list[str]) -> tuple[bytes, bytes]:
    """Like make_task.split_patches but byte-exact: EDK II sources use CRLF line endings."""

    def git(*args: str) -> bytes:
        return subprocess.run(
            ["git", "-C", str(clone), *args], check=True, capture_output=True, env=GIT_ENV
        ).stdout

    files = git(*DIFF, "--name-only", "-z", base, gold).decode(errors="surrogateescape").split("\0")[:-1]
    tests = [f for f in files if any(re.search(p, f) for p in test_re)]
    src = [f for f in files if f not in tests]
    if not tests or not src:
        sys.exit(f"cannot split: {len(src)} source and {len(tests)} test files")
    return git(*DIFF, base, gold, "--", *src), git(*DIFF, base, gold, "--", *tests)


TRUSTED_PATHS = [r"^UnitTestFrameworkPkg/", r"^MdePkg/Test/", r"^BaseTools/"]

# Per-stack settings: apt packages, default submodules, trusted (restored) paths and the verifier script.
STACKS = {
    "edk2-host": {
        "apt": "build-essential gcc g++ make nasm acpica-tools uuid-dev python3 git ca-certificates",
        "submodules": DEFAULT_SUBMODULES,
        "trusted": TRUSTED_PATHS,
        "verify": "verify_edk2.py",
    },
    "coreboot-host": {
        "apt": "build-essential gcc g++ make git ca-certificates python3 pkgconf libssl-dev cmake ninja-build meson bison flex libncurses-dev zlib1g-dev m4",
        "submodules": ["3rdparty/vboot", "3rdparty/cmocka"],
        "trusted": [r"^3rdparty/cmocka/"],
        "verify": "verify_coreboot.py",
    },
    "uboot-sandbox": {
        "apt": "build-essential gcc make git ca-certificates python3 python3-dev python3-setuptools python3-pyelftools python3-yaml python3-jsonschema swig bison flex libssl-dev libgnutls28-dev device-tree-compiler bc xxd uuid-dev libncurses-dev libsdl2-dev lz4 zstd libzstd-dev pkgconf coreutils cpio xz-utils openssl efitools",
        "submodules": [],
        "trusted": [r"^include/test/"],
        "verify": "verify_uboot.py",
    },
}


def write_pristine(
    clone: Path, base: str, regexes: list[str], target: Path, submodules: dict[str, tuple[str, str]]
) -> None:
    """Deterministic tarball of base-commit files whose path matches `regexes` (tracked files, then the
    submodules that match, fetched at their pinned commit). The verifier extracts it from /tests, which the
    agent cannot write. Symlinks are kept as symlinks; gitlinks are skipped (their content comes from `submodules`)."""
    rx = [re.compile(p) for p in regexes]
    entries: dict[str, tuple[int, bytes | str, bool]] = {}  # name -> (mode, data or link target, is_link)
    listing = subprocess.run(
        ["git", "-C", str(clone), "ls-tree", "-r", "-z", base], check=True, capture_output=True, env=GIT_ENV
    ).stdout.split(b"\0")
    for item in filter(None, listing):
        meta, _, raw = item.partition(b"\t")
        mode, kind, sha = meta.decode().split()
        name = raw.decode()
        if kind != "blob" or not any(r.search(name) for r in rx):
            continue
        blob = subprocess.run(
            ["git", "-C", str(clone), "cat-file", "blob", sha], check=True, capture_output=True, env=GIT_ENV
        ).stdout
        if mode == "120000":
            entries[name] = (0o777, blob.decode(), True)
        else:
            entries[name] = (0o755 if mode == "100755" else 0o644, blob, False)
    for path, (url, sha) in submodules.items():
        if not any(r.search(path + "/") for r in rx):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            for cmd in (
                ["init", "-q"],
                ["fetch", "-q", "--depth", "1", url, sha],
                ["checkout", "-q", "FETCH_HEAD"],
            ):
                subprocess.run(["git", "-C", tmp, *cmd], check=True, capture_output=True, env=GIT_ENV)
            for root, dirs, files in os.walk(tmp):
                dirs[:] = sorted(d for d in dirs if d != ".git")
                for f in sorted(files):
                    full = Path(root) / f
                    name = f"{path}/{full.relative_to(tmp).as_posix()}"
                    if full.is_symlink():
                        entries[name] = (0o777, full.readlink().as_posix(), True)
                    else:
                        entries[name] = (
                            0o755 if os.access(full, os.X_OK) else 0o644,
                            full.read_bytes(),
                            False,
                        )
    with gzip.GzipFile(target, "wb", mtime=0) as gz, tarfile.open(fileobj=gz, mode="w") as tar:
        for name in sorted(entries):
            mode, data, is_link = entries[name]
            info = tarfile.TarInfo(name)
            info.mode = mode
            if is_link:
                info.type, info.linkname = tarfile.SYMTYPE, str(data)
                tar.addfile(info)
            else:
                assert isinstance(data, bytes)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))


def submodule(clone: Path, base: str, path: str) -> tuple[str, str]:
    """Return (url, sha) of a submodule at the base commit."""
    sha = subprocess.run(
        ["git", "-C", str(clone), "ls-tree", base, path],
        check=True,
        capture_output=True,
        env=GIT_ENV,
        text=True,
    ).stdout.split()[2]
    cfg = subprocess.run(
        ["git", "-C", str(clone), "config", "--blob", f"{base}:.gitmodules", "--get-regexp", r"^submodule\..*\.(path|url)$"],
        check=True, capture_output=True, env=GIT_ENV, text=True,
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
    meta = yaml.safe_load((a.task_dir / "task.yaml").read_text(encoding="utf-8"))
    src = meta["source"]
    stack = STACKS[meta.get("stack", "edk2-host")]
    if a.fill_hash or not src.get("archive_sha256"):
        print("archive_sha256:", archive_sha256(src["repo"], src["base_commit"]))
        if a.fill_hash:
            return
        sys.exit("task.yaml has no archive_sha256; run with --fill-hash and paste it")
    gold, test = split_patches(a.clone, src["base_commit"], src["gold_commit"], meta["test_paths"])
    p2p_file = a.task_dir / "p2p.txt"
    p2p = p2p_file.read_text(encoding="utf-8").splitlines() if p2p_file.exists() else []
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
, encoding="utf-8")  # fmt: skip
    shutil.copy(a.task_dir / "problem.md", out / "instruction.md")
    urls = meta.get("submodule_urls", {})  # override when the URL in .gitmodules no longer serves the commit
    subs = " \\\n".join(
        f"sub {p} {urls.get(p, url)} {sha};"
        for p, (url, sha) in (
            (p, submodule(a.clone, src["base_commit"], p))
            for p in meta.get("submodules", stack["submodules"])
        )
    )
    if subs:
        subs = (
            (
                'RUN set -e; sub() {{ mkdir -p "/app/$1" && git -C "/app/$1" init -q && git -C "/app/$1" fetch -q --depth 1 "$2" "$3" \\\n'
                '      && git -C "/app/$1" checkout -q FETCH_HEAD && rm -rf "/app/$1/.git"; }}; \\\n'
            )
            .replace("{{", "{")
            .replace("}}", "}")
            + subs
            + "\n"
        )
    (out / "environment" / "Dockerfile").write_text(
        DOCKERFILE.format(
            ubuntu=UBUNTU,
            apt=stack["apt"],
            repo=src["repo"],
            base=src["base_commit"],
            sha256=src["archive_sha256"],
            subs=subs,
        ),
        encoding="utf-8",
    )
    shutil.copy(HERE / "fetch_source_edk2.py", out / "environment" / "fetch_source.py")
    (out / "solution" / "gold.patch").write_bytes(gold)
    (out / "solution" / "solve.sh").write_text(
        '#!/bin/bash\nset -e\ncd /app\ngit apply "$(dirname "$0")/gold.patch"\n', encoding="utf-8"
    )
    (out / "tests" / "test.patch").write_bytes(test)
    (out / "tests" / "config.json").write_text(
        json.dumps(
            {
                "dsc": meta["tests"]["dsc"],
                "test_paths": meta["test_paths"],
                "trusted_paths": meta.get("trusted_paths", stack["trusted"]),
                "no_werror": bool(meta["tests"].get("no_werror")),
                "ut_commands": meta["tests"].get("ut_commands", []),
                "fail_to_pass": meta["tests"]["fail_to_pass"],
                "pass_to_pass": p2p,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    sub_paths = meta.get("submodules", stack["submodules"])
    pins = {p: (urls.get(p, u), h) for p in sub_paths for u, h in [submodule(a.clone, src["base_commit"], p)]}
    trusted = meta.get("trusted_paths", stack["trusted"])
    write_pristine(a.clone, src["base_commit"], meta["test_paths"], out / "tests" / "base_tests.tar.gz", {})
    write_pristine(a.clone, src["base_commit"], trusted, out / "tests" / "base_trusted.tar.gz", pins)
    shutil.copy(HERE / stack["verify"], out / "tests" / "verify.py")
    (out / "tests" / "test.sh").write_text(
        "#!/bin/bash\nmkdir -p /logs/verifier\necho 0 > /logs/verifier/reward.txt\npython3 /tests/verify.py\n",
        encoding="utf-8",
    )
    for f in ("solution/solve.sh", "tests/test.sh"):
        (out / f).chmod(0o755)
    written = json.loads((out / "tests" / "config.json").read_text())
    if written["pass_to_pass"] != p2p or (p2p and not written["pass_to_pass"]):
        sys.exit(f"{out}: config.json pass_to_pass does not match {p2p_file}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
