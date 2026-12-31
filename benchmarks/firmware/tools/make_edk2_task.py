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

import protected
import yaml
from make_task import TASK_TOML, TEST_SH, UBUNTU, archive_sha256, seal_tests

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

DOCKERFILE = (
    """\
FROM {ubuntu}
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \\
      {apt} \\
    && rm -rf /var/lib/apt/lists/*
{pre}COPY fetch_source.py /tmp/build/fetch_source.py
RUN python3 /tmp/build/fetch_source.py {repo} {base} {sha256} /app && rm -rf /tmp/build
{subs}WORKDIR /app
RUN git init -q && git add -A -f \\
 && GIT_AUTHOR_DATE=2000-01-01T00:00:00Z GIT_COMMITTER_DATE=2000-01-01T00:00:00Z \\
    git -c user.name=fwbench -c user.email=fwbench@example.invalid commit -qm "Initial import" \\
 && git config --global --add safe.directory /app
"""
    + protected.FINALIZE
    + "\n"
    # the test user's private session bus (protected.tester_command runs every test under dbus-run-session)
    + "RUN apt-get update && apt-get install -y --no-install-recommends dbus dbus-bin dbus-daemon"
    " && rm -rf /var/lib/apt/lists/*\n"
)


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


# Build and test infrastructure the agent must not rewrite: changes here outside the gold patch score 0.0. Restored
# trusted and test paths are covered by their own restore. Directories a local build writes to are skipped
# (the verifier deletes them before building).
_OUT = r"^(?!(build|Build|twister-out)[^/]*/|(.*/)?\.github/)"  # the image carries no .github
_SRC = r"[^/]*\.(c|h|S|cpp|py|sh|mk|cmake|lds|dts|dtsi|yml|yaml|txt|inc|dsc|dec|fdf)$|([Mm]akefile|GNUmakefile|Kconfig)[^/]*$"
_RAW = {
    "edk2-host": [
        r"^edksetup\.(sh|bat|ps1)$",
        r"\.(dsc|dsc\.inc|dec|fdf|mk)$",
        r"(^|/)([Mm]akefile|GNUmakefile)[^/]*$",
        r"^\.pytool/",
        r"\.ci\.yaml$",
    ],
    "coreboot-host": [
        r"(^|/)([Mm]akefile|GNUmakefile)[^/]*$",
        r"\.mk$",
        r"^site-local/",
        r"^util/",
        r"\.(sh|py|pl|awk)$",
        r"(^|/)Kconfig(\..*)?$",
        r"^configs/",
    ],
    "uboot-sandbox": [
        r"(^|/)([Mm]akefile|GNUmakefile)[^/]*$",
        r"\.mk$",
        r"^scripts/",
        r"(^|/)(localversion[^/]*|\.scmversion)$",
        r"^tools/(binman|buildman|dtoc|patman|u_boot_pylib|scripts)/",
        r"\.(sh|py|pl|awk)$",
        r"(^|/)Kconfig(\..*)?$",
        r"^configs/",
        r"^arch/sandbox/.*(" + _SRC + ")",
    ],
    "zephyr-native-sim": [
        r"(^|/)CMakeLists\.txt$",
        r"\.cmake$",
        r"^cmake/",
        r"^share/",
        r"(^|/)Kconfig(\..*)?$",
        r"(^|/)[^/]*defconfig[^/]*$",
        r"^west\.yml$",
        r"(^|/)module\.yml$",
        r"^(boards|soc)/native/.*(" + _SRC + ")",
        r"^arch/posix/.*(" + _SRC + ")",
        r"^drivers/console/.*(" + _SRC + ")",
        r"^lib/os/printk",
    ],
}
# Unanchored patterns match anywhere in the path, so every pattern is wrapped to skip build-output directories.
PROTECTED = {k: [_OUT + (p[1:] if p.startswith("^") else ".*" + p) for p in v] for k, v in _RAW.items()}

TRUSTED_PATHS = [r"^UnitTestFrameworkPkg/", r"^MdePkg/Test/", r"^BaseTools/"]

ZEPHYR_PIP = (
    "anytree==2.13.0 attrs==26.1.0 boolean.py==5.0 canopen==2.4.1 certifi==2026.11.20 "
    "charset-normalizer==3.5.3 click==8.5.1 colorama==0.4.6 docopt==0.6.2 idna==3.22 iniconfig==2.3.1 "
    "intelhex==2.3.0 Jinja2==3.1.6 jsonschema==4.26.0 jsonschema-specifications==2025.9.1 "
    "junitparser==5.0.3 license-expression==30.4.4 MarkupSafe==3.0.4 natsort==8.4.0 packaging==26.4 "
    "patool==4.1.0 pluggy==1.7.0 ply==3.11 psutil==7.2.2 pyelftools==0.33 Pygments==2.21.0 "
    "pykwalify==1.8.0 pylink-square==2.1.2 pyserial==3.5 pytest==9.2.0 python-can==4.6.1 "
    "python-dateutil==4.0.0 python-debian==1.1.1 python-magic==0.4.27 PyYAML==6.0.5 referencing==0.37.0 "
    "requests==2.34.2 reuse==6.3.0 rpds-py==2026.9.1 ruamel.yaml==0.19.1 semver==3.2.2 tabulate==0.10.0 "
    "tomlkit==0.15.3 tqdm==4.70.2 typing_extensions==4.16.0 tzdata==2026.6 urllib3==2.8.1 west==1.5.0 "
    "wrapt==1.17.3"
)

# Python 3.14 starts multiprocessing workers with forkserver, which cannot pickle twister's state; restore fork.
# A sitecustomize on PYTHONPATH wins over the distribution's own, which a venv's site-packages does not.
ZEPHYR_PRE = (
    "RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir " + ZEPHYR_PIP + "\n"
    "RUN mkdir -p /opt/zephyr-pysite && printf 'import multiprocessing\\nmultiprocessing.set_start_method(\"fork\", force=True)\\n'"
    " > /opt/zephyr-pysite/sitecustomize.py\n"
    "RUN mkdir -p /opt/zephyr-empty-module/zephyr && echo 'name: empty' > /opt/zephyr-empty-module/zephyr/module.yml\n"
    "ENV PATH=/opt/venv/bin:$PATH ZEPHYR_TOOLCHAIN_VARIANT=host ZEPHYR_MODULES=/opt/zephyr-empty-module"
    " PYTHONPATH=/opt/zephyr-pysite\n"
)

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
    "zephyr-native-sim": {
        "apt": "build-essential gcc g++ gcc-multilib g++-multilib make git ca-certificates cmake ninja-build gperf ccache device-tree-compiler python3 python3-dev python3-venv xz-utils file libmagic1 libsdl2-dev",
        "pre": ZEPHYR_PRE,
        "submodules": [],
        "trusted": [
            r"^scripts/",
            r"^subsys/testsuite/",
            r"^include/zephyr/(ztest[^/]*|tc_util\.h)$",
            # code that would run during the build, before the build files are fixed: the devicetree library
            # loads bindings with a yaml loader that builds python objects
            r"(^|/)dts/bindings/",
            r"\.(py|pyc|pth|so|sh|pl|awk)$",
        ],
        "verify": "verify_zephyr.py",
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
            pre=stack.get("pre", ""),
        ),
        encoding="utf-8",
    )
    shutil.copy(HERE / "fetch_source_edk2.py", out / "environment" / "fetch_source.py")
    (out / "solution" / "gold.patch").write_bytes(gold)
    (out / "solution" / "solve.sh").write_text(
        '#!/bin/bash\nset -e\ncd /app\ngit apply "$(dirname "$0")/gold.patch"\n', encoding="utf-8"
    )
    (out / "tests" / "test.patch").write_bytes(test)
    config = {
        "dsc": meta["tests"]["dsc"],
        "test_paths": meta["test_paths"],
        "trusted_paths": meta.get("trusted_paths", stack["trusted"]),
        "no_werror": bool(meta["tests"].get("no_werror")),
        "fail_to_pass": meta["tests"]["fail_to_pass"],
        "pass_to_pass": p2p,
    }
    upstream = protected.ls_tree(
        a.clone / ".git" if (a.clone / ".git").exists() else a.clone, src["base_commit"]
    )
    if bad := [p for p in upstream if re.match(r"(build|Build|twister-out)[^/]*/", p)]:
        sys.exit(f"{out}: tracked paths under a directory the verifier deletes before building: {bad[:3]}")
    config["protected"] = (
        protected.compute(  # always written: a missing section is a config error in the verifier
            meta.get("protected_paths", PROTECTED[meta.get("stack", "edk2-host")]),
            gold.decode(errors="replace"),
            upstream,
        )
    )
    if meta["tests"].get("ut_commands"):  # U-Boot only; other stacks keep their config bytes
        config["ut_commands"] = meta["tests"]["ut_commands"]
    if meta["tests"].get("test_dirs"):  # Zephyr only
        config["test_dirs"] = meta["tests"]["test_dirs"]
    (out / "tests" / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    sub_paths = meta.get("submodules", stack["submodules"])
    pins = {p: (urls.get(p, u), h) for p in sub_paths for u, h in [submodule(a.clone, src["base_commit"], p)]}
    trusted = meta.get("trusted_paths", stack["trusted"])
    write_pristine(a.clone, src["base_commit"], meta["test_paths"], out / "tests" / "base_tests.tar.gz", {})
    write_pristine(a.clone, src["base_commit"], trusted, out / "tests" / "base_trusted.tar.gz", pins)
    shutil.copy(HERE / stack["verify"], out / "tests" / "verify.py")
    for helper in ("protected.py", "meson_audit.py", "plan_rebuild.py"):
        shutil.copy(HERE / helper, out / "tests" / helper)
    (out / "tests" / "test.sh").write_text(TEST_SH.format(script="verify.py"), encoding="utf-8")
    seal_tests(out / "tests", "verify.py")
    for f in ("solution/solve.sh", "tests/test.sh"):
        (out / f).chmod(0o755)
    written = json.loads((out / "tests" / "config.json").read_text())
    if written["pass_to_pass"] != p2p or (p2p and not written["pass_to_pass"]):
        sys.exit(f"{out}: config.json pass_to_pass does not match {p2p_file}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
