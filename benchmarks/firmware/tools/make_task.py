"""Build a Harbor task directory for one firmware repository task.

    python make_task.py TASK_DIR --clone PATH_TO_UPSTREAM_CLONE --out OUT_DIR [--fill-hash]

The task directory holds `task.yaml`, `problem.md` and `p2p.txt`. Upstream source is never stored: the image
downloads the archive of the base commit and checks its sha256. The gold and test patches are cut from the
clone with `git diff base gold`, split by `test_paths`. Output is deterministic, so a hash pins a profile.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protected

HERE = Path(__file__).resolve().parent
UBUNTU = "ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd"
STDEXEC_COMMIT = "fc5937a544db908edbde37c9aa67b8d308e6a788"

DOCKERFILE = (
    """\
FROM {ubuntu}
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \\
      g++-15 gcc-15 meson ninja-build pkg-config git ca-certificates python3 \\
      libsystemd-dev dbus dbus-bin dbus-daemon libgtest-dev libgmock-dev nlohmann-json3-dev libboost-dev \\
      python3-mako python3-yaml python3-inflection python3-jsonschema \\
    && rm -rf /var/lib/apt/lists/*
ENV CC=gcc-15 CXX=g++-15
RUN git clone -q https://github.com/NVIDIA/stdexec /opt/stdexec \\
 && git -C /opt/stdexec checkout -q {stdexec} \\
 && cp -r /opt/stdexec/include/* /usr/local/include/ && rm -rf /opt/stdexec \\
 && mkdir -p /usr/local/lib/pkgconfig \\
 && printf 'Name: stdexec\\nDescription: stdexec headers\\nVersion: 0.11.0\\nCflags: -I/usr/local/include\\n' \\
    > /usr/local/lib/pkgconfig/stdexec.pc
COPY fetch_source.py /tmp/build/fetch_source.py
RUN python3 /tmp/build/fetch_source.py {repo} {base} {sha256} /app && rm -rf /tmp/build
WORKDIR /app
RUN git init -q && git add -A -f \\
 && GIT_AUTHOR_DATE=2000-01-01T00:00:00Z GIT_COMMITTER_DATE=2000-01-01T00:00:00Z \\
    git -c user.name=fwbench -c user.email=fwbench@example.invalid commit -qm "Initial import" \\
 && git config --global --add safe.directory /app
"""
    + protected.FINALIZE
    + "\n"
)

# Profile "openbmc-meson": any OpenBMC meson/gtest repository other than sdbusplus. Selected by `build.profile`
# in task.yaml; tasks without a `build` key keep the sdbusplus template above byte for byte.
DOCKERFILE_MESON = (
    """\
FROM {ubuntu}
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \\
      {apt} \\
    && rm -rf /var/lib/apt/lists/*
ENV CC=gcc-15 CXX=g++-15
RUN git clone -q https://github.com/NVIDIA/stdexec /opt/stdexec \\
 && git -C /opt/stdexec checkout -q {stdexec} \\
 && cp -r /opt/stdexec/include/* /usr/local/include/ && rm -rf /opt/stdexec \\
 && mkdir -p /usr/local/lib/pkgconfig \\
 && printf 'Name: stdexec\\nDescription: stdexec headers\\nVersion: 0.11.0\\nCflags: -I/usr/local/include\\n' \\
    > /usr/local/lib/pkgconfig/stdexec.pc
COPY fetch_source.py /tmp/build/fetch_source.py
RUN python3 /tmp/build/fetch_source.py {repo} {base} {sha256} /app{vendored} && rm -rf /tmp/build
WORKDIR /app{prepare}
RUN git init -q && git add -A -f \\
 && GIT_AUTHOR_DATE=2000-01-01T00:00:00Z GIT_COMMITTER_DATE=2000-01-01T00:00:00Z \\
    git -c user.name=fwbench -c user.email=fwbench@example.invalid commit -qm "Initial import" \\
 && git config --global --add safe.directory /app
"""
    + protected.FINALIZE
    + "\n"
)

MESON_APT = (
    "g++-15 gcc-15 meson ninja-build pkg-config git ca-certificates python3 cmake make "
    "libsystemd-dev systemd-dev dbus dbus-bin dbus-daemon libgtest-dev libgmock-dev nlohmann-json3-dev "
    "libboost-all-dev python3-mako python3-yaml python3-inflection python3-jsonschema libssl-dev zlib1g-dev"
)

TASK_TOML = """\
schema_version = "1.4"
# Graded in a fresh container of the same image: only the files under /app reach it, no process, tool or config
# of the agent container does.
artifacts = [{{ source = "/app" }}]

[task]
name = "ahl-firmware/{name}"
version = "1.0.0"
authors = []
keywords = ["firmware", "{domain}"]

[metadata]
category = "{category}"
domain = "{domain}"
repository = "{repo}"
repository_commit = "{base}"
gold_commit = "{gold}"
repository_license = "{license}"
author_date = "{date}"
hidden_tests = true
fail_to_pass = {n_f2p}
pass_to_pass = {n_p2p}

[verifier]
environment_mode = "separate"
timeout_sec = {vt}.0

[agent]
timeout_sec = {at}.0

[environment]
build_timeout_sec = 1800.0
cpus = {cpus}
memory_mb = {mem}
gpus = 0
"""


# Ignore the user's and the system's git config, so diff options such as diff.noprefix cannot change the bytes.
# Inherited GIT_* variables (GIT_DIR, GIT_CONFIG_PARAMETERS, GIT_DIFF_OPTS) are dropped too. Needs git 2.32+.
GIT_ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
GIT_ENV |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "LC_ALL": "C"}
# File names are passed as pathspecs: take them literally, so `a[1].c` is not a glob.
GIT_ENV["GIT_LITERAL_PATHSPECS"] = "1"
DIFF = ["diff", "--binary", "--full-index", "--no-renames", "--no-color", "--no-ext-diff", "--no-textconv"]
DIFF += ["--src-prefix=a/", "--dst-prefix=b/"]


def git_bytes(clone: Path, *args: str) -> bytes:
    """Raw output: patches keep their bytes (CRLF, non-UTF-8) whatever the locale."""
    return subprocess.run(
        ["git", "-C", str(clone), *args], check=True, capture_output=True, env=GIT_ENV
    ).stdout


def git(clone: Path, *args: str) -> str:
    return git_bytes(clone, *args).decode("utf-8", "surrogateescape")


def write_base_tests(clone: Path, base: str, test_re: list[str], target: Path) -> None:
    """Pristine copy of every base-commit file under `test_paths`, for the verifier. It lives in /tests, which
    is uploaded only after the agent finished, so nothing the agent does in /app can change it."""
    names = [
        f
        for f in git(clone, "ls-tree", "-r", "-z", "--name-only", base).split("\0")[:-1]
        if any(re.search(p, f) for p in test_re)
    ]
    with gzip.GzipFile(target, "wb", mtime=0) as gz, tarfile.open(fileobj=gz, mode="w") as tar:
        for name in sorted(names):
            data = git_bytes(clone, "show", f"{base}:{name}")
            mode = git(clone, "ls-tree", base, "--", name).split()[0]
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o755 if mode == "100755" else 0o644
            tar.addfile(info, io.BytesIO(data))


def split_patches(clone: Path, base: str, gold: str, test_re: list[str]) -> tuple[bytes, bytes]:
    files = git(clone, *DIFF, "--name-only", "-z", base, gold).split("\0")[:-1]
    is_test = lambda f: any(re.search(p, f) for p in test_re)  # noqa: E731
    tests = [f for f in files if is_test(f)]
    src = [f for f in files if not is_test(f)]
    if not tests or not src:
        sys.exit(f"cannot split: {len(src)} source and {len(tests)} test files")
    return (
        git_bytes(clone, *DIFF, base, gold, "--", *src),
        git_bytes(clone, *DIFF, base, gold, "--", *tests),
    )


def archive_sha256(repo: str, commit: str) -> str:
    data = urllib.request.urlopen(f"https://codeload.github.com/{repo}/tar.gz/{commit}", timeout=300).read()
    return hashlib.sha256(data).hexdigest()


# Absolute interpreter, cleared environment, isolated mode (-I: no script dir or user site on sys.path, no
# PYTHON* variables), no site module (-S) and no bytecode (-B): a planted /usr/local/bin/python3,
# /tests/json.py or /tests/__pycache__ is not used.
TEST_SH = (
    "#!/bin/bash\n: > /etc/ld.so.preload\n/usr/bin/mkdir -p /logs/verifier\n"
    "/usr/bin/find /logs/verifier -mindepth 1 -maxdepth 1 -name 'reward*' -exec /usr/bin/rm -rf -- {{}} +\n"
    "echo 0 > /logs/verifier/reward.txt\n"
    'exec /usr/bin/env -i PATH=/usr/bin:/bin ${{CC:+CC="$CC"}} ${{CXX:+CXX="$CXX"}} ${{LANG:+LANG="$LANG"}} '
    "/usr/bin/python3 -I -S -B /tests/{script}\n"
)


def seal_tests(tests: Path, script: str) -> None:
    """Write the sha256 of every other file in `tests` into the MANIFEST line of `script`, which refuses to run
    if /tests holds anything else (Harbor's upload merges into /tests; the agent can leave files there)."""
    manifest = {
        p.relative_to(tests).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(tests.rglob("*"))
        if p.is_file() and p.name != script
    }
    path = tests / script
    text = path.read_text()
    marker = "MANIFEST: dict[str, str] = {}"
    assert marker in text, f"{script} has no MANIFEST line"
    path.write_text(text.replace(marker, f"MANIFEST: dict[str, str] = {json.dumps(manifest, indent=4)}", 1))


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
        for v in meta.get("build", {}).get("vendored", []):
            print(f"vendored {v['dest']} sha256:", archive_sha256(v["repo"], v["commit"]))
        if a.fill_hash:
            return
        sys.exit("task.yaml has no archive_sha256; run with --fill-hash and paste it")
    gold, test = split_patches(a.clone, src["base_commit"], src["gold_commit"], meta["test_paths"])
    p2p_file = a.task_dir / "p2p.txt"
    p2p = p2p_file.read_text().split() if p2p_file.exists() else []
    out = a.out / meta["id"]
    if out.exists():
        shutil.rmtree(out)
    for d in ("environment", "solution", "tests"):
        (out / d).mkdir(parents=True)
    r = meta["resources"]
    (out / "task.toml").write_text(
        TASK_TOML.format(
            name=meta["id"],
            domain=meta["domain"],
            category=meta["category"],
            repo=src["repo"],
            base=src["base_commit"],
            gold=src["gold_commit"],
            license=src["license"],
            date=src["author_date"],
            n_f2p=len(meta["tests"]["fail_to_pass"]),
            n_p2p=len(p2p),
            vt=r["verifier_timeout_s"],
            at=r["agent_timeout_s"],
            cpus=r["cpus"],
            mem=r["memory_mb"],
        )
    )
    shutil.copy(a.task_dir / "problem.md", out / "instruction.md")
    build = meta.get("build")
    if build:
        vendored = "".join(
            f" \\\n && python3 /tmp/build/fetch_source.py {v['repo']} {v['commit']} {v['sha256']} /app/{v['dest']}"
            for v in build.get("vendored", [])
        )
        dockerfile = DOCKERFILE_MESON.format(
            ubuntu=UBUNTU,
            apt=" ".join([MESON_APT, *build.get("apt_extra", [])]),
            stdexec=STDEXEC_COMMIT,
            repo=src["repo"],
            base=src["base_commit"],
            sha256=src["archive_sha256"],
            vendored=vendored,
            prepare="".join(f"\nRUN {c}" for c in build.get("prepare", [])),
        )
    else:
        dockerfile = DOCKERFILE.format(
            ubuntu=UBUNTU,
            stdexec=STDEXEC_COMMIT,
            repo=src["repo"],
            base=src["base_commit"],
            sha256=src["archive_sha256"],
        )
    (out / "environment" / "Dockerfile").write_text(dockerfile)
    shutil.copy(HERE / "fetch_source.py", out / "environment" / "fetch_source.py")
    (out / "solution" / "gold.patch").write_bytes(gold)
    (out / "solution" / "solve.sh").write_text(
        '#!/bin/bash\nset -e\ncd /app\ngit apply "$(dirname "$0")/gold.patch"\n'
    )
    (out / "tests" / "test.patch").write_bytes(test)
    write_base_tests(a.clone, src["base_commit"], meta["test_paths"], out / "tests" / "base_tests.tar.gz")
    config = {
        "fail_to_pass": meta["tests"]["fail_to_pass"],
        "pass_to_pass": p2p,
        "test_paths": meta["test_paths"],
        "protected": protected.compute(
            meta.get("protected_paths", protected.MESON_PATTERNS),
            gold.decode(errors="replace"),
            protected.ls_tree(a.clone / ".git", src["base_commit"]),
        ),
    }
    if build:
        config["build"] = {"setup": build["setup"]}
    if meta.get("extra_allowed"):
        config["extra_allowed"] = meta["extra_allowed"]
    (out / "tests" / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    shutil.copy(HERE / ("verify_meson.py" if build else "verify.py"), out / "tests" / "verify.py")
    shutil.copy(HERE / "meson_audit.py", out / "tests" / "meson_audit.py")
    shutil.copy(HERE / "protected.py", out / "tests" / "protected.py")
    (out / "tests" / "test.sh").write_text(TEST_SH.format(script="verify.py"))
    seal_tests(out / "tests", "verify.py")
    for f in ("solution/solve.sh", "tests/test.sh"):
        (out / f).chmod(0o755)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
