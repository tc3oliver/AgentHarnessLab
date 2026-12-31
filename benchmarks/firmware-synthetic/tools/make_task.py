"""Build a Harbor task directory for one synthetic libpldm task.

    python make_task.py TASK_DIR --clone PATH_TO_LIBPLDM_CLONE --out OUT_DIR [--fill-hash]

TASK_DIR holds `task.yaml`. The image downloads the archive of the pinned commit, checks its sha256 and removes the
function bodies at the pinned offsets (checking the hash of every body it replaces); the originals exist only in
`solution/`, which the agent never sees. The verifier restores everything but the `.c`/`.h` files of src/ and
the `.h` files of include/ from the pristine tree before it builds and runs the tests. Output is deterministic, so a hash pins a profile.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch_source
import stub

sys.path.insert(0, str(HERE.parents[1] / "firmware" / "tools"))  # the shared verifier helpers
import protected

_spec = importlib.util.spec_from_file_location(
    "fw_make_task", HERE.parents[1] / "firmware" / "tools" / "make_task.py"
)
assert _spec is not None and _spec.loader is not None
shared = importlib.util.module_from_spec(_spec)  # TEST_SH and seal_tests of the firmware generator
_spec.loader.exec_module(shared)
seal_tests = shared.seal_tests

UBUNTU = "ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd"

DOCKERFILE = (
    """\
FROM {ubuntu}
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \\
      gcc g++ meson ninja-build pkg-config git ca-certificates python3 libgtest-dev libgmock-dev \\
      dbus dbus-bin dbus-daemon \\
    && rm -rf /var/lib/apt/lists/*
COPY fetch_source.py stub.py stub.json /tmp/build/
RUN python3 /tmp/build/fetch_source.py {repo} {base} {sha256} /app \\
 && python3 /tmp/build/stub.py apply /tmp/build/stub.json /app && rm -rf /tmp/build
WORKDIR /app
RUN git init -q && git add -A -f \\
 && GIT_AUTHOR_DATE=2000-01-01T00:00:00Z GIT_COMMITTER_DATE=2000-01-01T00:00:00Z \\
    git -c user.name=fwbench -c user.email=fwbench@example.invalid commit -qm "Initial import" \\
 && git config --global --add safe.directory /app
"""
    + protected.FINALIZE
    + "\n"
)

TEST_PATHS = [r"^tests/"]
# libpldm's meson project adds these gcc flags to every compile (add_project_arguments): exact tokens, nothing else
EXTRA_ALLOWED = [["-fdelete-null-pointer-checks"], ["-ftree-vrp"], ["-fdump-lang-class"]]

TASK_TOML = """\
schema_version = "1.4"
# Graded in a fresh container of the same image: only the files under /app reach it, no process, tool or config
# of the agent container does.
artifacts = [{{ source = "/app" }}]

[task]
name = "ahl-firmware/{name}"
version = "1.0.0"
authors = []
keywords = ["firmware", "synthetic", "libpldm"]

[metadata]
category = "synthetic-restore"
domain = "bmc"
synthetic = true
tier = "{tier}"
n_functions = {n_functions}
removed_exec_lines = {lines}
n_test_binaries = {n_binaries}
repository = "{repo}"
repository_commit = "{base}"
repository_license = "{license}"
hidden_tests = false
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

STATEMENT = """\
# Restore removed code in libpldm

`/app` is libpldm, the PLDM message library of OpenBMC (C, built with meson). The body of {what} was removed:
{each} keeps its signature and the comments above it and now returns a placeholder value.

## Removed

{removed}

## Task

Restore {them} so that {it} behave{s} as documented and the library's unit tests pass. The tests that run this
code are in the test binaries {binaries}.

Build and test:

```
meson setup build -Dtests=true -Dwerror=false
ninja -C build
meson test -C build
```

Only the `.c` and `.h` files under `src/` and the `.h` files under `include/` are graded. Everything else, including the
tests and the build files, is visible but is restored from the original before grading. There is no network access.
"""


def git_bytes(clone: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(clone), *args], check=True, capture_output=True).stdout


def show(clone: Path, base: str, path: str) -> bytes:
    return git_bytes(clone, "show", f"{base}:{path}")


def tree_sha256(repo: str, commit: str) -> str:
    data = urllib.request.urlopen(f"https://codeload.github.com/{repo}/tar.gz/{commit}", timeout=300).read()
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        return fetch_source.tree_hash(archive, fetch_source.members(archive))


def declaration(data: bytes, start_line: int, body_start: int) -> str:
    """The text from the return type (which may be on earlier lines) to the opening brace."""
    lines = data.decode().splitlines()
    first = start_line - 1
    while first > 0 and lines[first - 1].strip() and not lines[first - 1].rstrip().endswith((";", "}", "*/")):
        if lines[first - 1].lstrip().startswith("#"):
            break
        first -= 1
    offset = sum(len(line.encode()) + 1 for line in lines[:first])
    return data[offset:body_start].decode().rstrip()


def header_doc(clone: Path, base: str, name: str) -> tuple[str, str] | None:
    """The Doxygen comment above the prototype of `name` in include/, with the header it is in."""
    pattern = re.compile(r"(/\*\*(?:(?!\*/).)*\*/)\s*[^;{}]*?\b" + re.escape(name) + r"\s*\([^;]*\);", re.S)
    for path in git_bytes(clone, "ls-tree", "-r", "--name-only", base, "--", "include").decode().split():
        found = pattern.search(show(clone, base, path).decode(errors="replace"))
        if found:
            return path, found[1]
    return None


def removed_section(clone: Path, base: str, targets: list[dict], files: dict[str, bytes]) -> str:
    parts = []
    for t in sorted(targets, key=lambda t: (t["file"], t["start"])):
        data = files[t["file"]]
        start, _ = stub.body_span(data, t["start"], t["end"])
        text = f"### `{t['name']}` in `{t['file']}`\n\n```c\n{declaration(data, t['start'], start)}\n```\n"
        if doc := header_doc(clone, base, t["name"]):
            text += f"\nDocumentation from `{doc[0]}`:\n\n```c\n{doc[1]}\n```\n"
        parts.append(text)
    return "\n".join(parts)


def graded_source(name: str) -> bool:
    """The files the agent may edit and the verifier keeps: `.c`/`.h` under src/, `.h` under include/."""
    return (name.startswith("include/") and name.endswith(".h")) or (
        name.startswith("src/") and name.endswith((".c", ".h"))
    )


def base_tree(clone: Path, base: str, target: Path) -> None:
    """Every file of the base commit except the `.c`/`.h` files of src/ and the `.h` files of include/."""
    names = [
        n for n in git_bytes(clone, "ls-tree", "-r", "-z", "--name-only", base).decode().split("\0")[:-1]
    ]
    keep = [n for n in names if not graded_source(n)]
    with gzip.GzipFile(target, "wb", mtime=0) as gz, tarfile.open(fileobj=gz, mode="w") as tar:
        for name in sorted(keep):
            data = show(clone, base, name)
            mode = git_bytes(clone, "ls-tree", base, "--", name).decode().split()[0]
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o755 if mode == "100755" else 0o644
            tar.addfile(info, io.BytesIO(data))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir", type=Path)
    ap.add_argument("--clone", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fill-hash", action="store_true")
    a = ap.parse_args()
    meta = yaml.safe_load((a.task_dir / "task.yaml").read_text())
    src, tests = meta["source"], meta["tests"]
    if a.fill_hash:
        print("tree_sha256:", tree_sha256(src["repo"], src["base_commit"]))
        return
    base_cases = (a.task_dir.parent.parent / "libpldm" / "base_cases.txt").read_text().split("\n")
    excluded = set(tests["fail_to_pass"]) | set(tests["unstable"])
    p2p = [c for c in base_cases if c and c not in excluded]
    files = {f: show(a.clone, src["base_commit"], f) for f in {t["file"] for t in meta["targets"]}}
    with tempfile.TemporaryDirectory() as tmp:
        for rel, data in files.items():
            (Path(tmp) / rel).parent.mkdir(parents=True, exist_ok=True)
            (Path(tmp) / rel).write_bytes(data)
        stub_spec, restore_spec = stub.build_specs(Path(tmp), meta["targets"])
    out = a.out / meta["id"]
    if out.exists():
        shutil.rmtree(out)
    for d in ("environment", "solution", "tests"):
        (out / d).mkdir(parents=True)
    r, k = meta["resources"], meta["knobs"]
    (out / "task.toml").write_text(
        TASK_TOML.format(
            name=meta["id"], tier=meta["tier"], n_functions=k["n_functions"], lines=k["removed_exec_lines"],
            n_binaries=k["n_test_binaries"], repo=src["repo"], base=src["base_commit"], license=src["license"],
            n_f2p=len(tests["fail_to_pass"]), n_p2p=len(p2p), vt=r["verifier_timeout_s"], at=r["agent_timeout_s"],
            cpus=r["cpus"], mem=r["memory_mb"],
        )
    )  # fmt: skip
    many = len(meta["targets"]) > 1
    (out / "instruction.md").write_text(
        STATEMENT.format(
            what=f"{len(meta['targets'])} functions" if many else "one function",
            each="each" if many else "it",
            removed=removed_section(a.clone, src["base_commit"], meta["targets"], files),
            them="them" if many else "it",
            it="they" if many else "it",
            s="" if many else "s",
            binaries=", ".join(f"`{b}`" for b in tests["binaries"]),
        )
    )
    (out / "environment" / "Dockerfile").write_text(
        DOCKERFILE.format(ubuntu=UBUNTU, repo=src["repo"], base=src["base_commit"], sha256=src["tree_sha256"])
    )
    for helper in ("fetch_source.py", "stub.py"):
        shutil.copy(HERE / helper, out / "environment" / helper)
    (out / "environment" / "stub.json").write_text(json.dumps(stub_spec, indent=1) + "\n")
    shutil.copy(HERE / "stub.py", out / "solution" / "stub.py")
    (out / "solution" / "restore.json").write_text(json.dumps(restore_spec, indent=1) + "\n")
    (out / "solution" / "solve.sh").write_text(
        '#!/bin/bash\nset -e\npython3 "$(dirname "$0")/stub.py" restore "$(dirname "$0")/restore.json" /app\n'
    )
    base_tree(a.clone, src["base_commit"], out / "tests" / "base_tree.tar.gz")
    (out / "tests" / "config.json").write_text(
        json.dumps(
            {
                "fail_to_pass": tests["fail_to_pass"],
                "pass_to_pass": p2p,
                "test_paths": TEST_PATHS,
                "extra_allowed": EXTRA_ALLOWED,
                "protected": protected.compute(
                    protected.MESON_PATTERNS, "", protected.ls_tree(a.clone / ".git", src["base_commit"])
                ),
            },
            indent=1,
        )
        + "\n"
    )
    shutil.copy(HERE / "verify.py", out / "tests" / "verify.py")
    for helper in ("protected.py", "meson_audit.py"):
        shutil.copy(HERE.parents[1] / "firmware" / "tools" / helper, out / "tests" / helper)
    (out / "tests" / "test.sh").write_text(shared.TEST_SH.format(script="verify.py"))
    seal_tests(out / "tests", "verify.py")
    for f in ("solution/solve.sh", "tests/test.sh"):
        (out / f).chmod(0o755)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
