"""Build the spec-driven libpldm FRU task as a Harbor task directory.

    python make_task.py TASK_DIR --clone CLONE --out OUT_DIR
    python make_task.py TASK_DIR --clone CLONE --fill-hash      # print the tree and excerpt sha256 of the pins

TASK_DIR holds `task.yaml`. CLONE is a git clone of the repository named there (`agentlab benchmark prepare`
provides it); the pinned commit is read from it with `git archive`, the same tree as the GitHub archive the image
downloads.

The agent gets libpldm with `src/dsp/fru.c` reduced to signature-only stubs, a few of the module's own unit tests
and excerpts of DMTF DSP0257 as text. The remaining tests are hidden and live in `tests/` only. Upstream source and
the DMTF PDF are downloaded and checked against sha256 values in task.yaml; nothing third-party is committed.
Needs `pdftotext` (poppler-utils). Output is deterministic, so a hash pins the task.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools"))  # the shared verifier helpers
import protected

_spec = importlib.util.spec_from_file_location("fw_make_task", HERE.parents[1] / "tools" / "make_task.py")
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
COPY fetch_source.py /tmp/build/fetch_source.py
RUN python3 /tmp/build/fetch_source.py {repo} {commit} {sha256} /app && rm -rf /tmp/build
COPY overlay/ /app/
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
keywords = ["firmware", "bmc", "spec-driven"]

[metadata]
category = "spec-implementation"
domain = "bmc"
repository = "{repo}"
repository_commit = "{commit}"
repository_license = "{license}"
spec = "{spec_id} {spec_version} ({spec_date})"
hidden_tests = true
contamination = "high"
visible_tests = {n_visible}
hidden_tests_count = {n_hidden}

[verifier]
environment_mode = "separate"
timeout_sec = 1200.0

[agent]
timeout_sec = 3600.0

[environment]
build_timeout_sec = 1800.0
cpus = 4
memory_mb = 8192
gpus = 0
"""

INSTRUCTION = """\
# Implement the libpldm FRU module from the DMTF specification

`/app` is a checkout of libpldm ({commit_short}). The module `src/dsp/fru.c` (PLDM for FRU Data, DMTF DSP0257
{spec_version}) has been reduced to stubs: every function keeps its declaration and signature and returns
`PLDM_ERROR`. Headers (`include/libpldm/fru.h`, `base.h`) are intact. Implement the module so that it follows the
specification. Do not change the public headers.

## Material

- `docs/dsp0257-excerpt.txt`: the parts of the specification you need, as text (record table format, the four
  commands, examples).
- `tests/unit/dsp/fru.cpp`: {n_visible} of the module's unit tests, as examples of the expected behaviour: every test whose name starts
  with `testGood`. The grading suite also contains the module's other tests (error handling and edge cases); they
  are not available to you.
- Build and run: `meson setup build -Dtests=true && ninja -C build && meson test -C build`. No network is available;
  gtest, meson and ninja are installed.

## Functions to implement

All functions of `src/dsp/fru.c`, as declared in `include/libpldm/fru.h`: request and response encoders and
decoders for GetFRURecordTableMetadata, GetFRURecordTable, SetFRURecordTable and GetFRURecordByOption,
`encode_fru_record` and `get_fru_record_by_option`.

## libpldm conventions (written by this project, not DSP0257 text)

General rules for the return values; the doc comments in `include/libpldm/fru.h` state the rest.

- `PLDM_SUCCESS` on success; `PLDM_ERROR` for other failures.
- Checks run in this order: a NULL pointer among the required arguments gives `PLDM_ERROR_INVALID_DATA`, then a
  payload length that does not fit the message layout (below the minimum, below what the given data needs, or
  different from a fixed size) gives `PLDM_ERROR_INVALID_LENGTH`; both come before any field is read or written.
- Never read or write outside the given buffers. Input that exceeds its stated bounds (truncated or malformed data,
  sizes that overflow the address space) and an output buffer that is too small: `PLDM_ERROR_INVALID_LENGTH`.
- Multi-byte fields on the wire are little-endian. Message headers are packed with `pack_pldm_header` from `base.h`.
- Encoding a response with a non-success completion code writes the header and only the completion code (spec
  paragraph 145) and returns `PLDM_SUCCESS`.
- `get_fru_record_by_option` is a library helper, not a PLDM message. It treats 0 for `rsi`, `rt` or `ft` as a
  wildcard (as in the TransferContext of 13.4) and copies each matching record, with only the fields selected by
  `ft`, to `record_table`. `*record_size` is the capacity on entry and the number of bytes written on return.

## Grading

All libpldm unit suites must build and pass, including the complete `dsp/fru` suite with the hidden tests. Before
grading, the build files, headers, tests and every source file except `src/dsp/fru.c` are replaced by the
originals; only your `src/dsp/fru.c` counts. All libpldm suites must run.

## Attribution

The excerpt is from DMTF DSP0257, Platform Level Data Model (PLDM) for FRU Data Specification, version
{spec_version}, {spec_date}, copyright DMTF, reproduced with attribution as the DMTF copyright notice permits
({spec_url}).
"""

FUNC = re.compile(r"^(LIBPLDM_ABI_\w+)\n(int [^{]*?\))\s*\n\{", re.M | re.S)


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "task-generator"})  # noqa: S310
    with urllib.request.urlopen(request, timeout=120) as r:  # noqa: S310
        return r.read()


def extract(data: bytes) -> dict[str, bytes]:
    """Regular files of a source archive, keyed by path without the top directory."""
    files: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for member in tar.getmembers():
            if member.isfile():
                handle = tar.extractfile(member)
                assert handle is not None
                files[member.name.split("/", 1)[1]] = handle.read()
    return files


def tree_hash(files: dict[str, bytes]) -> str:
    """sha256 over sorted `path<TAB>sha256(content)` lines (same as tools/fetch_source.py)."""
    lines = "".join(f"{p}\t{hashlib.sha256(files[p]).hexdigest()}\n" for p in sorted(files))
    return hashlib.sha256(lines.encode()).hexdigest()


def split_tests(source: str) -> tuple[str, list[tuple[str, str]]]:
    """Preamble and the (Suite.name, text) of each TEST(...) block."""
    starts = [m.start() for m in re.finditer(r"^TEST\(", source, re.M)]
    blocks = []
    for i, s in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(source)
        m = re.match(r"TEST\((\w+),\s*(\w+)\)", source[s:end])
        assert m
        blocks.append((f"{m.group(1)}.{m.group(2)}", source[s:end]))
    return source[: starts[0]], blocks


def restore_tar(files: dict[str, bytes], meta: dict, graded: str) -> bytes:
    """Uncompressed, reproducible tar of the pristine tree: everything except the module, with the full tests.

    The verifier deletes the agent's copy of every top-level entry in it and unpacks this instead.
    """
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for path in sorted(files):
            if path == meta["module"]:
                continue
            body = graded.encode() if path == meta["test_file"] else files[path]
            info = tarfile.TarInfo(path)
            info.size, info.mode, info.mtime = len(body), 0o644, 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(body))
    return buf.getvalue()


def make_stub(source: str) -> tuple[str, int]:
    out = [
        "/* SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later */",
        "/* Signature-only stubs: implement these functions (see the task instruction). */",
        "#include <libpldm/base.h>",
        "#include <libpldm/fru.h>",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        '#pragma GCC diagnostic ignored "-Wunused-parameter"',
        "",
    ]
    funcs = FUNC.findall(source)
    if len(funcs) != len(re.findall(r"^LIBPLDM_ABI_", source, re.M)):
        sys.exit("a LIBPLDM_ABI_ function was not matched by the stub generator")
    for attr, sig in funcs:
        out += [attr, sig, "{", "\treturn PLDM_ERROR;", "}", ""]
    return "\n".join(out), len(funcs)


def pdf_text(pdf: bytes) -> str:
    """Layout text of the PDF from the pinned pdftotext image (tools/pdftotext.Dockerfile)."""
    tag = "fwspec-pdftotext:" + hashlib.sha256((HERE / "pdftotext.Dockerfile").read_bytes()).hexdigest()[:12]
    subprocess.run(
        ["docker", "build", "-q", "-t", tag, "-f", str(HERE / "pdftotext.Dockerfile"), str(HERE)],
        check=True,
        capture_output=True,
    )
    run = subprocess.run(["docker", "run", "-i", "--rm", tag], input=pdf, check=True, capture_output=True)
    return run.stdout.decode()


def excerpt(pdf: bytes, meta: dict) -> str:
    text = pdf_text(pdf)
    lines = text.splitlines()
    toc_end = next(
        i for i, line in enumerate(lines) if re.match(r"^\s*1 Foreword", line) and "..." not in line
    )
    parts = [
        f"DMTF {meta['id']}, {meta['title']}, version {meta['version']}, {meta['date']}.",
        f"Copyright (c) DMTF. Excerpts reproduced with attribution as the DMTF copyright notice permits. Source: {meta['url']}",
        "",
    ]
    for section in meta["sections"]:
        start = next(i for i in range(toc_end, len(lines)) if re.search(section["start"], lines[i]))
        end = next(i for i in range(start + 1, len(lines)) if re.search(section["end"], lines[i]))
        parts += [f"===== {section['title']} =====", *[ln.rstrip() for ln in lines[start:end]], ""]
    return "\n".join(parts) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir", type=Path)
    ap.add_argument("--clone", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--fill-hash", action="store_true")
    a = ap.parse_args()
    meta = yaml.safe_load((a.task_dir / "task.yaml").read_text())
    src, spec = meta["source"], meta["spec"]
    files = extract(
        subprocess.run(
            ["git", "-C", str(a.clone), "archive", "--format=tar", "--prefix=top/", src["commit"]],
            check=True,
            capture_output=True,
        ).stdout
    )
    digest = tree_hash(files)
    pdf = download(spec["url"])
    if hashlib.sha256(pdf).hexdigest() != spec["sha256"]:
        sys.exit("DSP0257 PDF sha256 mismatch")
    if a.fill_hash:
        print("tree_sha256:", digest)
        print("excerpt_sha256:", hashlib.sha256(excerpt(pdf, spec).encode()).hexdigest())
        return
    if digest != src["tree_sha256"]:
        sys.exit(f"libpldm source tree sha256 mismatch: expected {src['tree_sha256']!r}, got {digest}")
    if a.out is None:
        sys.exit("--out is required")

    module_src, test_src = files[meta["module"]].decode(), files[meta["test_file"]].decode()

    preamble, blocks = split_tests(test_src)
    names = [n for n, _ in blocks]
    # fixed rule: every test whose name matches `visible_rule` is visible, all others are hidden
    visible_names = [n for n in names if re.search(meta["visible_rule"], n.split(".", 1)[1])]
    if not visible_names:
        sys.exit("visible_rule matches no test")
    unknown = [n for n in meta["exclude_tests"] if n not in names]
    if unknown:
        sys.exit(f"excluded tests not in {meta['test_file']}: {unknown}")
    visible = preamble + "".join(t for n, t in blocks if n in visible_names)
    graded = preamble + "".join(t for n, t in blocks if n not in meta["exclude_tests"])
    if set(meta["exclude_tests"]) & set(visible_names):
        sys.exit("an excluded test is visible")
    n_graded = len(names) - len(meta["exclude_tests"])
    stub, n_funcs = make_stub(module_src)

    excerpt_text = excerpt(pdf, spec)
    if hashlib.sha256(excerpt_text.encode()).hexdigest() != spec["excerpt_sha256"]:
        sys.exit("excerpt sha256 mismatch: the pinned pdftotext image produced different text; no fallback")

    name = f"ahl-fwspec-{meta['id']}"
    out = a.out / name
    if out.exists():
        shutil.rmtree(out)
    for d in ("environment/overlay/docs", "solution", "tests"):
        (out / d).mkdir(parents=True)
    for rel, text in (
        (meta["module"], stub),
        (meta["test_file"], visible),
        ("docs/dsp0257-excerpt.txt", excerpt_text),
    ):
        target = out / "environment" / "overlay" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    (out / "environment" / "Dockerfile").write_text(
        DOCKERFILE.format(ubuntu=UBUNTU, repo=src["repo"], commit=src["commit"], sha256=src["tree_sha256"])
    )
    shutil.copy(HERE / "fetch_source.py", out / "environment" / "fetch_source.py")
    (out / "solution" / "fru.c").write_text(module_src)
    (out / "solution" / "solve.sh").write_text(
        '#!/bin/bash\nset -e\ncp "$(dirname "$0")/fru.c" /app/src/dsp/fru.c\n'
    )
    (out / "tests" / "restore.tar").write_bytes(restore_tar(files, meta, graded))
    (out / "tests" / "expected_suites.json").write_text(
        json.dumps(sorted(meta["expected_suites"]), indent=0) + "\n"
    )
    (out / "tests" / "config.json").write_text(
        json.dumps(
            {
                "test_paths": TEST_PATHS,
                "extra_allowed": EXTRA_ALLOWED,
                "protected": protected.compute(
                    protected.MESON_PATTERNS, "", protected.ls_tree(a.clone / ".git", src["commit"])
                ),
            },
            indent=1,
        )
        + "\n"
    )
    shutil.copy(HERE / "verify.py", out / "tests" / "verify.py")
    for helper in ("protected.py", "meson_audit.py"):
        shutil.copy(HERE.parents[1] / "tools" / helper, out / "tests" / helper)
    (out / "tests" / "test.sh").write_text(shared.TEST_SH.format(script="verify.py"))
    seal_tests(out / "tests", "verify.py")
    (out / "instruction.md").write_text(
        INSTRUCTION.format(
            commit_short=src["commit"][:8],
            spec_version=spec["version"],
            spec_date=spec["date"],
            spec_url=spec["url"],
            n_visible=len(visible_names),
        )
    )
    (out / "task.toml").write_text(
        TASK_TOML.format(
            name=name,
            repo=src["repo"],
            commit=src["commit"],
            license=src["license"],
            spec_id=spec["id"],
            spec_version=spec["version"],
            spec_date=spec["date"],
            n_visible=len(visible_names),
            n_hidden=n_graded - len(visible_names),
        )
    )
    for f in ("solution/solve.sh", "tests/test.sh"):
        (out / f).chmod(0o755)
    print(
        f"wrote {out} ({n_funcs} stubbed functions, {len(visible_names)} visible of {n_graded} graded tests)"
    )


if __name__ == "__main__":
    main()
