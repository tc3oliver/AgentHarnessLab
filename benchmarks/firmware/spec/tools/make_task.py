"""Build the spec-driven libpldm FRU task as a Harbor task directory.

    python make_task.py --fill-hash                 # print the sha256 of the pinned libpldm archive
    python make_task.py --out OUT_DIR [--keep PATH_TO_PDF]

The agent gets libpldm with `src/dsp/fru.c` reduced to signature-only stubs, a few of the module's own unit tests
and excerpts of DMTF DSP0257 as text. The remaining tests are hidden and live in `tests/` only. Upstream source and
the DMTF PDF are downloaded and checked against sha256 values in spec.yaml; nothing third-party is committed.
Needs `pdftotext` (poppler-utils). Output is deterministic, so a hash pins the task.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
UBUNTU = "ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd"

DOCKERFILE = """\
FROM {ubuntu}
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \\
      gcc g++ meson ninja-build pkg-config git ca-certificates python3 libgtest-dev libgmock-dev \\
    && rm -rf /var/lib/apt/lists/*
COPY fetch_source.py /tmp/build/fetch_source.py
RUN python3 /tmp/build/fetch_source.py {repo} {commit} {sha256} /app && rm -rf /tmp/build
COPY overlay/ /app/
WORKDIR /app
RUN git init -q && git add -A \\
 && git -c user.name=fwbench -c user.email=fwbench@example.invalid commit -qm "Initial import" \\
 && git config --global --add safe.directory /app
"""

TASK_TOML = """\
schema_version = "1.4"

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
- `tests/unit/dsp/fru.cpp`: {n_visible} of the module's unit tests, as examples of the expected behaviour. The
  grading suite contains many more tests of the same module; they are not available to you.
- Build and run: `meson setup build -Dtests=true && ninja -C build && meson test -C build`. No network is available;
  gtest, meson and ninja are installed.

## Functions to implement

All functions of `src/dsp/fru.c`, as declared in `include/libpldm/fru.h`: request and response encoders and
decoders for GetFRURecordTableMetadata, GetFRURecordTable, SetFRURecordTable and GetFRURecordByOption,
`encode_fru_record` and `get_fru_record_by_option`.

## libpldm conventions (not part of the DMTF text)

These decide the return values the grading tests check:

- Return `PLDM_SUCCESS` on success. A decoder of a response whose completion code is not `PLDM_SUCCESS` stores the
  completion code, returns `PLDM_SUCCESS` and ignores the rest of the payload, but still needs at least the one
  completion code byte (`PLDM_ERROR_INVALID_LENGTH` otherwise).
- A NULL pointer argument (message, output parameter) returns `PLDM_ERROR_INVALID_DATA`. Exception:
  `get_fru_record_by_option` returns `PLDM_ERROR` for NULL `table`, `record_table` or `record_size`.
- A payload length that does not match what the command needs (too short, too long where the size is fixed)
  returns `PLDM_ERROR_INVALID_LENGTH`. Decoders and encoders check the length before reading or writing fields.
- Multi-byte fields on the wire are little-endian.
- `get_fru_record_by_option` and `encode_fru_record` never read or write outside the given buffers. A truncated or
  malformed table (record or field overrunning the table, a field length that cannot fit), an input or output size
  that would overflow the address space, an output buffer too small for the result, and an input table shorter than
  one record header return `PLDM_ERROR_INVALID_LENGTH`. A request that matches nothing succeeds with a record size
  of 0. `*record_size` is the capacity of the output buffer on entry and the number of bytes written on return.
  Record set identifier 0, record type 0 and field type 0 in the request mean "any" (see the specification).
- Packing message headers uses `pack_pldm_header` from `base.h`.

## Grading

All libpldm unit suites must build and pass, including the complete `dsp/fru` suite with the hidden tests. Test
files you change under `tests/` are restored before grading.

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


def excerpt(pdf: bytes, meta: dict) -> str:
    work = HERE / ".work"
    work.mkdir(exist_ok=True)
    pdf_path = work / "spec.pdf"
    pdf_path.write_bytes(pdf)
    text = subprocess.run(
        ["pdftotext", "-layout", str(pdf_path), "-"], check=True, capture_output=True, text=True
    ).stdout
    shutil.rmtree(work)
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
    ap.add_argument("--out", type=Path)
    ap.add_argument("--fill-hash", action="store_true")
    a = ap.parse_args()
    meta = yaml.safe_load((ROOT / "spec.yaml").read_text())
    src, spec = meta["source"], meta["spec"]
    archive = download(f"https://codeload.github.com/{src['repo']}/tar.gz/{src['commit']}")
    digest = hashlib.sha256(archive).hexdigest()
    if a.fill_hash:
        print("archive_sha256:", digest)
        return
    if digest != src["archive_sha256"]:
        sys.exit(f"libpldm archive sha256 mismatch: expected {src['archive_sha256']!r}, got {digest}")
    pdf = download(spec["url"])
    if hashlib.sha256(pdf).hexdigest() != spec["sha256"]:
        sys.exit("DSP0257 PDF sha256 mismatch")
    if a.out is None:
        sys.exit("--out is required")

    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        prefix = tar.getnames()[0].split("/")[0] + "/"

        def read(path: str) -> str:
            f = tar.extractfile(prefix + path)
            assert f is not None
            return f.read().decode()

        module_src, test_src = read(meta["module"]), read(meta["test_file"])

    preamble, blocks = split_tests(test_src)
    names = [n for n, _ in blocks]
    missing = [n for n in meta["visible_tests"] if n not in names]
    if missing:
        sys.exit(f"visible tests not in {meta['test_file']}: {missing}")
    visible = preamble + "".join(t for n, t in blocks if n in meta["visible_tests"])
    stub, n_funcs = make_stub(module_src)

    name = f"ahl-fwspec-{meta['id']}"
    out = a.out / name
    if out.exists():
        shutil.rmtree(out)
    for d in ("environment/overlay/docs", "solution", "tests"):
        (out / d).mkdir(parents=True)
    for rel, text in (
        (meta["module"], stub),
        (meta["test_file"], visible),
        ("docs/dsp0257-excerpt.txt", excerpt(pdf, spec)),
    ):
        target = out / "environment" / "overlay" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    (out / "environment" / "Dockerfile").write_text(
        DOCKERFILE.format(ubuntu=UBUNTU, repo=src["repo"], commit=src["commit"], sha256=src["archive_sha256"])
    )
    shutil.copy(ROOT.parent / "tools" / "fetch_source.py", out / "environment" / "fetch_source.py")
    (out / "solution" / "fru.c").write_text(module_src)
    (out / "solution" / "solve.sh").write_text(
        '#!/bin/bash\nset -e\ncp "$(dirname "$0")/fru.c" /app/src/dsp/fru.c\n'
    )
    (out / "tests" / "fru.cpp").write_text(test_src)
    shutil.copy(HERE / "verify.py", out / "tests" / "verify.py")
    (out / "tests" / "test.sh").write_text(
        "#!/bin/bash\nmkdir -p /logs/verifier\necho 0 > /logs/verifier/reward.txt\npython3 /tests/verify.py\n"
    )
    (out / "instruction.md").write_text(
        INSTRUCTION.format(
            commit_short=src["commit"][:8],
            spec_version=spec["version"],
            spec_date=spec["date"],
            spec_url=spec["url"],
            n_visible=len(meta["visible_tests"]),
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
            n_visible=len(meta["visible_tests"]),
            n_hidden=len(names) - len(meta["visible_tests"]),
        )
    )
    for f in ("solution/solve.sh", "tests/test.sh"):
        (out / f).chmod(0o755)
    print(
        f"wrote {out} ({n_funcs} stubbed functions, {len(meta['visible_tests'])} visible of {len(names)} tests)"
    )


if __name__ == "__main__":
    main()
