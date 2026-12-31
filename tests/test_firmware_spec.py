"""Spec-driven firmware task: test splitting, stub generation and the catalog entry."""

import importlib.util
from pathlib import Path

import pytest
import yaml
from conftest import ROOT

from agent_harness_lab.benchmark.spec import Catalog

SPEC_DIR = ROOT / "benchmarks/firmware/spec"
_spec = importlib.util.spec_from_file_location("fwspec_make_task", SPEC_DIR / "tools/make_task.py")
assert _spec and _spec.loader
make_task = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_task)

CPP = """#include <gtest/gtest.h>
static int helper() { return 1; }

TEST(A, one)
{
    EXPECT_EQ(helper(), 1);
}

TEST(A, two)
{
    EXPECT_EQ(1, 1);
}

TEST(B, three)
{
}
"""

C = """int static_helper(void);

LIBPLDM_ABI_STABLE
int encode_x(uint8_t a,
         struct pldm_msg *msg)
{
    return 0;
}

LIBPLDM_ABI_DEPRECATED_UNSAFE
int decode_y(const struct pldm_msg *msg,
         size_t len)

{
    return 1;
}

static int helper(void)
{
    return 2;
}
"""


def test_split_tests_keeps_the_preamble_and_every_block():
    preamble, blocks = make_task.split_tests(CPP)
    assert "helper()" in preamble and "TEST(" not in preamble
    assert [n for n, _ in blocks] == ["A.one", "A.two", "B.three"]
    assert "".join(t for _, t in blocks) == CPP[len(preamble) :]


def test_stub_keeps_signatures_and_drops_bodies_and_helpers():
    stub, count = make_task.make_stub(C)
    assert count == 2
    assert "encode_x(uint8_t a,\n" in stub and "struct pldm_msg *msg)\n{" in stub
    assert "LIBPLDM_ABI_DEPRECATED_UNSAFE\nint decode_y" in stub  # also with a blank line before the brace
    assert stub.count("return PLDM_ERROR;") == 2
    assert "return 0;" not in stub and "helper" not in stub


def test_stub_generation_refuses_an_unmatched_function():
    with pytest.raises(SystemExit):
        make_task.make_stub("LIBPLDM_ABI_STABLE\nvoid not_an_int(void)\n{\n}\n")


def test_catalog_entry_and_pins():
    meta = yaml.safe_load((SPEC_DIR / "tasks/libpldm-fru/task.yaml").read_text())
    assert len(meta["source"]["commit"]) == 40 and len(meta["source"]["tree_sha256"]) == 64
    assert len(meta["spec"]["sha256"]) == 64 and meta["spec"]["version"] == "2.0.0"
    assert meta["visible_rule"] == "^testGood"
    assert (
        len(set(meta["expected_suites"])) == len(meta["expected_suites"])
        and "dsp/fru" in meta["expected_suites"]
    )
    assert len(meta["spec"]["excerpt_sha256"]) == 64
    assert not any(t.split(".", 1)[1].startswith("testGood") for t in meta["exclude_tests"])
    catalog = Catalog(ROOT / "benchmarks")
    entry = catalog.benchmarks["firmware-spec"]
    assert entry.domain == "bmc" and "contamination" in entry.notes.lower()
    assert entry.profiles["quick"] == [f"ahl-fwspec-{meta['id']}"]
    assert "firmware-spec" in [b.name for b in catalog.expand("bmc")]
    assert Path(ROOT / entry.dataset).is_file()
    step = entry.prepare[0]
    assert (ROOT / step.generator).is_file()
    assert [p.name for p in ROOT.glob(step.tasks)] == [meta["id"]]


def test_tree_hash_matches_the_hash_the_image_computes_and_ignores_compression():
    import gzip
    import io
    import tarfile

    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        for name, body in (("top/b.txt", b"2"), ("top/a/x.txt", b"1")):
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
    fast, best = gzip.compress(raw.getvalue(), 1), gzip.compress(raw.getvalue(), 9, mtime=3)
    assert fast != best
    files = make_task.extract(fast)
    assert files == make_task.extract(best) == {"b.txt": b"2", "a/x.txt": b"1"}
    expected = make_task.tree_hash(files)
    fetch = (SPEC_DIR / "tools/fetch_source.py").read_text()
    # the image-side script hashes the same path-and-content lines
    assert "sorted(members" in fetch and "\\t" in fetch
    assert expected == make_task.tree_hash(dict(reversed(files.items())))


def test_restore_tar_has_everything_but_the_module_and_is_reproducible():
    import io
    import tarfile

    meta = {"module": "src/m.c", "test_file": "tests/t.cpp"}
    files = {"src/m.c": b"module", "src/o.c": b"other", "tests/t.cpp": b"visible", "meson.build": b"mb"}
    first = make_task.restore_tar(files, meta, "graded")
    assert first == make_task.restore_tar(dict(reversed(files.items())), meta, "graded")
    with tarfile.open(fileobj=io.BytesIO(first)) as tar:
        got = {m.name: tar.extractfile(m).read() for m in tar.getmembers()}  # type: ignore[union-attr]
    assert got == {"meson.build": b"mb", "src/o.c": b"other", "tests/t.cpp": b"graded"}
