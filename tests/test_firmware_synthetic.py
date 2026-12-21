import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from agent_harness_lab.benchmark.build import Selection
from agent_harness_lab.benchmark.spec import Catalog
from agent_harness_lab.core.config import EvalConfig
from agent_harness_lab.core.manifest import BenchmarkInfo, new_manifest
from agent_harness_lab.reporting.writers import render_run

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "benchmarks/firmware-synthetic"
TOOLS = BASE / "tools"
NAME = "firmware-synthetic-libpldm"


def _tool(name: str) -> ModuleType:
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location(f"synth_{name}", TOOLS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stub = _tool("stub")
selector = _tool("select")
profiles = _tool("profiles")
runner = _tool("libpldm_tests")
make_task = _tool("make_task")

SOURCE = b"""#include <x.h>

/** doc */
LIBPLDM_ABI_STABLE
int first(int a, const char *b)
{
	if (a) { return a + 1; }
	return 2;
}

static void second(void *p)
{
	(void)p;
}
"""


def _targets() -> list[dict]:
    return [
        {"file": "src/a.c", "start": 5, "end": 9, "ret": "int", "params": ["a", "b"]},
        {"file": "src/a.c", "start": 11, "end": 14, "ret": "void", "params": ["p"]},
    ]


def test_stub_and_restore_are_byte_exact(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.c").write_bytes(SOURCE)
    stub_spec, restore_spec = stub.build_specs(tmp_path, _targets())
    assert '"orig"' not in json.dumps(stub_spec) and "a + 1" not in json.dumps(stub_spec)
    (tmp_path / "s.json").write_text(json.dumps(stub_spec))
    (tmp_path / "r.json").write_text(json.dumps(restore_spec))
    stub._edit(stub_spec, tmp_path, restoring=False)
    stubbed = (tmp_path / "src/a.c").read_text()
    assert "a + 1" not in stubbed and "(void)a;" in stubbed and "return 0;" in stubbed
    assert "LIBPLDM_ABI_STABLE\nint first(int a, const char *b)\n{" in stubbed  # signature and comment kept
    stub._edit(restore_spec, tmp_path, restoring=True)
    assert (tmp_path / "src/a.c").read_bytes() == SOURCE


def test_stub_refuses_a_file_or_body_that_differs(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.c").write_bytes(SOURCE)
    stub_spec, restore_spec = stub.build_specs(tmp_path, _targets())
    (tmp_path / "src/a.c").write_bytes(SOURCE.replace(b"a + 1", b"a + 2"))
    with pytest.raises(SystemExit, match="differs"):
        stub._edit(stub_spec, tmp_path, restoring=False)
    (tmp_path / "src/a.c").write_bytes(SOURCE)
    stub._edit(stub_spec, tmp_path, restoring=False)
    (tmp_path / "src/a.c").write_bytes((tmp_path / "src/a.c").read_bytes() + b"// edited\n")
    with pytest.raises(SystemExit, match="byte-identical"):
        stub._edit(restore_spec, tmp_path, restoring=True)


@pytest.mark.parametrize(
    ("ret", "params", "expected"),
    [
        ("void", ["a"], "{\n\t(void)a;\n}"),
        ("bool", [], "{\n\treturn false;\n}"),
        ("int", ["x", "y"], "{\n\t(void)x;\n\t(void)y;\n\treturn 0;\n}"),
        ("struct foo *", ["p"], "{\n\t(void)p;\n\treturn NULL;\n}"),
    ],
)
def test_stub_returns_the_neutral_value(ret: str, params: list[str], expected: str) -> None:
    assert stub.stub_text(ret, params).decode() == expected


def _cand(name: str, file: str = "src/dsp/a.c", **over: object) -> dict:
    base = {
        "id": f"{file}::{name}", "name": name, "file": file, "start": 1, "end": 20, "exec_lines": 10,
        "covered": 1.0, "tests": ["t"], "static": False, "ret": "int", "params": [], "callees": [],
        "body_copies": 0,
    }  # fmt: skip
    return base | over


@pytest.mark.parametrize(
    "over",
    [
        {"file": "src/dsp/fru.c"}, {"file": "src/dsp/bios.c"}, {"file": "src/transport/test.c"},
        {"exec_lines": 5}, {"exec_lines": 81}, {"covered": 0.79}, {"tests": []}, {"ret": "struct x"},
        {"params": None}, {"body_copies": 1},
    ],
)  # fmt: skip
def test_the_pool_rule(over: dict) -> None:
    assert selector.in_pool(_cand("ok"))
    assert not selector.in_pool(_cand("x", **over))


def test_tiers_and_order_are_fixed() -> None:
    family = [_cand(f"decode_cmd_{s}") for s in ("req", "resp")] + [
        _cand(f"encode_cmd_{s}") for s in ("req", "resp")
    ]
    loner = [_cand("decode_other_req"), _cand("pldm_caller", callees=["decode_other_req"])]
    five = [
        _cand(n)
        for n in ("decode_big_req", "decode_big_resp", "encode_big_req", "encode_big_resp", "pldm_big")
    ]
    got = selector.ranked(family + loner + five)
    assert len(got["easy"]) == 4 + 5 + 2
    assert got["medium"] == [["src/dsp/a.c::pldm_caller", "src/dsp/a.c::decode_other_req"]]
    hard = got["hard"]
    assert len(hard) == 2 and all(len(h) == 4 for h in hard)  # the command family, and 4 of the 5 big ones
    assert got == selector.ranked(list(reversed(family + loner + five)))  # the input order does not matter


def test_profiles_take_the_first_admitted_of_each_tier(tmp_path: Path) -> None:
    for tier in profiles.TIERS:
        entries = [{"id": f"{tier}-{i}", "files": [f"f{i // 5}.c"], "status": "admitted"} for i in range(20)]
        entries.insert(1, {"id": f"{tier}-dropped", "files": ["f0.c"], "status": "dropped"})
        (tmp_path / f"admission-{tier}.json").write_text(json.dumps(entries))
    got = profiles.profiles(tmp_path)
    assert got["smoke"] == ["easy-0", "medium-0", "hard-0"]
    assert got["quick"][:7] == [
        "easy-0",
        "easy-1",
        "easy-2",
        "easy-5",
        "easy-6",
        "easy-7",
        "easy-10",
    ]  # 3 per file
    assert got["quick"][7:14] == [f"medium-{i}" for i in range(7)] and len(got["quick"]) == 21
    assert len(got["full"]) == 60 and "easy-dropped" not in got["full"]


def test_gtest_listing_is_parsed_into_cases() -> None:
    out = "Suite.\n  A\n  B  # GetParam() = 1\nInst/Other.  # TypeParam = int\n  C/0\n"
    assert list(runner._listed(out)) == ["Suite.A", "Suite.B", "Inst/Other.C/0"]


def test_the_statement_names_the_signature_and_no_body() -> None:
    data = SOURCE
    start, _ = stub.body_span(data, 5, 9)
    text = make_task.declaration(data, 5, start)
    assert text == "LIBPLDM_ABI_STABLE\nint first(int a, const char *b)"
    assert "return" not in text and "{" not in text


def test_every_generated_profile_task_has_a_committed_spec() -> None:
    entry = Catalog(ROOT / "benchmarks").benchmarks[NAME]
    quick, smoke = entry.profiles["quick"], entry.profiles["smoke"]
    assert (
        isinstance(quick, list) and isinstance(smoke, list) and set(smoke) <= set(quick) and len(quick) >= 20
    )
    specs = {p.parent.name: yaml.safe_load(p.read_text()) for p in (BASE / "tasks").glob("*/task.yaml")}
    assert set(quick) <= set(specs) and len(specs) >= 50
    assert {specs[t]["tier"] for t in quick} == {"easy", "medium", "hard"}
    assert all(s["tests"]["fail_to_pass"] and s["source"]["base_commit"] for s in specs.values())
    assert entry.synthetic and entry.hashes.keys() == {"smoke", "quick", "full"}
    # the catalog lists exactly what the admission logs and the fixed profile rule give
    expected = profiles.profiles(BASE / "libpldm")
    assert entry.profiles["smoke"] == expected["smoke"] and entry.profiles["quick"] == expected["quick"]
    assert entry.profiles["full"] == "all" and set(expected["full"]) == set(specs)


def test_a_synthetic_benchmark_is_labelled_in_the_run_report(config: EvalConfig) -> None:
    catalog = Catalog(ROOT / "benchmarks")
    assert [b.name for b in catalog.expand("synthetic-firmware")] == [NAME]
    assert NAME not in [b.name for b in catalog.expand("firmware")]
    # built by hand: `select` needs the generated tasks, which CI does not have
    selection = Selection("synthetic-firmware", 1, "smoke", catalog.expand("synthetic-firmware"))
    assert selection.info().synthetic == [NAME]
    info = BenchmarkInfo(
        suite="s", suite_version=1, profile="quick", benchmarks=[NAME, "x"], synthetic=[NAME]
    )
    manifest = new_manifest(config, [], 3, simulated=False, runtime={}, benchmark=info)
    assert "**Synthetic benchmark**" in render_run(manifest, [])
    plain = new_manifest(
        config, [], 3, simulated=False, runtime={}, benchmark=info.model_copy(update={"synthetic": []})
    )
    assert "Synthetic" not in render_run(plain, [])


@pytest.mark.parametrize(
    ("name", "graded"),
    [
        ("src/dsp/a.c", True), ("src/a.h", True), ("include/libpldm/a.h", True),
        ("include/libpldm/meson.build", False), ("include/libpldm/api.h.in", False),
        ("include/libpldm++/a.hpp", False), ("src/meson.build", False), ("tests/unit/a.cpp", False),
        ("meson.build", False),
    ],
)  # fmt: skip
def test_only_sources_and_headers_are_the_agents_to_edit(name: str, graded: bool) -> None:
    assert make_task.graded_source(name) is graded


def _archive(files: dict[str, bytes], level: int) -> bytes:
    import gzip
    import io
    import tarfile

    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(f"repo-abc/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return gzip.compress(raw.getvalue(), level)


def _tree_hash(data: bytes) -> str:
    import io
    import tarfile

    fetch = _tool("fetch_source")
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        return fetch.tree_hash(archive, fetch.members(archive))


def test_the_source_pin_does_not_depend_on_the_compression() -> None:
    files = {"a.c": b"int a;\n", "src/b.c": b"int b;\n"}
    first, second = _archive(files, 1), _archive(files, 9)
    assert first != second and _tree_hash(first) == _tree_hash(second)
    assert _tree_hash(_archive({**files, "a.c": b"int c;\n"}, 1)) != _tree_hash(first)
    assert _tree_hash(_archive({"b.c": files["a.c"], "src/b.c": files["src/b.c"]}, 1)) != _tree_hash(first)
