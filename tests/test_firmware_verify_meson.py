import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_RE = [re.compile(r"^test/")]


def load():
    spec = importlib.util.spec_from_file_location(
        "fw_verify_meson", ROOT / "benchmarks/firmware/tools/verify_meson.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_binary(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return path


def target(app: Path, binary: str, sources: list[str], *, kind: str = "executable", sub: str = "test"):
    return {
        "type": kind,
        "filename": [str(app / "build" / sub / binary)],
        "defined_in": str(app / "test/meson.build"),
        "target_sources": [{"sources": [str(app / s) for s in sources]}],
    }


def test_picks_the_introspected_path_not_a_same_named_file(tmp_path):
    module = load()
    real = make_binary(tmp_path / "build/test/foo_test")
    make_binary(tmp_path / "build/decoy/foo_test")  # a file with the same name from another target
    decoy = target(tmp_path, "foo_test", ["gen/fake.cpp"], kind="custom", sub="decoy")
    path, why = module.pick_f2p_target(
        [decoy, target(tmp_path, "foo_test", ["test/foo_test.cpp"])], "foo_test", tmp_path, TEST_RE
    )
    assert (path, why) == (real, "")


def test_two_executable_targets_with_one_name_are_refused(tmp_path):
    module = load()
    make_binary(tmp_path / "build/test/foo_test")
    make_binary(tmp_path / "build/decoy/foo_test")
    targets = [
        target(tmp_path, "foo_test", ["test/foo_test.cpp"]),
        target(tmp_path, "foo_test", ["test/foo_test.cpp"], sub="decoy"),
    ]
    path, why = module.pick_f2p_target(targets, "foo_test", tmp_path, TEST_RE)
    assert path is None and "expected exactly one" in why


def test_executable_built_from_non_test_sources_is_refused_unless_defined_in_a_test_meson_file(tmp_path):
    module = load()
    make_binary(tmp_path / "build/test/foo_test")
    stand_in = target(tmp_path, "foo_test", ["src/fake.cpp"])
    stand_in["defined_in"] = str(tmp_path / "meson.build")  # root meson.build is the agent's
    path, why = module.pick_f2p_target([stand_in], "foo_test", tmp_path, TEST_RE)
    assert path is None and "not built from files under the test paths" in why
    linked = target(tmp_path, "foo_test", ["test/foo_test.cpp", "src/lib.cpp"])  # defined in test/meson.build
    path, _ = module.pick_f2p_target([linked], "foo_test", tmp_path, TEST_RE)
    assert path == tmp_path / "build/test/foo_test"


REPORT = (
    '<testsuites><testsuite name="S"><testcase name="C" status="run" classname="S"{body}/>'
    "</testsuite></testsuites>"
)


def test_gtest_xml_must_list_the_case_as_run_without_failure():
    module = load()
    ok = REPORT.format(body="")
    assert module.gtest_xml_passed(ok, "S.C")
    assert not module.gtest_xml_passed(ok, "S.Other")  # an early exit leaves no entry for the case
    assert not module.gtest_xml_passed("<testsuites/>", "S.C")
    assert not module.gtest_xml_passed("not xml", "S.C")
    failed = (
        '<testsuites><testsuite name="S"><testcase name="C" status="run" classname="S">'
        '<failure message="x"/></testcase></testsuite></testsuites>'
    )
    assert not module.gtest_xml_passed(failed, "S.C")
    skipped = REPORT.format(body="").replace('status="run"', 'status="notrun"')
    assert not module.gtest_xml_passed(skipped, "S.C")


def test_timeout_is_a_failed_command_not_a_crash(tmp_path):
    result = load().run_shell("sleep 5", tmp_path, 1)
    assert (result.returncode, result.stdout, result.stderr) == (124, "", "timeout")
    # the F2P check requires exit 0 and the PASSED line, so a timed-out case cannot pass
    assert result.returncode != 0 and "[  PASSED  ] 1 test" not in result.stdout


def test_normal_command_passes_through(tmp_path):
    result = load().run_shell("echo hi", tmp_path, 5)
    assert (result.returncode, result.stdout) == (0, "hi\n")
