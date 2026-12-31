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
    result = load().run_shell(["sleep", "5"], tmp_path, 1)
    assert (result.returncode, result.stdout, result.stderr) == (124, "", "timeout")
    # the F2P check requires exit 0 and the PASSED line, so a timed-out case cannot pass
    assert result.returncode != 0 and "[  PASSED  ] 1 test" not in result.stdout


def test_normal_command_passes_through(tmp_path):
    result = load().run_shell(["echo", "hi"], tmp_path, 5)
    assert (result.returncode, result.stdout) == (0, "hi\n")
