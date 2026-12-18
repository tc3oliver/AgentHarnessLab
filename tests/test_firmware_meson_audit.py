import importlib.util
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "meson_audit", ROOT / "benchmarks/firmware/tools/meson_audit.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

_TMP = Path(tempfile.mkdtemp())
APP = _TMP / "app"
ELF = APP / "build/test/t"
ELF.parent.mkdir(parents=True)
ELF.write_bytes(b"\x7fELF" + bytes(8))
BUILD = APP / "build"
TEST_RE = [re.compile(r"^test/")]
OWN = "test/t.p"
GOOD = (
    "g++-15  -o test/t test/t.p/a.cpp.o -Wl,--as-needed -Wl,--no-undefined '-Wl,-rpath,$ORIGIN/..' "
    "-Wl,--start-group libsdbusplus.so.1.0.0 /usr/lib/x86_64-linux-gnu/libgtest_main.a "
    "/usr/lib/x86_64-linux-gnu/libgtest.a /usr/lib/x86_64-linux-gnu/libsystemd.so -Wl,--end-group"
)


def no_main(_path):
    return False


def test_normal_link_line_is_accepted():
    problems, objects = audit.check_link_line(GOOD, BUILD, OWN, no_main)
    assert problems == []
    assert objects == [BUILD / "test/t.p/a.cpp.o"]


def test_build_library_defining_main_is_refused():
    problems, _ = audit.check_link_line(GOOD, BUILD, OWN, lambda p: p.name.startswith("libsdbusplus"))
    assert problems == ["build library defines main: libsdbusplus.so.1.0.0"]


def test_stand_in_static_library_from_an_overridden_dependency_is_refused():
    line = GOOD.replace("libsdbusplus.so.1.0.0", "libfakemain.a")
    problems, _ = audit.check_link_line(line, BUILD, OWN, lambda p: p.name == "libfakemain.a")
    assert problems == ["build library defines main: libfakemain.a"]


def test_library_outside_build_and_system_dirs_is_refused():
    problems, _ = audit.check_link_line(GOOD + " /tmp/fake.a", BUILD, OWN, no_main)
    assert problems == ["library outside the system dirs: /tmp/fake.a"]
    problems, _ = audit.check_link_line(GOOD + " ../../tmp/fake.a", BUILD, OWN, no_main)
    assert problems == ["library outside the build dir: ../../tmp/fake.a"]


def test_unknown_link_flags_are_refused():
    for flag in ("-Wl,--defsym=main=0", "-Wl,-e,evil", "-nostartfiles", "-Wl,--wrap=main"):
        problems, _ = audit.check_link_line(GOOD + f" {flag}", BUILD, OWN, no_main)
        assert problems == [f"unknown link flag {flag}"]


def test_object_from_another_directory_is_refused():
    line = GOOD.replace("test/t.p/a.cpp.o", "other.p/a.cpp.o")
    problems, _ = audit.check_link_line(line, BUILD, OWN, no_main)
    assert problems == ["object outside test/t.p: other.p/a.cpp.o"]


def test_two_targets_with_one_output_name_refuse():
    targets = [
        {"type": "executable", "filename": [str(ELF)]},
        {"type": "custom", "filename": ["/app/build/other/t"]},
    ]
    target, why = audit.resolve_target(targets, "t")
    assert target is None and why == "2 targets produce t"


def test_same_named_non_executable_target_refuses():
    target, why = audit.resolve_target([{"type": "custom", "filename": ["/app/build/t"]}], "t")
    assert target is None and "not an executable" in why


def test_single_executable_target_returns_its_exact_path():
    targets = [
        {"type": "executable", "filename": [str(ELF)]},
        {"type": "executable", "filename": ["/x/u"]},
    ]
    target, path = audit.resolve_target(targets, "t")
    assert target is targets[0] and path == str(ELF)


def run_with(link: str, compile_line: str, deps: str = ""):
    def run(cmd, _timeout):
        if "-t commands" in cmd:
            return subprocess.CompletedProcess(cmd, 0, compile_line + "\n" + link + "\n", "")
        return subprocess.CompletedProcess(cmd, 0, deps, "")

    return run


COMPILE = "g++-15 -Itest -DGTEST_HAS_PTHREAD=1 -o test/t.p/a.cpp.o -c ../test/a.cpp"
TARGET = {"type": "executable", "filename": [str(ELF)]}


def audit_it(link, compile_line=COMPILE, deps="", nm=no_main):
    return audit.audit_executable(TARGET, str(ELF), APP, TEST_RE, run_with(link, compile_line, deps), nm)


def test_clean_target_has_no_problems():
    assert audit_it(GOOD) == []


def test_object_with_main_from_a_non_test_source_is_refused():
    compile_line = COMPILE.replace("../test/a.cpp", "../src/a.cpp")
    problems = audit_it(GOOD, compile_line, nm=lambda p: p.name == "a.cpp.o")
    assert problems == ["test/t.p/a.cpp.o defines main but is not compiled from a test file"]


def test_test_object_may_define_its_own_main():
    assert audit_it(GOOD, nm=lambda p: p.name == "a.cpp.o") == []


def test_forged_gtest_macros_and_headers_are_refused():
    forged = COMPILE.replace("-DGTEST_HAS_PTHREAD=1", "'-DTEST(a,b)=void f()'")
    assert audit_it(GOOD, forged) == ["test/t.p/a.cpp.o compiled with -DTEST(a,b)=void f()"]
    assert audit_it(GOOD, COMPILE.replace("-Itest", "-include /tmp/x.h")) == [
        "test/t.p/a.cpp.o compiled with -include"
    ]
    assert audit_it(GOOD, deps="/app/include/gtest/gtest.h\n") == [
        "test/t.p/a.cpp.o includes /app/include/gtest/gtest.h instead of the system header"
    ]
    assert audit_it(GOOD, deps="/usr/include/gtest/gtest.h\n") == []


def test_target_without_ninja_commands_is_refused():
    def run(cmd, _timeout):
        return subprocess.CompletedProcess(cmd, 1, "", "")

    assert audit.audit_executable(TARGET, str(ELF), APP, TEST_RE, run, no_main) == [
        "ninja gives no commands for test/t"
    ]


def test_sources_ok_needs_test_sources_or_test_meson_file():
    t = {
        "target_sources": [{"sources": [str(APP / "test/a.cpp")]}],
        "defined_in": str(APP / "meson.build"),
    }
    assert audit.sources_ok(t, APP, TEST_RE)
    t = {
        "target_sources": [{"sources": [str(APP / "src/a.cpp")]}],
        "defined_in": str(APP / "meson.build"),
    }
    assert not audit.sources_ok(t, APP, TEST_RE)
    t["defined_in"] = str(APP / "test/meson.build")
    assert audit.sources_ok(t, APP, TEST_RE)


def test_build_library_linked_by_name_from_a_build_dir_defining_main_is_refused(tmp_path):
    (tmp_path / "libs").mkdir()
    (tmp_path / "libs/libfake.a").write_text("x")
    line = GOOD + " -Llibs -lfake"
    problems, _ = audit.check_link_line(line, tmp_path, OWN, lambda p: p.name == "libfake.a")
    assert problems == ["build library defines main: libfake.a"]
    problems, _ = audit.check_link_line(line, tmp_path, OWN, no_main)
    assert problems == []


def test_a_script_written_over_the_test_binary_is_refused(tmp_path):
    fake = tmp_path / "app/build/test/t"
    fake.parent.mkdir(parents=True)
    fake.write_text("#!/bin/sh\necho '[  PASSED  ] 1 test.'\n")
    problems = audit.audit_executable(
        TARGET, str(fake), tmp_path / "app", TEST_RE, run_with(GOOD, COMPILE), no_main
    )
    assert problems == ["test/t is not an ELF executable"]
