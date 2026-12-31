"""Build entry points and tooling of the host-built stacks are protected; plan parsing of real build lines."""

import re
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "benchmarks/firmware/tools"
sys.path.insert(0, str(TOOLS))
import make_edk2_task  # noqa: E402
import plan_rebuild  # noqa: E402
import protected  # noqa: E402


def protected_path(stack: str, path: str) -> bool:
    return any(re.search(p, path) for p in make_edk2_task.PROTECTED[stack])


@pytest.mark.parametrize("stack", ["edk2-host", "coreboot-host", "uboot-sandbox"])
@pytest.mark.parametrize("name", ["makefile", "Makefile", "GNUmakefile"])
def test_every_name_make_reads_is_protected(stack, name):
    """GNU make reads `makefile` before `Makefile`: an added one would replace the whole build."""
    assert protected_path(stack, name)
    assert protected_path(stack, f"lib/{name}")


@pytest.mark.parametrize(
    ("stack", "path"),
    [
        ("coreboot-host", "util/xcompile/xcompile"),
        ("coreboot-host", "util/genbuild_h/genbuild_h.sh"),
        ("uboot-sandbox", "scripts/setlocalversion"),
        ("uboot-sandbox", "tools/binman/binman"),
        ("uboot-sandbox", "localversion-x"),
    ],
)
def test_scripts_the_build_runs_are_protected(stack, path):
    assert protected_path(stack, path)


@pytest.mark.parametrize(
    ("stack", "path"),
    [
        ("coreboot-host", "src/lib/string.c"),
        ("uboot-sandbox", "lib/lmb.c"),
        ("uboot-sandbox", "tools/mkimage.c"),
    ],
)
def test_ordinary_sources_stay_editable(stack, path):
    assert not protected_path(stack, path)


def test_both_spellings_of_the_cmocka_rpath_pass_and_no_other_path():
    for sep in ",=":
        assert plan_rebuild.flag_problems(["gcc", f"-Wl,-rpath{sep}/opt/cmocka/src"]) == []
        assert plan_rebuild.flag_problems(["gcc", f"-Wl,-rpath{sep}/opt/evil"])


def test_gitlinks_and_github_files_are_not_pinned():
    files = {"util/tool": ["160000", "a"], "util/x.sh": ["100755", "b"], "lib/.github/x.sh": ["100755", "c"]}
    out = protected.compute(make_edk2_task.PROTECTED["coreboot-host"], "", files)
    assert out["files"] == {"util/x.sh": ["100755", "b"]}


def counted_failures(status: int, output: str) -> bool:
    source = (TOOLS / "verify_uboot.py").read_text()
    body = source[source.index("def counted_failures") : source.index("results: dict[str, str] = {}\nfor")]
    scope: dict = {"re": re}
    exec(body, scope)  # noqa: S102 (the verifier runs at import, so only this function is loaded)
    return scope["counted_failures"](status, output)


def test_a_failing_ut_run_counts_only_when_complete_and_consistent():
    log = "Test 'host' failed 2 times\nTest 'usb' failed 1 times\n"
    log += "Tests run: 9, 5 ms, average: 1 ms, failures: 3\n"
    assert counted_failures(7, log)
    assert not counted_failures(-11, log)  # killed by a signal
    assert not counted_failures(124, log)  # timed out
    assert not counted_failures(1, log.replace("failures: 3", "failures: 4"))
    assert not counted_failures(1, log.split("Tests run")[0])  # cut off


@pytest.mark.parametrize(
    ("path", "restored"),
    [
        ("dts/bindings/cpu/zephyr,native-sim-cpu.yaml", True),
        ("boards/vendor/board/dts/bindings/new.yaml", True),
        ("yaml.py", True),
        ("soc/vendor/common/gen_image.py", True),
        ("drivers/i2s/i2s_sdl.c", False),
        ("boards/vendor/board/board.dts", False),
        ("samples/drivers/i2s/output/tests.yaml", False),
    ],
)
def test_zephyr_files_that_run_during_the_build_are_restored(path, restored):
    trusted = make_edk2_task.STACKS["zephyr-native-sim"]["trusted"]
    assert any(re.search(p, path) for p in trusted) == restored
