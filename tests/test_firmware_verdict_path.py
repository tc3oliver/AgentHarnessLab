"""The libpldm verifiers take verdicts from the exit status of a test the verifier runs as the test user."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VERIFIERS = [
    ROOT / "benchmarks/firmware/spec/tools/verify.py",
    ROOT / "benchmarks/firmware-synthetic/tools/verify.py",
]


def _code(path: Path) -> str:
    """Source without comment lines and docstrings' prose: only what runs."""
    return "\n".join(
        ln for ln in path.read_text().split('"""', 2)[-1].splitlines() if not ln.lstrip().startswith("#")
    )


@pytest.mark.parametrize("path", VERIFIERS, ids=lambda p: p.parent.parent.name)
def test_verdict_comes_from_the_tester(path: Path) -> None:
    text = _code(path)
    assert "protected.run_tester" in text or "protected.run_meson_test" in text
    for banned in ("meson-logs", "cases.json", "libpldm_tests", "meson test", "testlog"):
        assert banned not in text, banned


@pytest.mark.parametrize("path", VERIFIERS, ids=lambda p: p.parent.parent.name)
def test_nothing_after_the_tests_is_read_from_the_build_user(path: Path) -> None:
    text = path.read_text()
    assert 'lock_tree(APP / "build")' in text  # meson-logs included: no skip
    assert "skip=" not in text
    assert not re.search(r"\(APP\s*/\s*[^)]*\)\.read_text", text.split('integrity("test run")', 1)[-1])


def test_no_second_copy_of_the_stray_process_logic() -> None:
    for tool in (ROOT / "benchmarks/firmware/spec/tools", ROOT / "benchmarks/firmware-synthetic/tools"):
        for py in tool.glob("*.py"):
            # the boot block (tools/boot_block.txt) is the one deliberate copy: it runs before protected.py is trusted
            text = re.sub(r"# --- boot:begin.*?# --- boot:end\n", "", py.read_text(), flags=re.S)
            assert "SIGSTOP" not in text, py


def test_synthetic_group_verdict_requires_the_exact_count() -> None:
    text = _code(VERIFIERS[1])
    assert "PASSED  \\]" in text and "len(names)" in text and "status == 0" in text
