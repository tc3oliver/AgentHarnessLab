"""A generated task.toml names the task after its directory (a loop variable once overwrote it)."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT / "benchmarks/firmware"
GENERATORS = [
    FW / "tools/make_task.py",
    FW / "tools/make_edk2_task.py",
    FW / "spec/tools/make_task.py",
    ROOT / "benchmarks/firmware-synthetic/tools/make_task.py",
]


@pytest.mark.parametrize("path", GENERATORS, ids=lambda p: p.parent.parent.name + "/" + p.name)
def test_main_does_not_rebind_name(path: Path) -> None:
    """`name` is filled into task.toml after the copies in main(): no loop in main() may use it."""
    main = next(
        n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    rebound = [
        n.lineno
        for loop in ast.walk(main)
        if isinstance(loop, ast.For)
        for n in ast.walk(loop.target)
        if isinstance(n, ast.Name) and n.id == "name"
    ]
    assert not rebound, f"{path.name}: main() loops over `name` at lines {rebound}"


def test_generated_task_names_match_their_directory() -> None:
    tomls = [
        *FW.glob("generated*/**/task.toml"),
        *(ROOT / "benchmarks/firmware-synthetic/generated").glob("**/task.toml"),
    ]
    if not tomls:
        pytest.skip("no generated tasks on this machine (agentlab benchmark prepare)")
    wrong = {}
    for toml in tomls:
        line = next(ln for ln in toml.read_text().splitlines() if ln.startswith("name = "))
        if line != f'name = "ahl-firmware/{toml.parent.name}"':
            wrong[str(toml.parent.relative_to(ROOT))] = line
    assert not wrong
