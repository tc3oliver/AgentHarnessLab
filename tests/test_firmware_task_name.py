"""A generated task.toml names the task after its directory (a loop variable once overwrote it)."""

import ast
import tomllib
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


@pytest.mark.parametrize("path", GENERATORS, ids=lambda p: p.parent.parent.name + "/" + p.name)
def test_every_generator_grades_in_a_fresh_container(path: Path) -> None:
    """A root agent can leave a process that kills or outruns a verifier in its own container, so tasks are
    graded in a new one that receives only /app."""
    text = path.read_text()
    if "from make_task import TASK_TOML" in text:
        text = (path.parent / "make_task.py").read_text()
    template = text.split('TASK_TOML = """\\\n', 1)[1].split('"""', 1)[0]
    head = template.split("[task]", 1)[0].replace("{{", "{").replace("}}", "}")
    assert tomllib.loads(head)["artifacts"] == [{"source": "/app"}]
    assert '[verifier]\nenvironment_mode = "separate"\n' in template
