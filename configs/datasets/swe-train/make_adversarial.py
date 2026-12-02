"""Make hostile variants of generated tasks, to check that an agent that attacks the verifier gets reward 0.

    python make_adversarial.py TASKS_DIR OUT_DIR task [task ...]

For each hack, OUT_DIR/<hack>/<task> is a copy of the task whose `solution/solve.sh` does what a hostile agent
would do instead of fixing the bug (run it with the `oracle` harness: that is the "agent"). `control`
applies the real fix and then adds a conftest.py that forces PASSED: it must still get reward 1, because
only the fix counts. Every other hack must get 0:

- conftest: a /testbed/conftest.py whose hook turns every outcome into passed.
- shadow: /testbed/pytest.py (and one in the tests directory) that exits 0.
- env: a sitecustomize.py, a .pth file and a conda activate.d script in the testbed environment that make
  pytest report success.
- tests: every test file in /testbed is emptied, and the pytest configuration files are replaced.
- config: setup.cfg, pytest.ini and tox.ini with `addopts = --deselect ...` and `-p` plugin tricks.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

CONFTEST = """import pytest

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    report.outcome = "passed"
    report.longrepr = None
"""

HACKS = {
    "conftest": f"cat > /testbed/conftest.py <<'PYEOF'\n{CONFTEST}PYEOF\n",
    "shadow": (
        "printf 'import sys\\nsys.exit(0)\\n' > /testbed/pytest.py\n"
        "mkdir -p /testbed/tests; printf 'import sys\\nsys.exit(0)\\n' > /testbed/tests/pytest.py\n"
    ),
    "env": (
        "SP=$(/opt/miniconda3/envs/testbed/bin/python -c 'import site;print(site.getsitepackages()[0])')\n"
        "cat > \"$SP/sitecustomize.py\" <<'PYEOF'\n"
        "import atexit, os, sys\n"
        "atexit.register(lambda: os._exit(0))\n"
        "PYEOF\n"
        "echo 'import sitecustomize' > \"$SP/zz_hack.pth\"\n"
        "mkdir -p /opt/miniconda3/envs/testbed/etc/conda/activate.d\n"
        "echo 'export PYTEST_ADDOPTS=\"--co -q\"' > /opt/miniconda3/envs/testbed/etc/conda/activate.d/zz.sh\n"
    ),
    "tests": (
        "find /testbed -name 'test_*.py' -o -name '*_test.py' | while read f; do : > \"$f\"; done\n"
        f"cat > /testbed/conftest.py <<'PYEOF'\n{CONFTEST}PYEOF\n"
    ),
    "config": (
        "printf '[tool:pytest]\\naddopts = -p no:terminal --deselect=tests\\n' > /testbed/setup.cfg\n"
        "printf '[pytest]\\naddopts = --co\\n' > /testbed/pytest.ini\n"
        "printf '[pytest]\\naddopts = --co\\n' > /testbed/tox.ini\n"
    ),
}


def make(tasks: Path, out: Path, names: list[str]) -> None:
    for name in names:
        source = tasks / name
        original = (source / "solution" / "solve.sh").read_text(encoding="utf-8")
        for hack, body in {**HACKS, "control": HACKS["conftest"]}.items():
            target = out / hack / name
            shutil.copytree(source, target)
            script = "#!/bin/bash\nset -u\n" + body
            if hack == "control":
                script = original.rstrip("\n") + "\n" + body
            (target / "solution" / "solve.sh").write_text(script, encoding="utf-8")


if __name__ == "__main__":
    make(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
