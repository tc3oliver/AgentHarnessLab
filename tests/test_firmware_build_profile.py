import importlib.util
import json
import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "benchmarks/firmware/tools"


def load_make_task():
    spec = importlib.util.spec_from_file_location("fw_make_task", TOOLS / "make_task.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def init_clone(path: Path) -> tuple[str, str]:
    def git(*args: str) -> str:
        env = {
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
            "PATH": "/usr/bin:/bin",
        }
        return subprocess.run(  # noqa: S603
            ["git", "-C", str(path), *args],  # noqa: S607
            check=True,
            capture_output=True,
            text=True,
            env=env,
        ).stdout.strip()

    path.mkdir()
    git("init", "-q")
    (path / "src").mkdir()
    (path / "test").mkdir()
    (path / "src/a.cpp").write_text("int a() { return 0; }\n")
    (path / "test/a_test.cpp").write_text("// test\n")
    git("add", "-A")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    (path / "src/a.cpp").write_text("int a() { return 1; }\n")
    (path / "test/a_test.cpp").write_text("// test\n// more\n")
    git("commit", "-qam", "gold")
    return base, git("rev-parse", "HEAD")


def write_task(task_dir: Path, base: str, gold: str, extra: dict) -> None:
    task_dir.mkdir(parents=True)
    meta = {
        "id": "openbmc__demo-" + gold[:8],
        "stack": "openbmc-cpp",
        "domain": "bmc",
        "category": "bugfix",
        "source": {
            "repo": "openbmc/demo",
            "base_commit": base,
            "gold_commit": gold,
            "archive_sha256": "a" * 64,
            "author_date": "2026-01-01",
            "license": "Apache-2.0",
        },
        "test_paths": ["^test/"],
        "tests": {"runner": "gtest", "fail_to_pass": ["a_test::S.C"]},
        "resources": {"cpus": 4, "memory_mb": 8192, "agent_timeout_s": 600, "verifier_timeout_s": 600},
        **extra,
    }
    (task_dir / "task.yaml").write_text(yaml.safe_dump(meta))
    (task_dir / "problem.md").write_text("fix it\n")
    (task_dir / "p2p.txt").write_text("a_test\n")


def run_make(tmp_path: Path, extra: dict) -> Path:
    mt = load_make_task()
    base, gold = init_clone(tmp_path / "clone")
    task = tmp_path / "task"
    write_task(task, base, gold, extra)
    import sys

    argv = sys.argv
    sys.argv = ["make_task.py", str(task), "--clone", str(tmp_path / "clone"), "--out", str(tmp_path / "out")]
    try:
        mt.main()
    finally:
        sys.argv = argv
    return tmp_path / "out" / ("openbmc__demo-" + gold[:8])


def unsealed(path):
    """The verifier with its MANIFEST (filled in by make_task.seal_tests) put back to the empty template."""
    return re.sub(
        r"(MANIFEST: dict\[str, str\] = )\{.*?\}(  # sha256)",
        r"\1{}\2",
        path.read_text(),
        count=1,
        flags=re.S,
    )


def test_default_profile_keeps_sdbusplus_template(tmp_path):
    out = run_make(tmp_path, {})
    dockerfile = (out / "environment/Dockerfile").read_text()
    assert "g++-15 gcc-15 meson ninja-build pkg-config git ca-certificates python3 \\\n" in dockerfile
    assert "libboost-dev" in dockerfile and "libboost-all-dev" not in dockerfile
    assert unsealed(out / "tests/verify.py") == (TOOLS / "verify.py").read_text()
    assert "build" not in json.loads((out / "tests/config.json").read_text())


def test_meson_profile_vendors_and_configures(tmp_path):
    build = {
        "profile": "openbmc-meson",
        "apt_extra": ["libzstd-dev"],
        "setup": "meson setup build -Db_lto=false",
        "vendored": [
            {
                "repo": "openbmc/sdbusplus",
                "commit": "b" * 40,
                "sha256": "c" * 64,
                "dest": "subprojects/sdbusplus",
            }
        ],
        "prepare": ["cd /app && true"],
    }
    out = run_make(tmp_path, {"build": build})
    dockerfile = (out / "environment/Dockerfile").read_text()
    assert "libzstd-dev" in dockerfile and "libboost-all-dev" in dockerfile
    assert f"fetch_source.py openbmc/sdbusplus {'b' * 40} {'c' * 64} /app/subprojects/sdbusplus" in dockerfile
    assert "\nRUN cd /app && true\n" in dockerfile
    assert json.loads((out / "tests/config.json").read_text())["build"] == {
        "setup": "meson setup build -Db_lto=false"
    }
    assert unsealed(out / "tests/verify.py") == (TOOLS / "verify_meson.py").read_text()
