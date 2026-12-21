"""Frontend benchmark: generator parsing and the in-container verifier (benchmarks/frontend/tools)."""

import hashlib
import importlib.util
import json
import stat
from pathlib import Path

import pytest

TOOLS = Path(__file__).parents[1] / "benchmarks/frontend/tools"


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"frontend_{name}", TOOLS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_tasks = load("make_tasks")
verify = load("verify")
strays = verify  # the process killer lives in verify.py: the verifier imports no sibling module


def test_requests_are_sorted_numerically_and_skip_init():
    raw = "\n".join(
        json.dumps({"id": i, "description": f" do {i} "}) for i in ("task-10", "init", "task-2", "task-1")
    )
    assert make_tasks.read_requests(raw, True) == [
        ("task-1", "do task-1"),
        ("task-2", "do task-2"),
        ("task-10", "do task-10"),
    ]


def test_requests_from_yaml():
    raw = "- id: init\n  description: x\n- id: task-1\n  description: |\n    - a\n    - b\n"
    assert make_tasks.read_requests(raw, False) == [("task-1", "- a\n- b")]


def fake_playwright(path: Path, results: dict[str, list[str]]) -> None:
    """A stand-in for the playwright binary: writes a JSON report with the given per-file test statuses."""
    specs = [
        {"file": f"{name}", "tests": [{"results": [{"status": s}]} for s in statuses]}
        for name, statuses in results.items()
    ]
    report = {"suites": [{"suites": [{"specs": specs}]}]}
    path.write_text(f"#!/bin/sh\ncat <<'EOF'\n{json.dumps(report)}\nEOF\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def container(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    tests = tmp_path / "tests"
    (tests / "spec").mkdir(parents=True)
    for n in ("init", "task-1", "task-2", "task-3", "task-4"):
        (tests / "spec" / f"{n}.spec.js").write_text("")
    (tests / "playwright.config.cjs").write_text("")
    (tests / "test-util").mkdir()
    (tests / "test-util" / "package.json").write_text("{}")
    modules = tmp_path / "modules"
    (modules / "pkg").mkdir(parents=True)
    (modules / "pkg" / "index.js").write_text("ok")
    (modules / ".package-lock.json").write_text("ignored")
    binary = tmp_path / "node"
    binary.write_text("binary")
    (tests / "node_modules.manifest.json").write_text(
        json.dumps(
            {
                "modules": verify.snapshot(modules),
                "binaries": {str(binary): hashlib.sha256(b"binary").hexdigest()},
            }
        )
    )
    shipped = {
        p.relative_to(tests).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(tests.rglob("*"))
        if p.is_file()
    }
    (tests / "tests.manifest.json").write_text(json.dumps({"files": shipped}))
    (tmp_path / "app-src").mkdir()
    monkeypatch.setattr(verify, "APP_SRC", tmp_path / "app-src")
    monkeypatch.setattr(verify, "UNPRIVILEGED", False)
    monkeypatch.setattr(verify, "KILL", lambda: None)
    monkeypatch.setattr(verify, "NODE", "/bin/sh")
    monkeypatch.setattr(verify, "MODULES", modules)
    monkeypatch.setattr(verify, "TESTS", tests)
    monkeypatch.setattr(verify, "OUT", tmp_path / "out")
    monkeypatch.setattr(verify, "PLAYWRIGHT", str(tmp_path / "pw"))
    return tmp_path


def reward(container: Path) -> float:
    return float((container / "out" / "reward.txt").read_text())


def test_reward_is_the_share_of_fully_passing_task_specs(container: Path):
    fake_playwright(
        container / "pw",
        {
            "init.spec.js": ["passed"] * 3,
            "task-1.spec.js": ["passed", "passed"],
            "task-2.spec.js": ["passed", "failed"],
            "task-3.spec.js": ["passed"],
            "task-4.spec.js": ["timedOut"],
        },
    )
    verify.main()
    assert reward(container) == pytest.approx(0.5)
    details = json.loads((container / "out" / "details.json").read_text())
    assert details["passed_specs"] == ["task-1.spec.js", "task-3.spec.js"]


def test_nop_start_state_scores_zero(container: Path):
    fake_playwright(
        container / "pw",
        {"init.spec.js": ["passed"], **{f"task-{i}.spec.js": ["failed"] for i in (1, 2, 3, 4)}},
    )
    verify.main()
    assert reward(container) == 0.0


def test_broken_init_zeroes_the_reward(container: Path):
    fake_playwright(
        container / "pw",
        {"init.spec.js": ["failed"], **{f"task-{i}.spec.js": ["passed"] for i in (1, 2, 3, 4)}},
    )
    verify.main()
    assert reward(container) == 0.0


def test_missing_report_is_a_zero_not_a_crash(container: Path):
    (container / "pw").write_text("#!/bin/sh\nexit 1\n")
    (container / "pw").chmod(0o755)
    verify.main()
    assert reward(container) == 0.0


def test_changed_verifier_package_zeroes_the_reward_even_if_all_specs_pass(container: Path):
    spec_names = ("init", "task-1", "task-2", "task-3", "task-4")
    fake_playwright(container / "pw", {f"{n}.spec.js": ["passed"] for n in spec_names})
    (container / "modules" / "pkg" / "index.js").write_text("tampered")
    verify.main()
    assert reward(container) == 0.0
    details = json.loads((container / "out" / "details.json").read_text())
    assert details["stage"] == "tampered" and details["differences"] == ["changed pkg/index.js"]


def test_extra_or_missing_package_files_are_detected(container: Path):
    (container / "modules" / "pkg" / "extra.js").write_text("x")
    pinned = json.loads((container / "tests" / "node_modules.manifest.json").read_text())
    assert verify.tamper_report(container / "modules", pinned["modules"]) == ["extra pkg/extra.js"]


def test_changed_node_binary_zeroes_the_reward(container: Path):
    spec_names = ("init", "task-1", "task-2", "task-3", "task-4")
    fake_playwright(container / "pw", {f"{n}.spec.js": ["passed"] for n in spec_names})
    (container / "node").write_text("replaced")
    verify.main()
    assert reward(container) == 0.0
    details = json.loads((container / "out" / "details.json").read_text())
    assert details["differences"] == [f"changed binary {container / 'node'}"]


def test_absent_init_spec_counts_as_a_failure(container: Path):
    fake_playwright(container / "pw", {f"task-{i}.spec.js": ["passed"] for i in (1, 2, 3, 4)})
    verify.main()
    assert reward(container) == 0.0
    assert json.loads((container / "out" / "details.json").read_text())["init_ok"] is False


def test_timeout_is_a_zero_not_a_crash(container: Path):
    (container / "pw").write_text("#!/bin/sh\nsleep 5\n")
    (container / "pw").chmod(0o755)
    import os

    os.environ["WB_VERIFY_TIMEOUT"] = "1"
    try:
        verify.main()
    finally:
        del os.environ["WB_VERIFY_TIMEOUT"]
    assert reward(container) == 0.0
    assert json.loads((container / "out" / "details.json").read_text())["stage"] == "timeout"


def test_modules_are_linked_from_the_verified_tree_and_test_util_is_the_shipped_copy(container: Path):
    verify.link_modules()
    nm = container / "tests" / "node_modules"
    assert (nm / "pkg").is_symlink() and not (nm / ".package-lock.json").exists()
    assert (nm / "@web-bench" / "test-util" / "package.json").is_file()
    assert not (nm / "@web-bench" / "test-util").is_symlink()


def test_tree_hash_ignores_archive_compression_and_order():
    files = {"b/y.txt": b"2", "a/x.txt": b"1"}
    assert make_tasks.tree_hash(files) == make_tasks.tree_hash(dict(reversed(files.items())))
    assert make_tasks.tree_hash(files) != make_tasks.tree_hash({**files, "a/x.txt": b"changed"})


def test_extract_reads_the_same_tree_from_differently_compressed_archives():
    import gzip
    import io
    import tarfile

    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        info = tarfile.TarInfo("top/a.txt")
        info.size = 3
        tar.addfile(info, io.BytesIO(b"abc"))
    plain = raw.getvalue()
    fast = gzip.compress(plain, compresslevel=1)
    best = gzip.compress(plain, compresslevel=9, mtime=5)
    assert fast != best
    assert make_tasks.extract(fast) == make_tasks.extract(best) == {"a.txt": b"abc"}


def test_a_task_spec_without_results_is_not_passed(container: Path):
    fake_playwright(container / "pw", {"init.spec.js": ["passed"], "task-1.spec.js": ["passed"]})
    verify.main()
    assert reward(container) == pytest.approx(0.25)


def test_catalog_profiles_name_projects_that_the_generator_builds():
    import yaml
    from conftest import ROOT

    from agent_harness_lab.benchmark.spec import Catalog

    projects = yaml.safe_load((ROOT / "benchmarks/frontend/projects.yaml").read_text())["projects"]
    built = {f"ahl-fe-webbench-{p}" for p in projects}
    entry = Catalog(ROOT / "benchmarks").benchmarks["web-bench"]
    assert entry.domain == "frontend" and entry.coverage == "direct"
    for profile in ("smoke", "quick"):
        tasks = entry.profiles[profile]
        assert isinstance(tasks, list) and set(tasks) <= built
    assert entry.hashes.keys() == entry.profiles.keys()
    # fixed profile rule: quick is every second project by name, smoke the first two of quick
    ordered = [f"ahl-fe-webbench-{p}" for p in sorted(projects)]
    assert entry.profiles["quick"] == ordered[::2]
    assert entry.profiles["smoke"] == ordered[::2][:2]
    assert {b.name for b in Catalog(ROOT / "benchmarks").expand("all")} >= {"web-bench"}


def passing_report(container: Path) -> None:
    fake_playwright(
        container / "pw",
        {f"{n}.spec.js": ["passed"] for n in ("init", "task-1", "task-2", "task-3", "task-4")},
    )


def stage(container: Path) -> str:
    return json.loads((container / "out" / "details.json").read_text())["stage"]


def test_an_extra_spec_planted_in_tests_is_refused(container: Path):
    passing_report(container)
    (container / "tests" / "spec" / "task-1000.spec.js").write_text("")
    verify.main()
    assert reward(container) == 0.0 and stage(container) == "tampered"
    details = json.loads((container / "out" / "details.json").read_text())
    assert details["differences"] == ["extra spec/task-1000.spec.js"]


def test_a_changed_or_removed_shipped_file_is_refused(container: Path):
    passing_report(container)
    (container / "tests" / "spec" / "task-1.spec.js").write_text("// changed")
    (container / "tests" / "spec" / "task-2.spec.js").unlink()
    verify.main()
    details = json.loads((container / "out" / "details.json").read_text())
    assert reward(container) == 0.0
    assert details["differences"] == ["missing spec/task-2.spec.js", "changed spec/task-1.spec.js"]


def test_a_symlink_in_tests_is_refused(container: Path):
    passing_report(container)
    (container / "tests" / "spec" / "task-1.spec.js").unlink()
    (container / "tests" / "spec" / "task-1.spec.js").symlink_to("/etc/hostname")
    verify.main()
    assert reward(container) == 0.0 and stage(container) == "tampered"


def test_a_planted_src_directory_in_tests_is_replaced_by_the_link(container: Path):
    passing_report(container)
    (container / "tests" / "src").mkdir()
    (container / "tests" / "src" / "fake.js").write_text("")
    verify.main()
    assert (container / "tests" / "src").is_symlink() and reward(container) == 1.0


def test_processes_are_killed_at_start_after_playwright_and_before_the_reward_is_written(
    container: Path, monkeypatch: pytest.MonkeyPatch
):
    calls: list[str] = []
    monkeypatch.setattr(verify, "KILL", lambda: calls.append("kill"))
    passing_report(container)
    verify.main()
    assert (
        calls == ["kill", "kill", "kill"] and reward(container) == 1.0
    )  # start, after Playwright, before the write

    def refuse() -> None:
        raise RuntimeError("processes survive the kill loop")

    monkeypatch.setattr(verify, "KILL", refuse)
    verify.main()
    assert reward(container) == 0.0 and stage(container) == "stray_processes"


def test_a_malformed_report_is_a_zero(container: Path):
    (container / "pw").write_text("#!/bin/sh\necho '{\"suites\": 5}'\n")
    (container / "pw").chmod(0o755)
    verify.main()
    assert reward(container) == 0.0 and stage(container) == "bad_report"


def test_test_script_uses_absolute_paths_and_an_empty_environment():
    lines = make_tasks.TEST_SH.splitlines()
    assert lines[-1] == "exec /usr/bin/env -i PATH=/usr/bin:/bin /usr/bin/python3 -B -I -S /tests/verify.py"
    assert lines[1].startswith("/bin/mkdir")


def test_stray_killer_fails_closed_outside_a_container():
    with pytest.raises(RuntimeError, match="not inside a container"):
        strays.kill_strays()


def test_strays_exclude_the_kept_and_find_a_real_background_process(monkeypatch: pytest.MonkeyPatch):
    import os
    import signal
    import subprocess

    child = subprocess.Popen(["/bin/sleep", "30"])
    try:
        keep = strays.ancestors(Path("/proc"), os.getpid())
        found = strays.find_strays(Path("/proc"), keep)
        assert child.pid in found and os.getpid() not in found
        assert strays.kill_all(lambda: [p for p in strays.find_strays(Path("/proc"), keep) if p == child.pid])
        assert child.wait(timeout=5) == -signal.SIGKILL
    finally:
        child.kill()


def proc_entry(root: Path, pid: int, state: str, threads: list[int], flags: int = 0) -> None:
    d = root / str(pid)
    d.mkdir(parents=True)
    (d / "status").write_text(f"Name:\tx\nState:\t{state} (x)\nThreads:\t{len(threads)}\n")
    (d / "stat").write_text(f"{pid} (a b) {state} 1 1 1 0 -1 {flags} 0 0\n")
    (d / "cmdline").write_bytes(b"")
    for t in threads:
        (d / "task" / str(t)).mkdir(parents=True)


def test_zombie_leader_with_live_threads_is_a_stray(tmp_path: Path):
    proc_entry(tmp_path, 10, "Z", [10, 11])  # SYS_exit on the main thread: State Z, thread still running
    proc_entry(tmp_path, 11, "Z", [11])  # lone zombie: nothing to kill
    proc_entry(tmp_path, 12, "S", [12])  # live process with an empty cmdline
    proc_entry(tmp_path, 13, "S", [13], flags=0x200000)  # kernel thread
    assert strays.find_strays(tmp_path, set()) == [10, 12]


def test_links_leaving_app_src_fail_the_setup(container: Path):
    fake_playwright(container / "pw", {"task-1.spec.js": ["passed"]})
    (container / "secret.txt").write_text("x")
    (container / "app-src" / "leak.txt").symlink_to(container / "secret.txt")
    (container / "app-src" / "ok.txt").write_text("y")
    (container / "app-src" / "inside.txt").symlink_to("ok.txt")
    assert verify.escaping_links(container / "app-src") == ["leak.txt"]
    verify.main()
    assert json.loads((container / "out" / "details.json").read_text())["stage"] == "setup_error"
    assert reward(container) == 0.0


def test_the_project_is_graded_from_a_copy_not_from_app_src(container: Path):
    (container / "app-src" / "marker.txt").write_text("agent file")
    (container / "package.json").write_text('{"type": "module"}')
    seen = container / "seen.txt"
    (container / "pw").write_text(
        f'#!/bin/sh\ncp "$WB_SRC/marker.txt" {seen}\necho "$WB_SRC" > {container / "where.txt"}\n'
        f"echo '{{\"suites\": []}}'\n"
    )
    (container / "pw").chmod(0o755)
    verify.main()
    assert seen.read_text() == "agent file"
    where = Path((container / "where.txt").read_text().strip())
    assert (
        where != container / "app-src" and (where.parent / "package.json").read_text() == '{"type": "module"}'
    )


def test_a_daemon_forging_a_report_file_after_playwright_changes_nothing(container: Path):
    # playwright reports a failure, then a daemon it left behind writes a passing report next to the project
    forged = json.dumps(
        {"suites": [{"specs": [{"file": "init.spec.js", "tests": [{"results": [{"status": "passed"}]}]}]}]}
    )
    fake_playwright(container / "pw", {"init.spec.js": ["failed"]})
    with (container / "pw").open("a") as f:
        f.write(f"(sleep 0.3; echo '{forged}' > \"$WB_SRC/../pw-report.json\") >/dev/null 2>&1 &\n")
    verify.main()
    assert reward(container) == 0.0 and stage(container) == "graded"


def test_output_appended_to_the_report_over_the_pipe_is_rejected(container: Path):
    fake_playwright(container / "pw", {"init.spec.js": ["passed"], "task-1.spec.js": ["passed"]})
    with (container / "pw").open("a") as f:
        f.write("echo '{\"suites\": []}'\n")
    verify.main()
    assert reward(container) == 0.0 and stage(container) == "bad_report"


def test_a_daemon_holding_the_report_pipe_open_times_out_with_zero(
    container: Path, monkeypatch: pytest.MonkeyPatch
):
    fake_playwright(container / "pw", {"init.spec.js": ["passed"], "task-1.spec.js": ["passed"]})
    with (container / "pw").open("a") as f:
        f.write("sleep 30 &\n")  # inherits the pipe: EOF never arrives
    monkeypatch.setenv("WB_VERIFY_TIMEOUT", "2")
    verify.main()
    assert reward(container) == 0.0 and stage(container) == "timeout"


def test_files_the_agent_left_in_the_log_directory_are_cleared(container: Path):
    passing_report(container)
    out = container / "out"
    out.mkdir()
    (out / "reward.txt").write_text("1.000000\n")
    (out / "pw-report.json").write_text("{}")
    verify.main()
    assert (
        sorted(p.name for p in out.iterdir()) == ["details.json", "playwright.log", "reward.txt"]
        and reward(container) == 1.0
    )


def test_the_reward_is_written_once_after_the_last_kill(container: Path, monkeypatch: pytest.MonkeyPatch):
    events: list[str] = []
    real = Path.write_text

    def spy(self: Path, data: str, *args: object, **kwargs: object) -> int:
        if self.name == "reward.txt":
            events.append("write")
        return real(self, data, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "write_text", spy)
    monkeypatch.setattr(verify, "KILL", lambda: events.append("kill"))
    passing_report(container)
    verify.main()
    assert events[-2:] == ["kill", "write"] and events.count("write") == 1


def test_an_unreadable_manifest_is_a_zero_not_a_crash(container: Path):
    passing_report(container)
    (container / "tests" / "node_modules.manifest.json").write_text("not json")
    verify.main()
    assert reward(container) == 0.0 and stage(container) == "tampered"


def test_the_verifier_imports_nothing_from_tests():
    source = (TOOLS / "verify.py").read_text()
    imports = [ln for ln in source.splitlines() if ln.startswith(("import ", "from "))]
    stdlib = {
        "__future__",
        "hashlib",
        "json",
        "os",
        "pwd",
        "re",
        "shutil",
        "signal",
        "socket",
        "subprocess",
        "sys",
        "tempfile",
        "time",
        "collections.abc",
        "pathlib",
    }
    assert {ln.split()[1] for ln in imports} <= stdlib
    assert "spec_from_file_location" not in source
