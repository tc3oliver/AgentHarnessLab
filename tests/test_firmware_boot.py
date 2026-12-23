"""The boot block that every firmware verifier carries: kill first, load helpers from hashed bytes, always end
with a root-written result."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "benchmarks/firmware/tools"
BLOCK = (TOOLS / "boot_block.txt").read_text()
VERIFIERS = sorted(p for p in ROOT.glob("benchmarks/**/tools/verify*.py") if "EXPECTED_SELF" in p.read_text())


def boot(tmp_path: Path, files: dict[str, bytes] | None = None) -> dict[str, Any]:
    """The block, run as the module `boot_test` (so its entry point does not fire) with a fake /tests."""
    tests = tmp_path / "tests"
    tests.mkdir(exist_ok=True)
    manifest = {}
    for rel, data in (files or {}).items():
        (tests / rel).write_bytes(data)
        manifest[rel] = hashlib.sha256(data).hexdigest()
    ns: dict[str, Any] = {
        "__name__": "boot_test", "os": os, "sys": sys, "json": json, "hashlib": hashlib,
        "Path": Path, "Any": Any, "TESTS": tests, "MANIFEST": manifest,
    }  # fmt: skip
    exec(compile("from __future__ import annotations\n" + BLOCK, "boot_block", "exec"), ns)  # noqa: S102
    ns["BOOT_LOG"] = tmp_path / "log"
    return ns


def test_every_verifier_carries_the_same_boot_block_and_uses_it():
    assert len(VERIFIERS) >= 8
    for path in VERIFIERS:
        text = path.read_text()
        assert text.count(BLOCK) == 1, f"{path.relative_to(ROOT)}: run tools/sync_boot.py"
        assert "importlib" not in text, f"{path.name} imports helpers through the import system"
        assert text.count("boot_load(") >= 3 and "boot_read(" in text and "boot_write(" in text
        assert text.count("def tests_problems") == 1  # the block's own, not a per-verifier copy
        assert text.index("boot:begin") < text.index("tests_problems()")  # killed before anything else
        assert '(TESTS / "config.json").read_text' not in text


def test_the_interpreter_is_run_without_bytecode():
    assert "python3 -I -S -B /tests/" in (TOOLS / "make_task.py").read_text()


def _proc(tmp_path, procs):
    """procs: pid -> (state, ppid, flags, threads, start)."""
    for pid, (state, ppid, flags, threads, start) in procs.items():
        d = tmp_path / "proc" / str(pid)
        (d / "task").mkdir(parents=True)
        for t in threads:
            (d / "task" / str(t)).mkdir()
        (d / "cmdline").write_bytes(b"")
        rest = ["0"] * 18  # fields 2..19 after the command: flags is field 6, the start time field 19
        rest[4], rest[17] = str(flags), str(start)
        (d / "stat").write_text(f"{pid} (x y) {state} {ppid} " + " ".join(rest) + "\n")
    return tmp_path / "proc"


def test_victims_include_zombie_leaders_with_threads_and_user_processes_without_a_cmdline(tmp_path):
    b = boot(tmp_path)
    proc = _proc(
        tmp_path,
        {
            1: ("S", 0, 0, [1], 1),
            5: ("S", 1, 0, [5], 9),  # no command line, an ordinary process: a victim
            6: ("Z", 1, 0, [6], 9),  # lone zombie: cannot be killed, runs nothing
            7: ("Z", 1, 0, [7, 8], 9),  # zombie leader with a live thread: a victim
            2: ("S", 0, 0x200000, [2], 1),  # kthreadd
            9: ("S", 2, 0x200000, [9], 1),  # a kernel thread
            10: ("S", 1, 0, [10], 9),  # kept
        },
    )
    assert b["_boot_victims"](proc, {1, 10}) == [5, 7]


def test_the_keepalive_is_the_oldest_sleep_infinity_child_of_pid_1(tmp_path):
    b = boot(tmp_path)
    proc = _proc(tmp_path, {1: ("S", 0, 0, [1], 100), 20: ("S", 1, 0, [20], 101), 21: ("S", 1, 0, [21], 100)})
    assert b["_boot_keepalive"](proc) is None  # pid 1 is not `sh -c`
    (proc / "1/cmdline").write_bytes(b"sh\0-c\0sleep infinity\0")
    for pid in (20, 21):
        (proc / str(pid) / "cmdline").write_bytes(b"sleep\0infinity\0")
        (proc / str(pid) / "exe").symlink_to("/usr/bin/sleep")
    assert b["_boot_keepalive"](proc) == 21  # started first
    (proc / "21/exe").unlink()
    (proc / "21/exe").symlink_to("/tmp/sleep")  # noqa: S108
    assert b["_boot_keepalive"](proc) == 20
    (proc / "20/stat").write_text((proc / "20/stat").read_text().replace(" 101\n", " 9999\n"))  # started late
    assert b["_boot_keepalive"](proc) is None


def test_boot_kill_refuses_outside_a_container(tmp_path, monkeypatch):
    monkeypatch.delenv("FW_ALLOW_HOST", raising=False)
    if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists():
        pytest.skip("inside a container")
    assert boot(tmp_path)["boot_kill"](tmp_path) is False


ZOMBIE_LEADER = (
    "import ctypes, threading, time\n"
    "threading.Thread(target=time.sleep, args=(60,)).start()\n"
    "print('ready', flush=True)\n"
    "time.sleep(0.2)\n"
    "ctypes.CDLL(None).syscall(60, 0)\n"
)


def test_the_kill_loop_ends_a_zombie_leader_with_a_live_thread_and_a_daemon(tmp_path):
    b = boot(tmp_path)
    zombie = subprocess.Popen([sys.executable, "-c", ZOMBIE_LEADER], stdout=subprocess.PIPE)  # noqa: S603
    daemon = subprocess.Popen(["sleep", "60"], start_new_session=True)  # noqa: S607
    try:
        assert zombie.stdout.readline().strip() == b"ready"
        time.sleep(0.6)
        mine = {zombie.pid, daemon.pid}

        def select():  # the real /proc, but only ever the two processes this test started
            return [p for p in b["_boot_victims"](Path("/proc"), set()) if p in mine]

        assert select() == sorted(mine)  # the zombie leader (a live thread) and the daemon are both victims
        assert b["_boot_kill_loop"](select)
        assert daemon.wait(timeout=5) != 0 and zombie.wait(timeout=5) is not None
    finally:
        zombie.kill()
        daemon.kill()


def test_helpers_run_from_the_hashed_bytes_and_a_changed_or_cached_file_is_refused(tmp_path):
    b = boot(tmp_path, {"helper.py": b"VALUE = 41 + 1\n", "config.json": b"{}"})
    assert b["boot_load"]("helper").VALUE == 42 and b["boot_read"]("config.json") == b"{}"
    assert not (tmp_path / "tests/__pycache__").exists()
    (tmp_path / "tests/helper.py").write_bytes(b"VALUE = 'forged'\n")  # swapped after the manifest was made
    with pytest.raises(b["BootTampered"]):
        b["boot_load"]("helper")
    with pytest.raises(b["BootTampered"]):
        (tmp_path / "tests/extra.json").write_text("{}")
        b["boot_read"]("extra.json")  # present but never shipped


def test_a_forged_pyc_next_to_a_helper_is_never_consulted(tmp_path):
    b = boot(tmp_path, {"helper.py": b"VALUE = 1\n"})
    import py_compile

    forged = tmp_path / "forged.py"
    forged.write_text("VALUE = 666\n")
    cache = tmp_path / "tests/__pycache__"
    cache.mkdir()
    py_compile.compile(
        str(forged), cfile=str(cache / f"helper.cpython-{sys.version_info[0]}{sys.version_info[1]}.pyc")
    )
    assert b["boot_load"]("helper").VALUE == 1


def test_every_path_ends_with_a_root_written_result_after_a_kill(tmp_path):
    b = boot(tmp_path)
    kills = []
    b["boot_kill"] = lambda *a: kills.append(1) or True
    b["boot_write"](1.0, "graded", note="x")
    assert (tmp_path / "log/reward.txt").read_text() == "1.0\n" and len(kills) == 1
    b["_boot_crash"](ValueError, ValueError("boom"), None)
    assert (tmp_path / "log/reward.txt").read_text() == "0.0\n"
    assert json.loads((tmp_path / "log/details.json").read_text())["stage"] == "crash"
    b["_boot_crash"](b["BootTampered"], b["BootTampered"]("x"), None)
    assert json.loads((tmp_path / "log/details.json").read_text())["stage"] == "tampered"
    b["boot_kill"] = lambda *a: False  # something survives: the result cannot be trusted
    b["boot_write"](1.0, "graded")
    assert (tmp_path / "log/reward.txt").read_text() == "0.0\n"
    assert len(kills) == 3


def test_tests_dir_must_be_exactly_the_shipped_files(tmp_path):
    b = boot(tmp_path)
    tests = tmp_path / "tests"
    (tests / "sub").mkdir()
    for rel, data in {"a.txt": b"a", "sub/b.txt": b"b", "verify.py": b"self"}.items():
        (tests / rel).write_bytes(data)
    b["MANIFEST"].update(
        {r: hashlib.sha256(d).hexdigest() for r, d in {"a.txt": b"a", "sub/b.txt": b"b"}.items()}
    )
    b["EXPECTED_SELF"] = "verify.py"
    assert b["tests_problems"]() == []
    import socket

    os.mkfifo(tests / "fifo")
    (tests / "emptydir").mkdir()
    (tests / "sub/extra").mkdir()
    (tests / "link").symlink_to("a.txt")
    sock = socket.socket(socket.AF_UNIX)
    sock.bind(str(tests / "sock"))
    (tests / "a.txt").write_bytes(b"changed")
    (tests / "planted.pyc").write_bytes(b"x")
    problems = " ".join(b["tests_problems"]())
    sock.close()
    for needle in (
        "fifo is not a regular file", "sock is not a regular file", "emptydir is not a shipped directory",
        "sub/extra is not a shipped directory", "link is a symlink", "a.txt was changed",
        "planted.pyc is not a shipped file",
    ):  # fmt: skip
        assert needle in problems, needle
    (tests / "sub/b.txt").unlink()
    assert "sub/b.txt is missing" in " ".join(b["tests_problems"]())


def _log_with(tmp_path, b, kind):
    log = tmp_path / "log"
    log.mkdir(exist_ok=True)
    b["BOOT_LOG"] = log
    target = tmp_path / "elsewhere"
    target.write_text("outside")
    if kind == "file":
        (log / "reward.json").write_text('{"reward": 1.0}')
    elif kind == "dir":
        (log / "reward.json").mkdir()
        (log / "reward.json/x").write_text("1")
    else:
        (log / "reward.json").symlink_to(target)
    (log / "reward.txt").write_text("1.0\n")
    (log / "reward.other").write_text("1.0")
    return log, target


@pytest.mark.parametrize("kind", ["file", "dir", "symlink"])
def test_a_stale_reward_json_cannot_beat_the_reward_txt_that_is_written(tmp_path, kind):
    """Harbor reads reward.json first: a leftover 1.0 there would win over the 0.0 in reward.txt."""
    b = boot(tmp_path)
    log, target = _log_with(tmp_path, b, kind)
    b["boot_kill"] = lambda *a: True
    b["boot_write"](0.0, "tampered")
    assert sorted(p.name for p in log.iterdir()) == ["details.json", "reward.txt"]
    assert (log / "reward.txt").read_text() == "0.0\n" and target.read_text() == "outside"  # not followed


def test_if_a_reward_file_cannot_be_removed_the_result_is_zero(tmp_path, monkeypatch):
    b = boot(tmp_path)
    log, _ = _log_with(tmp_path, b, "file")
    monkeypatch.setattr(Path, "unlink", lambda self, *a, **k: (_ for _ in ()).throw(OSError("busy")))
    b["boot_publish"](1.0, {"stage": "graded", "reward": 1.0})
    assert (log / "reward.txt").read_text() == "0.0\n"
    assert json.loads((log / "details.json").read_text())["stage"] == "env_error"


def test_every_finish_publishes_through_the_block_and_test_sh_clears_rewards_first():
    for path in VERIFIERS:
        text = path.read_text()
        assert "boot_publish(reward, details)" in text, path.name
        assert '"reward.txt").write_text' not in text.replace('BOOT_LOG / "reward.txt"', ""), path.name
    sh = (TOOLS / "make_task.py").read_text()
    assert (
        sh.index(": > /etc/ld.so.preload") < sh.index("mkdir -p /logs/verifier") < sh.index("name 'reward*'")
    )


def test_a_kernel_thread_is_recognised_by_its_flag_only(tmp_path):
    b = boot(tmp_path)
    proc = _proc(
        tmp_path,
        {
            1: ("S", 0, 0, [1], 1),
            2: ("S", 0, 0, [2], 1),  # pid 2 without the flag is not exempt
            3: ("S", 2, 0, [3], 1),  # a child of pid 2 without the flag is not exempt
            4: ("S", 1, 0x200000, [4], 1),  # the flag alone is enough
        },
    )
    assert b["_boot_victims"](proc, {1}) == [2, 3]
