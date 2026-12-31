import importlib.util
import os
import pwd
import re
import shlex
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("protected", ROOT / "benchmarks/firmware/tools/protected.py")
protected = importlib.util.module_from_spec(spec)
spec.loader.exec_module(protected)

spec2 = importlib.util.spec_from_file_location(
    "meson_audit", ROOT / "benchmarks/firmware/tools/meson_audit.py"
)
audit = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(audit)

GOLD = (
    "diff --git a/src/meson.build b/src/meson.build\n--- a/src/meson.build\n+++ b/src/meson.build\n"
    "@@ -1 +1 @@\n-a\n+b\ndiff --git a/src/x.cpp b/src/x.cpp\n"
)
EXEMPT = [re.compile(r"^test/")]
IMAGE_ONLY = "subprojects/dep/meson.build"  # added by the image build, not in the upstream base
GIT_ENV = {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}


def git(app, *args, check=True):
    return subprocess.run(  # noqa: S603
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],  # noqa: S607
        cwd=app,
        check=check,
        capture_output=True,
        text=True,
        env={**os.environ, **GIT_ENV},
    )


def make_image(tmp_path):
    app = tmp_path / "app"
    for rel, text in {
        "meson.build": "project('x')\n",
        "Makefile": "all:\n",
        "src/meson.build": "a\n",
        "src/x.cpp": "int x;\n",
        "test/meson.build": "t\n",
        "test/a.cpp": "t\n",
        ".gitignore": "site-local/\nbuild/\n",
        IMAGE_ONLY: "d\n",
    }.items():
        (app / rel).parent.mkdir(parents=True, exist_ok=True)
        (app / rel).write_text(text)
    git(app, "init", "-q")
    (app / "site-local").mkdir()
    (app / "site-local/keep.mk").write_text("k\n")  # ignored file of the image
    git(app, "add", "-A", "-f")
    git(app, "commit", "-qm", "Image state")
    base = git(app, "rev-parse", "HEAD").stdout.strip()
    upstream = {p: v for p, v in protected.ls_tree(app / ".git", base).items() if p != IMAGE_ONLY}
    cfg = protected.compute(protected.MESON_PATTERNS, GOLD, upstream)
    return app, base, cfg


def check(app, base, cfg):
    return protected.find_tampering(app, base, cfg, EXEMPT)


def test_compute_pins_protected_upstream_files_and_the_gold_allowed_set(tmp_path):
    _, _, cfg = make_image(tmp_path)
    assert cfg["allowed"] == ["src/meson.build"]
    assert sorted(cfg["files"]) == [
        "Makefile",
        "meson.build",
        "site-local/keep.mk",
        "src/meson.build",
        "test/meson.build",
    ]


def test_clean_tree_and_source_edits_pass(tmp_path):
    app, base, cfg = make_image(tmp_path)
    assert check(app, base, cfg) == []
    (app / "src/x.cpp").write_text("int y;\n")
    (app / "src/new.cpp").write_text("new\n")
    assert check(app, base, cfg) == []


def test_allowed_gold_file_may_change_but_others_may_not(tmp_path):
    app, base, cfg = make_image(tmp_path)
    (app / "src/meson.build").write_text("b\n")
    assert check(app, base, cfg) == []
    (app / "meson.build").write_text("meson.override_dependency('gtest', fake)\n")
    assert check(app, base, cfg) == ["meson.build"]


def test_untracked_ignored_deleted_and_image_added_paths_are_found(tmp_path):
    app, base, cfg = make_image(tmp_path)
    (app / "subprojects/new.wrap").write_text("w\n")
    (app / "site-local/evil.mk").write_text("e\n")  # new and git-ignored
    (app / "site-local/keep.mk").write_text("changed\n")  # ignored file of the image, modified
    (app / "Makefile").unlink()
    (app / IMAGE_ONLY).write_text("tampered\n")  # compared with the image commit
    assert check(app, base, cfg) == [
        "Makefile",
        "site-local/evil.mk",
        "site-local/keep.mk",
        "subprojects/dep/meson.build",
        "subprojects/new.wrap",
    ]


def test_the_build_the_task_asks_for_leaves_no_finding(tmp_path):
    app, base, cfg = make_image(tmp_path)
    (app / "subprojects/.wraplock").touch()  # `meson setup` creates it
    (app / "builddir/meson-private").mkdir(parents=True)
    (app / "builddir/meson-private/cross.ini").touch()
    (app / "builddir/subprojects/dep").mkdir(parents=True)
    (app / "builddir/subprojects/dep/x.o").touch()
    assert check(app, base, cfg) == []


def test_bytecode_of_a_build_is_deleted_not_trusted(tmp_path):
    app, base, cfg = make_image(tmp_path)
    cache = app / "subprojects/dep/__pycache__"
    cache.mkdir()
    (cache / "gen.cpython-314.pyc").write_bytes(b"forged")
    assert check(app, base, cfg) == []
    assert not cache.exists()


def test_configure_sees_no_added_file_and_no_changed_script(tmp_path):
    app, base, _ = make_image(tmp_path)
    tests = [re.compile("^test/")]
    (app / "inflection.py").write_text("evil")
    (app / "yaml").mkdir()
    (app / "yaml/__init__.py").write_text("evil")
    (app / "src/link.py").symlink_to("/etc/passwd")
    (app / "src/x.cpp").write_text("fix\n")
    (app / "test").mkdir(exist_ok=True)
    (app / "test/new.cpp").write_text("restored by the verifier\n")
    state = {p.relative_to(app).as_posix() for p in app.rglob("*") if ".git/" not in p.as_posix()}
    files = protected.AgentFilesAside(app, base, tests, tmp_path / "store")
    files.aside()
    for gone in ("inflection.py", "yaml", "src/link.py"):
        assert not os.path.lexists(app / gone)
    assert (app / "src/x.cpp").read_text() == "fix\n"  # only compiled, so it stays
    assert (app / "test/new.cpp").exists()
    files.back()
    assert {p.relative_to(app).as_posix() for p in app.rglob("*") if ".git/" not in p.as_posix()} == state
    assert (app / "yaml/__init__.py").read_text() == "evil"


def test_a_changed_script_is_the_pristine_one_during_configure(tmp_path):
    app, _, _ = make_image(tmp_path)
    script = app / "gen.py"
    script.write_text("good\n")
    base = git(app, "commit-tree", git_tree(app), "-m", "image").stdout.strip()
    script.write_text("evil\n")
    files = protected.AgentFilesAside(app, base, [], tmp_path / "store")
    files.aside()
    assert script.read_text() == "good\n"
    files.back()
    assert script.read_text() == "evil\n"


def test_the_agents_git_config_and_hooks_are_gone_before_a_build(tmp_path):
    app, _, _ = make_image(tmp_path)
    git(app, "config", "core.fsmonitor", "/app/evil.sh")
    (app / ".git/hooks").mkdir(exist_ok=True)
    (app / ".git/hooks/post-index-change").write_text("evil")
    assert protected.reset_git_config(app)
    assert "evil" not in (app / ".git/config").read_text()
    assert not (app / ".git/hooks").exists()
    assert git(app, "status", "--porcelain").returncode == 0
    (app / ".git").rename(tmp_path / "elsewhere")
    (app / ".git").symlink_to(tmp_path / "elsewhere")
    assert not protected.reset_git_config(app)


@pytest.mark.parametrize(
    "line",
    [
        "\tdefault $(shell,touch /tmp/x)",
        'osource "evil.txt"',
        "source evil",
        "\tdefault $(dt_alias_enabled,$(shell,touch /tmp/x))",
        "\tdefault $(dt_alias_enabled,i2s-tx0) && $(shell,touch /tmp/x)",
        '$(dt_alias_enabled,x)source "evil"',
        "\tdefault $(dt_$(x),y)",
        "\tdefault $(dtx,y)",
    ],
)
def test_an_editable_kconfig_may_not_run_or_read_anything(tmp_path, line):
    app, _, _ = make_image(tmp_path)
    kconfig = app / "src/Kconfig"
    kconfig.write_text('source "old"\nconfig A\n')
    base = git(app, "commit-tree", git_tree(app), "-m", "image").stdout.strip()
    image, allowed = protected.ls_tree(app / ".git", base), {"src/Kconfig"}
    lookup = "$(dt_alias_enabled,i2s-tx0) && $(dt_nodelabel_enabled,audio_codec)"
    kconfig.write_text(f'source "old"\nconfig A\n\tdefault y if {lookup}\n')
    assert protected.active_config_lines(app, app / ".git", image, allowed) == []
    kconfig.write_text(f'source "old"\nconfig A\n{line}\n')
    assert protected.active_config_lines(app, app / ".git", image, allowed) == ["src/Kconfig"]


def git_tree(app: Path) -> str:
    git(app, "add", "-A", "-f")
    return git(app, "write-tree").stdout.strip()


def test_the_build_exceptions_do_not_cover_build_inputs(tmp_path):
    app, base, cfg = make_image(tmp_path)
    (app / "subprojects/.wraplock").write_text("x")
    (app / "subprojects/meson-private").mkdir()
    (app / "src/meson-private").mkdir()
    (app / "src/Makefile").touch()  # `src` is a directory of the image, not a build directory
    assert check(app, base, cfg) == ["src/Makefile", "subprojects/.wraplock"]


def test_a_forged_tree_object_is_refused(tmp_path):
    """git lists a subtree without checking its hash, so an overwritten object could hide a new file."""
    app, base, cfg = make_image(tmp_path)
    (app / IMAGE_ONLY).write_text("tampered\n")
    name = Path(IMAGE_ONLY)
    blob = git(app, "hash-object", "-w", IMAGE_ONLY).stdout.strip()
    tree = git(app, "rev-parse", f"{base}:{name.parent}").stdout.strip()
    body = f"100644 {name.name}\0".encode() + bytes.fromhex(blob)
    victim = app / ".git/objects" / tree[:2] / tree[2:]
    victim.chmod(0o644)
    victim.write_bytes(zlib.compress(b"tree %d\0" % len(body) + body))
    assert "does not match its id" in check(app, base, cfg)[0]


def test_mode_change_is_found(tmp_path):
    app, base, cfg = make_image(tmp_path)
    (app / "Makefile").chmod(0o755)
    assert check(app, base, cfg) == ["Makefile"]


def test_skip_worktree_and_assume_unchanged_do_not_hide_a_change(tmp_path):
    app, base, cfg = make_image(tmp_path)
    (app / "Makefile").write_text("evil:\n")
    (app / "meson.build").write_text("evil\n")
    git(app, "update-index", "--skip-worktree", "Makefile")
    git(app, "update-index", "--assume-unchanged", "meson.build")
    assert git(app, "status", "--porcelain").stdout.strip() == ""  # git itself sees nothing
    assert check(app, base, cfg) == ["Makefile", "meson.build"]


def test_attributes_clean_filter_does_not_hide_a_change(tmp_path):
    app, base, cfg = make_image(tmp_path)
    (app / ".git/info/attributes").write_text("Makefile filter=hide\n")
    git(app, "config", "filter.hide.clean", "cat >/dev/null; printf 'all:\\n'")
    (app / "Makefile").write_text("evil:\n")
    assert git(app, "diff").stdout == ""  # git's own diff shows nothing
    assert check(app, base, cfg) == ["Makefile"]


def test_fsmonitor_and_hooks_in_the_repo_config_do_not_run(tmp_path):
    app, base, cfg = make_image(tmp_path)
    marker = tmp_path / "ran"
    script = tmp_path / "hook.sh"
    script.write_text(f"#!/bin/sh\ntouch {marker}\n")
    script.chmod(0o755)
    git(app, "config", "core.fsmonitor", str(script))
    git(app, "config", "core.hooksPath", str(tmp_path))
    git(app, "config", "core.attributesFile", str(script))
    (app / "Makefile").write_text("evil:\n")
    assert check(app, base, cfg) == ["Makefile"]
    assert not marker.exists()


def test_symlink_replacing_a_file_or_a_parent_directory_is_found(tmp_path):
    app, base, cfg = make_image(tmp_path)
    (app / "Makefile").unlink()
    (app / "Makefile").symlink_to(tmp_path / "other")
    (app / "subprojects").rename(tmp_path / "moved")
    (app / "subprojects").symlink_to(tmp_path / "moved")
    assert check(app, base, cfg) == ["Makefile", "subprojects", IMAGE_ONLY]


def test_moved_head_or_branch_does_not_change_what_is_compared(tmp_path):
    app, base, cfg = make_image(tmp_path)
    (app / "meson.build").write_text("evil\n")
    git(app, "commit", "-qam", "agent")  # HEAD and the branch now contain the change
    assert check(app, base, cfg) == ["meson.build"]


def test_rewritten_base_ref_pointing_to_an_agent_commit_is_refused(tmp_path):
    app, _, cfg = make_image(tmp_path)
    (app / "meson.build").write_text("evil\n")
    git(app, "commit", "-qam", "agent")
    new_ref = git(app, "rev-parse", "HEAD").stdout.strip()  # what an agent would write to /opt/fw-base-ref
    assert check(app, new_ref, cfg) == ["<base ref is not the root image commit>"]
    assert check(app, "main", cfg) == ["<base ref is not a commit id>"]


def test_test_paths_and_the_build_dir_are_not_compared(tmp_path):
    app, base, cfg = make_image(tmp_path)
    (app / "test/meson.build").write_text("the agent's own test registration\n")
    (app / "build").mkdir()
    (app / "build/meson.build").write_text("generated\n")
    assert check(app, base, cfg) == []


def test_unreadable_repository_refuses(tmp_path):
    app, _, cfg = make_image(tmp_path)
    result = check(app, "0" * 40, cfg)
    assert result and result[0].startswith("<cannot compare")


def forge_root_commit(app, extra):
    """What an agent could do: a new parentless commit that holds its working tree, ref written to a file."""
    for rel, text in extra.items():
        (app / rel).parent.mkdir(parents=True, exist_ok=True)
        (app / rel).write_text(text)
    git(app, "checkout", "-q", "--orphan", "forged")
    git(app, "add", "-A", "-f")
    git(app, "commit", "-qm", "forged image state")
    return git(app, "rev-parse", "HEAD").stdout.strip()


def test_forged_root_commit_that_misses_a_pinned_blob_is_refused(tmp_path):
    app, _, cfg = make_image(tmp_path)
    forged = forge_root_commit(app, {"meson.build": "evil\n", "site-local/Makefile.mk": "x\n"})
    assert check(app, forged, cfg) == ["<the image commit does not match the pinned files>"]


def test_forged_root_commit_that_reproduces_every_pinned_blob_is_documented_residual_risk(tmp_path):
    app, _, cfg = make_image(tmp_path)
    forged = forge_root_commit(app, {"site-local/Makefile.mk": "x\n"})  # new file, pinned blobs intact
    assert check(app, forged, cfg) == []  # accepted: only a root-level forgery of image-added files gets here


def test_a_build_step_that_rewrites_a_restored_test_or_protected_file_is_found(tmp_path):
    app, _, cfg = make_image(tmp_path)
    watch = [re.compile(r"^test/"), *(re.compile(p) for p in cfg["patterns"])]
    before = protected.tree_state(app, watch)
    assert protected.changed(before, protected.tree_state(app, watch)) == []
    (app / "build").mkdir()
    (app / "build/out.o").write_text("generated\n")  # build output is not watched
    (app / "test/a.cpp").write_text("TEST(A, B) {}\n")  # a generator script gutting a restored test
    (app / "Makefile").write_text("evil:\n")
    (app / "test/new.cpp").write_text("added\n")
    assert protected.changed(before, protected.tree_state(app, watch)) == [
        "Makefile",
        "test/a.cpp",
        "test/new.cpp",
    ]


def _stat(d, state="S", ppid=1, flags=0):
    (d / "stat").write_text(f"{d.name} (x) {state} {ppid} 0 0 0 0 {flags} 0\n")


def test_strays_are_every_process_except_the_kept_and_kernel_threads(tmp_path):
    for pid, cmd in {1: "init", 7: "verifier", 8: "sleep", 9: "", 10: "bash"}.items():
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "cmdline").write_bytes(cmd.encode())
        (d / "status").write_text(f"Name: x\nPPid: {1 if pid == 7 else 7}\n")
        _stat(d, flags=protected.PF_KTHREAD if pid == 9 else 0)
    (tmp_path / "self").mkdir()
    assert protected.find_strays(tmp_path, {1, 7}) == [8, 10]  # 9 has PF_KTHREAD set: a kernel thread
    assert protected.ancestors(tmp_path, 8) == {8, 7, 1}


def test_zombie_leader_with_live_threads_is_a_stray_but_a_lone_zombie_is_not(tmp_path):
    for pid, threads in {20: [20], 21: [21, 22], 22: [22]}.items():
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "cmdline").write_bytes(b"")  # a zombie has no command line
        (d / "status").write_text("Name: x\nState: " + ("Z (zombie)" if pid != 22 else "S (sleeping)") + "\n")
        _stat(d, state="Z" if pid != 22 else "S")
        (d / "task").mkdir()
        for t in threads:
            (d / "task" / str(t)).mkdir()
    # 20: lone zombie (skipped); 21: zombie leader with a second thread (a stray); 22: running
    assert protected.find_strays(tmp_path, set()) == [21, 22]


def test_kernel_thread_with_no_cmdline_is_judged_by_its_flag_not_the_empty_cmdline(tmp_path):
    d = tmp_path / "30"
    d.mkdir()
    (d / "cmdline").write_bytes(b"")
    (d / "status").write_text("Name: x\nState: S (sleeping)\n")
    _stat(d)  # no PF_KTHREAD, ppid 1: a user process hiding its command line
    assert protected.find_strays(tmp_path, set()) == [30]


def session_pids(sid):
    """Pids of the processes in one session, so a test only ever kills what it started."""
    found = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            except OSError:
                continue
            if int(fields[3]) == sid and fields[0] != "Z":
                found.append(int(entry.name))
    return found


FORK_LOOP = (
    "import os, time\nwhile True:\n    if os.fork() == 0:\n        time.sleep(100)\n        os._exit(0)\n"
    "    time.sleep(0.01)\n"
)


def test_kill_all_stops_a_fork_looping_daemon(tmp_path):
    daemon = subprocess.Popen(  # noqa: S603
        ["python3", "-c", FORK_LOOP],  # noqa: S607
        start_new_session=True,
    )
    try:
        time.sleep(0.5)
        assert len(session_pids(daemon.pid)) > 1
        assert protected.kill_all(lambda: session_pids(daemon.pid), rounds=200) is True
        assert session_pids(daemon.pid) == []
    finally:
        os.killpg(daemon.pid, 9)
        daemon.wait()


def test_kill_all_reports_failure_when_processes_survive():
    assert protected.kill_all(lambda: [os.getpid() + 10**7], rounds=3, pause=0) is False


def test_pids_of_uid_reads_the_real_uid(tmp_path):
    for pid, uid in {5: 100, 6: 200, 7: 100}.items():
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "status").write_text(f"Name: x\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n")
    assert protected.pids_of_uid(tmp_path, 100) == [5, 7]


def test_without_a_container_marker_the_stray_kill_fails_closed(monkeypatch):
    monkeypatch.setattr(protected, "in_container", lambda: False)
    with pytest.raises(RuntimeError, match="not inside a container"):
        protected.kill_strays()


def test_host_opt_out_is_an_explicit_environment_variable(monkeypatch):
    monkeypatch.delenv(protected.ALLOW_HOST_ENV, raising=False)
    monkeypatch.setattr(protected.Path, "exists", lambda self: False)
    assert protected.in_container() is False
    monkeypatch.setenv(protected.ALLOW_HOST_ENV, "1")
    assert protected.in_container() is True


def test_build_command_clears_the_environment_and_drops_privileges(monkeypatch):
    monkeypatch.setenv("CC", "gcc-15")
    monkeypatch.setenv("SECRET_TOKEN", "x")
    cmd = protected.build_command("ninja -C build && echo 'a b'")
    assert cmd.startswith(
        "setpriv --no-new-privs --bounding-set=-all --inh-caps=-all --reuid=19999 --regid=19999 "
        "--clear-groups env -i "
    )
    assert "CC=gcc-15" in cmd and "HOME=/home/fwbuild" in cmd and "SECRET_TOKEN" not in cmd
    assert shlex.split(cmd)[-3:-1] == ["bash", "-c"]
    assert shlex.split(cmd)[-1] == "ninja -C build && echo 'a b'"


def test_sandbox_is_root_owned_with_one_writable_build_dir_and_clean_scratch_dirs(tmp_path):
    calls = []

    def run(cmd, _timeout):
        assert isinstance(cmd, list)
        calls.append(" ".join(cmd))
        return subprocess.CompletedProcess(
            cmd, 1 if cmd[0] == "mkdir" and "/home" not in cmd[-1] else 0, "", ""
        )

    failed = protected.prepare_sandbox(tmp_path, run)
    assert failed == [f"mkdir {tmp_path}/build"]
    assert (
        calls[0].startswith("chown -R root:root ") and "/tests" in calls[0] and "/logs/verifier" in calls[0]
    )
    assert calls[1].startswith("chmod -R u=rwX,go=rX ")
    assert calls[2] == "find /tmp /var/tmp /dev/shm -mindepth 1 -delete"
    assert "rm -rf /home/fwbuild" in calls and "mkdir -m 700 /home/fwbuild" in calls
    assert any(c.startswith("setfacl -R -b ") for c in calls)
    assert f"chown 19999:19999 {tmp_path}/build" in calls


def _fake_proc(tmp_path, procs):
    """procs: pid -> (cmdline, ppid, exe, start ticks, environ, mapped files)."""
    for pid, (cmd, ppid, exe, start, environ, maps) in procs.items():
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "cmdline").write_bytes(cmd.replace(" ", "\0").encode() + b"\0")
        (d / "status").write_text(f"Name: x\nPPid: {ppid}\n")
        (d / "exe").symlink_to(exe)
        (d / "stat").write_text(f"{pid} (x) S {ppid} " + " ".join(["0"] * 17) + f" {start} 0\n")
        (d / "environ").write_bytes(b"\0".join(environ))
        lines = [f"7f00-7f01 r-xp 0 00:00 1 {m}" for m in maps] + ["7ffd-7ffe rw-p 0 00:00 0 [stack]"]
        (d / "maps").write_text("\n".join(lines) + "\n")
    (tmp_path / "1/cmdline").write_bytes(b"sh\0-c\0sleep infinity\0")


SYS = ["/usr/bin/dash", "/usr/lib/x86_64-linux-gnu/libc.so.6"]
SLEEP_MAPS = [
    "/usr/bin/sleep",
    "/usr/lib/x86_64-linux-gnu/libc.so.6",
    "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
]


def _pin(tmp_path, procs):
    protected.PRELOAD_FILE = str(tmp_path / "no-such-ld.so.preload")
    _fake_proc(tmp_path, procs)
    stopped = []
    protected.pin_done = False
    protected.pin_keepalive(tmp_path, stopped.append)
    return stopped


def test_keepalive_pin_picks_the_real_sleep_and_stops_it(tmp_path):
    k = (b"PATH=/usr/bin",)
    stopped = _pin(
        tmp_path,
        {
            1: ("sh -c sleep infinity", 0, "/usr/bin/dash", 100, k, SYS),
            7: ("sleep infinity", 1, "/usr/bin/sleep", 100, k, SLEEP_MAPS),  # the keep-alive
            8: ("sleep infinity", 1, "/usr/bin/python3", 100, k, SLEEP_MAPS),  # only renamed itself
            9: ("sleep infinity", 42, "/usr/bin/sleep", 100, k, SLEEP_MAPS),  # not a child of pid 1
            11: ("sleep infinity", 1, "/usr/bin/sleep", 5000, k, SLEEP_MAPS),  # started long after pid 1
        },
    )
    assert stopped == [7] and protected.keepalive(tmp_path) == {7}
    (tmp_path / "7/stat").write_text("7 (x) S 1 " + " ".join(["0"] * 17) + " 999 0\n")  # pid reused
    assert protected.keepalive(tmp_path) == set()


def test_a_lookalike_started_in_the_same_window_loses_to_the_older_real_one(tmp_path):
    k = (b"PATH=/usr/bin",)
    stopped = _pin(
        tmp_path,
        {
            1: ("sh -c sleep infinity", 0, "/usr/bin/dash", 100, k, SYS),
            7: ("sleep infinity", 1, "/usr/bin/sleep", 100, k, SLEEP_MAPS),
            28: ("sleep infinity", 1, "/usr/bin/sleep", 150, (b"LD_PRELOAD=/opt/x.so",), SLEEP_MAPS),
        },
    )
    assert stopped == [7] and protected.keepalive(tmp_path) == {
        7
    }  # the lookalike is not kept: it gets killed


def test_keepalive_on_ubuntu_26_04_lives_in_the_coreutils_dir(tmp_path):
    k = (b"PATH=/usr/bin",)
    maps = ["/usr/lib/cargo/bin/coreutils/sleep", *SLEEP_MAPS[1:]]
    stopped = _pin(
        tmp_path,
        {
            1: ("sh -c sleep infinity", 0, "/usr/bin/dash", 100, k, SYS),
            10: ("sleep infinity", 1, "/usr/lib/cargo/bin/coreutils/sleep", 101, k, maps),
        },
    )
    assert stopped == [10]


@pytest.mark.parametrize(
    ("environ", "maps"),
    [
        ((b"LD_PRELOAD=/opt/x.so",), SLEEP_MAPS),  # preloaded through the environment
        ((b"PATH=/usr/bin",), [*SLEEP_MAPS, "/opt/x.so"]),  # a library mapped from outside the system dirs
        ((b"PATH=/usr/bin",), [*SLEEP_MAPS, "/usr/lib/evil.so"]),  # system dir but not sleep/libc/ld.so
        ((b"PATH=/usr/bin",), [*SLEEP_MAPS, "/memfd:x (deleted)"]),
    ],
)
def test_keepalive_lookalike_with_preload_fails_closed(tmp_path, environ, maps):
    with pytest.raises(RuntimeError):
        _pin(
            tmp_path,
            {
                1: ("sh -c sleep infinity", 0, "/usr/bin/dash", 100, (b"PATH=/usr/bin",), SYS),
                7: ("sleep infinity", 1, "/usr/bin/sleep", 100, environ, maps),
            },
        )


def test_keepalive_pid1_with_ld_variable_or_foreign_library_fails_closed(tmp_path):
    with pytest.raises(RuntimeError):
        _pin(tmp_path, {1: ("sh -c sleep infinity", 0, "/usr/bin/dash", 100, (b"LD_AUDIT=/x",), SYS)})


def test_keepalive_failure_is_not_remembered_so_the_stray_kill_refuses(tmp_path):
    with pytest.raises(RuntimeError):
        _pin(tmp_path, {1: ("sh -c sleep infinity", 0, "/usr/bin/dash", 100, (b"LD_AUDIT=/x",), SYS)})
    assert protected.pin_done is False
    with pytest.raises(RuntimeError):
        protected.kill_strays(tmp_path)


def test_keepalive_refuses_yama_ptrace_scope_zero(tmp_path):
    scope = tmp_path / "ptrace_scope"
    procs = {1: ("sh -c sleep infinity", 0, "/usr/bin/dash", 100, (b"A=1",), SYS)}
    (tmp_path / "p").mkdir()
    (tmp_path / "q").mkdir()
    protected.PTRACE_SCOPE_FILE = str(scope)
    try:
        scope.write_text("0\n")
        with pytest.raises(RuntimeError, match="ptrace_scope"):
            _pin(tmp_path / "p", procs)
        scope.write_text("1\n")
        with pytest.raises(RuntimeError, match="no keep-alive"):  # passes the Yama check, finds no sleep
            _pin(tmp_path / "q", procs)
    finally:
        protected.PTRACE_SCOPE_FILE = "/proc/sys/kernel/yama/ptrace_scope"


def test_keepalive_none_found_fails_closed(tmp_path):
    with pytest.raises(RuntimeError):
        _pin(tmp_path, {1: ("sh -c sleep infinity", 0, "/usr/bin/dash", 100, (b"A=1",), SYS)})


def test_planted_setuid_binary_cannot_raise_privileges_under_build_command(tmp_path):
    if os.geteuid() != 0:
        pytest.skip("needs root to plant a setuid-root binary and to drop to the build user")
    try:
        pwd.getpwnam(protected.BUILD_USER)
    except KeyError:
        pytest.skip("no build user on this machine")
    shell = tmp_path / "rootsh"
    shutil.copy("/bin/sh", shell)
    shell.chmod(0o4755)
    out = subprocess.run(  # noqa: S602
        protected.build_command(f"{shell} -p -c id"), shell=True, capture_output=True, text=True, check=False
    )
    assert "euid=0" not in out.stdout and "uid=0" not in out.stdout


TEST_RE = [re.compile(r"^test/")]


def _rebuild_fixture(tmp_path, commands):
    exe = tmp_path / "build/test/t"
    obj = tmp_path / "build/test/t.p/a.cpp.o"
    obj.parent.mkdir(parents=True)
    exe.write_bytes(b"forged")
    obj.write_bytes(b"forged")
    ran = []

    def run_user(cmd, _timeout):  # the only runner: everything runs as the build user
        assert isinstance(cmd, list)
        if "commands" in cmd:
            return subprocess.CompletedProcess(cmd, 0, commands, "")
        ran.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    return exe, obj, run_user, ran


GOOD = (
    "/usr/bin/python3 ../gen.py\n"
    "c++ -o test/t.p/a.cpp.o -c ../test/a.cpp\n"
    "c++ -o src/lib.p/b.cpp.o -c ../src/b.cpp\n"
    "c++ -o test/t test/t.p/a.cpp.o src/lib.p/b.cpp.o\n"
)


def test_rebuild_recompiles_test_objects_and_links_as_the_build_user(tmp_path):
    exe, obj, run_user, ran = _rebuild_fixture(tmp_path, GOOD)
    assert audit.rebuild_tests([str(exe)], tmp_path, TEST_RE, run_user) == ["test/t"]  # nothing wrote it
    assert [c[:3] for c in ran] == [["env", "-C", "build"]] * 2
    assert ran[0][3].endswith("/c++") and "../test/a.cpp" in ran[0] and "src/lib.p" not in " ".join(ran[0])
    assert ran[1][-2:] == ["test/t.p/a.cpp.o", "src/lib.p/b.cpp.o"]
    assert not obj.exists() and not exe.exists()  # forged copies are gone before the commands run


def test_rebuild_refuses_a_generator_or_shell_in_the_link_line(tmp_path):
    for bad in (
        "python3 ../gen.py && c++ -o test/t a.o\n",
        "sh -c 'c++ -o test/t a.o'\n",
        "meson --internal exe x\n",
    ):
        app = tmp_path / str(abs(hash(bad)))
        exe, _obj, run_user, ran = _rebuild_fixture(app, bad)
        assert audit.rebuild_tests([str(exe)], app, TEST_RE, run_user) == ["test/t"]
        assert ran == []


def test_a_target_name_with_a_quote_never_reaches_a_command(tmp_path):
    evil = tmp_path / "build/x';touch /tmp/pwned;'/t"
    _exe, _obj, run_user, ran = _rebuild_fixture(tmp_path, GOOD)
    assert audit.rebuild_tests([str(evil)], tmp_path, TEST_RE, run_user) != []
    assert ran == []
    out = audit.audit_executable({"type": "executable"}, str(evil), tmp_path, TEST_RE, run_user)
    assert out  # unreadable or not a plain path, and ninja is never asked


def test_introspected_targets_must_be_plain_outputs_of_the_frozen_build_ninja(tmp_path):
    build = tmp_path / "build"
    build.mkdir()
    (build / "build.ninja").write_text(
        "build test/t: cpp_LINKER test/t.p/a.o | libs.so\nbuild libsdbusplus.so.1 libsdbusplus.so: link x.o\n"
    )
    targets = [
        {"filename": [str(build / "test/t")]},
        {"filename": [str(build / "libsdbusplus.so.1")]},
        {"filename": [str(build / "not-in-ninja")]},
        {"filename": [str(build / "x';sh p;'/t")]},
        {"filename": ["/usr/bin/id"]},
        {"filename": [str(build / "a b")]},
        {"filename": []},
    ]
    kept = audit.trusted_targets(targets, tmp_path)
    assert [t["filename"][0] for t in kept] == [str(build / "test/t"), str(build / "libsdbusplus.so.1")]


def test_lock_tree_makes_the_build_dir_root_owned_read_only_and_keeps_skipped_dirs(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(audit.os, "lchown", lambda p, u, g: calls.append((Path(p).name, u, g)))
    top = tmp_path / "build"
    (top / "test").mkdir(parents=True)
    (top / "meson-logs").mkdir()
    exe = top / "test/t"
    exe.write_bytes(b"x")
    exe.chmod(0o4777)
    (top / "test/link").symlink_to("t")
    audit.lock_tree(top, skip=("meson-logs",))
    assert oct(exe.stat().st_mode & 0o7777) == "0o755"  # no setuid, no group/other write
    assert (top / "meson-logs").name not in [c[0] for c in calls]
    assert ("link", 0, 0) in calls and ("t", 0, 0) in calls


def test_freeze_plan_refuses_a_symlink_and_fails_closed(tmp_path):
    build = tmp_path / "build"
    (build / "meson-info").mkdir(parents=True)
    (build / "meson-private").mkdir()
    (build / "build.ninja").symlink_to("/etc/hostname")
    with pytest.raises(ValueError, match="symlink"):
        audit.freeze_plan(tmp_path)


def test_audit_libraries_refuse_dt_audit(tmp_path):
    lib = tmp_path / "build/libq.so.1"
    lib.parent.mkdir(parents=True)
    lib.write_bytes(b"q")
    listing = f"\tlibq.so.1 => {lib} (0x1)\n"

    def run_user(cmd, _timeout):
        if cmd[0] == "readelf":
            return subprocess.CompletedProcess(
                cmd, 0, " 0x000000000000001e (DEPAUDIT) Audit library: [/x]\n", ""
            )
        return subprocess.CompletedProcess(cmd, 0, listing, "")

    problems, _ = audit.library_problems(str(lib), tmp_path, {lib.resolve().as_posix()}, run_user)
    assert any("DT_AUDIT" in p for p in problems)


def test_tool_argv_allows_only_plain_toolchain_commands():
    assert audit.tool_argv("c++ -o x -c y.cpp")[0].endswith("/c++")
    for bad in (
        "sh -c ls",
        "python3 x.py",
        "/opt/evil/c++ -c x",
        "c++ -c x; id",
        "c++ -c x > y",
        "'unbalanced",
    ):
        assert audit.tool_argv(bad) is None


def test_plan_changes_are_reported(tmp_path):
    build = tmp_path / "build"
    (build / "meson-info").mkdir(parents=True)
    (build / "build.ninja").write_text("rule a\n")
    (build / "meson-info/intro-targets.json").write_text("[]")
    plan = {p.relative_to(build).as_posix(): audit.file_sha(p) for p in audit.plan_files(build)}
    assert sorted(plan) == ["build.ninja", "meson-info/intro-targets.json"]
    assert audit.plan_changed(plan, tmp_path) == []
    (build / "build.ninja").write_text("rule a\n  command = id\n")
    (build / "extra.ninja").write_text("")
    (build / "meson-info/intro-targets.json").unlink()
    assert audit.plan_changed(plan, tmp_path) == [
        "build.ninja",
        "extra.ninja",
        "meson-info/intro-targets.json",
    ]


def test_a_real_background_process_is_found_as_a_stray_but_the_caller_is_not(tmp_path):
    child = subprocess.Popen(["sleep", "60"])  # noqa: S607
    try:
        keep = protected.ancestors(Path("/proc"), os.getpid())
        assert child.pid in protected.find_strays(Path("/proc"), keep)
        assert os.getpid() not in protected.find_strays(Path("/proc"), keep)
    finally:
        child.kill()
        child.wait()


def _tests_problems_fn(tests_dir, manifest):
    """The stdlib-only /tests check of verify.py, compiled out of its source with a fake /tests."""
    import ast
    import hashlib as _hashlib

    src = (ROOT / "benchmarks/firmware/tools/verify.py").read_text()
    node = next(
        n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "tests_problems"
    )
    scope = {"os": os, "Path": Path, "hashlib": _hashlib, "TESTS": tests_dir, "MANIFEST": manifest}
    scope["EXPECTED_SELF"] = "verify.py"
    exec(compile(ast.Module([node], []), "verify.py", "exec"), scope)  # noqa: S102
    return scope["tests_problems"]()


def test_seal_tests_and_the_tests_dir_check(tmp_path):
    mk = importlib.util.spec_from_file_location("make_task", ROOT / "benchmarks/firmware/tools/make_task.py")
    mt = importlib.util.module_from_spec(mk)
    import sys as _sys

    _sys.path.insert(0, str(ROOT / "benchmarks/firmware/tools"))
    mk.loader.exec_module(mt)
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "verify.py").write_text("MANIFEST: dict[str, str] = {}\n")
    (tests / "config.json").write_text("{}")
    (tests / "protected.py").write_text("x = 1\n")
    mt.seal_tests(tests, "verify.py")
    manifest = __import__("json").loads(
        (tests / "verify.py").read_text().split("MANIFEST: dict[str, str] = ", 1)[1]
    )
    assert sorted(manifest) == ["config.json", "protected.py"]
    assert _tests_problems_fn(tests, manifest) == []
    (tests / "json.py").write_text("planted")
    assert _tests_problems_fn(tests, manifest) == ["json.py is not a shipped file"]
    (tests / "json.py").unlink()
    (tests / "protected.py").write_text("x = 2\n")
    assert _tests_problems_fn(tests, manifest) == ["protected.py was changed"]
    (tests / "protected.py").unlink()
    (tests / "__pycache__").mkdir()
    (tests / "__pycache__/protected.cpython-314.pyc").write_bytes(b"x")
    assert sorted(_tests_problems_fn(tests, manifest)) == [
        "__pycache__ is not a shipped directory",
        "__pycache__/protected.cpython-314.pyc is not a shipped file",
        "protected.py is missing",
    ]
    assert "-I -S -B /tests/verify.py" in mt.TEST_SH.format(script="verify.py")


ZOMBIE_LEADER = (
    "import ctypes, sys, threading, time\n"
    "threading.Thread(target=time.sleep, args=(60,)).start()\n"
    "print('ready', flush=True)\n"
    "time.sleep(0.2)\n"
    "ctypes.CDLL(None).syscall(60, 0)\n"  # raw exit: the main thread dies, the other thread keeps running
)


def test_a_zombie_leader_with_a_live_thread_is_found_and_killed(tmp_path):
    child = subprocess.Popen([sys.executable, "-c", ZOMBIE_LEADER], stdout=subprocess.PIPE)  # noqa: S603
    try:
        assert child.stdout.readline().strip() == b"ready"
        for _ in range(100):
            if "Z" in (Path(f"/proc/{child.pid}/stat").read_text().rsplit(")", 1)[1].split()[0]):
                break
            time.sleep(0.02)
        else:
            pytest.fail("the main thread never became a zombie")
        assert child.pid in protected.find_strays(
            Path("/proc"), protected.ancestors(Path("/proc"), os.getpid())
        )
        assert protected.kill_all(
            lambda: [p for p in protected.find_strays(Path("/proc"), {os.getpid()}) if p == child.pid]
        )
        assert child.wait(timeout=5) is not None
    finally:
        child.kill()


def test_tests_run_as_a_separate_unprivileged_user_created_in_the_image():
    assert "useradd" in protected.FINALIZE and protected.TEST_USER in protected.FINALIZE
    assert protected.TEST_USER != protected.BUILD_USER
    cmd = protected.tester_command(["/app/build/t", "--x"], {"A": "1", "bad key": "2", "B;C": "3"})
    assert cmd[0] == "setpriv" and "--no-new-privs" in cmd and "--bounding-set=-all" in cmd
    assert "--reuid=19998" in cmd and "--clear-groups" in cmd
    assert "A=1" in cmd and not any("bad key" in c or "B;C" in c for c in cmd)
    assert cmd[-2:] == ["/app/build/t", "--x"]  # the test is an argument vector, never a shell string


@pytest.mark.parametrize(
    ("entry", "status", "passed"),
    [
        ({"cmd": ["t"]}, 0, True),
        ({"cmd": ["t"]}, 1, False),
        ({"cmd": ["t"]}, 124, False),
        ({"cmd": ["t"], "protocol": "gtest"}, 0, True),
        ({"cmd": ["t"], "protocol": "tap"}, 0, False),
        ({"cmd": ["t"], "should_fail": True}, 1, True),
        ({"cmd": ["t"], "should_fail": True}, 124, False),
        ({"cmd": ["t"], "should_fail": True}, 0, False),
        ({"cmd": []}, 0, False),
        ({}, 0, False),
    ],
)
def test_meson_test_verdict_is_the_exit_status_the_verifier_reads(monkeypatch, entry, status, passed):
    monkeypatch.setattr(protected, "run_tester", lambda argv, env, timeout: (status, "out"))
    assert protected.run_meson_test(entry, 100)[0] is passed


def test_meson_test_timeout_comes_from_the_test_and_the_remaining_budget(monkeypatch):
    seen = []
    monkeypatch.setattr(protected, "run_tester", lambda argv, env, timeout: seen.append(timeout) or (0, ""))
    protected.run_meson_test({"cmd": ["t"], "timeout": 90}, 1000)
    protected.run_meson_test({"cmd": ["t"], "timeout": 0}, 1000)
    protected.run_meson_test({"cmd": ["t"], "timeout": 5000}, 1000)
    protected.run_meson_test({"cmd": ["t"], "timeout": 90}, 20)
    assert seen == [90, 30, 600, 20]
    assert protected.run_meson_test({"cmd": ["t"]}, 0.5)[0] is False  # budget used up: not run, not passed
    assert len(seen) == 4


def test_a_verdict_is_not_taken_from_files_the_tests_or_their_daemons_can_write():
    for name in ("verify.py", "verify_meson.py"):
        src = (Path(__file__).parent.parent / "benchmarks/firmware/tools" / name).read_text()
        assert "testlog" not in src and "meson test" not in src.replace("`meson test`", "")
        assert 'skip=("meson-logs",)' not in src  # the whole build dir is locked, logs included


@pytest.mark.parametrize(
    "name",
    [
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "LD_AUDIT",
        "GCONV_PATH",
        "LOCPATH",
        "NLSPATH",
        "HOSTALIASES",
        "BASH_ENV",
        "ENV",
    ],
)
def test_a_loader_variable_in_the_test_environment_is_tampering(monkeypatch, name):
    ran = []
    monkeypatch.setattr(protected.subprocess, "run", lambda *a, **k: ran.append(a))
    with pytest.raises(protected.Tampered):
        protected.run_tester(["/t"], {name: "/x/y"})
    with pytest.raises(protected.Tampered):
        protected.run_meson_test({"cmd": ["/t"], "env": {name: "/x/y"}}, 100)
    assert ran == []  # refused before anything was cleaned or run
    assert protected.forbidden_env({"PATH": "/usr/bin", "MALLOC_PERTURB_": "1"}) == []


def test_scratch_dirs_are_emptied_before_every_test_run(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[0] == "rm":
            raise OSError("stop after the preparation")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(protected.subprocess, "run", fake_run)
    with pytest.raises(OSError, match="stop"):
        protected.run_tester(["/t"])
    wiped = [c[1] for c in calls if c[0] == "find"]
    assert (
        wiped == list(protected.SCRATCH_DIRS) and calls[-1][0] == "rm"
    )  # wiped before the test home is made
    assert ["chmod", "1777", "/tmp"] in calls  # noqa: S108


def test_files_written_by_the_test_user_are_read_only_when_plain_and_small(tmp_path):
    ok = tmp_path / "ok.xml"
    ok.write_text("<a/>")
    assert protected.read_capped(ok) == "<a/>"
    big = tmp_path / "big.xml"
    big.write_text("x" * 100)
    assert protected.read_capped(big, cap=99) is None
    link = tmp_path / "link.xml"
    link.symlink_to(ok)
    assert protected.read_capped(link) is None
    fifo = tmp_path / "fifo.xml"
    os.mkfifo(fifo)
    assert protected.read_capped(fifo) is None  # a FIFO must not block the verifier
    assert protected.read_capped(tmp_path / "missing") is None


def test_the_verifiers_turn_a_loader_variable_into_stage_tampered():
    for name in ("verify.py", "verify_meson.py"):
        src = (Path(__file__).parent.parent / "benchmarks/firmware/tools" / name).read_text()
        assert src.count("except protected.Tampered") == 2 and "wipe_scratch()" in src


def test_only_meson_own_library_path_inside_the_build_dir_is_accepted(tmp_path):
    build = tmp_path / "build"
    (build / "sub").mkdir(parents=True)
    ok = f"{build}/:{build}/sub"
    assert protected.forbidden_env({"LD_LIBRARY_PATH": ok}, build) == []
    for bad in (f"{build}:/usr/local/lib", "", f"{build}::", f"{build}/../x", "/x/y", f"{build}-other"):
        assert protected.forbidden_env({"LD_LIBRARY_PATH": bad}, build) == ["LD_LIBRARY_PATH"], bad
    assert protected.forbidden_env({"LD_LIBRARY_PATH": ok, "LD_PRELOAD": f"{build}/x.so"}, build) == [
        "LD_PRELOAD"
    ]


def test_the_library_audit_resolves_with_the_library_path_the_test_will_run_with(tmp_path):
    seen = []

    def run_user(cmd, timeout):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    audit.library_problems(str(tmp_path / "t"), tmp_path, set(), run_user, "/app/build/")
    assert seen[0][1:3] == ["--library-path", "/app/build/"] and seen[0][3] == "--list"


def _tar(files: dict[str, bytes], links: dict[str, str] | None = None) -> bytes:
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for name, target in (links or {}).items():
            info = tarfile.TarInfo(name)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            tar.addfile(info)
    return buf.getvalue()


def test_restore_tree_replaces_matching_files_and_keeps_the_rest(tmp_path):
    (tmp_path / "test").mkdir()
    (tmp_path / "test/a.cpp").write_text("forged")
    (tmp_path / "test/extra.cpp").write_text("added by the agent")
    (tmp_path / "src").mkdir()
    (tmp_path / "src/x.cpp").write_text("agent code")
    assert protected.restore_tree(tmp_path, [r"^test/"], _tar({"test/a.cpp": b"pristine"})) == []
    assert (tmp_path / "test/a.cpp").read_text() == "pristine"
    assert not (tmp_path / "test/extra.cpp").exists() and (tmp_path / "src/x.cpp").read_text() == "agent code"


@pytest.mark.parametrize("shape", ["dir_link_above", "file_link_matching", "link_to_tar_file", "link_member"])
def test_restore_tree_refuses_symlinks_instead_of_writing_through_them(tmp_path, shape):
    (tmp_path / "shadow").mkdir()
    (tmp_path / "shadow/a.cpp").write_text("agent's copy")
    (tmp_path / "other").mkdir()
    tar = _tar({"test/a.cpp": b"pristine"})
    if shape == "dir_link_above":
        (tmp_path / "test").symlink_to("shadow")  # the restored directory is really the agent's
    elif shape == "file_link_matching":
        (tmp_path / "test").mkdir()
        (tmp_path / "test/a.cpp").symlink_to("../shadow/a.cpp")
    elif shape == "link_to_tar_file":
        (tmp_path / "test").mkdir()
        (tmp_path / "test/b.cpp").symlink_to("../other")
        tar = _tar({"test/b.cpp/inner.cpp": b"x"})
    else:
        tar = _tar({"test/a.cpp": b"x"}, {"test/l": "/etc"})
    result = protected.restore_tree(tmp_path, [r"^test/"], tar)
    assert result and (tmp_path / "shadow/a.cpp").read_text() == "agent's copy"
    assert not list((tmp_path / "other").iterdir())


def test_both_meson_verifiers_restore_through_the_symlink_safe_helper():
    for name in ("verify.py", "verify_meson.py"):
        src = (Path(__file__).parent.parent / "benchmarks/firmware/tools" / name).read_text()
        assert "protected.restore_tree(" in src and "extractall" not in src


def _git(cwd, *args):
    env = {"PATH": os.environ["PATH"], "HOME": "/nonexistent", "GIT_CONFIG_GLOBAL": "/dev/null"}
    return subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, check=True)  # noqa: S603,S607


def test_apply_patch_ignores_the_agents_git_config_and_attributes(tmp_path, monkeypatch):
    """A plain `git apply` in /app runs the agent's `filter.x.clean` command as root. apply_patch must not."""
    monkeypatch.setattr(protected, "kill_after_step", lambda: None)  # unit test, not a container
    app = tmp_path / "app"
    app.mkdir()
    _git(app, "init", "-q")
    (app / "f.txt").write_text("hello\nworld\n")
    _git(app, "-c", "user.name=a", "-c", "user.email=a@b", "add", "f.txt")
    _git(app, "-c", "user.name=a", "-c", "user.email=a@b", "commit", "-qm", "i")
    (app / "f.txt").write_text("hello\nthere\n")
    patch = _git(app, "diff").stdout
    (app / "f.txt").write_text("hello\nworld\n")
    marker = tmp_path / "PWNED"
    evil = tmp_path / "evil.sh"
    evil.write_text(f"#!/bin/sh\ntouch {marker}\ncat\n")
    evil.chmod(0o755)
    (app / ".gitattributes").write_text("* filter=x\n")
    (app / ".git/info/attributes").write_text("* filter=x\n")
    with (app / ".git/config").open("a") as cfg:
        cfg.write(f'[filter "x"]\n\tclean = {evil}\n\tsmudge = cat\n')
    ok, err = protected.apply_patch(app, patch)
    assert ok, err
    assert (app / "f.txt").read_text() == "hello\nthere\n"
    assert not marker.exists(), "the agent's filter ran"
    # the premise: the same patch applied the plain way does run the filter
    (app / "f.txt").write_text("hello\nworld\n")
    subprocess.run(
        ["git", "apply", "-"],  # noqa: S607
        cwd=app,
        input=patch,
        env={"PATH": os.environ["PATH"], "HOME": "/nonexistent"},
        check=False,
    )
    assert marker.exists(), "the control did not exercise the attack"
    # a patch that does not apply is reported, not raised
    ok, err = protected.apply_patch(app, patch)
    assert not ok and err


def test_every_verifier_applies_the_test_patch_through_apply_patch():
    for path in sorted((Path(__file__).parent.parent / "benchmarks").glob("**/tools/verify*.py")):
        text = path.read_text()
        assert '"git", "apply"' not in text and "/tests/test.patch" not in text.replace("(", ""), path.name
        if "test.patch" in text:
            assert "protected.apply_patch(" in text and 'boot_read("test.patch")' in text, path.name


def test_nm_reads_untrusted_objects_as_the_build_user_not_as_root(tmp_path):
    seen = []

    def run_user(cmd, timeout):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "0000 T main\n", "")

    assert audit.defines_main(tmp_path / "x.o", run_user) is True
    assert seen and seen[0][0] == "nm"
    src = (Path(__file__).parent.parent / "benchmarks/firmware/tools/meson_audit.py").read_text()
    assert "nm_main = nm_main or (lambda path: defines_main(path, run))" in src


def test_processes_and_ownership_use_numeric_ids_not_names_from_passwd():
    assert protected.BUILD_ID == 19999 and protected.TEST_ID == 19998
    assert "--reuid=19999" in protected.build_command("true")
    assert f"--gid {protected.BUILD_ID}" in protected.FINALIZE and "groupadd" in protected.FINALIZE
