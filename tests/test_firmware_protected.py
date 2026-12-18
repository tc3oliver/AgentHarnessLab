import importlib.util
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("protected", ROOT / "benchmarks/firmware/tools/protected.py")
protected = importlib.util.module_from_spec(spec)
spec.loader.exec_module(protected)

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


def test_strays_are_every_process_except_the_kept_and_kernel_threads(tmp_path):
    for pid, cmd in {1: "init", 7: "verifier", 8: "sleep", 9: "", 10: "bash"}.items():
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "cmdline").write_bytes(cmd.encode())
        (d / "status").write_text(f"Name: x\nPPid: {1 if pid == 7 else 7}\n")
    (tmp_path / "self").mkdir()
    assert protected.find_strays(tmp_path, {1, 7}) == [8, 10]  # 9 has no command line: a kernel thread
    assert protected.ancestors(tmp_path, 8) == {8, 7, 1}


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
    assert cmd.startswith("setpriv --reuid=fwbuild --regid=fwbuild --init-groups env -i ")
    assert "CC=gcc-15" in cmd and "HOME=/home/fwbuild" in cmd and "SECRET_TOKEN" not in cmd
    assert shlex.split(cmd)[-3:-1] == ["bash", "-c"]
    assert shlex.split(cmd)[-1] == "ninja -C build && echo 'a b'"


def test_sandbox_is_root_owned_with_one_writable_build_dir(tmp_path):
    calls = []

    def run(cmd, _timeout):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1 if "mkdir" in cmd else 0, "", "")

    failed = protected.prepare_sandbox(tmp_path, run)
    assert failed == [f"mkdir {tmp_path}/build"]
    assert (
        calls[0].startswith("chown -R root:root ") and "/tests" in calls[0] and "/logs/verifier" in calls[0]
    )
    assert calls[1].startswith("chmod -R u=rwX,go=rX ")
    assert any(c.startswith("setfacl -R -b ") for c in calls)
    assert calls[4] == f"chown fwbuild:fwbuild {tmp_path}/build"


def test_a_real_background_process_is_found_as_a_stray_but_the_caller_is_not(tmp_path):
    child = subprocess.Popen(["sleep", "60"])  # noqa: S607
    try:
        keep = protected.ancestors(Path("/proc"), os.getpid())
        assert child.pid in protected.find_strays(Path("/proc"), keep)
        assert os.getpid() not in protected.find_strays(Path("/proc"), keep)
    finally:
        child.kill()
        child.wait()
