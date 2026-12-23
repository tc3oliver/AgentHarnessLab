"""The compile and link allow-list, the symlink-safe restore and the config-free clean of plan_rebuild.py."""

import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "benchmarks/firmware/tools"
sys.path.insert(0, str(TOOLS))
import plan_rebuild  # noqa: E402

GOOD = [
    "gcc", "-c", "-O2", "-g", "-Wall", "-Wno-error=format", "-DFOO=1", "-D", "BAR", "-I/app/include",
    "-isystem", "/usr/include", "-std=gnu11", "-m32", "-fno-strict-aliasing", "-fPIC", "-MD", "-MF", "x.d",
    "-o", "a.o", "/app/x.c", "-Wl,--gc-sections", "-Wl,-Map=/app/build/x.map", "-lm", "-T", "zephyr/l.cmd",
]  # fmt: skip


def test_ordinary_lines_pass():
    assert plan_rebuild.flag_problems(GOOD) == []


@pytest.mark.parametrize(
    "bad",
    [
        ["-Wl,--wrap=memcpy"], ["-Wl,-T,x.ld"], ["-Wl,--dynamic-linker=/opt/ld.so"], ["-Wl,-rpath,/opt"],
        ["-Xlinker", "--wrap=x"], ["-include", "/etc/h.h"], ["-include", "../h.h"],
        ["-L/etc"], ["-L", "/opt"],
        ["-Dassert=0"], ["-D", "main=x"], ["-fuse-ld=gold"], ["-fplugin=/opt/p.so"], ["-B/opt"],
        ["-specs=/opt/s"], ["-wrapper", "sh"], ["-x", "c"], ["-U_FORTIFY_SOURCE"],
        ["@/opt/rsp"],
        ["--sysroot=/opt"], ["-I/etc"], ["-Wa,-x"], ["-Wp,-include,/opt/h"], ["/etc/x.o"], ["a;b.c"],
    ],
)  # fmt: skip
def test_dangerous_tokens_are_refused(bad):
    assert plan_rebuild.flag_problems(["gcc", *bad]), bad


def test_exact_tokens_can_be_allowed():
    assert plan_rebuild.flag_problems(["gcc", "-U_FORTIFY_SOURCE"], ("-U_FORTIFY_SOURCE",)) == []


def make_tar(files: dict[str, bytes], links: dict[str, str] | None = None) -> bytes:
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


def test_restore_replaces_files_and_keeps_pristine_links(tmp_path):
    (tmp_path / "t").mkdir()
    (tmp_path / "t/a.c").write_text("agent")
    (tmp_path / "t/extra.c").write_text("agent")
    (tmp_path / "t/ln").symlink_to("a.c")
    tar = make_tar({"t/a.c": b"pristine"}, {"t/ln": "a.c"})
    assert plan_rebuild.restore(tmp_path, [r"^t/"], tar) == []
    assert (tmp_path / "t/a.c").read_text() == "pristine"
    assert not (tmp_path / "t/extra.c").exists()
    assert (tmp_path / "t/ln").is_symlink()


def test_restore_refuses_a_symlinked_directory(tmp_path):
    (tmp_path / "evil").mkdir()
    (tmp_path / "t").symlink_to("evil")
    assert plan_rebuild.restore(tmp_path, [r"^t/"], make_tar({"t/a.c": b"x"}))
    assert list((tmp_path / "evil").iterdir()) == []


def test_restore_unlinks_a_foreign_link_and_refuses_a_nested_git(tmp_path):
    (tmp_path / "t").mkdir()
    victim = tmp_path / "victim"
    victim.write_text("keep")
    (tmp_path / "t/ln").symlink_to(victim)  # a build leaves such links
    (tmp_path / "t/a.c").symlink_to(victim)
    assert plan_rebuild.restore(tmp_path, [r"^t/"], make_tar({"t/a.c": b"x"})) == []
    assert not (tmp_path / "t/ln").is_symlink()
    assert not (tmp_path / "t/a.c").is_symlink()
    assert (tmp_path / "t/a.c").read_bytes() == b"x"
    assert victim.read_text() == "keep"
    (tmp_path / "t/sub/.git").mkdir(parents=True)
    assert any(".git" in p for p in plan_rebuild.restore(tmp_path, [r"^t/"], make_tar({"t/a.c": b"x"})))


def test_restore_refuses_hard_links_and_absolute_names(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo("t/h")
        info.type = tarfile.LNKTYPE
        info.linkname = "t/a.c"
        tar.addfile(info)
    assert plan_rebuild.restore(tmp_path, [r"^t/"], buf.getvalue())


def test_clean_ignores_the_agents_git_config(tmp_path):
    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)  # noqa: S603, S607

    git("init", "-q")
    (tmp_path / ".gitignore").write_text("out/\n")
    (tmp_path / "keep.c").write_text("x")
    git("add", ".")
    (tmp_path / "out").mkdir()
    (tmp_path / "out/o.o").write_text("x")
    other = tmp_path.parent / (tmp_path.name + "-decoy")
    other.mkdir()
    (other / "out").mkdir()
    (other / "out/o.o").write_text("x")
    git("config", "core.worktree", str(other))  # the agent's attempt to point the clean elsewhere

    def run(cmd, timeout):
        return subprocess.run(cmd, capture_output=True, check=False, text=True, timeout=timeout)  # noqa: S603

    scratch = tmp_path.parent / (tmp_path.name + "-git")
    scratch.mkdir()

    assert plan_rebuild.clean_ignored(tmp_path, run, scratch=scratch)
    assert not (tmp_path / "out").exists()
    assert (tmp_path / "keep.c").exists()
    assert (other / "out/o.o").exists()


# Root steps with paths from the build user: no symlink is ever followed.
def _own() -> int:
    return os.getuid()


def test_write_file_replaces_and_refuses_links(tmp_path: Path) -> None:
    root = tmp_path / "build"
    (root / "test").mkdir(parents=True)
    plan_rebuild.write_file(root, "test/a.S", "one\n", _own())
    plan_rebuild.write_file(root, "test/a.S", "two\n", _own())
    assert (root / "test/a.S").read_text() == "two\n"
    victim = tmp_path / "victim"
    victim.mkdir()
    (root / "test/link").symlink_to(victim)
    with pytest.raises(plan_rebuild.UnsafePath):
        plan_rebuild.write_file(root, "test/link/payload", "x", _own())
    assert not (victim / "payload").exists()
    (root / "test/leaf").symlink_to(victim / "target")
    plan_rebuild.write_file(root, "test/leaf", "y", _own())  # the link itself is replaced, not followed
    assert not (victim / "target").exists()
    assert not (root / "test/leaf").is_symlink()
    with pytest.raises(plan_rebuild.UnsafePath):
        plan_rebuild.write_file(root, "../escape", "x", _own())
    with pytest.raises(plan_rebuild.UnsafePath):
        plan_rebuild.write_file(root, "/etc/passwd", "x", _own())


def test_unlink_file_keeps_what_a_link_points_to(tmp_path: Path) -> None:
    root = tmp_path / "app"
    victim = tmp_path / "bin"
    victim.mkdir()
    (victim / "chown").write_text("real")
    root.mkdir()
    (root / "link").symlink_to(victim)
    with pytest.raises(plan_rebuild.UnsafePath):
        plan_rebuild.unlink_file(root, "link/chown")
    assert (victim / "chown").exists()
    (root / "leaf").symlink_to(victim / "chown")
    plan_rebuild.unlink_file(root, "leaf")
    assert not (root / "leaf").is_symlink()
    assert (victim / "chown").exists()
    plan_rebuild.unlink_file(root, "missing/dir/file")  # nothing there: fine
    with pytest.raises(plan_rebuild.UnsafePath):
        plan_rebuild.unlink_file(root, "../bin/chown")


def test_make_dirs_creates_below_the_root_only(tmp_path: Path) -> None:
    root = tmp_path / "Build"
    root.mkdir()
    plan_rebuild.make_dirs(root, "X64/Pkg/OUTPUT", _own())
    assert (root / "X64/Pkg/OUTPUT").is_dir()
    plan_rebuild.make_dirs(root, "X64/Pkg/OUTPUT", _own())  # again: fine
    victim = tmp_path / "usr"
    victim.mkdir()
    (root / "up").symlink_to(victim)
    with pytest.raises(plan_rebuild.UnsafePath):
        plan_rebuild.make_dirs(root, "up/evil", _own())
    assert not (victim / "evil").exists()
    with pytest.raises(plan_rebuild.UnsafePath):
        plan_rebuild.make_dirs(root, "../outside", _own())


def test_read_file_refuses_links(tmp_path: Path) -> None:
    (tmp_path / "ok").write_text("hi")
    assert plan_rebuild.read_file(tmp_path, "ok") == "hi"
    (tmp_path / "ln").symlink_to(tmp_path / "ok")
    with pytest.raises(plan_rebuild.UnsafePath):
        plan_rebuild.read_file(tmp_path, "ln")


def test_chown_tree_refuses_links_and_hardlinks(tmp_path: Path) -> None:
    (tmp_path / "d").mkdir()
    (tmp_path / "d/f").write_text("x")
    assert plan_rebuild.chown_tree(tmp_path / "d", _own()) == []
    (tmp_path / "d/l").symlink_to("/usr/bin")
    assert plan_rebuild.chown_tree(tmp_path / "d", _own()) == [str(tmp_path / "d/l")]
    (tmp_path / "d/l").unlink()
    os.link(tmp_path / "d/f", tmp_path / "d/h")
    assert len(plan_rebuild.chown_tree(tmp_path / "d", _own())) == 2


def test_chown_tree_refuses_a_linked_root_and_read_file_a_fifo(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    assert plan_rebuild.chown_tree(tmp_path / "link", os.getuid()) == [str(tmp_path / "link")]
    os.mkfifo(tmp_path / "fifo")
    with pytest.raises(plan_rebuild.UnsafePath):
        plan_rebuild.read_file(tmp_path, "fifo")
