"""The compile and link allow-list, the symlink-safe restore and the config-free clean of plan_rebuild.py."""

import io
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


def test_restore_refuses_a_foreign_link_and_a_nested_git(tmp_path):
    (tmp_path / "t").mkdir()
    (tmp_path / "t/ln").symlink_to("/etc/passwd")
    assert plan_rebuild.restore(tmp_path, [r"^t/"], make_tar({"t/a.c": b"x"}))
    (tmp_path / "t/ln").unlink()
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
