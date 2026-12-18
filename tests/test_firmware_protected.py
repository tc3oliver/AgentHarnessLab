import importlib.util
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("protected", ROOT / "benchmarks/firmware/tools/protected.py")
protected = importlib.util.module_from_spec(spec)
spec.loader.exec_module(protected)

GOLD = (
    "diff --git a/src/meson.build b/src/meson.build\n--- a/src/meson.build\n+++ b/src/meson.build\n"
    "@@ -1 +1 @@\n-a\n+b\ndiff --git a/src/x.cpp b/src/x.cpp\n"
)
EXEMPT = [re.compile(r"^test/")]


def git(app, *args):
    subprocess.run(  # noqa: S603
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],  # noqa: S607
        cwd=app,
        check=True,
        capture_output=True,
    )


def make_image(tmp_path):
    app = tmp_path / "app"
    for rel, text in {
        "meson.build": "project('x')\n",
        "src/meson.build": "a\n",
        "src/x.cpp": "int x;\n",
        "test/meson.build": "t\n",
        "test/a.cpp": "t\n",
        ".gitignore": "site-local/\nbuild/\n",
        "subprojects/dep/meson.build": "d\n",
    }.items():
        (app / rel).parent.mkdir(parents=True, exist_ok=True)
        (app / rel).write_text(text)
    git(app, "init", "-q")
    (app / "site-local").mkdir()
    (app / "site-local/keep.mk").write_text("k\n")  # ignored file that exists in the image
    git(app, "add", "-A", "-f")
    git(app, "commit", "-qm", "Image state")
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"],  # noqa: S607
        cwd=app,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return app, base


def check(app, base):
    cfg = protected.compute(protected.MESON_PATTERNS, GOLD)
    return protected.find_tampering(app, base, cfg, EXEMPT)


def test_compute_allows_only_protected_files_the_gold_patch_touches():
    assert protected.compute(protected.MESON_PATTERNS, GOLD)["allowed"] == ["src/meson.build"]


def test_clean_tree_and_a_source_edit_pass(tmp_path):
    app, base = make_image(tmp_path)
    assert check(app, base) == []
    (app / "src/x.cpp").write_text("int y;\n")
    (app / "src/new.cpp").write_text("new\n")
    assert check(app, base) == []


def test_allowed_gold_file_may_change_but_others_may_not(tmp_path):
    app, base = make_image(tmp_path)
    (app / "src/meson.build").write_text("b\n")
    assert check(app, base) == []
    (app / "meson.build").write_text("meson.override_dependency('gtest', fake)\n")
    assert check(app, base) == ["meson.build"]


def test_untracked_ignored_staged_and_deleted_paths_are_found(tmp_path):
    app, base = make_image(tmp_path)
    (app / "subprojects/new.wrap").write_text("w\n")  # untracked
    (app / "site-local/evil.mk").write_text("e\n")  # new and git-ignored
    (app / "site-local/keep.mk").write_text("changed\n")  # ignored file of the image, modified
    (app / "subprojects/dep/meson.build").unlink()  # deleted
    (app / "cmake").mkdir()
    (app / "cmake/x.cmake").write_text("c\n")
    git(app, "add", "-f", "cmake/x.cmake")  # staged only
    assert check(app, base) == [
        "cmake/x.cmake",
        "site-local/evil.mk",
        "site-local/keep.mk",
        "subprojects/dep/meson.build",
        "subprojects/new.wrap",
    ]


def test_committed_change_is_still_a_change_against_the_image_state(tmp_path):
    app, base = make_image(tmp_path)
    (app / "meson.build").write_text("x\n")
    git(app, "commit", "-qam", "agent")
    assert check(app, base) == ["meson.build"]


def test_test_paths_and_the_build_dir_are_not_compared(tmp_path):
    app, base = make_image(tmp_path)
    (app / "test/meson.build").write_text("agent's own test registration\n")
    (app / "build").mkdir()
    (app / "build/meson.build").write_text("generated\n")
    assert check(app, base) == []


def test_missing_base_ref_refuses(tmp_path):
    app, _ = make_image(tmp_path)
    result = check(app, "")
    assert result and result[0].startswith("<cannot compare")
