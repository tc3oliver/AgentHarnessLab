import importlib.util
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "benchmarks/firmware/tools/make_task.py"
    spec = importlib.util.spec_from_file_location("fw_make_task", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(repo: Path, *args: str) -> str:
    env = {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "PATH": "/usr/bin:/bin"}
    cmd = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True, env=env).stdout.strip()  # noqa: S603


def _repo(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "test").mkdir()
    _git(tmp_path, "init", "-q", str(repo))
    (repo / "src" / "a b.c").write_text("int f(void) { return 0; }\n")
    (repo / "test" / "t.c").write_text("/* base */\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "src" / "a b.c").write_text("int f(void) { return 1; }\n")
    (repo / "test" / "t.c").write_text("/* base */\n/* new */\n")
    _git(repo, "commit", "-qam", "gold")
    return repo, base, _git(repo, "rev-parse", "HEAD")


def test_split_patches_ignores_user_git_config(tmp_path, monkeypatch):
    """Patch bytes, and so the pinned hash, must not depend on the user's git config or the clone's size."""
    make_task = _load()
    repo, base, gold = _repo(tmp_path)
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text(
        "[diff]\n\tnoprefix = true\n\tmnemonicPrefix = true\n\trenames = copies\n[color]\n\tui = always\n"
    )
    # GIT_ENV is built at import, before this. The old code read this HOME; the new one ignores it.
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
    monkeypatch.delenv("GIT_CONFIG_GLOBAL", raising=False)

    src, tests = make_task.split_patches(repo, base, gold, [r"^test/"])

    assert src.startswith("diff --git a/src/a b.c b/src/a b.c\n")
    assert "\x1b[" not in src + tests
    assert tests.startswith("diff --git a/test/t.c b/test/t.c\n")
    full_ids = [line for line in (src + tests).splitlines() if line.startswith("index ")]
    assert full_ids and all(len(line.split()[1].split("..")[0]) == 40 for line in full_ids)
