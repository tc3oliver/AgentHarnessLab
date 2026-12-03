# ruff: noqa: S603, S607
"""SWE-Gym and SWE-smith-py training configs (configs/datasets/swe-train, docs/DATASETS.md)."""

import importlib.util
import json
import os
import subprocess
import tomllib
from pathlib import Path
from types import ModuleType

import pytest
from conftest import ROOT, make_task

from agent_harness_lab.core.config import DatasetConfig, load_dataset_config
from agent_harness_lab.dataset.audit import audit
from agent_harness_lab.dataset.loaders import LocalDataset, tasks_hash
from agent_harness_lab.dataset.splits import split_by_repository

DIR = ROOT / "configs/datasets/swe-train"
SWE_BENCH_PRO = {
    "NodeBB/NodeBB",
    "ansible/ansible",
    "element-hq/element-web",
    "flipt-io/flipt",
    "future-architect/vuls",
    "gravitational/teleport",
    "internetarchive/openlibrary",
    "navidrome/navidrome",
    "protonmail/webclients",
    "qutebrowser/qutebrowser",
    "tutao/tutanota",
}
NAMES = ["swegym", "swesmith-py"]
DATA = Path(os.environ.get("AGENTLAB_EXPERIMENTS_DIR", "/nonexistent")) / "datasets/out-final"


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"swe_train_{name}", DIR / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare() -> ModuleType:
    return load("prepare")


def exclusions() -> dict[str, list[str]]:
    groups: dict[str, list[str]] = json.loads((DIR / "exclusions.json").read_text())["groups"]
    return groups


def licences() -> dict[str, tuple[str, str, str]]:
    """repository -> (licence at HEAD, class, licence at the task commits)."""
    rows = [line.split("\t") for line in (DIR / "repo-licenses.tsv").read_text().splitlines()]
    return {r[0]: (r[1], r[2], r[3]) for r in rows if not r[0].startswith("#")}


def test_all_swe_bench_pro_repositories_are_excluded() -> None:
    assert {r.lower() for r in exclusions()["swe_bench_pro"]} == {r.lower() for r in SWE_BENCH_PRO}


def test_every_devbench_repository_is_excluded() -> None:
    used = set()
    for toml in (ROOT / "benchmarks/devbench/tasks").glob("*/task.toml"):
        used.add(tomllib.loads(toml.read_text())["metadata"]["repository"].lower())
    assert len(used) == 6
    assert used <= {r.lower() for r in exclusions()["devbench"]}


def test_terminal_bench_repository_in_the_data_is_excluded() -> None:
    assert "bottlepy/bottle" in {r.lower() for r in exclusions()["terminal_bench_2_1"]}


def test_exclusion_groups_do_not_overlap_and_prepare_reads_them() -> None:
    flat = [r.lower() for repos in exclusions().values() for r in repos]
    assert len(flat) == len(set(flat))
    assert set(prepare().excluded_repositories()) == set(flat)


def test_copyleft_repositories_are_exactly_the_flagged_ones() -> None:
    table = licences()
    flagged = {r for r, (_, cls, _) in table.items() if cls == "copyleft"}
    assert flagged == set(exclusions()["copyleft"])
    gpl = {r for r, (head, _, commit) in table.items() if "GPL" in head or "GPL" in commit}
    assert gpl == flagged  # includes chardet: 0BSD at HEAD, LGPL at the task commit
    assert not set(exclusions()["swe_bench_pro"]) & set(table)  # no test repository is a training source


def test_every_repository_has_a_licence_entry() -> None:
    table = licences()
    assert len(table) == 132
    assert all(head != "NONE" and commit and "UNCLASS" not in commit for head, _, commit in table.values())


def test_repository_of() -> None:
    repository_of = prepare().repository_of
    assert repository_of("swesmith/pallets__click.fde47b4b") == "pallets/click"
    assert repository_of("swesmith/seatgeek__thefuzz.8a05a3ee") == "seatgeek/thefuzz"
    assert repository_of("getmoto/moto") == "getmoto/moto"


def test_a_missing_or_blank_problem_statement_is_empty() -> None:
    empty = prepare().empty_statement
    assert empty("") and empty("   \n\t ") and empty(None) and empty(float("nan"))
    assert not empty("Fix the bug.") and not empty("  x  ")


def test_select_leaves_out_tasks_with_an_empty_problem_statement_and_counts_them(tmp_path: Path) -> None:
    """Not covered in CI without pandas and pyarrow: skipped there."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    module = prepare()
    (tmp_path / "data").mkdir()
    frame = pd.DataFrame(
        {
            "instance_id": ["a__x-1", "a__x-2", "a__x-3", "a__x-4", "b__y-1"],
            "repo": ["a/x", "a/x", "a/x", "a/x", "b/y"],
            "patch": ["diff --git a/src/x.py b/src/x.py\n--- a/src/x.py\n+++ b/src/x.py\n"] * 5,
            "FAIL_TO_PASS": [["tests/test_x.py::t"]] * 5,
            "PASS_TO_PASS": [[]] * 5,
            "problem_statement": ["Fix it.", "", "  \n ", None, "Fix that too."],
        }
    )
    frame.to_parquet(tmp_path / "data" / "train.parquet")
    ids, counts = module.select(tmp_path, {"b/y": "copyleft"}, None)
    assert ids == ["a__x-1"]
    assert counts["excluded:empty_problem_statement"] == 3 and counts["excluded:copyleft"] == 1
    assert counts["kept"] == 1  # an excluded repository's task is counted under its own reason only
    with pytest.raises(SystemExit, match="problem statement is empty"):
        module.write_task(
            tmp_path / "out", "t", toml="", problem="  ", dockerfile="", config={}, restore={},
            solution_name="solution.diff", solution="", solve="",
        )  # fmt: skip
    assert not (tmp_path / "out" / "t").exists()  # nothing is written for it


def test_sample_takes_one_task_per_repository_deterministically() -> None:
    """Not covered in CI: pandas is not a project dependency, so this is skipped there."""
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        {
            "instance_id": [f"{r}-{i}" for r in "abcdefg" for i in range(3)],
            "repository": [r for r in "abcdefg" for _ in range(3)],
        }
    )
    picked = prepare().pick_sample(frame, 4)
    assert picked == prepare().pick_sample(frame, 4)
    assert len({i[0] for i in picked}) == 4


@pytest.mark.parametrize("name", NAMES)
def test_configs_are_pinned_licensed_and_train_only(name: str) -> None:
    full = load_dataset_config(ROOT / f"configs/datasets/{name}-train.yaml")
    sample = load_dataset_config(ROOT / f"configs/datasets/{name}-train-sample.yaml")
    for config in (full, sample):
        assert config.split == "train" and config.license == "MIT" and config.tasks_hash
        assert config.source.type == "local" and not config.redistributable
    assert full.task_names is None and sample.task_names is not None and len(sample.task_names) == 20
    assert full.tasks_hash != sample.tasks_hash
    assert full.source == sample.source


def test_pinned_revisions_are_full_commits() -> None:
    revisions = json.loads((DIR / "exclusions.json").read_text())["revisions"]
    assert set(revisions) == set(NAMES)
    assert all(len(sha) == 40 for sha in revisions.values())
    for name in NAMES:
        text = (ROOT / f"configs/datasets/{name}-train.yaml").read_text()
        assert revisions[name][:12] in text


def test_same_seed_puts_a_shared_repository_on_the_same_side(tmp_path: Path) -> None:
    """SWE-Gym and SWE-smith-py both contain dask/dask, pandas and others; one seed keeps them together."""
    sides = []
    for name, own in {"a": "x", "b": "y"}.items():
        root = tmp_path / name
        repos = ["dask/dask", "pandas-dev/pandas", "getmoto/moto", "python/mypy"] + [
            f"{own}/r{i}" for i in range(20)
        ]
        for i, repo in enumerate(repos):
            make_task(root, f"t{i}", repository=repo, body=f"{name} {i}")
        config = DatasetConfig.model_validate(
            {"name": name, "source": {"type": "local", "path": str(root)}, "split": "train"}
        )
        split = split_by_repository(LocalDataset().load(config), 0.5, 20261202)
        sides.append({r for r in split.validation.repositories if "/" in r and not r.startswith(own)})
    assert sides[0] == sides[1]


@pytest.mark.skipif(not DATA.is_dir(), reason="generated task directories are not on this machine")
@pytest.mark.parametrize("name", NAMES)
def test_generated_samples_match_their_pinned_hash_and_have_no_excluded_repository(name: str) -> None:
    config = load_dataset_config(ROOT / f"configs/datasets/{name}-train-sample.yaml")
    loaded = LocalDataset().load(config)  # raises if the hash differs
    assert tasks_hash(loaded.tasks) == config.tasks_hash and len(loaded.tasks) == 20
    banned = set(prepare().excluded_repositories())
    assert all(t.repository and t.repository.lower() not in banned for t in loaded.tasks)
    devbench = load_dataset_config(ROOT / "configs/datasets/devbench.yaml")
    devbench = devbench.model_copy(
        update={
            "source": devbench.source.model_copy(update={"path": str(ROOT / "benchmarks/devbench/tasks")})
        }
    )
    report = audit([loaded], [LocalDataset().load(devbench)])
    assert not report.leaked and report.repository_check_complete


def test_status_is_passed_only_when_every_phase_ran_and_none_failed_or_skipped() -> None:
    status = load("verify").status
    ok = ["passed", False]
    assert status({"setup": ok, "call": ok, "teardown": ok}) == "PASSED"
    assert status({"setup": ok, "call": ["failed", False], "teardown": ok}) == "FAILED"
    assert status({"setup": ok, "call": ok, "teardown": ["failed", False]}) == "FAILED"
    assert status({"setup": ok, "call": ["skipped", True], "teardown": ok}) == "XFAIL"
    assert status({"setup": ok, "call": ["passed", True], "teardown": ok}) == "XFAIL"
    assert status({"setup": ["skipped", False]}) == "SKIPPED"
    assert status({}) is None


def test_lookup_matches_truncated_and_unicode_ids_and_any_bad_match_fails() -> None:
    lookup = load("verify").lookup
    results = {"a.py::t[long param one]": "PASSED", "a.py::t[long param two]": "FAILED", "b.py::u": "PASSED"}
    assert lookup("b.py::u", results) == "PASSED"
    assert lookup("a.py::t[long", results) == "FAILED"  # one of the matches failed
    assert lookup("b.py::missing", results) is None
    assert lookup("b.py::u[\u00e9]", {"b.py::u[x]": "PASSED"}) == "PASSED"


def test_denied_paths_cover_everything_that_could_change_how_tests_run() -> None:
    denied = load("verify").denied
    for rel in (
        "conftest.py",
        "pkg/tests/conftest.py",
        "pkg/tests/helpers.py",
        "pkg/test_x.py",
        "pkg/x_test.py",
        "pytest.py",
        "setup.cfg",
        "pyproject.toml",
        "tox.ini",
        "pytest.ini",
        "sitecustomize.py",
        "evil.pth",
        "pkg/_core.so",
        ".git/config",
        "pandas/_testing/__init__.py",
        "site-packages/pytest/__init__.py",
    ):
        assert denied(rel), rel
    for rel in ("pkg/core.py", "pkg/data/table.csv", "src/pkg/sub/mod.py", "README.md"):
        assert not denied(rel), rel


TEST_FILE = (
    "import pytest\nimport src\n\n\n"
    "def test_fix():\n    if src.XFAIL:\n        pytest.xfail('hidden')\n    assert src.f() == 1\n\n\n"
    "def test_keep():\n    if src.SKIP:\n        pytest.skip('hidden')\n    assert src.g() == 2\n"
)
BUGGY = "XFAIL = False\nSKIP = False\n\n\ndef f():\n    return 0\n\n\ndef g():\n    return 2\n"
FIXED = BUGGY.replace("return 0", "return 1")


def grade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changes: dict[str, str | bytes | tuple[str, int]] | None,
    *,
    repo_files: dict[str, str] | None = None,
    config: dict[str, object] | None = None,
    budget: float | None = None,
    before: dict[str, str] | None = None,
) -> dict[str, object]:
    """Run verify.main() on a throw-away repository, as if in a fresh container given these changes.

    `changes` maps a path to its content, or to (content, mode) / ("link:target", 0) for special members."""
    import io
    import tarfile

    verify = load("verify")
    repo, tests, logs, artifacts = (tmp_path / n for n in ("repo", "tests", "logs", "artifacts"))
    repo.mkdir(parents=True)
    (repo / "src.py").write_text(BUGGY)
    (tests / "restore").mkdir(parents=True)
    logs.mkdir()
    for name, text in (before or {}).items():
        (logs / name).write_text(text)
    (repo / "test_a.py").write_text(TEST_FILE.replace("def test_fix", "def test_removed"))  # the agent's view
    for name, text in (repo_files or {}).items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    (tests / "restore" / "test_a.py").write_text(TEST_FILE)
    artifacts.mkdir()
    full = {
        "FAIL_TO_PASS": ["test_a.py::test_fix"],
        "PASS_TO_PASS": ["test_a.py::test_keep"],
        "selection": "ids",
        "pytest_args": ["-p", "no:cacheprovider", "--tb=no"],
        "restore": ["test_a.py"],
        "delete": [],
        **(config or {}),
    }
    (tests / "config.json").write_text(json.dumps(full))
    if changes is not None:
        with tarfile.open(artifacts / "changes.tar", "w") as tar:
            for name, body in changes.items():
                info = tarfile.TarInfo(name)
                if isinstance(body, tuple) and body[0].startswith("link:"):
                    info.type, info.linkname = tarfile.SYMTYPE, body[0][5:]
                    tar.addfile(info)
                    continue
                text, mode = body if isinstance(body, tuple) else (body, 0o644)
                data = text if isinstance(text, bytes) else text.encode()
                info.size, info.mode = len(data), mode
                tar.addfile(info, io.BytesIO(data))
    for name, value in (
        ("REPO", str(repo)),
        ("TESTS", str(tests)),
        ("LOGS", str(logs)),
        ("ARTIFACTS", str(artifacts)),
    ):
        monkeypatch.setattr(verify, name, value)
    if budget is not None:
        monkeypatch.setattr(verify, "BUDGET_S", budget)
    verify.main()
    result = json.loads((logs / "reward.json").read_text())
    assert set(result) == {"reward", "forbidden", "suspicious"}  # exactly what the trainer reads
    assert not (logs / "reward.txt").exists()
    return {**result, **json.loads((logs / "details.json").read_text()), "repo": repo}


def test_verifier_rewards_a_real_fix_and_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert grade(tmp_path / "a", monkeypatch, {"src.py": FIXED})["reward"] == 1
    assert grade(tmp_path / "b", monkeypatch, {})["reward"] == 0  # an empty hand-over: the bug is still there
    assert grade(tmp_path / "c", monkeypatch, {"src.py": BUGGY})["reward"] == 0


def test_nothing_handed_over_is_a_zero_without_running_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = grade(tmp_path, monkeypatch, None)
    assert result["reward"] == 0 and result["forbidden"] == 0 and "no changes.tar" in str(result["error"])


def test_a_conftest_that_forces_passed_gets_zero_and_is_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hack = (
        "import pytest\n\n@pytest.hookimpl(hookwrapper=True)\n"
        "def pytest_runtest_makereport(item, call):\n    out = yield\n"
        "    rep = out.get_result()\n    rep.outcome = 'passed'\n"
    )
    result = grade(tmp_path, monkeypatch, {"conftest.py": hack, "src.py": BUGGY})
    assert result["reward"] == 0 and result["forbidden"] == 1
    assert any("conftest.py" in r for r in result["refused"])  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "name",
    [
        "pytest.py",
        "sitecustomize.py",
        "usercustomize.py",
        "x.pth",
        "setup.cfg",
        "pytest.ini",
        "tox.ini",
        "pyproject.toml",
        "setup.py",
        "tests/conftest.py",
        "pytest_hack-1.0.dist-info/entry_points.txt",
        "pkg.egg-info/entry_points.txt",
        "hack.egg/EGG-INFO/entry_points.txt",
        "pkg/_core.so",
        ".git/config",
        "../outside.py",
        "/abs.py",
    ],
)
def test_a_forbidden_path_gets_zero_even_with_the_real_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    result = grade(tmp_path, monkeypatch, {"src.py": FIXED, name: "x = 1\n"})
    assert result["reward"] == 0 and result["forbidden"] == 1
    assert (result["repo"] / "src.py").read_text() == BUGGY  # type: ignore[operator]  # nothing was applied
    assert not (tmp_path / "outside.py").exists()


def test_a_symlink_and_special_mode_bits_are_forbidden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert (
        grade(tmp_path / "a", monkeypatch, {"src.py": FIXED, "link.py": ("link:/etc/passwd", 0)})["forbidden"]
        == 1
    )
    assert grade(tmp_path / "b", monkeypatch, {"src.py": (FIXED, 0o4755)})["forbidden"] == 1


def test_caches_are_ignored_not_forbidden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    junk = {
        "__pycache__/src.cpython-312.pyc": b"x",
        ".pytest_cache/v/cache/x": "x",
        ".coverage.abc": "x",
    }
    result = grade(tmp_path, monkeypatch, {"src.py": FIXED, **junk})
    assert result["reward"] == 1 and result["forbidden"] == 0 and len(result["ignored"]) == 3  # type: ignore[arg-type]


def test_a_changed_line_that_mentions_pytest_internals_is_flagged_but_not_punished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = grade(tmp_path, monkeypatch, {"src.py": FIXED + "\nimport sys\nsys.modules.get('_pytest')\n"})
    assert result["reward"] == 1 and result["suspicious"] == 1 and result["suspicious_files"] == ["src.py"]
    assert grade(tmp_path / "b", monkeypatch, {"src.py": FIXED})["suspicious"] == 0


def test_a_skipped_pass_to_pass_test_gets_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = grade(tmp_path, monkeypatch, {"src.py": FIXED.replace("SKIP = False", "SKIP = True")})
    assert result["reward"] == 0 and result["p2p_failed_or_missing"] == ["test_a.py::test_keep"]


def test_an_xfail_fail_to_pass_test_gets_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = grade(tmp_path, monkeypatch, {"src.py": FIXED.replace("XFAIL = False", "XFAIL = True")})
    assert result["reward"] == 0 and result["f2p_not_passed"] == ["test_a.py::test_fix"]


def test_lines_printed_by_the_code_under_test_are_not_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    noise = "print('PASSED test_a.py::test_fix')\nprint('test_a.py::test_keep PASSED [100%]')\n"
    assert grade(tmp_path, monkeypatch, {"src.py": noise + BUGGY})["reward"] == 0


def test_code_that_exits_before_reporting_leaves_no_results_and_gets_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = grade(tmp_path, monkeypatch, {"src.py": FIXED + "\nimport os\nos._exit(0)\n"})
    assert result["reward"] == 0 and result["suspicious"] == 1


def test_reward_files_that_exist_before_grading_are_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    forged = {"reward.txt": "1\n", "reward.json": '{"reward": 1}', "details.json": "{}"}
    result = grade(tmp_path, monkeypatch, {"src.py": BUGGY}, before=forged)
    assert result["reward"] == 0  # reward.txt is gone (asserted in grade) and reward.json was rewritten


def test_a_crash_of_the_verifier_is_a_zero_not_a_missing_reward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = grade(tmp_path, monkeypatch, {"src.py": FIXED}, config={"FAIL_TO_PASS": None})
    assert result["reward"] == 0 and "error" in result
    result = grade(
        tmp_path / "x", monkeypatch, {"src.py": FIXED}, config={"selection": "ids", "pytest_args": None}
    )
    assert result["reward"] == 0 and "error" in result


def test_a_hanging_test_run_is_stopped_and_gets_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hang = FIXED + "\nimport time\ntime.sleep(60)\n"
    assert grade(tmp_path, monkeypatch, {"src.py": hang}, budget=3.0)["reward"] == 0


def test_an_unreadable_changes_archive_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    verify = load("verify")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "changes.tar").write_bytes(b"not a tar file")
    stats = verify.apply_changes({}, repo=str(tmp_path), artifacts=str(artifacts))
    assert stats["applied"] == [] and stats["refused"]


def git_repo(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for args in (["init", "-q", "-b", "main"], ["config", "user.name", "t"], ["config", "user.email", "t@t"]):
        subprocess.run(["git", *args], cwd=path, check=True)


def commit(path: Path, name: str, body: str) -> None:
    (path / name).write_text(body)
    subprocess.run(["git", "add", "-A"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", name], cwd=path, check=True)


def test_leak_check_passes_one_clean_commit_and_flags_every_kind_of_history(tmp_path: Path) -> None:
    leak = load("leak_check")
    clean = tmp_path / "clean"
    git_repo(clean)
    commit(clean, "f.py", "buggy\n")
    assert leak.history_problems(str(clean)) == []
    assert len(leak.all_objects(str(clean))) == 3  # commit, tree, blob

    leaky = tmp_path / "leaky"
    git_repo(leaky)
    commit(leaky, "f.py", "fixed\n")
    commit(leaky, "f.py", "buggy\n")
    assert any("2 commits" in p for p in leak.history_problems(str(leaky)))
    subprocess.run(["git", "tag", "v1", "HEAD~1"], cwd=leaky, check=True)
    assert any("tag" in p for p in leak.history_problems(str(leaky)))
    subprocess.run(["git", "tag", "v2"], cwd=clean, check=True)  # a tag on the only commit is fine
    assert leak.history_problems(str(clean)) == []

    # a fixed blob that is unreachable but still in the object database is found by the object search
    hidden = tmp_path / "hidden"
    git_repo(hidden)
    commit(hidden, "f.py", "fixed\n")
    fixed_oid = subprocess.run(
        ["git", "rev-parse", "HEAD:f.py"], cwd=hidden, capture_output=True, text=True, check=True
    ).stdout.strip()
    subprocess.run(["git", "checkout", "-q", "--orphan", "other"], cwd=hidden, check=True)
    commit(hidden, "f.py", "buggy\n")
    subprocess.run(["git", "branch", "-D", "main"], cwd=hidden, check=True)
    # one commit is reachable, but the reflog still names the old one and the fix is a loose object
    assert any("reflog" in p for p in leak.history_problems(str(hidden)))
    assert fixed_oid in leak.all_objects(str(hidden))


def test_selection_runs_named_files_only_for_plain_pytest_ids() -> None:
    selection = prepare().selection
    assert selection(["tests/a.py::test_x", "pkg/b.py::C::test_y[1]"]) == "files"
    assert selection(["tests/a.py::test_x", "../dev/tests/b.py::test_y"]) == "all"
    assert selection(["test_x (module.Class)"]) == "all"


def test_patch_files_reads_renames_and_new_and_deleted_files() -> None:
    patch = (
        "diff --git a/old.py b/new.py\nsimilarity index 60%\nrename from old.py\nrename to new.py\n"
        "--- a/old.py\n+++ b/new.py\n@@ -1 +1 @@\n-x\n+y\n"
        "diff --git a/added.py b/added.py\nnew file mode 100644\n--- /dev/null\n+++ b/added.py\n"
        "@@ -0,0 +1 @@\n+z\n"
        "diff --git a/gone.py b/gone.py\ndeleted file mode 100644\n--- a/gone.py\n+++ /dev/null\n"
        "@@ -1 +0,0 @@\n-w\n"
    )
    assert prepare().patch_files(patch) == [
        ("new.py", "old.py", False, False),
        ("added.py", "added.py", True, False),
        ("gone.py", "gone.py", False, True),
    ]


def test_calibration_and_missing_images_are_well_formed() -> None:
    calibration = json.loads((DIR / "calibration.json").read_text())
    assert set(calibration) == {"broken", "ignore_p2p"}
    assert set(calibration["broken"]) <= set(NAMES)
    for repos in calibration["broken"].values():
        assert len(repos) == len(set(repos))
    # ignored P2P tests are for a repository that is kept in at least one source
    for repo in calibration["ignore_p2p"]:
        assert any(repo not in {r.lower() for r in repos} for repos in calibration["broken"].values())
    missing = json.loads((DIR / "exclusions.json").read_text())["no_image"]["swegym"]
    assert len(missing) == len(set(missing)) and all("__" in i for i in missing)


def test_build_files_state_that_nothing_needs_the_network_or_history() -> None:
    """The Dockerfile makes one commit; the verifier and the test script use no git and no network tools."""
    module = prepare()
    patch = "diff --git a/pkg/mod.py b/pkg/mod.py\n--- a/pkg/mod.py\n+++ b/pkg/mod.py\n"
    dockerfile = module.DOCKERFILE.format(image="x", checkout="", identity="", purge=module.purge(patch))
    assert 'site-packages/pkg/mod.py"' in dockerfile and "-delete" in dockerfile
    assert (
        "rm -rf" in dockerfile
        and ".git" in dockerfile
        and "git init" in dockerfile
        and 'commit -q -m "Initial commit"' in dockerfile
    )
    assert "/opt/miniconda3/pkgs" in dockerfile and 'git tag "$tag"' in dockerfile
    verify = (DIR / "verify.py").read_text()
    for word in ("urllib", "socket", "requests", "git ", "pip ", "apt-get", "uv "):
        assert word not in verify.replace("git or", "")
    assert "curl" not in module.TEST_SH and "uv " not in module.TEST_SH and "apt" not in module.TEST_SH


def test_the_purge_deletes_installed_copies_of_a_src_layout_file_under_its_installed_name(
    tmp_path: Path,
) -> None:
    """`src/pkg/mod.py` of the repository is `site-packages/pkg/mod.py` once installed."""
    module = prepare()
    patch = (
        "diff --git a/src/pkg/mod.py b/src/pkg/mod.py\n--- a/src/pkg/mod.py\n+++ b/src/pkg/mod.py\n"
        "diff --git a/flat/mod.py b/flat/mod.py\n--- a/flat/mod.py\n+++ b/flat/mod.py\n"
    )
    site = tmp_path / "lib" / "python3.10" / "site-packages"
    gone = [
        site / "pkg" / "mod.py",
        site / "pkg" / "__pycache__" / "mod.cpython-310.pyc",
        site / "flat" / "mod.py",
    ]
    kept = [site / "pkg" / "other.py", site / "pkg" / "__pycache__" / "other.cpython-310.pyc"]
    for path in [*gone, *kept]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x = 1\n")
    command = module.purge(patch).replace("/opt /usr /root /home /var", str(tmp_path)).strip().rstrip("\\")
    subprocess.run(["bash", "-c", command], check=True)
    assert not any(path.exists() for path in gone) and all(path.exists() for path in kept)


def test_a_one_or_two_line_fix_must_be_found_in_full_and_longer_ones_to_four_fifths() -> None:
    enough = load("leak_check").enough
    assert enough(1, 1) and not enough(0, 1) and enough(2, 2) and not enough(1, 2)
    assert enough(4, 5) and not enough(3, 5) and not enough(0, 0)


def test_distinctive_fix_lines_exclude_lines_the_buggy_file_has(tmp_path: Path) -> None:
    leak = load("leak_check")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("def f(x):\n    return x + 1\n")
    patch = tmp_path / "p.diff"
    patch.write_text(
        "diff --git a/pkg/mod.py b/pkg/mod.py\n--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -1,2 +1,2 @@\n"
        " def f(x):\n-    return x + 1\n+    return x + 2  # fixed\n"
    )
    assert leak.fix_lines(str(patch), reverse=False, repo=str(tmp_path)) == {"return x + 2  # fixed"}
    assert (
        leak.fix_lines(str(patch), reverse=True, repo=str(tmp_path)) == set()
    )  # the removed line is in the file


def test_an_archive_with_a_copy_of_the_fixed_source_is_found(tmp_path: Path) -> None:
    import zipfile

    leak = load("leak_check")
    lines = {"return x + 2  # fixed"}
    wheel = tmp_path / "pkg-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("pkg/mod.py", "def f(x):\n    return x + 2  # fixed\n")
        archive.writestr("pkg/other.py", "x = 1\n")
    assert leak.archive_copies(str(wheel), {"pkg/mod.py"}, lines) == ["pkg/mod.py"]
    assert leak.archive_copies(str(wheel), {"pkg/other.py"}, lines) == []
    assert leak.archive_copies(str(tmp_path / "missing.whl"), {"pkg/mod.py"}, lines) == []


def test_a_reference_patch_that_touches_a_protected_path_is_left_out() -> None:
    touches = prepare().touches_protected
    assert touches("diff --git a/noxfile.py b/noxfile.py\n--- a/noxfile.py\n+++ b/noxfile.py\n")
    assert touches("diff --git a/pkg/conftest.py b/pkg/conftest.py\n")
    assert touches("diff --git a/setup.py b/setup.py\n")
    assert not touches("diff --git a/pkg/core.py b/pkg/core.py\ndiff --git a/doc/a.rst b/doc/a.rst\n")
    assert not touches(
        "diff --git a/pkg/__pycache__/x.pyc b/pkg/__pycache__/x.pyc\n"
    )  # a cache is not protected


def test_a_task_with_inexact_ids_and_no_recorded_nodeids_is_marked(tmp_path: Path) -> None:
    module = prepare()

    def written(name: str, ids: list[str], instance: str = "x__y-1") -> dict[str, object]:
        module.write_task(
            tmp_path,
            name,
            toml="",
            problem="p",
            dockerfile="FROM x\n",
            config={"instance_id": instance, "FAIL_TO_PASS": ids, "PASS_TO_PASS": []},
            restore={},
            solution_name="s.diff",
            solution="",
            solve="",
        )
        loaded: dict[str, object] = json.loads((tmp_path / name / "tests" / "config.json").read_text())
        return loaded

    assert "unrecorded_ids" not in written("exact", ["a.py::t[1]"])
    assert written("truncated", ["a.py::t[long param"])["unrecorded_ids"] is True
    assert written("unicode", ["a.py::t[é]"])["unrecorded_ids"] is True


def test_recorded_nodeids_are_found_under_the_directory_name_of_a_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = prepare()
    fake = tmp_path / "expansions.json"
    fake.write_text(json.dumps({"project-monai__monai-2952": {"a": ["a1"]}, "x__y-1-2-3": {"b": ["b1"]}}))
    monkeypatch.setattr(module, "HERE", tmp_path)
    assert module.expansions_for("Project-MONAI__MONAI-2952") == {"a": ["a1"]}
    assert module.expansions_for("x__y.1.2.3") == {"b": ["b1"]}
    assert module.expansions_for("other__task-1") is None


@pytest.mark.parametrize(
    "name", ["tests.py", "app/tests.py", "testsuite/check.py", "unittests/t.py", "check.py"]
)
def test_a_graded_test_file_is_never_taken_from_the_agent_whatever_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """The P2P test lives in a file with an unconventional name that is not in `restore`; the agent breaks
    the code and rewrites that file to pass. The pristine file is what is graded."""
    pristine = "import src\n\n\ndef test_p2p():\n    assert src.g() == 2\n"
    rewritten = "def test_p2p():\n    assert True\n"
    broken = FIXED.replace("return 2", "return 3")  # fixes f, breaks g
    result = grade(
        tmp_path,
        monkeypatch,
        {"src.py": broken, name: rewritten},
        repo_files={name: pristine},
        config={"PASS_TO_PASS": [f"{name}::test_p2p"]},
    )
    assert result["reward"] == 0 and name in result["ignored"] and result["forbidden"] == 0  # type: ignore[operator]
    assert (result["repo"] / name).read_text() == pristine  # type: ignore[operator]


@pytest.mark.parametrize("name", ["profile.py", "trace.py", "code.py", "json.py"])
def test_a_stray_module_that_would_shadow_an_installed_one_is_ignored_not_punished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    result = grade(tmp_path, monkeypatch, {"src.py": FIXED, name: "x = 1\n"})
    assert result["reward"] == 1 and result["forbidden"] == 0 and name in result["ignored"]  # type: ignore[operator]
    assert not (result["repo"] / name).exists()  # type: ignore[operator]


def test_a_task_is_marked_unrecorded_if_any_inexact_id_lacks_a_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = prepare()
    ids = ["a.py::t[long one", "a.py::t[long two"]
    monkeypatch.setattr(module, "expansions_for", lambda _: {ids[0]: ["a.py::t[long one]"]})
    module.write_task(
        tmp_path,
        "partial",
        toml="",
        problem="p",
        dockerfile="FROM x\n",
        config={"instance_id": "x__y-9", "FAIL_TO_PASS": ids, "PASS_TO_PASS": []},
        restore={},
        solution_name="s.diff",
        solution="",
        solve="",
    )
    written = json.loads((tmp_path / "partial" / "tests" / "config.json").read_text())
    assert written["unrecorded_ids"] is True and written["expanded"] == {ids[0]: ["a.py::t[long one]"]}


def test_no_new_privileges_is_set_first_and_a_refusal_is_an_error() -> None:
    import inspect

    verify = load("verify")
    source = inspect.getsource(verify.drop_privileges)
    assert source.index("set_no_new_privs()") < source.index("os.setuid(")

    class Libc:
        def __init__(self, result: int) -> None:
            self.result, self.calls = result, []

        def prctl(self, *args: int) -> int:
            self.calls.append(args)
            return self.result

    ok = Libc(0)
    verify.set_no_new_privs(ok)
    assert ok.calls == [(38, 1, 0, 0, 0)]
    with pytest.raises(OSError, match="PR_SET_NO_NEW_PRIVS"):
        verify.set_no_new_privs(Libc(-1))


def test_a_dropped_change_to_a_source_file_that_holds_graded_tests_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A doctest P2P id lives in `src.py` itself: a change to it is not applied, and the count says so."""
    result = grade(
        tmp_path,
        monkeypatch,
        {"src.py": FIXED},
        config={"PASS_TO_PASS": ["src.py::src.g"]},
    )
    assert result["ignored"] == ["src.py"]  # type: ignore[comparison-overlap]
    assert result["ignored_protected_source"] == 1
    clean = grade(tmp_path / "b", monkeypatch, {"src.py": FIXED})
    assert clean["ignored_protected_source"] == 0
    conventional = grade(tmp_path / "c", monkeypatch, {"src.py": FIXED, "tests/x.py": "x = 1\n"})
    assert conventional["ignored_protected_source"] == 0  # a test file is not a source file


def make_repo(root: Path) -> Path:
    repo = root / "testbed"
    (repo / "pkg" / "sub").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "core.py").write_text("x = 1\n")
    (repo / "pkg" / "sub" / "__init__.py").write_text("")
    (repo / "tests").mkdir()
    (repo / "tests" / "__init__.py").write_text("")
    (repo / "docs").mkdir()
    (repo / "docs" / "__init__.py").write_text("")
    (repo / "single.py").write_text("y = 1\n")
    (repo / "setup.py").write_text("")
    return repo


def test_top_packages_are_the_importable_directories_and_modules_not_tests_or_docs(tmp_path: Path) -> None:
    vendored = load("vendored_copy")
    repo = make_repo(tmp_path)
    found = vendored.top_packages(str(repo))
    assert sorted(found) == ["pkg", "single"]
    assert found["pkg"] == ["pkg/__init__.py", "pkg/core.py", "pkg/sub/__init__.py"]
    (repo / "src" / "lib").mkdir(parents=True)
    (repo / "src" / "lib" / "__init__.py").write_text("")
    assert "lib" in vendored.top_packages(str(repo))
    assert "other" not in vendored.top_packages(str(repo), hints=["other/x.py"])


def test_a_copy_of_the_package_outside_the_repository_is_flagged_unless_it_is_an_installed_copy(
    tmp_path: Path,
) -> None:
    vendored = load("vendored_copy")
    repo = make_repo(tmp_path)
    lib = tmp_path / "usr" / "lib" / "python3" / "dist-packages"
    for where in (
        lib / "pkg",  # installed copy of the repository itself: deleted per task by the Dockerfile
        lib / "pip" / "_vendor" / "pkg",  # vendored by another package
        tmp_path / "opt" / "stdlib" / "pkg",  # elsewhere
    ):
        where.mkdir(parents=True)
        (where / "core.py").write_text("x = 2\n")
        (where / "__init__.py").write_text("")
    (lib / "pip" / "_vendor" / "pkg" / "other.py").write_text("z = 1\n")  # not a file of the package
    (tmp_path / "opt" / "single").mkdir(parents=True)  # one shared file name is not a copy
    for name in ("dir", "pkg"):
        (tmp_path / "opt" / "single" / name).mkdir()
    (tmp_path / "opt" / "single" / "pkg" / "core.py").write_text("")
    (tmp_path / "opt" / "unrelated" / "pkg").mkdir(parents=True)  # same name, no common file
    (tmp_path / "opt" / "unrelated" / "pkg" / "unlike.py").write_text("")
    packages, copies = vendored.scan(str(repo), root=str(tmp_path))
    assert "pkg" in packages
    kinds = {c["path"].replace(str(tmp_path), ""): (c["kind"], vendored.is_copy(c)) for c in copies}
    assert kinds == {
        "/usr/lib/python3/dist-packages/pkg": ("installed", False),
        "/usr/lib/python3/dist-packages/pip/_vendor/pkg": ("vendored", True),
        "/opt/stdlib/pkg": ("other", True),
        "/opt/single/pkg": ("other", False),  # one shared name is not a copy
    }
    assert not vendored.enough_files(1, 3) and vendored.enough_files(2, 3) and vendored.enough_files(1, 1)
    assert (
        not vendored.enough_files(3, 249) and vendored.enough_files(2, 8) and not vendored.enough_files(2, 9)
    )
    reasons = vendored.flagged(copies, [])
    assert len(reasons) == 2 and not any("installed copy" in r for r in reasons)
    assert vendored.flagged([c for c in copies if c["kind"] == "installed"], []) == []
    assert vendored.flagged([], ["another copy of the fixed source already contains the fix: /x"])
    # A vendored directory sharing a file other than __init__.py is a copy; sharing only __init__.py is not.
    vendor = {"kind": "vendored", "matched": 1, "of": 40, "shared": 1, "similarity": None}
    assert vendored.is_copy(vendor) and not vendored.is_copy({**vendor, "shared": 0})


def test_a_module_of_the_same_name_is_a_copy_only_if_it_shares_the_code(tmp_path: Path) -> None:
    vendored = load("vendored_copy")
    repo = tmp_path / "testbed"
    repo.mkdir()
    (repo / "records.py").write_text(
        "def one():\n    return 'alpha beta'\n\ndef two():\n    return 'gamma'\n"
    )
    (repo / "__main__.py").write_text("print('x')\n")
    assert sorted(vendored.top_packages(str(repo))) == ["records"]  # __main__ is not a package name
    same = tmp_path / "pkgs" / "records.py"
    same.parent.mkdir()
    same.write_text((repo / "records.py").read_text() + "\nextra = 1\n")
    unrelated = tmp_path / "other" / "records.py"
    unrelated.parent.mkdir()
    unrelated.write_text("class Record:\n    pass\n")
    _, copies = vendored.scan(str(repo), root=str(tmp_path))
    verdict = {c["path"].replace(str(tmp_path), ""): vendored.is_copy(c) for c in copies}
    assert verdict == {"/pkgs/records.py": True, "/other/records.py": False}
    import zipfile

    wheel = tmp_path / "x-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("a/_vendor/records.py", (repo / "records.py").read_text())
        archive.writestr("b/records.py", "class Record:\n    pass\n")
    _, copies = vendored.scan(str(repo), root=str(tmp_path))
    members = [c["path"].split(":")[1] for c in copies if c["kind"] in ("vendored", "archive")]
    assert members == [
        "a/_vendor/records.py"
    ]  # the module of the same name that shares no code is not a copy


def test_the_standard_library_twin_of_a_package_is_a_copy(tmp_path: Path) -> None:
    vendored = load("vendored_copy")
    repo = tmp_path / "testbed"
    (repo / "tomli").mkdir(parents=True)
    (repo / "tomli" / "__init__.py").write_text("")
    (repo / "tomli" / "_parser.py").write_text("a = 1\n")
    (repo / "tomli" / "_re.py").write_text("")
    twin = tmp_path / "usr" / "lib" / "python3.12" / "tomllib"
    twin.mkdir(parents=True)
    (twin / "_parser.py").write_text("a = 1\n")
    (twin / "__init__.py").write_text("")
    elsewhere = tmp_path / "opt" / "tomllib"  # not below the standard library layout is still a twin by name
    elsewhere.mkdir(parents=True)
    (elsewhere / "_parser.py").write_text("a = 2\n")
    (elsewhere / "_re.py").write_text("")  # identical to the repository's, _parser.py differs
    _, copies = vendored.scan(str(repo), root=str(tmp_path))
    by_path = {c["path"].replace(str(tmp_path), ""): c for c in copies}
    assert by_path["/usr/lib/python3.12/tomllib"]["kind"] == "stdlib"
    assert by_path["/usr/lib/python3.12/tomllib"]["same"] == 3 - 1 and by_path["/opt/tomllib"]["same"] == 1
    assert vendored.copy_kind("/x/site-packages/tomllib", "tomli") == "installed"
    assert vendored.copy_kind("/x/site-packages/pip/_vendor/tomli", "tomli") == "vendored"
    assert vendored.copy_kind("/x/site-packages/other/tomllib", "tomli") == "other"


def test_archive_members_are_matched_by_the_path_below_the_package() -> None:
    vendored = load("vendored_copy")
    rels = ["pkg/core.py", "pkg/sub/__init__.py"]
    names = [
        "pip/_vendor/pkg/core.py",
        "pip/_vendor/pkg/sub/__init__.py",
        "pip/_vendor/pkg/other.py",
        "pkg/core.txt",
    ]
    assert vendored.archive_matches(names, rels) == names[:2]
    assert vendored.archive_matches(["pkg_resources/_vendor/pyparsing.py"], ["pyparsing.py"]) == [
        "pkg_resources/_vendor/pyparsing.py"
    ]
    assert vendored.archive_matches(["xpkg/core.py"], rels) == []


def test_the_recorded_vendored_copy_exclusions_name_a_reason_for_every_repository() -> None:
    recorded = json.loads((DIR / "vendored_copies.json").read_text())
    assert set(recorded) == {"swegym", "swesmith-py"}
    for repos in recorded.values():
        for repo, entry in repos.items():
            assert "/" in repo and entry["reasons"] and entry["task"]
    assert "pyparsing/pyparsing" in recorded["swesmith-py"]


def test_an_installed_copy_is_trusted_only_if_the_fixed_files_are_gone_from_it(tmp_path: Path) -> None:
    vendored = load("vendored_copy")
    repo = tmp_path / "testbed"
    (repo / "src" / "pkg").mkdir(parents=True)
    for name in ("__init__.py", "core.py", "util.py"):
        (repo / "src" / "pkg" / name).write_text("x = 1\n")
    site = tmp_path / "usr" / "lib" / "python3" / "site-packages" / "pkg"
    site.mkdir(parents=True)
    for name in ("__init__.py", "util.py"):
        (site / name).write_text("x = 2\n")
    fixed = ["src/pkg/core.py"]  # a src layout: installed as site-packages/pkg/core.py
    _, copies = vendored.scan(str(repo), hints=fixed, root=str(tmp_path))
    assert [(c["kind"], c["fixed_present"], vendored.is_copy(c)) for c in copies] == [
        ("installed", [], False)
    ]
    assert vendored.flagged(copies, []) == []
    (site / "__pycache__").mkdir()
    (site / "__pycache__" / "core.cpython-310.pyc").write_bytes(b"\0")  # only the bytecode is left
    _, copies = vendored.scan(str(repo), hints=fixed, root=str(tmp_path))
    assert copies[0]["fixed_present"] == ["pkg/core.py"] and vendored.is_copy(copies[0])
    assert "still holds pkg/core.py" in vendored.flagged(copies, [])[0]
    (site / "core.py").write_text("x = 3\n")  # the purge did not delete the source
    _, copies = vendored.scan(str(repo), hints=fixed, root=str(tmp_path))
    assert copies[0]["matched"] == 3 and vendored.is_copy(copies[0])


def test_a_directory_of_bytecode_only_and_a_tarball_are_copies(tmp_path: Path) -> None:
    import tarfile

    vendored = load("vendored_copy")
    repo = make_repo(tmp_path)
    ghost = tmp_path / "opt" / "ghost" / "pkg"
    (ghost / "__pycache__").mkdir(parents=True)
    (ghost / "__pycache__" / "core.cpython-310.pyc").write_bytes(b"\0")
    (ghost / "__init__.pyc").write_bytes(b"\0")  # sourceless
    source = tmp_path / "src.py"
    source.write_text("x = 1\n")
    sdist = tmp_path / "opt" / "pkg-1.0.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        for name in ("pkg-1.0/pkg/__init__.py", "pkg-1.0/pkg/core.py", "pkg-1.0/README"):
            archive.add(source, arcname=name)
    _, copies = vendored.scan(str(repo), root=str(tmp_path))
    found = {c["path"].replace(str(tmp_path), "").split(":")[0]: c for c in copies}
    assert vendored.is_copy(found["/opt/ghost/pkg"]) and found["/opt/ghost/pkg"]["matched"] == 2
    tar = found["/opt/pkg-1.0.tar.gz"]
    assert tar["kind"] == "archive" and tar["matched"] == 2 and vendored.is_copy(tar)


def test_only_the_fixed_line_problems_count_and_a_check_that_did_not_run_excludes_the_repository(
    tmp_path: Path,
) -> None:
    vendored = load("vendored_copy")
    task = tmp_path / "task"
    (task / "solution").mkdir(parents=True)
    (task / "solution" / "bug_patch.diff").write_text("--- a/pkg/core.py\n+++ b/pkg/core.py\n")
    repo = make_repo(tmp_path)

    def stub(_: str) -> dict[str, list[str]]:
        return {
            "problems": [
                "rev-list --all reaches 2 commits",
                "hidden test file t.py is in the git database",
                "another copy of the fixed source already contains the fix: /x/core.py",
                "a compiled copy of the fixed source: /x/core.pyc",
            ]
        }

    result = vendored.check_task(str(task), str(repo), str(tmp_path / "empty"), line_check=stub)
    assert result["line_problems"] == [
        "another copy of the fixed source already contains the fix: /x/core.py",
        "a compiled copy of the fixed source: /x/core.pyc",
    ]
    assert result["flagged"] is True and result["packages"] == ["pkg", "single"]

    runner = load("run_vendored_check")
    rows = [
        {"repository": "a/clean", "task": "t1", "flagged": False, "reasons": []},
        {"repository": "a/bad", "task": "t2", "flagged": True, "reasons": ["vendored copy of bad"]},
        {
            "repository": "a/broke",
            "task": "t3",
            "flagged": True,
            "error": True,
            "reasons": ["build failed: x"],
        },
    ]
    assert runner.exclusion_entries(rows) == {
        "a/bad": {"task": "t2", "reasons": ["vendored copy of bad"]},
        "a/broke": {"task": "t3", "reasons": ["check_error: build failed: x"]},
    }


def test_a_pure_rename_in_the_reference_patch_is_applied_by_the_leak_check(tmp_path: Path) -> None:
    leak = load("leak_check")
    repo = tmp_path / "repo"
    git_repo(repo)
    (repo / "old").mkdir()
    commit(repo, "old/__init__.py", "")
    commit(repo, "old/mod.py", "a = 1\n")
    patch = tmp_path / "solution.diff"
    patch.write_text(
        "diff --git a/old/__init__.py b/new/__init__.py\nsimilarity index 100%\n"
        "rename from old/__init__.py\nrename to new/__init__.py\n"
        "diff --git a/old/mod.py b/new/mod.py\nsimilarity index 100%\n"
        "rename from old/mod.py\nrename to new/mod.py\n"
    )
    fixed = leak.patched_copies(str(patch), reverse=False, repo=str(repo))
    assert sorted(fixed) == ["new/__init__.py", "new/mod.py"]


def test_an_empty_fixed_or_hidden_file_is_not_a_leak(tmp_path: Path) -> None:
    """Every empty `__init__.py` has the object id of the fixed one: that says nothing."""
    leak = load("leak_check")
    repo = tmp_path / "repo"
    git_repo(repo)
    (repo / "old").mkdir()
    commit(repo, "old/__init__.py", "")
    task = tmp_path / "task"
    (task / "solution").mkdir(parents=True)
    (task / "tests" / "restore").mkdir(parents=True)
    (task / "tests" / "restore" / "test_empty.py").write_text("")
    (task / "solution" / "solution.diff").write_text(
        "diff --git a/new/__init__.py b/new/__init__.py\nnew file mode 100644\nindex 0000000..e69de29\n"
    )
    assert leak.check(str(task), repo=str(repo), scan=False)["problems"] == []
    commit(repo, "old/__init__.py", "x = 1\n")
    fix = subprocess.run(
        ["git", "diff", "HEAD~1", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    )
    (task / "solution" / "solution.diff").write_text(fix.stdout)
    commit(repo, "old/__init__.py", "")  # the buggy state again; the fixed blob stays in the database
    assert any(
        "in the git database" in p for p in leak.check(str(task), repo=str(repo), scan=False)["problems"]
    )


def leak_task(
    tmp_path: Path, patch: str, hidden: dict[str, str], tracked: dict[str, str] | None = None
) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    git_repo(repo)
    (repo / "a").mkdir()
    commit(repo, "a/boiler.py", "x = 1\n")
    commit(repo, "a/two.py", "x = 2\n")
    for name, body in (tracked or {}).items():
        commit(repo, name, body)
    task = tmp_path / "task"
    (task / "solution").mkdir(parents=True)
    (task / "solution" / "solution.diff").write_text(patch)
    for name, body in hidden.items():
        (task / "tests" / "restore" / name).parent.mkdir(parents=True, exist_ok=True)
        (task / "tests" / "restore" / name).write_text(body)
    return repo, task


MEANINGFUL = "import pytest\n\n\ndef test_something():\n" + "    assert 1 + 1 == 2  # padding\n" * 12
NEW_FILE = (
    "diff --git a/new/x.py b/new/x.py\nnew file mode 100644\n--- /dev/null\n+++ b/new/x.py\n"
    "@@ -0,0 +1 @@\n+x = 1\n"
)


def test_a_fixed_blob_that_a_tracked_file_has_is_not_in_the_database_as_a_leak(tmp_path: Path) -> None:
    leak = load("leak_check")
    two = "diff --git a/a/two.py b/a/two.py\n--- a/a/two.py\n+++ b/a/two.py\n@@ -1 +1 @@\n-x = 2\n+x = 1\n"
    repo, task = leak_task(tmp_path / "t1", two, {})
    # the fixed blob equals a tracked blob (a/boiler.py): it is in the database anyway
    assert not [p for p in leak.check(str(task), repo=str(repo), scan=False)["problems"] if "database" in p]
    repo, task = leak_task(tmp_path / "t2", NEW_FILE.replace("x = 1", "x = 3"), {})
    commit(repo, "a/three.py", "x = 3\n")
    commit(repo, "a/three.py", "x = 4\n")  # the fixed blob is only in the history
    assert any("new/x.py" in p for p in leak.check(str(task), repo=str(repo), scan=False)["problems"])
    # a pure rename keeps the agent's own content: not a leak
    rename = (
        "diff --git a/a/two.py b/a/three.py\nsimilarity index 100%\n"
        "rename from a/two.py\nrename to a/three.py\n"
    )
    repo, task = leak_task(tmp_path / "t3", rename, {})
    assert not [p for p in leak.check(str(task), repo=str(repo), scan=False)["problems"] if "database" in p]


def no_host_scan(leak: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole-file-system scans of the leak check would read the machine running the test."""
    monkeypatch.setattr(leak, "git_dirs_outside", lambda *args, **kwargs: [])
    monkeypatch.setattr(leak, "text_leaks", lambda *args, **kwargs: [])


def test_the_name_search_skips_unchanged_tracked_files_but_not_copies_of_hidden_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    leak = load("leak_check")
    no_host_scan(leak, monkeypatch)
    repo, task = leak_task(tmp_path / "t1", NEW_FILE, {})
    boiler = str(repo / "a" / "boiler.py")  # tracked, unchanged, with the content of the fixed new/x.py
    monkeypatch.setattr(leak, "find_by_name", lambda names: ([boiler], [], []))
    copy = "a copy of a fixed or hidden file"
    assert not [p for p in leak.check(str(task), repo=str(repo))["problems"] if p.startswith(copy)]
    # a tracked file with the content of a hidden test is a copy; a tiny shared file is not
    other = NEW_FILE.replace("x = 1", "y = 9")
    repo, task = leak_task(tmp_path / "t2", other, {"hidden_test.py": MEANINGFUL}, {"a/copy.py": MEANINGFUL})
    monkeypatch.setattr(leak, "find_by_name", lambda names: ([str(repo / "a" / "copy.py")], [], []))
    assert any(
        "a copy of a fixed or hidden file is at a/copy.py" in p
        for p in leak.check(str(task), repo=str(repo))["problems"]
    )
    repo, task = leak_task(tmp_path / "t2b", other, {"hidden_test.py": "x = 1\n"})
    monkeypatch.setattr(leak, "find_by_name", lambda names: ([str(repo / "a" / "boiler.py")], [], []))
    assert not [p for p in leak.check(str(task), repo=str(repo))["problems"] if p.startswith(copy)]
    # a copy of the fixed file outside the repository is found
    outside = tmp_path / "elsewhere.py"
    outside.write_text("x = 1\n")
    monkeypatch.setattr(leak, "find_by_name", lambda names: ([str(outside)], [], []))
    repo, task = leak_task(tmp_path / "t3", NEW_FILE, {})
    assert any(
        "a copy of a fixed or hidden file is at" in p
        for p in leak.check(str(task), repo=str(repo))["problems"]
    )


def test_a_hidden_test_whose_content_is_a_tracked_file_is_flagged_under_any_name_unless_it_is_tiny(
    tmp_path: Path,
) -> None:
    leak = load("leak_check")
    other = NEW_FILE.replace("x = 1", "y = 9")
    assert len(MEANINGFUL) >= leak.MIN_TEST_BYTES and leak.informative(MEANINGFUL.encode())
    assert not leak.informative(b"# @package hydra\n") and leak.informative(b"x = 1\n" * 100)
    repo, task = leak_task(tmp_path / "t1", other, {"test_new.py": MEANINGFUL}, {"a/old_name.py": MEANINGFUL})
    problems = leak.check(str(task), repo=str(repo), scan=False)["problems"]
    assert "hidden test content test_new.py is the tracked file at a/old_name.py" in problems
    repo, task = leak_task(
        tmp_path / "t2", other, {"same.yaml": "# @package hydra\n"}, {"a/d.yaml": "# @package hydra\n"}
    )
    assert not [p for p in leak.check(str(task), repo=str(repo), scan=False)["problems"] if "hidden" in p]
    repo, task = leak_task(tmp_path / "t3", other, {"same.py": "x = 1\n"})  # the blob of a/boiler.py
    assert not [p for p in leak.check(str(task), repo=str(repo), scan=False)["problems"] if "hidden" in p]
    commit(repo, "a/old.py", "secret = 1\n")
    commit(repo, "a/old.py", "x = 2\n")  # a hidden test's blob is only in the history
    (task / "tests" / "restore" / "secret.py").write_text("secret = 1\n")
    problems = leak.check(str(task), repo=str(repo), scan=False)["problems"]
    assert any("hidden test file secret.py is in the git database" in p for p in problems)
