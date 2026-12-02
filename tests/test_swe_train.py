# ruff: noqa: S603, S607
"""SWE-Gym and SWE-smith-py training configs (configs/datasets/swe-train, docs/DATASETS.md)."""

import importlib.util
import json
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
DATA = Path("/data3/users/oliver/experiments/agentlab/datasets/out-full")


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


def test_verifier_parses_pytest_output_and_matches_truncated_and_unicode_ids() -> None:
    verify = load("verify")
    log = "\n".join(
        [
            "tests/a.py::test_x PASSED                    [ 10%]",
            "\x1b[32mtests/a.py::test_y[p q]\x1b[0m FAILED   [ 20%]",
            "PASSED tests/b.py::test_z[long param one]",
            "FAILED tests/b.py::test_w - AssertionError: no",
            "tests/c.py::test_u SKIPPED",
        ]
    )
    seen = verify.parse(log)
    assert seen["tests/a.py::test_x"] == "PASSED" and seen["tests/a.py::test_y[p q]"] == "FAILED"
    assert seen["tests/b.py::test_w"] == "FAILED" and seen["tests/c.py::test_u"] == "SKIPPED"
    assert verify.lookup("tests/b.py::test_z[long", seen) == "PASSED"  # truncated id
    assert verify.lookup("tests/b.py::test_missing", seen) is None
    assert (
        verify.problematic("t.py::t[abc")
        and verify.problematic("t.py::t[\u00e9]")
        and not verify.problematic("t.py::t")
    )


def run_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, test_body: str, restore_body: str | None
) -> dict[str, object]:
    """Run verify.py against a throw-away repository and tests directory."""
    verify = load("verify")
    repo, tests, logs = tmp_path / "repo", tmp_path / "tests", tmp_path / "logs"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "test_a.py").write_text(test_body)
    (tests / "restore" / "pkg").mkdir(parents=True)
    restored = ["pkg/test_a.py"] if restore_body is not None else []
    if restore_body is not None:
        (tests / "restore" / "pkg" / "test_a.py").write_text(restore_body)
    config = {
        "FAIL_TO_PASS": ["pkg/test_a.py::test_fix"],
        "PASS_TO_PASS": ["pkg/test_a.py::test_keep"],
        "selection": "ids",
        "pytest_args": ["-rA", "--color=no", "--tb=no", "-p", "no:cacheprovider"],
        "restore": restored,
        "delete": [],
    }
    (tests / "config.json").write_text(json.dumps(config))
    for name, value in (("REPO", str(repo)), ("TESTS", str(tests)), ("LOGS", str(logs))):
        monkeypatch.setattr(verify, name, value)
    verify.main()
    assert (logs / "reward.txt").read_text() in {"0\n", "1\n"}
    return {
        "reward": (logs / "reward.txt").read_text().strip(),
        **json.loads((logs / "details.json").read_text()),
    }


GOOD = "def test_fix():\n    assert True\n\n\ndef test_keep():\n    assert True\n"
BAD = "def test_fix():\n    assert False\n\n\ndef test_keep():\n    assert True\n"


def test_verifier_rewards_only_a_fix_and_ignores_edits_to_the_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the agent's copy of the test file fails; the hidden copy (restored at verification) passes
    assert run_verifier(tmp_path / "a", monkeypatch, BAD, GOOD)["reward"] == "1"
    # the agent weakened the tests, but the hidden copy still fails: no reward
    assert run_verifier(tmp_path / "b", monkeypatch, GOOD, BAD)["reward"] == "0"


def test_verifier_gives_no_reward_when_a_test_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    details = run_verifier(tmp_path, monkeypatch, "def test_keep():\n    assert True\n", None)
    assert details["reward"] == "0" and details["f2p_not_passed"] == ["pkg/test_a.py::test_fix"]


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
    dockerfile = module.DOCKERFILE.format(image="x", checkout="", identity="")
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
