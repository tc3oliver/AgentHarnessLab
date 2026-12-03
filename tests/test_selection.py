import json
import tomllib
from pathlib import Path

import pytest
import yaml
from conftest import make_task

from agent_harness_lab.core.config import DatasetConfig, canonical_hash
from agent_harness_lab.dataset.loaders import LocalDataset, tasks_hash
from agent_harness_lab.dataset.splits import SplitBody, SplitFile, SplitPart
from agent_harness_lab.errors import ConfigError
from agent_harness_lab.training import selection as sel

REPOS = {"acme/alpha": 6, "acme/beta.js": 4, "Zed/Gamma": 5, "acme/delta": 3}
"""Repository to number of tasks. Ids look like the real ones: owner__name-N, dots turned into dashes."""
VALIDATION = {"Zed/Gamma", "acme/delta"}


def task_id(repo: str, n: int) -> str:
    return f"{repo.replace('/', '__').replace('.', '-')}-{n}"


@pytest.fixture
def source(tmp_path: Path) -> tuple[DatasetConfig, SplitFile]:
    return build_source(tmp_path)


def build_source(tmp_path: Path, blank: frozenset[str] = frozenset()) -> tuple[DatasetConfig, SplitFile]:
    root = tmp_path / "data"
    ids: dict[str, list[str]] = {"train": [], "validation": []}
    for repo, count in REPOS.items():
        for n in range(count):
            body = "  \n" if task_id(repo, n) in blank else f"{repo} {n}"
            make_task(root, task_id(repo, n), repository=repo, body=body)
            ids["validation" if repo in VALIDATION else "train"].append(task_id(repo, n))
    config = DatasetConfig.model_validate(
        {"name": "toy-train", "source": {"type": "local", "path": str(root)}, "split": "train"}
    )
    pin = tasks_hash(LocalDataset().load(config).tasks)
    config = config.model_copy(update={"tasks_hash": pin})
    body = SplitBody(
        dataset="toy-train",
        revision=pin,
        tasks_hash=pin,
        seed=1,
        validation_fraction=0.5,
        train=SplitPart(task_ids=ids["train"], repositories=sorted(set(REPOS) - VALIDATION)),
        validation=SplitPart(task_ids=ids["validation"], repositories=sorted(VALIDATION)),
    )
    split = SplitFile(**body.model_dump(), hash="sha256:" + canonical_hash(body.model_dump(mode="json")))
    return config, split


def test_repository_of_handles_case_dots_and_prefixes() -> None:
    repos = ["acme/alpha", "acme/alpha-extra", "Zed/Gamma", "acme/beta.js"]
    assert sel.repository_of("acme__alpha-3", repos) == "acme/alpha"
    assert sel.repository_of("acme__alpha-extra-3", repos) == "acme/alpha-extra"
    assert sel.repository_of("zed__gamma-9", repos) == "Zed/Gamma"
    assert sel.repository_of("acme__beta-js-1", repos) == "acme/beta.js"
    with pytest.raises(ConfigError, match="matches none"):
        sel.repository_of("other__thing-1", repos)


def test_choose_is_deterministic_and_stable_when_tasks_are_added() -> None:
    repos = ["acme/alpha"]
    ids = [task_id("acme/alpha", n) for n in range(20)]
    first = sel.choose(ids[:10], repos, seed=5, per_repo=3)
    assert first == sel.choose(list(reversed(ids[:10])), repos, seed=5, per_repo=3)
    assert len(first) == 3
    # A task added later can only displace a chosen one if it sorts before it: the rest keeps its order.
    more = sel.choose(ids, repos, seed=5, per_repo=3)
    assert set(more) <= set(ids) and len(more) == 3
    assert sel.choose(ids, repos, seed=6, per_repo=3) != more


def test_choose_caps_repositories_and_tasks_and_honours_exclusions() -> None:
    repos = list(REPOS)
    ids = [task_id(r, n) for r, c in REPOS.items() for n in range(c)]
    everything = sel.choose(ids, repos, seed=1, per_repo=None)
    assert set(everything) == set(ids)
    capped = sel.choose(ids, repos, seed=1, per_repo=2)
    assert sorted(capped.values()).count("acme/alpha") == 2 and len(capped) == 8
    two = sel.choose(ids, repos, seed=1, per_repo=1, max_repos=2)
    assert len(two) == 2 and len(set(two.values())) == 2
    assert not set(two) & set(sel.choose(ids, repos, seed=1, per_repo=1, max_repos=2, exclude=frozenset(two)))


def test_sample_checks_the_split_against_the_config(source: tuple[DatasetConfig, SplitFile]) -> None:
    config, split = source
    chosen = sel.sample("eval", config, split, "validation", seed=3, per_repo=None)
    assert len(chosen.task_ids) == 8 and set(chosen.repositories.values()) == VALIDATION
    assert chosen.dataset_tasks_hash == config.tasks_hash and chosen.split_file_hash == split.hash
    with pytest.raises(ConfigError, match="task list"):
        sel.sample(
            "eval",
            config.model_copy(update={"tasks_hash": "sha256:" + "0" * 64}),
            split,
            "train",
            seed=3,
            per_repo=1,
        )
    with pytest.raises(ConfigError, match="not 'other'"):
        sel.sample("eval", config.model_copy(update={"name": "other"}), split, "train", seed=3, per_repo=1)


def test_a_selection_cannot_be_edited(tmp_path: Path, source: tuple[DatasetConfig, SplitFile]) -> None:
    config, split = source
    chosen = sel.sample("pool", config, split, "train", seed=3, per_repo=2)
    path = tmp_path / "s.json"
    chosen.write(path)
    assert sel.Selection.read(path) == chosen
    data = json.loads(path.read_text())
    data["task_ids"].reverse()
    path.write_text(json.dumps(data))
    with pytest.raises(ConfigError, match="hash does not match"):
        sel.Selection.read(path)


def rows(rates: dict[str, tuple[int, int]], infra: dict[str, int] | None = None) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for task, (solved, graded) in rates.items():
        out += [{"task_id": task, "outcome": "solved"}] * solved
        out += [{"task_id": task, "outcome": "failed"}] * (graded - solved)
        out += [{"task_id": task, "outcome": "infra_error"}] * (infra or {}).get(task, 0)
    return out


def test_band_keeps_tasks_solved_sometimes_but_not_always(source: tuple[DatasetConfig, SplitFile]) -> None:
    config, split = source
    pool = sel.sample("pool", config, split, "train", seed=3, per_repo=None)
    a, b, c, d, e, *_ = pool.task_ids
    results = rows({a: (0, 4), b: (4, 4), c: (2, 4), d: (1, 4), e: (1, 3)}, infra={d: 2})
    band = sel.band(pool, config, split, results, min_graded=4)
    assert band.task_ids == [t for t in pool.task_ids if t in {c, d}]
    assert band.rule["rates"] == {c: [2, 4], d: [1, 4]} and band.rule["pool"] == pool.hash
    assert sel.solve_rates(results)[d] == (1, 4)  # infrastructure errors are not attempts
    with pytest.raises(ConfigError, match="sometimes but not always"):
        sel.band(pool, config, split, rows({a: (0, 4), b: (4, 4)}), min_graded=4)
    val = sel.sample("eval", config, split, "validation", seed=3, per_repo=None)
    with pytest.raises(ConfigError, match="train part"):
        sel.band(val, config, split, results, min_graded=4)


def test_solve_rates_counts_a_resumed_attempt_once_and_refuses_mixed_files() -> None:
    def row(task: str, attempt: int, outcome: str) -> dict[str, object]:
        return {"task_id": task, "attempt": attempt, "outcome": outcome}

    # Attempt 2 failed on infrastructure first, then ran again (rows appended, old row kept): it counts once.
    resumed = [
        row("t", 1, "solved"),
        row("t", 2, "infra_error"),
        row("t", 2, "failed"),
        row("t", 3, "infra_error"),
    ]
    assert sel.solve_rates(resumed) == {"t": (1, 2)}
    # The same attempt graded twice means files of different runs were passed together.
    with pytest.raises(ConfigError, match="mixed"):
        sel.solve_rates([*resumed, row("t", 1, "failed")])


def test_band_ignores_failed_verifiers_and_reports_them(
    tmp_path: Path, source: tuple[DatasetConfig, SplitFile], capsys: pytest.CaptureFixture[str]
) -> None:
    def row(task: str, attempt: int, outcome: str, **more: object) -> dict[str, object]:
        return {"task_id": task, "attempt": attempt, "outcome": outcome, **more}

    attempts = [row("t", 1, "solved"), row("t", 2, "failed", verifier_failed=1.0), row("t", 2, "solved")]
    assert sel.solve_rates(attempts) == {"t": (2, 2)}  # the failed verifier is not an attempt; the re-run is
    config, split = source
    dataset = tmp_path / "toy.yaml"
    dataset.write_text(yaml.safe_dump(config.model_dump(mode="json", exclude_none=True)))
    split_file = tmp_path / "split.json"
    split.write(split_file)
    common = ["--dataset", str(dataset), "--split-file", str(split_file), "--seed", "9"]
    assert sel.main(["pool", *common, "--per-repo", "2", "--out", str(tmp_path / "pool.json")]) == 0
    pool = sel.Selection.read(tmp_path / "pool.json")
    t1, t2, *_ = pool.task_ids
    lines = [row(t1, a, o) for a, o in ((1, "solved"), (2, "failed"), (3, "failed"))]
    lines += [row(t2, 1, "failed", verifier_failed=1.0), row(t2, 2, "solved")]
    results = tmp_path / "r.jsonl"
    results.write_text("\n".join(json.dumps(r) for r in lines) + "\n" + '{"task_id": "x", "att')  # cut short
    capsys.readouterr()
    rc = sel.main(["band", *common[:4], "--pool", str(tmp_path / "pool.json"), "--results", str(results),
                   "--min-graded", "3", "--out", str(tmp_path / "band.json")])  # fmt: skip
    out = capsys.readouterr().out
    assert rc == 0 and "verifier_failed rows of this pool (not counted as attempts): 1" in out
    assert sel.Selection.read(tmp_path / "band.json").task_ids == [t1]  # t2 has only one real attempt


def test_dataset_config_of_a_selection_pins_its_tasks(
    tmp_path: Path, source: tuple[DatasetConfig, SplitFile]
) -> None:
    config, split = source
    chosen = sel.sample("eval", config, split, "validation", seed=3, per_repo=2)
    out = tmp_path / "val.yaml"
    pin = sel.write_dataset_config(config, chosen, out)
    document = yaml.safe_load(out.read_text())
    assert document["name"] == "toy-val-eval" and document["split"] == "validation"
    assert document["tasks_hash"] == pin and sorted(document["task_names"]) == sorted(chosen.task_ids)
    loaded = LocalDataset().load(DatasetConfig.model_validate(document))
    assert tasks_hash(loaded.tasks) == pin and len(loaded.tasks) == 4


def test_a_task_whose_toml_names_another_repository_is_refused(
    tmp_path: Path, source: tuple[DatasetConfig, SplitFile]
) -> None:
    config, split = source
    chosen = sel.sample("eval", config, split, "validation", seed=3, per_repo=None)
    victim = Path(config.source.path) / chosen.task_ids[0]  # type: ignore[union-attr]
    (victim / "task.toml").write_text('[metadata]\nrepository = "someone/else"\n')
    with pytest.raises(ConfigError, match="another repository"):
        sel.write_dataset_config(config, chosen, tmp_path / "x.yaml")


def test_stage_writes_the_allowlist_in_selection_order(
    tmp_path: Path, source: tuple[DatasetConfig, SplitFile]
) -> None:
    config, split = source
    chosen = sel.sample("pool", config, split, "train", seed=3, per_repo=2)
    out = tmp_path / "staged"
    names = sel.stage([(config, chosen)], out, hosts=["172.17.0.1"])
    assert names == [f"{i:04d}__{t}" for i, t in enumerate(chosen.task_ids)] == sorted(names)
    index = json.loads((out / "index.json").read_text())
    assert (
        index["tasks"] == names and index["selections"] == [chosen.hash] and index["hosts"] == ["172.17.0.1"]
    )
    for name in names:
        environment = tomllib.loads((out / name / "task.toml").read_text())["environment"]
        assert environment == {"network_mode": "allowlist", "allowed_hosts": ["172.17.0.1"]}
        assert (out / name / "tests" / "test.sh").is_file() and (out / name / "instruction.md").is_file()
    with pytest.raises(FileExistsError):
        sel.stage([(config, chosen)], out, hosts=["172.17.0.1"])


def test_stage_refuses_a_task_with_its_own_network_policy(
    tmp_path: Path, source: tuple[DatasetConfig, SplitFile]
) -> None:
    config, split = source
    chosen = sel.sample("pool", config, split, "train", seed=3, per_repo=1)
    victim = Path(config.source.path) / chosen.task_ids[0]  # type: ignore[union-attr]
    with (victim / "task.toml").open("a") as file:
        file.write('[environment]\nnetwork_mode = "public"\n')
    with pytest.raises(ConfigError, match="own network policy"):
        sel.stage([(config, chosen)], tmp_path / "staged", hosts=["172.17.0.1"])


def test_command_line_end_to_end(
    tmp_path: Path, source: tuple[DatasetConfig, SplitFile], capsys: pytest.CaptureFixture[str]
) -> None:
    config, split = source
    dataset = tmp_path / "toy.yaml"
    dataset.write_text(yaml.safe_dump(config.model_dump(mode="json", exclude_none=True)))
    split_file = tmp_path / "split.json"
    split.write(split_file)
    common = ["--dataset", str(dataset), "--split-file", str(split_file), "--seed", "9"]
    assert sel.main(["pool", *common, "--per-repo", "2", "--out", str(tmp_path / "pool.json")]) == 0
    assert (
        sel.main(
            ["eval", *common, "--out", str(tmp_path / "e.json"), "--out-dataset", str(tmp_path / "e.yaml")]
        )
        == 0
    )
    assert "tasks_hash sha256:" in capsys.readouterr().out
    results = tmp_path / "r.jsonl"
    pool = sel.Selection.read(tmp_path / "pool.json")
    results.write_text("\n".join(json.dumps(r) for r in rows({pool.task_ids[0]: (2, 4)})))
    assert (
        sel.main(
            [
                "band",
                "--dataset",
                str(dataset),
                "--split-file",
                str(split_file),
                "--pool",
                str(tmp_path / "pool.json"),
                "--results",
                str(results),
                "--out",
                str(tmp_path / "band.json"),
            ]
        )
        == 0
    )
    assert (
        sel.main(
            [
                "stage",
                "--dataset",
                str(dataset),
                "--selection",
                str(tmp_path / "band.json"),
                "--out",
                str(tmp_path / "st"),
            ]
        )
        == 0
    )
    other = tmp_path / "bad.json"
    other.write_text("{}")
    assert (
        sel.main(
            ["stage", "--dataset", str(dataset), "--selection", str(other), "--out", str(tmp_path / "st2")]
        )
        == 1
    )


def test_two_selections_go_into_one_directory_and_may_not_overlap(
    tmp_path: Path, source: tuple[DatasetConfig, SplitFile]
) -> None:
    config, split = source
    one = sel.sample("pool", config, split, "train", seed=3, per_repo=1)
    two = sel.sample("pool", config, split, "train", seed=3, per_repo=1, exclude=frozenset(one.task_ids))
    names = sel.stage([(config, one), (config, two)], tmp_path / "both", hosts=["172.17.0.1"])
    assert [n.split("__", 1)[1] for n in names] == one.task_ids + two.task_ids
    assert names[len(one.task_ids)].startswith(f"{len(one.task_ids):04d}__")
    with pytest.raises(ConfigError, match="two of the selections"):
        sel.stage([(config, one), (config, one)], tmp_path / "dup", hosts=["172.17.0.1"])


def test_stage_refuses_validation_selections_unless_asked(
    tmp_path: Path, source: tuple[DatasetConfig, SplitFile]
) -> None:
    config, split = source
    val = sel.sample("eval", config, split, "validation", seed=3, per_repo=1)
    with pytest.raises(ConfigError, match="--allow-validation"):
        sel.stage([(config, val)], tmp_path / "a", hosts=["172.17.0.1"])
    assert not (tmp_path / "a").exists()  # refused before anything was written
    names = sel.stage([(config, val)], tmp_path / "b", hosts=["172.17.0.1"], allow_validation=True)
    assert len(names) == len(val.task_ids)


def test_stage_checks_the_dataset_pin_and_leaves_out_the_solution(
    tmp_path: Path, source: tuple[DatasetConfig, SplitFile]
) -> None:
    config, split = source
    chosen = sel.sample("pool", config, split, "train", seed=3, per_repo=1)
    for task_id in chosen.task_ids:
        (Path(config.source.path) / task_id / "solution").mkdir()  # type: ignore[union-attr]
        (Path(config.source.path) / task_id / "solution" / "solve.sh").write_text("the answer\n")
    other = config.model_copy(update={"tasks_hash": "sha256:" + "1" * 64})
    with pytest.raises(ConfigError, match="not of dataset"):
        sel.stage([(other, chosen)], tmp_path / "x", hosts=["172.17.0.1"])
    renamed = config.model_copy(update={"name": "another-train"})
    with pytest.raises(ConfigError, match="not of dataset"):
        sel.stage([(renamed, chosen)], tmp_path / "y", hosts=["172.17.0.1"])
    out = tmp_path / "staged"
    sel.stage([(config, chosen)], out, hosts=["172.17.0.1"])
    for path in out.glob("0*__*"):
        assert not (path / "solution").exists() and (path / "tests" / "test.sh").is_file()
        assert "the answer" not in "".join(p.read_text() for p in path.rglob("*") if p.is_file())


def test_band_refuses_a_pool_from_another_split_file(source: tuple[DatasetConfig, SplitFile]) -> None:
    config, split = source
    pool = sel.sample("pool", config, split, "train", seed=3, per_repo=None)
    other_body = split.model_copy(update={"seed": 2}).model_dump(exclude={"hash"})
    other = SplitFile(**other_body, hash="sha256:" + canonical_hash(json.loads(json.dumps(other_body))))
    with pytest.raises(ConfigError, match="another split file"):
        sel.band(pool, config, other, rows({pool.task_ids[0]: (2, 4)}), min_graded=4)


def test_stage_hosts_default_is_replaced_not_extended(
    tmp_path: Path, source: tuple[DatasetConfig, SplitFile]
) -> None:
    config, split = source
    dataset = tmp_path / "toy.yaml"
    dataset.write_text(yaml.safe_dump(config.model_dump(mode="json", exclude_none=True)))
    chosen = sel.sample("pool", config, split, "train", seed=3, per_repo=1)
    chosen.write(tmp_path / "p.json")
    base = ["stage", "--dataset", str(dataset), "--selection", str(tmp_path / "p.json")]
    assert sel.main([*base, "--out", str(tmp_path / "d")]) == 0
    assert sel.main([*base, "--host", "10.0.0.5", "--out", str(tmp_path / "e")]) == 0
    assert json.loads((tmp_path / "d/index.json").read_text())["hosts"] == ["ahl-inference-fwd"]
    assert json.loads((tmp_path / "e/index.json").read_text())["hosts"] == ["10.0.0.5"]
    assert sel.main([*base, "--out", str(tmp_path / "f"), "--allow-validation"]) == 0


def test_a_pool_skips_tasks_whose_inexact_ids_have_no_recorded_nodeids(
    source: tuple[DatasetConfig, SplitFile],
) -> None:
    config, split = source
    root = Path(config.source.path)  # type: ignore[union-attr]
    marked = {task_id("acme/alpha", 0), task_id("acme/alpha", 1)}
    for name in marked:
        (root / name / "tests" / "config.json").write_text(json.dumps({"unrecorded_ids": True}))
    (root / task_id("acme/alpha", 2) / "tests" / "config.json").write_text(
        json.dumps({"unrecorded_ids": False, "expanded": {"t[x": ["t[x1]"]}})
    )
    (root / task_id("acme/alpha", 3) / "tests" / "config.json").write_text("not json")
    broken = {task_id("acme/alpha", 3)}  # unreadable or invalid: fail closed
    assert sel.unrecorded_ids(config, split.train.task_ids) == marked | broken

    pool = sel.sample("pool", config, split, "train", seed=3, per_repo=None)
    assert not (marked | broken) & set(pool.task_ids) and pool.rule["unrecorded_ids_skipped"] == 3
    assert len(pool.task_ids) == len(split.train.task_ids) - 3  # tasks without a config.json stay
    everything = sel.sample("pool", config, split, "train", seed=3, per_repo=None, include_unrecorded=True)
    assert (marked | broken) <= set(everything.task_ids) and everything.rule["unrecorded_ids_skipped"] == 0
    evaluation = sel.sample("eval", config, split, "train", seed=3, per_repo=None)
    assert marked <= set(
        evaluation.task_ids
    )  # evaluation keeps them: prefix matching matters under optimisation


def test_only_a_local_source_can_carry_the_mark(source: tuple[DatasetConfig, SplitFile]) -> None:
    config, split = source
    remote = config.model_copy(
        update={"source": {"type": "git", "url": "https://example.org/x.git", "commit": "a" * 40}}
    )
    assert sel.unrecorded_ids(remote, split.train.task_ids) == frozenset()


def test_repositories_with_a_vendored_copy_are_left_out_of_both_selections(
    tmp_path: Path, source: tuple[DatasetConfig, SplitFile]
) -> None:
    config, split = source
    base = sel.sample("pool", config, split, "train", seed=3, per_repo=None)
    left = sorted(set(base.repositories.values()))[0]
    pool = sel.sample("pool", config, split, "train", seed=3, per_repo=None, exclude_repositories=[left])
    assert left not in pool.repositories.values() and len(pool.task_ids) < len(base.task_ids)
    assert pool.rule["excluded_repositories"] == [left] and pool.hash != base.hash
    assert "excluded_repositories" not in base.rule  # unused: the hash of earlier selections stays
    again = sel.sample("pool", config, split, "train", seed=3, per_repo=None, exclude_repositories=[left])
    assert again.hash == pool.hash
    held = sorted(set(split.validation.repositories))[0]
    evaluation = sel.sample(
        "eval", config, split, "validation", seed=3, per_repo=None, exclude_repositories=[held]
    )
    assert held not in evaluation.repositories.values()
    with pytest.raises(ConfigError, match="selects no task"):
        sel.sample(
            "eval",
            config,
            split,
            "validation",
            seed=3,
            per_repo=None,
            exclude_repositories=sorted(VALIDATION),
        )

    listing = tmp_path / "vendored.json"
    listing.write_text(json.dumps({"toy": {left: {"reasons": ["x"]}}}))
    dataset = tmp_path / "toy.yaml"
    dataset.write_text(yaml.safe_dump(config.model_dump(mode="json", exclude_none=True)))
    split_file = tmp_path / "split.json"
    split.write(split_file)
    out = tmp_path / "pool.json"
    common = ["--dataset", str(dataset), "--split-file", str(split_file), "--seed", "3", "--out", str(out)]
    assert sel.main(["pool", *common, "--exclude-repos", str(listing)]) == 1  # the key goes with the file
    assert sel.main(["pool", *common, "--exclude-repos", str(listing), "--exclude-repos-key", "toy"]) == 0
    assert sel.Selection.read(out).hash == pool.hash


def test_the_exclusion_list_must_have_its_key_and_name_repositories_of_the_split(
    tmp_path: Path, source: tuple[DatasetConfig, SplitFile], capsys: pytest.CaptureFixture[str]
) -> None:
    config, split = source
    with pytest.raises(ConfigError, match="neither half of the split: acme/missing"):
        sel.sample(
            "pool", config, split, "train", seed=3, per_repo=None, exclude_repositories=["acme/missing"]
        )
    # a repository of the other half is in the split: leaving it out of this half changes nothing
    other = sorted(VALIDATION)[0]
    same = sel.sample("pool", config, split, "train", seed=3, per_repo=None, exclude_repositories=[other])
    assert set(same.task_ids) == set(split.train.task_ids)
    dataset = tmp_path / "toy.yaml"
    dataset.write_text(yaml.safe_dump(config.model_dump(mode="json", exclude_none=True)))
    split_file = tmp_path / "split.json"
    split.write(split_file)
    listing = tmp_path / "vendored.json"
    listing.write_text(json.dumps({"toy": {}}))
    common = [
        "--dataset",
        str(dataset),
        "--split-file",
        str(split_file),
        "--seed",
        "3",
        "--out",
        str(tmp_path / "p"),
    ]
    assert sel.main(["pool", *common, "--exclude-repos", str(listing), "--exclude-repos-key", "other"]) == 1
    assert "has no key 'other'" in capsys.readouterr().err
    assert sel.main(["pool", *common, "--exclude-repos", str(listing), "--exclude-repos-key", "toy"]) == 0


def test_a_local_source_path_keeps_its_placeholder_until_it_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTLAB_EXPERIMENTS_DIR", "/somewhere")
    config = DatasetConfig.model_validate(
        {
            "name": "x",
            "source": {"type": "local", "path": "${AGENTLAB_EXPERIMENTS_DIR}/datasets/x"},
            "split": "train",
        }
    )
    assert config.source.path == "${AGENTLAB_EXPERIMENTS_DIR}/datasets/x"  # type: ignore[union-attr]
    assert config.source.resolved_path() == "/somewhere/datasets/x"  # type: ignore[union-attr]


def test_out_dataset_writes_the_placeholder_not_the_expanded_path(
    tmp_path: Path, source: tuple[DatasetConfig, SplitFile], monkeypatch: pytest.MonkeyPatch
) -> None:
    config, split = source
    real = config.source.path  # type: ignore[union-attr]
    monkeypatch.setenv("AGENTLAB_TEST_TASKS", real)
    document = config.model_dump(mode="json", exclude_none=True)
    document["source"]["path"] = "${AGENTLAB_TEST_TASKS}"
    dataset = tmp_path / "toy.yaml"
    dataset.write_text(yaml.safe_dump(document))
    split_file = tmp_path / "split.json"
    split.write(split_file)
    out = tmp_path / "e.yaml"
    args = ["--dataset", str(dataset), "--split-file", str(split_file), "--seed", "9"]
    assert sel.main(["eval", *args, "--out", str(tmp_path / "e.json"), "--out-dataset", str(out)]) == 0
    written = out.read_text()
    assert "${AGENTLAB_TEST_TASKS}" in written and real not in written


def test_a_pool_skips_blank_instructions_and_stage_refuses_them(tmp_path: Path) -> None:
    blank = frozenset({task_id("acme/alpha", 0), task_id("acme/alpha", 1), task_id("Zed/Gamma", 0)})
    config, split = build_source(tmp_path, blank)
    assert sel.blank_instructions(config, split.train.task_ids) == blank & set(split.train.task_ids)
    pool = sel.sample("pool", config, split, "train", seed=3, per_repo=None)
    assert not blank & set(pool.task_ids) and pool.rule["blank_instructions_skipped"] == 2
    assert len(pool.task_ids) == len(split.train.task_ids) - 2
    # an evaluation keeps them (a change of a pre-registered stratum is for the plan to make), and a selection
    # without blank tasks keeps its hash: the key is recorded only when used
    evaluation = sel.sample("eval", config, split, "validation", seed=3, per_repo=None)
    assert (
        task_id("Zed/Gamma", 0) in evaluation.task_ids and "blank_instructions_skipped" not in evaluation.rule
    )
    clean_config, clean_split = build_source(tmp_path / "clean")
    clean = sel.sample("pool", clean_config, clean_split, "train", seed=3, per_repo=None)
    assert "blank_instructions_skipped" not in clean.rule
    # --include-blank draws them again: the rule is exactly the one of a pool drawn before the guard existed
    again = sel.sample("pool", config, split, "train", seed=3, per_repo=None, include_blank=True)
    assert blank & set(again.task_ids) and "blank_instructions_skipped" not in again.rule
    unguarded = sel.sample(
        "pool", clean_config, clean_split, "train", seed=3, per_repo=None, include_blank=True
    )
    assert unguarded.hash == clean.hash  # nothing blank to skip: the flag changes nothing, not even the hash
    # stage refuses a selection that holds one, whatever drew it, and writes nothing
    with pytest.raises(ConfigError, match=r"1 selected tasks have a blank instruction\.md"):
        sel.stage([(config, evaluation)], tmp_path / "staged", hosts=["h"], allow_validation=True)
    assert not (tmp_path / "staged").exists()
    staged = sel.stage([(config, pool)], tmp_path / "staged-pool", hosts=["h"])
    assert len(staged) == len(pool.task_ids)


def test_a_missing_instruction_counts_as_blank(tmp_path: Path) -> None:
    assert sel.blank_instruction(tmp_path / "none.md")
    (tmp_path / "i.md").write_text("\n \t")
    assert sel.blank_instruction(tmp_path / "i.md")
    (tmp_path / "i.md").write_text("Fix it.")
    assert not sel.blank_instruction(tmp_path / "i.md")
