from pathlib import Path

import pytest
from conftest import ROOT, eval_dict

from agent_harness_lab.benchmark.guard import verdict
from agent_harness_lab.benchmark.lock import base_image, check_base_images, load_lock
from agent_harness_lab.benchmark.spec import Catalog
from agent_harness_lab.core.config import EvalConfig
from agent_harness_lab.core.manifest import BenchmarkInfo, Manifest, new_manifest
from agent_harness_lab.dataset.base import TaskRef
from agent_harness_lab.errors import ConfigError

D1, D2 = "x/y@sha256:" + "1" * 64, "x/y@sha256:" + "2" * 64


def task(tmp: Path, name: str, image: str = "x/y:latest") -> TaskRef:
    env = tmp / name / "environment"
    env.mkdir(parents=True)
    (tmp / name / "task.toml").write_text("[metadata]\n")
    (env / "Dockerfile").write_text(f"# c\nFROM {image}\nWORKDIR /testbed\n")
    return TaskRef(task_id=name, content_hash="c", instruction_hash="i", path=tmp / name, repository=None)


def test_base_image_is_the_first_from_line(tmp_path: Path) -> None:
    assert base_image(task(tmp_path, "a", "r/i:latest")) == "r/i:latest"


def test_a_task_that_names_its_image_is_locked_by_that_image(tmp_path: Path) -> None:
    ref = task(tmp_path, "a")
    (ref.path / "task.toml").write_text('[environment]\ndocker_image = "r/n:20251031"\n')
    assert base_image(ref) == "r/n:20251031"


def test_matching_digest_passes_and_unlisted_tasks_are_reported(tmp_path: Path) -> None:
    tasks = [task(tmp_path, "a"), task(tmp_path, "b")]
    ok, unpinned = check_base_images({"a": D1}, tasks, lambda ref: [D1, "other@sha256:" + "9" * 64])
    assert ok == {"a": D1} and unpinned == ["b"]


def test_a_moved_tag_or_a_missing_image_refuses(tmp_path: Path) -> None:
    tasks = [task(tmp_path, "a")]
    with pytest.raises(ConfigError, match="the tag moved"):
        check_base_images({"a": D1}, tasks, lambda ref: [D2])
    with pytest.raises(ConfigError, match="could not be looked up"):
        check_base_images({"a": D1}, tasks, lambda ref: None)


def test_the_shipped_lock_covers_smoke_and_quick() -> None:
    entry = Catalog(ROOT / "benchmarks").benchmarks["swebench-multilingual"]
    assert entry.image_lock is not None
    lock = load_lock(ROOT / entry.image_lock)
    quick = entry.profiles["quick"]
    assert isinstance(quick, list) and set(quick) == set(lock)


def test_a_malformed_lock_is_refused(tmp_path: Path) -> None:
    (tmp_path / "l.yaml").write_text("images: {a: latest}\n")
    with pytest.raises(ConfigError, match="repo@sha256"):
        load_lock(tmp_path / "l.yaml")


def test_other_digests_are_a_warning_not_a_block(tasks: Path, tmp_path: Path) -> None:
    config = EvalConfig.model_validate(eval_dict(tasks, tmp_path))

    def m(images: dict[str, str]) -> Manifest:
        info = BenchmarkInfo(
            suite="s", suite_version=1, profile="quick", benchmarks=["d"], base_images=images
        )
        return new_manifest(config, [], 1, simulated=False, runtime={}, benchmark=info)

    v = verdict(m({"a": D1, "b": D1}), m({"a": D2, "b": D1}))
    assert v.comparable and [(d.category, d.key, d.warning) for d in v.differences] == [("images", "a", True)]
    assert verdict(m({"a": D1}), m({})).differences[0].key == "pinned tasks"
    assert verdict(m({"a": D1}), m({"a": D1})).differences == []


def _repo(tmp: Path, lock_digest: str) -> Path:
    from conftest import make_task

    tasks = tmp / "tasks"
    ref = make_task(tasks, "t0")
    (ref / "environment").mkdir()
    (ref / "environment" / "Dockerfile").write_text("FROM x/y:latest\n")
    (tmp / "benchmarks" / "catalog").mkdir(parents=True)
    (tmp / "benchmarks" / "suites").mkdir()
    (tmp / "benchmarks" / "locks").mkdir()
    (tmp / "configs" / "datasets").mkdir(parents=True)
    (tmp / "configs" / "harnesses").mkdir()
    (tmp / "configs" / "harnesses" / "pi.yaml").write_text("name: pi\nversion: 1.6.0\n")
    (tmp / "benchmarks" / "domains.yaml").write_text("domains: [{id: d, title: D}]\n")
    (tmp / "configs" / "datasets" / "b.yaml").write_text(
        f"name: b\nsource: {{type: local, path: {tasks}}}\nsplit: smoke\n"
    )
    (tmp / "benchmarks" / "catalog" / "b.yaml").write_text(
        "name: b\ntitle: B\ndomain: d\ncoverage: direct\nlevel: agent\nstatus: available\nverification: v\n"
        "dataset: configs/datasets/b.yaml\nimage_lock: benchmarks/locks/b.yaml\nprofiles: {smoke: all}\n"
    )
    (tmp / "benchmarks" / "suites" / "s.yaml").write_text(
        "name: s\nversion: 1\ndescription: d\nmembers: [b]\n"
    )
    (tmp / "benchmarks" / "locks" / "b.yaml").write_text(f"images:\n  t0: x/y@sha256:{lock_digest * 64}\n")
    return tmp


class Reached(Exception):
    pass


@pytest.mark.parametrize("dry_run", [False, True])
def test_a_moved_tag_aborts_before_anything_runs_and_a_match_reaches_the_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dry_run: bool
) -> None:
    import functools

    from typer.testing import CliRunner

    from agent_harness_lab import cli
    from agent_harness_lab.benchmark import lock

    root = _repo(tmp_path, "1")
    monkeypatch.chdir(root)
    seen: dict[str, object] = {}

    def run_evaluation(config: object, **kw: BenchmarkInfo) -> Path:
        seen.update(kw)
        raise Reached

    def args() -> list[str]:
        return ["benchmark", "run", "--suite", "s", "--profile", "smoke", "--model", "m", "--base-url",
                "http://h:1/v1", "--harness", "pi", "--catalog", "benchmarks", "--no-build",
                *(["--dry-run"] if dry_run else [])]  # fmt: skip

    monkeypatch.setattr(cli, "run_evaluation", run_evaluation)
    moved = functools.partial(lock.check_base_images, digests=lambda ref: ["x/y@sha256:" + "2" * 64])
    monkeypatch.setattr(cli, "check_base_images", moved)
    bad = CliRunner().invoke(cli.app, args())
    assert bad.exit_code != 0 and "the tag moved" in str(bad.exception) and not seen

    same = functools.partial(lock.check_base_images, digests=lambda ref: ["mirror/y@sha256:" + "1" * 64])
    monkeypatch.setattr(cli, "check_base_images", same)
    ok = CliRunner().invoke(cli.app, args())
    if dry_run:
        assert ok.exit_code == 0 and not seen
    else:
        assert isinstance(ok.exception, Reached)
        info = seen["benchmark"]
        assert isinstance(info, BenchmarkInfo) and info.base_images == {"t0": "x/y@sha256:" + "1" * 64}
