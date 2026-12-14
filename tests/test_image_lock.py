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
    (env / "Dockerfile").write_text(f"# c\nFROM {image}\nWORKDIR /testbed\n")
    return TaskRef(task_id=name, content_hash="c", instruction_hash="i", path=tmp / name, repository=None)


def test_base_image_is_the_first_from_line(tmp_path: Path) -> None:
    assert base_image(task(tmp_path, "a", "r/i:latest")) == "r/i:latest"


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
