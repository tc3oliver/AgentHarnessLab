from pathlib import Path

import pytest
from conftest import ROOT, eval_dict

from agent_harness_lab.benchmark.guard import verdict
from agent_harness_lab.benchmark.lock import (
    base_image,
    check_base_images,
    check_built_bases,
    hub_reference,
    load_lock,
)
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
    with pytest.raises(ConfigError, match="did not answer"):
        check_base_images({"a": D1}, tasks, lambda ref: None)


def test_unsupported_references_get_their_own_message(tmp_path: Path) -> None:
    assert hub_reference("r/i:latest") == ("r/i", "latest") and hub_reference("ubuntu:24.04") == (
        "library/ubuntu",
        "24.04",
    )
    for reference in ("ghcr.io/o/i:1", "r/i", f"r/i@sha256:{'1' * 64}"):
        assert hub_reference(reference) is None
        with pytest.raises(ConfigError, match="not a tagged Docker Hub reference"):
            check_base_images({"a": D1}, [task(tmp_path / reference.replace("/", "_"), "a", reference)])
    with pytest.raises(ConfigError, match="did not answer"):
        check_base_images({"a": D1}, [task(tmp_path / "z", "a")], lambda ref: None)


def test_a_stale_local_base_is_caught_after_the_build(tmp_path: Path) -> None:
    tasks = [task(tmp_path, "a"), task(tmp_path, "b")]
    layers = {D1: ["l1", "l2"], "tag-a": ["l1", "l2", "extra"], "tag-b": ["old", "l2", "extra"]}
    tag_of = lambda t: f"tag-{t.task_id}"  # noqa: E731
    ok = check_built_bases({"a": D1}, tasks, tag_of, layers.get, layers.get)
    assert ok == {"a": D1}  # the task not in the lock is skipped
    with pytest.raises(ConfigError, match="stale local image"):
        check_built_bases({"a": D1, "b": D1}, tasks, tag_of, layers.get, layers.get)
    with pytest.raises(ConfigError, match="was not built"):
        check_built_bases({"a": D1}, tasks, tag_of, layers.get, lambda tag: None)
    with pytest.raises(ConfigError, match="cannot read the layers"):
        check_built_bases({"a": D1}, tasks, tag_of, lambda ref: None, layers.get)
    with pytest.raises(ConfigError, match="cannot read the layers"):  # an empty list would match any image
        check_built_bases({"a": D1}, tasks, tag_of, lambda ref: [], layers.get)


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
    built = {"mode": "good"}
    layers = {"good": ["l1", "l2"], "stale": ["x", "l2"]}
    monkeypatch.setattr(
        cli,
        "check_built_bases",
        functools.partial(
            lock.check_built_bases,
            wanted_layers=lambda ref: ["l1"],
            have_layers=lambda tag: layers[built["mode"]],
        ),
    )
    moved = functools.partial(lock.check_base_images, digests=lambda ref: ["x/y@sha256:" + "2" * 64])
    monkeypatch.setattr(cli, "check_base_images", moved)
    bad = CliRunner().invoke(cli.app, args())
    assert bad.exit_code != 0 and "the tag moved" in str(bad.exception) and not seen

    same = functools.partial(lock.check_base_images, digests=lambda ref: ["mirror/y@sha256:" + "1" * 64])
    monkeypatch.setattr(cli, "check_base_images", same)
    if not dry_run:
        built["mode"] = "stale"
        stale = CliRunner().invoke(cli.app, args())
        assert "stale local image" in str(stale.exception) and not seen
        built["mode"] = "good"
    ok = CliRunner().invoke(cli.app, args())
    if dry_run:
        assert ok.exit_code == 0 and not seen
    else:
        assert isinstance(ok.exception, Reached)
        info = seen["benchmark"]
        assert isinstance(info, BenchmarkInfo) and info.base_images == {"t0": "x/y@sha256:" + "1" * 64}


def test_the_images_command_passes_the_declared_images_and_prep_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tasks: Path
) -> None:
    import yaml
    from conftest import eval_dict
    from typer.testing import CliRunner

    from agent_harness_lab import cli

    raw = eval_dict(
        tasks, tmp_path, runner={"type": "harbor", "version": "0.27.0", "prebuilt": True,
                                 "verifier_prep": "uv-offline", "declared_images": True},
        model={"id": "m", "revision_unpinned": True},
        inference={"backend": "openai_compatible", "base_url": "http://h:1/v1", "agent_base_url": "http://h:1/v1"},
    )  # fmt: skip
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(raw))
    seen: list[tuple[object, ...]] = []
    monkeypatch.setattr(cli, "build_images", lambda *a: seen.append(a) or iter(()))
    assert CliRunner().invoke(cli.app, ["images", "-c", str(path)]).exit_code == 0
    assert seen[0][2:] == (True, "uv-offline")
