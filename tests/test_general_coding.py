import hashlib
import tomllib
from pathlib import Path

import pytest
from conftest import ROOT

from agent_harness_lab.benchmark.spec import Catalog

CACHE = Path.home() / ".cache/agent-harness-lab/datasets/git"


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    return Catalog(ROOT / "benchmarks")


@pytest.mark.parametrize("name", ["terminal-bench-2.1", "swebench-multilingual"])
def test_profiles_are_nested_and_pinned(catalog: Catalog, name: str) -> None:
    entry = catalog.benchmarks[name]
    smoke, quick = entry.profiles["smoke"], entry.profiles["quick"]
    assert isinstance(smoke, list) and isinstance(quick, list) and entry.profiles["full"] == "all"
    assert len(quick) == 20 and set(smoke) <= set(quick) and len(smoke) == 3
    assert set(entry.hashes) == {"smoke", "quick", "full"}


def test_the_suite_has_all_three_benchmarks(catalog: Catalog) -> None:
    assert [b.name for b in catalog.expand("general-coding")] == [
        "devbench",
        "terminal-bench-2.1",
        "swebench-multilingual",
    ]


def _tasks_dir(commit: str, sub: str) -> Path | None:
    return next(iter(CACHE.glob(f"*/{commit}/{sub}")), None)


def _rank(task: str) -> str:
    return hashlib.sha256(f"agentlab-quick-v1:{task}".encode()).hexdigest()


def _strata(root: Path, key: str) -> dict[str, list[str]]:
    by: dict[str, list[str]] = {}
    for p in sorted(root.glob("*/task.toml")):
        meta = tomllib.loads(p.read_text())["metadata"]
        by.setdefault(meta["category"] if key == "category" else meta["tags"][-1], []).append(p.parent.name)
    return by


@pytest.mark.parametrize(
    ("name", "commit", "sub", "key", "replaced"),
    [
        (
            "terminal-bench-2.1",
            "7131e4375048a0e408a8fb404b5f499d726b695b",
            "tasks",
            "category",
            {"build-cython-ext", "qemu-alpine-ssh", "qemu-startup", "torch-pipeline-parallelism"},
        ),
        (
            "swebench-multilingual",
            "37db108843a49bb31a592e37a75e2c40dc3f9749",
            "datasets/swebench_multilingual",
            "language",
            {
                "apache__druid-15402",
                "apache__lucene-12626",
                "briannesbitt__carbon-2813",
                "caddyserver__caddy-4943",
                "jekyll__jekyll-8761",
                "jekyll__jekyll-8771",
            },
        ),
    ],
)
def test_quick_follows_the_documented_rule(
    catalog: Catalog, name: str, commit: str, sub: str, key: str, replaced: set[str]
) -> None:
    root = _tasks_dir(commit, sub)
    if root is None:
        pytest.skip("dataset not in the local cache")
    by = _strata(root, key)
    total = sum(map(len, by.values()))
    quota = {c: 20 * len(v) / total for c, v in by.items()}
    alloc = {c: int(q) for c, q in quota.items()}
    for c in sorted(by, key=lambda c: (-(quota[c] - alloc[c]), c))[: 20 - sum(alloc.values())]:
        alloc[c] += 1
    expected = sorted(
        t for c in by for t in [t for t in sorted(by[c], key=_rank) if t not in replaced][: alloc[c]]
    )
    assert sorted(catalog.benchmarks[name].profiles["quick"]) == expected


def test_only_benchmarks_with_their_own_images_ask_for_them(catalog: Catalog) -> None:
    from agent_harness_lab.benchmark.build import build_config, select

    def runner_flag(suite: str) -> bool:
        cfg = build_config(
            select(catalog, suite, "quick"),
            name="x",
            model="m",
            base_url="http://h:1/v1",
            agent_base_url=None,
            harnesses=["pi"],
        )
        return bool(getattr(cfg.runner, "declared_images", False))

    assert runner_flag("terminal-bench-only") and not runner_flag("swebench-multilingual-only")


@pytest.mark.parametrize("name", ["terminal-bench-2.1", "swebench-multilingual"])
def test_the_image_lock_covers_exactly_the_quick_tasks(catalog: Catalog, name: str) -> None:
    from agent_harness_lab.benchmark.lock import load_lock

    entry = catalog.benchmarks[name]
    assert entry.image_lock is not None
    assert set(load_lock(ROOT / entry.image_lock)) == set(entry.profiles["quick"])


def _config(f2p: list[str], patch: str, test_patch: str) -> dict[str, object]:
    return {"FAIL_TO_PASS": f2p, "PASS_TO_PASS": [], "patch": patch, "test_patch": test_patch}


@pytest.mark.parametrize(
    ("identifier", "gold", "tests", "flagged"),
    [
        (
            "features/a.feature:30  Scenario: Use page.name variable",
            "+  Scenario: Use page.name variable",
            "",
            True,
        ),
        (
            "features/a.feature:30  Scenario: Use page.name variable",
            "",
            "+  Scenario: Use page.name variable",
            False,
        ),
        ("org.x.FooTest#testPowerOfTwo", "+  void testPowerOfTwo() {", "+  void testPowerOfTwo() {", False),
        ("Round > Floor year", "+    it('floor year')", "", True),
        ("Round > Floor year", "", "", False),
        ("ab", "+ab", "", False),
    ],
)
def test_a_fail_to_pass_test_only_the_gold_patch_defines_is_flagged(
    identifier: str, gold: str, tests: str, flagged: bool
) -> None:
    from agent_harness_lab.benchmark.validity import gold_only_tests

    assert bool(gold_only_tests(_config([identifier], gold, tests))) is flagged


def test_the_pinned_swe_tasks_define_their_fail_to_pass_tests_in_the_test_patch(catalog: Catalog) -> None:
    import json

    from agent_harness_lab.benchmark.validity import gold_only_tests

    root = _tasks_dir("37db108843a49bb31a592e37a75e2c40dc3f9749", "datasets/swebench_multilingual")
    if root is None:
        pytest.skip("dataset not in the local cache")
    flagged = {
        p.parent.parent.name
        for p in root.glob("*/tests/config.json")
        if gold_only_tests(json.loads(p.read_text()))
    }
    assert flagged == {"jekyll__jekyll-8761", "jekyll__jekyll-8771"}
    assert not flagged & set(catalog.benchmarks["swebench-multilingual"].profiles["quick"])
