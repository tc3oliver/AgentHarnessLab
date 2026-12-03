"""SWE-rebench V1 hedge converter (configs/datasets/swe-train/rebench*.py; docs/DATASETS.md)."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from conftest import ROOT

DIR = ROOT / "configs/datasets/swe-train"


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"swe_train_{name}_t", DIR / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rb = load("rebench")
PATCH = "diff --git a/pkg/mod.py b/pkg/mod.py\n--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -1 +1 @@\n-x\n+y\n"
PYX = (
    "diff --git a/pkg/fast.pyx b/pkg/fast.pyx\n--- a/pkg/fast.pyx\n+++ b/pkg/fast.pyx\n@@ -1 +1 @@\n-x\n+y\n"
)
SETUP = "diff --git a/setup.py b/setup.py\n--- a/setup.py\n+++ b/setup.py\n@@ -1 +1 @@\n-x\n+y\n"
TEST_PATCH = (
    "diff --git a/tests/test_mod.py b/tests/test_mod.py\n--- a/tests/test_mod.py\n"
    "+++ b/tests/test_mod.py\n@@ -1 +1 @@\n-a\n+b\n"
)
DJANGO_STYLE = {"log_parser": "parse_log_django", "test_cmd": "./runtests.py"}
CONFIG = {"log_parser": "parse_log_pytest", "test_cmd": "pytest --no-header -rA"}


LAYOUT = {"verified": True, "repo_dir": "/testbed", "conda_root": "/opt/conda", "env": None}


def row(iid: str, repo: str, **over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "instance_id": iid,
        "repo": repo,
        "base_commit": "a" * 40,
        "patch": PATCH,
        "test_patch": TEST_PATCH,
        "problem_statement": "The thing is broken.",
        "FAIL_TO_PASS": ["tests/test_mod.py::test_fix"],
        "PASS_TO_PASS": ["tests/test_mod.py::test_old"],
        "license_name": "MIT License",
        "docker_image": f"swerebench/sweb.eval.x86_64.{iid.lower().replace('__', '_1776_')}",
        "install_config": CONFIG,
    }
    return {**base, **over}


def test_licence_names_map_to_permissive_spdx_ids_and_everything_else_is_refused() -> None:
    n = rb.normalise_license
    assert n("MIT License") == "MIT" and n("Apache License 2.0") == "Apache-2.0"
    assert n('BSD 3-Clause "New" or "Revised" License') == "BSD-3-Clause" and n("BSD") == "BSD-3-Clause"
    assert n('BSD 2-Clause "Simplified" License') == "BSD-2-Clause" and n("ISC License") == "ISC"
    assert n("Apache License 2.0 or MIT License") == "Apache-2.0"  # every alternative is permissive
    assert n("MIT/Apache-2.0 Dual License") == "MIT"
    refused_names = [
        None,
        "",
        "GNU General Public License v3.0",
        "Mozilla Public License 2.0",
        "Academic Free License 3.0",
        'BSD 4-Clause "Original" or "Old" License',
        "Other",
        "MIT or GPL-3.0",
    ]
    for refused in refused_names:
        assert n(refused) is None, refused
    assert rb.normalise_license("Apache License 2.0 or GPL v2") is None  # one alternative is not


def test_every_exclusion_removes_its_rows_at_repository_level() -> None:
    prep = rb._prepare()
    rows = [
        row("acme__good-1", "acme/good"),
        row("dask__dask-1", "dask/dask"),  # validation stratum A
        row("gweis__isodate-1", "gweis/isodate"),  # validation stratum B
        row("sympy__sympy-1", "sympy/sympy"),  # SWE-bench Verified
        row("jmespath__jmespath.py-1", "jmespath/jmespath.py"),  # devbench group of exclusions.json
        row("acme__noimg-1", "acme/noimg", docker_image=None),
        row("acme__mpl-1", "acme/mpl", license_name="Mozilla Public License 2.0"),
        row("acme__gpl-1", "acme/gpl", license_name="GPLv3"),
        row("acme__nopytest-1", "acme/nopytest", install_config=DJANGO_STYLE),
        row("acme__nof2p-1", "acme/nof2p", FAIL_TO_PASS=[]),
        row("acme__badid-1", "acme/badid", FAIL_TO_PASS=["test_fix"]),
        row("acme__cython-1", "acme/cython", patch=PYX),
        row("acme__setup-1", "acme/setup", patch=SETUP),
        row("acme__doctest-1", "acme/doctest", FAIL_TO_PASS=["pkg/mod.py::pkg.mod.f"]),
    ]  # fmt: skip
    kept, counts = prep and rb.screen(rows, prep)
    assert [r["instance_id"] for r in kept] == ["acme__good-1"]
    assert counts["total"] == len(rows) and counts["kept"] == 1
    assert counts["excluded:no_image"] == 1 and counts["excluded:validation"] == 2
    assert counts["excluded:swe_bench_verified"] == 1 and counts["excluded:devbench"] == 1
    assert counts["excluded:licence_not_permissive"] == 2 and counts["excluded:not_pytest"] == 1
    assert counts["excluded:no_fail_to_pass"] == 1 and counts["excluded:test_ids_not_path_name"] == 1
    assert counts["excluded:needs_build"] == 1 and counts["excluded:protected_paths"] == 1
    assert counts["excluded:patched_file_holds_tests"] == 1


def test_the_validation_and_verified_repositories_are_the_ones_the_plan_names() -> None:
    assert {r.lower() for r in rb.VALIDATION} == {
        "dask/dask", "datamade/usaddress", "gweis/isodate", "pyparsing/pyparsing",
        "python-openxml/python-docx", "tkrajina/gpxpy", "weaveworks/grafanalib",
    }  # fmt: skip
    assert len(rb.SWE_BENCH_VERIFIED) == 12 and "django/django" in rb.SWE_BENCH_VERIFIED
    table = rb.exclusion_groups()
    assert table["dask/dask"] == "validation" and table["sympy/sympy"] == "swe_bench_verified"


def test_the_pool_follows_the_hashed_order_and_cap_of_training_selection() -> None:
    from agent_harness_lab.training import selection

    rows = [row(f"owner{r}__repo{r}-{n}", f"owner{r}/repo{r}") for r in range(30) for n in range(1, 4)]
    ids = rb.draw(rows, 10)
    repos = sorted({r["repo"] for r in rows})
    expected = selection.choose(
        [r["instance_id"] for r in rows], repos, seed=rb.SEED, per_repo=1, max_repos=10
    )
    assert sorted(ids) == sorted(expected) and len(ids) == 10
    assert len({i.split("-")[0] for i in ids}) == 10  # one task per repository
    assert rb.draw(list(reversed(rows)), 10) == ids  # input order does not matter


def test_github_must_agree_with_the_row_and_only_the_repositories_walked_are_looked_up() -> None:
    rows = [row(f"o{r}__r{r}-1", f"o{r}/r{r}") for r in range(20)]
    asked: list[str] = []

    def lookup(repo: str) -> str | None:
        asked.append(repo)
        return None if repo.endswith(("r3", "r7")) else "MIT"  # GitHub reports no licence for two of them

    ids, stats = rb.draw_verified(rows, 5, lookup)
    assert len(ids) == 5 and not {"o3/r3", "o7/r7"} & {
        i.split("__")[0] + "/" + i.split("__")[1].split("-")[0] for i in ids
    }
    assert stats["repositories_examined"] == len(asked) < 20 and stats["repositories_rejected_by_github"] <= 2
    other, _ = rb.draw_verified(rows, 5, lambda repo: "Apache-2.0")  # GitHub disagrees with every row
    assert other == []


def test_the_dockerfile_removes_the_leaks_of_the_images_own_harness() -> None:
    prep = rb._prepare()
    text = rb.dockerfile(row("acme__good-1", "acme/good"), LAYOUT, prep)
    assert "FROM swerebench/sweb.eval.x86_64.acme_1776_good-1" in text
    assert "rm -f /swebench_instance.json /issue.md" in text  # the file holds the reference patch
    assert "/opt/conda/pkgs" in text and "rm -rf .pytest_cache .git" in text and "ln -sfn" not in text
    elsewhere = rb.dockerfile(
        row("acme__good-1", "acme/good"), {**LAYOUT, "repo_dir": "/workspace/repo"}, prep
    )
    assert "WORKDIR /workspace/repo" in elsewhere and "ln -sfn /workspace/repo /testbed" in elsewhere
    assert "conda activate" not in rb.test_sh(LAYOUT)
    assert "conda activate py39" in rb.test_sh({**LAYOUT, "env": "py39"})


def test_a_task_is_written_like_a_swe_gym_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("tomli_w")
    prep = rb._prepare()
    monkeypatch.setattr(
        prep, "gym_restore", lambda rec, cache, scratch: ({"tests/test_mod.py": b"after\n"}, [])
    )
    rows = {"acme__good-1": row("acme__good-1", "acme/good")}
    names, skipped = rb.build(
        rows, ["acme__good-1"], tmp_path, tmp_path / "cache", rb.REVISION, {"acme__good-1": LAYOUT}
    )
    assert names == ["acme__good-1"] and skipped == []
    task = tmp_path / "acme__good-1"
    config = json.loads((task / "tests/config.json").read_text())
    assert config["FAIL_TO_PASS"] == ["tests/test_mod.py::test_fix"] and config["selection"] == "files"
    assert (task / "tests/restore/tests/test_mod.py").read_bytes() == b"after\n"
    assert (task / "solution/solution.diff").read_text() == PATCH
    toml = (task / "task.toml").read_text()
    assert (
        'environment_mode = "separate"' in toml
        and "nebius/SWE-rebench" in toml
        and 'repository = "acme/good"' in toml
    )
    assert "source /opt/conda/bin/activate" in (task / "tests/test.sh").read_text()
    assert "swebench_instance" not in (task / "instruction.md").read_text()
    # a task whose test files cannot be fetched is skipped with the reason, not written
    monkeypatch.setattr(
        prep, "gym_restore", lambda rec, cache, scratch: (_ for _ in ()).throw(RuntimeError("no network"))
    )
    names, skipped = rb.build(
        rows, ["acme__good-1"], tmp_path / "two", tmp_path / "cache", rb.REVISION, {"acme__good-1": LAYOUT}
    )
    assert names == [] and "no network" in skipped[0]


def test_build_refuses_a_task_whose_image_has_no_verified_layout(tmp_path: Path) -> None:
    rows = {"acme__good-1": row("acme__good-1", "acme/good")}
    for layouts in (
        {},
        {"acme__good-1": {**LAYOUT, "verified": False}},
        {"acme__good-1": {"verified": True}},
    ):
        with pytest.raises(SystemExit, match="acme__good-1"):
            rb.build(rows, ["acme__good-1"], tmp_path / "out", tmp_path / "cache", rb.REVISION, layouts)
    assert not (tmp_path / "out").exists()  # nothing was written before the refusal


def test_the_stored_layout_and_the_inner_line_follow_the_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("tomli_w")
    prep = rb._prepare()
    monkeypatch.setattr(prep, "gym_restore", lambda rec, cache, scratch: ({"tests/test_mod.py": b"x\n"}, []))
    other = {**LAYOUT, "repo_dir": "/workspace/repo", "env": "py39"}
    rows = {"a__x-1": row("a__x-1", "a/x"), "b__y-1": row("b__y-1", "b/y")}
    layouts = {"a__x-1": LAYOUT, "b__y-1": other}  # a layout belongs to an image, not to the dataset
    rb.build(rows, list(rows), tmp_path, tmp_path / "cache", rb.REVISION, layouts)
    stored = json.loads((tmp_path / "b__y-1/tests/config.json").read_text())["layout"]
    assert stored == {"repo_dir": "/workspace/repo", "conda_root": "/opt/conda", "env": "py39"}
    assert "WORKDIR /workspace/repo" in (tmp_path / "b__y-1/environment/Dockerfile").read_text()
    assert "WORKDIR /testbed" in (tmp_path / "a__x-1/environment/Dockerfile").read_text()
    assert rb.inner(other, "leak_check.py") == (
        "source /opt/conda/bin/activate; conda activate py39; "
        "SWE_TRAIN_REPO=/workspace/repo python /leak_check.py"
    )
    assert rb.inner(LAYOUT, "vendored_copy.py") == (
        "source /opt/conda/bin/activate; SWE_TRAIN_REPO=/testbed python /vendored_copy.py"
    )


def test_github_errors_are_retried_then_raised_and_never_cached_as_no_licence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    calls: list[list[str]] = []
    answers = iter(
        [
            subprocess.CompletedProcess([], 1, "", "gh: HTTP 502 bad gateway"),  # a failure: retried
            subprocess.CompletedProcess([], 0, "MIT\n", ""),
            subprocess.CompletedProcess([], 0, "null\n", ""),  # a definite "no licence"
            subprocess.CompletedProcess(
                [], 1, "", "gh: Not Found (HTTP 404)"
            ),  # the repository is gone: definite
            subprocess.CompletedProcess([], 1, "", "gh: API rate limit exceeded (HTTP 403)"),
            subprocess.CompletedProcess([], 1, "", "gh: API rate limit exceeded (HTTP 403)"),
        ]
    )

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return next(answers)

    monkeypatch.setattr(rb.subprocess, "run", fake_run)
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert rb.github_spdx("a/b") == "MIT" and len(calls) == 2
    assert rb.github_spdx("a/c") is None and rb.github_spdx("a/d") is None
    with pytest.raises(rb.GitHubError, match="rate limit"):
        rb.github_spdx("a/e", attempts=2)
    cache = tmp_path / "gh.json"
    lookup = rb.github_lookup(cache, fetch=lambda repo: (_ for _ in ()).throw(rb.GitHubError("down")))
    with pytest.raises(rb.GitHubError):
        lookup("a/f")
    assert not cache.exists()  # a failure is not remembered as "no licence"
    definite = rb.github_lookup(cache, fetch=lambda repo: None)
    assert definite("a/g") is None and json.loads(cache.read_text()) == {"a/g": None}


OUT = "\n".join(
    [
        "GITDIR /testbed {base}",
        "CONDA /opt/conda",
        "ENV /opt/conda py39 pytest",
        "LS / bin etc opt testbed tmp usr var swebench_instance.json issue.md .dockerenv",
        "LS /root .bashrc .cache",
        "LS /tmp",
    ]
)


def test_the_probe_reads_the_layout_of_one_image() -> None:
    probe = load("rebench_probe")
    base = "b" * 40
    layout = probe.parse(OUT.format(base=base), base)
    assert (
        layout["repo_dir"] == "/testbed" and layout["env"] == "py39" and layout["conda_root"] == "/opt/conda"
    )
    assert layout["verified"] is True
    assert layout["leaks_in_image"] == ["/swebench_instance.json", "/issue.md"]  # the Dockerfile deletes both
    elsewhere = probe.parse(
        OUT.replace("/testbed {base}", "/workspace/repo {base}")
        .replace("testbed", "workspace")
        .format(base=base),
        base,
    )
    assert elsewhere["repo_dir"] == "/workspace/repo"
    base_env = probe.parse(f"GITDIR /w {base}\nCONDA /opt/conda\nBASEPYTEST /opt/conda\nLS /tmp\n", base)
    assert base_env["env"] is None


def test_the_probe_refuses_what_could_hide_the_fix() -> None:
    probe = load("rebench_probe")
    base = "b" * 40
    ok = OUT.format(base=base)
    with pytest.raises(ValueError, match="no git repository"):
        probe.parse(ok.replace(base, "d" * 40), base)
    with pytest.raises(ValueError, match=r"a \.git outside the repository"):
        probe.parse(ok + "\nGITDIR /opt/clone " + "c" * 40, base)  # even one that is not at the base commit
    with pytest.raises(ValueError, match=r"a \.git outside the repository"):
        probe.parse(ok + "\nGITDIR /root/.cache/x none", base)
    with pytest.raises(ValueError, match="no environment with pytest"):
        probe.parse(ok.replace("ENV /opt/conda py39 pytest", "ENV /opt/conda py39 nopytest"), base)
    with pytest.raises(ValueError, match=r"unexpected entries.*/gold\.patch"):
        probe.parse(ok.replace("LS / bin", "LS / gold.patch bin"), base)
    with pytest.raises(ValueError, match=r"unexpected entries.*/tmp/solution\.diff"):
        probe.parse(ok.replace("LS /tmp", "LS /tmp solution.diff"), base)
    allowed = probe.parse(ok.replace("LS /tmp", "LS /tmp hsperfdata_root"), base, allow={"hsperfdata_root"})
    assert allowed["verified"]


def test_the_leak_check_finds_a_git_directory_and_a_text_file_with_the_patch_outside_the_repository(
    tmp_path: Path,
) -> None:
    leak = load("leak_check")
    root = tmp_path / "fs"
    repo = root / "workspace" / "repo"
    (repo / ".git").mkdir(parents=True)  # the repository's own .git is not a finding
    (root / "testbed").symlink_to(repo)  # /testbed is a link to the real directory
    (root / "opt/harness/.git").mkdir(parents=True)
    (root / "tmp").mkdir()
    (root / "tmp/instance.json").write_text(json.dumps({"patch": PATCH, "problem": "x"}))
    (root / "tmp/notes.txt").write_text("nothing here\n")
    (root / "tmp/blob.bin").write_bytes(b"\0diff --git a/pkg/mod.py b/pkg/mod.py")
    big = root / "tmp/big.txt"
    big.write_text("diff --git a/pkg/mod.py b/pkg/mod.py\n" + "x" * 5000)
    skip = (str(repo),)
    gits = leak.git_dirs_outside(repo=str(repo), skip=skip, root=str(root))
    assert gits == [str(root / "opt/harness/.git")]
    found = leak.text_leaks(["pkg/mod.py"], {"y = 1"}, repo=str(repo), skip=skip, cap=1000, root=str(root))
    assert found == [
        f"{root / 'tmp' / 'instance.json'} holds a diff of a fixed file"
    ]  # binary and oversized files are not read
    assert leak.text_leaks(["pkg/other.py"], set(), repo=str(repo), skip=skip, cap=1000, root=str(root)) == []
    # the distinctive lines alone count only from three of them; one or two are too common to mean anything
    (root / "tmp/lines.txt").write_text("alpha = compute(1)\nbeta = compute(2)\ngamma = compute(3)\n")
    lines = {"alpha = compute(1)", "beta = compute(2)", "gamma = compute(3)"}
    three = leak.text_leaks(["z.py"], lines, repo=str(repo), skip=skip, cap=1000, root=str(root))
    assert [f for f in three if "lines.txt" in f] == [
        f"{root / 'tmp' / 'lines.txt'} holds the distinctive lines of the fix"
    ]
    assert [
        f
        for f in leak.text_leaks(
            ["z.py"], set(list(lines)[:2]), repo=str(repo), skip=skip, cap=1000, root=str(root)
        )
        if "lines" in f
    ] == []
    assert (
        str(Path(leak.REPO).resolve()) == leak.REPO
    )  # the repository path is resolved once, symlinks included
