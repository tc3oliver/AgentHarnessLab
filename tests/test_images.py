import importlib
import json
import sys
import tomllib
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import yaml
from conftest import ROOT, make_task
from scripted_endpoint import KEY, MODEL, ScriptedEndpoint
from test_harbor import fake, harbor_dict  # noqa: F401
from typer.testing import CliRunner

from agent_harness_lab.cli import app
from agent_harness_lab.core.config import EvalConfig, HarnessConfig
from agent_harness_lab.core.experiment import run_evaluation
from agent_harness_lab.core.manifest import Manifest
from agent_harness_lab.core.results import Outcome
from agent_harness_lab.dataset.base import TaskRef
from agent_harness_lab.dataset.loaders import _task_ref
from agent_harness_lab.errors import ConfigError, RunError
from agent_harness_lab.evaluation import harbor, images
from agent_harness_lab.reporting.writers import read_results


def harness(name: str = "pi", version: str = "1.0.0") -> HarnessConfig:
    return HarnessConfig(name=name, version=version)


def task(root: Path, name: str = "t", toml: str = "", dockerfile: bool = True) -> TaskRef:
    path = make_task(root, name)
    with (path / "task.toml").open("a") as file:
        file.write(toml)
    (path / "environment").mkdir()
    if dockerfile:
        (path / "environment" / "Dockerfile").write_text("FROM x\n")
    return _task_ref(path)


def test_tags_name_their_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(images, "image_id", lambda tag: tag)
    first = task(tmp_path, "My_Task")
    tag = images.task_tag(first, harness())
    assert tag.startswith("agentlab/task-my-task:pi-") and tag == images.task_tag(first, harness())
    assert tag != images.task_tag(first, harness(version="1.0.1"))
    assert tag != images.task_tag(first, harness("opencode"))
    (first.path / "environment" / "Dockerfile").write_text("FROM y\n")
    assert tag != images.task_tag(first, harness())


def test_a_rebuilt_part_replaces_the_task_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ref = task(tmp_path)
    tags = set()
    for rebuilt in ("", "harness-", "base-"):
        monkeypatch.setattr(images, "image_id", lambda tag, r=rebuilt: f"{tag}{bool(r) and r in tag}")
        tags.add(images.task_tag(ref, harness()))
    assert len(tags) == 3


def test_tests_do_not_change_the_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(images, "image_id", lambda tag: tag)
    ref = task(tmp_path)
    tag = images.task_tag(ref, harness())
    (ref.path / "tests" / "test.sh").write_text("exit 1\n")
    assert tag == images.task_tag(ref, harness())


@pytest.mark.parametrize(
    "toml", ["", "[environment]\ncpus = 1\n[agent]\ntimeout_sec = 5\n", "[environment] # note\ncpus = 1\n"]
)
def test_staging_only_adds_the_image(tmp_path: Path, toml: str) -> None:
    ref = task(tmp_path, toml=toml)
    before = {p: p.read_bytes() for p in ref.path.rglob("*") if p.is_file()}
    copy = images.stage_task(ref, tmp_path / "out" / "t", image="sha256:abc")
    assert before == {p: p.read_bytes() for p in ref.path.rglob("*") if p.is_file()}
    new, old = (tomllib.loads((d / "task.toml").read_text()) for d in (copy, ref.path))
    assert new["environment"].pop("docker_image") == "sha256:abc"
    assert new == {"environment": {}, **old}
    for path, data in before.items():
        if path.name != "task.toml":
            assert (copy / path.relative_to(ref.path)).read_bytes() == data


def test_staging_refuses_toml_it_cannot_edit(tmp_path: Path) -> None:
    ref = task(tmp_path, toml="[environment.env]\nA = 'b'\n")
    with pytest.raises(ConfigError, match=r"cannot edit task\.toml"):
        images.stage_task(ref, tmp_path / "out", image="x")


@pytest.mark.parametrize(
    ("toml", "message"),
    [
        ('[environment]\ndocker_image = "x"\n', "already uses"),
        ('[agent]\nuser = "dev"\n', "not root"),
    ],
)
def test_unsupported_tasks(tmp_path: Path, toml: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        images.check_task(task(tmp_path, toml=toml))


def test_unsupported_environments(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Dockerfile"):
        images.check_task(task(tmp_path, "a", dockerfile=False))
    ref = task(tmp_path, "b")
    (ref.path / "environment" / "docker-compose.yaml").write_text("services: {}\n")
    with pytest.raises(ConfigError, match="compose"):
        images.check_task(ref)


def test_files_the_hash_ignores_are_refused(tmp_path: Path) -> None:
    ref = task(tmp_path)
    (ref.path / "environment" / "__pycache__").mkdir()
    with pytest.raises(ConfigError, match="__pycache__"):
        images.check_task(ref)


def test_build_order_and_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    have: set[str] = set()
    calls: list[list[str]] = []

    def docker(args: list[str], *, stdin: str | None = None) -> str:
        if args[0] == "build":
            calls.append(args)
            have.add(args[args.index("-t") + 1])
        return ""

    monkeypatch.setattr(images, "_docker", docker)
    monkeypatch.setattr(images, "image_id", lambda tag: "sha256:1" if tag in have else None)
    ref = task(tmp_path)
    arms = [harness(), harness("opencode-v2", "2.0.0"), harness("oracle")]
    first = list(images.build_images(arms, [ref]))
    assert [built for _, built in first] == [True] * 5
    assert not any(a.split("=")[0] == "K" or "secret" in a for c in calls for a in c)
    assert list(images.build_images(arms, [ref])) == [(tag, False) for tag, _ in first]


def test_non_root_images_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(images, "image_id", lambda tag: "sha256:1")
    monkeypatch.setattr(images, "_docker", lambda *a, **k: "node")
    with pytest.raises(ConfigError, match="runs as node"):
        list(images.build_images([harness()], [task(tmp_path)]))


def test_docker_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RunError, match="docker image failed"):
        images.image_id("x")


def test_prebuilt_agents(config: EvalConfig) -> None:
    agent = {"name": "pi", "kwargs": {"version": "1.0.0"}}
    assert harbor.prebuilt_agent(agent, "0.27.0")["kwargs"] == {"version": "1.0.0", "skip_install": True}
    old = harbor.prebuilt_agent(agent, "0.25.0")
    assert old["name"] is None and old["import_path"] == "agentlab_prebuilt:PrebuiltPi"
    assert agent == {"name": "pi", "kwargs": {"version": "1.0.0"}}


@pytest.fixture
def endpoint(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("K", KEY)
    with ScriptedEndpoint("127.0.0.1") as server:
        yield server


def evaluate(root: Path, out: Path, fake: Path, url: str, **over: Any) -> Path:  # noqa: F811
    return run_evaluation(
        EvalConfig.model_validate(
            harbor_dict(
                root,
                out,
                fake,
                model={"id": MODEL, "revision": "a" * 40},
                inference={"backend": "vllm", "base_url": url, "api_key_env": "K"},
                harnesses=[{"name": "pi", "version": over.pop("version", "1.0.0")}],
                runner={
                    "type": "harbor",
                    "version": "0.25.0",
                    "sandbox_network": "open",
                    "command": [str(fake / "harbor")],
                    "prebuilt": True,
                    **over,
                },
            )
        )
    )


def test_run_uses_pinned_images(
    tmp_path: Path,
    fake: Path,  # noqa: F811
    endpoint: ScriptedEndpoint,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "tasks"
    for name in ("t0", "t1"):
        task(root, name)
    monkeypatch.setattr(harbor, "_output", fake_docker(harbor._output))
    monkeypatch.setattr(images, "image_id", lambda tag: f"sha256:{tag}")
    run_dir = evaluate(root, tmp_path / "runs", fake, endpoint.url)
    results = read_results(run_dir)
    assert {r.outcome for r in results} == {Outcome.SOLVED}
    assert all(r.image and r.image.startswith("sha256:agentlab/task-") for r in results)
    assert all(r.setup_s is not None for r in results)
    assert len(Manifest.read(run_dir).runtime["task_images.pi"]) == 64
    assert Manifest.read(run_dir).runtime["image.pi"].startswith("sha256:agentlab/harness-pi:1-0-0")
    job = json.loads(next((run_dir / "harbor").glob("pi-attempt1-*.config.json")).read_text())
    assert job["agents"][0]["import_path"] == "agentlab_prebuilt:PrebuiltPi"
    for entry in job["tasks"]:
        toml = tomllib.loads(Path(entry["path"], "task.toml").read_text())
        assert toml["environment"]["docker_image"].startswith("sha256:")
    path = json.loads((fake / "env.json").read_text())["PYTHONPATH"]
    assert (Path(path) / "agentlab_prebuilt.py").is_file()

    (fake / "mode").write_text("setup-failed")
    failed = read_results(evaluate(root, tmp_path / "runs3", fake, endpoint.url))
    assert {(r.outcome, r.harness_version) for r in failed} == {(Outcome.INFRA_ERROR, None)}
    assert all("wrong version" in (r.error or "") for r in failed)

    (fake / "mode").write_text("unknown-version")
    unknown = read_results(evaluate(root, tmp_path / "runs2", fake, endpoint.url))
    assert {r.outcome for r in unknown} == {Outcome.INFRA_ERROR}
    assert all("cannot read the harness version" in (r.error or "") for r in unknown)


def fake_docker(real: Any) -> Any:
    return lambda command, env: "29" if command[0] == "docker" else real(command, env)


def test_missing_images_stop_before_anything_is_written(
    tmp_path: Path,
    fake: Path,  # noqa: F811
    endpoint: ScriptedEndpoint,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task(tmp_path / "tasks", "t0")
    monkeypatch.setattr(harbor, "_output", fake_docker(harbor._output))
    monkeypatch.setattr(images, "image_id", lambda tag: None)
    with pytest.raises(ConfigError, match="agentlab images"):
        evaluate(tmp_path / "tasks", tmp_path / "runs", fake, endpoint.url)
    assert not (tmp_path / "runs").exists()
    monkeypatch.setattr(images, "image_id", lambda tag: None if "/task-" in tag else "sha256:1")
    with pytest.raises(ConfigError, match="agentlab/task-t0"):
        evaluate(tmp_path / "tasks", tmp_path / "runs", fake, endpoint.url)
    assert not (tmp_path / "runs").exists()
    with pytest.raises(ConfigError, match="docker environment"):
        evaluate(tmp_path / "tasks", tmp_path / "runs", fake, endpoint.url, environment="other")


def test_images_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(images, "image_id", lambda tag: "sha256:1")
    monkeypatch.setattr(images, "_docker", lambda *a, **k: "")
    monkeypatch.chdir(ROOT)
    done = CliRunner().invoke(app, ["images", "-c", "configs/experiments/baseline.yaml"])
    assert done.exit_code == 0 and "exists agentlab/harness-pi:" in done.output


# --- the Harbor 0.25.0 plugin, against stand-ins for Harbor's classes ---


@pytest.mark.parametrize(("out", "ok"), [("1.0.0\n", True), ("1.0.1\n", False), ("", False)])
@pytest.mark.parametrize("name", ["PrebuiltPi", "PrebuiltOpenCode"])
def test_plugin_checks_the_version(monkeypatch: pytest.MonkeyPatch, name: str, out: str, ok: bool) -> None:
    import asyncio

    class Agent:
        _version = "1.0.0"

        def get_version_command(self) -> str:
            return "x --version"

        def parse_version(self, text: str) -> str:
            return text.strip()

        async def install(self, environment: Any) -> None:
            raise AssertionError("installed")

    for module, attr in (("pi", "Pi"), ("opencode", "OpenCode")):
        stub = ModuleType(module)
        setattr(stub, attr, Agent)
        monkeypatch.setitem(sys.modules, f"harbor.agents.installed.{module}", stub)
    for parent in ("harbor", "harbor.agents", "harbor.agents.installed"):
        monkeypatch.setitem(sys.modules, parent, ModuleType(parent))
    monkeypatch.syspath_prepend(str(harbor._PLUGIN_DIR))
    monkeypatch.delitem(sys.modules, "agentlab_prebuilt", raising=False)
    plugin = importlib.import_module("agentlab_prebuilt")

    class Environment:
        async def exec(self, command: str) -> Any:
            return SimpleNamespace(return_code=0, stdout=out)

    install = getattr(plugin, name)().install(Environment())
    if ok:
        asyncio.run(install)
    else:
        with pytest.raises(RuntimeError, match=r"not 1\.0\.0"):
            asyncio.run(install)
    monkeypatch.delitem(sys.modules, "agentlab_prebuilt")


@pytest.mark.parametrize("toml", ["", "[agent]\ntimeout_sec = 5\n[environment]\ncpus = 1\n"])
def test_staging_can_restrict_the_whole_trial(tmp_path: Path, toml: str) -> None:
    ref = task(tmp_path, toml=toml)
    copy = images.stage_task(ref, tmp_path / "out" / "t", image="sha256:abc", inference_only=True)
    new, old = (tomllib.loads((d / "task.toml").read_text()) for d in (copy, ref.path))
    env = new.pop("environment")
    assert env.pop("network_mode") == "allowlist" and env.pop("docker_image") == "sha256:abc"
    assert new == {k: v for k, v in old.items() if k != "environment"} and env == old.get("environment", {})
    only = images.stage_task(ref, tmp_path / "out" / "u", inference_only=True)
    assert "docker_image" not in (only / "task.toml").read_text()
    assert (only / "tests" / "test.sh").is_file()


@pytest.mark.parametrize(
    "toml",
    [
        '[agent]\nnetwork_mode = "public"\n',
        '[environment]\nallowed_hosts = ["pypi.org"]\n',
        "[environment]\nallow_internet = true\n",
        '[verifier]\nnetwork_mode = "public"\n',
        "[verifier.environment]\nallow_internet = true\n",
    ],
)
def test_staging_does_not_override_a_task_network_policy(tmp_path: Path, toml: str) -> None:
    ref = task(tmp_path, toml=toml)
    with pytest.raises(ConfigError, match="own network policy"):
        images.stage_task(ref, tmp_path / "out", inference_only=True)
    with pytest.raises(ConfigError, match="own network policy"):
        images.check_network(ref)


@pytest.mark.parametrize("name", ["docker-compose.yaml", "compose.yml"])
def test_compose_tasks_are_refused_when_restricted(tmp_path: Path, name: str) -> None:
    ref = task(tmp_path)
    (ref.path / "environment" / name).write_text("services: {}\n")
    with pytest.raises(ConfigError, match="compose"):
        images.check_network(ref)


@pytest.mark.parametrize(
    "toml",
    ['[verifier.environment]\ndocker_image = "x"\n', '[verifier]\nenvironment_mode = "elsewhere"\n'],
)
def test_a_verifier_environment_of_its_own_is_refused_when_restricted(tmp_path: Path, toml: str) -> None:
    ref = task(tmp_path, toml=toml)
    with pytest.raises(ConfigError, match="separate verifier"):
        images.check_network(ref)


def test_a_separate_verifier_container_gets_no_network_and_the_sizes_of_the_environment(
    tmp_path: Path,
) -> None:
    toml = '[environment]\ncpus = 2\nmemory_mb = 4096\n[verifier]\nenvironment_mode = "separate"\n'
    ref = task(tmp_path, toml=toml)
    images.check_network(ref)  # allowed: a fresh container of the same image
    copy = images.stage_task(ref, tmp_path / "out" / "t", image="sha256:abc", inference_only=True)
    new = tomllib.loads((copy / "task.toml").read_text())
    assert new["environment"]["network_mode"] == "allowlist"
    assert new["verifier"]["environment_mode"] == "separate"
    assert new["verifier"]["environment"] == {"cpus": 2, "memory_mb": 4096, "network_mode": "no-network"}
    open_copy = images.stage_task(ref, tmp_path / "out" / "u", image="sha256:abc")
    assert "environment" not in tomllib.loads((open_copy / "task.toml").read_text())["verifier"]


SEPARATE = '[environment]\ncpus = 2\n[verifier]\nenvironment_mode = "separate"\n'


def test_a_separate_verifier_takes_its_network_from_a_compose_file_of_ours(tmp_path: Path) -> None:
    ref = task(tmp_path, toml=SEPARATE)
    copy = images.stage_task(
        ref, tmp_path / "out" / "t", image="sha256:abc", inference_only=True, verifier_subnet=True
    )
    compose = yaml.safe_load((copy / "environment" / "docker-compose.yaml").read_text())
    assert compose == {"networks": {"default": {"ipam": {"config": [{"subnet": "${AHL_SUBNET:?}"}]}}}}
    new = tomllib.loads((copy / "task.toml").read_text())
    assert new["environment"]["env"] == {"AHL_SUBNET": "${AHL_MAIN_SUBNET}"}
    assert new["verifier"]["environment"]["env"] == {"AHL_SUBNET": "${AHL_VERIFIER_SUBNET}"}
    assert new["verifier"]["environment"]["network_mode"] == "no-network"
    assert not (ref.path / "environment" / "docker-compose.yaml").exists()  # the source task is untouched
    for kwargs in ({"inference_only": True}, {"verifier_subnet": True}):
        other = images.stage_task(ref, tmp_path / "out" / f"o{len(kwargs)}{next(iter(kwargs))}", **kwargs)
        assert not (other / "environment" / "docker-compose.yaml").exists()
    plain = task(tmp_path, "p")
    copy = images.stage_task(plain, tmp_path / "out" / "p", inference_only=True, verifier_subnet=True)
    assert not (copy / "environment" / "docker-compose.yaml").exists()  # not a separate verifier


@pytest.mark.parametrize(
    "toml",
    [
        SEPARATE + '[verifier.environment.env]\nAHL_SUBNET = "10.0.0.0/28"\n',
        SEPARATE + '[verifier.environment]\ndocker_image = "x"\n',
    ],
)
def test_a_task_cannot_supply_its_own_verifier_environment(tmp_path: Path, toml: str) -> None:
    ref = task(tmp_path, toml=toml)
    with pytest.raises(ConfigError, match="separate verifier"):
        images.stage_task(ref, tmp_path / "o", inference_only=True, verifier_subnet=True)


def test_a_task_cannot_supply_its_own_compose_file_for_the_verifier_network(tmp_path: Path) -> None:
    ref = task(tmp_path, toml=SEPARATE)
    (ref.path / "environment" / "docker-compose.yaml").write_text("services: {}\n")
    with pytest.raises(ConfigError, match="compose"):
        images.stage_task(ref, tmp_path / "o", inference_only=True, verifier_subnet=True)


def test_a_task_with_its_own_environment_env_is_refused_for_the_verifier_network(tmp_path: Path) -> None:
    ref = task(tmp_path, toml=SEPARATE + '[environment.env]\nX = "1"\n')
    with pytest.raises(ConfigError, match=r"environment\.env|copy"):
        images.stage_task(ref, tmp_path / "o", inference_only=True, verifier_subnet=True)


@pytest.mark.parametrize(
    "name",
    [
        "Dockerfile",
        "Dockerfile.verify",
        "docker-compose.yaml",
        "docker-compose.yml",
        "compose.yaml",
        "compose.yml",
    ],
)
@pytest.mark.parametrize("toml", ["", SEPARATE])
def test_a_verifier_environment_of_tests_is_refused_in_every_mode(
    tmp_path: Path, name: str, toml: str
) -> None:
    ref = task(tmp_path, toml=toml)
    (ref.path / "tests").mkdir(exist_ok=True)
    (ref.path / "tests" / name).write_text("services:\n  x:\n    network_mode: host\n")
    for check in (images.check_network, images.check_task):
        with pytest.raises(ConfigError, match="would define a container for the verifier"):
            check(ref)
    with pytest.raises(ConfigError, match="verifier"):
        images.stage_task(ref, tmp_path / "o", inference_only=True, verifier_subnet=True)


def test_a_value_toml_cannot_hold_is_refused_not_a_decode_error(tmp_path: Path) -> None:
    bad = SEPARATE.replace("cpus = 2", "cpus = 2\nextra = [{ a = 1 }]")
    ref = task(tmp_path, toml=bad)
    with pytest.raises(ConfigError, match="cannot copy"):
        images.stage_task(ref, tmp_path / "o", inference_only=True)


def test_a_dry_run_checks_the_edit_and_writes_nothing(tmp_path: Path) -> None:
    ref = task(tmp_path, toml=SEPARATE)
    target = tmp_path / "out" / "t"
    images.stage_task(ref, target, image="sha256:x", inference_only=True, verifier_subnet=True, dry_run=True)
    assert not target.exists() and not (tmp_path / "out").exists()
    bad = task(tmp_path, "b", toml=SEPARATE.replace("cpus = 2", "cpus = 2\nextra = [{ a = 1 }]"))
    with pytest.raises(ConfigError, match="cannot copy"):
        images.stage_task(bad, target, inference_only=True, dry_run=True)


def test_staging_can_write_the_allowed_hosts_into_the_task(tmp_path: Path) -> None:
    ref = task(tmp_path, toml="[environment]\ncpus = 1\n")
    copy = images.stage_task(
        ref, tmp_path / "out" / "t", image="sha256:abc", inference_only=True, allowed_hosts=["172.17.0.1"]
    )
    new = tomllib.loads((copy / "task.toml").read_text())
    assert new["environment"] == {
        "cpus": 1,
        "docker_image": "sha256:abc",
        "network_mode": "allowlist",
        "allowed_hosts": ["172.17.0.1"],
    }
    plain = images.stage_task(ref, tmp_path / "out" / "u", inference_only=True)
    assert "allowed_hosts" not in tomllib.loads((plain / "task.toml").read_text())["environment"]


class StubDocker:
    """Records docker calls; `fail_pull` makes the pull fail like a rate limit."""

    def __init__(self, fail_pull: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.fail_pull = fail_pull
        self.present: set[str] = set()

    def run(self, args: Any, *, stdin: str | None = None) -> str:
        self.calls.append(list(args))
        if args[0] == "pull" and self.fail_pull:
            raise RunError("docker pull failed: toomanyrequests")
        if args[:2] == ["image", "inspect"]:
            return "root"
        return ""

    def image_id(self, tag: str) -> str | None:
        return tag if tag in self.present else None


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> StubDocker:
    docker = StubDocker()
    monkeypatch.setattr(images, "_docker", docker.run)
    monkeypatch.setattr(images, "image_id", docker.image_id)
    return docker


DECLARED = '[environment]\ndocker_image = "alexgshaw/t:20251031"\n'


def test_a_task_with_its_own_image_is_pulled_and_tagged_without_building(
    tmp_path: Path, stub: StubDocker
) -> None:
    ref = task(tmp_path, toml=DECLARED)
    with pytest.raises(ConfigError, match="already uses"):
        list(images.build_images([], [ref]))  # off by default
    assert not stub.calls
    list(images.build_images([], [ref], declared_images=True))
    verbs = [c[0] for c in stub.calls]
    assert verbs == ["pull", "tag", "image"] and "build" not in verbs
    assert stub.calls[0][-1] == "alexgshaw/t:20251031" and stub.calls[1][1] == "alexgshaw/t:20251031"
    assert stub.calls[1][2].startswith("agentlab/base-t:")
    assert images._base_tag(ref) != images._base_tag(task(tmp_path, "u", toml=DECLARED.replace("t:", "u:")))


def test_a_failed_pull_is_an_infrastructure_failure_and_never_builds_the_dockerfile(
    tmp_path: Path, stub: StubDocker
) -> None:
    stub.fail_pull = True
    with pytest.raises(
        RunError, match=r"infrastructure failure: cannot pull alexgshaw/t:20251031.*toomanyrequests"
    ):
        list(images.build_images([], [task(tmp_path, toml=DECLARED)], declared_images=True))
    assert all(c[0] != "build" for c in stub.calls)


def test_an_existing_base_is_not_pulled_again(tmp_path: Path, stub: StubDocker) -> None:
    ref = task(tmp_path, toml=DECLARED)
    stub.present.add(images._base_tag(ref))
    list(images.build_images([], [ref], declared_images=True))
    assert [c[0] for c in stub.calls] == ["image"]


def test_a_task_without_its_own_image_takes_the_old_path(tmp_path: Path, stub: StubDocker) -> None:
    ref = task(tmp_path)
    for flag in (False, True):
        stub.calls.clear()
        list(images.build_images([], [ref], declared_images=flag))
        assert [c[0] for c in stub.calls] == ["build", "image"] and "pull" not in {c[0] for c in stub.calls}
    assert images._base_tag(ref) == f"agentlab/base-t:{images.hash_task(ref.path / 'environment')[:16]}"


def test_staging_replaces_the_tasks_own_image(tmp_path: Path) -> None:
    ref = task(tmp_path, toml=DECLARED)
    copy = images.stage_task(ref, tmp_path / "out" / "t", image="sha256:abc")
    assert tomllib.loads((copy / "task.toml").read_text())["environment"]["docker_image"] == "sha256:abc"


HEADER = '# /// script\n# requires-python = ">=3.11"\n# dependencies = ["swebench==4.1.0"]\n# ///\n'


def with_test_sh(ref: TaskRef, text: str) -> TaskRef:
    (ref.path / "tests").mkdir(exist_ok=True)
    (ref.path / "tests" / "test.sh").write_text(text)
    return ref


def test_the_prep_script_is_the_header_of_the_tasks_own_test_sh(tmp_path: Path) -> None:
    ref = with_test_sh(task(tmp_path), f"#!/bin/bash\ncat > parser.py <<EOF\n{HEADER}import x\nEOF\n")
    assert images._prep_script(ref) == HEADER + "pass\n"
    with pytest.raises(ConfigError, match="no `# /// script` header"):
        images._prep_script(with_test_sh(task(tmp_path, "u"), "#!/bin/bash\n"))


def test_a_prep_changes_the_base_tag_and_nothing_else_does(tmp_path: Path) -> None:
    ref = with_test_sh(task(tmp_path), HEADER)
    plain = images._base_tag(ref)
    assert images._base_tag(ref, "uv-offline") != plain and images._base_tag(ref, None) == plain
    with_test_sh(ref, HEADER.replace("4.1.0", "4.2.0"))
    assert images._base_tag(ref, "uv-offline") != images._base_tag(task(tmp_path, "v"), None)


def test_the_prep_layer_is_built_on_the_base_and_named_as_the_prepared_base(
    tmp_path: Path, stub: StubDocker
) -> None:
    ref = with_test_sh(task(tmp_path), HEADER)
    list(images.build_images([], [ref], prep="uv-offline"))
    builds = [c for c in stub.calls if c[0] == "build"]
    assert len(builds) == 2  # the Dockerfile's base, then the prep layer on top of it
    assert builds[0][-1].endswith("environment") and builds[0][3] == images._base_tag(ref)
    assert f"BASE={images._base_tag(ref)}" in builds[1] and images._base_tag(ref, "uv-offline") in builds[1]
    stub.calls.clear()
    list(images.build_images([], [ref]))
    assert [c[0] for c in stub.calls] == ["build", "image"]  # without a prep: as before
