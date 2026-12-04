import asyncio
import ipaddress
from pathlib import Path
from typing import Any

import pytest
import yaml

from agent_harness_lab.evaluation import networks
from agent_harness_lab.training.openenv_net import TrialNetworks

URL = "http://172.17.0.1:8300/v1/session-1"


def pool(tmp_path: Path) -> networks.SubnetPool:
    return networks.SubnetPool(networks.parse_pool("10.231.9.0/26"), [], tmp_path / "locks", scan=lambda: [])


def test_a_rollout_gets_a_subnet_a_forwarder_and_a_url_that_names_it(tmp_path: Path) -> None:
    nets = TrialNetworks(pool(tmp_path), tmp_path / "ov")
    url, overlay = nets.prepare("trial-a", URL)
    assert (
        url == f"http://{networks.PROXY_HOST}:8300/v1/session-1"
    )  # path kept, host and port: the forwarder's
    document = yaml.safe_load(overlay.read_text())
    service = document["services"][networks.PROXY_HOST]
    assert service["command"] == ["-L", "tcp://:8300/172.17.0.1:8300"]  # one port, one fixed upstream
    assert service["cap_drop"] == ["ALL"] and service["read_only"] is True and "privileged" not in service
    assert document["networks"]["default"]["ipam"]["config"] == [{"subnet": "10.231.9.0/28"}]
    assert set(document) == {"services", "networks"}  # nothing else a task or an agent could have influenced


def test_each_rollout_has_its_own_subnet_until_it_is_released(tmp_path: Path) -> None:
    nets = TrialNetworks(pool(tmp_path), tmp_path / "ov")
    subnets = []
    for name in ("a", "b", "c", "d"):
        _, path = nets.prepare(name, URL)
        subnets.append(yaml.safe_load(path.read_text())["networks"]["default"]["ipam"]["config"][0]["subnet"])
    assert len(set(subnets)) == 4 and nets.held() == 4
    with pytest.raises(networks.ConfigError):
        nets.prepare("e", URL)  # a /26 holds four /28
    nets.release("b")
    assert nets.held() == 3 and not (tmp_path / "ov" / "b.yaml").exists()
    nets.prepare("e", URL)  # b's subnet is free again
    nets.release("never-seen")  # releasing twice, or something unknown, is harmless


def test_a_retried_rollout_does_not_keep_two_subnets(tmp_path: Path) -> None:
    nets = TrialNetworks(pool(tmp_path), tmp_path / "ov")
    nets.prepare("same", URL)
    nets.prepare("same", URL)
    assert nets.held() == 1


def test_a_lease_nobody_gave_back_is_taken_after_its_age(tmp_path: Path) -> None:
    now = [0.0]
    nets = TrialNetworks(pool(tmp_path), tmp_path / "ov", max_age_s=100, clock=lambda: now[0])
    for name in "abcd":
        nets.prepare(name, URL)
    now[0] = 101.0
    nets.prepare("e", URL)  # sweeps the four stale ones first, so there is room
    assert nets.held() == 1


@pytest.mark.parametrize(
    "url", ["http://proxy.example:8300/v1", "https://172.17.0.1:8300/v1", "http://[::1]:8300/v1"]
)
def test_only_an_http_address_endpoint_can_be_forwarded(tmp_path: Path, url: str) -> None:
    with pytest.raises(ValueError, match=r"IPv4 address|http only"):
        TrialNetworks(pool(tmp_path), tmp_path / "ov").prepare("x", url)


def test_without_a_pool_the_trial_still_gets_the_forwarder_only(tmp_path: Path) -> None:
    _, path = TrialNetworks(None, tmp_path / "ov").prepare("x", "http://172.17.0.1:8300/v1")
    document = yaml.safe_load(path.read_text())
    assert "networks" not in document and ipaddress.IPv4Address("172.17.0.1")


def test_a_failed_config_build_releases_the_lease_and_the_overlay_at_once(tmp_path: Path) -> None:
    nets = TrialNetworks(pool(tmp_path), tmp_path / "ov")

    def broken(url: str, overlay: Path, task_dir: Path) -> None:
        raise RuntimeError("bad config")

    with pytest.raises(RuntimeError):
        nets.build("trial-b", URL, tmp_path, broken)
    assert nets.held() == 0 and not list((tmp_path / "ov").iterdir())
    assert nets.build("trial-c", URL, tmp_path, lambda url, overlay, task_dir: overlay.name) == "trial-c.yaml"
    assert nets.held() == 1


def test_a_trial_that_cannot_be_created_releases_its_subnet(tmp_path: Path) -> None:
    nets = TrialNetworks(pool(tmp_path), tmp_path / "ov")
    nets.prepare("trial-d", URL)

    async def broken() -> None:
        raise OSError("docker failed")

    with pytest.raises(OSError, match="docker"):
        asyncio.run(nets.create("trial-d", broken))
    assert nets.held() == 0 and not list((tmp_path / "ov").iterdir())


STAGED = """schema_version = "1.4"

[verifier]
environment_mode = "separate"

[environment]
network_mode = "allowlist"

[environment.env]
AHL_SUBNET = "${AHL_MAIN_SUBNET}"

[verifier.environment]
network_mode = "no-network"

[verifier.environment.env]
AHL_SUBNET = "${AHL_VERIFIER_SUBNET}"
"""


def staged(tmp_path: Path) -> Path:
    task = tmp_path / "staged" / "0000__t"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "task.toml").write_text(STAGED)
    (task / "tests" / "test.sh").write_text("#!/bin/bash\n")
    (task / "environment" / "docker-compose.yaml").write_text(networks.STAGED_COMPOSE)
    return task


def test_a_separate_verifier_trial_gets_two_subnets_and_its_own_task_copy(tmp_path: Path) -> None:
    import tomllib

    task = staged(tmp_path)
    original = (task / "task.toml").read_text()
    nets = TrialNetworks(pool(tmp_path), tmp_path / "ov")
    url, overlay, trial_dir = nets.prepare_trial("t1", URL, task)
    assert trial_dir is not None and trial_dir != task and trial_dir.name == "0000__t"
    meta = tomllib.loads((trial_dir / "task.toml").read_text())
    assert meta["environment"]["env"]["AHL_SUBNET"] == "10.231.9.0/28"
    assert meta["verifier"]["environment"]["env"]["AHL_SUBNET"] == "10.231.9.16/28"
    # The copy shares the other files, and the staged task.toml is a different file: it is not rewritten.
    assert (task / "task.toml").read_text() == original
    assert (trial_dir / "tests" / "test.sh").stat().st_ino == (task / "tests" / "test.sh").stat().st_ino
    assert (trial_dir / "task.toml").stat().st_ino != (task / "task.toml").stat().st_ino
    document = yaml.safe_load(overlay.read_text())
    assert "networks" not in document  # the subnets come from the staged compose file
    assert document["services"]["main"] == {"stop_grace_period": "1s"}  # the sandbox stops in 1 s, not 10
    # the verifier container reads the copy's compose file: it stops in 1 s too; the staged one is not written
    staged_compose = task / "environment" / "docker-compose.yaml"
    copied = yaml.safe_load((trial_dir / "environment" / "docker-compose.yaml").read_text())
    assert copied["services"]["main"] == {"stop_grace_period": "1s"} and "networks" in copied
    assert staged_compose.read_text() == networks.STAGED_COMPOSE
    assert (trial_dir / "environment" / "docker-compose.yaml").stat().st_ino != staged_compose.stat().st_ino
    assert url.startswith(f"http://{networks.PROXY_HOST}:")
    nets.prepare_trial("t2", URL, task)  # a second trial leases two more
    assert nets.held() == 2
    with pytest.raises(networks.ConfigError):
        nets.prepare_trial("t3", URL, task)  # a /26 holds four /28, all leased
    nets.release("t1")
    assert not trial_dir.exists() and (task / "task.toml").read_text() == original
    nets.prepare_trial("t3", URL, task)  # both of t1's networks are free again


def test_a_plain_task_keeps_one_subnet_and_its_own_directory(tmp_path: Path) -> None:
    task = staged(tmp_path)
    (task / "task.toml").write_text('schema_version = "1.4"\n')
    nets = TrialNetworks(pool(tmp_path), tmp_path / "ov")
    _, overlay, trial_dir = nets.prepare_trial("t", URL, task)
    assert trial_dir == task and "networks" in yaml.safe_load(overlay.read_text())


def test_a_verifier_that_started_and_failed_is_scored_zero_whatever_error_came_first() -> None:
    from types import SimpleNamespace

    from agent_harness_lab.training.openenv_net import NOT_VERIFIED, VERIFIER_ERRORS, zero_failed_verifier

    def result(kind: str | None, *, started: bool = True, verifier: object = None, message: str = "") -> Any:
        info = SimpleNamespace(exception_type=kind, exception_message=message) if kind else None
        timing = SimpleNamespace(started_at="t") if started else None
        return SimpleNamespace(exception_info=info, verifier_result=verifier, verifier=timing)

    made = lambda rewards: rewards  # noqa: E731
    zero = {"reward": 0.0, "verifier_failed": 1.0}  # a verdict, not None: not dropped
    # The verifier's own errors go, and so does the agent's error that Harbor kept as the first exception
    # (the agent timed out, then the verifier hung): the state decides, not the exception.
    for kind in sorted(VERIFIER_ERRORS):
        r = result(kind)
        assert zero_failed_verifier(r, made) and r.exception_info is None and r.verifier_result == zero
    for kind in (
        "AgentTimeoutError",
        "NonZeroAgentExitCodeError",
        "ContextWindowExceededError",
        "ApiError",
        None,
    ):
        r = result(kind)
        assert zero_failed_verifier(r, made) and r.verifier_result == zero
        assert (r.exception_info is None) == (
            kind is None
        )  # an agent's error stays, as for any graded rollout
    # Not scored: the verifier phase never began, the verifier container could not be started, or it graded.
    assert not zero_failed_verifier(result("AgentAuthenticationError", started=False), made)
    assert not zero_failed_verifier(result("EnvironmentStartTimeoutError"), made)
    assert not zero_failed_verifier(result("RuntimeError", message="Docker compose command failed: up"), made)
    graded = result("RewardFileEmptyError", verifier={"reward": 1.0})
    assert not zero_failed_verifier(graded, made) and graded.verifier_result == {"reward": 1.0}
    from agent_harness_lab.evaluation.harbor import _NOT_VERIFIED

    assert NOT_VERIFIED == _NOT_VERIFIED  # the server's copy is the runner's


def test_a_failed_preparation_leaves_no_overlay_and_no_partial_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent_harness_lab.training import openenv_net

    task = staged(tmp_path)
    nets = TrialNetworks(pool(tmp_path), tmp_path / "ov")

    def broken(source: Path, target: Path) -> None:
        target.mkdir(parents=True)
        (target / "half").write_text("x")
        raise OSError("disk full")

    monkeypatch.setattr(openenv_net, "_link_tree", broken)
    with pytest.raises(OSError, match="disk full"):
        nets.prepare_trial("t1", URL, task)
    assert (
        nets.held() == 0
        and not (tmp_path / "ov" / "t1.yaml").exists()
        and not (tmp_path / "ov" / "tasks" / "t1").exists()
    )
    monkeypatch.undo()
    nets.prepare_trial("t2", URL, task)  # and both leases are back: four slots, two taken now
    nets.prepare_trial("t3", URL, task)


def test_the_scan_is_made_once_per_interval() -> None:
    now = [0.0]
    calls: list[int] = []

    def scan() -> list[int]:
        calls.append(1)
        return [len(calls)]

    get = networks.cached(scan, ttl_s=15.0, clock=lambda: now[0])
    assert get() == [1] and get() == [1] and len(calls) == 1
    now[0] = 15.0
    assert get() == [2] and len(calls) == 2


def test_check_passes_needs_the_expected_reward_and_a_healthy_trial() -> None:
    from agent_harness_lab.training.openenv_net import check_passes

    assert check_passes("oracle", {"reward": 1, "forbidden": 0, "suspicious": 0})
    assert check_passes("nop", {"reward": 0, "forbidden": 0, "verifier_failed": 0})
    assert not check_passes("oracle", {"reward": 0})
    assert not check_passes("nop", {"reward": 1})
    # A broken verifier is scored 0: that must not make a nop run pass.
    assert not check_passes("nop", {"reward": 0.0, "verifier_failed": 1.0})
    assert not check_passes("nop", {})  # no verdict at all
    assert not check_passes("nop", {"reward": None})
    assert not check_passes("oracle", {"reward": 1, "forbidden": 1})
    assert not check_passes("nop", {"reward": 0}, exception_type="AgentTimeoutError")
