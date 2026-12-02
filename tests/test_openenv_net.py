import asyncio
import ipaddress
from pathlib import Path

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

    def broken(url: str, overlay: Path) -> None:
        raise RuntimeError("bad config")

    with pytest.raises(RuntimeError):
        nets.build("trial-b", URL, broken)
    assert nets.held() == 0 and not list((tmp_path / "ov").iterdir())
    assert nets.build("trial-c", URL, lambda url, overlay: overlay.name) == "trial-c.yaml"
    assert nets.held() == 1


def test_a_trial_that_cannot_be_created_releases_its_subnet(tmp_path: Path) -> None:
    nets = TrialNetworks(pool(tmp_path), tmp_path / "ov")
    nets.prepare("trial-d", URL)

    async def broken() -> None:
        raise OSError("docker failed")

    with pytest.raises(OSError, match="docker"):
        asyncio.run(nets.create("trial-d", broken))
    assert nets.held() == 0 and not list((tmp_path / "ov").iterdir())
