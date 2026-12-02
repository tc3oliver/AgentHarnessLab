import ipaddress
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from conftest import eval_dict
from pydantic import ValidationError

from agent_harness_lab.core.config import EvalConfig
from agent_harness_lab.errors import ConfigError
from agent_harness_lab.evaluation import harbor, networks
from agent_harness_lab.evaluation.networks import SubnetPool, parse_pool


def net(text: str) -> networks.Network:
    return ipaddress.IPv4Network(text)


def test_slots_are_distinct_leases_until_released(tmp_path: Path) -> None:
    pool = SubnetPool(parse_pool("10.231.0.0/24"), [], tmp_path)
    leases = [pool.acquire() for _ in range(16)]
    assert [str(lease.subnet) for lease in leases[:3]] == [
        "10.231.0.0/28",
        "10.231.0.16/28",
        "10.231.0.32/28",
    ]
    assert len({lease.subnet for lease in leases}) == 16
    with pytest.raises(ConfigError, match="no free /28"):
        pool.acquire()
    leases[5].release()
    assert pool.acquire().subnet == net("10.231.0.80/28")


def test_two_pools_on_one_lock_dir_never_share_a_slot(tmp_path: Path) -> None:
    """Concurrent runs on a host: the second run takes the next slot."""
    first = SubnetPool(parse_pool("10.231.0.0/16"), [], tmp_path).acquire()
    second = SubnetPool(parse_pool("10.231.0.0/16"), [], tmp_path).acquire()
    assert first.subnet != second.subnet


def test_slots_that_overlap_something_that_exists_are_skipped(tmp_path: Path) -> None:
    pool = SubnetPool(parse_pool("10.231.0.0/24"), [net("10.231.0.16/29"), net("10.231.0.200/32")], tmp_path)
    assert pool.usable() == 14
    taken = {pool.acquire().subnet for _ in range(14)}
    assert net("10.231.0.16/28") not in taken and net("10.231.0.192/28") not in taken


def test_the_overlay_carries_a_subnet_and_nothing_else() -> None:
    document = yaml.safe_load(networks.overlay(net("10.231.4.16/28")))
    assert document == {"networks": {"default": {"ipam": {"config": [{"subnet": "10.231.4.16/28"}]}}}}


@pytest.mark.parametrize("pool", ["10.231.0.0/29", "10.231.0.1/24", "fd00::/64", "nonsense"])
def test_bad_pools_are_rejected(pool: str) -> None:
    with pytest.raises(ValueError, match="trial_subnets"):
        parse_pool(pool)


def runner(**over: Any) -> dict[str, Any]:
    return {
        "model": {"id": "none"},
        "inference": {"backend": "none"},
        "harnesses": [{"name": "oracle", "version": "1.0.0"}],
        "runner": {"type": "harbor", "version": "0.27.0", **over},
    }


def test_config_checks_the_pool(tmp_path: Path) -> None:
    default = EvalConfig.model_validate(eval_dict(tmp_path, tmp_path, **runner()))
    assert default.runner.trial_subnets == "10.231.0.0/16"  # type: ignore[union-attr]
    assert networks.PREFIX == 28
    for bad, message in (
        ({"trial_subnets": "10.231.0.0/30"}, "at least a /28"),
        ({"trial_subnets": "10.231.0.0/24", "n_concurrent": 17}, "holds 16"),
    ):
        with pytest.raises(ValidationError, match=message):
            EvalConfig.model_validate(eval_dict(tmp_path, tmp_path, **runner(**bad)))
    own = EvalConfig.model_validate(eval_dict(tmp_path, tmp_path, **runner(trial_subnets=None)))
    assert own.runner.trial_subnets is None  # type: ignore[union-attr]


def test_the_pool_is_checked_against_the_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = EvalConfig.model_validate(
        eval_dict(tmp_path, tmp_path, **runner(trial_subnets="10.231.0.0/24", n_concurrent=4))
    )
    monkeypatch.setattr(networks, "taken", lambda: [net("10.231.0.0/25")])
    assert harbor._subnet_pool(config) is not None  # 8 of 16 slots are free
    monkeypatch.setattr(networks, "taken", lambda: [net("10.231.0.0/23")])
    with pytest.raises(ConfigError, match="n_concurrent is 4"):
        harbor._subnet_pool(config)
    old = EvalConfig.model_validate(
        eval_dict(tmp_path, tmp_path, **runner(version="0.25.0", sandbox_network="open", trial_subnets=None))
    )
    assert harbor._subnet_pool(old) is None


def test_job_config_carries_the_overlay(tmp_path: Path) -> None:
    config = EvalConfig.model_validate(eval_dict(tmp_path, tmp_path, **runner()))
    body = harbor.job_config(config, {}, [], "n", tmp_path, tmp_path / "o.yaml")
    assert body["environment"]["extra_docker_compose"] == [str(tmp_path / "o.yaml")]
    assert "extra_docker_compose" not in harbor.job_config(config, {}, [], "n", tmp_path)["environment"]
    json.dumps(body)
