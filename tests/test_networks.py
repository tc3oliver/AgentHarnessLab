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
    pool = SubnetPool(parse_pool("10.231.0.0/24"), [], tmp_path, scan=lambda: [])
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
    first = SubnetPool(parse_pool("10.231.0.0/16"), [], tmp_path, scan=lambda: []).acquire()
    second = SubnetPool(parse_pool("10.231.0.0/16"), [], tmp_path, scan=lambda: []).acquire()
    assert first.subnet != second.subnet


def test_slots_that_overlap_something_that_exists_are_skipped(tmp_path: Path) -> None:
    busy = [net("10.231.0.16/29"), net("10.231.0.200/32")]
    pool = SubnetPool(parse_pool("10.231.0.0/24"), busy, tmp_path, scan=lambda: busy)
    assert pool.usable() == 14
    taken = {pool.acquire().subnet for _ in range(14)}
    assert net("10.231.0.16/28") not in taken and net("10.231.0.192/28") not in taken


def test_the_overlay_carries_a_subnet_and_the_stop_of_main_and_nothing_else() -> None:
    document = yaml.safe_load(networks.overlay(net("10.231.4.16/28")))
    assert document == {
        "services": {"main": {"stop_grace_period": "1s"}},
        "networks": {"default": {"ipam": {"config": [{"subnet": "10.231.4.16/28"}]}}},
    }
    assert networks.overlay(None, None) == ""  # no network policy: still no overlay file


def test_main_stops_after_one_second_not_ten() -> None:
    # `sh -c "sleep infinity"` is PID 1 and ignores SIGTERM: Docker waited its default 10 s per container
    upstream = (ipaddress.IPv4Address("172.17.0.1"), 8100)
    for text in (networks.overlay(net("10.231.4.16/28")), networks.overlay(None, upstream)):
        assert yaml.safe_load(text)["services"]["main"] == {"stop_grace_period": "1s"}
    assert networks.STOP_GRACE == "1s"


def test_with_main_stop_adds_the_stanza_to_a_staged_compose_file_once() -> None:
    document = yaml.safe_load(networks.with_main_stop(networks.STAGED_COMPOSE))
    assert document["services"] == {"main": {"stop_grace_period": "1s"}}
    assert (
        document["networks"] == yaml.safe_load(networks.STAGED_COMPOSE)["networks"]
    )  # the subnet is untouched
    once = networks.with_main_stop(networks.STAGED_COMPOSE)
    assert networks.with_main_stop(once) == once  # a file that has `services:` is left as it is
    own = "services:\n  main:\n    stop_grace_period: 30s\n"
    assert networks.with_main_stop(own) == own


def test_the_forwarder_is_a_fixed_unprivileged_tcp_forward_on_the_trial_network() -> None:
    upstream = (ipaddress.IPv4Address("172.17.0.1"), 8100)
    document = yaml.safe_load(networks.overlay(net("10.231.4.16/28"), upstream))
    assert document["networks"] == {"default": {"ipam": {"config": [{"subnet": "10.231.4.16/28"}]}}}
    assert list(document["services"]) == ["main", networks.PROXY_HOST]
    assert document["services"]["main"] == {"stop_grace_period": "1s"}
    service = document["services"][networks.PROXY_HOST]
    assert service == {
        "image": "${EGRESS_CONTROL_SIDECAR_IMAGE_NAME}",
        "entrypoint": ["/bin/gost"],
        "command": ["-L", "tcp://:8100/172.17.0.1:8100"],
        "restart": "unless-stopped",
        "networks": ["default"],  # explicit, so Harbor keeps it out of the sidecar's namespace
        "cap_drop": ["ALL"],
        "read_only": True,
        "security_opt": ["no-new-privileges:true"],
        "mem_limit": "128m",
        "pids_limit": 64,
    }
    assert "networks" not in yaml.safe_load(networks.overlay(None, upstream))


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


def test_slots_rotate_and_are_checked_again_when_leased(tmp_path: Path) -> None:
    busy: list[networks.Network] = []
    pool = SubnetPool(parse_pool("10.231.0.0/26"), [], tmp_path, scan=lambda: busy)
    first = pool.acquire()
    first.release()
    assert pool.acquire().subnet == net("10.231.0.16/28")  # not the lowest free one again
    busy.append(net("10.231.0.32/28"))  # something appeared on the next slot since the run began
    assert pool.acquire().subnet == net("10.231.0.48/28")


def test_a_discarded_slot_is_not_leased_again(tmp_path: Path) -> None:
    pool = SubnetPool(parse_pool("10.231.0.0/26"), [], tmp_path, scan=lambda: [])
    bad = pool.acquire()
    pool.discard(bad)
    assert pool.usable() == 3
    seen = {pool.acquire().subnet for _ in range(3)}
    assert bad.subnet not in seen and len(seen) == 3


def test_pools_that_overlap_share_their_locks(tmp_path: Path) -> None:
    wide = SubnetPool(parse_pool("10.231.0.0/16"), [], tmp_path, scan=lambda: [])
    narrow = SubnetPool(parse_pool("10.231.0.0/24"), [], tmp_path, scan=lambda: [])
    held = wide.acquire()
    assert held.subnet == net("10.231.0.0/28") and narrow.acquire().subnet == net("10.231.0.16/28")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["10.231.0.0_28.lock", "10.231.0.16_28.lock"]


def test_the_lock_directory_does_not_depend_on_tmpdir(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    code = "from agent_harness_lab.evaluation import networks; print(networks._LOCKS)"
    env = {**os.environ, "TMPDIR": str(tmp_path / "elsewhere")}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)  # noqa: S603
    assert out.stdout.strip() == "/tmp/agentlab-subnet-locks"  # noqa: S108


def test_an_unusable_lock_directory_is_a_clear_error(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(ConfigError, match="subnet lock directory"):
        SubnetPool(parse_pool("10.231.0.0/24"), [], blocker / "locks", scan=lambda: [])


def test_a_failed_rescan_keeps_the_previous_snapshot(tmp_path: Path) -> None:
    def broken() -> list[ipaddress.IPv4Network]:
        raise ConfigError("docker busy")

    busy = [ipaddress.IPv4Network("10.231.8.0/28")]
    pool = SubnetPool(parse_pool("10.231.8.0/27"), busy, tmp_path, scan=broken)
    assert pool.acquire().subnet == ipaddress.IPv4Network("10.231.8.16/28")


def test_a_shared_overlay_is_replaced_whole_and_leaves_no_temp_file(tmp_path: Path) -> None:
    target = tmp_path / "no-subnet.yaml"
    for text in ("a: 1\n", "b: 2\n"):
        networks.write_overlay(target, text)
        assert target.read_text() == text
    assert [p.name for p in tmp_path.iterdir()] == ["no-subnet.yaml"]


def specs(*separate: bool) -> list[Any]:
    from types import SimpleNamespace

    return [SimpleNamespace(task=SimpleNamespace(sep=s)) for s in separate]


def test_only_a_separate_verifier_needs_a_second_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent_harness_lab.evaluation import images

    monkeypatch.setattr(images, "separate_verifier", lambda task: task.sep)
    config = EvalConfig.model_validate(
        eval_dict(tmp_path, tmp_path, **runner(trial_subnets="10.231.0.0/24", n_concurrent=4))
    )
    plain, sep = specs(False, True)
    assert harbor._leases_needed(config, plain) == 1 and harbor._leases_needed(config, sep) == 2
    # Worst case in flight: the 4 trials with the most networks. Three separate ones and one plain: 7 /28s.
    plan = specs(True, True, True, False, False, False)
    monkeypatch.setattr(networks, "taken", lambda: [net("10.231.0.112/28"), net("10.231.0.128/25")])  # 7 free
    assert harbor._subnet_pool(config, plan) is not None
    monkeypatch.setattr(networks, "taken", lambda: [net("10.231.0.96/27"), net("10.231.0.128/25")])  # 6 free
    with pytest.raises(ConfigError, match="7 are needed at once"):
        harbor._subnet_pool(config, plan)
    # Devbench-style tasks (none separate) keep one network per concurrent trial.
    assert harbor._subnet_pool(config, specs(False, False, False, False, False)) is not None


@pytest.mark.parametrize("failure", ["overlay", "popen"])
def test_leases_are_released_when_a_job_cannot_be_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from types import SimpleNamespace

    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text('[verifier]\nenvironment_mode = "separate"\n')
    spec = SimpleNamespace(
        task=SimpleNamespace(path=task_dir, task_id="t"),
        harness=SimpleNamespace(name="oracle"),
        dataset="d",
        attempt=1,
    )
    config = EvalConfig.model_validate(
        eval_dict(tmp_path, tmp_path, **runner(trial_subnets="10.231.0.0/27", n_concurrent=1))
    )
    pool = SubnetPool(parse_pool("10.231.0.0/27"), [], tmp_path / "locks", scan=lambda: [])
    if failure == "overlay":
        monkeypatch.setattr(
            networks, "write_overlay", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full"))
        )
        monkeypatch.setattr(harbor, "_proxy_upstream", lambda c: (ipaddress.IPv4Address("172.17.0.1"), 8100))
    else:
        monkeypatch.setattr(
            harbor.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(OSError("no fork"))
        )
    (tmp_path / "jobs").mkdir()
    with pytest.raises(OSError, match=r"disk full|no fork"):
        harbor.HarborRunner._start(config, {}, spec, tmp_path / "jobs", None, pool)  # type: ignore[arg-type]
    # Both of its two slots (a /27 holds two /28) are free again.
    assert {str(pool.acquire().subnet) for _ in range(2)} == {"10.231.0.0/28", "10.231.0.16/28"}


def test_leases_stay_with_a_job_whose_process_is_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text('[verifier]\nenvironment_mode = "separate"\n')
    spec = SimpleNamespace(
        task=SimpleNamespace(path=task_dir, task_id="t"),
        harness=SimpleNamespace(name="oracle"),
        dataset="d",
        attempt=1,
    )
    config = EvalConfig.model_validate(
        eval_dict(tmp_path, tmp_path, **runner(trial_subnets="10.231.0.0/27", n_concurrent=1))
    )
    pool = SubnetPool(parse_pool("10.231.0.0/27"), [], tmp_path / "locks", scan=lambda: [])
    started = SimpleNamespace(pid=1)
    monkeypatch.setattr(harbor.subprocess, "Popen", lambda *a, **k: started)
    (tmp_path / "jobs").mkdir()
    job = harbor.HarborRunner._start(config, {}, spec, tmp_path / "jobs", None, pool)  # type: ignore[arg-type]
    assert job.process is started and len(job.leases) == 2
    with pytest.raises(ConfigError, match="no free /28"):
        pool.acquire()  # both slots belong to the job until its process is gone
