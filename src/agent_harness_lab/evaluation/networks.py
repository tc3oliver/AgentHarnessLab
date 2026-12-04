"""Subnets for the networks of concurrent trials, taken from one dedicated range.

Harbor gives every trial its own compose network. Docker takes its address from the default pools, which a
busy host can run out of ("all predefined address pools have been fully subnetted"). Each running
trial instead gets a fixed /28 of `runner.trial_subnets`, given to its default network by a compose overlay
that this module writes and that carries nothing else. The Docker daemon is not configured.

A subnet is leased with a file lock for as long as a trial uses it. The lock is named after the subnet
and lives in a fixed directory, so runs on one host never share a subnet, whatever their pools.
Slots that overlap a network or a route that already exists are skipped, and are checked again
when they are leased.
"""

from __future__ import annotations

import fcntl
import ipaddress
import json
import os
import subprocess
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from agent_harness_lab.errors import ConfigError

PREFIX = 28
"""16 addresses: the gateway, the egress sidecar and room to spare (the main container shares the sidecar)."""
type Network = ipaddress.IPv4Network
_LOCKS = Path("/tmp/agentlab-subnet-locks")  # noqa: S108 - not $TMPDIR: every session and run on the host must agree


def parse_pool(text: str) -> Network:
    try:
        pool = ipaddress.IPv4Network(text, strict=True)
    except ValueError as exc:
        raise ValueError(f"trial_subnets must be an IPv4 network such as 10.231.0.0/16: {exc}") from exc
    if pool.prefixlen > PREFIX:
        raise ValueError(f"trial_subnets must be at least a /{PREFIX}")
    return pool


def capacity(pool: Network) -> int:
    return int(2 ** (PREFIX - pool.prefixlen))


def _run(command: list[str], *, check: bool = True) -> str:
    try:
        done = subprocess.run(  # noqa: S603
            command, capture_output=True, text=True, timeout=60, check=check, stdin=subprocess.DEVNULL
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ConfigError(f"cannot run {command[0]!r}: {type(exc).__name__}") from exc
    return str(done.stdout)


def taken() -> list[Network]:
    """Subnets of every Docker network and every route on this host."""
    found: list[Network] = []
    ids = _run(["docker", "network", "ls", "--quiet", "--no-trunc"]).split()
    if ids:
        # A network removed between `ls` and `inspect` makes inspect exit 1 while it still prints the others.
        out = _run(["docker", "network", "inspect", *ids], check=False)
        try:
            nets = json.loads(out) if out.strip() else []
        except ValueError as exc:
            raise ConfigError("cannot read `docker network inspect` output") from exc
        for net in nets:
            for config in (net.get("IPAM") or {}).get("Config") or []:
                if config.get("Subnet") and ":" not in config["Subnet"]:
                    found.append(ipaddress.IPv4Network(config["Subnet"], strict=False))
    try:
        routes = json.loads(_run(["ip", "-j", "-4", "route"]))
    except (ConfigError, ValueError):
        routes = []  # no iproute2: Docker's own networks are still checked
    for route in routes:
        dst = route.get("dst", "")
        if dst and dst != "default":
            found.append(ipaddress.IPv4Network(dst, strict=False))
    return found


def cached[T](
    scan: Callable[[], T], ttl_s: float = 15.0, clock: Callable[[], float] = time.monotonic
) -> Callable[[], T]:
    """`scan` at most once per `ttl_s`: a long-running server leases a subnet per rollout, and each scan runs
    `docker network inspect` and `ip route` while the one event loop waits. The lock files still keep our own
    leases apart; a foreign network that appeared within `ttl_s` is found by Docker when it creates ours."""
    state: list[Any] = []

    def get() -> T:
        now = clock()
        if not state or now - state[0] >= ttl_s:
            state[:] = [now, scan()]
        return state[1]  # type: ignore[no-any-return]

    return get


@dataclass
class Lease:
    index: int
    subnet: Network
    _file: IO[bytes]

    def release(self) -> None:
        self._file.close()  # closing drops the lock


class SubnetPool:
    """Hands out the /28s of a pool, one lease each, taking them in turn.

    In turn, so that a slot with something wrong with it (a network left behind, a foreign one) is not
    the first one every next trial gets; and a slot is checked against the host again when it is leased.
    """

    def __init__(
        self,
        pool: Network,
        busy: list[Network],
        lock_dir: Path | None = None,
        scan: Callable[[], list[Network]] | None = None,
    ) -> None:
        self.pool = pool
        self._busy = busy
        self._scan = scan or taken
        self._dir = lock_dir or _LOCKS
        self._slots = list(pool.subnets(new_prefix=PREFIX))
        self._next = 0
        self._bad: set[int] = set()
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            with suppress(PermissionError):  # somebody else made it: it must already be open to all
                self._dir.chmod(0o1777)
        except OSError as exc:
            raise ConfigError(f"cannot use the subnet lock directory {self._dir}: {exc.strerror}") from exc

    def usable(self) -> int:
        return sum(
            i not in self._bad and not any(s.overlaps(b) for b in self._busy)
            for i, s in enumerate(self._slots)
        )

    def acquire(self) -> Lease:
        # A failed re-scan (docker busy or slow) keeps the previous snapshot instead of ending the run.
        with suppress(ConfigError):
            self._busy = self._scan()
        for step in range(len(self._slots)):
            index = (self._next + step) % len(self._slots)
            subnet = self._slots[index]
            if index in self._bad or any(subnet.overlaps(b) for b in self._busy):
                continue
            # Named by the subnet, so pools that overlap share their locks.
            path = self._dir / f"{subnet.network_address}_{subnet.prefixlen}.lock"
            try:
                file = os.fdopen(os.open(path, os.O_RDONLY | os.O_CREAT, 0o666), "rb")
            except OSError as exc:
                raise ConfigError(f"cannot open the subnet lock {path}: {exc.strerror}") from exc
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                file.close()
                continue
            self._next = index + 1
            return Lease(index, subnet, file)
        raise ConfigError(
            f"no free /{PREFIX} left in {self.pool}: another run holds them, or the range is in use"
        )

    def discard(self, lease: Lease) -> None:
        """The trial could not start on this subnet: do not use it again in this run."""
        self._bad.add(lease.index)
        lease.release()


MAIN_SUBNET_VAR = "AHL_MAIN_SUBNET"
VERIFIER_SUBNET_VAR = "AHL_VERIFIER_SUBNET"
STAGED_COMPOSE = "networks:\n  default:\n    ipam:\n      config:\n        - subnet: ${AHL_SUBNET:?}\n"
"""Added to the staged copy of a task with a separate verifier, which Harbor builds without the job's overlay.
Both of its environments read it; each gets its own `AHL_SUBNET` from its `env` table (`stage_task`)."""

PROXY_HOST = "ahl-inference-fwd"
"""Name of the forwarder in a trial's network; the only host an `inference_only` sandbox may reach."""


STOP_GRACE = "1s"
"""How long Docker waits after SIGTERM before it kills a sandbox's `main` container. Harbor starts it as
`sh -c "sleep infinity"`: `sh` is PID 1 and ignores SIGTERM, so with Docker's default of 10 s every sandbox
(and every separate verifier container) took 10 s to stop, 20 s per rollout, on the critical path of a trial.
Nothing in the container needs a graceful stop: the trial's results are read before it is stopped, and the
container is removed with it. This changes when a container stops and nothing else."""

MAIN_STOP_SERVICE = f"  main:\n    stop_grace_period: {STOP_GRACE}\n"
"""The compose stanza that sets it, indented as a child of `services:`."""


def overlay(subnet: Network | None, upstream: tuple[ipaddress.IPv4Address, int] | None = None) -> str:
    """The only things a trial gets from us: an address range for its default network and, when the
    model endpoint is an address on the host, a forwarder for that one port. A trial that gets either also
    gets the shorter stop of its `main` container (`STOP_GRACE`); with neither the overlay stays empty.

    The sandbox's allowlist names the forwarder, not the host: the sidecar filters by address, so
    allowing the host would open every port on it. The forwarder is the sidecar's own image (already
    on the host, nothing is pulled) running gost as a plain TCP forward to a fixed address and port. It
    has no capabilities, a read-only filesystem and no way to gain any. It sits on the trial network
    outside the sidecar's namespace (`networks` is explicit, so Harbor does not move it there) and
    nothing in the sandbox can change what it forwards.
    """
    if subnet is None and upstream is None:
        return ""
    text = "services:\n" + MAIN_STOP_SERVICE
    if upstream is not None:
        host, port = upstream
        text += (
            f"  {PROXY_HOST}:\n"
            "    image: ${EGRESS_CONTROL_SIDECAR_IMAGE_NAME}\n"
            '    entrypoint: ["/bin/gost"]\n'
            f'    command: ["-L", "tcp://:{int(port)}/{host}:{int(port)}"]\n'
            "    networks: [default]\n"
            "    restart: unless-stopped\n"
            "    cap_drop: [ALL]\n"
            "    read_only: true\n"
            '    security_opt: ["no-new-privileges:true"]\n'
            "    mem_limit: 128m\n"
            "    pids_limit: 64\n"
        )
    if subnet is not None:
        text += f"networks:\n  default:\n    ipam:\n      config:\n        - subnet: {subnet}\n"
    return text


def with_main_stop(compose: str) -> str:
    """A staged task's compose file with the shorter stop of `main` added (`STOP_GRACE`), for the copy a
    separate verifier container reads: Harbor builds that container from the task's own compose file, not
    from the job's overlay. A file that already has a top-level `services:` is returned unchanged."""
    if any(line.startswith("services:") for line in compose.splitlines()):
        return compose
    return compose.rstrip("\n") + "\nservices:\n" + MAIN_STOP_SERVICE


def write_overlay(path: Path, text: str) -> None:
    """Trials without a subnet share one file: Harbor must never read it half written."""
    temp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def needs_verifier_net(task_dir: Path) -> bool:
    """Whether a staged task takes its verifier's network from `AHL_VERIFIER_SUBNET` (`images.stage_task`)."""
    import tomllib

    try:
        meta = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    env = meta.get("verifier", {}).get("environment", {}).get("env", {})
    return isinstance(env, dict) and env.get("AHL_SUBNET") == f"${{{VERIFIER_SUBNET_VAR}}}"


def bind_subnets(task_toml: str, main: Network, verifier: Network) -> str:
    """The staged task.toml with the two placeholders replaced by this trial's subnets."""
    out = task_toml.replace(f"${{{MAIN_SUBNET_VAR}}}", str(main)).replace(
        f"${{{VERIFIER_SUBNET_VAR}}}", str(verifier)
    )
    if "${AHL_" in out:
        raise ConfigError("the staged task.toml has a subnet placeholder that was not expected")
    return out
