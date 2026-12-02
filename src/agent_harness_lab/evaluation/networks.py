"""Subnets for the networks of concurrent trials, taken from one dedicated range.

Harbor gives every trial its own compose network. Docker takes its address from the default pools, which a
shared host can run out of ("all predefined address pools have been fully subnetted"). Each running
trial instead gets a fixed /28 of `runner.trial_subnets`, given to its default network by a compose overlay
that this module writes and that carries nothing else. The Docker daemon is not configured.

A subnet is leased with a file lock for as long as a trial uses it, so concurrent runs on the same host never
share one. Slots that overlap a network or a route that already exists are skipped.
"""

from __future__ import annotations

import fcntl
import ipaddress
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from agent_harness_lab.errors import ConfigError

PREFIX = 28
"""16 addresses: the gateway, the egress sidecar and room to spare (the main container shares the sidecar)."""
type Network = ipaddress.IPv4Network
_LOCKS = Path(tempfile.gettempdir()) / "agentlab-subnet-locks"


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


def _run(command: list[str]) -> str:
    try:
        done = subprocess.run(  # noqa: S603
            command, capture_output=True, text=True, timeout=60, check=True, stdin=subprocess.DEVNULL
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ConfigError(f"cannot run {command[0]!r}: {type(exc).__name__}") from exc
    return str(done.stdout)


def taken() -> list[Network]:
    """Subnets of every Docker network and every route on this host."""
    found: list[Network] = []
    ids = _run(["docker", "network", "ls", "--quiet", "--no-trunc"]).split()
    if ids:
        for net in json.loads(_run(["docker", "network", "inspect", *ids])):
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


@dataclass
class Lease:
    index: int
    subnet: Network
    _file: IO[bytes]

    def release(self) -> None:
        self._file.close()  # closing drops the lock


class SubnetPool:
    def __init__(self, pool: Network, busy: list[Network], lock_dir: Path | None = None) -> None:
        self.pool = pool
        self._busy = busy
        self._dir = lock_dir or _LOCKS
        self._dir.mkdir(mode=0o1777, parents=True, exist_ok=True)

    def _slots(self) -> list[Network]:
        return list(self.pool.subnets(new_prefix=PREFIX))

    def usable(self) -> int:
        return sum(not any(s.overlaps(b) for b in self._busy) for s in self._slots())

    def acquire(self) -> Lease:
        for index, subnet in enumerate(self._slots()):
            if any(subnet.overlaps(b) for b in self._busy):
                continue
            name = f"{self.pool.network_address}-{self.pool.prefixlen}-{index}"
            fd = os.open(self._dir / name, os.O_RDONLY | os.O_CREAT, 0o666)
            file = os.fdopen(fd, "rb")
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                file.close()
                continue
            return Lease(index, subnet, file)
        raise ConfigError(
            f"no free /{PREFIX} left in {self.pool}: another run holds them, or the range is in use"
        )


def overlay(subnet: Network) -> str:
    """The only thing a trial gets from us: an address range for its default network."""
    return f"networks:\n  default:\n    ipam:\n      config:\n        - subnet: {subnet}\n"
