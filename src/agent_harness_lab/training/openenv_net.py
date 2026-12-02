"""The network of each OpenEnv rollout: its own subnet and a forwarder to the capture proxy, nothing else.

OpenEnv builds its own Harbor trial config, so the evaluation runner's protection (docs/EVALUATION_GUIDE.md,
"Sandbox network") has to be applied there too. For each rollout this writes the same compose overlay the
runner writes: an address range from `runner.trial_subnets` for the trial's default network, and a one-port
forwarder (`ahl-inference-fwd`) to the capture proxy on the Docker gateway. The task allows that name only
(staged with `--host ahl-inference-fwd`, the default), and the agent's URL is rewritten to it, so the sandbox
reaches the proxy's one port and no other port of the host.

A rollout's subnet is leased from `prepare` until `release`; `scripts/rl/serve_openenv.py` calls them around
OpenEnv's `build_trial_config` and `_run_trial`.
"""

from __future__ import annotations

import ipaddress
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TypeVar
from urllib.parse import urlsplit

from agent_harness_lab.evaluation import networks

T = TypeVar("T")


class TrialNetworks:
    def __init__(
        self,
        pool: networks.SubnetPool | None,
        overlay_dir: Path,
        *,
        max_age_s: float = 3 * 3600,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """`max_age_s`: a lease whose rollout never reported back (no trial was created) is taken back."""
        self._pool, self._dir, self._max_age, self._clock = pool, overlay_dir, max_age_s, clock
        self._held: dict[str, tuple[networks.Lease | None, Path, float]] = {}
        overlay_dir.mkdir(parents=True, exist_ok=True)

    def prepare(self, trial_name: str, intercept_url: str) -> tuple[str, Path]:
        """The URL the sandbox's agent must use and the overlay file of this trial."""
        parts = urlsplit(intercept_url)
        try:
            host = ipaddress.IPv4Address(parts.hostname or "")
        except ValueError:
            raise ValueError(f"the capture proxy must be an IPv4 address, not {parts.hostname!r}") from None
        if parts.scheme != "http":
            raise ValueError("the forwarder serves http only: a certificate cannot name it")
        port = parts.port or 80
        self.sweep()
        self.release(trial_name)  # an earlier attempt of the same rollout
        lease = self._pool.acquire() if self._pool is not None else None
        path = self._dir / f"{trial_name}.yaml"
        networks.write_overlay(path, networks.overlay(lease.subnet if lease else None, (host, port)))
        self._held[trial_name] = (lease, path, self._clock())
        return parts._replace(netloc=f"{networks.PROXY_HOST}:{port}").geturl(), path

    def build(self, trial_name: str, intercept_url: str, make: Callable[[str, Path], T]) -> T:
        """`make(url, overlay)` with the lease held; if it raises, the lease and the overlay go at once."""
        url, overlay = self.prepare(trial_name, intercept_url)
        try:
            return make(url, overlay)
        except BaseException:
            self.release(trial_name)
            raise

    async def create(self, trial_name: str, create: Callable[[], Awaitable[T]]) -> T:
        """The same for `Trial.create`: a trial never created is never run, so nothing else releases it."""
        try:
            return await create()
        except BaseException:
            self.release(trial_name)
            raise

    def release(self, trial_name: str) -> None:
        lease, path, _ = self._held.pop(trial_name, (None, None, 0.0))
        if lease is not None:
            lease.release()
        if path is not None:
            path.unlink(missing_ok=True)

    def sweep(self) -> None:
        now = self._clock()
        for name in [n for n, (_, _, since) in self._held.items() if now - since > self._max_age]:
            self.release(name)

    def held(self) -> int:
        return len(self._held)
