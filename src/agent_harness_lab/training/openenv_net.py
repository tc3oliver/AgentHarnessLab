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
import logging
import os
import shutil
import time
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlsplit

from agent_harness_lab.evaluation import networks

T = TypeVar("T")


NOT_VERIFIED = (
    "AgentAuthenticationError",
    "AgentVersionTooOldError",
    "ApiProviderResourceNotFoundError",
    "ModelNotFoundError",
)
"""Errors after which Harbor 0.27.0 skips the verifier; the evaluation runner overrides the same four
(`evaluation.harbor._NOT_VERIFIED`)."""

VERIFIER_ERRORS = frozenset(
    {
        "RewardFileNotFoundError",
        "RewardFileEmptyError",
        "VerifierOutputParseError",
        "VerifierTimeoutError",
        "DownloadVerifierDirError",
        "AddTestsDirError",
    }
)
"""What Harbor raises in the verifier phase; such an exception is removed once the rollout is scored 0."""

NEVER_RAN = ("EnvironmentStartTimeoutError",)
START_FAILED = "Docker compose command failed"
"""A verifier container that could not be started is infrastructure, not the policy's."""


def zero_failed_verifier(result: Any, verifier_result: Callable[..., Any]) -> bool:
    """A verifier that started and failed is a reward of 0 with `verifier_failed` 1; it is not dropped.

    Decided by state, not by the exception: Harbor keeps only the first exception of a trial and still grades
    after agent errors (timeout, non-zero exit, context window, API error), so a trial whose agent timed out
    and whose verifier then crashed or hung shows the agent's error. The verifier phase has begun when
    `result.verifier` has a start time (Harbor sets it before the verifier container is started), and no
    `verifier_result` then means the verifier produced none, whatever the reason: a missing or empty reward
    file, a timeout, a failed download of its output, a failed upload of the artifacts (which the agent
    controls). Only a verifier container that could not be started (`NEVER_RAN`, `START_FAILED`) stays
    unscored. Dropping the rest would let a policy avoid the penalty by producing what crashes the verifier;
    the 5% stop of `RewardLedger` guards against infrastructure being read as the policy's doing.
    `verifier_result` is Harbor's `VerifierResult`.
    """
    if getattr(result, "verifier_result", None) is not None:
        return False
    if getattr(getattr(result, "verifier", None), "started_at", None) is None:
        return False
    info = getattr(result, "exception_info", None)
    kind = getattr(info, "exception_type", None)
    if kind in NEVER_RAN or str(getattr(info, "exception_message", "") or "").startswith(START_FAILED):
        return False
    result.verifier_result = verifier_result(rewards={"reward": 0.0, "verifier_failed": 1.0})
    if kind in VERIFIER_ERRORS:
        result.exception_info = None  # an agent's own error stays, as for any graded rollout
    return True


_copied_warning: list[bool] = []


def _link_tree(source: Path, target: Path) -> None:
    """A copy that shares the files (hard links, else copies). Never edit one of its files in place."""

    def link(src: str, dst: str) -> None:
        try:
            os.link(src, dst)
        except OSError:
            if not _copied_warning:
                _copied_warning.append(True)
                logging.getLogger(__name__).warning(
                    "cannot hard-link %s into %s (another file system?): every rollout copies its task",
                    src,
                    dst,
                )
            shutil.copy2(src, dst)

    shutil.copytree(source, target, symlinks=True, copy_function=link)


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
        self._held: dict[str, tuple[list[networks.Lease], Path, Path | None, float]] = {}
        overlay_dir.mkdir(parents=True, exist_ok=True)

    def prepare(self, trial_name: str, intercept_url: str) -> tuple[str, Path]:
        """The URL the sandbox's agent must use and the overlay file of this trial."""
        url, overlay, _ = self.prepare_trial(trial_name, intercept_url, None)
        return url, overlay

    def prepare_trial(
        self, trial_name: str, intercept_url: str, task_dir: Path | None
    ) -> tuple[str, Path, Path | None]:
        """Also the task directory this trial must run: for a task whose verifier is a separate container
        (`networks.needs_verifier_net`) a copy that shares the staged files, with its own task.toml naming the
        two /28s leased for the trial. The shared Harbor process has one environment, so the subnets cannot
        come from variables as they do in the evaluation runner."""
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
        separate = task_dir is not None and self._pool is not None and networks.needs_verifier_net(task_dir)
        leases: list[networks.Lease] = []
        try:
            for _ in range(2 if separate else 1 if self._pool is not None else 0):
                leases.append(self._pool.acquire())  # type: ignore[union-attr]
            path = self._dir / f"{trial_name}.yaml"
            networks.write_overlay(
                path, networks.overlay(leases[0].subnet if leases and not separate else None, (host, port))
            )
            copy: Path | None = None
            if separate:
                assert task_dir is not None  # noqa: S101
                copy = self._dir / "tasks" / trial_name / task_dir.name
                shutil.rmtree(copy.parent, ignore_errors=True)
                _link_tree(task_dir, copy)
                text = (task_dir / "task.toml").read_text(encoding="utf-8")
                (copy / "task.toml").unlink()  # the link: writing through it would change the staged original
                compose = copy / "environment" / "docker-compose.yaml"
                if (
                    compose.is_file()
                ):  # the verifier container's own compose file: it stops as quickly as the sandbox
                    text_compose = compose.read_text(encoding="utf-8")
                    compose.unlink()  # a link, as task.toml
                    compose.write_text(networks.with_main_stop(text_compose), encoding="utf-8")
                (copy / "task.toml").write_text(
                    networks.bind_subnets(text, leases[0].subnet, leases[1].subnet), encoding="utf-8"
                )
        except BaseException:
            for lease in leases:
                lease.release()
            (self._dir / f"{trial_name}.yaml").unlink(missing_ok=True)
            shutil.rmtree(self._dir / "tasks" / trial_name, ignore_errors=True)
            raise
        self._held[trial_name] = (leases, path, copy, self._clock())
        url = parts._replace(netloc=f"{networks.PROXY_HOST}:{port}").geturl()
        return url, path, copy if copy is not None else task_dir

    def build(
        self, trial_name: str, intercept_url: str, task_dir: Path, make: Callable[[str, Path, Path], T]
    ) -> T:
        """`make(url, overlay, task_dir)` with the leases held; if it raises, they and the files go."""
        url, overlay, trial_dir = self.prepare_trial(trial_name, intercept_url, task_dir)
        try:
            return make(url, overlay, trial_dir or task_dir)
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
        leases, path, copy, _ = self._held.pop(trial_name, ([], None, None, 0.0))
        for lease in leases:
            lease.release()
        if path is not None:
            path.unlink(missing_ok=True)
        if copy is not None:
            shutil.rmtree(copy.parent, ignore_errors=True)

    def sweep(self) -> None:
        now = self._clock()
        for name in [n for n, (_, _, _, since) in self._held.items() if now - since > self._max_age]:
            self.release(name)

    def held(self) -> int:
        return len(self._held)


def check_passes(mode: str, rewards: Mapping[str, Any], exception_type: str | None = None) -> bool:
    """Whether an oracle (reward 1) or nop (reward 0) run through the OpenEnv path is what it should be.

    The reward alone is not enough: a verifier that failed is scored 0 with `verifier_failed` 1, which would
    make every nop run look right. So the verdict must exist, `verifier_failed` and `forbidden` must be 0 and
    the trial must have raised nothing.
    """
    expected = {"oracle": 1.0, "nop": 0.0}[mode]
    reward = rewards.get("reward")
    return (
        isinstance(reward, int | float)
        and float(reward) == expected
        and not rewards.get("verifier_failed")
        and not rewards.get("forbidden")
        and exception_type is None
    )
