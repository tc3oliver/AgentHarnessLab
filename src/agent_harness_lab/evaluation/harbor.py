"""Run a plan with Harbor as a subprocess, one Harbor job per (harness, attempt)."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import signal
import subprocess
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import ValidationError

from agent_harness_lab.core.config import EvalConfig, HarborRunnerConfig, canonical_hash
from agent_harness_lab.core.results import Outcome, TrialResult
from agent_harness_lab.core.signals import signals_ignored
from agent_harness_lab.dataset.loaders import hash_task
from agent_harness_lab.errors import ConfigError, RunError
from agent_harness_lab.evaluation import images, networks
from agent_harness_lab.evaluation.base import TrialSpec
from agent_harness_lab.evaluation.harbor_results import (
    HarborTrial,
    agent_acted,
    agent_finished,
    classify,
    trajectory_counts,
)
from agent_harness_lab.evaluation.runners import price
from agent_harness_lab.harness.base import HarnessAdapter
from agent_harness_lab.inference.openai import OpenAICompatibleBackend, api_key

SUPPORTED_HARBOR = ("0.25.0", "0.27.0")
_MAX_ERROR = 2000
_POLL_S = 1.0
_SETTLE_S = 5.0
"""Harbor may still rewrite a trial's trajectory (secret scrubbing) just after its result.json."""
_STOP_S = 120.0
_START_FAILED = "Docker compose command failed"
_NETWORK_FAILURE = (
    "pool overlaps",
    "address pool",
    "fully subnetted",
    "failed to create network",
    "network with name",
)
"""Only these mark the subnet as the cause; a failed image build or pull is an ordinary infra error."""
_MAX_SILENT = 5
"""Consecutive jobs without a result or a sandbox before the run is given up as broken."""
_PROBE_S = 60.0
"""Least time between two checks that the endpoint is still up."""
# Harbor forwards variables it recognises into sandboxes, so it only gets what it needs.
_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "XDG_RUNTIME_DIR", "XDG_CACHE_HOME", "SSL_CERT_FILE")
_ENV_PREFIXES = ("DOCKER_",)
_NOT_VERIFIED = (
    "AgentAuthenticationError",
    "AgentVersionTooOldError",
    "ApiProviderResourceNotFoundError",
    "ModelNotFoundError",
)
"""Harbor 0.27.0 skips the verifier after these, which it may only have guessed from the agent's output."""
_PLUGIN_DIR = Path(__file__).parents[1] / "harbor_plugin"
_PLUGINS = {"pi": "agentlab_prebuilt:PrebuiltPi", "opencode": "agentlab_prebuilt:PrebuiltOpenCode"}
"""Harbor 0.25.0 has no skip_install."""


def _harbor(config: EvalConfig) -> HarborRunnerConfig:
    if not isinstance(config.runner, HarborRunnerConfig):
        raise ConfigError("HarborRunner needs runner.type 'harbor'")
    return config.runner


def harbor_env(config: EvalConfig) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in _ENV or k.startswith(_ENV_PREFIXES)}
    env["HARBOR_TELEMETRY"] = "off"
    key = api_key(config.inference)
    if key is not None and config.inference.api_key_env is not None:
        env[config.inference.api_key_env] = key
    runner = _harbor(config)
    if runner.prebuilt and runner.version == "0.25.0":
        env["PYTHONPATH"] = str(_PLUGIN_DIR)
    return env


def _output(command: Sequence[str], env: dict[str, str]) -> str:
    try:
        out = subprocess.run(  # noqa: S603
            list(command), env=env, capture_output=True, text=True, timeout=60, check=True
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ConfigError(f"cannot run {command[0]!r}: {type(exc).__name__}") from exc
    return out.stdout.strip()


def _prebuilt(config: EvalConfig, harness_name: str) -> bool:
    return _harbor(config).prebuilt and harness_name in images.RECIPES


def prebuilt_agent(agent: dict[str, Any], harbor_version: str) -> dict[str, Any]:
    """Use the installed harness, whose version Harbor then reads instead of repeating the pin."""
    if harbor_version == "0.25.0":
        return {**agent, "name": None, "import_path": _PLUGINS[agent["name"]]}
    return {**agent, "kwargs": {**agent["kwargs"], "skip_install": True}}


def _inference_host(config: EvalConfig) -> str | None:
    if config.inference.backend == "none":
        return None
    url = config.inference.agent_base_url or config.inference.base_url
    host = urlsplit(url).hostname if url else None
    if host is None:
        raise ConfigError(
            "sandbox_network 'inference_only' needs inference.agent_base_url or base_url with a host"
        )
    return host


def _proxy_upstream(config: EvalConfig) -> tuple[ipaddress.IPv4Address, int] | None:
    """The host address and port of the endpoint when a sandbox must reach it through a forwarder.

    The allowlist works on addresses, so an endpoint that is an address on the host (the docker gateway) would
    open all of that host's ports. A named endpoint cannot be narrowed this way and stays as it is.
    """
    runner = _harbor(config)
    if runner.sandbox_network != "inference_only" or runner.environment != "docker":
        return None
    if config.inference.backend == "none":
        return None
    parts = urlsplit(config.inference.agent_base_url or config.inference.base_url or "")
    try:
        host = ipaddress.IPv4Address(parts.hostname or "")
    except ValueError:
        return None
    if parts.scheme == "https":
        raise ConfigError(
            f"sandbox_network 'inference_only' reaches the address endpoint {parts.hostname} through a "
            "forwarder "
            "whose name no certificate carries: use an http:// endpoint (or a named host)"
        )
    return host, parts.port or 80


def _allowed_host(config: EvalConfig) -> str | None:
    return networks.PROXY_HOST if _proxy_upstream(config) else _inference_host(config)


def restrict_agent(config: EvalConfig, agent: dict[str, Any]) -> dict[str, Any]:
    """The agent may reach the model endpoint only. An explicit list replaces Harbor's guess of it."""
    host = _allowed_host(config)
    if (upstream := _proxy_upstream(config)) is not None:
        parts = urlsplit(agent["base_url"])
        agent = {**agent, "base_url": parts._replace(netloc=f"{networks.PROXY_HOST}:{upstream[1]}").geturl()}
    return {**agent, "extra_allowed_hosts": [host] if host else []}


def _environment(config: EvalConfig) -> dict[str, Any]:
    """Under `inference_only` the baseline is an allowlist too, so the verifier gets no network."""
    runner = _harbor(config)
    if runner.sandbox_network == "open":
        return {"type": runner.environment}
    host = _allowed_host(config)
    return {"type": runner.environment, "extra_allowed_hosts": [host] if host else []}


def _leases_needed(config: EvalConfig, spec: TrialSpec) -> int:
    """A trial with a separate verifier container has two networks at once: its own and the verifier's."""
    if _harbor(config).sandbox_network != "inference_only":
        return 1
    return 2 if images.separate_verifier(spec.task) else 1


def _uses_subnets(config: EvalConfig) -> bool:
    runner = _harbor(config)
    return not (runner.trial_subnets is None or runner.environment != "docker" or runner.version == "0.25.0")


def _subnet_pool(config: EvalConfig, plan: Sequence[TrialSpec] = ()) -> networks.SubnetPool | None:
    runner = _harbor(config)
    if not _uses_subnets(config):
        return None
    pool = networks.SubnetPool(networks.parse_pool(str(runner.trial_subnets)), networks.taken())
    # The worst case: the n_concurrent trials that need the most networks are in flight together.
    needs = sorted((_leases_needed(config, s) for s in plan), reverse=True)[: runner.n_concurrent]
    needed = sum(needs) + max(runner.n_concurrent - len(needs), 0)
    if pool.usable() < needed:
        raise ConfigError(
            f"trial_subnets {runner.trial_subnets} has {pool.usable()} free /{networks.PREFIX} networks "
            f"(the rest overlap networks or routes that exist), {needed} are needed at once "
            f"(n_concurrent is {runner.n_concurrent}; a separate verifier container takes a second one)"
        )
    return pool


def job_config(
    config: EvalConfig,
    agent: dict[str, Any],
    paths: Sequence[tuple[Path, str]],
    name: str,
    jobs_dir: Path,
    overlay: Path | None = None,
) -> dict[str, Any]:
    runner = _harbor(config)
    policy = {} if runner.version == "0.25.0" else {n: {"should_grade": True} for n in _NOT_VERIFIED}
    return {
        **({"override_error_policy": policy} if policy else {}),
        "job_name": name,
        "jobs_dir": str(jobs_dir),
        "n_attempts": 1,
        "n_concurrent_trials": runner.n_concurrent,
        "quiet": True,
        # A retry would hide the cost and the failure of the first try.
        "retry": {"max_retries": 0},
        "environment": {
            **_environment(config),
            **({"extra_docker_compose": [str(overlay)]} if overlay is not None else {}),
        },
        "agents": [agent],
        "tasks": [{"path": str(path), "source": dataset} for path, dataset in paths],
    }


def _job_name(spec: TrialSpec) -> str:
    return _safe(f"{spec.harness.name}-attempt{spec.attempt}-{spec.dataset}-{spec.task.task_id}")


def _check_names(plan: Sequence[TrialSpec]) -> None:
    """Names are cut down to path components; two trials must not end up in one directory."""
    seen: dict[tuple[str, ...], tuple[str, str]] = {}
    for spec in plan:
        who = (spec.dataset, spec.task.task_id)
        for key in ((_job_name(spec),), (spec.harness.name, _safe(spec.dataset), spec.task.task_id)):
            if seen.setdefault(key, who) != who:
                raise ConfigError(
                    f"{seen[key]} and {who} get the same directory name {'/'.join(key)}; rename one"
                )


def _safe(name: str) -> str:
    """A dataset name as one path component."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", name) or "_"


class HarborRunner:
    simulated = False

    def preflight(
        self, config: EvalConfig, adapters: Mapping[str, HarnessAdapter], plan: Sequence[TrialSpec]
    ) -> dict[str, str]:
        runner = _harbor(config)
        if runner.version not in SUPPORTED_HARBOR:
            raise ConfigError(
                f"Harbor {runner.version} is not supported; tested: {', '.join(SUPPORTED_HARBOR)}"
            )
        for harness in config.harnesses:
            adapter = adapters[harness.name]
            if runner.version not in adapter.harbor_versions:
                raise ConfigError(
                    f"harness '{harness.name}' needs Harbor {' or '.join(sorted(adapter.harbor_versions))}, "
                    f"not {runner.version}"
                )
            if harness.env and runner.version == "0.25.0":
                raise ConfigError(f"harness '{harness.name}': env is supported with Harbor 0.27.0 only")
            adapter.harbor_agent(harness, config.model, config.inference)
        if runner.prebuilt and runner.environment != "docker":
            raise ConfigError("runner.prebuilt needs the docker environment")
        env = harbor_env(config)
        found = _output([*runner.command, "--version"], env).splitlines()[-1:]
        if found != [runner.version]:
            raise ConfigError(f"runner.version is {runner.version} but the command reports {found}")
        _check_names(plan)
        runtime = {"harbor": runner.version, "sandbox_network": runner.sandbox_network}
        if _subnet_pool(config, plan) is not None:
            runtime["trial_subnets"] = str(runner.trial_subnets)
        if runner.sandbox_network == "inference_only":
            _inference_host(config)
            _proxy_upstream(config)
            for harness in config.harnesses:
                if harness.name in images.RECIPES and not runner.prebuilt:
                    raise ConfigError(
                        f"harness '{harness.name}' installs itself from the network: "
                        "sandbox_network 'inference_only' needs runner.prebuilt"
                    )
            prebuilt_tasks = {s.task.path for s in plan if _prebuilt(config, s.harness.name)}
            for task in {s.task.path: s.task for s in plan}.values():
                images.check_network(task)
                # The edit of task.toml that staging will make, without copying anything: a task it cannot
                # edit stops the run now, not in the middle of it.
                images.stage_task(
                    task,
                    Path(),
                    image="sha256:preflight" if task.path in prebuilt_tasks else None,
                    inference_only=True,
                    verifier_subnet=_uses_subnets(config),
                    dry_run=True,
                )
        if runner.environment == "docker":
            runtime["docker"] = _output(["docker", "version", "--format", "{{.Server.Version}}"], env)
        for harness in config.harnesses:
            if _prebuilt(config, harness.name):
                used = {s.task.path: s.task for s in plan if s.harness.name == harness.name}
                for task in used.values():
                    images.check_task(task, runner.declared_images)
                runtime[f"image.{harness.name}"] = images.required_id(images.harness_tag(harness))
                flags = (runner.declared_images, runner.verifier_prep)
                ids = sorted(
                    f"{t.task_id}={images.prebuilt_image(t, harness, *flags)}" for t in used.values()
                )
                runtime[f"task_images.{harness.name}"] = canonical_hash(ids)
        if config.inference.backend != "none":
            runtime.update(self._probe(config))
        return runtime

    @staticmethod
    def _probe(config: EvalConfig) -> dict[str, str]:
        info = OpenAICompatibleBackend().probe(config.inference)
        served = config.inference.served_model or config.model.id
        if config.model.adapter is not None and served == config.model.id:
            raise ConfigError("inference.served_model must name the adapter, not the base model")
        if served not in info.served_models:
            raise RunError(f"the endpoint does not serve '{served}'")
        runtime = {"served_model": served}
        if info.engine_version is not None:
            runtime["engine"] = info.engine_version
        return runtime

    def run(
        self,
        config: EvalConfig,
        plan: Sequence[TrialSpec],
        adapters: Mapping[str, HarnessAdapter],
        run_dir: Path,
    ) -> Iterator[TrialResult]:
        """One Harbor job per trial, up to `n_concurrent` at once whatever the harness or attempt.

        A job of its own lets every trial have its own subnet (`runner.trial_subnets`) and lets a free slot
        take the next trial at once. Trials of one task, harness and attempt are never in the same job.
        """
        runner = _harbor(config)
        # Look up every image before the first job, and pin ids: a tag could move while the run is going on.
        pinned = {
            (s.harness.name, s.task.task_id, s.dataset): images.prebuilt_image(
                s.task, s.harness, runner.declared_images, runner.verifier_prep
            )
            for s in plan
            if _prebuilt(config, s.harness.name)
        }
        agents: dict[str, dict[str, Any]] = {}
        for spec in plan:
            if spec.harness.name in agents:
                continue
            agent = adapters[spec.harness.name].harbor_agent(spec.harness, config.model, config.inference)
            if _prebuilt(config, spec.harness.name):
                agent = prebuilt_agent(agent, runner.version)
            if runner.sandbox_network == "inference_only":
                agent = restrict_agent(config, agent)
            agents[spec.harness.name] = agent
        jobs_dir = run_dir.resolve() / "harbor"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        pool = _subnet_pool(config, plan)
        queue = list(plan)
        active: list[_Job] = []
        silent = 0
        last_probe = time.monotonic()
        # Without a prebuilt image Harbor builds a task's image in its first trial. Concurrent trials of one
        # task would all build it, so the others wait until that trial's sandbox is up (or it has ended).
        building: dict[tuple[str, str], _Job] = {}
        try:
            while queue or active:
                while queue and len(active) < runner.n_concurrent:
                    pick = next((i for i, s in enumerate(queue) if _may_start(config, s, building)), None)
                    if pick is None:
                        break
                    spec = queue.pop(pick)
                    key = (spec.harness.name, spec.task.task_id, spec.dataset)
                    job = self._start(
                        config, agents[spec.harness.name], spec, jobs_dir, pinned.get(key), pool
                    )
                    active.append(job)
                    if _gated(config, spec):
                        building[spec.task.task_id, spec.dataset] = job
                if building:
                    up = _running_names()
                    for gate, job in list(building.items()):
                        if any(
                            n.startswith(_compose_name(t.name))
                            for t in job.job_dir.glob("*")
                            if t.is_dir()
                            for n in up
                        ):
                            del building[gate]
                for job in list(active):
                    running = job.process.poll() is None
                    yield from job.collect(config, _SETTLE_S if running else 0)
                    if running:
                        continue
                    active.remove(job)
                    building.pop((job.spec.task.task_id, job.spec.dataset), None)
                    results = list(job.finish(config, pool))
                    silent = 0 if job.produced and not job.start_failed else silent + 1
                    if silent >= _MAX_SILENT:
                        raise RunError(
                            f"Harbor exited with code {job.process.returncode} and "
                            f"{'could not start' if job.produced else 'wrote no result for'} {silent} "
                            f"trials in a row; see {job.log}"
                        )
                    yield from results
                    if config.inference.backend != "none" and time.monotonic() - last_probe > _PROBE_S:
                        # A dead endpoint turns every later trial into an agent error, not a failure.
                        self._probe(config)
                        last_probe = time.monotonic()
                if active:
                    time.sleep(_POLL_S)
        finally:
            _stop_all(active)

    @staticmethod
    def _start(
        config: EvalConfig,
        agent: dict[str, Any],
        spec: TrialSpec,
        jobs_dir: Path,
        image: str | None,
        pool: networks.SubnetPool | None,
    ) -> _Job:
        path = spec.task.path.resolve()
        inference_only = _harbor(config).sandbox_network == "inference_only"
        staged: Path | None = None
        own_verifier_net = inference_only and pool is not None and images.separate_verifier(spec.task)
        if image is not None or inference_only:
            # Once per harness, dataset and task for the whole run: attempts and jobs share the copy.
            staged = jobs_dir / "tasks" / spec.harness.name / _safe(spec.dataset) / spec.task.task_id
            if not staged.exists():
                images.stage_task(
                    spec.task,
                    staged,
                    image=image,
                    inference_only=inference_only,
                    verifier_subnet=own_verifier_net,
                )
            path = staged
        leases: list[networks.Lease] = []
        try:
            for _ in range(_leases_needed(config, spec) if pool is not None else 0):
                leases.append(pool.acquire())  # type: ignore[union-attr]
        except BaseException:
            for lease in leases:
                lease.release()
            raise
        try:
            subnet_env: dict[str, str] = {}
            if own_verifier_net:
                # The staged compose file of this task takes both networks from these variables (stage_task);
                # the job's overlay then carries no subnet of its own.
                subnet_env = {
                    networks.MAIN_SUBNET_VAR: str(leases[0].subnet),
                    networks.VERIFIER_SUBNET_VAR: str(leases[1].subnet),
                }
            overlay = None
            upstream = _proxy_upstream(config)
            subnet = leases[0].subnet if leases and not own_verifier_net else None
            text = networks.overlay(subnet, upstream)
            if text:
                stem = f"{subnet.network_address}-{subnet.prefixlen}" if subnet is not None else "no-subnet"
                if upstream is not None:
                    stem += f"-{upstream[0]}-{upstream[1]}"
                overlay = jobs_dir / "networks" / f"{stem}.yaml"
                overlay.parent.mkdir(exist_ok=True)
                networks.write_overlay(overlay, text)
            name = _job_name(spec)
            body = job_config(config, agent, [(path, spec.dataset)], name, jobs_dir, overlay)
            job_file = jobs_dir / f"{name}.config.json"
            job_file.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
            log = jobs_dir / f"{name}.log"
            out = log.open("w", encoding="utf-8")
            try:
                process = subprocess.Popen(  # noqa: S603
                    [*_harbor(config).command, "run", "-c", str(job_file), "-y"],
                    env={**harbor_env(config), **subnet_env},
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                with suppress(OSError):
                    out.close()
        except BaseException:
            for lease in leases:  # the trial never started: nothing else will give the subnets back
                lease.release()
            raise
        # Past this point the process is alive: the leases belong to the job, whose cleanup stops it first.
        return _Job(spec, path, process, log, jobs_dir / name, image, leases)


class _Job:
    """A running Harbor job with one trial."""

    def __init__(
        self,
        spec: TrialSpec,
        path: Path,
        process: subprocess.Popen[Any],
        log: Path,
        job_dir: Path,
        image: str | None,
        leases: list[networks.Lease],
    ) -> None:
        self.spec, self.path, self.process, self.log = spec, path, process, log
        self.job_dir, self.image, self.leases = job_dir, image, leases
        self.produced = False
        self.start_failed = False
        self._seen: set[Path] = set()

    def collect(self, config: EvalConfig, settle_s: float) -> Iterator[TrialResult]:
        for result in sorted(self.job_dir.glob("*/result.json")):
            if result in self._seen or time.time() - result.stat().st_mtime < settle_s:
                continue
            try:
                data = json.loads(result.read_text(encoding="utf-8"))
            except ValueError:
                continue  # still being written
            try:
                trial = HarborTrial.model_validate(data)
            except ValidationError as exc:
                raise RunError(f"unexpected Harbor result {result}: {exc}") from exc
            self._seen.add(result)
            if self.produced or trial.task_id.path.resolve() != self.path:
                raise RunError(f"Harbor returned an unplanned or repeated trial: {trial.trial_name}")
            self.produced = True
            problem = trial.exception_info
            # Harbor does write a result when the sandbox cannot be started, e.g. for lack of an address.
            message = problem.exception_message if problem is not None else ""
            self.start_failed = (
                message.startswith(_START_FAILED)
                and any(m in message.lower() for m in _NETWORK_FAILURE)
                and not trial.agent_started
            )
            yield convert(config, self.spec, trial, result.parent, self.image)

    def finish(self, config: EvalConfig, pool: networks.SubnetPool | None) -> Iterator[TrialResult]:
        """After the process exited: what it did not report, and the checks that need the finished trial."""
        _stop_all([self])
        if self.start_failed and self.leases and pool is not None:
            for lease in self.leases:
                pool.discard(lease)  # whatever is wrong with these subnets, the next trial gets others
            self.leases = []
        if not self.produced:
            yield _result(self.spec, Outcome.INFRA_ERROR, "Harbor wrote no result for this trial")
        if hash_task(self.spec.task.path) != self.spec.task.content_hash:
            raise RunError(f"task {self.spec.task.task_id} changed while the run was in progress")


def _gated(config: EvalConfig, spec: TrialSpec) -> bool:
    """Whether Harbor builds this trial's image itself."""
    return _harbor(config).environment == "docker" and not _prebuilt(config, spec.harness.name)


def _may_start(config: EvalConfig, spec: TrialSpec, building: Mapping[tuple[str, str], _Job]) -> bool:
    # Keyed by task, not harness: the image comes from the task's environment only.
    return not _gated(config, spec) or (spec.task.task_id, spec.dataset) not in building


def _compose_name(name: str) -> str:
    """Harbor's compose project name for a trial directory (lower case, other characters as `-`)."""
    return re.sub(r"[^a-z0-9_-]", "-", name.lower())


def _running_names() -> list[str]:
    try:
        out = subprocess.run(
            ["docker", "ps", "--format", "{{.Names}}"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return out.stdout.split()


def convert(
    config: EvalConfig, spec: TrialSpec, trial: HarborTrial, trial_dir: Path, image: str | None = None
) -> TrialResult:
    runner = _harbor(config)
    trajectory = trial_dir / "agent" / "trajectory.json"
    outcome, error = classify(
        trial, runner.reward_key, runner.pass_threshold, finished=agent_finished(trajectory.parent)
    )
    dataset = next((d for d in config.datasets if d.name == spec.dataset), None)
    marker = dataset.verifier_marker if dataset is not None else None
    graded = outcome in {Outcome.SOLVED, Outcome.FAILED}
    if marker and graded and not _printed(trial_dir / "verifier" / "test-stdout.txt", marker):
        outcome = Outcome.VERIFIER_ERROR
        error = f"verifier printed no result (no '{marker}' in test-stdout.txt)"
    if outcome.graded and images.separate_verifier(spec.task):
        missing = _failed_artifacts(trial_dir / "artifacts" / "manifest.json")
        if missing:
            # Harbor still grades what it did copy. The agent can cause this (by deleting the directory), so
            # it is a verifier error, which the strict rate counts as a failure, not an infrastructure error.
            outcome = Outcome.VERIFIER_ERROR
            error = f"graded an incomplete copy of the agent's work: {', '.join(missing)} not fully copied"
    if dataset is not None and dataset.contamination_patterns and outcome.graded:
        found = _mentioned(trial_dir / "agent", dataset.contamination_patterns)
        if found is not None:
            outcome = Outcome.VERIFIER_ERROR
            error = f"possible contamination: the agent log mentions '{found}'"
    version = trial.observed_version
    if trial.agent_info.name != spec.harness.name:
        raise RunError(f"asked Harbor for '{spec.harness.name}', got '{trial.agent_info.name}'")
    if version is not None and version != spec.harness.version:
        outcome = Outcome.INFRA_ERROR
        error = f"harness version is {version}, not the pinned {spec.harness.version}"
    elif image is not None and (version is None or not trial.agent_started):
        version = None  # if setup failed, Harbor only repeats the pin
        error = f"cannot read the harness version in the image ({error or outcome})"
        outcome = Outcome.INFRA_ERROR
    input_tokens, output_tokens = trial.tokens
    if (
        config.inference.backend != "none"
        and outcome in {Outcome.AGENT_ERROR, Outcome.FAILED}
        and input_tokens is None
        and not trial.step_results  # multi-step trials keep usage and trajectories per step
        and not agent_acted(trajectory)
    ):
        # Typically the sandbox could not reach the endpoint; the harness then just exits with an error.
        error = (
            f"no model usage recorded ({outcome}); {error}"
            if error
            else f"no model usage recorded ({outcome})"
        )
        outcome = Outcome.INFRA_ERROR
    tool_calls, model_calls = trajectory_counts(trajectory)
    return _result(
        spec,
        outcome,
        _redact(config, error, trial_dir),
        harness_version=version,
        rewards=trial.verifier_result.rewards if trial.verifier_result else None,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        tool_calls=tool_calls,
        model_calls=model_calls,
        latency_s=trial.latency_s,
        setup_s=trial.setup_s,
        image=image,
        # Harnesses report 0 for models they have no price for, so only configured prices are used.
        cost_usd=price(config.cost, input_tokens, output_tokens),
    )


def _mentioned(agent_dir: Path, patterns: Sequence[str]) -> str | None:
    """The first pattern found in the agent's logs (trajectory and harness output), ignoring case."""
    wanted = [p.lower() for p in patterns]
    for path in sorted(agent_dir.rglob("*")):
        if (
            not path.is_file()
            or "setup" in path.relative_to(agent_dir).parts
            or path.stat().st_size > 50_000_000
        ):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        if hit := next((p for p in wanted if p in text), None):
            return hit
    return None


def _failed_artifacts(path: Path) -> list[str]:
    """Sources that Harbor did not copy completely to the separate verifier, from its artifacts manifest.

    `/logs/artifacts` is Harbor's own optional directory, not the agent's work. No manifest: nothing was
    collected, so there is no failed copy to report.
    """
    if not path.is_file():
        return []
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
        return [e["source"] for e in entries if e["status"] == "failed" and e["source"] != "/logs/artifacts"]
    except (OSError, ValueError, KeyError, TypeError):
        return ["(unreadable artifacts manifest)"]


def _printed(path: Path, marker: str) -> bool:
    try:
        return marker in path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


def _redact(config: EvalConfig, text: str | None, trial_dir: Path) -> str | None:
    """Error text ends up in results that people publish: drop the key and local paths."""
    key = os.environ.get(config.inference.api_key_env or "")
    if text is None:
        return None
    if key:
        text = text.replace(key, "[redacted]")
    text = text.replace(str(trial_dir), "<trial>").replace(str(Path.home()), "~")
    return re.sub(r"(?i)bearer\s+\S+", "Bearer [redacted]", text)[:_MAX_ERROR]


def _result(spec: TrialSpec, outcome: Outcome, error: str | None, **values: Any) -> TrialResult:
    return TrialResult.model_validate(
        {
            "simulated": False,
            "dataset": spec.dataset,
            "task_id": spec.task.task_id,
            "task_hash": spec.task.content_hash,
            "harness": spec.harness.name,
            "harness_version": None,
            "attempt": spec.attempt,
            "seed": None,
            "outcome": outcome,
            "error": error,
            **values,
        }
    )


def _group_alive(process: subprocess.Popen[Any]) -> bool:
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _stop_all(jobs: Sequence[_Job]) -> None:
    """Harbor removes its containers on SIGTERM. SIGINT may be ignored when inherited from a script.

    SIGTERM goes to every Harbor at once and they share one deadline; whatever is left then is killed. SIGTERM
    goes to Harbor alone: its group also holds the `docker compose down` that does the removing. A job gives
    its subnet back only when its whole group is gone.
    """
    with signals_ignored():
        live = [j for j in jobs if _group_alive(j.process)]
        for job in live:
            if job.process.poll() is None:
                with suppress(ProcessLookupError):
                    job.process.terminate()
        deadline = time.monotonic() + _STOP_S
        while live and time.monotonic() < deadline:
            for job in live:
                job.process.poll()  # reap the leader, or its group stays alive as a zombie
            live = [j for j in live if _group_alive(j.process)]
            if live:
                time.sleep(0.05)
        for job in live:
            with suppress(ProcessLookupError):
                os.killpg(job.process.pid, signal.SIGKILL)
        for job in jobs:
            with suppress(subprocess.TimeoutExpired):
                job.process.wait(10)
            if job.leases and not _group_alive(job.process):
                for lease in job.leases:
                    lease.release()
                job.leases = []
