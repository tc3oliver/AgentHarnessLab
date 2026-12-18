"""Task images with a harness already installed, so that no trial installs one.

`agentlab images` builds them; a run only uses images that exist. A tag names the content it was built from,
so a changed task, harness version or recipe never picks up a stale image. What a build resolved at build time
(apt, npm dependencies) is fixed by the image id, which every result records.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

from agent_harness_lab.core.config import HarnessConfig
from agent_harness_lab.dataset.base import TaskRef
from agent_harness_lab.dataset.loaders import IGNORED, hash_task
from agent_harness_lab.errors import ConfigError, RunError
from agent_harness_lab.evaluation import networks

BASE = "python:3.12-slim@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b"
"""Only used to run the installers; the glibc Node build it fetches works on any newer glibc image."""
NVM_VERSION = "v0.40.2"  # Harbor's
NODE_VERSION = "22.23.5"  # Harbor installs the newest 22.x
_BUILD_TIMEOUT_S = 3600
_ENV = ("PATH", "HOME", "LANG", "TMPDIR", "XDG_RUNTIME_DIR", "SSL_CERT_FILE")


@dataclass(frozen=True)
class _Recipe:
    package: str
    npm_install: str
    """As in Harbor's installer of this agent."""
    version_command: str


_V2 = "/root/.harbor/agents/opencode-v2"
RECIPES = {
    "pi": _Recipe("@earendil-works/pi-coding-agent", "--global --ignore-scripts", "pi"),
    "opencode": _Recipe("opencode-ai", "--global", "opencode"),
    "opencode-v2": _Recipe("@opencode/cli", f"--prefix {_V2}", f"{_V2}/node_modules/.bin/opencode"),
}


def _dockerfile(name: str) -> str:
    return files("agent_harness_lab").joinpath("images", name).read_text(encoding="utf-8")


def _digest(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]


def _harness_args(harness: HarnessConfig) -> dict[str, str]:
    recipe = RECIPES[harness.name]
    return {
        "BASE": BASE,
        "NVM_VERSION": NVM_VERSION,
        "NODE_VERSION": NODE_VERSION,
        "PACKAGE": f"{recipe.package}@{harness.version}",
        "NPM_INSTALL": recipe.npm_install,
        "VERSION_COMMAND": recipe.version_command,
        "VERSION": harness.version,
    }


def _tag_part(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "x"


def harness_tag(harness: HarnessConfig) -> str:
    recipe = _digest(
        _dockerfile("harness.Dockerfile"), *(f"{k}={v}" for k, v in _harness_args(harness).items())
    )
    return f"agentlab/harness-{harness.name}:{_tag_part(harness.version)}-{recipe}"


def declared_image(task: TaskRef) -> str | None:
    """`environment.docker_image` of the task, the image its authors published. None when it builds from a
    Dockerfile."""
    meta = tomllib.loads((task.path / "task.toml").read_text(encoding="utf-8"))
    image = meta.get("environment", {}).get("docker_image")
    return image if isinstance(image, str) and image else None


PREPS = {
    # The verifier of SWE-bench Multilingual runs `uv run parser.py`, which fetches Python and packages.
    # With `inference_only` it cannot, so they are fetched while the image is built (network allowed then)
    # and uv is told to stay offline afterwards. The header is the one the task's own test.sh declares.
    "uv-offline": "ARG BASE\nFROM ${BASE}\nCOPY warm.py /tmp/ahl-warm.py\n"
    "RUN uv run /tmp/ahl-warm.py && rm -f /tmp/ahl-warm.py\nENV UV_OFFLINE=1\n",
}


def _prep_script(task: TaskRef) -> str:
    """The PEP 723 header (Python version, dependencies) of the script the task's test.sh writes and runs."""
    tests = task.path / "tests" / "test.sh"
    text = tests.read_text(encoding="utf-8") if tests.is_file() else ""
    match = re.search(r"^# /// script\n(?:#.*\n)*?# ///\n", text, re.MULTILINE)
    if match is None:
        raise ConfigError(f"task {task.task_id}: tests/test.sh has no `# /// script` header to prepare from")
    return match.group() + "pass\n"


def _base_tag(task: TaskRef, prep: str | None = None) -> str:
    content = hash_task(task.path / "environment")
    if (declared := declared_image(task)) is not None:
        content = _digest(content, declared)  # a different published image is a different base
    if prep is not None:
        content = _digest(content, prep, PREPS[prep], _prep_script(task))
    return f"agentlab/base-{_tag_part(task.task_id)}:{content[:16]}"


def base_tag(task: TaskRef, prep: str | None = None) -> str:
    return _base_tag(task, prep)


def task_tag(task: TaskRef, harness: HarnessConfig, prep: str | None = None) -> str:
    """Derived from image ids, so rebuilding the harness or the base also replaces the task image."""
    parts = (required_id(_base_tag(task, prep)), required_id(harness_tag(harness)))
    key = _digest(*parts, _dockerfile("task.Dockerfile"))
    return f"agentlab/task-{_tag_part(task.task_id)}:{harness.name}-{key}"


def _refuse_verifier_environment_files(task: TaskRef) -> None:
    """Harbor builds a separate verifier from `tests/` when it has a Dockerfile or a compose file, and such a
    file can ask for host networking or leave the egress sidecar, so the verifier would have a network and run
    what the agent left. Checked by `check_task` (prebuilt images) and `check_network` (`inference_only`),
    for any verifier mode and whatever the spelling."""
    tests = task.path / "tests"
    if tests.is_dir():
        for entry in tests.iterdir():
            name = entry.name.lower()
            if name.startswith("dockerfile") or ("compose" in name and name.endswith((".yaml", ".yml"))):
                raise ConfigError(
                    f"task {task.task_id}: tests/{entry.name} would define a container for the verifier"
                )


def check_task(task: TaskRef, declared_images: bool = False) -> None:
    """Refuse what the recipe would get wrong instead of evaluating something else.

    A task that names its own image (`environment.docker_image`) is refused unless `declared_images`: the
    published image is then used as the base, which the Dockerfile of such a task does not reproduce."""
    _refuse_verifier_environment_files(task)
    environment = task.path / "environment"
    named = declared_image(task) is not None
    if named and not declared_images:
        raise ConfigError(f"task {task.task_id}: already uses environment.docker_image")
    if not named and not (environment / "Dockerfile").is_file():
        raise ConfigError(f"task {task.task_id}: prebuilt images need environment/Dockerfile")
    if any(environment.glob("*compose*.y*ml")):
        raise ConfigError(f"task {task.task_id}: prebuilt images do not support compose tasks")
    # Docker would copy these, but task hashes ignore them.
    if any(p.name in IGNORED for p in environment.rglob("*")):
        raise ConfigError(f"task {task.task_id}: remove {' and '.join(sorted(IGNORED))} from environment/")
    meta = tomllib.loads((task.path / "task.toml").read_text(encoding="utf-8"))
    if meta.get("agent", {}).get("user") not in {None, "root", 0, "0"}:
        raise ConfigError(f"task {task.task_id}: the agent is not root; harnesses are installed for root")


_NETWORK_KEYS = frozenset({"network_mode", "allowed_hosts", "allow_internet"})


def _sets_network(node: Any) -> bool:
    if isinstance(node, dict):
        return bool(_NETWORK_KEYS & node.keys()) or any(_sets_network(v) for v in node.values())
    return isinstance(node, list) and any(_sets_network(v) for v in node)


def check_network(task: TaskRef) -> None:
    """Refuse what would let the agent past `inference_only`: the task's own policy, or a compose file."""
    _refuse_verifier_environment_files(task)
    if any((task.path / "environment").glob("*compose*.y*ml")):
        raise ConfigError(f"task {task.task_id}: compose services can bypass the network restriction")
    meta = tomllib.loads((task.path / "task.toml").read_text(encoding="utf-8"))
    if _sets_network(meta):
        raise ConfigError(f"task {task.task_id}: sets its own network policy in task.toml")
    verifier = meta.get("verifier", {})
    if isinstance(verifier, dict) and (
        "environment" in verifier or verifier.get("environment_mode") not in {None, "shared", "separate"}
    ):
        # Its own [verifier.environment] has its own network settings, which staging does not control.
        raise ConfigError(
            f"task {task.task_id}: a separate verifier environment bypasses the network restriction"
        )


def separate_verifier(task: TaskRef) -> bool:
    """Whether the task grades in a fresh container (which then needs a network of its own)."""
    return _separate_verifier(tomllib.loads((task.path / "task.toml").read_text(encoding="utf-8")))


def _separate_verifier(meta: dict[str, Any]) -> bool:
    """A fresh container of the task's own environment grades the trial, so the agent cannot alter it."""
    verifier = meta.get("verifier", {})
    return isinstance(verifier, dict) and verifier.get("environment_mode") == "separate"


def stage_task(
    task: TaskRef,
    target: Path,
    *,
    image: str | None = None,
    inference_only: bool = False,
    allowed_hosts: Sequence[str] = (),
    verifier_subnet: bool = False,
    dry_run: bool = False,
) -> Path:
    """Copy a task, name its image and, if asked, restrict its network. Everything else is unchanged.

    `inference_only` makes the whole trial an allowlist (the baseline, so the verifier is covered too) and,
    for a task that grades in a separate container (`[verifier] environment_mode = "separate"`), gives that
    container no network. The
    allowed hosts come from the job's environment config, or from `allowed_hosts`, which writes them into the
    task for callers that have no job config (OpenEnv builds its own).

    `verifier_subnet` is for a separate verifier whose network must come from `runner.trial_subnets`: Harbor
    drops the job's compose overlay for that container, so the staged copy gets a compose file of ours (never
    the task's; `check_network` refuses those) that takes the subnet from `AHL_SUBNET`, and each of the two
    environments gets its own value of that variable through its `env` table (`AHL_MAIN_SUBNET` and
    `AHL_VERIFIER_SUBNET`, set per job).
    """
    if inference_only:
        check_network(task)
    if not dry_run:
        shutil.copytree(task.path, target)
    path = (task.path if dry_run else target) / "task.toml"
    text = path.read_text(encoding="utf-8")
    before = tomllib.loads(text)
    env = dict(before.get("environment", {}))
    if image is not None:
        if "docker_image" in env:  # a task that names its own image: replace it, TOML has no duplicate keys
            text = re.sub(r"(?m)^docker_image\s*=.*$", lambda _: f'docker_image = "{image}"', text, count=1)
        else:
            text = _add(text, before, "environment", f'docker_image = "{image}"')
        env["docker_image"] = image
    if inference_only:
        text = _add(text, tomllib.loads(text), "environment", 'network_mode = "allowlist"')
        env["network_mode"] = "allowlist"
        if allowed_hosts:
            hosts = json.dumps(list(allowed_hosts))
            text = _add(text, tomllib.loads(text), "environment", f"allowed_hosts = {hosts}")
            env["allowed_hosts"] = list(allowed_hosts)
    expected = {**before, **({"environment": env} if env else {})}
    if inference_only and _separate_verifier(before):
        # The fresh verifier container gets no network at all, not even the model endpoint. Harbor builds it
        # from [verifier.environment], which does not inherit [environment], so the sizes are copied.
        sizes = {k: v for k, v in env.items() if k not in _NOT_COPIED}
        text += _table("verifier.environment", {**sizes, "network_mode": "no-network"}, task.task_id)
        expected["verifier"] = {
            **before["verifier"],
            "environment": {**sizes, "network_mode": "no-network"},
        }
    if inference_only and verifier_subnet and _separate_verifier(before):
        if "env" in before.get("environment", {}):
            raise ConfigError(f"task {task.task_id}: has [environment.env], which the verifier network needs")
        text += f'\n[environment.env]\nAHL_SUBNET = "${{{networks.MAIN_SUBNET_VAR}}}"\n'
        text += f'\n[verifier.environment.env]\nAHL_SUBNET = "${{{networks.VERIFIER_SUBNET_VAR}}}"\n'
        expected["environment"] = {
            **expected.get("environment", {}),
            "env": {"AHL_SUBNET": f"${{{networks.MAIN_SUBNET_VAR}}}"},
        }
        expected["verifier"]["environment"]["env"] = {"AHL_SUBNET": f"${{{networks.VERIFIER_SUBNET_VAR}}}"}
        if not dry_run:
            (target / "environment").mkdir(exist_ok=True)
            (target / "environment" / "docker-compose.yaml").write_text(
                networks.STAGED_COMPOSE, encoding="utf-8"
            )
    try:
        edited = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"task {task.task_id}: cannot edit task.toml: {exc}") from exc
    if edited != expected:
        raise ConfigError(f"task {task.task_id}: cannot edit task.toml")
    if not dry_run:
        path.write_text(text, encoding="utf-8")
    return target


_NOT_COPIED = frozenset({"docker_image", "network_mode", "allowed_hosts"})


def _table(name: str, values: dict[str, Any], task_id: str) -> str:
    """A TOML table of scalars and lists of scalars, appended to a task.toml."""
    lines = []
    for key, value in values.items():
        if isinstance(value, dict) or not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ConfigError(f"task {task_id}: cannot copy [environment].{key} to the verifier environment")
        scalar = (str, int, float, bool)
        if not (
            isinstance(value, scalar)
            or (isinstance(value, list) and all(isinstance(v, scalar) for v in value))
        ):
            raise ConfigError(f"task {task_id}: cannot copy [environment].{key} to the verifier environment")
        lines.append(f"{key} = {json.dumps(value)}")
    return f"\n[{name}]\n" + "\n".join(lines) + "\n"


def _add(text: str, parsed: dict[str, Any], section: str, line: str) -> str:
    if section in parsed:
        return re.sub(rf"(?m)^\[{section}\][^\n]*\n", lambda m: m.group() + line + "\n", text, count=1)
    return f"{text.rstrip()}\n\n[{section}]\n{line}\n"


def _docker(args: Sequence[str], *, stdin: str | None = None) -> str:
    env = {k: v for k, v in os.environ.items() if k in _ENV or k.startswith("DOCKER_")}
    try:
        done = subprocess.run(  # noqa: S603
            ["docker", *args],  # noqa: S607
            env=env,
            input=stdin,
            capture_output=True,
            text=True,
            timeout=_BUILD_TIMEOUT_S,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RunError(f"docker {args[0]} failed: {exc.stderr.strip()[-2000:]}") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RunError(f"docker {args[0]} failed: {type(exc).__name__}") from exc
    return done.stdout.strip()


def image_id(tag: str) -> str | None:
    """The id of a local image, or None. Never pulls."""
    found = _docker(["image", "ls", "--no-trunc", "--quiet", "--filter", f"reference={tag}"])
    return found.splitlines()[0] if found else None


def required_id(tag: str) -> str:
    found = image_id(tag)
    if found is None:
        raise ConfigError(f"image {tag} does not exist; run 'agentlab images -c <config>' first")
    return found


def prebuilt_image(
    task: TaskRef, harness: HarnessConfig, declared_images: bool = False, prep: str | None = None
) -> str:
    """The image id to run a task with. Raise if the task is unsupported or the image was not built."""
    check_task(task, declared_images)
    return required_id(task_tag(task, harness, prep))


def _build(tag: str, args: dict[str, str], dockerfile: str) -> None:
    flags = [f"--build-arg={k}={v}" for k, v in args.items()]
    _docker(["build", "--quiet", "--pull=false", "-t", tag, *flags, "-"], stdin=dockerfile)


def _pull_declared(task: TaskRef, declared: str, base: str) -> None:
    """Use the image the task's authors published, as `base`. No fallback to the Dockerfile: that would build
    something else under the same task name."""
    try:
        _docker(["pull", "--quiet", declared])
    except RunError as exc:
        raise RunError(
            f"infrastructure failure: cannot pull {declared} for task {task.task_id}: {exc}"
        ) from exc
    _docker(["tag", declared, base])


def _prepare(task: TaskRef, raw: str, target: str, prep: str) -> None:
    """Add the prep layer on top of the base image `raw` and name the result `target`."""
    with tempfile.TemporaryDirectory() as work:
        Path(work, "warm.py").write_text(_prep_script(task), encoding="utf-8")
        Path(work, "Dockerfile").write_text(PREPS[prep], encoding="utf-8")
        try:
            _docker(["build", "--quiet", "--build-arg", f"BASE={raw}", "-t", target, work])
        except RunError as exc:
            raise RunError(f"task {task.task_id}: preparing the verifier ({prep}) failed: {exc}") from exc


def build_images(
    harnesses: Sequence[HarnessConfig],
    tasks: Sequence[TaskRef],
    declared_images: bool = False,
    prep: str | None = None,
) -> Iterator[tuple[str, bool]]:
    """Yield (tag, built). Existing images are kept. Images are pulled one at a time."""
    for task in tasks:
        check_task(task, declared_images)
    for harness in harnesses:
        if harness.name not in RECIPES:
            continue
        tag = harness_tag(harness)
        if missing := image_id(tag) is None:
            _build(tag, _harness_args(harness), _dockerfile("harness.Dockerfile"))
        yield tag, missing
    for task in tasks:
        base = _base_tag(task)
        if missing := image_id(base) is None:
            if (declared := declared_image(task)) is not None:
                _pull_declared(task, declared, base)
            else:
                _docker(["build", "--quiet", "-t", base, str(task.path / "environment")])
        yield base, missing
        if prep is not None:
            raw, base = base, _base_tag(task, prep)
            if missing := image_id(base) is None:
                _prepare(task, raw, base, prep)
            yield base, missing
        user = _docker(["image", "inspect", "--format", "{{.Config.User}}", base])
        if user not in {"", "root", "0", "0:0", "root:root"}:
            raise ConfigError(f"task {task.task_id}: the image runs as {user}, not root")
        for harness in harnesses:
            if harness.name not in RECIPES:
                continue
            tag = task_tag(task, harness, prep)
            if missing := image_id(tag) is None:
                _build(tag, {"HARNESS": harness_tag(harness), "TASK": base}, _dockerfile("task.Dockerfile"))
            yield tag, missing
