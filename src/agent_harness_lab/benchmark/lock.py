"""Base images that a task builds `FROM` a mutable tag, pinned by digest in a lock file.

The task files stay as published (their hash is part of the benchmark), so the lock does not rewrite the
Dockerfile. It states which content the tag must point at; `check_base_images` refuses to run otherwise.
"""

from __future__ import annotations

import json
import re
import subprocess
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

import yaml

from agent_harness_lab.dataset.base import TaskRef
from agent_harness_lab.errors import ConfigError
from agent_harness_lab.evaluation.images import declared_image

RepoDigests = Callable[[str], list[str] | None]
"""Image reference to the digests the tag points at, or None when they cannot be found."""

_ACCEPT = ", ".join(
    (
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.docker.distribution.manifest.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
    )
)


def load_lock(path: Path) -> dict[str, str]:
    try:
        images = yaml.safe_load(path.read_text(encoding="utf-8"))["images"]
    except (OSError, yaml.YAMLError, KeyError, TypeError) as exc:
        raise ConfigError(f"cannot read image lock {path}: {exc}") from exc
    if not isinstance(images, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and "@sha256:" in v for k, v in images.items()
    ):
        raise ConfigError(f"image lock {path}: `images` maps task ids to repo@sha256:digest")
    return images


def base_image(task: TaskRef) -> str | None:
    """The image the task builds on: the one it names (`environment.docker_image`), else the first FROM line
    of its Dockerfile."""
    if (named := declared_image(task)) is not None:
        return named
    text = (task.path / "environment" / "Dockerfile").read_text(encoding="utf-8")
    match = re.search(r"^FROM\s+(?:--\S+\s+)*(\S+)", text, re.MULTILINE | re.IGNORECASE)
    return match.group(1) if match else None


def docker_repo_digests(reference: str) -> list[str] | None:
    done = subprocess.run(  # noqa: S603
        ["docker", "image", "inspect", "--format", "{{json .RepoDigests}}", reference],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    return json.loads(done.stdout) if done.returncode == 0 else None


def registry_digests(reference: str, timeout: float = 20.0) -> list[str] | None:
    """The digest a Docker Hub tag points at now, from the registry (anonymous HEAD, no pull, no credentials).
    `docker build` does not keep its base image in the local store, so the registry is what can be checked."""
    repo, _, tag = reference.partition(":")
    if "." in repo.split("/")[0] or not tag:  # another registry, or no tag: not looked up
        return None
    if "/" not in repo:
        repo = f"library/{repo}"
    try:
        token_url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
        with urllib.request.urlopen(token_url, timeout=timeout) as response:
            token = json.load(response)["token"]
        request = urllib.request.Request(
            f"https://registry-1.docker.io/v2/{repo}/manifests/{tag}",
            method="HEAD",
            headers={"Authorization": f"Bearer {token}", "Accept": _ACCEPT},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return [f"{reference.partition(':')[0]}@{response.headers['Docker-Content-Digest']}"]
    except (OSError, KeyError, ValueError):
        return None


def check_base_images(
    lock: dict[str, str], tasks: Sequence[TaskRef], digests: RepoDigests = registry_digests
) -> tuple[dict[str, str], list[str]]:
    """The locked digest of each task that is in the lock and matches, and the ids of tasks not in the lock.
    A task whose tag cannot be looked up or points at another digest raises."""
    verified: dict[str, str] = {}
    unpinned: list[str] = []
    for task in tasks:
        wanted = lock.get(task.task_id)
        if wanted is None:
            unpinned.append(task.task_id)
            continue
        reference = base_image(task)
        have = None if reference is None else digests(reference)
        if have is None:
            raise ConfigError(
                f"task {task.task_id}: base image {reference} could not be looked up; the lock cannot be "
                f"checked (docker pull {wanted} gets the locked image)"
            )
        if wanted.split("@")[-1] not in {
            h.split("@")[-1] for h in have
        }:  # digest only: mirrors differ in repo
            raise ConfigError(
                f"task {task.task_id}: {reference} is now {', '.join(have) or 'without a digest'}, "
                f"the lock expects {wanted}; the tag moved. To use the locked content: docker pull {wanted}; "
                "otherwise update the lock after checking the new image"
            )
        verified[task.task_id] = wanted
    return verified, unpinned
