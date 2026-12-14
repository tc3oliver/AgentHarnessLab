"""Base images that a task builds `FROM` a mutable tag, pinned by digest in a lock file.

The task files stay as published (their hash is part of the benchmark), so the lock does not rewrite the
Dockerfile. It states which content the tag must point at; `check_base_images` refuses to run otherwise.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

import yaml

from agent_harness_lab.dataset.base import TaskRef
from agent_harness_lab.errors import ConfigError

RepoDigests = Callable[[str], list[str] | None]
"""Image reference to the digests of the local image behind it, or None when there is no such image."""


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
    """The image of the first FROM line of the task's Dockerfile."""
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


def check_base_images(
    lock: dict[str, str], tasks: Sequence[TaskRef], digests: RepoDigests = docker_repo_digests
) -> tuple[dict[str, str], list[str]]:
    """The locked digest of each task that is in the lock and matches, and the ids of tasks not in the lock.
    A task whose local image is missing or has another digest raises."""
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
            raise ConfigError(f"task {task.task_id}: base image {reference} is not available locally")
        if wanted not in have:
            raise ConfigError(
                f"task {task.task_id}: {reference} is {', '.join(have) or 'without a digest'}, "
                f"the lock expects {wanted}; the tag moved, remove the local image or update the lock"
            )
        verified[task.task_id] = wanted
    return verified, unpinned
