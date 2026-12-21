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


def hub_reference(reference: str | None) -> tuple[str, str] | None:
    """(repository, tag) of a tagged Docker Hub reference, else None: another registry, an untagged name or a
    digest reference is not looked up."""
    if reference is None or "@" in reference:
        return None
    repo, _, tag = reference.partition(":")
    if "." in repo.split("/")[0] or not tag:
        return None
    return (repo if "/" in repo else f"library/{repo}"), tag


def registry_digests(reference: str, timeout: float = 20.0) -> list[str] | None:
    """The digest a Docker Hub tag points at now, from the registry (anonymous HEAD, no pull, no credentials).
    `docker build` does not keep its base image in the local store, so the registry is what can be checked."""
    found = hub_reference(reference)
    if found is None:
        return None
    repo, tag = found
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
        if hub_reference(reference) is None:
            raise ConfigError(
                f"task {task.task_id}: base image {reference} is not a tagged Docker Hub reference, which is "
                "all the lock can look up; remove the task from the lock or pin it another way"
            )
        have = None if reference is None else digests(reference)
        if have is None:
            raise ConfigError(
                f"task {task.task_id}: the registry did not answer for {reference} (unreachable or rate "
                f"limited), so the lock cannot be checked"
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


Layers = Callable[[str], list[str] | None]


def locked_layers(locked: str, timeout: float = 30.0) -> list[str] | None:
    """Layer ids (diff_ids) of the linux/amd64 image behind `repo@sha256:...`, from the registry."""
    repo, _, digest = locked.partition("@")
    found = hub_reference(f"{repo}:x")
    if found is None:
        return None
    repo = found[0]

    def get(ref: str, token: str, blob: bool = False) -> dict[str, object]:
        kind = "blobs" if blob else "manifests"
        request = urllib.request.Request(
            f"https://registry-1.docker.io/v2/{repo}/{kind}/{ref}",
            headers={"Authorization": f"Bearer {token}", "Accept": _ACCEPT},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return dict(json.load(response))

    try:
        url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
        with urllib.request.urlopen(url, timeout=timeout) as response:
            token = json.load(response)["token"]
        manifest = get(digest, token)
        if "manifests" in manifest:
            entry = next(
                m for m in manifest["manifests"]  # type: ignore[attr-defined]
                if m["platform"].get("os") == "linux" and m["platform"].get("architecture") == "amd64"
            )  # fmt: skip
            manifest = get(entry["digest"], token)
        config = get(manifest["config"]["digest"], token, blob=True)  # type: ignore[index]
        layers = list(config["rootfs"]["diff_ids"])  # type: ignore[index]
        return layers or None  # an image with no layers locks nothing
    except (OSError, KeyError, ValueError, StopIteration):
        return None


def local_layers(tag: str) -> list[str] | None:
    done = subprocess.run(  # noqa: S603
        ["docker", "image", "inspect", "--format", "{{json .RootFS.Layers}}", tag],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    return json.loads(done.stdout) if done.returncode == 0 else None


def check_built_bases(
    lock: dict[str, str],
    tasks: Sequence[TaskRef],
    tag_of: Callable[[TaskRef], str],
    wanted_layers: Layers = locked_layers,
    have_layers: Layers = local_layers,
) -> dict[str, str]:
    """After the build: the image a task runs on must start with the layers of the locked image. A stale local
    base (built from an older tag, kept under the same name) fails here. The prefix check proves that the
    locked layers are present, in order; it does not prove that nothing sits on top, which is intended: the
    task's Dockerfile and the verifier prep add layers. Returns the confirmed digests."""
    confirmed: dict[str, str] = {}
    for task in tasks:
        locked = lock.get(task.task_id)
        if locked is None:
            continue
        tag = tag_of(task)
        want, have = wanted_layers(locked), have_layers(tag)
        if not want:
            raise ConfigError(
                f"task {task.task_id}: cannot read the layers of {locked} from the registry (unreachable, "
                "rate limited, or an image without layers); each locked task makes several anonymous requests"
            )
        if have is None:
            raise ConfigError(f"task {task.task_id}: base image {tag} was not built; run without --no-build")
        if have[: len(want)] != want:
            raise ConfigError(
                f"task {task.task_id}: {tag} was not built from {locked} (a stale local image); "
                f"remove it with `docker rmi {tag}` and run again"
            )
        confirmed[task.task_id] = locked
    return confirmed
