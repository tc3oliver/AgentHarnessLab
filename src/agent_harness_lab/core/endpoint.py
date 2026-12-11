"""What the serving endpoint reports about itself, observed once at run start. Best effort, never invented.

Two unauthenticated GET requests, with no headers of ours and no API key: `{base_url}/models` and
`{origin}/version`. An endpoint that needs a key answers 401; that is recorded as unavailable, not worked
around. Only these fields are kept, so nothing else the server says can reach a manifest.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel

from agent_harness_lab.core.config import EvalConfig

TIMEOUT_S = 5.0
MAX_BYTES = 1_000_000

Fetch = Callable[[str], Any]


class ServedModel(BaseModel):
    id: str
    max_model_len: int | None = None
    owned_by: str | None = None
    root: str | None = None


class EndpointInfo(BaseModel):
    probed_at: datetime
    models: str
    """`ok`, or `unavailable: <reason>`."""
    version: str
    served_model: ServedModel | None = None
    """The entry for `inference.served_model` (or the model id); null when the endpoint did not list it."""
    server_version: str | None = None
    tool_calling: dict[str, bool | None] = {}
    """Per harness, the `tool_calling` option of its config; null when the config does not declare it."""


def fetch_json(url: str) -> Any:
    request = urllib.request.Request(url, method="GET")  # noqa: S310 (scheme checked by the config)
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:  # noqa: S310
        return json.loads(response.read(MAX_BYTES))


def _get(fetch: Fetch, url: str) -> tuple[Any, str]:
    try:
        return fetch(url), "ok"
    except urllib.error.HTTPError as exc:
        return None, f"unavailable: HTTP {exc.code}"
    except (OSError, ValueError) as exc:  # URLError and timeouts are OSError; bad JSON is ValueError
        return None, f"unavailable: {type(exc).__name__}"


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def probe_endpoint(config: EvalConfig, fetch: Fetch = fetch_json) -> EndpointInfo | None:
    base = config.inference.base_url
    if base is None:
        return None
    parts = urlsplit(base)
    body, models = _get(fetch, base.rstrip("/") + "/models")
    wanted = config.inference.served_model or config.model.id
    served = None
    if models == "ok":
        entries = body.get("data") if isinstance(body, dict) else None
        found = next((e for e in entries or [] if isinstance(e, dict) and e.get("id") == wanted), None)
        if found is not None:
            served = ServedModel(
                id=wanted,
                max_model_len=_int(found.get("max_model_len")),
                owned_by=_str(found.get("owned_by")),
                root=_str(found.get("root")),
            )
    body, version = _get(fetch, f"{parts.scheme}://{parts.netloc}/version")
    server_version = _str(body.get("version")) if version == "ok" and isinstance(body, dict) else None
    return EndpointInfo(
        probed_at=datetime.now(UTC),
        models=models,
        version=version,
        served_model=served,
        server_version=server_version,
        tool_calling={
            h.name: v if isinstance((v := h.options.get("tool_calling")), bool) else None
            for h in config.harnesses
        },
    )
