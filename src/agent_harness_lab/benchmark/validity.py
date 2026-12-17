"""Validity check for SWE-bench style tasks: a FAIL_TO_PASS test that only the gold patch defines."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any


def _normal(text: str) -> str:
    return re.sub(r"[\s_\-]+", " ", text.lower())


def _leaf(identifier: str) -> str | None:
    """The last meaningful name of a test identifier (`path:line  Scenario: x`, `a > b`, `A#b`, `a::b`)."""
    identifier = re.sub(r"^\S+:\d+\s+", "", identifier)
    parts = [p.strip() for p in re.split(r" > |#|::|[()/]", identifier) if len(p.strip()) >= 6]
    return parts[-1] if parts else None


def _added(patch: str) -> str:
    return "\n".join(
        line[1:] for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")
    )


def gold_only_tests(config: Mapping[str, Any]) -> list[str]:
    """FAIL_TO_PASS identifiers whose name is added by the gold patch and absent from the test patch.

    An agent can only pass such a test by guessing its name. PASS_TO_PASS tests already exist before the fix,
    so they are not checked. Identifiers whose name appears in neither patch (derived names) are not flagged.
    """
    tests, gold = _normal(config["test_patch"]), _normal(_added(config["patch"]))
    found = []
    for identifier in config["FAIL_TO_PASS"]:
        leaf = _leaf(identifier)
        if leaf and _normal(leaf) not in tests and _normal(leaf) in gold:
            found.append(identifier)
    return found
