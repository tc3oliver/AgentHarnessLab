"""Validity check for SWE-bench style tasks: a FAIL_TO_PASS test that only the gold patch defines.

A heuristic on test names: it finds tests whose name is added by the gold patch, not every invalid task.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

MIN_LEAF = 4
"""Names shorter than this say too little to judge; they are not checked."""


def _normal(text: str) -> str:
    return re.sub(r"[\s_\-]+", " ", text.lower())


def leaf(identifier: str) -> str | None:
    """The test's own name inside a FAIL_TO_PASS identifier, or None when there is too little of it.

    Handles `path:line  Scenario: x`, `suite > case`, `Class#method`, `a::b`, Go subtests `TestA/sub_case`,
    JUnit `method(Class)` and parametrized `name[param]` / `name with data set "x"`.
    """
    name = re.sub(r"^\S+:\d+\s+", "", identifier.strip())
    name = re.sub(r"""\s+with data set\s+(".*"|'.*')$""", "", name)
    name = re.sub(r"\[[^\]]*\]$", "", name)
    if match := re.fullmatch(r"(.+?)\([\w.$]+\)", name):
        name = match[1]
    name = re.split(r" > |#|::", name)[-1].strip()
    if not re.search(r"\s", name):
        name = name.rsplit("/", 1)[-1]
    return name if len(name) >= MIN_LEAF else None


def _added(patch: str) -> str:
    return "\n".join(
        line[1:] for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")
    )


def _contains(text: str, name: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) is not None


def gold_only_tests(config: Mapping[str, Any]) -> list[str]:
    """FAIL_TO_PASS identifiers whose name is added by the gold patch and absent from the test patch.

    An agent can only pass such a test by guessing its name. PASS_TO_PASS tests already exist before the fix,
    so they are not checked. Names are matched as whole words after folding case, spaces, `_` and `-`.
    Limits: an identifier whose name appears in neither patch (derived names) is not flagged, and a name that
    a non-test line the gold patch adds (a changelog, a comment) also contains is flagged although the test
    exists elsewhere. A camelCase name (`testFunctionPrefix`) does not match the words of the identifier
    (`Function prefix`), and nested brackets (`name[a[0]]`) are not stripped from parametrized ids: both are
    false negatives or unchecked names, never a reason to drop a task.
    """
    tests, gold = _normal(config["test_patch"]), _normal(_added(config["patch"]))
    found = []
    for identifier in config["FAIL_TO_PASS"]:
        name = leaf(identifier)
        if name and not _contains(tests, _normal(name)) and _contains(gold, _normal(name)):
            found.append(identifier)
    return found
