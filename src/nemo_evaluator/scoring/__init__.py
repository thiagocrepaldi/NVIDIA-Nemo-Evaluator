# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Scoring: all scorer implementations and utilities.

Scorers are functions ``(ScorerInput) -> dict`` used by benchmarks.
Look up scorers by name via :func:`get_scorer`.
"""

from __future__ import annotations

import importlib
import importlib.metadata as _md
import logging
from collections.abc import Callable

from nemo_evaluator.scoring.code_execution import code_sandbox, code_sandbox_async
from nemo_evaluator.scoring.json_schema import extract_json, validate_json_schema
from nemo_evaluator.scoring.judge import (
    JudgeScoringConfig,
    build_judge_prompt,
    judge_score,
    needs_judge,
    parse_judge_response,
)
from nemo_evaluator.scoring.pattern import answer_line, multichoice_regex, numeric_match
from nemo_evaluator.scoring.text import exact_match, extract_mcq_letter, fuzzy_match
from nemo_evaluator.scoring.types import ScorerInput

logger = logging.getLogger(__name__)

Scorer = Callable[[ScorerInput], dict]

#: Entry-point group external packages use to advertise scorers. A distribution
#: declares, in its ``pyproject.toml``::
#:
#:     [project.entry-points."nemo_evaluator.scorers"]
#:     my_scorer = "my_pkg.scoring:my_scorer"
#:
#: and the scorer becomes available by name after the package is installed.
SCORER_ENTRY_POINT_GROUP = "nemo_evaluator.scorers"

_SCORER_REGISTRY: dict[str, Scorer] = {
    "exact_match": exact_match,
    "fuzzy_match": fuzzy_match,
    "multichoice_regex": multichoice_regex,
    "mcq_extract": lambda s: _mcq_extract(s),
    "answer_line": answer_line,
    "numeric_match": numeric_match,
}

# Names of the built-ins above: built-ins always win over plugins on collision.
_BUILTIN_SCORERS = frozenset(_SCORER_REGISTRY)
_plugins_loaded = False


def _mcq_extract(sample: ScorerInput) -> dict:
    extracted = extract_mcq_letter(sample.response)
    correct = extracted.upper() == str(sample.target).strip().upper()
    return {"correct": correct, "extracted": extracted}


def register_scorer(name: str) -> Callable[[Scorer], Scorer]:
    """Register a scorer function under ``name``.

    Use as a decorator on a ``(ScorerInput) -> dict`` callable::

        @register_scorer("my_scorer")
        def my_scorer(sample: ScorerInput) -> dict:
            return {"correct": sample.response.strip() == sample.target}

    Registration is a plain in-process side effect, so this works both for
    first-party scorers and for external packages loaded via the
    ``nemo_evaluator.scorers`` entry-point group or an explicit import.

    A built-in scorer name cannot be overridden (raises ``ValueError``); this
    keeps benchmark configs deterministic regardless of what is installed.
    """

    def wrapper(fn: Scorer) -> Scorer:
        if name in _BUILTIN_SCORERS:
            raise ValueError(f"Cannot override built-in scorer {name!r}.")
        if name in _SCORER_REGISTRY and _SCORER_REGISTRY[name] is not fn:
            logger.warning("Scorer %r is already registered; overwriting.", name)
        _SCORER_REGISTRY[name] = fn
        return fn

    return wrapper


def load_scorer_plugins() -> list[str]:
    """Discover scorers advertised via the ``nemo_evaluator.scorers`` entry-point group.

    Scans installed distributions and imports each advertised target so its
    ``@register_scorer`` side effect runs. Runs at most once per process. A
    single broken plugin is logged and skipped rather than breaking discovery
    for the rest. Built-in names are never overridden.

    Returns the list of scorer names newly registered from plugins.
    """
    global _plugins_loaded
    if _plugins_loaded:
        return []
    _plugins_loaded = True

    try:
        entry_points = _md.entry_points(group=SCORER_ENTRY_POINT_GROUP)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Failed to read entry points for %r: %s", SCORER_ENTRY_POINT_GROUP, exc)
        return []

    discovered: list[str] = []
    for ep in entry_points:
        if ep.name in _BUILTIN_SCORERS:
            logger.debug("Scorer plugin %r ignored; a built-in owns that name.", ep.name)
            continue
        try:
            scorer = ep.load()
        except Exception as exc:  # noqa: BLE001 - one bad plugin must not abort discovery
            logger.warning("Failed to load scorer plugin %r: %s", ep.name, exc)
            continue
        # An entry point may point either at a decorated function (already
        # registered by import side effect) or at a bare callable we adopt here.
        if ep.name not in _SCORER_REGISTRY:
            _SCORER_REGISTRY[ep.name] = scorer
        discovered.append(ep.name)

    if discovered:
        logger.info("Registered %d scorer plugin(s): %s", len(discovered), ", ".join(discovered))
    return discovered


def import_scorer_modules(module_names: list[str] | None) -> None:
    """Import modules by name so their ``@register_scorer`` decorators run.

    The explicit escape hatch for scorers not installed as entry-point plugins
    (e.g. a local module during development). A failed import is logged and
    skipped rather than raised, so a typo does not abort a run.
    """
    if not module_names:
        return
    for name in module_names:
        name = name.strip()
        if not name:
            continue
        try:
            importlib.import_module(name)
            logger.info("Imported scorer module %r.", name)
        except Exception as exc:  # noqa: BLE001 - tolerate bad module names
            logger.warning("Failed to import scorer module %r: %s", name, exc)


def get_scorer(name: str) -> Scorer:
    """Look up a scorer by name. Raises KeyError if unknown.

    Entry-point plugins are discovered lazily on first lookup, so an installed
    plugin resolves without any explicit wiring.
    """
    if name not in _SCORER_REGISTRY:
        load_scorer_plugins()
    if name not in _SCORER_REGISTRY:
        raise KeyError(f"Unknown scorer {name!r}. Available: {sorted(_SCORER_REGISTRY)}")
    return _SCORER_REGISTRY[name]


def list_scorers() -> list[str]:
    """Return sorted list of registered scorer names, including installed plugins."""
    load_scorer_plugins()
    return sorted(_SCORER_REGISTRY)


__all__ = [
    "ScorerInput",
    "get_scorer",
    "list_scorers",
    # Plugin registration
    "register_scorer",
    "load_scorer_plugins",
    "import_scorer_modules",
    "SCORER_ENTRY_POINT_GROUP",
    # Text
    "exact_match",
    "fuzzy_match",
    "extract_mcq_letter",
    # Pattern
    "multichoice_regex",
    "answer_line",
    "numeric_match",
    # Sandbox
    "code_sandbox",
    "code_sandbox_async",
    # Judge
    "needs_judge",
    "JudgeScoringConfig",
    "build_judge_prompt",
    "parse_judge_response",
    "judge_score",
    # JSON
    "extract_json",
    "validate_json_schema",
]
