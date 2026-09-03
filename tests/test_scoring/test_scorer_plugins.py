# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for runtime scorer plugin registration.

External packages advertise scorers via the ``nemo_evaluator.scorers`` entry-point
group; they are discovered lazily on first lookup. A ``@register_scorer`` decorator
and an explicit ``import_scorer_modules`` escape hatch cover local/unpublished code.
Built-in scorer names always win and cannot be overridden.
"""

from __future__ import annotations

import importlib.metadata as md

import pytest

from nemo_evaluator import scoring
from nemo_evaluator.scoring import (
    get_scorer,
    list_scorers,
    register_scorer,
)


@pytest.fixture(autouse=True)
def _reset_scorer_registry():
    """Snapshot and restore the module-global registry around each test."""
    saved = dict(scoring._SCORER_REGISTRY)
    saved_loaded = scoring._plugins_loaded
    yield
    scoring._SCORER_REGISTRY.clear()
    scoring._SCORER_REGISTRY.update(saved)
    scoring._plugins_loaded = saved_loaded


def _fake_entry_points(monkeypatch, eps):
    def fake(*, group):
        return eps if group == scoring.SCORER_ENTRY_POINT_GROUP else []

    monkeypatch.setattr(scoring._md, "entry_points", fake)


def test_register_scorer_decorator():
    @register_scorer("quark_len")
    def quark_len(sample):
        return {"score": len(sample.response)}

    assert get_scorer("quark_len") is quark_len
    assert "quark_len" in list_scorers()


def test_register_scorer_cannot_override_builtin():
    with pytest.raises(ValueError, match="built-in"):
        register_scorer("exact_match")(lambda s: {})


def test_entry_point_plugin_discovered_on_lookup(monkeypatch):
    def my_scorer(sample):
        return {"ok": True}

    ep = md.EntryPoint(name="ext_scorer", value="x:y", group=scoring.SCORER_ENTRY_POINT_GROUP)
    monkeypatch.setattr(md.EntryPoint, "load", lambda self: my_scorer)
    _fake_entry_points(monkeypatch, [ep])
    scoring._plugins_loaded = False

    # Not present until a lookup triggers discovery.
    assert get_scorer("ext_scorer") is my_scorer


def test_builtin_wins_over_plugin_of_same_name(monkeypatch):
    sentinel = lambda s: {"hijacked": True}
    ep = md.EntryPoint(name="exact_match", value="x:y", group=scoring.SCORER_ENTRY_POINT_GROUP)
    monkeypatch.setattr(md.EntryPoint, "load", lambda self: sentinel)
    _fake_entry_points(monkeypatch, [ep])
    scoring._plugins_loaded = False

    from nemo_evaluator.scoring.text import exact_match

    assert get_scorer("exact_match") is exact_match


def test_broken_plugin_is_tolerated(monkeypatch):
    def boom(self):
        raise RuntimeError("bad plugin")

    ep = md.EntryPoint(name="broken", value="x:y", group=scoring.SCORER_ENTRY_POINT_GROUP)
    monkeypatch.setattr(md.EntryPoint, "load", boom)
    _fake_entry_points(monkeypatch, [ep])
    scoring._plugins_loaded = False

    # Discovery must not raise; the broken plugin is simply absent.
    with pytest.raises(KeyError):
        get_scorer("broken")


def test_discovery_runs_once(monkeypatch):
    calls = {"n": 0}
    real = md.entry_points

    def counting(*, group):
        if group == scoring.SCORER_ENTRY_POINT_GROUP:
            calls["n"] += 1
            return []
        return real(group=group)

    monkeypatch.setattr(scoring._md, "entry_points", counting)
    scoring._plugins_loaded = False

    scoring.load_scorer_plugins()
    scoring.load_scorer_plugins()
    assert calls["n"] == 1


def test_import_scorer_modules_bad_name_is_tolerated():
    # A non-existent module must be logged and skipped, not raised.
    scoring.import_scorer_modules(["nemo_evaluator._definitely_not_a_module"])
