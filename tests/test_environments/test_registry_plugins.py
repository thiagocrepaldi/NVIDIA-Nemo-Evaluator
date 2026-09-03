# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for runtime environment/benchmark plugin registration.

Two entry-point groups let installed packages contribute benchmarks without
editing NeMo:

- ``nemo_evaluator.environments`` — a module whose import runs ``@register`` /
  ``@benchmark`` side effects (the counterpart to a model-backend plugin).
- ``nemo_evaluator.benchmark_dirs`` — a package directory of ``.py`` benchmark
  files, each imported via ``load_benchmark_file`` (the counterpart to pointing
  ``--bench`` at every file in a directory).

Built-in names always win; broken plugins are tolerated.
"""

from __future__ import annotations

import importlib.metadata as md

import pytest

from nemo_evaluator.environments import registry as reg


@pytest.fixture(autouse=True)
def _reset_registry():
    saved = dict(reg._REGISTRY)
    saved_flags = (reg._builtins_loaded, reg._plugins_loaded, reg._benchmark_dirs_loaded)
    saved_files = set(reg._loaded_files)
    yield
    reg._REGISTRY.clear()
    reg._REGISTRY.update(saved)
    reg._builtins_loaded, reg._plugins_loaded, reg._benchmark_dirs_loaded = saved_flags
    reg._loaded_files.clear()
    reg._loaded_files.update(saved_files)


def _fake_env_entry_points(monkeypatch, eps):
    def fake(*, group):
        return eps if group == reg.ENVIRONMENT_ENTRY_POINT_GROUP else []

    monkeypatch.setattr(reg._md, "entry_points", fake)


def _fake_dir_entry_points(monkeypatch, eps):
    def fake(*, group):
        return eps if group == reg.BENCHMARK_DIR_ENTRY_POINT_GROUP else []

    monkeypatch.setattr(reg._md, "entry_points", fake)


class _DummyEnv:
    name = "dummy"


def test_environment_plugin_module_import(monkeypatch):
    """An entry point whose load() imports a module that self-registers."""
    marker = {"imported": False}

    def load(self):
        marker["imported"] = True
        reg._REGISTRY["plugin_env"] = _DummyEnv

    ep = md.EntryPoint(name="plugin_env", value="pkg.mod", group=reg.ENVIRONMENT_ENTRY_POINT_GROUP)
    monkeypatch.setattr(md.EntryPoint, "load", load)
    _fake_env_entry_points(monkeypatch, [ep])
    reg._plugins_loaded = False

    names = reg._load_environment_plugins()
    assert marker["imported"] is True
    assert "plugin_env" in names
    assert "plugin_env" in reg._REGISTRY


def test_environment_plugin_class_adopted_by_name(monkeypatch):
    """An entry point resolving to a class is adopted under the entry-point name."""
    ep = md.EntryPoint(name="AdoptedEnv", value="pkg:Cls", group=reg.ENVIRONMENT_ENTRY_POINT_GROUP)
    monkeypatch.setattr(md.EntryPoint, "load", lambda self: _DummyEnv)
    _fake_env_entry_points(monkeypatch, [ep])
    reg._plugins_loaded = False

    reg._load_environment_plugins()
    assert reg._REGISTRY["adoptedenv"] is _DummyEnv


def test_environment_plugin_cannot_override_builtin(monkeypatch):
    reg._REGISTRY["gsm8k"] = object  # stand-in built-in
    protected = reg._REGISTRY["gsm8k"]

    def load(self):
        reg._REGISTRY["gsm8k"] = _DummyEnv  # attempt hijack

    ep = md.EntryPoint(name="gsm8k", value="pkg.mod", group=reg.ENVIRONMENT_ENTRY_POINT_GROUP)
    monkeypatch.setattr(md.EntryPoint, "load", load)
    _fake_env_entry_points(monkeypatch, [ep])
    reg._plugins_loaded = False

    reg._load_environment_plugins()
    assert reg._REGISTRY["gsm8k"] is protected


def test_broken_environment_plugin_is_tolerated(monkeypatch):
    def boom(self):
        raise RuntimeError("bad env plugin")

    ep = md.EntryPoint(name="broken", value="pkg.mod", group=reg.ENVIRONMENT_ENTRY_POINT_GROUP)
    monkeypatch.setattr(md.EntryPoint, "load", boom)
    _fake_env_entry_points(monkeypatch, [ep])
    reg._plugins_loaded = False

    assert reg._load_environment_plugins() == []


def test_benchmark_dir_discovery(monkeypatch, tmp_path):
    """A benchmark_dirs entry point contributes a directory of .py benchmarks."""
    bench_file = tmp_path / "my_bench.py"
    bench_file.write_text(
        "from nemo_evaluator.environments.registry import register\n"
        "class _E:\n"
        "    name = 'from_dir'\n"
        "register('from_dir')(_E)\n"
    )

    ep = md.EntryPoint(name="suite", value="pkg", group=reg.BENCHMARK_DIR_ENTRY_POINT_GROUP)
    monkeypatch.setattr(reg, "_resolve_package_dir", lambda value: tmp_path)
    _fake_dir_entry_points(monkeypatch, [ep])
    reg._benchmark_dirs_loaded = False

    newly = reg.load_plugin_benchmark_dirs()
    assert "from_dir" in newly
    assert "from_dir" in reg._REGISTRY


def test_benchmark_dir_skips_underscore_files(monkeypatch, tmp_path):
    (tmp_path / "_helper.py").write_text("raise RuntimeError('should not import')\n")
    ep = md.EntryPoint(name="suite", value="pkg", group=reg.BENCHMARK_DIR_ENTRY_POINT_GROUP)
    monkeypatch.setattr(reg, "_resolve_package_dir", lambda value: tmp_path)
    _fake_dir_entry_points(monkeypatch, [ep])
    reg._benchmark_dirs_loaded = False

    # No exception → underscore file skipped.
    assert reg.load_plugin_benchmark_dirs() == []


def test_import_environment_modules_bad_name_is_tolerated():
    reg.import_environment_modules(["nemo_evaluator._definitely_not_a_module"])
