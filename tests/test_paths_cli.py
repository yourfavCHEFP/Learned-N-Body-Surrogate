"""Tests for directory-independent paths and the console entry points.

`nbody-report` must work from any directory after `pip install -e .`; these
pin the resolution order and the dispatcher's failure mode.
"""

from __future__ import annotations

import sys

import pytest

from nbody_surrogate import cli, paths


def test_repo_root_contains_pyproject():
    root = paths.repo_root()

    assert root.is_absolute()
    assert (root / "pyproject.toml").is_file()


def test_repo_root_honours_environment_override(monkeypatch, tmp_path):
    monkeypatch.setenv("NBODY_ROOT", str(tmp_path))

    assert paths.repo_root() == tmp_path.resolve()


def test_derived_directories_live_under_the_root():
    root = paths.repo_root()

    assert paths.data_dir() == root / "data"
    assert paths.simulated_dir() == root / "data" / "simulated"
    assert paths.results_dir() == root / "results"
    assert paths.checkpoints_dir() == root / "checkpoints"
    assert paths.milestone_trajectory().name == "milestone_trajectory.npz"


def test_require_returns_existing_path(tmp_path):
    existing = tmp_path / "thing.txt"
    existing.write_text("ok")

    assert paths.require(existing) == existing


def test_require_raises_with_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="run the data target"):
        paths.require(tmp_path / "missing.npz", hint="run the data target")


def test_dispatch_rejects_a_missing_script(tmp_path, monkeypatch):
    monkeypatch.setenv("NBODY_ROOT", str(tmp_path))

    with pytest.raises(SystemExit, match="cannot find"):
        cli._dispatch("does_not_exist.py", [])


def test_dispatch_runs_a_script_and_propagates_exit():
    saved_argv = sys.argv
    try:
        with pytest.raises(SystemExit) as excinfo:
            cli._dispatch("phase1_report.py", ["--help"])
    finally:
        sys.argv = saved_argv

    assert excinfo.value.code == 0


def test_main_sim_is_callable():
    assert callable(cli.main_sim)
    assert callable(cli.main_report)
