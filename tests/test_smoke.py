"""Smoke tests for the rsflow package scaffold."""

from types import ModuleType

import rsflow as rf


def test_import_and_version() -> None:
    assert isinstance(rf.__version__, str)
    assert len(rf.__version__.strip()) > 0


def test_submodules_accessible() -> None:
    for submodule in (rf.io, rf.preprocess, rf.ml):
        assert isinstance(submodule, ModuleType)
