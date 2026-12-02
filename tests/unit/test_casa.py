"""Unit tests for tipopac._casa."""

from __future__ import annotations

import os
import sys
from types import ModuleType, SimpleNamespace

import pytest

from tipopac._casa import silence_casa_log


def test_silence_casa_log_configures_casaconfig(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """silence_casa_log routes logfile to os.devnull and disables auto-updates."""
    fake_config = SimpleNamespace(
        logfile="casa.log",
        measures_auto_update=True,
        data_auto_update=True,
    )
    fake_casaconfig = ModuleType("casaconfig")
    fake_casaconfig.config = fake_config  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "casaconfig", fake_casaconfig)

    silence_casa_log()

    assert fake_config.logfile == os.devnull
    assert fake_config.measures_auto_update is False
    assert fake_config.data_auto_update is False


def test_silence_casa_log_noop_when_casaconfig_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """silence_casa_log is a safe no-op if casaconfig cannot be imported."""
    monkeypatch.setitem(sys.modules, "casaconfig", None)

    silence_casa_log()
