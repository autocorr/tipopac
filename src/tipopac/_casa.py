"""Deferred `casatools` import with its per-process log file suppressed."""

from __future__ import annotations

import os
from types import ModuleType


def silence_casa_log() -> None:
    """Route the CASA log sink to os.devnull and disable auto-updates.

    Call before importing ``casatools``. ``casatools`` opens
    ``casa-<timestamp>.log`` in the working directory at import time;
    leaving ``logfile`` unset (``None``) also drops the file, but then
    ``casaconfig``'s start-up messages go to the terminal instead.
    Disabling ``measures_auto_update`` and ``data_auto_update`` avoids
    import-time update failures in read-only or HPC environments where
    ``~/.casa/data`` is shared or non-writable. No-op if ``casaconfig``
    is not installed.
    """
    try:
        from casaconfig import config
    except ImportError:
        return

    config.logfile = os.devnull  # ty: ignore[unresolved-attribute]
    config.measures_auto_update = False  # ty: ignore[unresolved-attribute]
    config.data_auto_update = False  # ty: ignore[unresolved-attribute]


def import_casatools() -> ModuleType:
    """Return the `casatools` module, imported without creating a log file."""
    silence_casa_log()
    import casatools

    return casatools
