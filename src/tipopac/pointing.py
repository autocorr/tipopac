"""Encoder despike for the per-sample pointing in the canonical Dataset.

The VLA encoder stream carries isolated single-bit errors (jumps of
360°/256 up to 360°/8). `despike_encoder` finds them in `zenith_angle` and
`azimuth` against a 5-sample running median and replaces them in time.
The two samples at each end of a scan have no centred window, so they are
tested against, and repaired by, a linear extrapolation from the nearest
good samples inside the scan instead.
"""

from __future__ import annotations

import logging

import numpy as np
import xarray as xr

__all__ = ["despike_encoder"]

_log = logging.getLogger(__name__)

_GLITCH_DEG = 1.0
_WIDTH = 5


def _extrapolate(t: np.ndarray, x: np.ndarray, i: int, j: int, t0: float) -> float:
    """Value at ``t0`` on the line through samples ``i`` and ``j``."""
    return float(x[i] + (x[j] - x[i]) * (t0 - t[i]) / (t[j] - t[i]))


def _repair(t: np.ndarray, x: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Interpolate ``bad`` samples between good ones; extrapolate linearly past the ends."""
    good = np.flatnonzero(~bad)
    out = x.copy()
    out[bad] = np.interp(t[bad], t[good], x[good])
    for k in np.flatnonzero(bad):
        if k < good[0]:
            out[k] = _extrapolate(t, x, good[0], good[1], t[k])
        elif k > good[-1]:
            out[k] = _extrapolate(t, x, good[-2], good[-1], t[k])
    return out


def _despike(
    t: np.ndarray, x: np.ndarray, tol: float = _GLITCH_DEG
) -> tuple[np.ndarray, np.ndarray]:
    """Return the repaired series and the mask of glitched samples."""
    n = x.size
    bad = np.zeros(n, dtype=bool)
    half = _WIDTH // 2
    if n < _WIDTH:
        return x, bad

    r = x - np.median(np.diff(x) / np.diff(t)) * (t - t[0])
    med = np.median(np.lib.stride_tricks.sliding_window_view(r, _WIDTH), axis=1)
    bad[half : n - half] = np.abs(r[half : n - half] - med) > tol

    for k in range(half - 1, -1, -1):
        inner = np.flatnonzero(~bad[k + 1 :])[:2] + k + 1
        if inner.size == 2:
            bad[k] = abs(r[k] - _extrapolate(t, r, inner[0], inner[1], t[k])) > tol
    for k in range(n - half, n):
        inner = np.flatnonzero(~bad[:k])[-2:]
        if inner.size == 2:
            bad[k] = abs(r[k] - _extrapolate(t, r, inner[0], inner[1], t[k])) > tol

    if not bad.any() or (~bad).sum() < 2:
        return x, np.zeros(n, dtype=bool)
    return _repair(t, x, bad), bad


def despike_encoder(ds: xr.Dataset) -> xr.Dataset:
    """Repair single-sample encoder glitches in ``zenith_angle`` and ``azimuth`` in place.

    Works per (scan, antenna) on the samples with a finite ``time_utc`` and
    angle, so the NaN pad and antennas without pointing are untouched.
    Azimuth is unwrapped before the test and the repair is applied as a
    delta, so the stored values stay on the raw encoder branch. The number
    of repaired (scan, antenna, time) samples is stored in
    ``ds.attrs["n_encoder_glitches"]``.
    """
    t_all = ds["time_utc"].values
    za = ds["zenith_angle"].values.astype(np.float64)
    az = ds["azimuth"].values.astype(np.float64)
    glitch = np.zeros(za.shape, dtype=bool)

    for i_scan in range(za.shape[0]):
        t_scan = t_all[i_scan]
        for i_ant in range(za.shape[1]):
            keep = np.isfinite(t_scan) & np.isfinite(za[i_scan, i_ant])
            keep &= np.isfinite(az[i_scan, i_ant])
            t = t_scan[keep]
            za_new, za_bad = _despike(t, za[i_scan, i_ant, keep])
            az_raw = az[i_scan, i_ant, keep]
            az_unwrapped = np.unwrap(az_raw, period=360.0)
            az_new, az_bad = _despike(t, az_unwrapped)
            za[i_scan, i_ant, keep] = za_new
            az[i_scan, i_ant, keep] = az_raw + (az_new - az_unwrapped)
            glitch[i_scan, i_ant, keep] = za_bad | az_bad

    n_glitch = int(glitch.sum())
    ds["zenith_angle"].values[:] = za.astype(np.float32)
    ds["azimuth"].values[:] = az.astype(np.float32)
    ds.attrs["n_encoder_glitches"] = n_glitch
    if n_glitch:
        _log.info("repaired %d encoder glitch samples", n_glitch)
    return ds
