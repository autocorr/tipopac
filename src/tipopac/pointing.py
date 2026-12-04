"""Encoder despike and drive detection for the per-sample pointing in the canonical Dataset.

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

__all__ = ["despike_encoder", "drive_mask"]

_log = logging.getLogger(__name__)

_GLITCH_DEG = 1.0
_WIDTH = 5
_DRIVE_MIN_RATE_DEG_S = 0.2
_DRIVE_MIN_RUN = 3
_DRIVE_MIN_TRAVEL_DEG = 2.0
_DRIVE_TIME_TOL_S = 1e-3


def _anchor_pair(
    t: np.ndarray, candidates: np.ndarray, *, from_end: bool = False
) -> tuple[int, int] | None:
    """Pick two candidate indices with distinct timestamps nearest an edge."""
    if candidates.size < 2:
        return None
    if not from_end:
        i = int(candidates[0])
        for idx in candidates[1:]:
            j = int(idx)
            if t[j] != t[i]:
                return i, j
        return None
    j = int(candidates[-1])
    for idx in candidates[-2::-1]:
        i = int(idx)
        if t[i] != t[j]:
            return i, j
    return None


def _extrapolate(t: np.ndarray, x: np.ndarray, i: int, j: int, t0: float) -> float:
    """Value at ``t0`` on the line through samples ``i`` and ``j``."""
    dt = t[j] - t[i]
    if dt == 0.0:
        return float(x[i])
    return float(x[i] + (x[j] - x[i]) * (t0 - t[i]) / dt)


def _repair(t: np.ndarray, x: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Interpolate ``bad`` samples between good ones; extrapolate linearly past the ends."""
    good = np.flatnonzero(~bad)
    out = x.copy()
    out[bad] = np.interp(t[bad], t[good], x[good])
    lead_pair = _anchor_pair(t, good, from_end=False)
    trail_pair = _anchor_pair(t, good, from_end=True)
    for k in np.flatnonzero(bad):
        if k < good[0]:
            out[k] = (
                _extrapolate(t, x, lead_pair[0], lead_pair[1], float(t[k]))
                if lead_pair is not None
                else float(x[good[0]])
            )
        elif k > good[-1]:
            out[k] = (
                _extrapolate(t, x, trail_pair[0], trail_pair[1], float(t[k]))
                if trail_pair is not None
                else float(x[good[-1]])
            )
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

    dt = np.diff(t)
    pos = dt > 0.0
    slope = float(np.median(np.diff(x)[pos] / dt[pos])) if pos.any() else 0.0
    r = x - slope * (t - t[0])
    med = np.median(np.lib.stride_tricks.sliding_window_view(r, _WIDTH), axis=1)
    bad[half : n - half] = np.abs(r[half : n - half] - med) > tol

    for k in range(half - 1, -1, -1):
        inner = np.flatnonzero(~bad[k + 1 :]) + k + 1
        pair = _anchor_pair(t, inner, from_end=False)
        if pair is not None:
            bad[k] = abs(r[k] - _extrapolate(t, r, pair[0], pair[1], float(t[k]))) > tol
        elif inner.size > 0:
            bad[k] = abs(r[k] - float(r[inner[0]])) > tol
    for k in range(n - half, n):
        inner = np.flatnonzero(~bad[:k])
        pair = _anchor_pair(t, inner, from_end=True)
        if pair is not None:
            bad[k] = abs(r[k] - _extrapolate(t, r, pair[0], pair[1], float(t[k]))) > tol
        elif inner.size > 0:
            bad[k] = abs(r[k] - float(r[inner[-1]])) > tol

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


def _drive_span(t: np.ndarray, el: np.ndarray) -> tuple[int, int] | None:
    """First and last index of the dominant same-direction elevation drive."""
    if t.size < 2:
        return None
    dt = np.diff(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(dt > 0.0, np.diff(el) / dt, 0.0)

    runs: list[list] = []
    for sign in (1, -1):
        moving = np.zeros(t.size, dtype=bool)
        moving[1:] = rate * sign >= _DRIVE_MIN_RATE_DEG_S
        edges = np.diff(np.concatenate(([0], moving.astype(np.int8), [0])))
        starts = np.flatnonzero(edges == 1)
        stops = np.flatnonzero(edges == -1)
        long = stops - starts >= _DRIVE_MIN_RUN
        for start, stop in zip(starts[long], stops[long], strict=True):
            s_i, e_i = int(start), int(stop)
            runs.append([s_i, e_i, sign, float(abs(el[e_i - 1] - el[s_i - 1]))])
    if not runs:
        return None
    runs.sort(key=lambda r: r[0])

    segs: list[list] = []
    for run in runs:
        if segs and run[2] == segs[-1][2]:
            segs[-1][1] = run[1]
            segs[-1][3] += run[3]
        else:
            segs.append(run)
    i = 1
    while i < len(segs) - 1:
        if segs[i][3] < _DRIVE_MIN_TRAVEL_DEG and segs[i - 1][2] == segs[i + 1][2]:
            segs[i - 1][1] = segs[i + 1][1]
            segs[i - 1][3] += segs[i + 1][3]
            del segs[i : i + 2]
        else:
            i += 1

    start, stop, _, travel = max(segs, key=lambda g: (g[3], g[1] - g[0]))
    if travel < min(_DRIVE_MIN_TRAVEL_DEG, 0.5 * float(np.ptp(el))):
        return None
    return start, stop - 1


def drive_mask(ds: xr.Dataset, settle_s: float) -> xr.DataArray:
    """Return the ``(scan, antenna, time)`` mask of samples outside the settled elevation drive.

    Per (scan, antenna), the drive is the same-direction segment of moving
    runs with the largest elevation travel; reversals of less than
    `_DRIVE_MIN_TRAVEL_DEG` inside it are bridged. Samples before onset +
    ``settle_s`` and after the drive end are flagged. A (scan, antenna)
    whose drive travels less than min(`_DRIVE_MIN_TRAVEL_DEG`, half the
    elevation range) and the NaN pad are never flagged.
    """
    t_all = ds["time_utc"].transpose("scan", "time").values.astype(np.float64)
    za = ds["zenith_angle"].transpose("scan", "antenna", "time").values
    out = np.zeros(za.shape, dtype=bool)

    for i_scan in range(za.shape[0]):
        t_scan = t_all[i_scan]
        for i_ant in range(za.shape[1]):
            keep = np.flatnonzero(np.isfinite(t_scan) & np.isfinite(za[i_scan, i_ant]))
            t = t_scan[keep]
            span = _drive_span(t, 90.0 - za[i_scan, i_ant, keep].astype(np.float64))
            if span is None:
                continue
            onset, end = span
            settled = t[onset] + settle_s - _DRIVE_TIME_TOL_S
            out[i_scan, i_ant, keep] = (t < settled) | (t > t[end])

    return xr.DataArray(
        out,
        dims=("scan", "antenna", "time"),
        coords={"scan": ds["scan"], "antenna": ds["antenna"]},
    )
