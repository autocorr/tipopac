"""Geometric antenna shadowing from antenna positions and per-sample pointing.

A port of CASA's ``FlagAgentShadow::decideBaselineShadow`` to the victim
frame: antenna *i* is shadowed when another dish *j* sits in front of it
along *i*'s own line of sight, with a projected separation below
``(D_i + D_j) / 2 - tolerance``. When every antenna points the same way
this is CASA's test exactly. The direction is the per-sample encoder
azimuth and elevation, not the FIELD phase centre, which for tipping scans
holds the tip end point mislabelled as J2000.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

__all__ = ["flag_mask", "shadow_mask"]

_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563


def _geodetic(xyz: np.ndarray) -> tuple[float, float]:
    """ITRF metres to WGS84 (lon, lat) in radians (Bowring)."""
    x, y, z = xyz
    e2 = _WGS84_F * (2 - _WGS84_F)
    b = _WGS84_A * (1 - _WGS84_F)
    ep2 = (_WGS84_A**2 - b**2) / b**2
    p = np.hypot(x, y)
    th = np.arctan2(z * _WGS84_A, p * b)
    lat = np.arctan2(z + ep2 * b * np.sin(th) ** 3, p - e2 * _WGS84_A * np.cos(th) ** 3)
    return float(np.arctan2(y, x)), float(lat)


def _enu_basis(ref: np.ndarray) -> np.ndarray:
    """Rows are the east, north, up unit vectors in ITRF at ``ref``."""
    lon, lat = _geodetic(ref)
    sl, cl, sp, cp = np.sin(lon), np.cos(lon), np.sin(lat), np.cos(lat)
    return np.array([[-sl, cl, 0.0], [-sp * cl, -sp * sl, cp], [cp * cl, cp * sl, sp]])


def _local_enu(pos: np.ndarray) -> np.ndarray:
    """Antenna positions in ENU metres about the array centroid."""
    ref = pos.mean(axis=0)
    return (pos - ref) @ _enu_basis(ref).T


def _direction_enu(az: np.ndarray, el: np.ndarray) -> np.ndarray:
    """Unit pointing vectors in ENU, shape ``(..., 3)``; azimuth north through east."""
    ce = np.cos(el)
    return np.stack([np.sin(az) * ce, np.cos(az) * ce, np.sin(el)], axis=-1)


def _pair_geometry(
    pos: np.ndarray, az: np.ndarray, el: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Blocker offset along and across each victim's line of sight, ``(..., victim, blocker)``."""
    enu = _local_enu(pos)
    s = _direction_enu(az, el)
    d = enu[None, :, :] - enu[:, None, :]
    along = np.einsum("...ik,ijk->...ij", s, d)
    across = np.sqrt(np.maximum(np.einsum("ijk,ijk->ij", d, d) - along**2, 0.0))
    return along, across


def shadow_mask(
    pos: np.ndarray,
    diam: np.ndarray,
    az: np.ndarray,
    el: np.ndarray,
    tolerance: float = 0.0,
) -> np.ndarray:
    """Return a bool ``(..., n_ant)`` mask of shadowed antennas.

    ``pos`` is ``(n_ant, 3)`` ITRF metres and ``diam`` ``(n_ant,)`` metres.
    ``az`` and ``el`` are AZELGEO radians of shape ``(..., n_ant)``, one
    direction per antenna. ``tolerance`` is in metres with CASA's sign:
    positive allows that much overlap, negative enlarges the exclusion.
    A NaN direction never shadows its antenna.
    """
    pos = np.asarray(pos, dtype=np.float64)
    diam = np.asarray(diam, dtype=np.float64)
    along, across = _pair_geometry(
        pos, np.asarray(az, dtype=np.float64), np.asarray(el, dtype=np.float64)
    )
    limit = (diam[:, None] + diam[None, :]) / 2.0 - tolerance
    return np.any((along > 0) & (across < limit), axis=-1)


def flag_mask(ds: xr.Dataset, tolerance: float = 0.0) -> xr.DataArray:
    """Return the ``(scan, antenna, time)`` shadow mask for a canonical Dataset.

    Every antenna in ``ds.antenna`` acts as a blocker; the readers keep all
    ANTENNA / ``Antenna.xml`` rows, including dishes without switched power.
    Only the victim's own direction enters the test, so an antenna without
    pointing still blocks its neighbours but is never flagged itself, and
    pad samples are never flagged.
    """
    pos = ds["antenna_position"].transpose("antenna", "xyz").values
    diam = ds["dish_diameter"].values
    za = ds["zenith_angle"].transpose("scan", "time", "antenna").values
    az_deg = ds["azimuth"].transpose("scan", "time", "antenna").values
    el = np.deg2rad(90.0 - za.astype(np.float64))
    az = np.deg2rad(az_deg.astype(np.float64))

    out = np.zeros(el.shape, dtype=bool)
    for i_scan in range(el.shape[0]):
        out[i_scan] = shadow_mask(pos, diam, az[i_scan], el[i_scan], tolerance)

    return xr.DataArray(
        out,
        dims=("scan", "time", "antenna"),
        coords={"scan": ds["scan"], "antenna": ds["antenna"]},
    ).transpose("scan", "antenna", "time")
