"""Cloud-contamination diagnostics (design.md §6.2). Report-only."""

from __future__ import annotations

import logging

import numpy as np
import xarray as xr

from tipopac.anchor import anchor_pwv
from tipopac.atmgrid import PwvGrid
from tipopac.schema import antenna_weighted_tau, inverse_variance_mean

__all__ = [
    "attach_cloud_diagnostics",
    "kaq_implied_pwv",
    "kaq_pwv_excess",
    "tau_residual_frac",
    "tau_residual_stats",
]

_log = logging.getLogger(__name__)

CLOUD_BANDS: tuple[str, ...] = ("K", "Ka", "Q")
DRY_BANDS: tuple[str, ...] = ("Ka", "Q")
MIN_SCATTER_SCANS: int = 4
TAU_RESID_RMS_MAX: float = 0.06
KAQ_PWV_MAX_MM: float = 30.0
KAQ_PWV_EXCESS_MAX_MM: float = 10.0


def _band_tau(ds: xr.Dataset, bands: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Antenna-weighted ``(tau, err)`` over ``fit_success`` cells, NaN outside *bands*."""
    tau, err = antenna_weighted_tau(ds, only_success=True)
    keep = np.isin(ds["band"].values.astype(str), bands)
    return np.where(keep, tau.values, np.nan), np.where(keep, err.values, np.nan)


def tau_residual_frac(ds: xr.Dataset) -> xr.DataArray:
    """Per-scan weighted mean of ``τ/τ_am − 1`` over K/Ka/Q spws."""
    tau, err = _band_tau(ds, CLOUD_BANDS)
    freq = ds["frequency"].values.astype(np.float64)
    grid = ds["am_freq_grid"].values
    am_tau = ds["am_tau"].values
    model = np.stack(
        [np.interp(freq, grid, am_tau[g]) for g in ds["scan_group"].values]
    )
    model = np.where(model > 0.0, model, np.nan)
    dims = ("scan", "spw")
    mean, _ = inverse_variance_mean(
        xr.DataArray(tau / model - 1.0, dims=dims),
        xr.DataArray(err / model, dims=dims),
        dim="spw",
    )
    return mean.assign_coords(scan=ds["scan"])


def tau_residual_stats(
    ds: xr.Dataset, resid: xr.DataArray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-group RMS and mean of *resid* over scans; NaN below ``MIN_SCATTER_SCANS``."""
    n_group = ds.sizes["group"]
    rms = np.full(n_group, np.nan)
    mean = np.full(n_group, np.nan)
    for k in range(n_group):
        v = resid.values[ds["scan_group"].values == k]
        v = v[np.isfinite(v)]
        if v.size >= MIN_SCATTER_SCANS:
            rms[k] = np.sqrt(np.mean(v**2))
            mean[k] = np.mean(v)
    return rms, mean


def kaq_implied_pwv(
    ds: xr.Dataset, grids: dict[int, PwvGrid], freqs_Hz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-scan PWV implied by the Ka/Q opacities alone."""
    tau, err = _band_tau(ds, DRY_BANDS)
    n_scan = tau.shape[0]
    pwv = np.full(n_scan, np.nan)
    pwv_err = np.full(n_scan, np.nan)
    for i in range(n_scan):
        if i not in grids or not np.isfinite(tau[i]).any():
            continue
        p, e = anchor_pwv(
            tau[i][None, None, :],
            err[i][None, None, :],
            {0: grids[i]},
            freqs_Hz,
            bands=ds["band"].values,
        )
        pwv[i], pwv_err[i] = p[0], e[0]
    return pwv, pwv_err


def attach_cloud_diagnostics(
    ds: xr.Dataset, grids: dict[int, PwvGrid], freqs_Hz: np.ndarray
) -> None:
    """Write the cloud diagnostics and ``cloud_suspect(group)`` to *ds*."""
    resid = tau_residual_frac(ds)
    rms, mean = tau_residual_stats(ds, resid)
    pwv, pwv_err = kaq_implied_pwv(ds, grids, freqs_Hz)
    excess = kaq_pwv_excess(ds, pwv)
    scan_group = ds["scan_group"].values
    n_group = rms.size
    scatter = rms > TAU_RESID_RMS_MAX
    wet = np.array(
        [np.any(pwv[scan_group == k] > KAQ_PWV_MAX_MM) for k in range(n_group)]
    )
    over = np.array(
        [
            np.any(excess[scan_group == k] > KAQ_PWV_EXCESS_MAX_MM)
            for k in range(n_group)
        ]
    )
    suspect = scatter | wet | over
    ds["tau_resid_frac"] = (("scan",), resid.values.astype(np.float32))
    ds["tau_resid_rms"] = (("group",), rms.astype(np.float32))
    ds["tau_resid_mean"] = (("group",), mean.astype(np.float32))
    ds["pwv_kaq"] = (("scan",), pwv.astype(np.float32))
    ds["pwv_kaq_err"] = (("scan",), pwv_err.astype(np.float32))
    ds["pwv_kaq_excess"] = (("scan",), excess.astype(np.float32))
    ds["cloud_suspect"] = (("group",), suspect)
    for k in np.flatnonzero(suspect):
        tests = [
            name
            for name, hit in (
                ("τ scatter", scatter[k]),
                ("Ka/Q PWV", wet[k]),
                ("Ka/Q PWV − HRRR", over[k]),
            )
            if hit
        ]
        _log.warning("group %d: possible cloud contamination (%s)", k, ", ".join(tests))


def kaq_pwv_excess(ds: xr.Dataset, pwv_kaq: np.ndarray) -> np.ndarray:
    """Ka/Q-implied PWV minus the HRRR profile PWV; NaN without an HRRR profile."""
    if ds.attrs.get("atm_profile_source") != "open_meteo" or "pwv_model" not in ds:
        return np.full(pwv_kaq.shape, np.nan)
    return pwv_kaq - ds["pwv_model"].values.astype(np.float64)
