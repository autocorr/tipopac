"""PDIF compression fix: per-tip power-law correction of the switched difference (design.md §5.2a).

The switched difference D compresses as a power law in the switched sum S,
``D ∝ S^(−β)``, while S stays linear. Per (scan, antenna, spw, pol), β is the
σ-weighted slope of ``ln(D/D_ref)`` on ``ln(S/S_ref)`` over the tip's own
unflagged samples, gated, with a band-class prior as the fallback. Tsys is then
formed from ``D′ = D·(S/S_ref)^β``. The references are the medians over the
lowest-airmass quarter of the tip, so the correction is the identity there; the
absolute zero-compression level is not observable from tips.

``CHI2_REF`` is the archive median χ²/dof per band over the cells that pass
the sample and span gates, and ``PRIOR`` the archive median per-tip β per
(band class, feed) over the cells that also pass the χ² gate. Both come from
this estimator on the Ku–Q archive and the C/X wide executions, with
pre-drive and settle samples flagged.
"""

from __future__ import annotations

import json

import numpy as np
import xarray as xr

from tipopac.physics import ZENITH_MAX_DEG
from tipopac.schema import apply_flags

__all__ = [
    "CHI2_REF",
    "COMPRESSION_FIX_NAME",
    "MAX_BETA_DEV",
    "MAX_CHI2_FACTOR",
    "MIN_CHI2_CELLS",
    "MIN_SAMPLES",
    "MIN_SPAN",
    "NO_BETA_REASONS",
    "PRIOR",
    "applied_beta",
    "apply_compression",
    "band_class",
    "compression_gates_json",
    "fit_compression",
    "prior_beta",
]

COMPRESSION_FIX_NAME: str = "tip_v1"

MIN_SAMPLES: int = 20
MIN_SPAN: float = 0.05
MAX_CHI2_FACTOR: float = 3.0
MIN_CHI2_CELLS: int = 50
MAX_BETA_DEV: float = 0.20
NO_BETA_REASONS: tuple[str, ...] = ("no_prior", "no_data")

PRIOR: dict[tuple[str, str], float] = {
    ("C", "R"): 0.0671,
    ("C", "L"): 0.0692,
    ("X", "R"): 0.0318,
    ("X", "L"): 0.0358,
    ("Ku", "R"): 0.0315,
    ("Ku", "L"): 0.0376,
    ("K-wing", "R"): 0.0653,
    ("K-wing", "L"): 0.0763,
    ("K-line", "R"): 0.0656,
    ("K-line", "L"): 0.0835,
    ("Ka", "R"): 0.0436,
    ("Ka", "L"): 0.0539,
    ("Q-low", "R"): 0.0386,
    ("Q-low", "L"): 0.0551,
    ("Q-wing", "R"): 0.0702,
    ("Q-wing", "L"): 0.0933,
}
CHI2_REF: dict[str, float] = {
    "C": 3.31,
    "X": 2.51,
    "Ku": 1.61,
    "K": 1.42,
    "Ka": 1.60,
    "Q": 1.43,
}

_K_LINE_GHZ: tuple[float, float] = (21.5, 23.5)
_Q_WING_GHZ: float = 45.0


def band_class(band: str, freq_Hz: float) -> str:
    """Prior class of one spw: the band label, with K split at the line and Q at 45 GHz."""
    nu = freq_Hz / 1e9
    if band == "K":
        return "K-line" if _K_LINE_GHZ[0] <= nu <= _K_LINE_GHZ[1] else "K-wing"
    if band == "Q":
        return "Q-wing" if nu >= _Q_WING_GHZ else "Q-low"
    return band


def prior_beta(ds: xr.Dataset) -> xr.DataArray:
    """Prior β per (spw, polarization), NaN where the band class has none."""
    classes = [
        band_class(str(b), float(f))
        for b, f in zip(ds.coords["band"].values, ds.coords["frequency"].values)
    ]
    pols = [str(p) for p in ds.coords["polarization"].values]
    prior = [[PRIOR.get((c, p), np.nan) for p in pols] for c in classes]
    return xr.DataArray(
        np.array(prior, dtype=np.float64),
        dims=("spw", "polarization"),
        coords={
            "spw": ds.coords["spw"],
            "polarization": ds.coords["polarization"],
            "band_class": ("spw", classes),
        },
    )


def applied_beta(ds: xr.Dataset) -> xr.Dataset:
    """Applied ``beta`` (NaN where none was), whether it was ``fitted`` per tip, and the ``prior``."""
    reason = ds["compression_reason"]
    return xr.Dataset(
        {
            "beta": ds["compression_beta"].where(~reason.isin(NO_BETA_REASONS)),
            "fitted": reason == "ok",
            "prior": prior_beta(ds),
        }
    )


def compression_gates_json() -> str:
    """Gate thresholds, prior and χ² references as a JSON string for the provenance attr."""
    return json.dumps(
        {
            "min_samples": MIN_SAMPLES,
            "min_span": MIN_SPAN,
            "max_chi2_factor": MAX_CHI2_FACTOR,
            "min_chi2_cells": MIN_CHI2_CELLS,
            "max_beta_dev": MAX_BETA_DEV,
            "prior": {f"{c}/{p}": v for (c, p), v in PRIOR.items()},
            "chi2_ref": CHI2_REF,
        }
    )


def _cell_sums(
    S: np.ndarray, D: np.ndarray, X: np.ndarray, w: np.ndarray
) -> dict[str, np.ndarray]:
    """Reference, WLS slope and χ²/dof per cell over the time axis; NaN marks an invalid sample."""
    valid = np.isfinite(S) & np.isfinite(D) & np.isfinite(X) & np.isfinite(w)
    n = valid.sum(axis=-1)
    has = n > 0
    Xv = np.where(valid, X, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        q25 = np.full(n.shape, np.nan)
        q25[has] = np.nanquantile(Xv[has], 0.25, axis=-1)
        lo = valid & (Xv <= q25[..., None])
        s_ref = np.full(n.shape, np.nan)
        d_ref = np.full(n.shape, np.nan)
        s_ref[has] = np.nanmedian(np.where(lo, S, np.nan)[has], axis=-1)
        d_ref[has] = np.nanmedian(np.where(lo, D, np.nan)[has], axis=-1)
        x = np.where(valid, np.log(S / s_ref[..., None]), 0.0)
        y = np.where(valid, np.log(D / d_ref[..., None]), 0.0)
        wv = np.where(valid, w, 0.0)
        sw = wv.sum(axis=-1)
        xm = (wv * x).sum(axis=-1) / sw
        ym = (wv * y).sum(axis=-1) / sw
        dx = np.where(valid, x - xm[..., None], 0.0)
        dy = np.where(valid, y - ym[..., None], 0.0)
        sxx = (wv * dx * dx).sum(axis=-1)
        slope = (wv * dx * dy).sum(axis=-1) / sxx
        r = dy - slope[..., None] * dx
        chi2 = (wv * r * r).sum(axis=-1) / np.maximum(n - 2, 1)
        span = np.where(
            has,
            np.max(np.where(valid, x, -np.inf), axis=-1)
            - np.min(np.where(valid, x, np.inf), axis=-1),
            np.nan,
        )
    return {"n": n, "s_ref": s_ref, "beta_fit": -slope, "chi2": chi2, "span": span}


def fit_compression(ds: xr.Dataset) -> xr.Dataset:
    """Fit the gated per-tip compression index β for every (scan, antenna, spw, polarization).

    Uses the unflagged samples with finite, positive S and D and valid
    zenith angle (``0 <= z < ZENITH_MAX_DEG``). Returns ``beta`` (applied),
    ``beta_fit`` (raw slope), ``s_ref``, ``chi2``, ``n``, ``span`` and ``reason``.
    """
    S_all = apply_flags(ds, "switched_sum").transpose(
        "scan", "antenna", "spw", "polarization", "time"
    )
    D_all = apply_flags(ds, "switched_diff").transpose(
        "scan", "antenna", "spw", "polarization", "time"
    )
    za = ds["zenith_angle"].transpose("scan", "antenna", "time").values
    expo = ds["exposure_time"].transpose("scan", "time").values.astype(np.float64)
    bw = ds["bandwidth"].values.astype(np.float64)
    shape = S_all.shape[:-1]

    out = {k: np.full(shape, np.nan) for k in ("s_ref", "beta_fit", "chi2", "span")}
    out["n"] = np.zeros(shape, dtype=np.int64)
    for i in range(shape[0]):
        S = S_all.values[i].astype(np.float64)
        D = D_all.values[i].astype(np.float64)
        S = np.where(S > 0, S, np.nan)
        D = np.where(D > 0, D, np.nan)
        za_i = za[i].astype(np.float64)
        za_ok = np.isfinite(za_i) & (za_i >= 0.0) & (za_i < ZENITH_MAX_DEG)
        with np.errstate(invalid="ignore", divide="ignore"):
            X = np.where(za_ok, 1.0 / np.cos(np.deg2rad(za_i)), np.nan)
            w = bw[None, :, None, None] * expo[i][None, None, None, :] * (D / S) ** 2
        X = np.broadcast_to(X[:, None, None, :], S.shape)
        for k, v in _cell_sums(S, D, X, w).items():
            out[k][i] = v

    bands = ds.coords["band"].values.astype(str)
    prior = np.broadcast_to(prior_beta(ds).values[None, None], shape)

    n, span, chi2, beta_fit = out["n"], out["span"], out["chi2"], out["beta_fit"]
    span_ok = (n >= MIN_SAMPLES) & (span >= MIN_SPAN)
    chi2_ref = np.full(shape, np.nan)
    for band in np.unique(bands):
        sel = bands == band
        cells = chi2[:, :, sel][span_ok[:, :, sel]]
        ref = (
            float(np.median(cells))
            if cells.size >= MIN_CHI2_CELLS
            else CHI2_REF.get(str(band), np.nan)
        )
        chi2_ref[:, :, sel] = ref

    reason = np.full(shape, "ok", dtype=object)
    beta = beta_fit.copy()
    gates = (
        ("beta_range", ~(np.abs(beta_fit - prior) <= MAX_BETA_DEV)),
        ("high_chi2", ~(chi2 <= MAX_CHI2_FACTOR * chi2_ref)),
        ("low_span", ~(span >= MIN_SPAN)),
        ("few_samples", n < MIN_SAMPLES),
        ("no_prior", ~np.isfinite(prior)),
        ("no_data", n == 0),
    )
    for code, fail in gates:
        reason[fail] = code
    fallback = reason != "ok"
    beta[fallback] = prior[fallback]
    beta[np.isin(reason, NO_BETA_REASONS)] = 0.0

    dims = ("scan", "antenna", "spw", "polarization")
    return xr.Dataset(
        {
            "beta": (dims, beta),
            "beta_fit": (dims, beta_fit),
            "s_ref": (dims, out["s_ref"]),
            "chi2": (dims, chi2),
            "n": (dims, n),
            "span": (dims, span),
            "reason": (dims, reason),
        },
        coords={d: ds.coords[d] for d in dims},
    )


def apply_compression(ds: xr.Dataset, fit: xr.Dataset) -> np.ndarray:
    """``D′ = D·(S/S_ref)^β`` on every sample, as float32; D is unchanged where S or S_ref is unusable."""
    dims = ("scan", "antenna", "spw", "polarization", "time")
    S = ds["switched_sum"].transpose(*dims).values.astype(np.float64)
    D = ds["switched_diff"].transpose(*dims).values
    beta = fit["beta"].transpose(*dims[:-1]).values[..., None]
    s_ref = fit["s_ref"].transpose(*dims[:-1]).values[..., None]
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = (S / s_ref) ** beta
    ok = np.isfinite(corr) & (S > 0) & (beta != 0.0)
    return np.where(ok, D.astype(np.float64) * corr, D).astype(D.dtype)
