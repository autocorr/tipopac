"""Tipping-curve fitter for tipopac.

Public entry point: ``fit_dataset(ds, mode)`` — mutates the dataset in place.

Modes
-----
- ``tau_per_antenna``: per-(scan, ant, spw) opacity fit; 4-param
  (T0_R, T0_L, ρ, τ_z) per fit, with per-pol scale c_R = e^{−ρ/2},
  c_L = e^{+ρ/2}.
- ``tcal_solve``: per-(scan, spw) joint-across-antennas fit; shared τ_z,
  per-antenna (T0_R, c_R, T0_L, c_L). Sparse Jacobian.

PWV is not a fit parameter at this layer — the atmospheric anchor lives in
:mod:`tipopac.anchor` (post-hoc fit of PWV against τ_z(ν)). See design.md §6.
"""

from __future__ import annotations

import multiprocessing as _mp
import os as _os
from typing import cast

import numpy as np
import scipy.sparse as _sp
import xarray as xr
from scipy.optimize import least_squares

from tipopac.compression import (
    COMPRESSION_FIX_NAME,
    apply_compression,
    compression_gates_json,
    fit_compression,
)
from tipopac.defaults import DEFAULT_COMPRESSION_FIX, DEFAULT_SPILLOVER_MODEL
from tipopac.physics import T_CMB, ZENITH_MAX_DEG, k2nt, mean_radiating_T
from tipopac.schema import surface_T_mean
from tipopac.spillover import ETA_MODEL_NAME, eta_bands_json, spillover_tsys

__all__ = ["fit_dataset", "valid_samples"]

# Per-sample validity / physical bounds (design.md §5.3).
_TR_UPPER: float = 300.0  # K — per-sample Tsys validity ceiling
_MIN_SAMPLES: int = 3  # minimum unflagged time samples
_C_LO: float = 0.5  # Tcal correction multiplier lower bound (physical prior)
_C_HI: float = 2.0  # Tcal correction multiplier upper bound (physical prior)
_TAU_HI: float = 1.0  # zenith τ upper bound (physical prior across VLA bands)
_TAU_BOUND_TOL: float = 1e-6  # TRF interior-point margin for τ=0 / τ_upper clamp
_AIRMASS_SPAN_MIN: float = 1e-6  # minimum airmass spread for identifiable τ
_RHO_MAX: float = float(np.log(8.0))

_ALLOWED_MODES = ("tau_per_antenna", "tcal_solve")
_COMPRESSION_VARS = ("compression_beta", "compression_sref", "compression_reason")


def fit_dataset(
    ds: xr.Dataset,
    mode: str,
    *,
    t_mean: np.ndarray | None = None,
    n_workers: int | None = None,
    spillover_model: bool = DEFAULT_SPILLOVER_MODEL,
    compression_fix: bool = DEFAULT_COMPRESSION_FIX,
) -> None:
    """Fit tipping curves and write result variables into *ds* in-place.

    Adds: ``Tsys``, ``sigma_Tsys``, ``tau_zenith``, ``tau_err``, ``T0``,
    ``T0_tip``, ``rho``, ``rho_err``, ``tcal_fit``, ``fit_success``,
    ``fit_reason``. Under ``tau_per_antenna``, ``T0`` stays all-NaN and
    ``tcal_fit`` equals ``tcal_ref`` until Stage C (:func:`tipopac.tcal.solve_tcal`)
    fills them.

    Parameters
    ----------
    ds:
        Canonical xarray.Dataset (schema §4).
    mode:
        One of the strings listed in the module docstring.
    t_mean:
        Optional ``(n_scan, n_spw)`` array of effective radiating
        temperatures (noise K, already Rayleigh-Jeans-corrected via
        :func:`tipopac.physics.k2nt`). When provided, the per-cell value
        is Stage A's Twmt; ``NaN`` entries fall back to the Ulvestad
        form on that cell (design.md §5.3). ``T_mean`` from
        :func:`tipopac.anchor.compute_t_mean_grid` is the recommended feed.
    n_workers:
        If ``> 1``, dispatch Stage-A fit work via a
        :class:`multiprocessing.Pool` with the ``spawn`` start method;
        each worker exports single-threaded BLAS env vars. ``None`` or
        ``≤ 1`` runs serially in the calling process. Stage-A
        parallelism unit is ``(scan, ant, spw)`` for opacity mode and
        ``(scan, spw)`` for global/tcal modes.
    spillover_model:
        When ``True`` (default), the ground-pickup term
        :func:`tipopac.spillover.spillover_tsys` is added to the Stage-A
        model so ``tau_zenith`` is fit spillover-free (no Stage-B
        subtraction). ``False`` reproduces the pre-spillover fit and clears
        the ``spillover_model`` dataset attrs.
    compression_fix:
        When ``True``, Tsys is formed from the compression-fixed switched
        difference (:mod:`tipopac.compression`) and ``compression_beta``,
        ``compression_sref`` and ``compression_reason`` are written.
        ``switched_diff`` stays as read. ``False`` removes those vars and
        the ``compression_fix`` dataset attrs.

    Raises
    ------
    ValueError
        On unrecognised mode or shape-mismatched ``t_mean``.
    """
    if mode not in _ALLOWED_MODES:
        raise ValueError(f"mode must be one of {_ALLOWED_MODES!r}, got {mode!r}")

    diff = None
    if compression_fix:
        comp = fit_compression(ds)
        diff = apply_compression(ds, comp)
        dims = ("scan", "antenna", "spw", "polarization")
        ds["compression_beta"] = (dims, comp["beta"].values.astype(np.float32))
        ds["compression_sref"] = (dims, comp["s_ref"].values.astype(np.float32))
        ds["compression_reason"] = (dims, comp["reason"].values)
        ds.attrs["compression_fix"] = COMPRESSION_FIX_NAME
        ds.attrs["compression_gates"] = compression_gates_json()
    else:
        for name in _COMPRESSION_VARS:
            if name in ds:
                del ds[name]
        ds.attrs.pop("compression_fix", None)
        ds.attrs.pop("compression_gates", None)

    ds["Tsys"] = _compute_tsys(ds, diff)
    ds["sigma_Tsys"] = _compute_sigma_tsys(ds)
    Tsys_arr = ds["Tsys"].values
    sigma_vals = ds["sigma_Tsys"].values

    n_scan = ds.sizes["scan"]
    n_ant = ds.sizes["antenna"]
    n_spw = ds.sizes["spw"]
    n_pol = ds.sizes["polarization"]

    if t_mean is not None and t_mean.shape != (n_scan, n_spw):
        raise ValueError(
            f"t_mean shape {t_mean.shape} != (n_scan={n_scan}, n_spw={n_spw})"
        )

    tau_zenith = np.full((n_scan, n_ant, n_spw), np.nan, dtype=np.float32)
    tau_err = np.full((n_scan, n_ant, n_spw), np.nan, dtype=np.float32)
    T0_out = np.full((n_scan, n_ant, n_spw, n_pol), np.nan, dtype=np.float32)
    T0_tip_out = np.full((n_scan, n_ant, n_spw, n_pol), np.nan, dtype=np.float32)
    rho_out = np.full((n_scan, n_ant, n_spw), np.nan, dtype=np.float32)
    rho_err_out = np.full((n_scan, n_ant, n_spw), np.nan, dtype=np.float32)
    tcal_fit = np.full((n_scan, n_ant, n_spw, n_pol), np.nan, dtype=np.float32)
    fit_success = np.zeros((n_scan, n_ant, n_spw), dtype=bool)
    fit_reason = np.full((n_scan, n_ant, n_spw), "", dtype=object)

    flag_vals = ds["flag"].values  # (scan, ant, spw, pol, time)
    zenith_vals = ds["zenith_angle"].values  # (scan, ant, time)
    t_surf_vals = surface_T_mean(ds).values.astype(np.float64)  # (scan,)
    tcal_ref_vals = ds["tcal_ref"].values  # (ant, spw, pol)
    freq_vals = ds.coords["frequency"].values  # (spw,) Hz

    twmt_out = _compute_twmt_grid(t_surf_vals, freq_vals, t_mean)

    if mode == "tau_per_antenna":
        tasks = list(
            _build_opacity_tasks(
                n_scan,
                n_ant,
                n_spw,
                zenith_vals,
                Tsys_arr,
                sigma_vals,
                flag_vals,
                t_surf_vals,
                freq_vals,
                t_mean,
                spillover_model,
            )
        )
        for (i_scan, i_ant, i_spw), result in _dispatch(
            tasks, _opacity_worker, n_workers
        ):
            reason = result["reason"]
            fit_reason[i_scan, i_ant, i_spw] = reason
            # "ok" → success; "poorly_identified" → values present but
            # fit_success=False so downstream code can opt-in.
            fit_success[i_scan, i_ant, i_spw] = reason == "ok"
            if reason in ("ok", "poorly_identified"):
                tau_zenith[i_scan, i_ant, i_spw] = result["tau0"]
                tau_err[i_scan, i_ant, i_spw] = result["tau_err"]
                T0_tip_out[i_scan, i_ant, i_spw, 0] = result["T0_R"]
                T0_tip_out[i_scan, i_ant, i_spw, 1] = result["T0_L"]
                rho_out[i_scan, i_ant, i_spw] = result["rho"]
                rho_err_out[i_scan, i_ant, i_spw] = result["rho_err"]
                tcal_fit[i_scan, i_ant, i_spw, 0] = tcal_ref_vals[i_ant, i_spw, 0]
                tcal_fit[i_scan, i_ant, i_spw, 1] = tcal_ref_vals[i_ant, i_spw, 1]
    else:
        # tcal_solve: per-antenna screening then one global fit per
        # (scan, spw). Bundle one task per (scan, spw) so the inner
        # screening loop stays inside the worker.
        tasks = list(
            _build_global_tasks(
                n_scan,
                n_ant,
                n_spw,
                zenith_vals,
                Tsys_arr,
                sigma_vals,
                flag_vals,
                t_surf_vals,
                freq_vals,
                t_mean,
                spillover_model,
            )
        )
        for (i_scan, i_spw), packaged in _dispatch(tasks, _global_worker, n_workers):
            screen_reasons = packaged["screen_reasons"]
            passing_idx = packaged["passing_idx"]
            global_result = packaged["global_result"]

            if global_result is None:
                # No antenna passed screening; record per-ant screen reasons.
                for i_ant in range(n_ant):
                    fit_reason[i_scan, i_ant, i_spw] = screen_reasons[i_ant]
                continue

            global_reason = global_result["reason"]
            if global_reason not in ("ok", "poorly_identified"):
                for i_ant in range(n_ant):
                    if i_ant in passing_idx:
                        fit_reason[i_scan, i_ant, i_spw] = global_reason
                    else:
                        fit_reason[i_scan, i_ant, i_spw] = screen_reasons[i_ant]
                continue

            tau0 = global_result["tau0"]
            tau_err_val = global_result["tau_err"]

            # tau_zenith broadcasts equal across ALL antennas (design.md §4.1);
            # tau_err is written only on passing antennas so screened-out
            # antennas cannot contribute weight or mark an all-failed slice valid.
            tau_zenith[i_scan, :, i_spw] = tau0
            tau_err[i_scan, passing_idx, i_spw] = tau_err_val

            for i_ant in range(n_ant):
                if i_ant in passing_idx:
                    fit_reason[i_scan, i_ant, i_spw] = global_reason
                    fit_success[i_scan, i_ant, i_spw] = global_reason == "ok"
                else:
                    fit_reason[i_scan, i_ant, i_spw] = screen_reasons[i_ant]

            for j, i_ant in enumerate(passing_idx):
                c_R = global_result["c_R"][j]
                c_L = global_result["c_L"][j]
                T0_out[i_scan, i_ant, i_spw, 0] = global_result["T0_R"][j]
                T0_out[i_scan, i_ant, i_spw, 1] = global_result["T0_L"][j]
                rho_out[i_scan, i_ant, i_spw] = np.log(c_L / c_R)
                tcal_fit[i_scan, i_ant, i_spw, 0] = c_R * tcal_ref_vals[i_ant, i_spw, 0]
                tcal_fit[i_scan, i_ant, i_spw, 1] = c_L * tcal_ref_vals[i_ant, i_spw, 1]
            T0_tip_out[i_scan, :, i_spw] = T0_out[i_scan, :, i_spw]

    ds["tau_zenith"] = (("scan", "antenna", "spw"), tau_zenith)
    ds["tau_err"] = (("scan", "antenna", "spw"), tau_err)
    ds["T0"] = (("scan", "antenna", "spw", "polarization"), T0_out)
    ds["T0_tip"] = (("scan", "antenna", "spw", "polarization"), T0_tip_out)
    ds["rho"] = (("scan", "antenna", "spw"), rho_out)
    ds["rho_err"] = (("scan", "antenna", "spw"), rho_err_out)
    ds["tcal_fit"] = (("scan", "antenna", "spw", "polarization"), tcal_fit)
    ds["Twmt"] = (("scan", "spw"), twmt_out)
    ds["fit_success"] = (("scan", "antenna", "spw"), fit_success)
    ds["fit_reason"] = (("scan", "antenna", "spw"), fit_reason)
    ds.attrs["mode"] = mode
    if spillover_model:
        ds.attrs["spillover_model"] = ETA_MODEL_NAME
        ds.attrs["spillover_eta_coef"] = eta_bands_json()
    else:
        ds.attrs.pop("spillover_model", None)
        ds.attrs.pop("spillover_eta_coef", None)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _compute_tsys(
    ds: xr.Dataset, diff_values: np.ndarray | None = None
) -> xr.DataArray:
    """Compute Tsys = (switched_sum/2) / switched_diff * tcal_ref (float32).

    Cells where switched_diff ≤ 0 or switched_sum ≤ 0 are NaN (v2.6:1230-1234).
    ``tcal_ref(antenna, spw, polarization)`` broadcasts by dim name.
    *diff_values*, in canonical dim order, replaces ``switched_diff``.
    """
    diff = ds["switched_diff"]  # (scan, ant, spw, pol, time)
    if diff_values is not None:
        diff = diff.transpose("scan", "antenna", "spw", "polarization", "time").copy(
            data=diff_values
        )
    ssum = ds["switched_sum"]
    with np.errstate(divide="ignore", invalid="ignore"):
        tsys = (ssum / 2.0) / diff * ds["tcal_ref"]
    return tsys.where((diff > 0) & (ssum > 0)).astype(np.float32)


def _compute_sigma_tsys(ds: xr.Dataset) -> xr.DataArray:
    """Per-sample σ_Tsys from error propagation on the switched-power.

    The system temperature (Tsys) is calculated from the VLA switched power as:

        Tsys = (S/2) · T_c / D

    for the switched sum "S" (P_on + P_off), the switched difference "D" (P_on
    - P_off), and "T_c" is the calibration device temperature. Unlike a
    total-power measurement where the receiver gain G is calibrated externally,
    here G is derived from D via G = D/T_c. Propagating the uncertainties in S
    and D and dropping second order terms it can be shown that:

        σ_Tsys ≈ 2 · Tsys² / (T_c · √(Δν · τ_int))

    The `2` prefactor uses the convention that ``τ_int`` (= MS ``EXPOSURE``)
    is the total ON+OFF Walsh interval, with each state accumulating
    ``τ_int / 2`` of integration time. T_c is ``tcal_ref`` rather than the
    solve-mode ``tcal_fit``: empirically that choice gives the cleaner σ,
    since ``tcal_fit`` carries trajectory noise from the near-degenerate
    (T_0, c, τ) fit ridge. Computing σ here, pre-fit, also makes the noise
    model identical across fit modes.

    Inputs:
        Δν      — ``bandwidth`` coord (per spw), Hz
        τ_int   — ``exposure_time`` (per scan, time), s
        T_c     — ``tcal_ref`` (per antenna, spw, pol), K

    See ``design/design.md`` §5.2 and ``design/sigma_tsys_derivation.md``.

    ``tcal_ref(ant, spw, pol)``, ``bandwidth(spw)``, and ``exposure_time(scan,
    time)`` broadcast against ``Tsys`` by dim name; the result follows ``Tsys``'s
    canonical (scan, ant, spw, pol, time) order.
    """
    tsys = ds["Tsys"]  # (scan, ant, spw, pol, time)
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = ds["tcal_ref"] * np.sqrt(ds["bandwidth"] * ds["exposure_time"])
        sigma = 2.0 * (tsys * tsys) / denom

    finite = np.isfinite(tsys) & np.isfinite(denom) & (denom > 0)
    return sigma.where(finite).astype(np.float32)


def _compute_twmt_grid(
    t_surf: np.ndarray,
    freq_vals: np.ndarray,
    t_mean: np.ndarray | None,
) -> np.ndarray:
    """Per-(scan, spw) Twmt actually used by the fit.

    Same resolution rule as `_screen_antenna`, on the same `T_surf`: take
    `t_mean[scan, spw]` when finite, else fall back to
    `k2nt(256.9 + 0.445·<T_surf>°C, ν)`.
    """
    # Ulvestad fallback per (scan, spw).
    surf_T = np.asarray(mean_radiating_T(t_surf))[:, None]  # (scan, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ulvestad = np.asarray(k2nt(surf_T, freq_vals[None, :]))  # (scan, spw)
    if t_mean is None:
        out = ulvestad
    else:
        out = np.where(np.isfinite(t_mean), t_mean, ulvestad)
    return out.astype(np.float32)


def _residuals_gauge(
    p: np.ndarray,
    z: np.ndarray,
    tsys_R: np.ndarray,
    tsys_L: np.ndarray,
    sigma_R: np.ndarray,
    sigma_L: np.ndarray,
    Twmt: float,
    Tcmb: float = 0.0,
    spill: np.ndarray | float = 0.0,
) -> np.ndarray:
    """σ-weighted tau_per_antenna residuals [R..., L...] for p = [T0_R, T0_L, ρ, τ].

    Model: Tsys_p = (T0_p + Tcmb·e^{−τ/cos z} + Twmt·(1−e^{−τ/cos z}) + spill) / c_p
    with c_R = e^{−ρ/2}, c_L = e^{+ρ/2}. ``spill`` is the fixed
    (τ-independent) spillover term aligned to ``z``.
    """
    T0_R, T0_L, rho, tau0 = p
    transp = np.exp(-tau0 / np.cos(np.deg2rad(z)))
    pred = Tcmb * transp + Twmt * (1.0 - transp) + spill
    g = np.exp(0.5 * rho)
    return np.concatenate(
        [
            (tsys_R - (T0_R + pred) * g) / sigma_R,
            (tsys_L - (T0_L + pred) / g) / sigma_L,
        ]
    )


def _residuals_tcal(
    p: np.ndarray,
    z_list: list[np.ndarray],
    tsys_R_list: list[np.ndarray],
    tsys_L_list: list[np.ndarray],
    sigma_R_list: list[np.ndarray],
    sigma_L_list: list[np.ndarray],
    Twmt: float,
    Tcmb: float = 0.0,
    spill_list: list[np.ndarray] | None = None,
) -> np.ndarray:
    """σ-weighted tcal_solve residuals.

    p = [T0_R_0, c_R_0, T0_L_0, c_L_0, ..., tau0].
    Model: Tsys_meas = (T0 + Tcmb·e^{−τ/cos z} + Twmt·(1−e^{−τ/cos z}) + spill) / c.
    ``spill_list[k]`` is the fixed spillover term for antenna ``k`` (inside /c
    — ground pickup precedes the Tcal gain); ``None`` disables it.
    """
    tau0 = p[-1]
    parts = []
    for k in range(len(z_list)):
        T0_R = p[4 * k]
        c_R = p[4 * k + 1]
        T0_L = p[4 * k + 2]
        c_L = p[4 * k + 3]
        transp = np.exp(-tau0 / np.cos(np.deg2rad(z_list[k])))
        spill = 0.0 if spill_list is None else spill_list[k]
        pred = Tcmb * transp + Twmt * (1.0 - transp) + spill
        parts.append((tsys_R_list[k] - (T0_R + pred) / c_R) / sigma_R_list[k])
        parts.append((tsys_L_list[k] - (T0_L + pred) / c_L) / sigma_L_list[k])
    return np.concatenate(parts)


def _jac_tcal(
    p: np.ndarray,
    z_list: list[np.ndarray],
    tsys_R_list: list[np.ndarray],
    tsys_L_list: list[np.ndarray],
    sigma_R_list: list[np.ndarray],
    sigma_L_list: list[np.ndarray],
    Twmt: float,
    Tcmb: float = 0.0,
    spill_list: list[np.ndarray] | None = None,
) -> _sp.csr_matrix:
    """σ-weighted analytical Jacobian for _residuals_tcal.

    ``spill`` enters ``pred`` (so the ``c``-derivative columns stay exact) but
    ``dpred_dtau`` is unchanged — the spillover term is independent of τ.
    """
    tau0 = p[-1]
    N = len(z_list)
    n_total = sum(2 * len(z) for z in z_list)
    J = np.zeros((n_total, 4 * N + 1))
    row = 0
    for k in range(N):
        n_k = len(z_list[k])
        T0_R = p[4 * k]
        c_R = p[4 * k + 1]
        T0_L = p[4 * k + 2]
        c_L = p[4 * k + 3]
        cos_z = np.cos(np.deg2rad(z_list[k]))
        transp = np.exp(-tau0 / cos_z)
        spill = 0.0 if spill_list is None else spill_list[k]
        pred = Tcmb * transp + Twmt * (1.0 - transp) + spill
        dpred_dtau = (Twmt - Tcmb) * transp / cos_z
        inv_sR = 1.0 / sigma_R_list[k]
        inv_sL = 1.0 / sigma_L_list[k]
        # r_R = (tsys_R − (T0_R + pred)/c_R) / σ_R
        J[row : row + n_k, 4 * k] = -inv_sR / c_R
        J[row : row + n_k, 4 * k + 1] = inv_sR * (T0_R + pred) / c_R**2
        J[row : row + n_k, -1] = -inv_sR * dpred_dtau / c_R
        row += n_k
        # r_L = (tsys_L − (T0_L + pred)/c_L) / σ_L
        J[row : row + n_k, 4 * k + 2] = -inv_sL / c_L
        J[row : row + n_k, 4 * k + 3] = inv_sL * (T0_L + pred) / c_L**2
        J[row : row + n_k, -1] = -inv_sL * dpred_dtau / c_L
        row += n_k
    return _sp.csr_matrix(J)


def _param_cov(
    jac: "np.ndarray | _sp.csr_matrix",
    residuals: np.ndarray,
    n_params: int,
) -> np.ndarray:
    """Return the parameter covariance from σ-weighted Jacobian and residuals.

    Residuals and Jacobian are already divided by per-sample σ_Tsys, so JᵀJ
    is the inverse covariance up to a goodness-of-fit factor. A
    `sigma2 = Σr²/(n−p)` factor is retained as a goodness-of-fit inflator —
    equals reduced χ² when σ is well-calibrated, ≥1 otherwise. All-NaN when
    the fit has no spare degrees of freedom or a zero Jacobian.

    Note: scipy's `loss="soft_l1"` returns the unscaled Jacobian; we compute
    covariance under the L2 norm here. For samples with |r̃| ≪ f_scale this
    matches the actual fit; near/beyond f_scale this slightly inflates σ_τ
    relative to a true IRLS-equivalent computation. Conservative, not a bug.
    A proper IRLS reweighting (multiply rows by √ρ′(r̃²)) is deferred.
    """
    # scipy.optimize.least_squares may return res.jac as csr_matrix, csr_array,
    # or dense ndarray depending on `jac=` callable type — use the duck-typed
    # sparse check rather than isinstance against one concrete class.
    if _sp.issparse(jac):
        jac_dense: np.ndarray = np.asarray(cast(_sp.csr_matrix, jac).toarray())
    else:
        jac_dense = np.asarray(jac)
    nan_cov = np.full((n_params, n_params), np.nan)
    n_obs = len(residuals)
    if n_obs <= n_params or jac_dense.shape[0] == 0:
        return nan_cov
    sigma2 = float(np.sum(residuals**2)) / (n_obs - n_params)
    U, s, Vt = np.linalg.svd(jac_dense, full_matrices=False)
    if s[0] == 0.0:
        return nan_cov
    thresh = np.finfo(float).eps * max(jac.shape) * s[0]
    s_safe = np.where(s > thresh, s, thresh)
    return sigma2 * (Vt.T / s_safe**2) @ Vt


def _param_err(cov: np.ndarray, i: int) -> float:
    """σ of parameter *i* from a covariance matrix."""
    return float(np.sqrt(max(cov[i, i], 0.0)))


# Robust-loss control. 4σ residual cutoff for iterative rejection.
_SOFT_L1_FSCALE: float = 3.0
_RES_REJECT_CHI2: float = 16.0  # 4σ on σ-weighted residuals
_RES_REJECT_MAX_PASS: int = 3
_REDUCED_CHI2_MAX: float = 5.0
_TAU_REL_ERR_MAX: float = 0.5  # σ_τ/τ above this → poorly_identified


def valid_samples(
    tsys_R: np.ndarray,
    tsys_L: np.ndarray,
    sigma_R: np.ndarray,
    sigma_L: np.ndarray,
    flag_R: np.ndarray,
    flag_L: np.ndarray,
    z: np.ndarray | None = None,
) -> np.ndarray:
    """Per-sample validity mask, joint over R/L (shared by Stage A and Stage C).

    When *z* (zenith angle in degrees) is supplied, horizon and sub-horizon
    samples (``z < 0`` or ``z >= ZENITH_MAX_DEG``) and non-finite angles are
    excluded.
    """
    keep = (
        (flag_R == 0)
        & (flag_L == 0)
        & (tsys_R > 0)
        & (tsys_R < _TR_UPPER)
        & np.isfinite(tsys_R)
        & (tsys_L > 0)
        & (tsys_L < _TR_UPPER)
        & np.isfinite(tsys_L)
        & np.isfinite(sigma_R)
        & np.isfinite(sigma_L)
        & (sigma_R > 0)
        & (sigma_L > 0)
    )
    if z is not None:
        keep = keep & np.isfinite(z) & (z >= 0.0) & (z < ZENITH_MAX_DEG)
    return keep


def _screen_antenna(
    z_all: np.ndarray,
    tsys_R_all: np.ndarray,
    tsys_L_all: np.ndarray,
    sigma_R_all: np.ndarray,
    sigma_L_all: np.ndarray,
    flag_R: np.ndarray,
    flag_L: np.ndarray,
    T_surf: float,
    freq_Hz: float,
    tau_upper: float,
    Twmt_override: float | None = None,
    apply_spillover: bool = False,
) -> dict:
    """σ-weighted robust per-antenna tipping fit (one scan, one spw).

    Single-pass soft_l1 fit with iterative 4σ residual rejection. Acceptance:
    reduced χ² < `_REDUCED_CHI2_MAX`. Identifiability: if `σ_τ/τ` exceeds
    `_TAU_REL_ERR_MAX`, returns reason="poorly_identified" with the fit
    values intact (design.md §5.3).

    Returns {"reason": "ok" | "poorly_identified", "z_c", "tsys_R_c",
             "tsys_L_c", "sigma_R_c", "sigma_L_c", "spill_c", "Twmt", "T0_R",
             "T0_L", "rho", "rho_err", "tau0", "tau_err", "jac", "fun",
             "reduced_chi2"} on numerical success. Returns {"reason": <code>}
    on early failure.
    """
    valid = valid_samples(
        tsys_R_all, tsys_L_all, sigma_R_all, sigma_L_all, flag_R, flag_L, z=z_all
    )

    if int(valid.sum()) < _MIN_SAMPLES:
        return {"reason": "too_few_samples"}

    z_v = z_all[valid].astype(np.float64)
    tsys_R_v = tsys_R_all[valid].astype(np.float64)
    tsys_L_v = tsys_L_all[valid].astype(np.float64)
    sigma_R_v = sigma_R_all[valid].astype(np.float64)
    sigma_L_v = sigma_L_all[valid].astype(np.float64)

    if Twmt_override is not None and np.isfinite(Twmt_override):
        Twmt = float(Twmt_override)
    else:
        # Ulvestad fallback: surface-T proxy when no grid T_mean is available
        # for this cell.
        Twmt = float(k2nt(mean_radiating_T(T_surf), freq_Hz))
    # CMB radiation temperature at this spw; attenuated by the atmosphere
    # in the model, so it is not absorbed by the free T0.
    Tcmb = float(k2nt(T_CMB, freq_Hz))

    # Fixed (τ-independent) spillover term η(ν)·Bg·airmass, aligned to z_v.
    # Bg uses the scan's mean surface temperature (Rayleigh-Jeans-insensitive);
    # a missing weather record → no spillover on that cell rather than a NaN fit.
    if apply_spillover and np.isfinite(T_surf):
        spill_v = np.asarray(spillover_tsys(freq_Hz, T_surf, z_v))
    else:
        spill_v = np.zeros_like(z_v)

    # T0 init from Tsys-vs-airmass linear intercept (replaces v2.6 hard-coded
    # T0=50). Subtract spill so the intercept is not spillover-inflated (init
    # only; the residual term carries the correctness).
    airmass = 1.0 / np.cos(np.deg2rad(z_v))
    rho_init = 0.0
    if float(np.ptp(airmass)) < 1e-6:
        # No airmass leverage (flat tipping); fall back to sample mean. The
        # identifiability check below will flag this as poorly_identified.
        T0_R_init = float(np.clip(np.mean(tsys_R_v - spill_v), 0.0, _TR_UPPER))
        T0_L_init = float(np.clip(np.mean(tsys_L_v - spill_v), 0.0, _TR_UPPER))
    else:
        try:
            pR = np.polyfit(airmass, tsys_R_v - spill_v, 1)
            pL = np.polyfit(airmass, tsys_L_v - spill_v, 1)
            if pR[0] > 0.0 and pL[0] > 0.0:
                rho_init = float(
                    np.clip(np.log(pR[0] / pL[0]), -0.9 * _RHO_MAX, 0.9 * _RHO_MAX)
                )
            T0_R_init = float(np.clip(pR[1] * np.exp(-0.5 * rho_init), 0.0, _TR_UPPER))
            T0_L_init = float(np.clip(pL[1] * np.exp(0.5 * rho_init), 0.0, _TR_UPPER))
        except (np.linalg.LinAlgError, ValueError):
            T0_R_init, T0_L_init = 50.0, 50.0
    tau_init = 0.05

    p0 = [
        T0_R_init,
        T0_L_init,
        rho_init,
        min(tau_init, max(tau_upper * 0.5, 1e-3)),
    ]
    bounds = (
        [0.0, 0.0, -_RHO_MAX, 0.0],
        [_TR_UPPER, _TR_UPPER, _RHO_MAX, tau_upper],
    )

    # iterative-rejection loop: refit, drop samples with χ² > 16 (=4σ), repeat
    mask = np.ones(len(z_v), dtype=bool)
    fit_mask = mask
    res = None
    for _ in range(_RES_REJECT_MAX_PASS):
        n_keep = int(mask.sum())
        if n_keep < _MIN_SAMPLES:
            return {"reason": "too_few_samples"}
        try:
            res = least_squares(
                _residuals_gauge,
                p0,
                args=(
                    z_v[mask],
                    tsys_R_v[mask],
                    tsys_L_v[mask],
                    sigma_R_v[mask],
                    sigma_L_v[mask],
                    Twmt,
                    Tcmb,
                    spill_v[mask],
                ),
                bounds=bounds,
                loss="soft_l1",
                f_scale=_SOFT_L1_FSCALE,
            )
        except Exception:
            return {"reason": "fit_failed"}
        if not res.success:
            return {"reason": "fit_failed"}
        fit_mask = mask
        # χ² per (kept) sample, separately for R and L halves of res.fun
        chi2 = res.fun**2
        chi2_R = chi2[:n_keep]
        chi2_L = chi2[n_keep:]
        keep_R = chi2_R < _RES_REJECT_CHI2
        keep_L = chi2_L < _RES_REJECT_CHI2
        # Drop the time sample if EITHER polarization exceeds 4σ. Per-pol
        # rejection would let half-bad samples through and bias T0.
        sample_keep = keep_R & keep_L
        if sample_keep.all():
            break
        # Map back into the original-mask indexing
        kept_idx = np.flatnonzero(mask)
        drop = kept_idx[~sample_keep]
        mask = mask.copy()
        mask[drop] = False
        p0 = list(map(float, res.x))

    assert res is not None
    T0_R, T0_L, rho, tau0 = (float(v) for v in res.x)

    z_c = z_v[fit_mask]
    tsys_R_c = tsys_R_v[fit_mask]
    tsys_L_c = tsys_L_v[fit_mask]
    sigma_R_c = sigma_R_v[fit_mask]
    sigma_L_c = sigma_L_v[fit_mask]
    spill_c = spill_v[fit_mask]
    n_data = len(res.fun)
    dof = max(1, n_data - 4)
    reduced_chi2 = float(np.sum(res.fun**2)) / dof
    if reduced_chi2 > _REDUCED_CHI2_MAX:
        return {"reason": "high_chi2"}
    if abs(rho) >= _RHO_MAX - 1e-6:
        return {"reason": "fit_failed"}

    # SciPy's TRF interior-point solver stops strictly inside the lower bound
    # (~1e-21..1e-17) when clamped at τ = 0; snap to exact 0.0 so downstream
    # tau > 0 checks reliably exclude lower-bound-clamped cells.
    if tau0 <= _TAU_BOUND_TOL:
        tau0 = 0.0

    cov = _param_cov(res.jac, res.fun, 4)
    tau_err_val = _param_err(cov, -1)
    airmass_span = float(np.ptp(1.0 / np.cos(np.deg2rad(z_c))))
    poorly_identified = (
        not np.isfinite(tau_err_val)
        or tau0 <= _TAU_BOUND_TOL
        or tau0 >= tau_upper - _TAU_BOUND_TOL
        or airmass_span < _AIRMASS_SPAN_MIN
        or tau_err_val / max(tau0, 1e-9) > _TAU_REL_ERR_MAX
    )
    reason = "poorly_identified" if poorly_identified else "ok"

    return {
        "reason": reason,
        "z_c": z_c,
        "tsys_R_c": tsys_R_c,
        "tsys_L_c": tsys_L_c,
        "sigma_R_c": sigma_R_c,
        "sigma_L_c": sigma_L_c,
        "spill_c": spill_c,
        "Twmt": Twmt,
        "Tcmb": Tcmb,
        "T0_R": T0_R,
        "T0_L": T0_L,
        "rho": rho,
        "rho_err": _param_err(cov, 2),
        "tau0": tau0,
        "tau_err": tau_err_val,
        "jac": res.jac,
        "fun": res.fun,
        "reduced_chi2": reduced_chi2,
    }


def _fit_tau_per_antenna(
    z_all: np.ndarray,
    tsys_R_all: np.ndarray,
    tsys_L_all: np.ndarray,
    sigma_R_all: np.ndarray,
    sigma_L_all: np.ndarray,
    flag_R: np.ndarray,
    flag_L: np.ndarray,
    T_surf: float,
    freq_Hz: float,
    tau_upper: float,
    Twmt_override: float | None = None,
    apply_spillover: bool = False,
) -> dict:
    """Per-(scan, antenna, spw) σ-weighted robust fit. Thin wrapper around
    `_screen_antenna` — the fit and the screen are now the same call.

    "reason" can be "ok" (clean fit), "poorly_identified" (fit converged but
    τ is data-limited; values still returned), or a failure code.
    """
    sc = _screen_antenna(
        z_all,
        tsys_R_all,
        tsys_L_all,
        sigma_R_all,
        sigma_L_all,
        flag_R,
        flag_L,
        T_surf,
        freq_Hz,
        tau_upper,
        Twmt_override=Twmt_override,
        apply_spillover=apply_spillover,
    )
    if sc["reason"] not in ("ok", "poorly_identified"):
        return sc
    return {
        "reason": sc["reason"],
        "tau0": sc["tau0"],
        "tau_err": sc["tau_err"],
        "T0_R": sc["T0_R"],
        "T0_L": sc["T0_L"],
        "rho": sc["rho"],
        "rho_err": sc["rho_err"],
    }


def _fit_global(screens: list[dict]) -> dict:
    """σ-weighted robust global fit over all passing antennas for one (scan, spw).

    Single-pass `soft_l1` loss; one physical bound set (no escalation ladder).
    Identifiability mirrors per-antenna: returns reason="poorly_identified"
    when σ_τ/τ exceeds `_TAU_REL_ERR_MAX`.

    Per-antenna T0/c lists are returned in the order of `screens`. τ is
    shared. Tcal bounds c∈[_C_LO, _C_HI] are physical (~30% diode prior);
    τ∈[0, _TAU_HI] covers all VLA bands.
    """
    N = len(screens)
    Twmt = screens[0]["Twmt"]
    Tcmb = screens[0]["Tcmb"]
    z_list = [s["z_c"] for s in screens]
    tsys_R_list = [s["tsys_R_c"] for s in screens]
    tsys_L_list = [s["tsys_L_c"] for s in screens]
    sigma_R_list = [s["sigma_R_c"] for s in screens]
    sigma_L_list = [s["sigma_L_c"] for s in screens]
    spill_list = [s["spill_c"] for s in screens]

    tau_init = float(np.median([s["tau0"] for s in screens]))
    n_params = 4 * N + 1
    p0 = []
    for s in screens:
        c_R0 = float(np.clip(np.exp(-0.5 * s["rho"]), _C_LO, _C_HI))
        c_L0 = float(np.clip(np.exp(0.5 * s["rho"]), _C_LO, _C_HI))
        p0.extend([float(s["T0_R"]), c_R0, float(s["T0_L"]), c_L0])
    p0.append(min(tau_init, _TAU_HI * 0.9))
    lb = [0.0, _C_LO, 0.0, _C_LO] * N + [0.0]
    ub = [_TR_UPPER, _C_HI, _TR_UPPER, _C_HI] * N + [_TAU_HI]
    try:
        res = least_squares(
            _residuals_tcal,
            p0,
            args=(
                z_list,
                tsys_R_list,
                tsys_L_list,
                sigma_R_list,
                sigma_L_list,
                Twmt,
                Tcmb,
                spill_list,
            ),
            bounds=(lb, ub),
            jac=_jac_tcal,
            loss="soft_l1",
            f_scale=_SOFT_L1_FSCALE,
        )
    except Exception:
        return {"reason": "fit_failed"}
    if not res.success:
        return {"reason": "fit_failed"}

    tau0 = float(res.x[-1])
    dof = max(1, len(res.fun) - n_params)
    reduced_chi2 = float(np.sum(res.fun**2)) / dof
    if reduced_chi2 > _REDUCED_CHI2_MAX:
        return {"reason": "high_chi2"}
    if tau0 <= _TAU_BOUND_TOL:
        tau0 = 0.0
    tau_err_val = _param_err(_param_cov(res.jac, res.fun, n_params), -1)
    poorly_identified = (
        not np.isfinite(tau_err_val)
        or tau0 <= _TAU_BOUND_TOL
        or tau0 >= _TAU_HI - _TAU_BOUND_TOL
        or tau_err_val / max(tau0, 1e-9) > _TAU_REL_ERR_MAX
    )
    return {
        "reason": "poorly_identified" if poorly_identified else "ok",
        "tau0": tau0,
        "tau_err": tau_err_val,
        "reduced_chi2": reduced_chi2,
        "T0_R": [float(res.x[4 * k]) for k in range(N)],
        "c_R": [float(res.x[4 * k + 1]) for k in range(N)],
        "T0_L": [float(res.x[4 * k + 2]) for k in range(N)],
        "c_L": [float(res.x[4 * k + 3]) for k in range(N)],
    }


# ---------------------------------------------------------------------------
# Task builders and worker functions for serial / multiprocessing dispatch
# ---------------------------------------------------------------------------


def _build_opacity_tasks(
    n_scan: int,
    n_ant: int,
    n_spw: int,
    zenith_vals: np.ndarray,
    Tsys_arr: np.ndarray,
    sigma_vals: np.ndarray,
    flag_vals: np.ndarray,
    t_surf_vals: np.ndarray,
    freq_vals: np.ndarray,
    t_mean: np.ndarray | None,
    apply_spillover: bool,
):
    """Yield ``((i_scan, i_ant, i_spw), kwargs)`` for every opacity cell."""
    for i_scan in range(n_scan):
        for i_spw in range(n_spw):
            freq_Hz = float(freq_vals[i_spw])
            twmt = (
                float(t_mean[i_scan, i_spw])
                if t_mean is not None and np.isfinite(t_mean[i_scan, i_spw])
                else None
            )
            for i_ant in range(n_ant):
                kw = {
                    "z_all": zenith_vals[i_scan, i_ant, :],
                    "tsys_R_all": Tsys_arr[i_scan, i_ant, i_spw, 0, :],
                    "tsys_L_all": Tsys_arr[i_scan, i_ant, i_spw, 1, :],
                    "sigma_R_all": sigma_vals[i_scan, i_ant, i_spw, 0, :],
                    "sigma_L_all": sigma_vals[i_scan, i_ant, i_spw, 1, :],
                    "flag_R": flag_vals[i_scan, i_ant, i_spw, 0, :],
                    "flag_L": flag_vals[i_scan, i_ant, i_spw, 1, :],
                    "T_surf": float(t_surf_vals[i_scan]),
                    "freq_Hz": freq_Hz,
                    "tau_upper": _TAU_HI,
                    "Twmt_override": twmt,
                    "apply_spillover": apply_spillover,
                }
                yield ((i_scan, i_ant, i_spw), kw)


def _build_global_tasks(
    n_scan: int,
    n_ant: int,
    n_spw: int,
    zenith_vals: np.ndarray,
    Tsys_arr: np.ndarray,
    sigma_vals: np.ndarray,
    flag_vals: np.ndarray,
    t_surf_vals: np.ndarray,
    freq_vals: np.ndarray,
    t_mean: np.ndarray | None,
    apply_spillover: bool,
):
    """Yield ``((i_scan, i_spw), kwargs)`` for every tcal_solve cell.

    Each task carries every antenna's screening inputs for this (scan, spw),
    so the worker performs screening + the global fit without further
    coordination.
    """
    for i_scan in range(n_scan):
        for i_spw in range(n_spw):
            freq_Hz = float(freq_vals[i_spw])
            twmt = (
                float(t_mean[i_scan, i_spw])
                if t_mean is not None and np.isfinite(t_mean[i_scan, i_spw])
                else None
            )
            per_ant: list[dict] = []
            for i_ant in range(n_ant):
                per_ant.append(
                    {
                        "z_all": zenith_vals[i_scan, i_ant, :],
                        "tsys_R_all": Tsys_arr[i_scan, i_ant, i_spw, 0, :],
                        "tsys_L_all": Tsys_arr[i_scan, i_ant, i_spw, 1, :],
                        "sigma_R_all": sigma_vals[i_scan, i_ant, i_spw, 0, :],
                        "sigma_L_all": sigma_vals[i_scan, i_ant, i_spw, 1, :],
                        "flag_R": flag_vals[i_scan, i_ant, i_spw, 0, :],
                        "flag_L": flag_vals[i_scan, i_ant, i_spw, 1, :],
                    }
                )
            kw = {
                "per_ant": per_ant,
                "T_surf": float(t_surf_vals[i_scan]),
                "freq_Hz": freq_Hz,
                "tau_upper": _TAU_HI,
                "Twmt_override": twmt,
                "apply_spillover": apply_spillover,
            }
            yield ((i_scan, i_spw), kw)


def _opacity_worker(args: tuple) -> tuple:
    """Module-level worker: invokes ``_fit_tau_per_antenna`` on one cell."""
    key, kwargs = args
    return key, _fit_tau_per_antenna(**kwargs)


def _global_worker(args: tuple) -> tuple:
    """Module-level worker: per-antenna screen + global fit for one cell."""
    key, kwargs = args
    per_ant = kwargs["per_ant"]
    T_surf = kwargs["T_surf"]
    freq_Hz = kwargs["freq_Hz"]
    tau_upper = kwargs["tau_upper"]
    Twmt_override = kwargs["Twmt_override"]
    apply_spillover = kwargs["apply_spillover"]

    screens: list[dict | None] = []
    screen_reasons: list[str] = []
    for ant_in in per_ant:
        sc = _screen_antenna(
            **ant_in,
            T_surf=T_surf,
            freq_Hz=freq_Hz,
            tau_upper=tau_upper,
            Twmt_override=Twmt_override,
            apply_spillover=apply_spillover,
        )
        screen_reasons.append(sc["reason"])
        admit = sc["reason"] == "ok" or (
            sc["reason"] == "poorly_identified"
            and np.isfinite(sc["tau_err"])
            and _TAU_BOUND_TOL < sc["tau0"] < tau_upper - _TAU_BOUND_TOL
            and float(np.ptp(1.0 / np.cos(np.deg2rad(sc["z_c"])))) >= _AIRMASS_SPAN_MIN
        )
        screens.append(sc if admit else None)

    passing: list[tuple[int, dict]] = [
        (i, s) for i, s in enumerate(screens) if s is not None
    ]
    if not passing:
        return key, {
            "screen_reasons": screen_reasons,
            "passing_idx": [],
            "global_result": None,
        }

    passing_idx = [i for i, _ in passing]
    passing_screens = [s for _, s in passing]
    global_result = _fit_global(passing_screens)
    return key, {
        "screen_reasons": screen_reasons,
        "passing_idx": passing_idx,
        "global_result": global_result,
    }


def _pool_init() -> None:
    """Pool initializer — single-threaded BLAS per worker.

    Parent already sets these via ``tipopac/__init__.py``, but ``spawn``
    workers inherit a clean environment by design — re-export here.
    """
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        _os.environ[k] = "1"


def _dispatch(tasks: list, worker, n_workers: int | None):
    """Run *worker* across *tasks* either serially or via a process pool.

    Yields the worker's return values; ordering not guaranteed when a pool
    is used. Callers must address output cells by the key the worker
    returns, not by iteration order.
    """
    if n_workers is None or n_workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            yield worker(t)
        return

    ctx = _mp.get_context("spawn")
    with ctx.Pool(processes=int(n_workers), initializer=_pool_init) as pool:
        # imap_unordered streams results as workers finish; chunksize tuned
        # so each worker keeps busy on light per-cell work without
        # round-tripping every task through the queue.
        chunksize = max(1, len(tasks) // (int(n_workers) * 4))
        yield from pool.imap_unordered(worker, tasks, chunksize=chunksize)
