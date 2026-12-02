"""Stage B — post-fit per-antenna PWV anchor against per-spw τ_z.

See design.md §6. Given the Stage-A outputs
(`τ_z(scan, ant, spw)`, `σ_τ(scan, ant, spw)`) and a per-scan
:class:`tipopac.atmgrid.PwvGrid`, fit a single PWV per antenna by
weighted least-squares against ``τ_grid(PWV, ν_spw)``. σ_PWV comes from
the Cramér–Rao bound (Fisher information of the bilinear interpolant) —
no Hessian inversion, no SVD.

Also exposes :func:`compute_t_mean_grid` — the Stage-A Twmt input
(noise-K) per (scan, spw) sampled from the grid at each scan's unscaled
profile PWV. Stage A uses it in both public modes; cells where it is
NaN fall back to :func:`tipopac.physics.mean_radiating_T`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence

import numpy as np
import xarray as xr
from scipy.optimize import minimize_scalar

from tipopac.atmgrid import (
    DEFAULT_PWV_MAX_MM,
    DEFAULT_PWV_MIN_MM,
    DEFAULT_PWV_STEP_MM,
    PwvGrid,
)
from tipopac.bands import HIGH_FREQ_DEFAULT
from tipopac.fit import _TAU_BOUND_TOL, _TAU_HI
from tipopac.timeutils import assign_groups

_log = logging.getLogger(__name__)

__all__ = [
    "anchor_pwv",
    "anchor_pwv_grouped",
    "attach_stage_b",
    "compute_t_mean_grid",
    "pwv_at_bound",
    "pwv_grid_bounds",
    "write_am_curve",
]


# Default PWV search range; the grid axis caps the actual search.
_PWV_MIN_MM: float = DEFAULT_PWV_MIN_MM
_PWV_MAX_MM: float = DEFAULT_PWV_MAX_MM

# Upper-bound exclusion threshold matching Stage A's clamped-τ margin,
# quantized through float32 so float32-stored Stage-A values at _TAU_HI - 1e-6
# are reliably caught.
_TAU_UPPER_VALID: float = float(np.float32(_TAU_HI - _TAU_BOUND_TOL))

_TAU_FLOOR_FRAC: dict[str, float] = {"K": 0.048, "Ka": 0.044, "Q": 0.046}


def _grid_pwv_bounds(grids: Sequence[PwvGrid]) -> tuple[float, float, float]:
    """Return ``(pwv_min_mm, pwv_max_mm, pwv_step_mm)`` for *grids*.

    Uses the intersection ``[max(min), min(max)]`` across grids (matching
    :func:`anchor_pwv`'s search bounds) and the largest median grid step,
    falling back to the default grid constants when *grids* is empty.
    """
    if not grids:
        return DEFAULT_PWV_MIN_MM, DEFAULT_PWV_MAX_MM, DEFAULT_PWV_STEP_MM
    lo = max(float(g.pwv_mm[0]) for g in grids)
    hi = min(float(g.pwv_mm[-1]) for g in grids)
    steps = [float(np.median(np.diff(g.pwv_mm))) for g in grids if g.pwv_mm.size >= 2]
    step = max(steps) if steps else DEFAULT_PWV_STEP_MM
    return lo, hi, step


def pwv_grid_bounds(ds: xr.Dataset) -> tuple[float, float, float]:
    """Return ``(pwv_min_mm, pwv_max_mm, pwv_step_mm)`` from ``ds.attrs``.

    Falls back to :data:`DEFAULT_PWV_MIN_MM`, :data:`DEFAULT_PWV_MAX_MM`,
    and :data:`DEFAULT_PWV_STEP_MM` for any absent or non-finite attr.
    """

    def _get(key: str, default: float) -> float:
        raw = ds.attrs.get(key)
        if raw is None:
            return default
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return default
        return val if np.isfinite(val) else default

    return (
        _get("pwv_grid_min_mm", DEFAULT_PWV_MIN_MM),
        _get("pwv_grid_max_mm", DEFAULT_PWV_MAX_MM),
        _get("pwv_grid_step_mm", DEFAULT_PWV_STEP_MM),
    )


def pwv_at_bound(
    pwv: np.ndarray,
    *,
    pwv_min_mm: float = _PWV_MIN_MM,
    pwv_max_mm: float = _PWV_MAX_MM,
    pwv_step_mm: float = DEFAULT_PWV_STEP_MM,
) -> np.ndarray:
    """True where *pwv* lies within one grid step of the search bounds."""
    pwv = np.asarray(pwv, dtype=np.float64)
    return (pwv <= pwv_min_mm + pwv_step_mm) | (pwv >= pwv_max_mm - pwv_step_mm)


def _tau_floor(
    bands: np.ndarray | None, grid: PwvGrid, freqs: np.ndarray
) -> np.ndarray:
    """Per-spw τ floor; zero without *bands* or a finite ``pwv_unscaled_mm``."""
    pwv0 = float(grid.pwv_unscaled_mm)
    if bands is None or not np.isfinite(pwv0):
        return np.zeros(freqs.size)
    fallback = max(_TAU_FLOOR_FRAC.values())
    frac = np.array([_TAU_FLOOR_FRAC.get(str(b), fallback) for b in bands])
    return frac * grid.lookup(pwv0, freqs)[0]


def anchor_pwv(
    tau_z: np.ndarray,
    tau_err: np.ndarray,
    grids: dict[int, PwvGrid],
    freqs_Hz: np.ndarray,
    *,
    bands: np.ndarray | None = None,
    pwv_min_mm: float = _PWV_MIN_MM,
    pwv_max_mm: float = _PWV_MAX_MM,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one PWV per antenna against per-(scan, spw) zenith opacity.

    Parameters
    ----------
    tau_z, tau_err:
        Per-(scan, ant, spw) zenith opacity and its uncertainty. Non-finite
        cells, non-positive τ_z (e.g. lower-bound-clamped fits), and
        non-positive σ_τ are dropped from the cost.
    grids:
        Per-scan :class:`PwvGrid`, keyed by *positional* scan index
        ``0..n_scan-1`` matching the first axis of *tau_z*. Scans missing
        from this dict are silently dropped from the cost for every
        antenna; they contribute nothing to PWV or σ_PWV.
    freqs_Hz:
        Spectral-window centre frequencies (Hz), shape ``(n_spw,)``,
        matching the third axis of *tau_z*.
    bands:
        Receiver band per spw. When given, each cell's σ_τ is widened in
        quadrature by ``f_band·τ_grid(pwv_unscaled_mm, ν)``, a floor that
        does not depend on the measured τ. ``None``, or a grid without a
        finite ``pwv_unscaled_mm``, applies no floor.

    Returns
    -------
    pwv_ant, pwv_err_ant:
        Shape ``(n_ant,)`` arrays of fitted PWV (mm) and σ_PWV (mm). NaN
        sentinels for antennas with zero contributing cells or zero
        Fisher information.

    Notes
    -----
    Under ``independent_tau_solve`` / ``tcal_solve`` mode, Stage A broadcasts
    ``tau_zenith(scan, spw)`` across all antennas while writing ``tau_err``
    only on passing antennas; :func:`attach_stage_b` broadcasts the shared
    error across antennas before calling ``anchor_pwv`` so all antennas keep
    identical shared PWV. Under ``independent_tau`` the τ_z varies per
    (scan, ant, spw) and the fit produces a distinct PWV per antenna.
    """
    if tau_z.shape != tau_err.shape:
        raise ValueError(f"tau_z shape {tau_z.shape} != tau_err shape {tau_err.shape}")
    if tau_z.ndim != 3:
        raise ValueError(f"tau_z must be 3-D (scan, ant, spw); got {tau_z.shape}")

    n_scan, n_ant, n_spw = tau_z.shape
    if freqs_Hz.shape != (n_spw,):
        raise ValueError(f"freqs_Hz shape {freqs_Hz.shape} != (n_spw={n_spw},)")

    # Restrict to scans we actually have a grid for, in positional order.
    scans_with_grid = [i for i in range(n_scan) if i in grids]
    freqs = freqs_Hz.astype(np.float64)
    floor = {i: _tau_floor(bands, grids[i], freqs) for i in scans_with_grid}

    pwv_ant = np.full(n_ant, np.nan, dtype=np.float64)
    pwv_err_ant = np.full(n_ant, np.nan, dtype=np.float64)

    for i_ant in range(n_ant):
        # Pull per-scan slices; mask non-finite cells.
        per_scan: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        for i_scan in scans_with_grid:
            tz = tau_z[i_scan, i_ant, :].astype(np.float64)
            te = tau_err[i_scan, i_ant, :].astype(np.float64)
            valid = np.isfinite(tz) & (tz > 0.0) & np.isfinite(te) & (te > 0.0)
            if not valid.any():
                continue
            te_eff = np.hypot(te[valid], floor[i_scan][valid])
            per_scan.append((i_scan, tz[valid], te_eff, freqs[valid]))

        if not per_scan:
            continue

        def _cost(pwv: float, _ps=per_scan) -> float:
            chi2 = 0.0
            for i_sc, tz, te, fv in _ps:
                tau_pred, _ = grids[i_sc].lookup(pwv, fv)
                r = (tz - tau_pred) / te
                chi2 += float(np.dot(r, r))
            return chi2

        # Anchor the search to the grid's actual range if narrower than ours.
        lo = max(pwv_min_mm, max(grids[i_sc].pwv_mm[0] for i_sc, *_ in per_scan))
        hi = min(pwv_max_mm, min(grids[i_sc].pwv_mm[-1] for i_sc, *_ in per_scan))
        if hi <= lo:
            continue

        res = minimize_scalar(_cost, bounds=(lo, hi), method="bounded")
        pwv_star = float(res.x)
        pwv_ant[i_ant] = pwv_star

        # Cramér–Rao σ_PWV at the fitted PWV.
        inv_var = 0.0
        for i_sc, _tz, te, fv in per_scan:
            dtau_dpwv = grids[i_sc].dtau_dpwv(pwv_star, fv)
            w = (dtau_dpwv / te) ** 2
            inv_var += float(np.sum(w))
        if inv_var > 0.0:
            pwv_err_ant[i_ant] = 1.0 / np.sqrt(inv_var)

    return pwv_ant, pwv_err_ant


def anchor_pwv_grouped(
    tau_z: np.ndarray,
    tau_err: np.ndarray,
    grids: dict[int, PwvGrid],
    freqs_Hz: np.ndarray,
    groups: np.ndarray,
    *,
    bands: np.ndarray | None = None,
    pwv_min_mm: float = _PWV_MIN_MM,
    pwv_max_mm: float = _PWV_MAX_MM,
) -> tuple[np.ndarray, np.ndarray]:
    """Run :func:`anchor_pwv` once per time group.

    Pooling every scan in an execution block into one PWV ignores the real
    time variation of the atmosphere (a TCAL block spans a day). *groups*
    assigns each positional scan index to a group — see
    :func:`tipopac.timeutils.assign_groups`.

    Restricting the cost to a group needs no change to :func:`anchor_pwv`:
    it already drops scans absent from *grids*, so each group is fit by
    passing a filtered grid dict.

    Returns ``(pwv, pwv_err)``, both shape ``(n_group, n_ant)``.
    """
    n_ant = tau_z.shape[1]
    n_group = int(groups.max()) + 1 if groups.size else 0
    pwv = np.full((n_group, n_ant), np.nan, dtype=np.float64)
    pwv_err = np.full((n_group, n_ant), np.nan, dtype=np.float64)

    for k in range(n_group):
        members = {i: g for i, g in grids.items() if groups[i] == k}
        if not members:
            continue
        pwv[k], pwv_err[k] = anchor_pwv(
            tau_z,
            tau_err,
            members,
            freqs_Hz,
            bands=bands,
            pwv_min_mm=pwv_min_mm,
            pwv_max_mm=pwv_max_mm,
        )
    return pwv, pwv_err


def attach_stage_b(
    ds: xr.Dataset,
    grids: dict[int, PwvGrid],
    freqs_Hz: np.ndarray,
    *,
    group_duration_s: float | None,
) -> None:
    """Fit the per-group PWV anchor and attach every Stage-B output to ``ds``.

    Writes the ``group`` coords, ``pwv``/``pwv_err``, and the dense am
    curve. *grids* is keyed by positional scan index, as
    :func:`anchor_pwv` expects.
    """
    # Stage B is fit per time group: pooling a whole execution block into
    # one PWV ignores the atmosphere's real time variation.
    t_start = ds.coords["scan_time_start"].values
    t_end = ds.coords["scan_time_end"].values
    groups = assign_groups(t_start, group_duration_s)
    n_group = int(groups.max()) + 1

    # tau_zenith is fit spillover-free (the η·Bg·airmass term lives inside
    # the Stage-A model), so PWV anchors on it directly — no de-bias step.
    # Across all bands, exclude bound-clamped opacities (tau <= 0 or
    # tau >= _TAU_HI - 1e-6), non-finite/non-positive errors, and hard
    # Stage-A failures. Restrict the σ_τ/τ <= 0.5 (fit_success) gate to
    # high-frequency tipping bands (Ku, K, Ka, Q) so degraded K/Ka/Q tips
    # cannot pull PWV low while explicit low-band (C, X, …) runs retain
    # positive interior low-SNR fits without 2σ upward Eddington bias.
    tau_z_in = ds["tau_zenith"]
    tau_err_in = ds["tau_err"]
    shared_tau = ds.attrs.get("mode") in ("tcal_solve", "independent_tau_solve")

    if shared_tau:
        # Under shared-τ global modes, non-passing antennas may carry NaN
        # tau_err while tau_zenith broadcasts across all antennas. Broadcast
        # the shared joint tau_err from valid passing cells so every antenna
        # sees the identical SPW set and keeps identical shared PWV (§6).
        err_valid = tau_err_in.where(np.isfinite(tau_err_in) & (tau_err_in > 0.0))
        if "fit_reason" in ds.data_vars:
            err_valid = err_valid.where(
                ds["fit_reason"].isin(["ok", "poorly_identified"])
            )
        err_count = err_valid.count(dim="antenna")
        shared_err = err_valid.fillna(0.0).sum(dim="antenna") / err_count.where(
            err_count > 0
        )
        tau_err_in = xr.broadcast(shared_err, tau_err_in)[0].transpose(*tau_err_in.dims)

    keep = (
        np.isfinite(tau_z_in)
        & (tau_z_in > 0.0)
        & (tau_z_in < _TAU_UPPER_VALID)
        & np.isfinite(tau_err_in)
        & (tau_err_in > 0.0)
    )
    if "fit_reason" in ds.data_vars:
        reason_ok = ds["fit_reason"].isin(["ok", "poorly_identified"])
        if shared_tau:
            reason_ok = reason_ok.any(dim="antenna")
        keep = keep & reason_ok
    if "fit_success" in ds.data_vars:
        ok = ds["fit_success"]
        if shared_tau:
            ok = ok.any(dim="antenna")
        bands_arr = np.asarray(ds.coords["band"].values, dtype=str)
        high_freq = xr.DataArray(np.isin(bands_arr, HIGH_FREQ_DEFAULT), dims=("spw",))
        keep = keep & (~high_freq | ok)

    tau_z_in = tau_z_in.where(keep)
    tau_err_in = tau_err_in.where(keep)

    all_grids = list(grids.values())
    grid_min, grid_max, grid_step = _grid_pwv_bounds(all_grids)
    search_lo = min(float(g.pwv_mm[0]) for g in all_grids) if all_grids else _PWV_MIN_MM
    search_hi = (
        max(float(g.pwv_mm[-1]) for g in all_grids) if all_grids else _PWV_MAX_MM
    )
    pwv, pwv_err = anchor_pwv_grouped(
        tau_z_in.values,
        tau_err_in.values,
        grids,
        freqs_Hz,
        groups,
        bands=ds.coords["band"].values,
        pwv_min_mm=search_lo,
        pwv_max_mm=search_hi,
    )
    ds.attrs["stage_b_tau_floor"] = json.dumps(_TAU_FLOOR_FRAC)
    ds.attrs["pwv_grid_min_mm"] = float(grid_min)
    ds.attrs["pwv_grid_max_mm"] = float(grid_max)
    ds.attrs["pwv_grid_step_mm"] = float(grid_step)
    # A real `group` index coord, so select_group's .sel is label-based.
    ds.coords["group"] = np.arange(n_group, dtype=np.int32)
    ds.coords["scan_group"] = (("scan",), groups)
    ds.coords["group_time_start"] = (
        ("group",),
        np.array([t_start[groups == k].min() for k in range(n_group)]),
    )
    ds.coords["group_time_end"] = (
        ("group",),
        np.array([t_end[groups == k].max() for k in range(n_group)]),
    )
    ds["pwv"] = (("group", "antenna"), pwv.astype(np.float32))
    ds["pwv_err"] = (("group", "antenna"), pwv_err.astype(np.float32))
    ant_names = np.asarray(ds["antenna"].values, dtype=str)
    for k in range(n_group):
        group_grids = [g for i, g in grids.items() if groups[i] == k]
        g_min, g_max, g_step = _grid_pwv_bounds(group_grids)
        at_bound = pwv_at_bound(
            pwv[k], pwv_min_mm=g_min, pwv_max_mm=g_max, pwv_step_mm=g_step
        )
        if at_bound.any():
            _log.warning(
                "Group %d: PWV is within one grid step of the %g–%g mm search "
                "range for %s; the true PWV may lie outside it",
                k,
                g_min,
                g_max,
                ", ".join(ant_names[at_bound]),
            )
    write_am_curve(ds, grids, pwv, groups)


def write_am_curve(
    ds: xr.Dataset,
    grids: dict[int, PwvGrid],
    pwv: np.ndarray,
    groups: np.ndarray,
) -> None:
    """Populate ``ds['am_freq_grid']`` and ``ds['am_tau']`` from Stage-B artifacts.

    Stage A+B reuses the per-scan :class:`PwvGrid` and the fitted per-antenna
    PWV — no second am run, no second open-meteo fetch. One dense curve per
    time group, sampled at that group's median fitted PWV, on the frequency
    axis shared by every grid.

    Parameters
    ----------
    ds:
        Mutated in place. ``am_freq_grid`` is written with shape ``(n_freq,)``
        and ``am_tau`` with shape ``(n_group, n_freq)``, both float64.
    grids:
        Per-scan :class:`PwvGrid` — same dict passed to :func:`anchor_pwv`.
        Must contain at least one grid, and all grids must share an identical
        ``freq_Hz`` axis (true by construction in
        :meth:`tipopac.api.TippingAnalysis.build_atm_grids`, which uses the
        same ``freq_min_Hz``/``freq_max_Hz``/``freq_step_Hz`` for every scan).
    pwv:
        Per-(group, antenna) PWV (mm) from :func:`anchor_pwv_grouped`. NaN
        values are ignored when picking each group's representative PWV; a
        group whose antennas are all NaN falls back to its *own* grid's
        ``pwv_unscaled_mm``.
    groups:
        Group index per positional scan index, as returned by
        :func:`tipopac.timeutils.assign_groups`.
    """
    if not grids:
        raise ValueError("write_am_curve requires at least one PwvGrid")

    grid_iter = iter(grids.values())
    ref_grid = next(grid_iter)
    for other in grid_iter:
        if not np.array_equal(other.freq_Hz, ref_grid.freq_Hz):
            raise ValueError(
                "PwvGrid freq_Hz axes disagree across scans — "
                "write_am_curve assumes a single shared frequency grid"
            )

    n_group = pwv.shape[0]
    tau = np.full((n_group, ref_grid.freq_Hz.size), np.nan, dtype=np.float64)
    for k in range(n_group):
        members = [g for i, g in grids.items() if groups[i] == k]
        group_grid = members[0] if members else ref_grid
        pwv_repr = (
            float(np.nanmedian(pwv[k]))
            if np.any(np.isfinite(pwv[k]))
            else float(group_grid.pwv_unscaled_mm)
        )
        tau[k], _ = group_grid.lookup(pwv_repr, group_grid.freq_Hz)

    ds["am_freq_grid"] = (("frequency_dense",), ref_grid.freq_Hz.astype(np.float64))
    ds["am_tau"] = (("group", "frequency_dense"), tau)


def compute_t_mean_grid(
    grids: dict[int, PwvGrid],
    freqs_Hz: np.ndarray,
    *,
    n_scan: int | None = None,
) -> np.ndarray:
    """Sample Stage-A T_mean (noise K) from each scan's grid.

    For each scan present in *grids*, looks up the bilinear-interpolated
    ``T_mean(ν_spw)`` at the grid's ``pwv_unscaled_mm`` (the profile's
    native PWV). :attr:`PwvGrid.tmean` is already Rayleigh-Jeans noise K,
    so no further :func:`tipopac.physics.k2nt` is applied here. Rows for
    scans missing from *grids* are filled with NaN, signalling Stage A to
    fall back to the Ulvestad surface-temperature heuristic for those cells
    — that path *does* apply ``k2nt``, since its input is kinetic.

    Parameters
    ----------
    grids:
        Per-scan PwvGrid, keyed by positional scan index ``0..n_scan-1``.
    freqs_Hz:
        Spectral-window centre frequencies, shape ``(n_spw,)``.
    n_scan:
        Number of scans in the parent dataset. When ``None`` it is
        inferred as ``max(keys) + 1`` — but this misses trailing-scan
        build failures; callers that know the dataset shape should pass
        it explicitly.

    Returns
    -------
    t_mean:
        Shape ``(n_scan, n_spw)`` noise-K array suitable to pass as the
        ``t_mean`` kwarg to :func:`tipopac.fit.fit_dataset`.
    """
    if not grids:
        raise ValueError("compute_t_mean_grid requires at least one PwvGrid")

    if n_scan is None:
        n_scan = max(grids) + 1
    n_spw = int(freqs_Hz.shape[0])
    t_mean = np.full((n_scan, n_spw), np.nan, dtype=np.float64)
    freqs_d = freqs_Hz.astype(np.float64)
    for i_scan, grid in grids.items():
        # PwvGrid.tmean is already Rayleigh-Jeans noise K — the Planck→RJ
        # conversion happens inside the grid, before the CMB subtraction.
        # Applying k2nt here too would double-convert.
        _tau, tmean_rj = grid.lookup(float(grid.pwv_unscaled_mm), freqs_d)
        t_mean[i_scan, :] = tmean_rj
    return t_mean
