"""Canonical `xarray.Dataset` schema for tipopac.

The schema is defined in design.md §4. This module exposes the contract
(`INPUT_DATA_VARS`, `REQUIRED_COORDS`, `OPTIONAL_DATA_VARS`, `POL_VALUES`),
a validator (`validate`), and the flag-respecting projection helper
(`apply_flags`) used by every reduction over the time axis.
"""

from __future__ import annotations

import enum
import logging

import numpy as np
import xarray as xr

__all__ = [
    "FLAG_MASKS",
    "FLAG_MEANINGS",
    "INPUT_DATA_VARS",
    "OPTIONAL_COORDS",
    "OPTIONAL_DATA_VARS",
    "POL_VALUES",
    "REQUIRED_COORDS",
    "VLA_CLIMATOLOGICAL_SURFACE_T_K",
    "FlagBit",
    "SchemaError",
    "antenna_weighted_tau",
    "apply_flags",
    "flagged",
    "inverse_variance_mean",
    "select_group",
    "surface_T_mean",
    "validate",
]

_log = logging.getLogger(__name__)

VLA_CLIMATOLOGICAL_SURFACE_T_K: float = 284.7


class SchemaError(ValueError):
    """Raised when a dataset does not conform to the §4 contract."""


class FlagBit(enum.IntFlag):
    """Reason bits OR-ed into the uint8 `flag` variable (design.md §4)."""

    NO_DATA = 1
    ONLINE = 2
    USER = 4
    SHADOW = 8
    DRIVE = 16


FLAG_MASKS: np.ndarray = np.array([int(b) for b in FlagBit], dtype=np.uint8)
FLAG_MEANINGS: str = " ".join(str(b.name).lower() for b in FlagBit)


INPUT_DATA_VARS: dict[str, tuple[tuple[str, ...], np.dtype]] = {
    "switched_diff": (
        ("scan", "antenna", "spw", "polarization", "time"),
        np.dtype(np.float32),
    ),
    "switched_sum": (
        ("scan", "antenna", "spw", "polarization", "time"),
        np.dtype(np.float32),
    ),
    "zenith_angle": (("scan", "antenna", "time"), np.dtype(np.float32)),
    "azimuth": (("scan", "antenna", "time"), np.dtype(np.float32)),
    "tcal_ref": (("antenna", "spw", "polarization"), np.dtype(np.float32)),
    "weather_T": (("scan", "time"), np.dtype(np.float32)),
    "weather_P": (("scan", "time"), np.dtype(np.float32)),
    "weather_RH": (("scan", "time"), np.dtype(np.float32)),
    "exposure_time": (("scan", "time"), np.dtype(np.float32)),
    "flag": (
        ("scan", "antenna", "spw", "polarization", "time"),
        np.dtype(np.uint8),
    ),
}

REQUIRED_COORDS: dict[str, tuple[tuple[str, ...], np.dtype]] = {
    "frequency": (("spw",), np.dtype(np.float64)),
    "bandwidth": (("spw",), np.dtype(np.float64)),
    "band": (("spw",), np.dtype("U4")),
    "antenna_position": (("antenna", "xyz"), np.dtype(np.float64)),
    "dish_diameter": (("antenna",), np.dtype(np.float64)),
    "scan_time_start": (("scan",), np.dtype(np.float64)),
    "scan_time_end": (("scan",), np.dtype(np.float64)),
    "time_utc": (("scan", "time"), np.dtype(np.float64)),
}

OPTIONAL_DATA_VARS: dict[str, tuple[tuple[str, ...], np.dtype]] = {
    "Tsys": (
        ("scan", "antenna", "spw", "polarization", "time"),
        np.dtype(np.float32),
    ),
    "sigma_Tsys": (
        ("scan", "antenna", "spw", "polarization", "time"),
        np.dtype(np.float32),
    ),
    "compression_beta": (
        ("scan", "antenna", "spw", "polarization"),
        np.dtype(np.float32),
    ),
    "compression_sref": (
        ("scan", "antenna", "spw", "polarization"),
        np.dtype(np.float32),
    ),
    "compression_reason": (("scan", "antenna", "spw", "polarization"), np.dtype("O")),
    "tau_zenith": (("scan", "antenna", "spw"), np.dtype(np.float32)),
    "tau_err": (("scan", "antenna", "spw"), np.dtype(np.float32)),
    "T0": (("scan", "antenna", "spw", "polarization"), np.dtype(np.float32)),
    "T0_tip": (("scan", "antenna", "spw", "polarization"), np.dtype(np.float32)),
    "rho": (("scan", "antenna", "spw"), np.dtype(np.float32)),
    "rho_err": (("scan", "antenna", "spw"), np.dtype(np.float32)),
    "tcal_fit": (
        ("scan", "antenna", "spw", "polarization"),
        np.dtype(np.float32),
    ),
    "sigma_tcal": (
        ("scan", "antenna", "spw", "polarization"),
        np.dtype(np.float32),
    ),
    "sigma_T0": (("scan", "antenna", "spw", "polarization"), np.dtype(np.float32)),
    "Twmt": (("scan", "spw"), np.dtype(np.float32)),
    "fit_success": (("scan", "antenna", "spw"), np.dtype(np.bool_)),
    "fit_reason": (("scan", "antenna", "spw"), np.dtype("O")),
    "am_freq_grid": (("frequency_dense",), np.dtype(np.float64)),
    "am_tau": (("group", "frequency_dense"), np.dtype(np.float64)),
    # Post-fit atmospheric anchor (design.md §6)
    "pwv": (("group", "antenna"), np.dtype(np.float32)),
    "pwv_err": (("group", "antenna"), np.dtype(np.float32)),
    # Atmospheric profile attached by fetch_atm_profile. Per-scan with index
    # 0 = each scan's own surface, NaN-padded at the trailing edge.
    "atm_pressure": (("scan", "atm_level"), np.dtype(np.float64)),
    "atm_temperature": (("scan", "atm_level"), np.dtype(np.float32)),
    "atm_h2o_vmr": (("scan", "atm_level"), np.dtype(np.float32)),
    "surface_pressure_hPa": (("scan",), np.dtype(np.float64)),
    "pwv_profile_source": (("scan",), np.dtype("O")),
    "pwv_model": (("scan",), np.dtype(np.float32)),
    "cloud_cover": (("scan", "cloud_layer"), np.dtype(np.float32)),
    "tau_resid_frac": (("scan",), np.dtype(np.float32)),
    "tau_resid_rms": (("group",), np.dtype(np.float32)),
    "tau_resid_mean": (("group",), np.dtype(np.float32)),
    "pwv_kaq": (("scan",), np.dtype(np.float32)),
    "pwv_kaq_err": (("scan",), np.dtype(np.float32)),
    "pwv_kaq_excess": (("scan",), np.dtype(np.float32)),
    "cloud_suspect": (("group",), np.dtype(np.bool_)),
}

# Written by fit() alongside the group-dimensioned vars above.
OPTIONAL_COORDS: dict[str, tuple[tuple[str, ...], np.dtype]] = {
    "scan_group": (("scan",), np.dtype(np.int32)),
    "group_time_start": (("group",), np.dtype(np.float64)),
    "group_time_end": (("group",), np.dtype(np.float64)),
}

POL_VALUES: tuple[str, ...] = ("R", "L")

_REQUIRED_DIMS: tuple[str, ...] = (
    "scan",
    "antenna",
    "spw",
    "polarization",
    "time",
    "xyz",
)


def _dtype_matches(actual: np.dtype, expected: np.dtype) -> bool:
    if expected == np.dtype("O"):
        return actual == np.dtype("O")
    return np.issubdtype(actual, expected) and actual.itemsize == expected.itemsize


def _check_var(
    ds: xr.Dataset,
    name: str,
    expected_dims: tuple[str, ...],
    expected_dtype: np.dtype,
    *,
    kind: str,
) -> None:
    da = ds[name]
    if tuple(da.dims) != expected_dims:
        raise SchemaError(
            f"{kind} {name!r} has dims {tuple(da.dims)}, expected {expected_dims}"
        )
    if not _dtype_matches(da.dtype, expected_dtype):
        raise SchemaError(
            f"{kind} {name!r} has dtype {da.dtype}, expected {expected_dtype}"
        )


def validate(ds: xr.Dataset) -> None:
    """Assert that `ds` conforms to the canonical schema (design.md §4).

    Required dims, coords, and input data vars must be present with the
    listed dim signature and dtype. Optional vars (fit results, am output)
    are tolerated when absent but must match the contract when present.

    Raises `SchemaError` on the first mismatch.
    """
    for dim in _REQUIRED_DIMS:
        if dim not in ds.dims:
            raise SchemaError(f"missing required dim {dim!r}")
        if ds.sizes[dim] == 0:
            raise SchemaError(f"dim {dim!r} has length 0")

    if "polarization" not in ds.coords:
        raise SchemaError("missing required coord 'polarization'")
    pol_values = tuple(str(v) for v in ds.coords["polarization"].values.tolist())
    if pol_values != POL_VALUES:
        raise SchemaError(f"polarization coord is {pol_values}, expected {POL_VALUES}")

    for name, (dims, dtype) in REQUIRED_COORDS.items():
        if name not in ds.coords:
            raise SchemaError(f"missing required coord {name!r}")
        _check_var(ds, name, dims, dtype, kind="coord")

    for name, (dims, dtype) in INPUT_DATA_VARS.items():
        if name not in ds.data_vars:
            raise SchemaError(f"missing required data var {name!r}")
        _check_var(ds, name, dims, dtype, kind="data var")

    if ds["flag"].shape != ds["switched_diff"].shape:
        raise SchemaError(
            f"flag shape {ds['flag'].shape} does not match "
            f"switched_diff shape {ds['switched_diff'].shape}"
        )

    for name, (dims, dtype) in OPTIONAL_DATA_VARS.items():
        if name in ds.data_vars:
            _check_var(ds, name, dims, dtype, kind="optional data var")

    for name, (dims, dtype) in OPTIONAL_COORDS.items():
        if name in ds.coords:
            _check_var(ds, name, dims, dtype, kind="optional coord")


def flagged(flag: xr.DataArray) -> xr.DataArray:
    """Return the bool mask of cells carrying any flag reason."""
    return flag != 0


def apply_flags(
    ds: xr.Dataset, var: str, *, joint_over: tuple[str, ...] = ()
) -> xr.DataArray:
    """Return `ds[var]` with flagged (or NaN-pad-flagged) samples masked.

    For full-rank variables this is `ds[var].where(ds.flag == 0)`. For
    partial-rank variables (e.g. `weather_T(scan, time)`,
    `zenith_angle(scan, antenna, time)`) the flag array is first reduced
    over the dims the variable lacks via `.any` — a `(scan, time)` sample
    counts as flagged if any `(antenna, spw, polarization)` cell at that
    sample is flagged.

    `joint_over` names dims to reduce with `.any` even when `var` carries
    them: `joint_over=("polarization",)` gives the joint-R/L masking that
    `fit.valid_samples` applies on the numpy fit path.

    Callers must use this helper instead of touching `ds[var]` directly
    for any reduction over the `time` axis (Tsys statistics, residual σ,
    σ-clip masking) — see design.md §4.1 "Representation choices".
    """
    da = ds[var]
    mask = flagged(ds["flag"])
    reduce_dims = tuple(d for d in mask.dims if d not in da.dims or d in joint_over)
    if reduce_dims:
        mask = mask.any(dim=reduce_dims)
    return da.where(~mask)


def surface_T_mean(ds: xr.Dataset) -> xr.DataArray:
    """Return the per-scan mean surface temperature `(scan,)` in K.

    The canonical `T_surf`: the Stage-A Twmt fallback and spillover term
    (`fit`), the Stage-C spillover term (`tcal`), and the `predicted_tsys`
    reconstruction must all read this, so the residual a plot shows is the
    residual the fit minimised. Station-level weather takes no flag mask
    (design.md §4.1); the NaN pad drops out of the mean, and a scan with no
    finite sample falls back to `VLA_CLIMATOLOGICAL_SURFACE_T_K`.
    """
    mean = ds["weather_T"].mean(dim="time")
    missing = ~np.isfinite(mean)
    if bool(missing.any()):
        _log.debug(
            "no station weather on %d of %d scans; T_surf falls back to %.1f K",
            int(missing.sum()),
            mean.sizes["scan"],
            VLA_CLIMATOLOGICAL_SURFACE_T_K,
        )
    return mean.where(~missing, VLA_CLIMATOLOGICAL_SURFACE_T_K)


def select_group(ds: xr.Dataset, group: int) -> xr.Dataset:
    """Return the slice of `ds` belonging to time group `group`.

    The `group` dim is kept at length 1 rather than dropped, so the result
    still satisfies the §4 contract and `validate` applies to it unchanged.
    Output writers (plots, tables, caltables) run against this slice instead
    of threading a group argument through every builder.
    """
    if "scan_group" not in ds.coords:
        raise SchemaError(
            "select_group requires the 'scan_group' coord; run fit() first"
        )
    scans = np.flatnonzero(ds.coords["scan_group"].values == group)
    if scans.size == 0:
        raise SchemaError(f"no scans in group {group}")
    return ds.isel(scan=scans).sel(group=[group])


_SHARED_TAU_MODES: frozenset[str] = frozenset({"independent_tau_solve", "tcal_solve"})
_PER_ANTENNA_MODES: frozenset[str] = frozenset({"independent_tau", "tau_per_antenna"})


def _is_shared_tau(
    ds: xr.Dataset,
    tau_valid: xr.DataArray,
    err_valid: xr.DataArray,
    *,
    rtol: float = 1e-6,
) -> bool:
    """Whether *ds* carries one broadcast joint τ rather than independent per-antenna fits.

    Checks ``ds.attrs["mode"]`` first; when the mode attr is absent or unknown,
    falls back to testing whether all contributing antennas in every ``(scan, spw)``
    with ≥ 2 valid antennas carry identical ``(tau_zenith, tau_err)``.
    """
    mode = ds.attrs.get("mode")
    if mode in _SHARED_TAU_MODES:
        return True
    if mode in _PER_ANTENNA_MODES:
        return False

    t_arr = tau_valid.transpose("scan", "spw", "antenna").values
    e_arr = err_valid.transpose("scan", "spw", "antenna").values
    comp = (np.isfinite(t_arr) & np.isfinite(e_arr)).sum(axis=-1) >= 2
    if not comp.any():
        return False
    t_c = t_arr[comp]
    e_c = e_arr[comp]
    return bool(
        np.allclose(
            np.nanmin(t_c, axis=-1), np.nanmax(t_c, axis=-1), rtol=rtol, atol=0.0
        )
        and np.allclose(
            np.nanmin(e_c, axis=-1), np.nanmax(e_c, axis=-1), rtol=rtol, atol=0.0
        )
    )


def antenna_weighted_tau(
    ds: xr.Dataset, *, only_success: bool = False
) -> tuple[xr.DataArray, xr.DataArray]:
    """Return the antenna-reduced ``(tau, err)``, both dims ``(scan, spw)``.

    The canonical reduction over the antenna axis — opacity is a property of
    the sky, not of an antenna, so every consumer that collapses antennas
    (the measured-τ table, the τ-vs-frequency overlay, the TOpac caltable,
    cloud diagnostics) must route through this rather than averaging by hand.

    For independent per-antenna fits, this is the 1/σ² inverse-variance mean.
    For shared-τ global fits (``mode`` in ``("independent_tau_solve",
    "tcal_solve")``, or antenna-degenerate ``(tau_zenith, tau_err)`` when
    ``mode`` is absent), the broadcast copies represent one joint fit rather
    than K independent measurements, so the joint ``(tau, err)`` is returned
    without deflating ``err`` by √K.

    Cells with non-finite or non-positive τ (such as boundary-clamped
    ``tau_zenith == 0``) or non-positive σ carry zero weight; when
    *only_success* is True and ``fit_success`` is present on *ds*, cells
    with ``fit_success == False`` are also excluded. A ``(scan, spw)`` with
    no contributing antenna yields NaN in both outputs.
    """
    tau = ds["tau_zenith"].astype(np.float64)
    err = ds["tau_err"].astype(np.float64)
    keep = np.isfinite(tau) & (tau > 0.0) & np.isfinite(err) & (err > 0.0)
    if only_success and "fit_success" in ds.data_vars:
        keep = keep & ds["fit_success"]
    tau_valid = tau.where(keep)
    err_valid = err.where(keep)
    tau_mean, err_mean = inverse_variance_mean(tau_valid, err_valid, dim="antenna")
    if _is_shared_tau(ds, tau_valid, err_valid):
        n_valid = keep.sum(dim="antenna").astype(np.float64)
        err_mean = err_mean * np.sqrt(n_valid.where(n_valid > 0.0))
    return tau_mean.transpose("scan", "spw"), err_mean.transpose("scan", "spw")


def inverse_variance_mean(
    values: xr.DataArray, err: xr.DataArray, *, dim: str | list[str]
) -> tuple[xr.DataArray, xr.DataArray]:
    """Return the 1/σ²-weighted `(mean, err)` of `values` over `dim`."""
    values = values.astype(np.float64)
    err = err.astype(np.float64)

    err = err.where(np.isfinite(values) & (err > 0.0))
    weight = (1.0 / err**2).fillna(0.0)
    weight_sum = weight.sum(dim=dim).where(lambda w: w > 0.0)
    mean = (values.fillna(0.0) * weight).sum(dim=dim) / weight_sum
    return mean, (1.0 / weight_sum) ** 0.5
