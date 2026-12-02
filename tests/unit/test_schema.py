"""Unit tests for `tipopac.schema` (design.md §4)."""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pytest
import xarray as xr

from tipopac.schema import (
    POL_VALUES,
    VLA_CLIMATOLOGICAL_SURFACE_T_K,
    FlagBit,
    SchemaError,
    antenna_weighted_tau,
    apply_flags,
    flagged,
    inverse_variance_mean,
    select_group,
    surface_T_mean,
    validate,
)
from tipopac.timeutils import assign_groups


def make_minimal_ds(
    n_scans: int = 2,
    n_ant: int = 3,
    n_spw: int = 2,
    n_time: int = 4,
    *,
    with_fit_results: bool = False,
) -> xr.Dataset:
    """Build a dataset conforming to the schema's input contract."""
    n_pol = len(POL_VALUES)
    full_shape = (n_scans, n_ant, n_spw, n_pol, n_time)
    full_dims = ("scan", "antenna", "spw", "polarization", "time")

    rng = np.random.default_rng(0)

    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {
        "switched_diff": (
            full_dims,
            rng.standard_normal(full_shape).astype(np.float32),
        ),
        "switched_sum": (
            full_dims,
            rng.standard_normal(full_shape).astype(np.float32),
        ),
        "zenith_angle": (
            ("scan", "antenna", "time"),
            rng.uniform(20.0, 70.0, (n_scans, n_ant, n_time)).astype(np.float32),
        ),
        "azimuth": (
            ("scan", "antenna", "time"),
            np.full((n_scans, n_ant, n_time), 5.0, dtype=np.float32),
        ),
        "tcal_ref": (
            ("antenna", "spw", "polarization"),
            np.ones((n_ant, n_spw, n_pol), dtype=np.float32),
        ),
        "weather_T": (
            ("scan", "time"),
            np.full((n_scans, n_time), 280.0, dtype=np.float32),
        ),
        "weather_P": (
            ("scan", "time"),
            np.full((n_scans, n_time), 85000.0, dtype=np.float32),
        ),
        "weather_RH": (
            ("scan", "time"),
            np.full((n_scans, n_time), 0.3, dtype=np.float32),
        ),
        "exposure_time": (
            ("scan", "time"),
            np.full((n_scans, n_time), 1.0, dtype=np.float32),
        ),
        "flag": (full_dims, np.zeros(full_shape, dtype=np.uint8)),
    }

    freqs = np.linspace(1.0e9, 50.0e9, n_spw).astype(np.float64)
    coords: dict[str, tuple[tuple[str, ...], np.ndarray]] = {
        "polarization": (("polarization",), np.array(POL_VALUES)),
        "frequency": (("spw",), freqs),
        "bandwidth": (
            ("spw",),
            np.full(n_spw, 2.0e9, dtype=np.float64),
        ),
        "band": (
            ("spw",),
            np.full(n_spw, "K", dtype="U4"),
        ),
        "antenna_position": (
            ("antenna", "xyz"),
            np.zeros((n_ant, 3), dtype=np.float64),
        ),
        "dish_diameter": (("antenna",), np.full(n_ant, 25.0)),
        "scan_time_start": (
            ("scan",),
            np.arange(n_scans, dtype=np.float64) * 3600.0,
        ),
        "scan_time_end": (
            ("scan",),
            np.arange(n_scans, dtype=np.float64) * 3600.0 + 60.0,
        ),
        "time_utc": (
            ("scan", "time"),
            np.tile(np.arange(n_time, dtype=np.float64), (n_scans, 1))
            + np.arange(n_scans, dtype=np.float64)[:, None] * 3600.0,
        ),
    }

    ds = xr.Dataset(data_vars=data_vars, coords=coords)

    if with_fit_results:
        ds["Tsys"] = (full_dims, np.full(full_shape, 100.0, dtype=np.float32))
        ds["tau_zenith"] = (
            ("scan", "antenna", "spw"),
            np.full((n_scans, n_ant, n_spw), 0.05, dtype=np.float32),
        )
        ds["tau_err"] = (
            ("scan", "antenna", "spw"),
            np.full((n_scans, n_ant, n_spw), 0.001, dtype=np.float32),
        )
        ds["T0"] = (
            ("scan", "antenna", "spw", "polarization"),
            np.full((n_scans, n_ant, n_spw, n_pol), 50.0, dtype=np.float32),
        )
        ds["tcal_fit"] = (
            ("scan", "antenna", "spw", "polarization"),
            np.full((n_scans, n_ant, n_spw, n_pol), 1.0, dtype=np.float32),
        )
        ds["sigma_tcal"] = (
            ("scan", "antenna", "spw", "polarization"),
            np.full((n_scans, n_ant, n_spw, n_pol), 0.01, dtype=np.float32),
        )
        ds["fit_success"] = (
            ("scan", "antenna", "spw"),
            np.ones((n_scans, n_ant, n_spw), dtype=np.bool_),
        )
        ds["fit_reason"] = (
            ("scan", "antenna", "spw"),
            np.full((n_scans, n_ant, n_spw), "ok", dtype=object),
        )
        # Stage-B group artifacts. Scans are 1 h apart, so a 60 s window
        # puts each in its own group.
        groups = assign_groups(ds.coords["scan_time_start"].values, 60.0)
        n_group = int(groups.max()) + 1
        ds.coords["group"] = np.arange(n_group, dtype=np.int32)
        ds.coords["scan_group"] = (("scan",), groups)
        ds.coords["group_time_start"] = (
            ("group",),
            np.arange(n_group, dtype=np.float64) * 3600.0,
        )
        ds.coords["group_time_end"] = (
            ("group",),
            np.arange(n_group, dtype=np.float64) * 3600.0 + 60.0,
        )
        ds["pwv"] = (("group", "antenna"), np.full((n_group, n_ant), 5.0, np.float32))
        ds["pwv_err"] = (
            ("group", "antenna"),
            np.full((n_group, n_ant), 0.1, np.float32),
        )
        ds["am_freq_grid"] = (("frequency_dense",), freqs.copy())
        ds["am_tau"] = (
            ("group", "frequency_dense"),
            np.full((n_group, n_spw), 0.05, dtype=np.float64),
        )

    return ds


def test_validate_passes_on_minimal_ds() -> None:
    assert validate(make_minimal_ds()) is None


def test_validate_passes_with_fit_results() -> None:
    assert validate(make_minimal_ds(with_fit_results=True)) is None


def test_validate_passes_with_atm_provenance_vars() -> None:
    """Optional surface_pressure_hPa / pwv_profile_source must validate."""
    ds = make_minimal_ds()
    n_scan = ds.sizes["scan"]
    ds["surface_pressure_hPa"] = (
        ("scan",),
        np.full(n_scan, 850.0, dtype=np.float64),
    )
    ds["pwv_profile_source"] = (
        ("scan",),
        np.full(n_scan, "afgl_midlatitude_summer", dtype=object),
    )
    assert validate(ds) is None


def test_dataset_with_atm_provenance_vars_roundtrips_to_netcdf(tmp_path) -> None:
    """The previous attrs were dicts and could not be serialized to netCDF."""
    ds = make_minimal_ds()
    n_scan = ds.sizes["scan"]
    ds["surface_pressure_hPa"] = (
        ("scan",),
        np.full(n_scan, 850.0, dtype=np.float64),
    )
    ds["pwv_profile_source"] = (
        ("scan",),
        np.array(["open_meteo"] * n_scan, dtype=object),
    )

    out = tmp_path / "ds.nc"
    ds.to_netcdf(out)
    import xarray as xr  # noqa: PLC0415 — local import for the round-trip

    rt = xr.open_dataset(out)
    try:
        np.testing.assert_array_equal(
            rt["surface_pressure_hPa"].values,
            ds["surface_pressure_hPa"].values,
        )
        rt_sources = [str(v) for v in rt["pwv_profile_source"].values]
        assert rt_sources == ["open_meteo"] * n_scan
    finally:
        rt.close()


def test_validate_rejects_wrong_dtype() -> None:
    ds = make_minimal_ds()
    ds["switched_diff"] = ds["switched_diff"].astype(np.float64)
    with pytest.raises(SchemaError, match="switched_diff"):
        validate(ds)


def test_validate_rejects_missing_var() -> None:
    ds = make_minimal_ds().drop_vars("tcal_ref")
    with pytest.raises(SchemaError, match="tcal_ref"):
        validate(ds)


def test_validate_rejects_wrong_dim_order() -> None:
    ds = make_minimal_ds()
    ds["switched_diff"] = ds["switched_diff"].transpose(
        "antenna", "scan", "spw", "polarization", "time"
    )
    with pytest.raises(SchemaError, match="switched_diff"):
        validate(ds)


def test_validate_rejects_bad_polarization() -> None:
    ds = make_minimal_ds()
    ds = ds.assign_coords(polarization=np.array(["X", "Y"]))
    with pytest.raises(SchemaError, match="polarization"):
        validate(ds)


def test_validate_rejects_optional_dtype_drift() -> None:
    ds = make_minimal_ds()
    ds["tau_zenith"] = (
        ("scan", "antenna", "spw"),
        np.zeros(
            (ds.sizes["scan"], ds.sizes["antenna"], ds.sizes["spw"]),
            dtype=np.float64,
        ),
    )
    with pytest.raises(SchemaError, match="tau_zenith"):
        validate(ds)


def test_apply_flags_full_rank() -> None:
    ds = make_minimal_ds()
    ds["flag"].values[0, 0, 0, 0, 0] = True
    out = apply_flags(ds, "switched_diff")
    assert out.shape == ds["switched_diff"].shape
    assert np.isnan(out.values[0, 0, 0, 0, 0])
    assert np.isfinite(out.values[0, 0, 0, 0, 1])
    assert np.isfinite(out.values[1, 0, 0, 0, 0])


def test_apply_flags_partial_rank() -> None:
    ds = make_minimal_ds()
    ds["flag"].values[0, 0, 0, 0, 2] = True
    out = apply_flags(ds, "weather_T")
    assert out.dims == ("scan", "time")
    assert out.shape == (ds.sizes["scan"], ds.sizes["time"])
    assert np.isnan(out.values[0, 2])
    assert np.isfinite(out.values[0, 0])
    assert np.isfinite(out.values[1, 2])


def test_apply_flags_partial_rank_any_semantics() -> None:
    ds = make_minimal_ds()
    n_ant, n_spw, n_pol = (
        ds.sizes["antenna"],
        ds.sizes["spw"],
        ds.sizes["polarization"],
    )
    # All cells flagged at (scan=0, time=1).
    ds["flag"].values[0, :, :, :, 1] = True
    # Exactly one cell flagged at (scan=1, time=3).
    ds["flag"].values[1, n_ant - 1, n_spw - 1, n_pol - 1, 3] = True
    out = apply_flags(ds, "weather_T")
    assert np.isnan(out.values[0, 1])
    assert np.isnan(out.values[1, 3])
    assert np.isfinite(out.values[0, 0])
    assert np.isfinite(out.values[1, 0])


def test_apply_flags_joint_over_collapses_a_dim_the_var_has() -> None:
    ds = make_minimal_ds()
    ds["flag"].values[0, 0, 0, 0, 2] = True
    out = apply_flags(ds, "switched_diff", joint_over=("polarization",))
    assert out.dims == ds["switched_diff"].dims
    assert np.isnan(out.values[0, 0, 0, 0, 2])
    assert np.isnan(out.values[0, 0, 0, 1, 2])
    assert np.isfinite(out.values[0, 0, 0, 1, 1])
    assert np.isfinite(out.values[1, 0, 0, 1, 2])


def test_apply_flags_joint_over_naming_a_dim_the_var_lacks() -> None:
    ds = make_minimal_ds()
    ds["flag"].values[0, 0, 0, 0, 2] = True
    joint = apply_flags(ds, "weather_T", joint_over=("antenna",))
    plain = apply_flags(ds, "weather_T")
    assert joint.dims == ("scan", "time")
    np.testing.assert_array_equal(np.isnan(joint.values), np.isnan(plain.values))


def test_apply_flags_missing_var_raises() -> None:
    ds = make_minimal_ds()
    with pytest.raises(KeyError):
        apply_flags(ds, "no_such_var")


# ---------------------------------------------------------------------------
# surface_T_mean
# ---------------------------------------------------------------------------


def test_surface_T_mean_skips_the_nan_pad() -> None:
    ds = make_minimal_ds()
    ds["weather_T"].values[0, 2:] = np.nan
    out = surface_T_mean(ds)
    assert out.dims == ("scan",)
    np.testing.assert_allclose(
        out.values, np.nanmean(ds["weather_T"].values, axis=1), rtol=1e-6
    )


def test_surface_T_mean_all_nan_scan_falls_back_without_warning() -> None:
    """A weatherless scan takes the climatological value, not NaN.

    NaN there propagated through the spillover term and NaN'd every element
    of `physics.predicted_tsys`, not just the scan that lost its weather.
    `np.nanmean` would also warn 'Mean of empty slice'.
    """
    ds = make_minimal_ds()
    ds["weather_T"].values[1, :] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = surface_T_mean(ds)
    assert np.isfinite(out.values[0])
    assert out.values[1] == pytest.approx(VLA_CLIMATOLOGICAL_SURFACE_T_K)


def test_surface_T_mean_logs_the_fallback(caplog: pytest.LogCaptureFixture) -> None:
    ds = make_minimal_ds()
    ds["weather_T"].values[1, :] = np.nan
    with caplog.at_level(logging.DEBUG, logger="tipopac.schema"):
        surface_T_mean(ds)
    assert "no station weather on 1 of 2 scans" in caplog.text
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


# ---------------------------------------------------------------------------
# select_group
# ---------------------------------------------------------------------------


def test_select_group_output_still_validates() -> None:
    """The slice keeps `group` at length 1 so the §5 contract applies to it."""
    ds = make_minimal_ds(n_scans=3, with_fit_results=True)
    sub = select_group(ds, 1)
    assert validate(sub) is None
    assert sub.sizes["group"] == 1


def test_select_group_keeps_only_that_groups_scans() -> None:
    ds = make_minimal_ds(n_scans=3, with_fit_results=True)
    sub = select_group(ds, 2)
    assert sub.sizes["scan"] == 1
    assert sub.coords["scan_group"].values.tolist() == [2]
    np.testing.assert_array_equal(sub["pwv"].values[0], ds["pwv"].values[2])
    np.testing.assert_array_equal(sub["am_tau"].values[0], ds["am_tau"].values[2])


def test_select_group_without_scan_group_raises() -> None:
    with pytest.raises(SchemaError, match="scan_group"):
        select_group(make_minimal_ds(), 0)


def test_select_group_empty_group_raises() -> None:
    ds = make_minimal_ds(n_scans=2, with_fit_results=True)
    with pytest.raises(SchemaError, match="no scans in group"):
        select_group(ds, 7)


# ---------------------------------------------------------------------------
# antenna_weighted_tau
# ---------------------------------------------------------------------------


def test_antenna_weighted_tau_is_inverse_variance_weighted() -> None:
    ds = make_minimal_ds(n_scans=1, n_ant=2, n_spw=1, with_fit_results=True)
    ds["tau_zenith"].values[0, :, 0] = [0.10, 0.20]
    ds["tau_err"].values[0, :, 0] = [0.01, 0.02]

    tau, err = antenna_weighted_tau(ds)
    # w = [1e4, 2.5e3]; mean = (1e3 + 5e2) / 1.25e4
    assert tau.dims == ("scan", "spw")
    np.testing.assert_allclose(tau.values[0, 0], 0.12, rtol=1e-6)
    np.testing.assert_allclose(err.values[0, 0], (1.0 / 1.25e4) ** 0.5, rtol=1e-6)


def test_antenna_weighted_tau_skips_nan_and_nonpositive_err() -> None:
    ds = make_minimal_ds(n_scans=1, n_ant=3, n_spw=1, with_fit_results=True)
    ds["tau_zenith"].values[0, :, 0] = [0.10, np.nan, 0.99]
    ds["tau_err"].values[0, :, 0] = [0.01, 0.01, 0.0]

    tau, err = antenna_weighted_tau(ds)
    np.testing.assert_allclose(tau.values[0, 0], 0.10, rtol=1e-6)
    np.testing.assert_allclose(err.values[0, 0], 0.01, rtol=1e-6)


def test_antenna_weighted_tau_all_invalid_is_nan() -> None:
    ds = make_minimal_ds(n_scans=1, n_ant=2, n_spw=1, with_fit_results=True)
    ds["tau_zenith"].values[0, :, 0] = np.nan

    tau, err = antenna_weighted_tau(ds)
    assert np.isnan(tau.values[0, 0])
    assert np.isnan(err.values[0, 0])


def test_antenna_weighted_tau_skips_nonpositive_and_respects_only_success() -> None:
    ds = make_minimal_ds(n_scans=1, n_ant=3, n_spw=1, with_fit_results=True)
    ds["tau_zenith"].values[0, :, 0] = [0.10, 0.20, 0.0]
    ds["tau_err"].values[0, :, 0] = [0.01, 0.01, 0.001]
    ds["fit_success"].values[0, :, 0] = [True, False, False]

    # Default drops clamped tau <= 0 but retains positive poorly_identified fits.
    tau_all, err_all = antenna_weighted_tau(ds)
    np.testing.assert_allclose(tau_all.values[0, 0], 0.15, rtol=1e-6)
    np.testing.assert_allclose(err_all.values[0, 0], 0.01 / np.sqrt(2.0), rtol=1e-6)

    # only_success=True restricts to fit_success cells.
    tau_ok, err_ok = antenna_weighted_tau(ds, only_success=True)
    np.testing.assert_allclose(tau_ok.values[0, 0], 0.10, rtol=1e-6)
    np.testing.assert_allclose(err_ok.values[0, 0], 0.01, rtol=1e-6)


@pytest.mark.parametrize("mode", ["tcal_solve", "independent_tau_solve"])
def test_antenna_weighted_tau_shared_mode_preserves_joint_err(mode: str) -> None:
    """Shared-τ modes must not deflate joint tau_err by √N or √(N+M)."""
    ds = make_minimal_ds(n_scans=1, n_ant=10, n_spw=1, with_fit_results=True)
    ds.attrs["mode"] = mode
    ds["tau_zenith"].values[0, :, 0] = 0.05
    ds["tau_err"].values[0, :8, 0] = 0.004
    ds["tau_err"].values[0, 8:, 0] = np.nan  # 2 dead antennas
    ds["fit_success"].values[0, :8, 0] = True
    ds["fit_success"].values[0, 8:, 0] = False

    for only_success in (False, True):
        tau, err = antenna_weighted_tau(ds, only_success=only_success)
        np.testing.assert_allclose(tau.values[0, 0], 0.05, rtol=1e-6)
        np.testing.assert_allclose(err.values[0, 0], 0.004, rtol=1e-6)

    # Even if a caller broadcasts tau_err to dead antennas, joint err is preserved.
    ds["tau_err"].values[0, 8:, 0] = 0.004
    for only_success in (False, True):
        tau, err = antenna_weighted_tau(ds, only_success=only_success)
        np.testing.assert_allclose(tau.values[0, 0], 0.05, rtol=1e-6)
        np.testing.assert_allclose(err.values[0, 0], 0.004, rtol=1e-6)


def test_antenna_weighted_tau_shared_mode_survives_zero_err_and_all_dead_slice() -> (
    None
):
    """Zero tau_err is excluded; an all-dead slice returns NaN."""
    ds = make_minimal_ds(n_scans=1, n_ant=4, n_spw=1, with_fit_results=True)
    ds.attrs["mode"] = "independent_tau_solve"
    ds["tau_zenith"].values[0, :, 0] = 0.05
    ds["tau_err"].values[0, :, 0] = [0.0, 0.002, 0.002, np.nan]
    ds["fit_success"].values[0, :, 0] = [True, True, True, False]

    tau, err = antenna_weighted_tau(ds, only_success=False)
    np.testing.assert_allclose(tau.values[0, 0], 0.05, rtol=1e-6)
    np.testing.assert_allclose(err.values[0, 0], 0.002, rtol=1e-6)

    # Slicing to only the dead/zero-err antennas yields NaN.
    dead_only = ds.isel(antenna=[0, 3])
    tau_d, err_d = antenna_weighted_tau(dead_only, only_success=False)
    assert np.isnan(tau_d.values[0, 0])
    assert np.isnan(err_d.values[0, 0])


def test_antenna_weighted_tau_detects_degenerate_tau_without_mode_attr() -> None:
    """Broadcast (tau_zenith, tau_err) without attrs['mode'] preserves joint err without warnings."""
    ds = make_minimal_ds(n_scans=2, n_ant=4, n_spw=1, with_fit_results=True)
    ds["tau_zenith"].values[0, :, 0] = 0.06
    ds["tau_err"].values[0, :, 0] = 0.003
    # Second scan all-NaN: must not trigger All-NaN slice RuntimeWarning.
    ds["tau_zenith"].values[1, :, 0] = np.nan
    ds["tau_err"].values[1, :, 0] = np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tau, err = antenna_weighted_tau(ds)
    np.testing.assert_allclose(tau.values[0, 0], 0.06, rtol=1e-6)
    np.testing.assert_allclose(err.values[0, 0], 0.003, rtol=1e-6)
    assert np.isnan(tau.values[1, 0])
    assert np.isnan(err.values[1, 0])


def test_tcal_solve_end_to_end_preserves_joint_err_with_dead_antennas() -> None:
    """End-to-end tcal_solve with N live + M dead antennas preserves exact joint tau_err."""
    from tests.factories import make_tipping_dataset
    from tipopac.fit import fit_dataset

    ds = make_tipping_dataset(
        n_scan=1, n_ant=10, n_spw=1, tau0=0.05, noise_K=0.05, seed=42
    )
    # Flag the last 2 antennas completely as ONLINE -> too_few_samples.
    ds["flag"].values[0, 8:, 0, :, :] = FlagBit.ONLINE
    fit_dataset(ds, mode="tcal_solve", spillover_model=False)

    assert ds["fit_success"].values[0, :8, 0].all()
    assert not ds["fit_success"].values[0, 8:, 0].any()
    assert set(ds["fit_reason"].values[0, 8:, 0].tolist()) == {"too_few_samples"}

    # tau_zenith stays broadcast across all antennas per design.md §4.1,
    # while tau_err is NaN on non-passing antennas.
    joint_tau = float(ds["tau_zenith"].values[0, 0, 0])
    joint_err = float(ds["tau_err"].values[0, 0, 0])
    np.testing.assert_allclose(ds["tau_zenith"].values[0, :, 0], joint_tau)
    np.testing.assert_allclose(ds["tau_err"].values[0, :8, 0], joint_err)
    assert np.isnan(ds["tau_err"].values[0, 8:, 0]).all()

    for only_success in (False, True):
        tau_m, err_m = antenna_weighted_tau(ds, only_success=only_success)
        np.testing.assert_allclose(tau_m.values[0, 0], joint_tau, rtol=1e-6)
        np.testing.assert_allclose(err_m.values[0, 0], joint_err, rtol=1e-6)

    # Dead-only antenna slice must not mark the cell valid.
    tau_dead, err_dead = antenna_weighted_tau(
        ds.isel(antenna=[8, 9]), only_success=False
    )
    assert np.isnan(tau_dead.values[0, 0])
    assert np.isnan(err_dead.values[0, 0])


# ---------------------------------------------------------------------------
# inverse_variance_mean
# ---------------------------------------------------------------------------


def test_inverse_variance_mean_matches_closed_form() -> None:
    values = xr.DataArray([1.0, 2.0, 4.0], dims="spw")
    err = xr.DataArray([0.5, 1.0, 2.0], dims="spw")

    mean, mean_err = inverse_variance_mean(values, err, dim="spw")
    weight = 1.0 / err.values**2
    np.testing.assert_allclose(
        mean.values, (values.values * weight).sum() / weight.sum(), rtol=1e-12
    )
    np.testing.assert_allclose(mean_err.values, weight.sum() ** -0.5, rtol=1e-12)


def test_inverse_variance_mean_excludes_zero_and_negative_err() -> None:
    values = xr.DataArray([0.10, 0.99, 0.99, 0.99], dims="spw")
    err = xr.DataArray([0.01, 0.0, -0.01, np.nan], dims="spw")

    mean, mean_err = inverse_variance_mean(values, err, dim="spw")
    np.testing.assert_allclose(mean.values, 0.10, rtol=1e-12)
    np.testing.assert_allclose(mean_err.values, 0.01, rtol=1e-12)


@pytest.mark.parametrize("zeroed", [False, True])
def test_inverse_variance_mean_sequential_equals_joint(zeroed: bool) -> None:
    """The summary row collapses (antenna, spw) one dim at a time; that is exact.

    `err` of the inner mean is `(Σ w)^-1/2`, so the outer pass re-weights each
    inner mean by exactly the weight it accumulated — excluded cells included.
    """
    rng = np.random.default_rng(0)
    values = xr.DataArray(rng.uniform(0.01, 0.2, (3, 4)), dims=("antenna", "spw"))
    err = xr.DataArray(rng.uniform(0.001, 0.01, (3, 4)), dims=("antenna", "spw"))
    if zeroed:
        err.values[0, 0] = 0.0

    step, step_err = inverse_variance_mean(values, err, dim="antenna")
    sequential, sequential_err = inverse_variance_mean(step, step_err, dim="spw")
    weight = np.divide(
        1.0,
        err.values**2,
        out=np.zeros_like(err.values),
        where=err.values > 0.0,
    )
    np.testing.assert_allclose(
        sequential.values, (values.values * weight).sum() / weight.sum(), rtol=1e-12
    )
    np.testing.assert_allclose(sequential_err.values, weight.sum() ** -0.5, rtol=1e-12)


def test_validate_rejects_bool_flag() -> None:
    ds = make_minimal_ds()
    ds["flag"] = ds["flag"].astype(bool)
    with pytest.raises(SchemaError, match="flag"):
        validate(ds)


def test_apply_flags_masks_any_nonzero_bit() -> None:
    ds = make_minimal_ds()
    ds["flag"].values[0, 0, 0, 0, 0] = FlagBit.ONLINE | FlagBit.USER
    ds["flag"].values[0, 0, 0, 0, 1] = FlagBit.SHADOW
    ds["flag"].values[0, 0, 0, 0, 2] = 255
    out = apply_flags(ds, "switched_diff")
    assert np.isnan(out.values[0, 0, 0, 0, :3]).all()
    assert np.isfinite(out.values[0, 0, 0, 0, 3])
    np.testing.assert_array_equal(flagged(ds["flag"]).values, ds["flag"].values != 0)
