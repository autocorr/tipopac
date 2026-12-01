"""Unit tests for tipopac.clouds (design.md §6.2)."""

from __future__ import annotations

import numpy as np

from tipopac import clouds, schema

from tests.factories import make_fitted_dataset, make_pwv_grid


def _ds(n_scan: int = 5, excess: list[float] | None = None):
    ds = make_fitted_dataset(n_scan=n_scan, n_ant=2, n_spw=2, with_am=True)
    if excess is not None:
        ds["tau_zenith"] *= (1.0 + np.asarray(excess, dtype=np.float32))[:, None, None]
    return ds


def test_residual_zero_when_tau_matches_model() -> None:
    ds = _ds()
    np.testing.assert_allclose(clouds.tau_residual_frac(ds), 0.0, atol=1e-6)


def test_residual_stats_recover_injected_excess() -> None:
    excess = [0.0, 0.1, -0.1, 0.2, 0.0]
    ds = _ds(excess=excess)
    rms, mean = clouds.tau_residual_stats(ds, clouds.tau_residual_frac(ds))
    np.testing.assert_allclose(rms, np.sqrt(np.mean(np.square(excess))), rtol=1e-4)
    np.testing.assert_allclose(mean, np.mean(excess), atol=1e-5)


def test_residual_stats_nan_below_min_scans() -> None:
    ds = _ds(n_scan=clouds.MIN_SCATTER_SCANS - 1)
    rms, mean = clouds.tau_residual_stats(ds, clouds.tau_residual_frac(ds))
    assert np.isnan(rms).all() and np.isnan(mean).all()


def test_kaq_implied_pwv() -> None:
    grid = make_pwv_grid()
    ds = _ds(n_scan=2)
    freqs = np.array([27e9, 29e9])
    ds = ds.assign_coords(frequency=("spw", freqs), band=("spw", ["Ka", "Ka"]))
    ds["tau_zenith"][:] = grid.lookup(7.0, freqs)[0][None, None, :]
    pwv, _ = clouds.kaq_implied_pwv(ds, {0: grid, 1: grid}, freqs)
    np.testing.assert_allclose(pwv, 7.0, atol=0.01)

    ds = ds.assign_coords(band=("spw", ["K", "K"]))
    pwv, _ = clouds.kaq_implied_pwv(ds, {0: grid, 1: grid}, freqs)
    assert np.isnan(pwv).all()


def test_attach_flags_scatter_group() -> None:
    ds = _ds(excess=[0.0, 0.1, -0.1, 0.2, 0.0])
    clouds.attach_cloud_diagnostics(ds, {}, ds["frequency"].values)
    assert ds["cloud_suspect"].values.tolist() == [True]
    schema.validate(ds)

    ds = _ds()
    clouds.attach_cloud_diagnostics(ds, {}, ds["frequency"].values)
    assert ds["cloud_suspect"].values.tolist() == [False]


def test_excess_needs_hrrr_profile() -> None:
    ds = _ds(n_scan=2)
    ds["pwv_model"] = (("scan",), np.array([5.0, 6.0], dtype=np.float32))
    pwv = np.array([20.0, np.nan])
    ds.attrs["atm_profile_source"] = "open_meteo"
    np.testing.assert_allclose(clouds.kaq_pwv_excess(ds, pwv), [15.0, np.nan])
    ds.attrs["atm_profile_source"] = "afgl_midlatitude_summer"
    assert np.isnan(clouds.kaq_pwv_excess(ds, pwv)).all()


def test_excess_alone_sets_suspect(monkeypatch) -> None:
    grid = make_pwv_grid()
    ds = _ds(n_scan=2)
    freqs = np.array([27e9, 29e9])
    ds = ds.assign_coords(frequency=("spw", freqs), band=("spw", ["Ka", "Ka"]))
    ds["tau_zenith"][:] = grid.lookup(9.0, freqs)[0][None, None, :]
    ds["pwv_model"] = (("scan",), np.array([8.5, 9.0], dtype=np.float32))
    ds.attrs["atm_profile_source"] = "open_meteo"
    monkeypatch.setattr(clouds, "KAQ_PWV_EXCESS_MAX_MM", 5.0)
    clouds.attach_cloud_diagnostics(ds, {0: grid, 1: grid}, freqs)
    assert ds["cloud_suspect"].values.tolist() == [False]
    ds["pwv_model"][:] = [2.0, 9.0]
    clouds.attach_cloud_diagnostics(ds, {0: grid, 1: grid}, freqs)
    np.testing.assert_allclose(ds["pwv_kaq_excess"].values, [7.0, 0.0], atol=0.02)
    assert ds["cloud_suspect"].values.tolist() == [True]


def test_clouds_ignore_unsuccessful_clamped_cells() -> None:
    """Clamped/poorly_identified cells must not suppress cloud excess opacity."""
    grid = make_pwv_grid()
    ds = _ds(n_scan=2)
    freqs = np.array([27e9, 29e9])
    ds = ds.assign_coords(frequency=("spw", freqs), band=("spw", ["Ka", "Ka"]))
    tau_true = grid.lookup(8.0, freqs)[0]
    ds["tau_zenith"][:] = tau_true[None, None, :]
    # Antenna 1 gets a cloud-flattened / clamped failed fit with small tau_err.
    ds["tau_zenith"].values[:, 1, :] = [0.0, 0.0005]
    ds["tau_err"].values[:, 1, :] = 0.0005
    ds["fit_success"].values[:, 1, :] = False

    pwv, _ = clouds.kaq_implied_pwv(ds, {0: grid, 1: grid}, freqs)
    np.testing.assert_allclose(pwv, 8.0, atol=0.05)

    # tau_residual_frac must also ignore the clamped failed cells.
    tau_grid, _ = grid.lookup(8.0, grid.freq_Hz)
    ds = ds.drop_vars(["am_freq_grid", "am_tau"]).assign(
        am_freq_grid=(("frequency_dense",), grid.freq_Hz),
        am_tau=(("group", "frequency_dense"), tau_grid[None, :]),
    )
    resid = clouds.tau_residual_frac(ds)
    np.testing.assert_allclose(resid.values, 0.0, atol=1e-4)
