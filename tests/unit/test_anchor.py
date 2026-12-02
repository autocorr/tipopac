"""Unit tests for tipopac.anchor — Stage B PWV anchor + Stage A T_mean lookup.

See ``design/design.md`` §6 for the Stage B atmospheric anchor architecture.
"""

from __future__ import annotations

import logging

import json

import numpy as np
import pytest
import xarray as xr

from tipopac.anchor import (
    _TAU_FLOOR_FRAC,
    anchor_pwv,
    anchor_pwv_grouped,
    attach_stage_b,
    compute_t_mean_grid,
    pwv_at_bound,
    pwv_grid_bounds,
    write_am_curve,
)
from tipopac.atmgrid import (
    DEFAULT_PWV_MAX_MM,
    DEFAULT_PWV_MIN_MM,
    DEFAULT_PWV_STEP_MM,
    PwvGrid,
)
from tipopac.physics import k2nt

from tests.factories import make_pwv_grid


def _tau_stack(
    grid: PwvGrid, freqs: np.ndarray, pwv_per_scan: list[float]
) -> np.ndarray:
    """``(n_scan, 1, n_spw)`` τ_z synthesised at one PWV per scan."""
    rows = [grid.lookup(p, freqs)[0] for p in pwv_per_scan]
    return np.stack(rows)[:, None, :].astype(np.float64)


# ---------------------------------------------------------------------------
# anchor_pwv
# ---------------------------------------------------------------------------


def test_anchor_recovers_known_pwv_noiseless() -> None:
    """With τ_z synthesised at a known PWV, anchor recovers it tightly."""
    grid = make_pwv_grid()
    pwv_true = 4.3
    freqs = np.linspace(12e9, 28e9, 16)
    tau_true, _ = grid.lookup(pwv_true, freqs)

    n_scan, n_ant = 3, 4
    tau_z = np.tile(tau_true, (n_scan, n_ant, 1)).astype(np.float64)
    tau_err = np.full_like(tau_z, 1e-4)

    grids = {i: grid for i in range(n_scan)}
    pwv_ant, pwv_err_ant = anchor_pwv(tau_z, tau_err, grids, freqs)

    assert np.all(np.isfinite(pwv_ant))
    np.testing.assert_allclose(pwv_ant, pwv_true, atol=5e-3)
    # σ_PWV from Cramér–Rao should be small and finite
    assert np.all(pwv_err_ant > 0)
    assert np.all(pwv_err_ant < 0.05)


def test_anchor_sigma_pwv_matches_residual_scatter() -> None:
    """σ_PWV from Cramér–Rao should match the empirical scatter across realisations.

    Standard test for proper error propagation: an unbiased σ_PWV satisfies
    σ_empirical / σ_predicted ∈ 1 ± √(2/(n-1)) at the 1σ level.
    """
    grid = make_pwv_grid()
    pwv_true = 5.7
    freqs = np.linspace(12e9, 28e9, 16)
    tau_true, _ = grid.lookup(pwv_true, freqs)

    n_realisations = 80
    sigma_tau = 5e-4
    rng = np.random.default_rng(123)

    pwv_recovered = np.empty(n_realisations)
    pwv_err_reported = np.empty(n_realisations)
    for i in range(n_realisations):
        noise = rng.normal(0.0, sigma_tau, size=tau_true.shape)
        tau_z = (tau_true + noise)[None, None, :]
        tau_err = np.full_like(tau_z, sigma_tau)
        pwv_ant, pwv_err_ant = anchor_pwv(tau_z, tau_err, {0: grid}, freqs)
        pwv_recovered[i] = float(pwv_ant[0])
        pwv_err_reported[i] = float(pwv_err_ant[0])

    empirical = float(np.std(pwv_recovered, ddof=1))
    predicted = float(np.mean(pwv_err_reported))
    assert abs(empirical / predicted - 1.0) < np.sqrt(2.0 / (n_realisations - 1)), (
        f"empirical σ_PWV={empirical:.4f}, predicted σ_PWV={predicted:.4f}"
    )
    # And the recovered mean should not be biased away from the truth
    assert abs(np.mean(pwv_recovered) - pwv_true) < 3 * empirical / np.sqrt(
        n_realisations
    )


def _tcal_scaled_cells(
    grid: PwvGrid, freqs: np.ndarray, pwv_true: float, n_ant: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """τ_z and σ_τ carrying a per-(antenna, spw) Tcal scale, as Stage A reports them."""
    tau_true, _ = grid.lookup(pwv_true, freqs)
    g = np.exp(
        0.06 * np.random.default_rng(seed).standard_normal((1, n_ant, freqs.size))
    )
    return tau_true * g**-1.2, 1e-3 * g**-2.0


def test_anchor_zero_floor_matches_no_bands(monkeypatch: pytest.MonkeyPatch) -> None:
    """A zero floor with bands reproduces bands=None exactly."""
    grid = make_pwv_grid()
    freqs = np.linspace(18e9, 26e9, 8)
    tau_z, tau_err = _tcal_scaled_cells(grid, freqs, 5.0, 4, seed=1)
    bands = np.full(freqs.size, "K")
    exp_pwv, exp_err = anchor_pwv(tau_z, tau_err, {0: grid}, freqs)
    monkeypatch.setattr("tipopac.anchor._TAU_FLOOR_FRAC", {"K": 0.0})
    pwv, err = anchor_pwv(tau_z, tau_err, {0: grid}, freqs, bands=bands)
    np.testing.assert_array_equal(pwv, exp_pwv)
    np.testing.assert_array_equal(err, exp_err)


def test_anchor_floor_removes_tcal_correlated_weight_bias() -> None:
    """σ_τ ∝ c⁻² with τ ∝ c^−1.2 biases PWV low; the model-τ floor removes it."""
    grid = make_pwv_grid(pwv_unscaled_mm=5.0)
    freqs = np.linspace(18e9, 26e9, 16)
    pwv_true = 5.0
    tau_z, tau_err = _tcal_scaled_cells(grid, freqs, pwv_true, 400, seed=2)
    bands = np.full(freqs.size, "K")

    raw, _ = anchor_pwv(tau_z, tau_err, {0: grid}, freqs)
    fixed, _ = anchor_pwv(tau_z, tau_err, {0: grid}, freqs, bands=bands)

    assert np.mean(np.log(raw / pwv_true)) < -0.01
    assert abs(np.mean(np.log(fixed / pwv_true))) < 0.005


def test_anchor_floor_widens_sigma_pwv() -> None:
    """The floor enters the Cramér–Rao σ_PWV."""
    grid = make_pwv_grid()
    freqs = np.linspace(18e9, 26e9, 8)
    tau_z, tau_err = _tcal_scaled_cells(grid, freqs, 5.0, 3, seed=3)
    _, err_raw = anchor_pwv(tau_z, tau_err, {0: grid}, freqs)
    _, err_floor = anchor_pwv(
        tau_z, tau_err, {0: grid}, freqs, bands=np.full(freqs.size, "K")
    )
    assert np.all(err_floor > err_raw)


def test_anchor_nan_cells_skipped() -> None:
    """Non-finite τ_z cells contribute nothing; valid cells still drive the fit."""
    grid = make_pwv_grid()
    pwv_true = 3.1
    freqs = np.linspace(12e9, 28e9, 8)
    tau_true, _ = grid.lookup(pwv_true, freqs)

    tau_z = np.tile(tau_true, (1, 1, 1)).astype(np.float64)
    tau_err = np.full_like(tau_z, 5e-4)
    # NaN-out half the spws; fit should still recover PWV from the other half
    tau_z[0, 0, ::2] = np.nan

    pwv_ant, pwv_err_ant = anchor_pwv(tau_z, tau_err, {0: grid}, freqs)
    np.testing.assert_allclose(pwv_ant, pwv_true, atol=2e-2)
    assert np.isfinite(pwv_err_ant[0])


def test_anchor_zero_valid_cells_returns_nan() -> None:
    """Antenna with no finite (scan, spw) cells gets NaN PWV and σ_PWV."""
    grid = make_pwv_grid()
    freqs = np.linspace(12e9, 28e9, 8)
    tau_z = np.full((1, 1, len(freqs)), np.nan)
    tau_err = np.full_like(tau_z, np.nan)
    pwv_ant, pwv_err_ant = anchor_pwv(tau_z, tau_err, {0: grid}, freqs)
    assert np.isnan(pwv_ant[0])
    assert np.isnan(pwv_err_ant[0])


def test_anchor_missing_scan_grid_silently_skipped() -> None:
    """Scans absent from `grids` contribute nothing — the others still drive the fit."""
    grid = make_pwv_grid()
    pwv_true = 6.2
    freqs = np.linspace(12e9, 28e9, 12)
    tau_true, _ = grid.lookup(pwv_true, freqs)

    n_scan = 3
    tau_z = np.tile(tau_true, (n_scan, 1, 1)).astype(np.float64)
    tau_err = np.full_like(tau_z, 5e-4)
    # Only scan 1 has a grid; scans 0 and 2 are silently dropped.
    grids = {1: grid}
    pwv_ant, pwv_err_ant = anchor_pwv(tau_z, tau_err, grids, freqs)
    np.testing.assert_allclose(pwv_ant, pwv_true, atol=5e-3)
    assert np.isfinite(pwv_err_ant[0])


def test_anchor_shape_validation() -> None:
    """Shape mismatch between tau_z, tau_err, and freqs raises ValueError."""
    grid = make_pwv_grid()
    freqs = np.linspace(12e9, 28e9, 4)
    tau_z = np.zeros((1, 1, 4))
    tau_err = np.zeros((1, 1, 5))  # wrong shape
    with pytest.raises(ValueError, match="tau_err shape"):
        anchor_pwv(tau_z, tau_err, {0: grid}, freqs)

    tau_err = np.zeros_like(tau_z)
    bad_freqs = freqs[:3]
    with pytest.raises(ValueError, match="freqs_Hz shape"):
        anchor_pwv(tau_z, tau_err, {0: grid}, bad_freqs)


# ---------------------------------------------------------------------------
# compute_t_mean_grid
# ---------------------------------------------------------------------------


def test_compute_t_mean_grid_matches_lookup() -> None:
    """T_mean must equal grid.lookup(pwv_unscaled).tmean verbatim — no extra k2nt.

    ``PwvGrid.tmean`` is already Rayleigh-Jeans noise K (the Planck→RJ
    conversion happens inside the grid, before the CMB subtraction), so
    ``compute_t_mean_grid`` must pass it through untouched.
    """
    grid = make_pwv_grid(pwv_unscaled_mm=6.0)
    grids = {0: grid, 2: grid}
    freqs = np.linspace(12e9, 28e9, 5)
    t_mean = compute_t_mean_grid(grids, freqs, n_scan=3)

    assert t_mean.shape == (3, 5)
    # Scan 1 has no grid — row is NaN
    assert np.all(np.isnan(t_mean[1, :]))

    # Scans 0 and 2 share the same grid → identical T_mean rows
    np.testing.assert_allclose(t_mean[0, :], t_mean[2, :])

    _tau, tmean_rj = grid.lookup(grid.pwv_unscaled_mm, freqs)
    np.testing.assert_allclose(t_mean[0, :], tmean_rj, rtol=1e-12)

    # Guard against a re-introduced double conversion: applying k2nt again
    # would shift every channel by ~0.3–0.7 K, so the two must NOT agree.
    double = np.array(
        [float(k2nt(float(t), float(f))) for t, f in zip(tmean_rj, freqs)]
    )
    assert not np.allclose(t_mean[0, :], double, rtol=1e-6)


def test_compute_t_mean_grid_empty_raises() -> None:
    with pytest.raises(ValueError, match="at least one PwvGrid"):
        compute_t_mean_grid({}, np.array([10e9]))


def test_compute_t_mean_grid_infers_n_scan() -> None:
    """Without n_scan, infer max(keys)+1 — leaves trailing missing scans absent."""
    grid = make_pwv_grid()
    freqs = np.array([15e9])
    t_mean = compute_t_mean_grid({0: grid, 2: grid}, freqs)
    assert t_mean.shape == (3, 1)


# ---------------------------------------------------------------------------
# write_am_curve
# ---------------------------------------------------------------------------


def test_write_am_curve_writes_expected_dims_and_values() -> None:
    """am_freq_grid/am_tau land on the dataset with the right dims, dtype, and values."""
    grid = make_pwv_grid()
    ds = xr.Dataset()
    pwv = np.array([[4.0, 6.0, np.nan, 8.0]])  # median of finite = 6.0
    write_am_curve(ds, {0: grid, 1: grid}, pwv, np.zeros(2, dtype=np.int32))

    assert "am_freq_grid" in ds.data_vars
    assert "am_tau" in ds.data_vars
    assert ds["am_freq_grid"].dims == ("frequency_dense",)
    assert ds["am_tau"].dims == ("group", "frequency_dense")
    assert ds["am_freq_grid"].dtype == np.float64
    assert ds["am_tau"].dtype == np.float64
    assert ds["am_freq_grid"].size == grid.freq_Hz.size

    np.testing.assert_array_equal(ds["am_freq_grid"].values, grid.freq_Hz)
    expected_tau, _ = grid.lookup(6.0, grid.freq_Hz)
    np.testing.assert_allclose(ds["am_tau"].values[0], expected_tau)


def test_write_am_curve_writes_one_curve_per_group() -> None:
    """Two groups with different PWV get different τ(ν) curves."""
    grid = make_pwv_grid()
    ds = xr.Dataset()
    pwv = np.array([[3.0, 3.0], [9.0, 9.0]])
    write_am_curve(ds, {0: grid, 1: grid}, pwv, np.array([0, 1], dtype=np.int32))

    assert ds["am_tau"].shape == (2, grid.freq_Hz.size)
    for k, expected_pwv in enumerate((3.0, 9.0)):
        expected_tau, _ = grid.lookup(expected_pwv, grid.freq_Hz)
        np.testing.assert_allclose(ds["am_tau"].values[k], expected_tau)


def test_write_am_curve_falls_back_to_own_group_grid_when_all_nan() -> None:
    """An all-NaN group samples at *its own* grid's pwv_unscaled_mm."""
    g0 = make_pwv_grid(pwv_unscaled_mm=5.5)
    g1 = make_pwv_grid(pwv_unscaled_mm=2.5)
    ds = xr.Dataset()
    pwv = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    write_am_curve(ds, {0: g0, 1: g1}, pwv, np.array([0, 1], dtype=np.int32))

    for k, (grid, expected_pwv) in enumerate(((g0, 5.5), (g1, 2.5))):
        expected_tau, _ = grid.lookup(expected_pwv, grid.freq_Hz)
        np.testing.assert_allclose(ds["am_tau"].values[k], expected_tau)


def test_write_am_curve_rejects_empty_grids() -> None:
    with pytest.raises(ValueError, match="at least one PwvGrid"):
        write_am_curve(xr.Dataset(), {}, np.array([[3.0]]), np.zeros(1, dtype=np.int32))


def test_write_am_curve_rejects_mismatched_freq_axes() -> None:
    """If two scans' grids disagree on freq_Hz, fail loudly rather than silently mix."""
    g1 = make_pwv_grid()
    # Build a second grid with a shifted freq axis but otherwise valid.
    freq2 = g1.freq_Hz + 1e6
    g2 = PwvGrid(
        pwv_mm=g1.pwv_mm,
        freq_Hz=freq2,
        tau_z=g1.tau_z,
        tb_z=g1.tb_z,
        pwv_unscaled_mm=g1.pwv_unscaled_mm,
    )
    with pytest.raises(ValueError, match="freq_Hz axes disagree"):
        write_am_curve(
            xr.Dataset(), {0: g1, 1: g2}, np.array([[5.0]]), np.zeros(2, dtype=np.int32)
        )


# ---------------------------------------------------------------------------
# anchor_pwv_grouped
# ---------------------------------------------------------------------------


_GROUPED_FREQS = np.array([20e9, 25e9, 28e9])


def test_grouped_single_group_matches_ungrouped() -> None:
    """One group must reproduce the pre-grouping anchor bit-for-bit."""
    grid = make_pwv_grid()
    grids = {0: grid, 1: grid}
    tau_z = _tau_stack(grid, _GROUPED_FREQS, [5.0, 5.0])
    tau_err = np.full_like(tau_z, 1e-3)

    exp_pwv, exp_err = anchor_pwv(tau_z, tau_err, grids, _GROUPED_FREQS)
    pwv, err = anchor_pwv_grouped(
        tau_z, tau_err, grids, _GROUPED_FREQS, np.zeros(2, dtype=np.int32)
    )

    assert pwv.shape == (1, 1)
    np.testing.assert_array_equal(pwv[0], exp_pwv)
    np.testing.assert_array_equal(err[0], exp_err)


def test_grouped_recovers_distinct_pwv_per_group() -> None:
    """Two scans at different PWV, split into two groups, recover both."""
    grid = make_pwv_grid()
    tau_z = _tau_stack(grid, _GROUPED_FREQS, [4.0, 8.0])
    tau_err = np.full_like(tau_z, 1e-4)

    pwv, _ = anchor_pwv_grouped(
        tau_z,
        tau_err,
        {0: grid, 1: grid},
        _GROUPED_FREQS,
        np.array([0, 1], dtype=np.int32),
    )
    assert pwv.shape == (2, 1)
    np.testing.assert_allclose(pwv[0, 0], 4.0, atol=0.05)
    np.testing.assert_allclose(pwv[1, 0], 8.0, atol=0.05)


def test_grouped_pooling_biases_toward_the_mean() -> None:
    """The bug being fixed: one group over both scans lands between them."""
    grid = make_pwv_grid()
    tau_z = _tau_stack(grid, _GROUPED_FREQS, [4.0, 8.0])
    tau_err = np.full_like(tau_z, 1e-4)

    pooled, _ = anchor_pwv_grouped(
        tau_z, tau_err, {0: grid, 1: grid}, _GROUPED_FREQS, np.zeros(2, dtype=np.int32)
    )
    assert 4.0 < pooled[0, 0] < 8.0


def test_grouped_group_with_no_grid_is_nan() -> None:
    grid = make_pwv_grid()
    tau_z = _tau_stack(grid, _GROUPED_FREQS, [5.0, 5.0])
    tau_err = np.full_like(tau_z, 1e-3)

    pwv, pwv_err = anchor_pwv_grouped(
        tau_z, tau_err, {0: grid}, _GROUPED_FREQS, np.array([0, 1], dtype=np.int32)
    )
    assert np.isfinite(pwv[0, 0])
    assert np.isnan(pwv[1, 0])
    assert np.isnan(pwv_err[1, 0])


# ---------------------------------------------------------------------------
# attach_stage_b
# ---------------------------------------------------------------------------


def _stage_b_dataset(grid: PwvGrid, pwv_per_scan: list[float]) -> xr.Dataset:
    """``(n_scan, 1, n_spw)`` τ_z dataset with a one-hour gap between scans."""
    tau_z = _tau_stack(grid, _GROUPED_FREQS, pwv_per_scan)
    t_start = np.arange(len(pwv_per_scan), dtype=np.float64) * 3600.0
    return xr.Dataset(
        {
            "tau_zenith": (("scan", "antenna", "spw"), tau_z),
            "tau_err": (("scan", "antenna", "spw"), np.full_like(tau_z, 1e-4)),
        },
        coords={
            "scan_time_start": (("scan",), t_start),
            "scan_time_end": (("scan",), t_start + 600.0),
            "band": (("spw",), np.full(_GROUPED_FREQS.size, "K", dtype="U4")),
        },
    )


def test_attach_stage_b_writes_all_outputs() -> None:
    """One group: pwv/pwv_err, the group coords, and the am curve all land."""
    grid = make_pwv_grid()
    ds = _stage_b_dataset(grid, [5.0, 5.0])
    attach_stage_b(ds, {0: grid, 1: grid}, _GROUPED_FREQS, group_duration_s=None)

    assert ds["pwv"].dims == ("group", "antenna")
    assert ds["pwv"].dtype == np.float32
    assert ds["pwv_err"].dtype == np.float32
    assert ds["pwv"].shape == (1, 1)
    np.testing.assert_allclose(ds["pwv"].values[0, 0], 5.0, atol=0.05)

    np.testing.assert_array_equal(ds.coords["group"].values, [0])
    np.testing.assert_array_equal(ds.coords["scan_group"].values, [0, 0])
    assert float(ds.coords["group_time_start"][0]) == 0.0
    assert float(ds.coords["group_time_end"][0]) == 4200.0
    assert ds["am_tau"].shape == (1, grid.freq_Hz.size)
    assert json.loads(ds.attrs["stage_b_tau_floor"]) == _TAU_FLOOR_FRAC


def test_pwv_at_bound_marks_one_grid_step_from_either_bound() -> None:
    pwv = np.array([1.0, 1.5, 1.6, 25.0, 49.4, 49.5, np.nan])
    np.testing.assert_array_equal(
        pwv_at_bound(pwv), [True, True, False, False, False, True, False]
    )


def test_attach_stage_b_warns_when_pwv_sits_at_the_floor(
    caplog: pytest.LogCaptureFixture,
) -> None:
    grid = make_pwv_grid()
    ds = _stage_b_dataset(grid, [1.0, 1.0])
    with caplog.at_level(logging.WARNING, logger="tipopac.anchor"):
        attach_stage_b(ds, {0: grid, 1: grid}, _GROUPED_FREQS, group_duration_s=None)
    assert any("search range" in rec.getMessage() for rec in caplog.records)


def test_attach_stage_b_splits_on_group_duration() -> None:
    """Scans an hour apart with a 30-min window fit one PWV each."""
    grid = make_pwv_grid()
    ds = _stage_b_dataset(grid, [4.0, 8.0])
    attach_stage_b(ds, {0: grid, 1: grid}, _GROUPED_FREQS, group_duration_s=1800.0)

    np.testing.assert_array_equal(ds.coords["scan_group"].values, [0, 1])
    assert ds["pwv"].shape == (2, 1)
    np.testing.assert_allclose(ds["pwv"].values[:, 0], [4.0, 8.0], atol=0.05)


@pytest.mark.parametrize("bands", [None, np.array(["K", "K"])])
def test_anchor_pwv_without_profile_pwv_applies_no_floor(
    bands: np.ndarray | None,
) -> None:
    """A grid that never set pwv_unscaled_mm must fit as if unfloored."""
    grid = make_pwv_grid()
    bare = PwvGrid(
        pwv_mm=grid.pwv_mm, freq_Hz=grid.freq_Hz, tau_z=grid.tau_z, tb_z=grid.tb_z
    )
    freqs = np.array([20e9, 22e9])
    tau = grid.lookup(6.0, freqs)[0][None, None, :]
    err = np.full_like(tau, 0.002)
    expected = anchor_pwv(tau, err, {0: grid}, freqs)
    got = anchor_pwv(tau, err, {0: bare}, freqs, bands=bands)
    np.testing.assert_allclose(got, expected)
    assert np.isfinite(got[1]).all()


def test_anchor_pwv_drops_nonpositive_clamped_tau() -> None:
    """Boundary-clamped tau_z <= 0 cells must not pull PWV low."""
    grid = make_pwv_grid()
    pwv_true = 6.0
    freqs = np.linspace(27e9, 39e9, 8)
    tau_true, _ = grid.lookup(pwv_true, freqs)

    tau_z = tau_true[None, None, :].astype(np.float64).copy()
    tau_err = np.full_like(tau_z, 8e-4)
    # Clamped zero-opacity cells with small finite errors (as bounded Stage A produces)
    tau_z[0, 0, :3] = 0.0

    pwv, pwv_err = anchor_pwv(
        tau_z, tau_err, {0: grid}, freqs, bands=np.full(freqs.size, "Ka")
    )
    np.testing.assert_allclose(pwv[0], pwv_true, atol=0.05)
    assert np.isfinite(pwv_err[0])


def test_attach_stage_b_masks_unsuccessful_fits() -> None:
    """poorly_identified cells (fit_success=False) must not bias Stage B PWV."""
    grid = make_pwv_grid()
    pwv_true = 6.0
    freqs = np.linspace(27e9, 39e9, 8)
    tau_true, _ = grid.lookup(pwv_true, freqs)

    tau_z = tau_true[None, None, :].astype(np.float64).copy()
    tau_err = np.full_like(tau_z, 8e-4)
    fit_success = np.ones_like(tau_z, dtype=bool)
    # Cloud-flattened near-zero + clamped cells flagged poorly_identified by Stage A
    tau_z[0, 0, :3] = [0.0005, 0.0, 0.0]
    fit_success[0, 0, :3] = False

    ds = xr.Dataset(
        {
            "tau_zenith": (("scan", "antenna", "spw"), tau_z),
            "tau_err": (("scan", "antenna", "spw"), tau_err),
            "fit_success": (("scan", "antenna", "spw"), fit_success),
        },
        coords={
            "scan_time_start": (("scan",), np.array([0.0])),
            "scan_time_end": (("scan",), np.array([600.0])),
            "band": (("spw",), np.full(freqs.size, "Ka", dtype="U4")),
        },
    )
    attach_stage_b(ds, {0: grid}, freqs, group_duration_s=None)
    np.testing.assert_allclose(ds["pwv"].values[0, 0], pwv_true, atol=0.05)


@pytest.mark.parametrize("mode", ["tcal_solve", "independent_tau_solve"])
def test_attach_stage_b_preserves_shared_pwv_under_tcal_solve(mode: str) -> None:
    """In shared-τ global modes, a single screened-out antenna must not split PWV across antennas."""
    grid = make_pwv_grid()
    pwv_true = 5.5
    freqs = np.array([22e9, 33e9])
    tau_true, _ = grid.lookup(pwv_true, freqs)

    # 1 scan, 3 antennas, 2 spws: shared tau_zenith across all antennas,
    # but ant2 failed screening on spw 0 (fit_success=False).
    tau_z = np.broadcast_to(tau_true, (1, 3, 2)).astype(np.float64).copy()
    tau_err = np.full_like(tau_z, 1e-3)
    fit_success = np.ones((1, 3, 2), dtype=bool)
    fit_success[0, 2, 0] = False

    ds = xr.Dataset(
        {
            "tau_zenith": (("scan", "antenna", "spw"), tau_z),
            "tau_err": (("scan", "antenna", "spw"), tau_err),
            "fit_success": (("scan", "antenna", "spw"), fit_success),
        },
        coords={
            "scan_time_start": (("scan",), np.array([0.0])),
            "scan_time_end": (("scan",), np.array([600.0])),
            "band": (("spw",), np.array(["K", "Ka"], dtype="U4")),
        },
        attrs={"mode": mode},
    )
    attach_stage_b(ds, {0: grid}, freqs, group_duration_s=None)

    np.testing.assert_array_equal(ds["pwv"].values[0], ds["pwv"].values[0, 0])
    np.testing.assert_array_equal(ds["pwv_err"].values[0], ds["pwv_err"].values[0, 0])
    np.testing.assert_allclose(ds["pwv"].values[0], pwv_true, atol=0.05)


@pytest.mark.parametrize("mode", ["tcal_solve", "independent_tau_solve"])
def test_attach_stage_b_shared_mode_handles_nan_tau_err_on_screened_out_antenna(
    mode: str,
) -> None:
    """Shared-τ modes stay broadcast-equal when screened-out antennas carry NaN tau_err."""
    grid = make_pwv_grid()
    pwv_true = 5.5
    freqs = np.array([22e9, 25e9, 28e9])
    tau_true, _ = grid.lookup(pwv_true, freqs)

    # 3 antennas, 3 spws: spw 0 has ant2 screened out (tau_err=NaN, too_few_samples),
    # spw 2 is all-failed (all-NaN tau_err) to ensure zero all-NaN warnings.
    tau_z = np.broadcast_to(tau_true, (1, 3, 3)).astype(np.float32).copy()
    tau_err = np.full((1, 3, 3), 1e-3, dtype=np.float32)
    fit_success = np.ones((1, 3, 3), dtype=bool)
    fit_reason = np.full((1, 3, 3), "ok", dtype=object)

    tau_err[0, 2, 0] = np.nan
    fit_success[0, 2, 0] = False
    fit_reason[0, 2, 0] = "too_few_samples"

    tau_z[0, :, 2] = np.nan
    tau_err[0, :, 2] = np.nan
    fit_success[0, :, 2] = False
    fit_reason[0, :, 2] = "fit_failed"

    ds = xr.Dataset(
        {
            "tau_zenith": (("scan", "antenna", "spw"), tau_z),
            "tau_err": (("scan", "antenna", "spw"), tau_err),
            "fit_success": (("scan", "antenna", "spw"), fit_success),
            "fit_reason": (("scan", "antenna", "spw"), fit_reason),
        },
        coords={
            "scan_time_start": (("scan",), np.array([0.0])),
            "scan_time_end": (("scan",), np.array([600.0])),
            "band": (("spw",), np.array(["K", "K", "Ka"], dtype="U4")),
        },
        attrs={"mode": mode},
    )
    attach_stage_b(ds, {0: grid}, freqs, group_duration_s=None)

    np.testing.assert_array_equal(ds["pwv"].values[0], ds["pwv"].values[0, 0])
    np.testing.assert_array_equal(ds["pwv_err"].values[0], ds["pwv_err"].values[0, 0])
    np.testing.assert_allclose(ds["pwv"].values[0], pwv_true, atol=0.05)


def _make_cx_pwv_grid() -> PwvGrid:
    """Realistic C/X-band linear-in-PWV grid spanning 1–50 mm over 4–12 GHz."""
    pwv = np.linspace(1.0, 50.0, 99)
    freq = np.linspace(4e9, 12e9, 33)
    dry = 0.0065 + 0.0005 * (freq[None, :] / 10e9)
    wet_slope = 0.00025 * (freq[None, :] / 6e9) ** 2
    tau = dry + pwv[:, None] * wet_slope
    tb = 270.0 * (1.0 - np.exp(-tau))
    return PwvGrid(pwv_mm=pwv, freq_Hz=freq, tau_z=tau, tb_z=tb, pwv_unscaled_mm=5.0)


def test_attach_stage_b_low_band_cx_avoids_eddington_selection_bias() -> None:
    """Explicit C/X runs keep positive low-SNR poorly_identified cells without 2σ upward bias."""
    grid = _make_cx_pwv_grid()
    pwv_true = 6.0
    freqs = np.concatenate(
        [np.linspace(4.5e9, 7.5e9, 8), np.linspace(8.5e9, 11.5e9, 8)]
    )
    bands = np.array(["C"] * 8 + ["X"] * 8, dtype="U4")
    tau_true, _ = grid.lookup(pwv_true, freqs)

    n_ant = 120
    sigma_tau = 0.0055
    rng = np.random.default_rng(2026)
    tau_noisy = tau_true[None, None, :] + rng.normal(
        0.0, sigma_tau, size=(1, n_ant, freqs.size)
    )
    # Bounded Stage A clamps negative slopes to 0.0.
    tau_z = np.maximum(tau_noisy, 0.0).astype(np.float32)
    tau_err = np.full_like(tau_z, sigma_tau, dtype=np.float32)
    # Stage A marks cells with tau == 0 or sigma_tau / tau > 0.5 as poorly_identified.
    ok = (tau_z > 0.0) & (tau_err / np.maximum(tau_z, 1e-9) <= 0.5)
    # Confirm most cells genuinely fail the 2σ SNR cut (the low-band regime).
    assert float(ok.mean()) < 0.5
    fit_reason = np.where(ok, "ok", "poorly_identified").astype(object)

    ds = xr.Dataset(
        {
            "tau_zenith": (("scan", "antenna", "spw"), tau_z),
            "tau_err": (("scan", "antenna", "spw"), tau_err),
            "fit_success": (("scan", "antenna", "spw"), ok),
            "fit_reason": (("scan", "antenna", "spw"), fit_reason),
        },
        coords={
            "scan_time_start": (("scan",), np.array([0.0])),
            "scan_time_end": (("scan",), np.array([600.0])),
            "band": (("spw",), bands),
        },
    )
    attach_stage_b(ds, {0: grid}, freqs, group_duration_s=None)

    pwv_vals = ds["pwv"].values[0]
    assert np.all(np.isfinite(pwv_vals))
    # Unconditional fit_success masking biases median PWV above ~20 mm; retaining
    # positive interior poorly_identified cells keeps median close to truth.
    median_pwv = float(np.median(pwv_vals))
    assert abs(median_pwv - pwv_true) < 3.0, (
        f"C/X median PWV={median_pwv:.2f} mm biased away from {pwv_true:.2f} mm"
    )


def test_attach_stage_b_low_band_excludes_clamped_nan_err_and_hard_failed() -> None:
    """Even on C/X bands, clamped, NaN-error, and hard-failed cells are excluded."""
    grid = _make_cx_pwv_grid()
    pwv_true = 8.0
    freqs = np.linspace(4.5e9, 11.5e9, 10)
    bands = np.array(["C"] * 5 + ["X"] * 5, dtype="U4")
    tau_true, _ = grid.lookup(pwv_true, freqs)

    tau_z = tau_true[None, None, :].astype(np.float32).copy()
    # Large tau_err so every interior cell has sigma_tau/tau > 0.5 (poorly_identified).
    tau_err = np.full_like(tau_z, 0.02, dtype=np.float32)
    fit_success = np.zeros_like(tau_z, dtype=bool)
    fit_reason = np.full(tau_z.shape, "poorly_identified", dtype=object)

    # Inject every forbidden failure mode on low-band SPWs 0..4:
    tau_z[0, 0, 0] = 0.0  # lower-bound clamped
    tau_z[0, 0, 1] = np.float32(1.0 - 1e-6)  # upper-bound clamped (float32)
    tau_z[0, 0, 2] = 0.5  # high_chi2 hard failure with corrupted finite tau
    fit_reason[0, 0, 2] = "high_chi2"
    tau_z[0, 0, 3] = 0.5  # fit_failed hard failure with corrupted finite tau
    fit_reason[0, 0, 3] = "fit_failed"
    tau_z[0, 0, 4] = 0.5  # non-finite error
    tau_err[0, 0, 4] = np.nan

    ds = xr.Dataset(
        {
            "tau_zenith": (("scan", "antenna", "spw"), tau_z),
            "tau_err": (("scan", "antenna", "spw"), tau_err),
            "fit_success": (("scan", "antenna", "spw"), fit_success),
            "fit_reason": (("scan", "antenna", "spw"), fit_reason),
        },
        coords={
            "scan_time_start": (("scan",), np.array([0.0])),
            "scan_time_end": (("scan",), np.array([600.0])),
            "band": (("spw",), bands),
        },
    )
    attach_stage_b(ds, {0: grid}, freqs, group_duration_s=None)
    np.testing.assert_allclose(ds["pwv"].values[0, 0], pwv_true, atol=0.1)


def test_pwv_at_bound_respects_custom_bounds_and_step() -> None:
    """Custom grid min/max/step override the default 1–50 mm / 0.5 mm bounds."""
    pwv = np.array([1.0, 1.5, 1.6, 5.0, 9.4, 9.5, 10.0, np.nan])
    np.testing.assert_array_equal(
        pwv_at_bound(pwv, pwv_min_mm=1.0, pwv_max_mm=10.0, pwv_step_mm=0.5),
        [True, True, False, False, False, True, True, False],
    )
    np.testing.assert_array_equal(
        pwv_at_bound(
            np.array([2.5, 3.1, 47.9, 48.5]),
            pwv_min_mm=1.0,
            pwv_max_mm=50.0,
            pwv_step_mm=2.0,
        ),
        [True, False, False, True],
    )


def test_pwv_grid_bounds_reads_attrs_and_falls_back_to_defaults() -> None:
    """pwv_grid_bounds returns persisted attrs when present, defaults when absent."""
    assert pwv_grid_bounds(xr.Dataset()) == (
        DEFAULT_PWV_MIN_MM,
        DEFAULT_PWV_MAX_MM,
        DEFAULT_PWV_STEP_MM,
    )
    ds = xr.Dataset(
        attrs={
            "pwv_grid_min_mm": 0.5,
            "pwv_grid_max_mm": 12.0,
            "pwv_grid_step_mm": 1.0,
        }
    )
    assert pwv_grid_bounds(ds) == (0.5, 12.0, 1.0)


def test_attach_stage_b_persists_grid_bounds_and_warns_at_custom_ceiling(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """attach_stage_b persists actual grid bounds/step and warns at a custom 10 mm ceiling."""
    grid = make_pwv_grid()  # 1–10 mm, 0.5 mm step
    ds = _stage_b_dataset(grid, [9.8, 9.8])
    with caplog.at_level(logging.WARNING, logger="tipopac.anchor"):
        attach_stage_b(ds, {0: grid, 1: grid}, _GROUPED_FREQS, group_duration_s=None)

    assert ds.attrs["pwv_grid_min_mm"] == pytest.approx(1.0)
    assert ds.attrs["pwv_grid_max_mm"] == pytest.approx(10.0)
    assert ds.attrs["pwv_grid_step_mm"] == pytest.approx(0.5)
    assert any("1–10 mm search range" in rec.getMessage() for rec in caplog.records)


def test_attach_stage_b_uses_custom_step_for_bound_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A 2 mm grid step flags PWV within 2 mm of the grid edge."""
    pwv_axis = np.linspace(2.0, 20.0, 10)  # step = 2.0 mm
    freq = np.linspace(10e9, 30e9, 41)
    tau = pwv_axis[:, None] * (1.0 + 0.01 * freq[None, :] / 1e9) * 0.01
    tb = 270.0 * (1.0 - np.exp(-tau))
    grid = PwvGrid(
        pwv_mm=pwv_axis, freq_Hz=freq, tau_z=tau, tb_z=tb, pwv_unscaled_mm=8.0
    )

    ds = _stage_b_dataset(grid, [18.5, 18.5])
    with caplog.at_level(logging.WARNING, logger="tipopac.anchor"):
        attach_stage_b(ds, {0: grid, 1: grid}, _GROUPED_FREQS, group_duration_s=None)

    assert ds.attrs["pwv_grid_min_mm"] == pytest.approx(2.0)
    assert ds.attrs["pwv_grid_max_mm"] == pytest.approx(20.0)
    assert ds.attrs["pwv_grid_step_mm"] == pytest.approx(2.0)
    assert any("2–20 mm search range" in rec.getMessage() for rec in caplog.records)
