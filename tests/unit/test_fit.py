"""Unit tests for tipopac.fit — both Stage-A backends (design.md §5.3)."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from tipopac import fit
from tipopac import schema
from tipopac import physics
from tipopac.fit import fit_dataset

from tests.factories import make_tipping_dataset


_make_tip_ds = make_tipping_dataset


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_fit_tau_per_antenna_recovers_params() -> None:
    """Fit must recover tau0 within max(0.005, 0.05·tau_true) and T0 within 2 K.

    tau0=0.04 at 10 GHz: Tsys swing ~11 K, std ~3.4 K < 5 K gate (≤18 GHz).
    """
    tau_true = 0.04
    T0_R_true, T0_L_true = 50.0, 48.0
    ds = _make_tip_ds(T0_R=T0_R_true, T0_L=T0_L_true, tau0=tau_true, noise_K=0.3)

    # Synthetic data has no spillover; fit without the term to test core recovery.
    fit_dataset(ds, mode="tau_per_antenna", spillover_model=False)

    assert bool(ds["fit_success"].values[0, 0, 0]), ds["fit_reason"].values[0, 0, 0]
    assert ds["fit_reason"].values[0, 0, 0] == "ok"

    tau_fit = float(ds["tau_zenith"].values[0, 0, 0])
    tol = max(0.005, 0.05 * tau_true)
    assert abs(tau_fit - tau_true) < tol, (
        f"tau recovered {tau_fit:.4f}, true {tau_true:.4f}, tol {tol:.4f}"
    )

    T0_R_fit = float(ds["T0_tip"].values[0, 0, 0, 0])
    T0_L_fit = float(ds["T0_tip"].values[0, 0, 0, 1])
    assert abs(T0_R_fit - T0_R_true) < 2.0, (
        f"T0_R recovered {T0_R_fit:.2f}, true {T0_R_true:.2f}"
    )
    assert abs(T0_L_fit - T0_L_true) < 2.0, (
        f"T0_L recovered {T0_L_fit:.2f}, true {T0_L_true:.2f}"
    )
    assert abs(float(ds["rho"].values[0, 0, 0])) < 3 * float(
        ds["rho_err"].values[0, 0, 0]
    )


@pytest.mark.parametrize("ratio", [0.5, 1.0, 2.0])
def test_gauge_recovers_injected_scale(ratio: float) -> None:
    """With c_R·c_L = 1, the gauge fit recovers τ, ρ = ln(c_L/c_R) and T0_tip."""
    tau_true, T0_R_true, T0_L_true = 0.04, 50.0, 48.0
    ds = _make_tip_ds(
        T0_R=T0_R_true,
        T0_L=T0_L_true,
        tau0=tau_true,
        c_R=ratio**-0.5,
        c_L=ratio**0.5,
    )
    fit_dataset(ds, mode="tau_per_antenna", spillover_model=False)

    assert ds["fit_reason"].values[0, 0, 0] == "ok"
    tau, tau_err = float(ds["tau_zenith"][0, 0, 0]), float(ds["tau_err"][0, 0, 0])
    rho, rho_err = float(ds["rho"][0, 0, 0]), float(ds["rho_err"][0, 0, 0])
    assert abs(tau - tau_true) < 3 * tau_err
    assert abs(rho - np.log(ratio)) < 3 * rho_err
    np.testing.assert_allclose(
        ds["T0_tip"].values[0, 0, 0], [T0_R_true, T0_L_true], atol=2.0
    )


def test_gauge_tau_is_geometric_mean_when_gauge_broken() -> None:
    """With c_R·c_L = k² ≠ 1, τ and T0_tip carry the geometric-mean scale 1/k."""
    tau_true, T0_R_true, T0_L_true = 0.01, 50.0, 48.0
    c_R, c_L = 1.0, 0.5
    k = np.sqrt(c_R * c_L)
    ds = _make_tip_ds(
        T0_R=T0_R_true,
        T0_L=T0_L_true,
        tau0=tau_true,
        c_R=c_R,
        c_L=c_L,
        noise_K=0.01,
    )
    fit_dataset(ds, mode="tau_per_antenna", spillover_model=False)

    Tcmb = float(physics.k2nt(physics.T_CMB, float(ds["frequency"][0])))
    assert ds["fit_reason"].values[0, 0, 0] == "ok"
    np.testing.assert_allclose(
        float(ds["tau_zenith"][0, 0, 0]), tau_true / k, rtol=1e-2
    )
    np.testing.assert_allclose(float(ds["rho"][0, 0, 0]), np.log(c_L / c_R), atol=1e-2)
    np.testing.assert_allclose(
        ds["T0_tip"].values[0, 0, 0],
        (np.array([T0_R_true, T0_L_true]) + Tcmb) / k - Tcmb,
        rtol=1e-2,
    )


def test_gauge_rho_beyond_bound_fails_the_cell() -> None:
    """An L/R ratio past the ρ bound returns a failure reason, not a railed ρ."""
    ds = _make_tip_ds(c_R=1.0, c_L=float(np.exp(3.0)))
    fit_dataset(ds, mode="tau_per_antenna", spillover_model=False)
    assert ds["fit_reason"].values[0, 0, 0] not in ("ok", "poorly_identified")
    assert np.isnan(ds["rho"].values[0, 0, 0])


def test_predicted_tsys_round_trips_the_gauge_fit() -> None:
    """predicted_tsys rebuilds the noiseless injected curve from the gauge fit."""
    ds = _make_tip_ds(c_R=0.8, c_L=1.25, noise_K=0.0, attrs={"mode": "independent_tau"})
    fit_dataset(ds, mode="tau_per_antenna", spillover_model=False)
    ds.attrs["mode"] = "independent_tau"
    ds["tcal_fit"] = ds["tcal_fit"] * 1.3
    np.testing.assert_allclose(
        physics.predicted_tsys(ds).values, ds["Tsys"].values, rtol=1e-4
    )


def test_fit_tau_err_is_positive() -> None:
    """tau_err must be a small positive number for a clean fit."""
    ds = _make_tip_ds()
    fit_dataset(ds, mode="tau_per_antenna")
    tau_err = float(ds["tau_err"].values[0, 0, 0])
    assert tau_err > 0.0
    assert tau_err < 0.05  # sanity: uncertainty should be < 50% of tau


def test_fit_tau_per_antenna_stores_schema_vars() -> None:
    """After fitting, all optional schema vars must have correct dims/dtypes."""
    ds = _make_tip_ds()
    fit_dataset(ds, mode="tau_per_antenna")
    assert {"T0_tip", "rho", "rho_err"} <= set(ds.data_vars)
    assert np.all(np.isnan(ds["T0"].values))
    schema.validate(ds)  # raises SchemaError on mismatch


def test_fit_tcal_fit_equals_tcal_ref_in_tau_per_antenna() -> None:
    """In tau_per_antenna mode, tcal_fit must equal tcal_ref (no correction)."""
    ds = _make_tip_ds()
    fit_dataset(ds, mode="tau_per_antenna")
    np.testing.assert_array_equal(
        ds["tcal_fit"].values[0, 0, 0, :],
        ds["tcal_ref"].values[0, 0, :],
    )


def test_fit_zero_airmass_leverage_is_poorly_identified() -> None:
    """Flat ZA (no airmass leverage) → poorly_identified, not silent success.

    Replaces the legacy `dz_too_small` geometric gate with an identifiability
    signal derived from the fit covariance (σ_τ/τ > _TAU_REL_ERR_MAX). See
    design/design.md §5.3.
    """
    ds = _make_tip_ds(flat_za=True)
    fit_dataset(ds, mode="tau_per_antenna")
    assert not bool(ds["fit_success"].values[0, 0, 0])
    assert ds["fit_reason"].values[0, 0, 0] == "poorly_identified"


def test_fit_too_few_samples() -> None:
    """Only 2 unflagged samples → too_few_samples, fit_success=False."""
    ds = _make_tip_ds(n_time=10)
    # Flag all but two samples
    ds["flag"].values[0, 0, 0, :, 2:] = True
    fit_dataset(ds, mode="tau_per_antenna")
    assert not bool(ds["fit_success"].values[0, 0, 0])
    assert ds["fit_reason"].values[0, 0, 0] == "too_few_samples"


def test_fit_twmt_fallback_tolerates_a_nan_weather_sample() -> None:
    """One NaN weather sample no longer NaNs Twmt and fails the whole cell."""
    ds = _make_tip_ds()
    ds["weather_T"].values[0, 4] = np.nan
    fit_dataset(ds, mode="tau_per_antenna")
    assert ds["fit_reason"].values[0, 0, 0] == "ok"
    assert np.isfinite(ds["tau_zenith"].values[0, 0, 0])


def test_fit_twmt_fallback_nan_weather_does_not_shift_tau() -> None:
    """The surviving samples are identical, so the NaN must change nothing."""
    ds_ref = _make_tip_ds()
    fit_dataset(ds_ref, mode="tau_per_antenna")

    ds_nan = _make_tip_ds()
    ds_nan["weather_T"].values[0, 4] = np.nan
    fit_dataset(ds_nan, mode="tau_per_antenna")

    np.testing.assert_allclose(
        ds_nan["tau_zenith"].values, ds_ref["tau_zenith"].values, rtol=1e-6
    )


def test_fit_t_surf_is_the_whole_scan_mean_not_the_kept_samples() -> None:
    """Stage A reads the per-scan T_surf, so flagging samples cannot shift it.

    Weather ramps 270→290 K about the 280 K used to synthesise Tsys; flagging
    the cold third leaves the kept-sample mean 3.5 K high, which biases the
    Ulvestad Twmt and τ with it.
    """
    ds = _make_tip_ds(noise_K=0.0, n_time=30)
    ds["weather_T"].values[0, :] = np.linspace(270.0, 290.0, 30).astype(np.float32)
    ds["flag"].values[0, 0, 0, :, :10] = True
    fit_dataset(ds, mode="tau_per_antenna", spillover_model=False)
    assert ds["fit_reason"].values[0, 0, 0] == "ok"
    np.testing.assert_allclose(ds["tau_zenith"].values[0, 0, 0], 0.04, rtol=1e-4)


@pytest.mark.filterwarnings("error:Mean of empty slice")
def test_fit_twmt_fallback_all_nan_weather_uses_the_climatological_t_surf() -> None:
    """No grid T_mean and no finite weather → Ulvestad on the archive mean.

    These cells used to be `fit_failed`; a weatherless scan is rare enough
    that a climatological `T_surf` beats discarding the tip (design.md §5).
    """
    ds = _make_tip_ds()
    ds["weather_T"].values[:] = np.nan
    fit_dataset(ds, mode="tau_per_antenna")

    assert ds["fit_reason"].values[0, 0, 0] == "ok"
    assert bool(ds["fit_success"].values[0, 0, 0])
    expected = physics.k2nt(
        physics.mean_radiating_T(schema.VLA_CLIMATOLOGICAL_SURFACE_T_K),
        ds.coords["frequency"].values[0],
    )
    assert ds["Twmt"].values[0, 0] == pytest.approx(expected, rel=1e-6)


def test_valid_samples_applies_tr_upper_to_both_pols() -> None:
    """The 300 K ceiling gates L as well as R (it used to gate R only)."""
    from tipopac.fit import _TR_UPPER, valid_samples

    n = 5
    tsys_R = np.full(n, 100.0)
    tsys_L = np.full(n, 100.0)
    tsys_L[2] = _TR_UPPER + 1.0
    sigma = np.full(n, 1.0)
    flag = np.zeros(n, dtype=bool)

    keep = valid_samples(tsys_R, tsys_L, sigma, sigma, flag, flag)
    assert not keep[2]
    assert keep.sum() == n - 1


def test_valid_samples_treats_any_nonzero_flag_as_flagged() -> None:
    from tipopac.fit import valid_samples

    n = 4
    tsys = np.full(n, 100.0)
    sigma = np.full(n, 1.0)
    flag_R = np.array([0, 2, 0, 12], dtype=np.uint8)
    flag_L = np.array([0, 0, 8, 0], dtype=np.uint8)

    keep = valid_samples(tsys, tsys, sigma, sigma, flag_R, flag_L)
    np.testing.assert_array_equal(keep, [True, False, False, False])


def test_fit_screens_hot_l_pol_sample() -> None:
    """A single L>300 K sample is dropped, matching the R-side behaviour."""
    ds = _make_tip_ds(n_time=10, noise_K=0.0)
    ds["switched_sum"].values[0, 0, 0, 1, 3] *= 20.0
    fit_dataset(ds, mode="tau_per_antenna")
    # Dropping one sample of ten still leaves a converged fit.
    assert bool(ds["fit_success"].values[0, 0, 0])


def test_fit_resid_clip_removes_outlier() -> None:
    """A single large outlier is clipped and the fit still converges."""
    ds = _make_tip_ds(noise_K=0.0)  # noiseless baseline
    # Inject a 10 K outlier in R-pol at time index 5
    ds["switched_sum"].values[0, 0, 0, 0, 5] += 2.0 * 10.0 / 5.0  # +10 K in Tsys
    fit_dataset(ds, mode="tau_per_antenna")
    assert bool(ds["fit_success"].values[0, 0, 0]), (
        f"Expected success after clip, got: {ds['fit_reason'].values[0, 0, 0]}"
    )


@pytest.mark.parametrize("max_pass", [1, 3])
def test_screen_antenna_kept_samples_match_the_fitted_mask(
    monkeypatch: pytest.MonkeyPatch, max_pass: int
) -> None:
    """The kept samples and `res` always come from the same mask.

    `max_pass=1` forces the exhaustion path (the H3 bug: mask narrowed, `res`
    not refit). `max_pass=3` takes the ordinary break path, where the mask is
    non-trivial — it guards against hoisting the in-loop mask capture.
    """
    monkeypatch.setattr(fit, "_RES_REJECT_MAX_PASS", max_pass)

    freq_Hz = 10e9
    T_surf = 280.0
    Twmt = float(physics.k2nt(physics.mean_radiating_T(T_surf), freq_Hz))
    Tcmb = float(physics.k2nt(physics.T_CMB, freq_Hz))
    z = np.linspace(35.0, 65.0, 30)
    tsys_R = np.asarray(physics.tsys_model(z, 50.0, 0.04, Twmt, Tcmb))
    tsys_L = np.asarray(physics.tsys_model(z, 48.0, 0.04, Twmt, Tcmb))
    # ~6.7σ: past the 4σ cut, small enough to stay under the reduced-χ² gate
    # once the loop retains it.
    tsys_R[5] += 2.0
    sigma = np.full(z.size, 0.3)
    flag = np.zeros(z.size, dtype=bool)

    sc = fit._screen_antenna(
        z,
        tsys_R,
        tsys_L,
        sigma,
        sigma.copy(),
        flag,
        flag.copy(),
        T_surf,
        freq_Hz,
        1.0,
    )

    assert sc["reason"] in ("ok", "poorly_identified")
    n_c = sc["z_c"].size
    assert sc["fun"].size == 2 * n_c
    assert sc["jac"].shape[0] == sc["fun"].size
    for key in ("tsys_R_c", "tsys_L_c", "sigma_R_c", "sigma_L_c", "spill_c"):
        assert sc[key].size == n_c


def test_fit_invalid_mode_raises() -> None:
    """Unrecognised mode raises ValueError before touching the dataset."""
    ds = _make_tip_ds()
    with pytest.raises(ValueError, match="mode"):
        fit_dataset(ds, mode="banana")


def test_fit_mode_stored_in_attrs() -> None:
    """ds.attrs['mode'] is set to the mode string after fitting."""
    ds = _make_tip_ds()
    fit_dataset(ds, mode="tau_per_antenna")
    assert ds.attrs["mode"] == "tau_per_antenna"


def _make_tcal_ds(
    tau0: float = 0.06,
    T0_R: float = 50.0,
    T0_L: float = 48.0,
    c_R: list[float] | None = None,
    c_L: list[float] | None = None,
    freq_Hz: float = 10e9,
    n_time: int = 30,
    noise_K: float = 0.3,
    rng: np.random.Generator | None = None,
) -> xr.Dataset:
    """Dataset with per-antenna Tcal correction factors applied to switched_sum.

    Simulates miscalibrated Tcal: Tsys_measured = Tsys_true / c_a.
    The tcal_solve fitter should recover c_a within 1%.
    """
    n_ant = len(c_R) if c_R is not None else 3
    if c_R is None:
        c_R = [1.0] * n_ant
    if c_L is None:
        c_L = [1.0] * n_ant
    if rng is None:
        rng = np.random.default_rng(99)

    T_surf = 280.0
    Twmt = float(physics.k2nt(physics.mean_radiating_T(T_surf), freq_Hz))
    z = np.linspace(35.0, 65.0, n_time)
    tsys_R_clean = physics.tsys_model(z, T0_R, tau0, Twmt)
    tsys_L_clean = physics.tsys_model(z, T0_L, tau0, Twmt)
    tsys_R_true = tsys_R_clean + rng.normal(0, noise_K, n_time)
    tsys_L_true = tsys_L_clean + rng.normal(0, noise_K, n_time)

    tcal = 5.0
    bandwidth_Hz = 2e9
    Tsys_typ = float(np.mean((tsys_R_clean + tsys_L_clean) / 2.0))
    sigma_eff = max(float(noise_K), 0.01)
    # σ = 2·Tsys²/(Tcal·√(Δν·τ_int))  →  τ_int = 4·Tsys⁴/(Tcal²·σ²·Δν)
    expo_s = float(4.0 * Tsys_typ**4 / (tcal**2 * sigma_eff**2 * bandwidth_Hz))
    switched_diff = np.ones((1, n_ant, 1, 2, n_time), dtype=np.float32)
    switched_sum = np.zeros((1, n_ant, 1, 2, n_time), dtype=np.float32)
    for ia in range(n_ant):
        # Tsys_measured = Tsys_true / c → switched_sum = 2 * Tsys_true / (c * tcal_ref)
        switched_sum[0, ia, 0, 0, :] = (2.0 * tsys_R_true / (c_R[ia] * tcal)).astype(
            np.float32
        )
        switched_sum[0, ia, 0, 1, :] = (2.0 * tsys_L_true / (c_L[ia] * tcal)).astype(
            np.float32
        )

    ant_names = [f"ea{i + 1:02d}" for i in range(n_ant)]
    return xr.Dataset(
        data_vars={
            "switched_diff": (
                ("scan", "antenna", "spw", "polarization", "time"),
                switched_diff,
            ),
            "switched_sum": (
                ("scan", "antenna", "spw", "polarization", "time"),
                switched_sum,
            ),
            "zenith_angle": (
                ("scan", "antenna", "time"),
                np.tile(z.astype(np.float32), (1, n_ant, 1)),
            ),
            "azimuth": (
                ("scan", "antenna", "time"),
                np.full((1, n_ant, z.size), 5.0, dtype=np.float32),
            ),
            "tcal_ref": (
                ("antenna", "spw", "polarization"),
                np.full((n_ant, 1, 2), tcal, dtype=np.float32),
            ),
            "weather_T": (
                ("scan", "time"),
                np.full((1, n_time), T_surf, dtype=np.float32),
            ),
            "weather_P": (
                ("scan", "time"),
                np.full((1, n_time), 85000.0, dtype=np.float32),
            ),
            "weather_RH": (
                ("scan", "time"),
                np.full((1, n_time), 0.3, dtype=np.float32),
            ),
            "exposure_time": (
                ("scan", "time"),
                np.full((1, n_time), expo_s, dtype=np.float32),
            ),
            "flag": (
                ("scan", "antenna", "spw", "polarization", "time"),
                np.zeros((1, n_ant, 1, 2, n_time), dtype=np.uint8),
            ),
        },
        coords={
            "scan": np.array([1], dtype=np.intp),
            "antenna": ant_names,
            "spw": np.array([0], dtype=np.intp),
            "polarization": list(schema.POL_VALUES),
            "xyz": ["X", "Y", "Z"],
            "frequency": (("spw",), np.array([freq_Hz])),
            "bandwidth": (("spw",), np.array([2e9])),
            "band": (("spw",), np.array(["K"], dtype="U4")),
            "antenna_position": (
                ("antenna", "xyz"),
                np.zeros((n_ant, 3), dtype=np.float64),
            ),
            "dish_diameter": (("antenna",), np.full(n_ant, 25.0)),
            "scan_time_start": (("scan",), np.array([0.0])),
            "scan_time_end": (("scan",), np.array([90.0])),
            "time_utc": (
                ("scan", "time"),
                np.arange(n_time, dtype=np.float64)[np.newaxis, :],
            ),
        },
    )


def test_fit_tcal_solve_recovers_params() -> None:
    """tcal_solve: recover tau0 and per-antenna Tcal corrections within 1%.

    noise_K=0.002 is intentionally low: at ≥0.01 K the bounded optimizer finds a
    local minimum where all c values shift by a common factor α and tau scales with
    α — the (T0, c, tau)→(T0·α, c·α, tau·α) near-degeneracy that v2.6 escaped via
    multi-layer bound relaxation (design.md §5.3 single-pass policy).
    """
    tau_true = 0.06
    c_R_true = [1.0, 1.05, 0.97]
    c_L_true = [1.0, 0.98, 1.03]

    ds = _make_tcal_ds(tau0=tau_true, c_R=c_R_true, c_L=c_L_true, noise_K=0.002)
    # Synthetic data has no spillover; fit without the term to test core recovery.
    fit_dataset(ds, mode="tcal_solve", spillover_model=False)

    assert ds["fit_success"].values.all(), ds["fit_reason"].values

    tau_fits = ds["tau_zenith"].values[0, :, 0]
    assert np.all(np.isclose(tau_fits, tau_fits[0])), (
        "tau_zenith must be equal across antennas"
    )

    tol = max(0.005, 0.05 * tau_true)
    assert abs(float(tau_fits[0]) - tau_true) < tol, (
        f"tau recovered {tau_fits[0]:.4f}, true {tau_true:.4f}"
    )

    tcal_ref = float(ds["tcal_ref"].values[0, 0, 0])  # 5 K for all
    for ia, (cr, cl) in enumerate(zip(c_R_true, c_L_true)):
        tcal_fit_R = float(ds["tcal_fit"].values[0, ia, 0, 0])
        tcal_fit_L = float(ds["tcal_fit"].values[0, ia, 0, 1])
        assert abs(tcal_fit_R / (cr * tcal_ref) - 1.0) < 0.01, (
            f"ant {ia} R Tcal: fit={tcal_fit_R:.4f}, true={cr * tcal_ref:.4f}"
        )
        assert abs(tcal_fit_L / (cl * tcal_ref) - 1.0) < 0.01, (
            f"ant {ia} L Tcal: fit={tcal_fit_L:.4f}, true={cl * tcal_ref:.4f}"
        )

    np.testing.assert_array_equal(ds["T0_tip"].values, ds["T0"].values)
    np.testing.assert_allclose(
        ds["rho"].values,
        np.log(ds["tcal_fit"].values[..., 1] / ds["tcal_fit"].values[..., 0]),
        atol=1e-6,
    )
    assert np.all(np.isnan(ds["rho_err"].values))


def test_fit_tcal_solve_clips_the_seed_to_the_c_bounds() -> None:
    """A screen ρ beyond ±ln 4 must not seed c outside [_C_LO, _C_HI]."""
    ds = _make_tcal_ds(c_R=[1.0, 0.45, 1.0], c_L=[1.0, 2.0, 1.0], noise_K=0.05)
    fit_dataset(ds, mode="tcal_solve", spillover_model=False)
    assert ds["fit_success"].values.all(), ds["fit_reason"].values
    assert np.all(np.isfinite(ds["tau_zenith"].values))


def test_fit_tcal_solve_out_of_bound_c_fails_the_whole_cell() -> None:
    """A true c outside [_C_LO, _C_HI] at low noise gives high_chi2 on every antenna."""
    ds = _make_tcal_ds(c_R=[1.0, 0.45, 1.0], c_L=[1.0, 2.0, 1.0], noise_K=0.002)
    fit_dataset(ds, mode="tcal_solve", spillover_model=False)
    assert (ds["fit_reason"].values == "high_chi2").all(), ds["fit_reason"].values


def test_fit_tcal_solve_schema_valid() -> None:
    """After tcal_solve fit, schema.validate passes."""
    ds = _make_tcal_ds()
    fit_dataset(ds, mode="tcal_solve")
    schema.validate(ds)


def test_fit_tcal_solve_forces_global_tau() -> None:
    """tcal_solve: tau_zenith is equal across all antennas (forces global tau)."""
    ds = _make_tcal_ds()
    fit_dataset(ds, mode="tcal_solve")
    tau_arr = ds["tau_zenith"].values[0, :, 0]
    assert np.all(np.isclose(tau_arr, tau_arr[0]))


def test_fit_tcal_solve_spillover_effect_and_attrs() -> None:
    """Default tcal_solve path: the in-fit spillover term affects the fit and logs attrs.

    Exercises fit_dataset → _build_global_tasks → _global_worker → _screen_antenna
    at 22 GHz. The fixed η·Bg·airmass term perturbs the
    solution; direction is not asserted because it is partly absorbed by the free
    per-antenna `c` (the spillover↔c degeneracy — modeling the term is what stops
    spillover leaking into `c` on real data).
    """
    import json

    from tipopac.spillover import ETA_MODEL_NAME

    ds_on = _make_tcal_ds(tau0=0.10, freq_Hz=22e9, noise_K=0.0)
    ds_off = _make_tcal_ds(tau0=0.10, freq_Hz=22e9, noise_K=0.0)
    fit_dataset(ds_on, mode="tcal_solve", spillover_model=True)
    fit_dataset(ds_off, mode="tcal_solve", spillover_model=False)

    tau_on = float(ds_on["tau_zenith"].values[0, 0, 0])
    tau_off = float(ds_off["tau_zenith"].values[0, 0, 0])
    assert abs(tau_on - tau_off) > 1e-3  # the term has a real effect on the fit
    assert ds_on.attrs["spillover_model"] == ETA_MODEL_NAME
    assert len(json.loads(ds_on.attrs["spillover_eta_coef"])) == 6
    assert "spillover_model" not in ds_off.attrs


def test_fit_multi_scan_multi_ant() -> None:
    """fit_dataset handles multiple scans and antennas without error."""
    ds = _make_tip_ds(n_scan=2, n_ant=3, n_spw=2)
    fit_dataset(ds, mode="tau_per_antenna")
    assert ds["fit_success"].shape == (2, 3, 2)
    # All cells should succeed (clean synthetic data)
    assert ds["fit_success"].values.all()


# ---------------------------------------------------------------------------
# Stage-A additions: t_mean override and process-pool dispatch
# ---------------------------------------------------------------------------


def test_fit_t_mean_override_matches_default_on_matching_data() -> None:
    """Passing an explicit `t_mean` equal to the fallback form recovers the same fit.

    Synthetic data is built against `Twmt = k2nt(mean_radiating_T(280 K), ν)`.
    Passing the same value as `t_mean` should produce a fit numerically
    indistinguishable from the no-override default — proves the override path
    threads through to `_screen_antenna` cleanly.
    """
    T_surf = 280.0
    freq_Hz = 10e9
    Twmt = float(physics.k2nt(physics.mean_radiating_T(T_surf), freq_Hz))

    ds_default = _make_tip_ds(n_scan=2, n_ant=3, freq_Hz=freq_Hz)
    fit_dataset(ds_default, mode="tau_per_antenna")

    ds_override = _make_tip_ds(n_scan=2, n_ant=3, freq_Hz=freq_Hz)
    t_mean = np.full((ds_override.sizes["scan"], ds_override.sizes["spw"]), Twmt)
    fit_dataset(ds_override, mode="tau_per_antenna", t_mean=t_mean)

    np.testing.assert_allclose(
        ds_default["tau_zenith"].values,
        ds_override["tau_zenith"].values,
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        ds_default["T0"].values,
        ds_override["T0"].values,
        rtol=1e-10,
        atol=1e-10,
    )


def test_fit_t_mean_override_changes_tau_when_different() -> None:
    """A wrong T_mean biases τ — sanity check that the override is actually consumed."""
    ds_a = _make_tip_ds(n_ant=2)
    fit_dataset(ds_a, mode="tau_per_antenna")
    tau_a = float(ds_a["tau_zenith"].values[0, 0, 0])

    ds_b = _make_tip_ds(n_ant=2)
    # Halve T_mean → fit needs ~2× τ to reproduce the same Tsys swing.
    t_mean = np.full((ds_b.sizes["scan"], ds_b.sizes["spw"]), 50.0)
    fit_dataset(ds_b, mode="tau_per_antenna", t_mean=t_mean)
    tau_b = float(ds_b["tau_zenith"].values[0, 0, 0])

    assert abs(tau_a - tau_b) > 0.01, (
        f"tau_a={tau_a:.4f}, tau_b={tau_b:.4f} — override appears inert"
    )


def test_fit_t_mean_shape_validation() -> None:
    """Wrong-shaped `t_mean` raises ValueError before the fit runs."""
    ds = _make_tip_ds(n_scan=2, n_spw=3)
    bad = np.zeros((2, 4))  # n_spw=4, dataset has n_spw=3
    with pytest.raises(ValueError, match="t_mean shape"):
        fit_dataset(ds, mode="tau_per_antenna", t_mean=bad)


def test_fit_t_mean_nan_falls_back_to_ulvestad() -> None:
    """NaN cells in `t_mean` invoke the Ulvestad fallback for those cells.

    Result should equal the no-override fit when every cell is NaN, and the
    stored `Twmt` must be the Ulvestad value — the equality check alone would
    pass under any fallback relation.
    """
    freq_Hz = 10e9
    ds_default = _make_tip_ds(n_ant=2, freq_Hz=freq_Hz)
    fit_dataset(ds_default, mode="tau_per_antenna")

    ds_nan = _make_tip_ds(n_ant=2, freq_Hz=freq_Hz)
    t_mean = np.full(
        (ds_nan.sizes["scan"], ds_nan.sizes["spw"]), np.nan, dtype=np.float64
    )
    fit_dataset(ds_nan, mode="tau_per_antenna", t_mean=t_mean)

    np.testing.assert_allclose(
        ds_default["tau_zenith"].values,
        ds_nan["tau_zenith"].values,
        rtol=1e-10,
        atol=1e-12,
    )

    # T_surf = 280 K in the fixture -> k2nt(256.9 + 0.445*6.85, 10 GHz)
    expected = float(physics.k2nt(physics.mean_radiating_T(280.0), freq_Hz))
    np.testing.assert_allclose(ds_nan["Twmt"].values, expected, rtol=1e-5, atol=1e-4)


def test_fit_n_workers_pool_matches_serial_opacity() -> None:
    """Pool dispatch must produce identical results to the serial path (opacity)."""
    ds_serial = _make_tip_ds(n_scan=2, n_ant=3, n_spw=2)
    fit_dataset(ds_serial, mode="tau_per_antenna")

    ds_pool = _make_tip_ds(n_scan=2, n_ant=3, n_spw=2)
    fit_dataset(ds_pool, mode="tau_per_antenna", n_workers=2)

    np.testing.assert_array_equal(
        ds_serial["tau_zenith"].values,
        ds_pool["tau_zenith"].values,
    )
    for var in ("T0", "T0_tip", "rho", "rho_err", "fit_success"):
        np.testing.assert_array_equal(ds_serial[var].values, ds_pool[var].values)


def test_fit_n_workers_pool_matches_serial_tcal() -> None:
    """Pool dispatch must produce identical results to the serial path (tcal_solve)."""
    ds_serial = _make_tcal_ds(noise_K=0.002)
    fit_dataset(ds_serial, mode="tcal_solve")

    ds_pool = _make_tcal_ds(noise_K=0.002)
    fit_dataset(ds_pool, mode="tcal_solve", n_workers=2)

    np.testing.assert_allclose(
        ds_serial["tau_zenith"].values,
        ds_pool["tau_zenith"].values,
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        ds_serial["tcal_fit"].values,
        ds_pool["tcal_fit"].values,
        rtol=1e-10,
        atol=1e-10,
    )


# ---------------------------------------------------------------------------
# Analytic Jacobian (guards the (Twmt − Tcmb) amplitude)
# ---------------------------------------------------------------------------


def test_jac_tcal_matches_finite_difference() -> None:
    """Analytic _jac_tcal must match a central difference of _residuals_tcal.

    ∂pred/∂τ carries amplitude (Twmt − Tcmb), not Twmt — the CMB term falls
    with airmass while the atmospheric term rises. A wrong amplitude here
    still converges, but on an inconsistent gradient and a wrong tau_err.
    """
    from tipopac.fit import _jac_tcal, _residuals_tcal

    rng = np.random.default_rng(7)
    n_ant, n_time = 2, 12
    z_list = [np.linspace(30.0, 70.0, n_time) for _ in range(n_ant)]
    tsys_R_list = [rng.uniform(40.0, 60.0, n_time) for _ in range(n_ant)]
    tsys_L_list = [rng.uniform(40.0, 60.0, n_time) for _ in range(n_ant)]
    sigma_R_list = [np.full(n_time, 0.4) for _ in range(n_ant)]
    sigma_L_list = [np.full(n_time, 0.5) for _ in range(n_ant)]
    Twmt, Tcmb = 265.0, 2.231  # k2nt(2.725, 22 GHz)

    # Non-trivial point: c != 1 and asymmetric T0 so every column is exercised.
    p = np.array([50.0, 1.1, 47.0, 0.95, 52.0, 1.05, 49.0, 1.2, 0.06])
    args = (z_list, tsys_R_list, tsys_L_list, sigma_R_list, sigma_L_list, Twmt, Tcmb)

    analytic = _jac_tcal(p, *args).toarray()

    numeric = np.zeros_like(analytic)
    for j in range(p.size):
        h = 1e-6 * max(abs(p[j]), 1.0)
        p_hi, p_lo = p.copy(), p.copy()
        p_hi[j] += h
        p_lo[j] -= h
        numeric[:, j] = (
            _residuals_tcal(p_hi, *args) - _residuals_tcal(p_lo, *args)
        ) / (2 * h)

    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-7)


def test_jac_tcal_tau_column_uses_twmt_minus_tcmb() -> None:
    """The τ column must scale as (Twmt − Tcmb), not Twmt."""
    from tipopac.fit import _jac_tcal

    z_list = [np.linspace(30.0, 70.0, 8)]
    tsys_R_list = [np.full(8, 50.0)]
    tsys_L_list = [np.full(8, 48.0)]
    sigma_R_list = [np.ones(8)]
    sigma_L_list = [np.ones(8)]
    p = np.array([50.0, 1.0, 48.0, 1.0, 0.05])

    def tau_col(Twmt, Tcmb):
        j = _jac_tcal(
            p, z_list, tsys_R_list, tsys_L_list, sigma_R_list, sigma_L_list, Twmt, Tcmb
        ).toarray()
        return j[:, -1]

    Twmt = 265.0
    Tcmb = 2.231
    # Ratio of τ-column with/without the CMB term is exactly (Twmt−Tcmb)/Twmt.
    ratio = tau_col(Twmt, Tcmb) / tau_col(Twmt, 0.0)
    np.testing.assert_allclose(ratio, (Twmt - Tcmb) / Twmt, rtol=1e-12)


# ---------------------------------------------------------------------------
# Phase 1.3 regressions: convergence, global high_chi2, bounds, horizon ZA
# ---------------------------------------------------------------------------


def test_screen_antenna_nonconverged_returns_fit_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """least_squares returning res.success=False must fail the cell."""
    from scipy.optimize import OptimizeResult

    def _nonconverged(*args: object, **kwargs: object) -> OptimizeResult:
        return OptimizeResult(
            x=np.array([50.0, 48.0, 0.0, 0.04]),
            fun=np.zeros(20),
            jac=np.ones((20, 4)),
            success=False,
            status=0,
            message="max_nfev exceeded",
        )

    monkeypatch.setattr(fit, "least_squares", _nonconverged)
    ds = _make_tip_ds()
    fit_dataset(ds, mode="tau_per_antenna", spillover_model=False)
    assert not bool(ds["fit_success"].values[0, 0, 0])
    assert ds["fit_reason"].values[0, 0, 0] == "fit_failed"


def test_fit_global_nonconverged_and_high_chi2_propagate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Global solve checks res.success and reduced_chi2 > _REDUCED_CHI2_MAX."""
    from scipy.optimize import OptimizeResult

    real_lsq = fit.least_squares

    # 1. Global solve refuses to converge -> fit_failed
    def _fail_global(fun, *args, **kwargs):
        if fun is fit._residuals_tcal:
            return OptimizeResult(
                x=np.asarray(args[0], dtype=float),
                fun=np.zeros(20),
                jac=np.ones((20, len(args[0]))),
                success=False,
                status=0,
            )
        return real_lsq(fun, *args, **kwargs)

    monkeypatch.setattr(fit, "least_squares", _fail_global)
    ds_fail = _make_tcal_ds(noise_K=0.002)
    fit_dataset(ds_fail, mode="tcal_solve", spillover_model=False)
    assert not ds_fail["fit_success"].values.any()
    assert set(ds_fail["fit_reason"].values.ravel()) == {"fit_failed"}

    # 2. Global solve converges with reduced_chi2 > 5 -> high_chi2 (not fit_failed)
    def _bad_chi2_global(fun, *args, **kwargs):
        res = real_lsq(fun, *args, **kwargs)
        if fun is fit._residuals_tcal:
            res.fun = np.full_like(res.fun, 10.0)
        return res

    monkeypatch.setattr(fit, "least_squares", _bad_chi2_global)
    ds_hi = _make_tcal_ds(noise_K=0.002)
    fit_dataset(ds_hi, mode="tcal_solve", spillover_model=False)
    assert not ds_hi["fit_success"].values.any()
    assert set(ds_hi["fit_reason"].values.ravel()) == {"high_chi2"}


def test_railed_rho_with_low_chi2_fails_the_cell() -> None:
    """A pol ratio just past ln(8) that rails with χ²_ν ≤ 5 must still return fit_failed."""
    # exp(2.15) > 8.0, close enough that soft_l1 residuals stay under reduced_chi2 <= 5
    ds = _make_tip_ds(c_R=1.0, c_L=float(np.exp(2.15)), noise_K=0.5)
    fit_dataset(ds, mode="tau_per_antenna", spillover_model=False)
    assert ds["fit_reason"].values[0, 0, 0] == "fit_failed"
    assert not bool(ds["fit_success"].values[0, 0, 0])
    assert np.isnan(ds["rho"].values[0, 0, 0])


def test_global_worker_excludes_flat_za_antenna() -> None:
    """A flat-ZA antenna in tcal_solve must not enter the global solve."""
    ds = _make_tcal_ds(noise_K=0.002)
    # Antenna 2 sits at constant zenith angle and constant Tsys (zero leverage)
    ds["zenith_angle"].values[0, 2, :] = 45.0
    ds["switched_sum"].values[0, 2, 0, :, :] = ds["switched_sum"].values[0, 2, 0, :, :1]
    fit_dataset(ds, mode="tcal_solve", spillover_model=False)
    assert bool(ds["fit_success"].values[0, 0, 0])
    assert bool(ds["fit_success"].values[0, 1, 0])
    assert not bool(ds["fit_success"].values[0, 2, 0])
    assert ds["fit_reason"].values[0, 2, 0] == "poorly_identified"


def test_valid_samples_and_fit_exclude_horizon_and_subhorizon_za() -> None:
    """Samples with z >= 89 deg or z < 0 are excluded from valid_samples and Stage A."""
    from tipopac.fit import valid_samples

    z = np.array([30.0, 89.0, 90.0, 90.5, -1.0, np.nan])
    tsys = np.full(z.size, 60.0)
    sigma = np.full(z.size, 0.5)
    flag = np.zeros(z.size, dtype=np.uint8)
    keep = valid_samples(tsys, tsys, sigma, sigma, flag, flag, z=z)
    np.testing.assert_array_equal(keep, [True, False, False, False, False, False])

    ds = _make_tip_ds(noise_K=0.1)
    ds["zenith_angle"].values[0, 0, 0] = 90.0
    ds["zenith_angle"].values[0, 0, 1] = 90.5
    fit_dataset(ds, mode="tau_per_antenna", spillover_model=False)
    assert bool(ds["fit_success"].values[0, 0, 0])
    assert abs(float(ds["tau_zenith"].values[0, 0, 0]) - 0.04) < 0.005


def test_trf_lower_bound_clamp_snaps_to_exact_zero_and_is_excluded() -> None:
    """Real TRF lower-bound hits (~1e-21) snap to 0.0 and drop out of reductions and global solves."""
    from tipopac.tables import measured_opacity_table

    ds = _make_tip_ds(n_ant=2, freq_Hz=30e9, tau0=0.05, noise_K=0.3)
    # Give ant1 a mild negative slope (-0.5 K/airmass) so TRF hits the τ >= 0 bound.
    z = ds["zenith_angle"].values[0, 1].astype(np.float64)
    airmass = 1.0 / np.cos(np.deg2rad(z))
    tsys_neg = 55.0 - 0.5 * airmass
    tcal = float(ds["tcal_ref"].values[1, 0, 0])
    ds["switched_sum"].values[0, 1, 0, :, :] = (2.0 * tsys_neg / tcal).astype(
        np.float32
    )

    ds_opa = ds.copy(deep=True)
    fit_dataset(ds_opa, mode="tau_per_antenna", spillover_model=False)
    assert ds_opa["fit_reason"].values[0, 1, 0] == "poorly_identified"
    assert not bool(ds_opa["fit_success"].values[0, 1, 0])
    # Exact 0.0 (not TRF interior-point ~1e-21), so antenna_weighted_tau drops it.
    assert float(ds_opa["tau_zenith"].values[0, 1, 0]) == 0.0
    tau_mean, _ = schema.antenna_weighted_tau(ds_opa)
    np.testing.assert_allclose(
        tau_mean.values[0, 0], ds_opa["tau_zenith"].values[0, 0, 0], rtol=1e-6
    )
    _, rows = measured_opacity_table(ds_opa)
    assert len(rows) == 1
    assert rows[0][4] == pytest.approx(float(ds_opa["tau_zenith"].values[0, 0, 0]))

    # Under tcal_solve, the clamped negative-slope antenna is excluded from passing_idx.
    ds_glob = ds.copy(deep=True)
    fit_dataset(ds_glob, mode="tcal_solve", spillover_model=False)
    assert not bool(ds_glob["fit_success"].values[0, 1, 0])
    assert ds_glob["fit_reason"].values[0, 1, 0] == "poorly_identified"


def test_upper_bound_tau_is_poorly_identified_in_screen_and_global(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Railed tau0 >= tau_upper - 1e-6 marks poorly_identified and is excluded from global."""
    # Lower _TAU_HI into the unsaturated linear regime so tau0 genuinely rails at the upper bound.
    monkeypatch.setattr(fit, "_TAU_HI", 0.05)
    ds = _make_tip_ds(tau0=0.06, noise_K=0.5)
    fit_dataset(ds, mode="tau_per_antenna", spillover_model=False)
    assert ds["fit_reason"].values[0, 0, 0] == "poorly_identified"
    assert not bool(ds["fit_success"].values[0, 0, 0])
    assert float(ds["tau_zenith"].values[0, 0, 0]) >= fit._TAU_HI - fit._TAU_BOUND_TOL

    # Global solve hitting _TAU_HI -> poorly_identified as well.
    monkeypatch.undo()
    real_lsq = fit.least_squares

    def _railed_global(fun, *args, **kwargs):
        res = real_lsq(fun, *args, **kwargs)
        if fun is fit._residuals_tcal:
            res.x = res.x.copy()
            res.x[-1] = fit._TAU_HI - 1e-9
        return res

    monkeypatch.setattr(fit, "least_squares", _railed_global)
    ds_g = _make_tcal_ds(noise_K=0.002)
    fit_dataset(ds_g, mode="tcal_solve", spillover_model=False)
    assert set(ds_g["fit_reason"].values.ravel()) == {"poorly_identified"}
    assert not ds_g["fit_success"].values.any()


def test_fit_global_high_chi2_preserves_screened_out_antenna_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When _fit_global fails with high_chi2, screened-out antennas keep their screen reason."""
    real_lsq = fit.least_squares

    def _bad_chi2_global(fun, *args, **kwargs):
        res = real_lsq(fun, *args, **kwargs)
        if fun is fit._residuals_tcal:
            res.fun = np.full_like(res.fun, 10.0)
        return res

    monkeypatch.setattr(fit, "least_squares", _bad_chi2_global)
    ds = _make_tcal_ds(noise_K=0.002)
    # Flag ant2 down to 1 sample so it fails screening with too_few_samples.
    ds["flag"].values[0, 2, 0, :, 1:] = 1
    fit_dataset(ds, mode="tcal_solve", spillover_model=False)
    assert ds["fit_reason"].values[0, 0, 0] == "high_chi2"
    assert ds["fit_reason"].values[0, 1, 0] == "high_chi2"
    assert ds["fit_reason"].values[0, 2, 0] == "too_few_samples"
