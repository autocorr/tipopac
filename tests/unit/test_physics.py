"""Unit tests for tipopac.physics (design.md §5.1)."""

from __future__ import annotations

import numpy as np
import pytest

from tipopac.physics import T_CMB, k2nt, mean_radiating_T, tsys_model

_H = 6.6261e-34
_K = 1.3806e-23


def test_k2nt_rayleigh_jeans() -> None:
    """In the Rayleigh-Jeans limit (hν/kT ≪ 1), k2nt should return ≈ T.

    At 10 GHz, 300 K: x = hν/kT ≈ 1.6e-3, so k2nt ≈ T·(1 − x/2) — within
    ~0.08% of T.  Tolerance is 1% to leave room for floating-point rounding.
    """
    T = 300.0
    nu = 10e9  # 10 GHz
    result = k2nt(T, nu)
    assert abs(result - T) / T < 1e-2, (
        f"Rayleigh-Jeans deviation too large: {result} vs {T}"
    )


def test_k2nt_high_freq_limit() -> None:
    """At very high frequency (hν ≫ kT), k2nt should approach zero."""
    T = 300.0
    nu = 1e15  # optical — far above Rayleigh-Jeans
    result = float(k2nt(T, nu))
    assert result >= 0.0
    assert result < 1.0


def test_k2nt_positive() -> None:
    """k2nt must be positive for all physically reasonable inputs."""
    T_arr = np.array([10.0, 100.0, 300.0, 3000.0])
    nu_arr = np.array([1e9, 10e9, 50e9, 300e9])
    for T in T_arr:
        for nu in nu_arr:
            assert k2nt(T, nu) > 0.0, f"k2nt({T}, {nu}) ≤ 0"


def test_k2nt_vectorised() -> None:
    """k2nt accepts array T and returns an array of the same shape."""
    T = np.array([200.0, 250.0, 300.0])
    result = k2nt(T, 10e9)
    assert result.shape == T.shape
    assert np.all(result > 0)


def test_tsys_model_zero_tau() -> None:
    """tsys_model with tau0=0 must return T0 everywhere."""
    z = np.linspace(20.0, 70.0, 20)
    T0, Twmt = 55.0, 270.0
    result = tsys_model(z, T0, tau0=0.0, Twmt=Twmt)
    np.testing.assert_allclose(result, T0, rtol=1e-6)


def test_tsys_model_round_trip() -> None:
    """Residuals from the exact model should be zero (no noise)."""
    z = np.array([35.0, 45.0, 55.0, 65.0])
    T0_R, tau0, Twmt = 50.0, 0.1, 270.0
    Tsys = tsys_model(z, T0_R, tau0, Twmt)
    resid = Tsys - tsys_model(z, T0_R, tau0, Twmt)
    np.testing.assert_allclose(resid, 0.0, atol=1e-10)


def test_tsys_model_increases_with_airmass() -> None:
    """Tsys must increase as zenith angle increases (more atmosphere)."""
    z = np.linspace(30.0, 70.0, 10)
    Tsys = tsys_model(z, T0=50.0, tau0=0.1, Twmt=270.0)
    assert np.all(np.diff(Tsys) > 0), "Tsys should increase with ZA for tau0 > 0"


def test_mean_radiating_T_value() -> None:
    """Ulvestad 1987: mean_radiating_T(280) == 256.9 + 0.445*6.85 = 259.948 K."""
    result = mean_radiating_T(280.0)
    assert result == pytest.approx(259.948, rel=1e-6)


def test_mean_radiating_T_celsius_conversion() -> None:
    """Ulvestad takes °C: at 273.15 K (0 °C) the relation returns its intercept.

    Guards the unit trap — dropping the −273.15 gives 378.4 K here.
    """
    assert mean_radiating_T(273.15) == pytest.approx(256.9, rel=1e-9)


def test_mean_radiating_T_vectorised() -> None:
    """mean_radiating_T accepts an array."""
    T = np.array([250.0, 280.0, 300.0])
    result = mean_radiating_T(T)
    expected = 256.9 + 0.445 * (T - 273.15)
    np.testing.assert_allclose(result, expected)


# ---------------------------------------------------------------------------
# Attenuated-CMB term (design.md §5.1)
# ---------------------------------------------------------------------------


def _fit_tau(z, tsys, Twmt, Tcmb):
    """Recover (T0, τ) from a tipping curve at a fixed amplitude."""
    from scipy.optimize import least_squares

    res = least_squares(
        lambda p: tsys - tsys_model(z, p[0], p[1], Twmt, Tcmb),
        [40.0, 0.05],
        bounds=([0.0, 0.0], [300.0, 1.0]),
    )
    return float(res.x[0]), float(res.x[1])


def test_tsys_model_with_cmb_round_trips() -> None:
    """Fitting with the CMB term recovers the generating (T0, τ) exactly."""
    nu = 22e9
    Tcmb = float(k2nt(T_CMB, nu))
    Twmt = float(k2nt(270.0, nu))
    z = 90.0 - np.array([18.0, 20, 25, 30, 40, 50, 60, 75, 90])
    tsys = tsys_model(z, 40.0, 0.075, Twmt, Tcmb)

    T0_fit, tau_fit = _fit_tau(z, tsys, Twmt, Tcmb)
    assert tau_fit == pytest.approx(0.075, rel=1e-6)
    assert T0_fit == pytest.approx(40.0, rel=1e-6)


def test_omitting_cmb_term_biases_tau_low() -> None:
    """Regression guard: Tcmb=0 reproduces the historical ~0.8% low-τ bias.

    The tipping amplitude should be (Twmt − Tcmb); using Twmt makes it too
    large, which the fit compensates with a τ that is too small. Pins the
    defect so it cannot be silently reintroduced.
    """
    nu = 22e9
    Tcmb = float(k2nt(T_CMB, nu))
    Twmt = float(k2nt(270.0, nu))
    z = 90.0 - np.array([18.0, 20, 25, 30, 40, 50, 60, 75, 90])
    tsys = tsys_model(z, 40.0, 0.075, Twmt, Tcmb)

    _T0_bad, tau_bad = _fit_tau(z, tsys, Twmt, 0.0)
    bias = (tau_bad - 0.075) / 0.075
    assert -0.012 < bias < -0.006, f"expected ~-0.8% bias, got {bias:.4%}"
    # The linearised prediction is -Tcmb/Twmt.
    assert bias == pytest.approx(-Tcmb / Twmt, rel=0.25)


def test_predicted_tsys_masks_horizon_and_subhorizon_zenith_angles() -> None:
    """z < 0 or z >= ZENITH_MAX_DEG must produce NaN without exp overflow warnings."""
    import warnings

    from tests.factories import make_fitted_dataset
    from tipopac.physics import ZENITH_MAX_DEG, predicted_tsys

    ds = make_fitted_dataset(n_scan=1, n_ant=1, n_spw=1)
    ds.attrs["mode"] = "independent_tau"
    ds.attrs["spillover_model"] = "eta_band_poly_v3"
    ds["zenith_angle"].values[0, 0, :5] = [45.0, ZENITH_MAX_DEG, 90.0, 90.5, -1.0]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        pred = predicted_tsys(ds)

    assert np.isfinite(pred.values[0, 0, 0, :, 0]).all()
    assert np.isnan(pred.values[0, 0, 0, :, 1:5]).all()


@pytest.mark.parametrize("nu_Hz", [1e6, 1e9])
def test_k2nt_low_frequency_taylor_precision(nu_Hz: float) -> None:
    """At low frequency (small x = hν/kT), expm1 preserves full float64 precision."""
    import xarray as xr

    T = 300.0
    x = _H * nu_Hz / (_K * T)
    # T * x / (exp(x) - 1) = T * (1 - x/2 + x^2/12 - x^4/720 + ...)
    expected = T * (1.0 - 0.5 * x + (x**2) / 12.0)
    got = float(k2nt(T, nu_Hz))
    assert got == pytest.approx(expected, rel=1e-13, abs=0.0)

    # Also verify xarray.DataArray input keeps its DataArray type and value.
    da = xr.DataArray([nu_Hz], dims=("spw",), coords={"spw": [0]})
    da_res = k2nt(T, da)
    assert isinstance(da_res, xr.DataArray)
    assert float(da_res.values[0]) == pytest.approx(expected, rel=1e-13, abs=0.0)


def test_predicted_tsys_polarization_slices_in_gauge_mode() -> None:
    """predicted_tsys must align R/L signs across single, reversed, and scalar slices."""
    from tests.factories import make_fitted_dataset
    from tipopac.physics import predicted_tsys

    ds = make_fitted_dataset(n_scan=1, n_ant=1, n_spw=1)
    ds.attrs["mode"] = "independent_tau"
    # Give R and L distinct T0_tip and non-zero rho so any sign swap is obvious.
    ds["T0_tip"].values[0, 0, 0, :] = [42.0, 58.0]
    ds["rho"].values[0, 0, 0] = 0.35

    full = predicted_tsys(ds)

    # Single-element list slices
    pred_L_list = predicted_tsys(ds.sel(polarization=["L"]))
    assert pred_L_list.sizes["polarization"] == 1
    assert list(pred_L_list["polarization"].values) == ["L"]
    np.testing.assert_allclose(
        pred_L_list.values, full.sel(polarization=["L"]).values, rtol=1e-12
    )

    pred_R_list = predicted_tsys(ds.sel(polarization=["R"]))
    assert pred_R_list.sizes["polarization"] == 1
    assert list(pred_R_list["polarization"].values) == ["R"]
    np.testing.assert_allclose(
        pred_R_list.values, full.sel(polarization=["R"]).values, rtol=1e-12
    )

    # Reversed polarization order
    pred_rev = predicted_tsys(ds.sel(polarization=["L", "R"]))
    assert list(pred_rev["polarization"].values) == ["L", "R"]
    np.testing.assert_allclose(
        pred_rev.values, full.sel(polarization=["L", "R"]).values, rtol=1e-12
    )

    # Scalar polarization slice (must NOT broadcast back to polarization dim of size 2)
    pred_L_scalar = predicted_tsys(ds.sel(polarization="L"))
    assert "polarization" not in pred_L_scalar.dims
    assert str(pred_L_scalar["polarization"].values) == "L"
    np.testing.assert_allclose(
        pred_L_scalar.values, full.sel(polarization="L").values, rtol=1e-12
    )

    pred_R_scalar = predicted_tsys(ds.sel(polarization="R"))
    assert "polarization" not in pred_R_scalar.dims
    assert str(pred_R_scalar["polarization"].values) == "R"
    np.testing.assert_allclose(
        pred_R_scalar.values, full.sel(polarization="R").values, rtol=1e-12
    )
