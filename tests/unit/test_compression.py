"""Unit tests for tipopac.compression — the per-tip PDIF compression fix (design.md §5.2a)."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
import xarray as xr

from tipopac import schema
from tipopac.compression import (
    CHI2_REF,
    COMPRESSION_FIX_NAME,
    MAX_BETA_DEV,
    MAX_CHI2_FACTOR,
    MIN_SAMPLES,
    PRIOR,
    applied_beta,
    apply_compression,
    band_class,
    fit_compression,
    prior_beta,
)
from tipopac.fit import _compute_tsys, fit_dataset
from tipopac.schema import FlagBit
from tests.factories import make_tipping_dataset

_TAU0 = 0.08
_FREQ = 25e9
_PRIOR_R = PRIOR[("K-wing", "R")]
_PRIOR_L = PRIOR[("K-wing", "L")]


def _compressed(
    beta: float,
    *,
    n_time: int = 60,
    n_ant: int = 1,
    n_spw: int = 1,
    noise_scale: float | np.ndarray = 1.0,
    flat_za: bool = False,
    seed: int = 0,
) -> xr.Dataset:
    """Synthetic tip with D = (S/S_ref)^(−β) and radiometer noise on ln D, scaled per antenna by *noise_scale*."""
    ds = make_tipping_dataset(
        tau0=_TAU0,
        freq_Hz=_FREQ,
        n_time=n_time,
        za_range=(10.0, 70.0),
        n_ant=n_ant,
        n_spw=n_spw,
        per_cell_noise=True,
        flat_za=flat_za,
        seed=seed,
    )
    rng = np.random.default_rng(seed + 1)
    S = ds["switched_sum"].values.astype(np.float64)
    X = 1.0 / np.cos(np.deg2rad(ds["zenith_angle"].values.astype(np.float64)))
    lo = X <= np.quantile(X, 0.25, axis=-1, keepdims=True)
    lo = np.broadcast_to(lo[:, :, None, None, :], S.shape)
    s_ref = np.nanmedian(np.where(lo, S, np.nan), axis=-1)
    sig = S / np.sqrt(ds["bandwidth"].values[0] * ds["exposure_time"].values[0, 0])
    scale = np.broadcast_to(np.asarray(noise_scale, dtype=np.float64), (n_ant,))
    eps = rng.normal(0.0, 1.0, S.shape) * sig * scale[None, :, None, None, None]
    D = (S / s_ref[..., None]) ** (-beta) * np.exp(eps)
    ds["switched_diff"] = (ds["switched_diff"].dims, D.astype(np.float32))
    return ds


def _reasons(fit: xr.Dataset) -> set[str]:
    return {str(r) for r in fit["reason"].values.ravel()}


@pytest.mark.parametrize("beta", [-0.03, 0.0, 0.07, 0.15])
def test_injected_beta_is_recovered(beta: float) -> None:
    """The per-tip β is unbiased on injected compression, within 3σ of the cell scatter."""
    fit = fit_compression(_compressed(beta, n_ant=40))
    assert _reasons(fit) == {"ok"}
    b = fit["beta_fit"].values.ravel()
    assert abs(b.mean() - beta) < 3.0 * b.std(ddof=1) / np.sqrt(b.size)
    np.testing.assert_array_equal(fit["beta"].values, fit["beta_fit"].values)


@pytest.mark.parametrize("beta", [-0.03, 0.07, 0.15])
def test_fix_recovers_uncompressed_tau(beta: float) -> None:
    """Stage-A τ matches the truth with the fix; without it, τ is biased by about +1.25β."""
    on = _compressed(beta, n_ant=8)
    off = on.copy(deep=True)
    fit_dataset(on, mode="tau_per_antenna", spillover_model=False, compression_fix=True)
    fit_dataset(
        off, mode="tau_per_antenna", spillover_model=False, compression_fix=False
    )
    tau_on = on["tau_zenith"].values.ravel().astype(np.float64)
    err_on = on["tau_err"].values.ravel().astype(np.float64)
    tau_off = off["tau_zenith"].values.ravel().astype(np.float64)
    assert abs(tau_on.mean() - _TAU0) < 3.0 * err_on.mean() / np.sqrt(tau_on.size)
    gain = (tau_off.mean() / _TAU0 - 1.0) / beta
    assert 0.8 < gain < 1.8


def test_fix_off_is_bit_identical_and_removes_outputs() -> None:
    """``compression_fix=False`` forms Tsys from the raw D and strips the compression vars and attrs."""
    ds = _compressed(0.07)
    fit_dataset(ds, mode="tau_per_antenna", spillover_model=False, compression_fix=True)
    assert ds.attrs["compression_fix"] == COMPRESSION_FIX_NAME
    fit_dataset(
        ds, mode="tau_per_antenna", spillover_model=False, compression_fix=False
    )
    np.testing.assert_array_equal(ds["Tsys"].values, _compute_tsys(ds).values)
    for name in ("compression_beta", "compression_sref", "compression_reason"):
        assert name not in ds
    assert "compression_fix" not in ds.attrs
    assert "compression_gates" not in ds.attrs


def test_zero_beta_is_bit_identical() -> None:
    """An applied β of exactly 0 returns D unchanged, so Tsys equals the uncorrected value bit for bit.

    Data with true β = 0 still fit a noise-level β, so identity is tested with
    the applied β forced to 0, and on the factory's noise-free constant D.
    """
    ds = _compressed(0.07)
    fit = fit_compression(ds)
    fit["beta"] = xr.zeros_like(fit["beta"])
    out = apply_compression(ds, fit)
    np.testing.assert_array_equal(out, ds["switched_diff"].values)
    np.testing.assert_array_equal(
        _compute_tsys(ds, out).values, _compute_tsys(ds).values
    )

    flat = make_tipping_dataset()
    ref = _compute_tsys(flat).values
    fit_dataset(
        flat, mode="tau_per_antenna", spillover_model=False, compression_fix=True
    )
    assert set(flat["compression_reason"].values.ravel()) == {"ok"}
    np.testing.assert_array_equal(flat["Tsys"].values, ref)


def _assert_fallback(
    ds: xr.Dataset, fit: xr.Dataset, code: str, beta: float | None = None
) -> None:
    """Every cell carries *code*, the prior (or *beta*) as β, and that β applied to D."""
    assert _reasons(fit) == {code}
    expect = np.array([_PRIOR_R, _PRIOR_L]) if beta is None else np.array([beta, beta])
    np.testing.assert_array_equal(fit["beta"].values[0, 0, 0], expect)
    S = ds["switched_sum"].values.astype(np.float64)
    D = ds["switched_diff"].values
    want = D * (S / fit["s_ref"].values[..., None]) ** fit["beta"].values[..., None]
    np.testing.assert_array_equal(apply_compression(ds, fit), want.astype(np.float32))


def test_gate_few_samples() -> None:
    """Fewer than MIN_SAMPLES unflagged samples fall back to the prior."""
    ds = _compressed(0.07)
    ds["flag"][..., MIN_SAMPLES - 1 :] = np.uint8(FlagBit.USER)
    fit = fit_compression(ds)
    _assert_fallback(ds, fit, "few_samples")


def test_gate_low_span() -> None:
    """A tip at a fixed elevation spans too little S and falls back to the prior."""
    ds = _compressed(0.07, flat_za=True)
    fit = fit_compression(ds)
    _assert_fallback(ds, fit, "low_span")


def test_gate_high_chi2_against_the_band_constant() -> None:
    """With fewer than MIN_CHI2_CELLS cells, χ² is gated against ``CHI2_REF`` of the band."""
    scale = np.sqrt(2.0 * MAX_CHI2_FACTOR * CHI2_REF["K"])
    ds = _compressed(0.07, noise_scale=scale)
    fit = fit_compression(ds)
    _assert_fallback(ds, fit, "high_chi2")


def test_gate_high_chi2_against_the_execution_median() -> None:
    """With enough cells, the reference is their median: a uniformly noisy band passes, one outlier fails."""
    scale = np.sqrt(2.0 * MAX_CHI2_FACTOR * CHI2_REF["K"])
    fit = fit_compression(_compressed(0.07, n_ant=50, noise_scale=scale))
    assert _reasons(fit) == {"ok"}

    scales = np.ones(51)
    scales[0] = 2.0 * np.sqrt(MAX_CHI2_FACTOR)
    fit = fit_compression(_compressed(0.07, n_ant=51, noise_scale=scales))
    reason = fit["reason"].values
    assert set(reason[0, 0].ravel()) == {"high_chi2"}
    assert set(reason[0, 1:].ravel()) == {"ok"}
    np.testing.assert_array_equal(fit["beta"].values[0, 0, 0], [_PRIOR_R, _PRIOR_L])


@pytest.mark.parametrize("sign", [+1.0, -1.0])
def test_gate_beta_range_is_symmetric_about_the_prior(sign: float) -> None:
    """|β − prior| beyond MAX_BETA_DEV fails on either side and falls back to the prior."""
    beta = 0.5 * (_PRIOR_R + _PRIOR_L) + sign * (MAX_BETA_DEV + 0.1)
    ds = _compressed(beta)
    fit = fit_compression(ds)
    _assert_fallback(ds, fit, "beta_range")


def test_no_prior_band_is_left_uncorrected() -> None:
    """A band with no prior gets β = 0 and reason no_prior, and D is unchanged."""
    ds = _compressed(0.07)
    ds = ds.assign_coords(band=("spw", np.array(["L"], dtype="U4")))
    fit = fit_compression(ds)
    _assert_fallback(ds, fit, "no_prior", beta=0.0)
    np.testing.assert_array_equal(
        apply_compression(ds, fit), ds["switched_diff"].values
    )


def test_nan_pad_cell_is_no_data_without_warnings() -> None:
    """A cell with no valid sample gets β = 0 and reason no_data, with no runtime warnings."""
    ds = _compressed(0.07, n_spw=2)
    for var in ("switched_sum", "switched_diff"):
        ds[var][:, :, 1] = np.nan
    ds["flag"][:, :, 1] = np.uint8(FlagBit.NO_DATA)
    ds["time_utc"][:, -5:] = np.nan
    for var in ("switched_sum", "switched_diff"):
        ds[var][..., -5:] = np.nan
    ds["flag"][..., -5:] = np.uint8(FlagBit.NO_DATA)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = fit_compression(ds)
        out = apply_compression(ds, fit)
    assert set(fit["reason"].values[:, :, 1].ravel()) == {"no_data"}
    assert set(fit["reason"].values[:, :, 0].ravel()) == {"ok"}
    np.testing.assert_array_equal(fit["beta"].values[:, :, 1], 0.0)
    assert np.isnan(out[:, :, 1]).all()
    assert np.isnan(out[..., -5:]).all()


@pytest.mark.parametrize("bit", [FlagBit.DRIVE, FlagBit.SHADOW])
def test_flagged_samples_do_not_enter_the_fit(bit: FlagBit) -> None:
    """Flagged samples are excluded from the β fit, but the correction is applied to them."""
    ds = _compressed(0.07)
    ds["flag"][..., :10] = np.uint8(bit)
    junk = ds.copy(deep=True)
    junk["switched_diff"][..., :10] = junk["switched_diff"][..., :10] * 1.5
    a, b = fit_compression(ds), fit_compression(junk)
    for k in ("beta", "beta_fit", "s_ref", "chi2", "n"):
        np.testing.assert_array_equal(a[k].values, b[k].values)
    assert int(a["n"].values[0, 0, 0, 0]) == ds.sizes["time"] - 10
    out = apply_compression(ds, a)
    assert (out[..., :10] != ds["switched_diff"].values[..., :10]).all()


def test_vectorised_sums_match_polyfit() -> None:
    """The closed-form sums agree with a per-cell weighted ``np.polyfit`` to 1e-10."""
    ds = _compressed(0.07, n_ant=6, n_spw=3)
    ds["flag"][:, 2, 1, :, 5:12] = np.uint8(FlagBit.SHADOW)
    fit = fit_compression(ds)
    S = ds["switched_sum"].values.astype(np.float64)
    D = ds["switched_diff"].values.astype(np.float64)
    X = 1.0 / np.cos(np.deg2rad(ds["zenith_angle"].values.astype(np.float64)))
    bw = ds["bandwidth"].values
    expo = ds["exposure_time"].values.astype(np.float64)
    for idx in np.ndindex(*S.shape[:-1]):
        i, a, j, _ = idx
        v = ds["flag"].values[idx] == 0
        x_air, s, d = X[i, a][v], S[idx][v], D[idx][v]
        lo = x_air <= np.quantile(x_air, 0.25)
        x = np.log(s / np.median(s[lo]))
        y = np.log(d / np.median(d[lo]))
        w = bw[j] * expo[i][v] * (d / s) ** 2
        coef = np.polyfit(x, y, 1, w=np.sqrt(w))
        chi2 = float(np.sum(w * (y - np.polyval(coef, x)) ** 2)) / (x.size - 2)
        np.testing.assert_allclose(fit["beta_fit"].values[idx], -coef[0], rtol=1e-10)
        np.testing.assert_allclose(fit["chi2"].values[idx], chi2, rtol=1e-10)
        assert fit["n"].values[idx] == v.sum()


def test_band_class_splits_k_and_q() -> None:
    """K splits at the 21.5–23.5 GHz line and Q at 45 GHz; other bands keep their label."""
    assert band_class("K", 22.2e9) == "K-line"
    assert band_class("K", 19.0e9) == "K-wing"
    assert band_class("Q", 44.9e9) == "Q-low"
    assert band_class("Q", 45.0e9) == "Q-wing"
    assert band_class("Ka", 33e9) == "Ka"


def test_fit_dataset_writes_schema_vars_and_attrs() -> None:
    """The fix writes the three schema vars and the provenance attrs, and ``validate`` accepts them."""
    ds = _compressed(0.07)
    fit_dataset(ds, mode="tau_per_antenna", spillover_model=False, compression_fix=True)
    schema.validate(ds)
    assert ds["compression_beta"].dtype == np.float32
    assert ds["compression_reason"].dtype == object
    gates = json.loads(ds.attrs["compression_gates"])
    assert gates["max_beta_dev"] == MAX_BETA_DEV
    assert gates["prior"]["K-wing/R"] == _PRIOR_R


def test_applied_beta_drops_unapplied_cells_and_marks_fits() -> None:
    """``no_prior``/``no_data`` cells carry no β, only ``ok`` cells count as fits, and the prior is per feed."""
    ds = _compressed(0.07, n_ant=4)
    fit_dataset(ds, mode="tau_per_antenna", spillover_model=False, compression_fix=True)
    reasons = ["ok", "high_chi2", "no_data", "no_prior"]
    ds["compression_reason"].values[0, :, 0, 0] = reasons
    out = applied_beta(ds)
    np.testing.assert_array_equal(
        np.isnan(out["beta"].values[0, :, 0, 0]), [False, False, True, True]
    )
    np.testing.assert_array_equal(
        out["fitted"].values[0, :, 0, 0], [True, False, False, False]
    )
    assert out["prior"].sel(polarization="R").item() == _PRIOR_R
    assert out["prior"].sel(polarization="L").item() == _PRIOR_L
    assert prior_beta(ds)["band_class"].item() == "K-wing"


def test_fit_compression_excludes_horizon_and_subhorizon_za() -> None:
    """Sub-horizon samples (negative airmass) must not hijack the low-airmass anchor."""
    ds = _compressed(0.07)
    ds_flagged = ds.copy(deep=True)
    ds_flagged["flag"][..., :2] = np.uint8(FlagBit.DRIVE)
    ref = fit_compression(ds_flagged)

    ds_bad = ds.copy(deep=True)
    ds_bad["zenith_angle"].values[0, 0, 0] = 90.0
    ds_bad["zenith_angle"].values[0, 0, 1] = 90.5
    got = fit_compression(ds_bad)

    assert int(got["n"].values[0, 0, 0, 0]) == int(ref["n"].values[0, 0, 0, 0])
    np.testing.assert_array_equal(
        got["beta_fit"].values[0, 0], ref["beta_fit"].values[0, 0]
    )
