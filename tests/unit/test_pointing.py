"""Unit tests for `tipopac.pointing.despike_encoder` and `drive_mask`."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from tipopac.pointing import despike_encoder, drive_mask

BIT_FLIPS = (360 / 256, 360 / 128, 360 / 64, 360 / 8)


def _ds(za: np.ndarray, az: np.ndarray, n_pad: int = 0) -> xr.Dataset:
    n = za.size
    t = np.concatenate([5.1e9 + np.arange(n, dtype=np.float64), np.full(n_pad, np.nan)])
    pad = np.full(n_pad, np.nan)
    return xr.Dataset(
        {
            "zenith_angle": (
                ("scan", "antenna", "time"),
                np.concatenate([za, pad]).astype(np.float32)[None, None, :],
            ),
            "azimuth": (
                ("scan", "antenna", "time"),
                np.concatenate([az, pad]).astype(np.float32)[None, None, :],
            ),
        },
        coords={"time_utc": (("scan", "time"), t[None, :])},
    )


def _tip(n: int = 60, rate: float = 0.4) -> np.ndarray:
    """Zenith-angle ramp that eases in and out at the ends like a real tip."""
    x = np.arange(n, dtype=np.float64)
    return 66.0 - rate * x + 0.15 * np.exp(-x / 2.0) - 0.15 * np.exp(-(n - 1 - x) / 2.0)


def _za(ds: xr.Dataset) -> np.ndarray:
    return ds["zenith_angle"].values[0, 0].astype(np.float64)


def _az(ds: xr.Dataset) -> np.ndarray:
    return ds["azimuth"].values[0, 0].astype(np.float64)


@pytest.mark.parametrize("rate", [0.4, 0.9])
def test_clean_tip_is_untouched(rate: float) -> None:
    za = _tip(rate=rate)
    az = np.full(za.size, 5.0)
    ds = despike_encoder(_ds(za, az))
    np.testing.assert_array_equal(_za(ds), za.astype(np.float32))
    np.testing.assert_array_equal(_az(ds), az.astype(np.float32))
    assert ds.attrs["n_encoder_glitches"] == 0


@pytest.mark.parametrize("jump", [s * j for j in BIT_FLIPS for s in (1, -1)])
@pytest.mark.parametrize("where", [0, 1, 2, 30, -3, -2, -1])
def test_single_glitch_is_repaired_anywhere(jump: float, where: int) -> None:
    truth = _tip()
    za = truth.copy()
    za[where] += jump
    ds = despike_encoder(_ds(za, np.full(za.size, 5.0)))
    np.testing.assert_allclose(_za(ds), truth, atol=0.05)
    assert ds.attrs["n_encoder_glitches"] == 1


@pytest.mark.parametrize("where", [(0, 1), (-2, -1), (20, 21)])
def test_two_adjacent_glitches_are_repaired(where: tuple[int, int]) -> None:
    truth = _tip()
    za = truth.copy()
    za[list(where)] += 45.0
    ds = despike_encoder(_ds(za, np.full(za.size, 5.0)))
    np.testing.assert_allclose(_za(ds), truth, atol=0.1)
    assert ds.attrs["n_encoder_glitches"] == 2


def test_end_glitch_is_extrapolated_not_held() -> None:
    truth = _tip()
    za = truth.copy()
    za[-1] = 89.92
    out = _za(despike_encoder(_ds(za, np.full(za.size, 5.0))))
    assert abs(out[-1] - truth[-1]) < 0.05
    assert abs(out[-1] - truth[-2]) > 0.3


def test_azimuth_glitch_is_repaired() -> None:
    za = _tip()
    truth = np.linspace(4.9, 5.1, za.size)
    az = truth.copy()
    az[0] -= 360 / 64
    az[40] += 360 / 8
    ds = despike_encoder(_ds(za, az))
    np.testing.assert_allclose(_az(ds), truth, atol=0.05)
    assert ds.attrs["n_encoder_glitches"] == 2


def test_azimuth_through_north_is_left_alone() -> None:
    za = _tip()
    az = np.mod(np.linspace(355.0, 365.0, za.size), 360.0)
    ds = despike_encoder(_ds(za, az))
    np.testing.assert_array_equal(_az(ds), az.astype(np.float32))
    assert ds.attrs["n_encoder_glitches"] == 0


def test_azimuth_repair_stays_on_the_raw_branch() -> None:
    za = _tip()
    truth = np.mod(np.linspace(355.0, 365.0, za.size), 360.0)
    az = truth.copy()
    az[45] += 360 / 128
    out = _az(despike_encoder(_ds(za, az)))
    np.testing.assert_allclose(out, truth, atol=0.05)


def test_nan_pad_and_missing_pointing_are_untouched() -> None:
    truth = _tip()
    za = truth.copy()
    za[-1] += 45.0
    ds = _ds(za, np.full(za.size, 5.0), n_pad=7)
    ds = xr.concat([ds, ds], dim="antenna")
    ds["zenith_angle"].values[0, 1] = np.nan
    ds["azimuth"].values[0, 1] = np.nan
    ds = despike_encoder(ds)
    assert np.isnan(ds["zenith_angle"].values[0, 0, -7:]).all()
    assert np.isnan(ds["zenith_angle"].values[0, 1]).all()
    assert np.isnan(ds["azimuth"].values[0, 1]).all()
    np.testing.assert_allclose(_za(ds)[: truth.size], truth, atol=0.05)
    assert ds.attrs["n_encoder_glitches"] == 1


def test_short_scan_is_skipped() -> None:
    za = np.array([60.0, 59.6, 105.0, 58.8])
    ds = despike_encoder(_ds(za, np.full(za.size, 5.0)))
    np.testing.assert_array_equal(_za(ds), za.astype(np.float32))
    assert ds.attrs["n_encoder_glitches"] == 0


def _lead_ramp(n_lead: int = 6, n_ramp: int = 40, n_hold: int = 0) -> np.ndarray:
    """Stationary lead, a 0.3 deg/s elevation ramp, then an optional hold."""
    ramp = 66.0 - 0.3 * np.arange(1, n_ramp + 1, dtype=np.float64)
    return np.concatenate([np.full(n_lead, 66.0), ramp, np.full(n_hold, ramp[-1])])


def _drive(za: np.ndarray, settle_s: float = 3.0, n_pad: int = 0) -> np.ndarray:
    return drive_mask(_ds(za, np.full(za.size, 5.0), n_pad=n_pad), settle_s).values[
        0, 0
    ]


def test_drive_flags_the_lead_and_the_settle_window() -> None:
    mask = _drive(_lead_ramp())
    assert mask[:9].all()
    assert not mask[9:].any()


def test_drive_without_settle_flags_the_lead_only() -> None:
    mask = _drive(_lead_ramp(), settle_s=0.0)
    assert mask[:6].all()
    assert not mask[6:].any()


def test_drive_without_motion_flags_nothing() -> None:
    assert not _drive(np.full(30, 45.0)).any()


def test_drive_leaves_the_pad_unflagged() -> None:
    mask = _drive(_lead_ramp(), n_pad=7)
    assert mask[:9].all()
    assert not mask[-7:].any()


def test_drive_ignores_a_lead_glitch() -> None:
    za = _lead_ramp()
    za[2] += 1.0
    mask = _drive(za, settle_s=0.0)
    assert mask[:6].all()
    assert not mask[6:].any()


def test_drive_flags_a_trailing_hold() -> None:
    mask = _drive(_lead_ramp(n_hold=5))
    assert mask[:9].all()
    assert not mask[9:46].any()
    assert mask[46:].all()


def test_drive_mask_dims() -> None:
    ds = _ds(_lead_ramp(), np.full(46, 5.0))
    ds = xr.concat([ds, ds], dim="antenna")
    mask = drive_mask(ds, 3.0)
    assert mask.dims == ("scan", "antenna", "time")
    assert mask.shape == (1, 2, 46)


def test_drive_counts_a_reverse_lead_as_pre_drive() -> None:
    za = _lead_ramp()
    za[:6] = 66.0 + 0.3 * np.arange(-5, 1)
    mask = _drive(za)
    assert mask[:9].all()
    assert not mask[9:].any()


def test_drive_flags_long_hold_over_half_the_scan() -> None:
    """A stationary hold covering >= 50% of the scan must not zero out median(rate)."""
    # 6 s lead + 30 s ramp + 40 s hold -> 45 of 75 intervals have rate == 0.
    za = _lead_ramp(n_lead=6, n_ramp=30, n_hold=40)
    mask = _drive(za, settle_s=3.0)
    assert mask[:9].all()
    assert not mask[9:36].any()
    assert mask[36:].all()


def test_drive_reverse_pre_slew_plus_drifting_hold_keeps_real_tip() -> None:
    """Reverse pre-slew + tiny positive-drift hold must not invert the tip direction."""
    # Pre-slew up (+0.5 deg/s in el => -0.5 deg/s in za) for 6 s,
    # real tip down (-0.4 deg/s in el => +0.4 deg/s in za) for 25 s,
    # hold for 22 s with tiny +1e-4 deg/s el drift (-1e-4 deg/s in za).
    pre = 30.0 - 0.5 * np.arange(7, dtype=np.float64)  # indices 0..6
    tip = pre[-1] + 0.4 * np.arange(1, 26, dtype=np.float64)  # indices 7..31
    hold = tip[-1] - 1e-4 * np.arange(1, 23, dtype=np.float64)  # indices 32..53
    za = np.concatenate([pre, tip, hold])

    mask = _drive(za, settle_s=3.0)
    assert mask[:10].all()
    assert not mask[10:32].any()
    assert mask[32:].all()


def test_drive_handles_duplicate_timestamps_without_warning() -> None:
    """Duplicate timestamps (dt == 0) must not raise divide-by-zero warnings."""
    import warnings

    za = _lead_ramp(n_lead=6, n_ramp=30)
    ds = _ds(za, np.full(za.size, 5.0))
    # Duplicate one lead timestamp so dt == 0.
    ds["time_utc"].values[0, 2] = ds["time_utc"].values[0, 1]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        mask = drive_mask(ds, 3.0).values[0, 0]
    assert mask[:9].all()
    assert not mask[9:].any()
