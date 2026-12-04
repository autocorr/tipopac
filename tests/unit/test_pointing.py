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


# ---------------------------------------------------------------------------
# Phase 6.5: duplicate timestamps in despike_encoder & multi-segment pre-slews
# ---------------------------------------------------------------------------


def test_despike_duplicate_timestamp_repairs_interior_glitch_without_warning() -> None:
    """Duplicate timestamps (dt == 0) must not emit RuntimeWarnings or disable repair."""
    import warnings

    truth = _tip(n=20, rate=0.4)
    za = truth.copy()
    # Duplicate timestamp at index 5 (dt == 0, dx == 0) and inject a 15 deg glitch.
    za[5] = za[4]
    truth_dup = za.copy()
    za[12] += 15.0
    ds = _ds(za, np.full(za.size, 5.0))
    ds["time_utc"].values[0, 5] = ds["time_utc"].values[0, 4]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = despike_encoder(ds)

    np.testing.assert_allclose(_za(out), truth_dup, atol=0.05)
    assert out.attrs["n_encoder_glitches"] == 1


def test_despike_duplicate_timestamps_near_edges_repair_end_glitches() -> None:
    """Duplicate timestamps adjacent to scan edges still select distinct anchor pairs."""
    import warnings

    truth = _tip(n=25, rate=0.4)
    za = truth.copy()
    za[3] = za[2]
    za[-3] = za[-4]
    truth_dup = za.copy()
    za[0] += 45.0
    za[-1] -= 45.0
    ds = _ds(za, np.full(za.size, 5.0))
    ds["time_utc"].values[0, 3] = ds["time_utc"].values[0, 2]
    ds["time_utc"].values[0, -3] = ds["time_utc"].values[0, -4]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = despike_encoder(ds)

    np.testing.assert_allclose(_za(out), truth_dup, atol=0.1)
    assert out.attrs["n_encoder_glitches"] == 2


def test_despike_all_identical_timestamps_emits_no_warning() -> None:
    """All-identical timestamps fall back to zero slope and repair glitches cleanly."""
    import warnings

    truth = np.full(10, 45.0, dtype=np.float64)
    za = truth.copy()
    za[0] += 30.0
    za[5] -= 30.0
    ds = _ds(za, np.full(za.size, 5.0))
    ds["time_utc"].values[0, :] = 5.1e9

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = despike_encoder(ds)

    np.testing.assert_allclose(_za(out), truth, atol=0.05)
    assert out.attrs["n_encoder_glitches"] == 2


def test_drive_does_not_bridge_across_reverse_pre_slew() -> None:
    """Same-sign runs separated by an opposing pre-slew must not be bridged."""
    # 3 leftover downward samples (-0.5 deg/s el => +0.5 deg/s za),
    # 15 s upward pre-slew (+1.0 deg/s el => -1.0 deg/s za, +15 deg),
    # 31 s downward tip (-0.6 deg/s el => +0.6 deg/s za, -18.6 deg).
    down_leftover = 40.0 + 0.5 * np.arange(4, dtype=np.float64)  # indices 0..3
    up_preslew = down_leftover[-1] - 1.0 * np.arange(
        1, 16, dtype=np.float64
    )  # indices 4..18
    down_tip = up_preslew[-1] + 0.6 * np.arange(
        1, 32, dtype=np.float64
    )  # indices 19..49
    za = np.concatenate([down_leftover, up_preslew, down_tip])

    mask0 = _drive(za, settle_s=0.0)
    assert mask0[:19].all()
    assert not mask0[19:].any()

    mask3 = _drive(za, settle_s=3.0)
    assert mask3[:22].all()
    assert not mask3[22:].any()


def test_drive_does_not_bridge_across_trailing_reverse_slew() -> None:
    """A trailing reverse return slew followed by same-sign settle is flagged as post-drive."""
    lead = np.full(5, 30.0, dtype=np.float64)  # indices 0..4
    tip = lead[-1] + 0.6 * np.arange(
        1, 31, dtype=np.float64
    )  # indices 5..34 (-18 deg el)
    ret_slew = tip[-1] - 1.0 * np.arange(
        1, 11, dtype=np.float64
    )  # indices 35..44 (+10 deg el)
    tail = ret_slew[-1] + 0.5 * np.arange(
        1, 5, dtype=np.float64
    )  # indices 45..48 (-2 deg el)
    za = np.concatenate([lead, tip, ret_slew, tail])

    mask = _drive(za, settle_s=3.0)
    assert mask[:8].all()
    assert not mask[8:35].any()
    assert mask[35:].all()


def test_drive_bridges_brief_stationary_pause_without_reverse_slew() -> None:
    """Same-sign runs separated only by a brief stationary pause remain one tip span."""
    lead = np.full(5, 66.0, dtype=np.float64)  # 0..4
    part1 = lead[-1] - 0.4 * np.arange(1, 16, dtype=np.float64)  # 5..19
    pause = np.full(2, part1[-1], dtype=np.float64)  # 20..21
    part2 = pause[-1] - 0.4 * np.arange(1, 16, dtype=np.float64)  # 22..36
    za = np.concatenate([lead, part1, pause, part2])

    mask = _drive(za, settle_s=3.0)
    assert mask[:8].all()
    assert not mask[8:].any()


def test_drive_bridges_a_short_servo_reversal() -> None:
    """A sub-degree reversal inside the tip does not split the drive."""
    lead = np.full(5, 30.0)
    part1 = lead[-1] + 0.6 * np.arange(1, 31, dtype=np.float64)
    wobble = part1[-1] - 0.25 * np.arange(1, 4, dtype=np.float64)
    part2 = wobble[-1] + 0.6 * np.arange(1, 31, dtype=np.float64)
    mask = _drive(np.concatenate([lead, part1, wobble, part2]), settle_s=3.0)
    assert mask[:8].all()
    assert not mask[8:].any()


def test_drive_ignores_a_short_pre_slew_before_a_slow_tip() -> None:
    """A tip below the rate threshold is not replaced by a short pre-slew."""
    lead = np.full(2, 40.0)
    pre = lead[-1] - 0.4 * np.arange(1, 4, dtype=np.float64)
    tip = pre[-1] + 0.15 * np.arange(1, 91, dtype=np.float64)
    assert not _drive(np.concatenate([lead, pre, tip])).any()
