"""Unit tests for shared reader helpers in tipopac.readers.base."""

import logging

import numpy as np
import pytest

from tipopac import schema
from tipopac.readers.base import (
    _apply_selection,
    _drop_empty_scans,
    _fill_missing_tcal,
    _flag_missing_pointing,
    _interp_finite,
    _nearest_idx,
    _sample_pointing,
    _warn_missing_weather,
)


def _axis(n: int) -> np.ndarray:
    return np.arange(n, dtype=np.float64)


def test_drop_empty_scans_passthrough() -> None:
    scan_ids = [3, 5]
    scan_times = [_axis(4), _axis(2)]
    out_ids, out_times = _drop_empty_scans(scan_ids, scan_times, None)
    assert out_ids is scan_ids
    assert out_times is scan_times


def test_drop_empty_scans_drops_and_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="tipopac.readers.base"):
        out_ids, out_times = _drop_empty_scans(
            [3, 5, 7], [_axis(4), _axis(0), _axis(2)], None
        )
    assert out_ids == [3, 7]
    assert [len(t) for t in out_times] == [4, 2]
    assert any("scan 5" in rec.getMessage() for rec in caplog.records)


def test_drop_empty_scans_raises_when_explicitly_requested() -> None:
    with pytest.raises(ValueError, match=r"scan\(s\) \[5\]"):
        _drop_empty_scans([3, 5], [_axis(4), _axis(0)], [3, 5])


def test_drop_empty_scans_raises_when_all_empty() -> None:
    with pytest.raises(ValueError, match="no scan has any SYSPOWER samples"):
        _drop_empty_scans([3, 5], [_axis(0), _axis(0)], None)


# ---------------------------------------------------------------------------
# _apply_selection — spw ids 0/1/2 are K, L, Ku; scan 1 has K+L, scan 2 only L
# ---------------------------------------------------------------------------

_SPW_BANDS = np.array(["K", "L", "Ku"], dtype="U4")


def _selection_args(
    scans_requested: list[int] | None = None,
    bands_requested: list[str] | None = None,
) -> tuple:
    return (
        [1, 2],
        {1: [0, 1], 2: [1]},
        {1: 100.0, 2: 200.0},
        {1: 150.0, 2: 250.0},
        _SPW_BANDS,
        scans_requested,
        bands_requested,
    )


def test_apply_selection_keeps_only_the_requested_band() -> None:
    scan_ids, scan_spws, t_start, t_end, tip_spws = _apply_selection(
        *_selection_args(bands_requested=["K"])
    )
    assert scan_ids == [1]
    assert scan_spws == {1: [0]}
    assert t_start == {1: 100.0} and t_end == {1: 150.0}
    assert tip_spws == [0]


def test_apply_selection_default_bands_drop_a_low_band_only_scan() -> None:
    """Scan 2 is L-only, so the default high-frequency selection drops it."""
    scan_ids, scan_spws, _, _, tip_spws = _apply_selection(*_selection_args())
    assert scan_ids == [1]
    assert scan_spws == {1: [0]}
    assert tip_spws == [0]


def test_apply_selection_raises_when_no_spw_matches_the_bands() -> None:
    with pytest.raises(ValueError, match=r"no SPWs match bands=\['Q'\]"):
        _apply_selection(*_selection_args(bands_requested=["Q"]))


def test_apply_selection_raises_when_a_requested_scan_loses_every_spw() -> None:
    """An explicitly named scan dropped by the band filter is a contract violation."""
    with pytest.raises(ValueError, match=r"requested scan\(s\) \[2\] have no SPWs"):
        _apply_selection(
            *_selection_args(scans_requested=[1, 2], bands_requested=["K"])
        )


# ---------------------------------------------------------------------------
# _interp_finite
# ---------------------------------------------------------------------------


def test_interp_finite_skips_interior_nan() -> None:
    t_src = np.array([0.0, 5.0, 10.0])
    y_src = np.array([280.0, np.nan, 290.0])
    t_target = np.array([0.0, 2.5, 5.0, 7.5, 10.0])
    out = _interp_finite(t_target, t_src, y_src)
    assert out.dtype == np.float64
    np.testing.assert_allclose(out, [280.0, 282.5, 285.0, 287.5, 290.0])

    # Non-finite source timestamp is also excluded rather than poisoning interp.
    out_t_nan = _interp_finite(
        t_target, np.array([0.0, np.nan, 10.0]), np.array([280.0, 999.0, 290.0])
    )
    np.testing.assert_allclose(out_t_nan, [280.0, 282.5, 285.0, 287.5, 290.0])


def test_interp_finite_skips_boundary_nans() -> None:
    t_src = np.array([0.0, 10.0, 20.0, 30.0])
    y_src = np.array([np.nan, 100.0, 200.0, np.nan])
    t_target = np.array([-5.0, 0.0, 15.0, 30.0, 35.0])
    out = _interp_finite(t_target, t_src, y_src)
    np.testing.assert_allclose(out, [100.0, 100.0, 150.0, 200.0, 200.0])


def test_interp_finite_all_nan_or_empty_returns_all_nan() -> None:
    t_target = np.array([1.0, 2.0, 3.0])
    out_nan = _interp_finite(
        t_target, np.array([0.0, 10.0]), np.array([np.nan, np.nan])
    )
    assert out_nan.dtype == np.float64
    assert out_nan.shape == t_target.shape
    assert np.isnan(out_nan).all()

    out_empty = _interp_finite(t_target, np.array([]), np.array([]))
    assert out_empty.dtype == np.float64
    assert out_empty.shape == t_target.shape
    assert np.isnan(out_empty).all()


# ---------------------------------------------------------------------------
# _nearest_idx
# ---------------------------------------------------------------------------


def test_nearest_idx_picks_the_closest_sample() -> None:
    ref = np.array([0.0, 10.0, 20.0])
    query = np.array([-5.0, 4.0, 6.0, 14.0, 25.0])
    np.testing.assert_array_equal(_nearest_idx(ref, query), [0, 0, 1, 1, 2])


def test_nearest_idx_breaks_ties_to_the_right() -> None:
    ref = np.array([0.0, 10.0])
    np.testing.assert_array_equal(_nearest_idx(ref, np.array([5.0])), [1])


def test_nearest_idx_clamps_at_both_edges() -> None:
    ref = np.array([0.0, 10.0, 20.0])
    np.testing.assert_array_equal(
        _nearest_idx(ref, np.array([-1e6, 1e6])), [0, ref.size - 1]
    )


def test_fill_missing_tcal_stays_within_the_band(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # spws 0-1 are K, 2-4 are Ka; ea01 lacks the first Ka spw and all of K,
    # and ea00 lacks only the L pol of spw 1.
    bands = np.array(["K", "K", "Ka", "Ka", "Ka"])
    freqs = np.array([20.0, 21.0, 30.0, 31.0, 33.0])
    tcal = np.array(
        [
            [[1.0, 1.1], [2.0, np.nan], [3.0, 3.1], [4.0, 4.1], [5.0, 5.1]],
            [[np.nan] * 2, [np.nan] * 2, [np.nan] * 2, [4.0, 4.1], [5.0, 5.1]],
        ],
        dtype=np.float32,
    )
    with caplog.at_level(logging.WARNING, logger="tipopac.readers.base"):
        _fill_missing_tcal(tcal, ["ea00", "ea01"], [10, 11, 12, 13, 14], bands, freqs)
    np.testing.assert_array_equal(tcal[1, 2], tcal[1, 3])
    assert np.isnan(tcal[1, :2]).all()
    np.testing.assert_array_equal(tcal[0, 1], np.float32([2.0, 1.1]))
    np.testing.assert_array_equal(tcal[0, 2], np.float32([3.0, 3.1]))
    msgs = [rec.getMessage() for rec in caplog.records]
    assert sum("using spw 13" in m for m in msgs) == 1
    assert sum("no same-band spw" in m for m in msgs) == 2


def test_sample_pointing_blanks_samples_in_a_pointing_gap() -> None:
    point_t = np.array([0.0, 1.0, 2.0, 10.0, 11.0])
    point_za = point_t * 2.0
    ts = np.array([1.1, 2.9, 6.0, 9.2, 13.5])
    za, az = _sample_pointing(point_t, point_za, point_t, ts)
    np.testing.assert_array_equal(np.isnan(za), [False, False, True, False, True])
    np.testing.assert_array_equal(np.isnan(za), np.isnan(az))
    np.testing.assert_array_equal(za[[0, 1, 3]], np.float32([2.0, 4.0, 20.0]))


def test_flag_missing_pointing_ors_no_data_and_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    za = np.zeros((1, 2, 3), dtype=np.float32)
    za[0, 1, 1] = np.nan
    za[0, :, 2] = np.nan  # pad position
    time_utc = np.array([[0.0, 1.0, np.nan]])
    flag = np.zeros((1, 2, 1, 2, 3), dtype=np.uint8)
    flag[0, 1, 0, :, 1] = schema.FlagBit.ONLINE
    with caplog.at_level(logging.WARNING, logger="tipopac.readers.base"):
        _flag_missing_pointing(flag, za, za.copy(), time_utc, ["ea00", "ea01"])
    no_data = int(schema.FlagBit.NO_DATA)
    assert (flag[0, 0, 0, :, :2] == 0).all()
    assert (flag[0, 1, 0, :, 1] == no_data | int(schema.FlagBit.ONLINE)).all()
    assert (flag[..., 2] == no_data).all()
    msgs = [rec.getMessage() for rec in caplog.records]
    assert msgs == ["No POINTING near 1 samples of antenna ea01; flagged as no data"]


def test_warn_missing_weather_names_the_scans_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    weather_T = np.array([[280.0, np.nan], [np.nan, np.nan], [np.nan, np.nan]])
    with caplog.at_level(logging.WARNING, logger="tipopac.readers.base"):
        _warn_missing_weather(weather_T, [3, 5, 7])
    assert [r.getMessage()[:31] for r in caplog.records] == [
        "No station weather on scans 5, "
    ]
    assert "5, 7;" in caplog.text
