"""Tests for SDMReader.

Fast tests exercise supports() and helper logic without loading the SDM.
Slow tests require data/tip_test.sdm and data/tip_test.ms, and include a
field-by-field parity check between the two readers on the shared observation
(design.md §3 — the SDM↔MS parity contract).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


from tests.conftest import MS_PATH, SDM_PATH


# ---------------------------------------------------------------------------
# Fast tests — no SDM required
# ---------------------------------------------------------------------------


def test_read_spectral_window_returns_spw_centre() -> None:
    from types import SimpleNamespace

    from tipopac.readers.sdm import _read_spectral_window

    rows = [
        SimpleNamespace(
            spectralWindowId=f"SpectralWindow_{i}",
            name=name,
            refFreq=start,
            chanFreqStart=start,
            chanFreqStep=2e6,
            numChan=64,
            totBandwidth=128e6,
            netSideband=sb,
        )
        for i, (name, start, sb) in enumerate(
            [("EVLA_K#A0C0#0", 20.988e9, "USB"), ("EVLA_X#B0D0#1", 7.988e9, "LSB")]
        )
    ]
    freq, bw, _, _ = _read_spectral_window({"SpectralWindow": rows})
    np.testing.assert_allclose(freq, [21.051e9, 8.051e9])
    np.testing.assert_allclose(bw, [128e6, 128e6])


def test_supports_rejects_plain_directory(tmp_path: Path) -> None:
    from tipopac.readers.sdm import SDMReader

    assert not SDMReader.supports(tmp_path)


def test_supports_rejects_ms_layout(tmp_path: Path) -> None:
    from tipopac.readers.sdm import SDMReader

    (tmp_path / "table.dat").touch()
    (tmp_path / "SYSPOWER").mkdir()
    assert not SDMReader.supports(tmp_path)


def test_supports_accepts_sdm_layout(tmp_path: Path) -> None:
    from tipopac.readers.sdm import SDMReader

    (tmp_path / "ASDM.xml").touch()
    assert SDMReader.supports(tmp_path)


def test_constructor_stores_selection_unchanged(tmp_path: Path) -> None:
    """`scans` / `bands` are stored raw and validated only at read()."""
    from tipopac.readers.sdm import SDMReader

    r = SDMReader.from_path(tmp_path, scans=[12], bands=["Ka", "Q"])
    assert r._scans_requested == [12]
    assert r._bands_requested == ["Ka", "Q"]
    r2 = SDMReader.from_path(tmp_path)
    assert r2._scans_requested is None
    assert r2._bands_requested is None


def test_apply_selection_mirrors_ms() -> None:
    """SDM `_apply_selection` agrees with the MS reader's helper."""
    from tipopac.readers.ms import _apply_selection as ms_apply
    from tipopac.readers.sdm import _apply_selection as sdm_apply

    spw_bands = np.array(["L", "Ku", "K", "Ka"])
    scan_ids = [1, 2]
    scan_spws = {1: [0, 1, 2], 2: [3]}
    scan_t_start = {1: 0.0, 2: 100.0}
    scan_t_end = {1: 90.0, 2: 190.0}

    ms_out = ms_apply(
        scan_ids,
        dict(scan_spws),
        dict(scan_t_start),
        dict(scan_t_end),
        spw_bands,
        None,
        None,
    )
    sdm_out = sdm_apply(
        scan_ids,
        dict(scan_spws),
        dict(scan_t_start),
        dict(scan_t_end),
        spw_bands,
        None,
        None,
    )
    assert ms_out == sdm_out


def test_fast_or_sdmpy_falls_back_on_unreadable_payload(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A payload the fast reader cannot walk degrades to sdmpy, loudly."""
    import logging

    from tipopac.readers import _fastbin
    from tipopac.readers.sdm import _fast_or_sdmpy

    class _Table:
        name = "SysPower"
        data = np.array([1, 2, 3])

    def _fast(table: object) -> np.ndarray:
        raise _fastbin.FastBinLayoutError("row 7 does not decode")

    with caplog.at_level(logging.WARNING, logger="tipopac.readers.sdm"):
        out = _fast_or_sdmpy(_Table(), _fast)

    np.testing.assert_array_equal(out, np.array([1, 2, 3]))
    assert "fast binary reader disabled" in caplog.text


def test_read_weather_handles_optional_fields_missing_and_exists_false() -> None:
    """Optional WeatherRow fields become NaN when absent, invalid, or *Exists=False."""
    from types import SimpleNamespace

    from tipopac.readers.sdm import _read_weather

    rows = [
        # Non-WX station row must be ignored.
        SimpleNamespace(
            stationId="Station_1",
            timeInterval="5000000000 0",
            temperature=300.0,
            pressure=80000.0,
            relHumidity=50.0,
        ),
        # Unsorted timestamps: second row chronologically, using *Exists flags.
        SimpleNamespace(
            stationId="Station_0",
            timeInterval="20000000000 2000000000",
            temperatureExists=False,
            temperature=999.0,  # stale value ignored when *Exists is False
            pressureExists=True,
            pressure=78500.0,
            relHumidityExists=False,
            relHumidity=99.0,
        ),
        # First row chronologically, complete.
        SimpleNamespace(
            stationId="Station_0",
            timeInterval="10000000000 2000000000",
            temperature="280.5",
            pressure="78000.0",
            relHumidity="40.0",
        ),
        # Third row: missing attribute (AttributeError), None (TypeError), empty (ValueError).
        SimpleNamespace(
            stationId="Station_0",
            timeInterval="30000000000 2000000000",
            temperature=None,
            relHumidity="",
        ),
    ]

    t, temp, pres, rh = _read_weather({"Weather": rows})
    np.testing.assert_allclose(t, [11.0, 21.0, 31.0])
    np.testing.assert_allclose(temp[[0]], [280.5])
    assert np.isnan(temp[1]) and np.isnan(temp[2])
    np.testing.assert_allclose(pres[[0, 1]], [78000.0, 78500.0])
    assert np.isnan(pres[2])
    np.testing.assert_allclose(rh[[0]], [0.40])
    assert np.isnan(rh[1]) and np.isnan(rh[2])


def _make_sp_data(
    times_ns: list[int],
    diffs: list[float],
    *,
    ant_id: str = "Antenna_0",
    spw_id: str = "SpectralWindow_0",
) -> np.ndarray:
    dtype = np.dtype(
        [
            ("antennaId", "U16"),
            ("spectralWindowId", "U24"),
            ("timeMid", np.int64),
            ("interval", np.int64),
            ("switchedPowerDifference", np.float32, (2,)),
            ("switchedPowerSum", np.float32, (2,)),
        ]
    )
    arr = np.empty(len(times_ns), dtype=dtype)
    for k, (t_ns, d) in enumerate(zip(times_ns, diffs, strict=True)):
        arr["antennaId"][k] = ant_id
        arr["spectralWindowId"][k] = spw_id
        arr["timeMid"][k] = t_ns
        arr["interval"][k] = 1_000_000_000
        arr["switchedPowerDifference"][k] = (d, d)
        arr["switchedPowerSum"][k] = (10.0, 10.0)
    return arr


def test_build_dataset_weather_interp_skips_nans() -> None:
    """Interior and boundary NaNs in SDM weather arrays do not poison interpolation."""
    from tipopac.readers.sdm import _build_dataset

    times_ns = [10_000_000_000, 15_000_000_000, 20_000_000_000, 25_000_000_000]
    sp_data = _make_sp_data(times_ns, [1.0, 1.0, 1.0, 1.0])
    ds = _build_dataset(
        path=Path("synth.sdm"),
        ant_names=["ea01"],
        ant_positions=np.array([[1.0, 2.0, 3.0]], dtype=np.float64),
        dish_diameter=np.array([25.0], dtype=np.float64),
        spw_freq=np.array([33.0e9], dtype=np.float64),
        spw_bw=np.array([128.0e6], dtype=np.float64),
        spw_bands=np.array(["Ka"], dtype="U4"),
        tip_spws=[0],
        spw_to_idx={0: 0},
        spw_id_to_idx={"SpectralWindow_0": 0},
        scan_ids=[1],
        scan_spws={1: [0]},
        scan_bounds_ns={1: (times_ns[0], times_ns[-1])},
        tcal_ref=np.full((1, 1, 2), 10.0, dtype=np.float32),
        point_t=[np.array([10.0, 15.0, 20.0, 25.0])],
        point_za=[np.array([20.0, 30.0, 40.0, 50.0])],
        point_az=[np.array([180.0, 180.0, 180.0, 180.0])],
        wx_t=np.array([5.0, 10.0, 15.0, 20.0, 25.0]),
        wx_T=np.array([np.nan, 280.0, np.nan, 290.0, np.nan]),
        wx_P=np.array([np.nan, 78000.0, 78500.0, np.nan, 79500.0]),
        wx_RH=np.array([np.nan, np.nan, np.nan, np.nan, np.nan]),
        sp_data=sp_data,
        ant_id_to_idx={"Antenna_0": 0},
        scans_requested=None,
    )
    np.testing.assert_allclose(ds["weather_T"].values[0], [280.0, 285.0, 290.0, 290.0])
    np.testing.assert_allclose(
        ds["weather_P"].values[0], [78000.0, 78500.0, 79000.0, 79500.0]
    )
    assert np.isnan(ds["weather_RH"].values[0]).all()


def test_scan_bounds_exact_nanosecond_precision() -> None:
    """Scan bounds stay exact Python ints at ~5.18e18 ns epochs (no float64 drift)."""
    from types import SimpleNamespace

    from tipopac.readers.sdm import _build_dataset, _read_scan_meta

    base = 5_180_000_000_000_000_000
    # Scan 1: float64 round-trip shifts t0 UP and t1 DOWN, which would drop
    # boundary samples at t0 and t1 if bounds went through float64 seconds.
    s1_t0 = base + 600
    s1_t1 = base + 10_000_000_000 + 400
    assert int((s1_t0 / 1e9) * 1e9) > s1_t0
    assert int((s1_t1 / 1e9) * 1e9) < s1_t1

    # Scan 2: float64 round-trip shifts t0 DOWN and t1 UP, which would leak
    # out-of-scan samples 100 ns outside the scan bounds.
    s2_t0 = base + 20_000_000_000 + 400
    s2_t1 = base + 30_000_000_000 + 600
    assert int((s2_t0 / 1e9) * 1e9) < s2_t0
    assert int((s2_t1 / 1e9) * 1e9) > s2_t1

    s1_mid = (s1_t0 + s1_t1) // 2
    s2_mid = (s2_t0 + s2_t1) // 2

    sp_data = _make_sp_data(
        times_ns=[
            s1_t0 - 1,  # outside scan 1
            s1_t0,  # exact start of scan 1
            s1_mid,  # interior of scan 1
            s1_t1,  # exact end of scan 1
            s1_t1 + 1,  # outside scan 1
            s2_t0 - 100,  # outside scan 2 (inside float64-rounded window!)
            s2_t0,  # exact start of scan 2
            s2_mid,  # interior of scan 2
            s2_t1,  # exact end of scan 2
            s2_t1 + 100,  # outside scan 2 (inside float64-rounded window!)
        ],
        diffs=[99.0, 1.0, 2.0, 3.0, 99.0, 88.0, 4.0, 5.0, 6.0, 88.0],
    )
    sdm = {
        "Scan": [
            SimpleNamespace(
                scanNumber="1",
                scanIntent="DO_SKYDIP",
                startTime=str(s1_t0),
                endTime=str(s1_t1),
            ),
            SimpleNamespace(
                scanNumber="2",
                scanIntent="DO_SKYDIP",
                startTime=str(s2_t0),
                endTime=str(s2_t1),
            ),
        ]
    }
    spw_id_to_idx = {"SpectralWindow_0": 0}
    scan_ids, scan_spws, _, _, scan_bounds_ns = _read_scan_meta(
        sdm, sp_data, spw_id_to_idx
    )
    assert scan_ids == [1, 2]
    assert scan_bounds_ns == {1: (s1_t0, s1_t1), 2: (s2_t0, s2_t1)}

    pt_t = (
        np.array([s1_t0, s1_mid, s1_t1, s2_t0, s2_mid, s2_t1], dtype=np.float64) / 1e9
    )
    ds = _build_dataset(
        path=Path("synth.sdm"),
        ant_names=["ea01"],
        ant_positions=np.array([[1.0, 2.0, 3.0]], dtype=np.float64),
        dish_diameter=np.array([25.0], dtype=np.float64),
        spw_freq=np.array([33.0e9], dtype=np.float64),
        spw_bw=np.array([128.0e6], dtype=np.float64),
        spw_bands=np.array(["Ka"], dtype="U4"),
        tip_spws=[0],
        spw_to_idx={0: 0},
        spw_id_to_idx=spw_id_to_idx,
        scan_ids=scan_ids,
        scan_spws=scan_spws,
        scan_bounds_ns=scan_bounds_ns,
        tcal_ref=np.full((1, 1, 2), 10.0, dtype=np.float32),
        point_t=[pt_t],
        point_za=[np.array([20.0, 35.0, 50.0, 20.0, 35.0, 50.0])],
        point_az=[np.full(6, 180.0)],
        wx_t=np.array([pt_t[0], pt_t[-1]]),
        wx_T=np.array([285.0, 285.0]),
        wx_P=np.array([78500.0, 78500.0]),
        wx_RH=np.array([0.4, 0.4]),
        sp_data=sp_data,
        ant_id_to_idx={"Antenna_0": 0},
        scans_requested=None,
    )
    assert ds.sizes["time"] == 3
    np.testing.assert_array_equal(
        ds["switched_diff"].values[0, 0, 0, 0], np.float32([1.0, 2.0, 3.0])
    )
    np.testing.assert_array_equal(
        ds["switched_diff"].values[1, 0, 0, 0], np.float32([4.0, 5.0, 6.0])
    )


# ---------------------------------------------------------------------------
# Slow tests — require data/tip_test.sdm (and data/tip_test.ms for parity).
# ds_sdm / ds_ms come from tests/conftest.py.
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_sdm_reader_schema_validates(ds_sdm) -> None:
    """SDMReader.read() on the real SDM must pass schema.validate()."""
    from tipopac import schema

    schema.validate(ds_sdm)


@pytest.mark.slow
def test_sdm_reader_source_format_attr(ds_sdm) -> None:
    assert ds_sdm.attrs["source_format"] == "sdm"


@pytest.mark.slow
def test_sdm_reader_flag_pad_invariant(ds_sdm) -> None:
    """flag must be True at every NaN-padded position."""
    nan_mask = np.isnan(ds_sdm["time_utc"].values)  # (scan, time)
    for i_scan in range(nan_mask.shape[0]):
        pad_start = int(np.argmax(nan_mask[i_scan]))
        if not nan_mask[i_scan, pad_start]:
            continue
        flag_at_pad = ds_sdm["flag"].values[i_scan, :, :, :, pad_start:]
        assert flag_at_pad.all(), (
            f"scan index {i_scan}: flag not True at NaN-pad positions"
        )


@pytest.mark.slow
def test_sdm_reader_no_data_in_flagged_cells(ds_sdm) -> None:
    """switched_diff must be NaN wherever flag is True."""
    diff = ds_sdm["switched_diff"].values
    fl = ds_sdm["flag"].values != 0
    assert np.all(np.isnan(diff[fl])), "flagged cells contain non-NaN switched_diff"


@pytest.mark.slow
def test_sdm_ms_parity_coords(ds_ms, ds_sdm) -> None:
    """SDMReader and MSReader must produce identical coordinate values."""

    # antenna names and scan ids must be identical
    np.testing.assert_array_equal(
        ds_ms.coords["antenna"].values,
        ds_sdm.coords["antenna"].values,
        err_msg="antenna coord mismatch between MS and SDM readers",
    )
    np.testing.assert_array_equal(
        ds_ms.coords["scan"].values,
        ds_sdm.coords["scan"].values,
        err_msg="scan coord mismatch",
    )
    np.testing.assert_array_equal(
        ds_ms.coords["spw"].values,
        ds_sdm.coords["spw"].values,
        err_msg="spw coord mismatch",
    )
    np.testing.assert_array_equal(
        ds_ms.coords["polarization"].values,
        ds_sdm.coords["polarization"].values,
        err_msg="polarization coord mismatch",
    )

    # frequencies and bandwidths must match
    np.testing.assert_allclose(
        ds_ms.coords["frequency"].values,
        ds_sdm.coords["frequency"].values,
        rtol=1e-6,
        err_msg="frequency coord mismatch",
    )
    np.testing.assert_allclose(
        ds_ms.coords["bandwidth"].values,
        ds_sdm.coords["bandwidth"].values,
        rtol=1e-6,
        err_msg="bandwidth coord mismatch",
    )

    # antenna positions must match (ITRF metres)
    np.testing.assert_allclose(
        ds_ms.coords["antenna_position"].values,
        ds_sdm.coords["antenna_position"].values,
        atol=1.0,  # sub-metre agreement expected from same station list
        err_msg="antenna_position mismatch",
    )
    np.testing.assert_array_equal(
        ds_ms.coords["dish_diameter"].values,
        ds_sdm.coords["dish_diameter"].values,
        err_msg="dish_diameter mismatch",
    )


def _common_time_indices(
    utc_ms: np.ndarray, utc_sdm: np.ndarray, tol: float = 0.01
) -> tuple[np.ndarray, np.ndarray]:
    """For two 1-D time arrays, return index pairs that match within `tol` seconds.

    The MS reader uses msmd integration-center times as scan boundaries, giving
    slightly fewer SysPower samples than the SDM reader which uses Scan.startTime/
    endTime.  Aligning on actual timestamps lets parity tests work despite the
    different n_time.
    """
    idx_ms: list[int] = []
    idx_sdm: list[int] = []
    for j_ms, t in enumerate(utc_ms):
        if not np.isfinite(t):
            continue
        j_sdm = int(np.searchsorted(utc_sdm, t))
        for cand in (j_sdm - 1, j_sdm, j_sdm + 1):
            if 0 <= cand < len(utc_sdm) and np.isfinite(utc_sdm[cand]):
                if abs(utc_sdm[cand] - t) <= tol:
                    idx_ms.append(j_ms)
                    idx_sdm.append(cand)
                    break
    return np.array(idx_ms, dtype=np.intp), np.array(idx_sdm, dtype=np.intp)


@pytest.mark.slow
def test_sdm_ms_parity_syspower(ds_ms, ds_sdm) -> None:
    """switched_diff and switched_sum must agree between readers to within 1e-4.

    The SDM reader may have slightly more samples than the MS reader (the MS
    reader bounds SYSPOWER on msmd integration-center times; the SDM reader uses
    the full Scan.startTime/endTime).  We compare only at matched timestamps.
    """
    n_scan = ds_ms.sizes["scan"]
    utc_ms = ds_ms["time_utc"].values  # (scan, time)
    utc_sdm = ds_sdm["time_utc"].values

    for var in ("switched_diff", "switched_sum"):
        ms_arr = ds_ms[var].values  # (scan, ant, spw, pol, time)
        sdm_arr = ds_sdm[var].values
        fl_ms = ds_ms["flag"].values != 0
        fl_sdm = ds_sdm["flag"].values != 0

        for i in range(n_scan):
            jj_ms, jj_sdm = _common_time_indices(utc_ms[i], utc_sdm[i])
            if len(jj_ms) == 0:
                continue
            ms_v = ms_arr[i, :, :, :, jj_ms]  # (ant, spw, pol, n_common)
            sdm_v = sdm_arr[i, :, :, :, jj_sdm]
            fl_v = fl_ms[i, :, :, :, jj_ms] | fl_sdm[i, :, :, :, jj_sdm]
            valid = ~fl_v
            if valid.sum() == 0:
                continue
            np.testing.assert_allclose(
                ms_v[valid],
                sdm_v[valid],
                rtol=1e-4,
                atol=1e-6,
                err_msg=f"{var} values diverge at scan index {i}",
            )


@pytest.mark.slow
def test_sdm_ms_parity_exposure_time(ds_ms, ds_sdm) -> None:
    """exposure_time must agree between readers at matched timestamps.

    Both readers take the per-slot median of the SYSPOWER interval column, so
    the values agree to well inside a microsecond.
    """
    utc_ms = ds_ms["time_utc"].values
    utc_sdm = ds_sdm["time_utc"].values
    ms_exp = ds_ms["exposure_time"].values
    sdm_exp = ds_sdm["exposure_time"].values

    for i in range(ds_ms.sizes["scan"]):
        jj_ms, jj_sdm = _common_time_indices(utc_ms[i], utc_sdm[i])
        if len(jj_ms) == 0:
            continue
        np.testing.assert_allclose(
            ms_exp[i, jj_ms],
            sdm_exp[i, jj_sdm],
            rtol=0,
            atol=1e-7,
            err_msg=f"exposure_time diverges at scan index {i}",
        )


@pytest.mark.slow
def test_sdm_ms_parity_tcal_ref(ds_ms, ds_sdm) -> None:
    """tcal_ref must agree between MS and SDM readers to within 1%."""
    ms_tcal = ds_ms["tcal_ref"].values
    sdm_tcal = ds_sdm["tcal_ref"].values

    valid = np.isfinite(ms_tcal) & np.isfinite(sdm_tcal)
    np.testing.assert_allclose(
        ms_tcal[valid],
        sdm_tcal[valid],
        rtol=0.01,
        err_msg="tcal_ref diverges between MS and SDM readers",
    )


@pytest.mark.slow
def test_sdm_ms_parity_zenith_angle(ds_ms, ds_sdm) -> None:
    """zenith_angle must agree between MS and SDM readers to within 0.1 deg."""
    n_scan = ds_ms.sizes["scan"]
    utc_ms = ds_ms["time_utc"].values
    utc_sdm = ds_sdm["time_utc"].values
    ms_za = ds_ms["zenith_angle"].values  # (scan, ant, time)
    sdm_za = ds_sdm["zenith_angle"].values

    for i in range(n_scan):
        jj_ms, jj_sdm = _common_time_indices(utc_ms[i], utc_sdm[i])
        if len(jj_ms) == 0:
            continue
        ms_v = ms_za[i, :, jj_ms]
        sdm_v = sdm_za[i, :, jj_sdm]
        valid = np.isfinite(ms_v) & np.isfinite(sdm_v)
        if valid.sum() == 0:
            continue
        np.testing.assert_allclose(
            ms_v[valid],
            sdm_v[valid],
            atol=0.1,
            err_msg=f"zenith_angle diverges at scan index {i}",
        )


@pytest.mark.slow
def test_sdm_ms_parity_azimuth(ds_ms, ds_sdm) -> None:
    """azimuth must agree between MS and SDM readers to within 0.1 deg, mod 360."""
    utc_ms = ds_ms["time_utc"].values
    utc_sdm = ds_sdm["time_utc"].values
    ms_az = ds_ms["azimuth"].values
    sdm_az = ds_sdm["azimuth"].values

    n_checked = 0
    for i in range(ds_ms.sizes["scan"]):
        jj_ms, jj_sdm = _common_time_indices(utc_ms[i], utc_sdm[i])
        if len(jj_ms) == 0:
            continue
        ms_v = ms_az[i, :, jj_ms].astype(np.float64)
        sdm_v = sdm_az[i, :, jj_sdm].astype(np.float64)
        valid = np.isfinite(ms_v) & np.isfinite(sdm_v)
        delta = np.rad2deg(np.angle(np.exp(1j * np.deg2rad(ms_v - sdm_v))))
        assert np.all(np.abs(delta[valid]) < 0.1), f"azimuth diverges at scan index {i}"
        n_checked += int(valid.sum())
    assert n_checked > 0


@pytest.mark.slow
def test_sdm_ms_parity_encoder_glitches(ds_ms, ds_sdm) -> None:
    """Both readers repair the same two ~1.4 deg encoder bit flips in tip_test."""
    assert ds_ms.attrs["n_encoder_glitches"] == 2
    assert ds_sdm.attrs["n_encoder_glitches"] == 2


@pytest.mark.slow
def test_sdm_ms_parity_weather(ds_ms, ds_sdm) -> None:
    """weather_T, weather_P, weather_RH must agree between readers."""
    n_scan = ds_ms.sizes["scan"]
    utc_ms = ds_ms["time_utc"].values
    utc_sdm = ds_sdm["time_utc"].values

    for var, atol in [("weather_T", 1.0), ("weather_P", 200.0), ("weather_RH", 0.02)]:
        ms_arr = ds_ms[var].values  # (scan, time)
        sdm_arr = ds_sdm[var].values
        for i in range(n_scan):
            jj_ms, jj_sdm = _common_time_indices(utc_ms[i], utc_sdm[i])
            if len(jj_ms) == 0:
                continue
            ms_v = ms_arr[i, jj_ms]
            sdm_v = sdm_arr[i, jj_sdm]
            valid = np.isfinite(ms_v) & np.isfinite(sdm_v)
            if valid.sum() == 0:
                continue
            np.testing.assert_allclose(
                ms_v[valid],
                sdm_v[valid],
                atol=atol,
                err_msg=f"{var} diverges at scan index {i}",
            )


@pytest.mark.slow
@pytest.mark.needs_ms
@pytest.mark.needs_sdm
def test_sdm_ms_parity_online_flag_commands() -> None:
    """Flag.xml and FLAG_CMD must yield the same (antenna, t_start, t_end) set.

    MS COMMAND strings are formatted to milliseconds while the SDM stores
    nanoseconds, so times are matched to 1 ms — far below the ~1 s sample
    cadence.
    """
    from tipopac._casa import import_casatools

    _table = import_casatools().table

    import sdmpy

    from tipopac.flags import _REASON_EXCLUDE, _parse_antenna_ids, _parse_command

    tb = _table()
    try:
        tb.open(str(MS_PATH / "FLAG_CMD"))
        exclude = " and ".join(f"REASON!='{r}'" for r in sorted(_REASON_EXCLUDE))
        sub = tb.query(exclude)
        commands = list(sub.getcol("COMMAND")) if sub.nrows() > 0 else []
        sub.close()
    finally:
        tb.close()
    ms_cmds = [c for c in (_parse_command(str(x)) for x in commands) if c is not None]

    sdm = sdmpy.SDM(str(SDM_PATH), use_xsd=False)
    ant_names = {str(a.antennaId): str(a.name) for a in sdm["Antenna"]}
    sdm_cmds = [
        (ant_names[aid], int(str(r.startTime)) / 1e9, int(str(r.endTime)) / 1e9)
        for r in sdm["Flag"]
        if str(r.reason) not in _REASON_EXCLUDE
        for aid in _parse_antenna_ids(str(r.antennaId))
    ]

    assert len(ms_cmds) == len(sdm_cmds), (
        f"command count differs: MS {len(ms_cmds)} vs SDM {len(sdm_cmds)}"
    )

    def key(c):
        return (c[0], round(c[1], 3), round(c[2], 3))

    ms_keys = sorted(map(key, ms_cmds))
    sdm_keys = sorted(map(key, sdm_cmds))
    for m, s in zip(ms_keys, sdm_keys):
        assert m[0] == s[0], f"antenna differs: {m[0]} vs {s[0]}"
        assert abs(m[1] - s[1]) <= 1e-3, f"t_start differs for {m[0]}"
        assert abs(m[2] - s[2]) <= 1e-3, f"t_end differs for {m[0]}"


@pytest.mark.slow
def test_sdm_online_flags_change_flag_array(ds_sdm) -> None:
    """Applying online flags to the SDM dataset flags a plausible cell count.

    The two readers retain different sample counts (a separate, pre-existing
    divergence), so the delta is checked for order of magnitude against the
    MS's measured 17856 rather than pinned exactly.
    """
    from tipopac import flags

    before = int((ds_sdm["flag"].values != 0).sum())
    flags.apply(ds_sdm, online=True, file=None, drive=False)
    delta = int((ds_sdm["flag"].values != 0).sum()) - before

    assert delta > 0, "online flags set no cells"
    assert 0.5 < delta / 17856 < 2.0, f"delta {delta} far from the MS's 17856"


@pytest.mark.slow
def test_sdm_ms_parity_shadow_mask(ds_ms, ds_sdm) -> None:
    """No shadowing on tip_test's A pads; on D pads both readers agree sample by sample."""
    import json

    from tipopac.shadow import flag_mask

    assert not flag_mask(ds_ms).values.any()
    assert not flag_mask(ds_sdm).values.any()

    fx = json.loads(
        (Path(__file__).parents[1] / "data" / "shadow_casa_dconfig.json").read_text()
    )
    d_pads = dict(zip(fx["antenna"], fx["antenna_position"], strict=True))
    masks = []
    for ds in (ds_ms, ds_sdm):
        pos = np.array([d_pads[str(a)] for a in ds["antenna"].values])
        moved = ds.assign_coords(antenna_position=(("antenna", "xyz"), pos))
        masks.append(flag_mask(moved).values)

    utc_ms, utc_sdm = ds_ms["time_utc"].values, ds_sdm["time_utc"].values
    n_shadowed = 0
    for i in range(ds_ms.sizes["scan"]):
        jj_ms, jj_sdm = _common_time_indices(utc_ms[i], utc_sdm[i])
        np.testing.assert_array_equal(masks[0][i][:, jj_ms], masks[1][i][:, jj_sdm])
        n_shadowed += int(masks[0][i][:, jj_ms].sum())
    assert n_shadowed > 0


@pytest.mark.slow
def test_sdm_ms_parity_drive_mask(ds_ms, ds_sdm) -> None:
    """The MS drops only pre-onset samples, so both drive masks agree on matched times."""
    from tipopac.defaults import DEFAULT_DRIVE_SETTLE_S
    from tipopac.pointing import drive_mask

    m_ms = drive_mask(ds_ms, DEFAULT_DRIVE_SETTLE_S).values
    m_sdm = drive_mask(ds_sdm, DEFAULT_DRIVE_SETTLE_S).values
    utc_ms, utc_sdm = ds_ms["time_utc"].values, ds_sdm["time_utc"].values
    n_flagged = 0
    for i in range(ds_ms.sizes["scan"]):
        jj_ms, jj_sdm = _common_time_indices(utc_ms[i], utc_sdm[i])
        np.testing.assert_array_equal(m_ms[i][:, jj_ms], m_sdm[i][:, jj_sdm])
        n_flagged += int(m_ms[i][:, jj_ms].sum())
    assert n_flagged > 0
