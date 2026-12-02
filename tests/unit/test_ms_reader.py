"""Tests for MSReader.

The slow test (marked `slow`) requires data/tip_test.ms and validates the full
schema contract against a real Measurement Set.  The fast tests exercise helper
logic without any CASA dependency.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.conftest import MS_PATH

pytestmark = pytest.mark.needs_ms


# ---------------------------------------------------------------------------
# Fast tests — no MS required
# ---------------------------------------------------------------------------


def test_read_spectral_window_returns_spw_centre(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from tipopac.readers import ms as ms_module

    chan = [20.988e9 + 2e6 * np.arange(64), 49.884e9 + 2e6 * np.arange(32)]
    cols = {
        "REF_FREQUENCY": np.array([c[0] for c in chan]),
        "TOTAL_BANDWIDTH": np.array([128e6, 64e6]),
        "NAME": ["EVLA_K#A0C0#0", "EVLA_Q#B0D0#1"],
    }

    class _Table:
        def open(self, path: str) -> None: ...

        def nrows(self) -> int:
            return len(chan)

        def getcol(self, name: str):
            return cols[name]

        def getcell(self, name: str, row: int) -> np.ndarray:
            assert name == "CHAN_FREQ"
            return chan[row]

        def close(self) -> None: ...

    monkeypatch.setattr(
        ms_module, "import_casatools", lambda: SimpleNamespace(table=_Table)
    )
    freq, _, _ = ms_module._read_spectral_window(Path("synth.ms"))
    np.testing.assert_allclose(freq, [21.051e9, 49.915e9])


def test_supports_rejects_plain_directory(tmp_path: Path) -> None:
    from tipopac.readers.ms import MSReader

    assert not MSReader.supports(tmp_path)


def test_supports_rejects_missing_syspower(tmp_path: Path) -> None:
    from tipopac.readers.ms import MSReader

    (tmp_path / "table.dat").touch()
    assert not MSReader.supports(tmp_path)


def test_supports_accepts_ms_layout(tmp_path: Path) -> None:
    from tipopac.readers.ms import MSReader

    (tmp_path / "table.dat").touch()
    (tmp_path / "SYSPOWER").mkdir()
    assert MSReader.supports(tmp_path)


def test_constructor_stores_selection_unchanged(tmp_path: Path) -> None:
    """`scans` / `bands` are stored raw and validated only at read()."""
    from tipopac.readers.ms import MSReader

    r = MSReader.from_path(tmp_path, scans=[12, 18], bands=["Ka", "Q"])
    assert r._scans_requested == [12, 18]
    assert r._bands_requested == ["Ka", "Q"]
    r2 = MSReader.from_path(tmp_path)
    assert r2._scans_requested is None
    assert r2._bands_requested is None


def test_apply_selection_band_filters_low_bands() -> None:
    """Default bands filter drops L/C/X SPWs and Ku/K/Ka/Q survive."""
    from tipopac.readers.ms import _apply_selection

    spw_bands = np.array(["L", "C", "Ku", "K", "Ka", "Q"])
    scan_ids = [1, 2]
    scan_spws = {1: [0, 1, 2, 3], 2: [4, 5]}
    scan_t_start = {1: 0.0, 2: 100.0}
    scan_t_end = {1: 90.0, 2: 190.0}

    out_scan_ids, out_spws, _, _, tip_spws = _apply_selection(
        scan_ids, scan_spws, scan_t_start, scan_t_end, spw_bands, None, None
    )
    assert out_scan_ids == [1, 2]
    assert tip_spws == [2, 3, 4, 5]  # Ku, K, Ka, Q kept
    assert out_spws[1] == [2, 3]
    assert out_spws[2] == [4, 5]


def test_apply_selection_drops_scan_with_no_surviving_spws() -> None:
    """A scan whose SPWs are all band-rejected is dropped."""
    from tipopac.readers.ms import _apply_selection

    # scan 1 has only an L SPW; scan 2 has Ka and Q
    spw_bands = np.array(["L", "Ka", "Q"])
    scan_ids = [1, 2]
    scan_spws = {1: [0], 2: [1, 2]}
    scan_t_start = {1: 0.0, 2: 100.0}
    scan_t_end = {1: 90.0, 2: 190.0}

    out_scan_ids, out_spws, out_t_start, out_t_end, tip_spws = _apply_selection(
        scan_ids, scan_spws, scan_t_start, scan_t_end, spw_bands, None, None
    )
    assert out_scan_ids == [2]
    assert 1 not in out_spws
    assert 1 not in out_t_start and 1 not in out_t_end
    assert tip_spws == [1, 2]


def test_apply_selection_zero_match_raises() -> None:
    """All-L data with default high-freq selection raises with band names."""
    from tipopac.readers.ms import _apply_selection

    spw_bands = np.array(["L", "L"])
    with pytest.raises(ValueError, match=r"observed bands"):
        _apply_selection([1], {1: [0, 1]}, {1: 0.0}, {1: 90.0}, spw_bands, None, None)


def test_apply_selection_scan_subset() -> None:
    """User-specified scans narrow the resolved set."""
    from tipopac.readers.ms import _apply_selection

    spw_bands = np.array(["Ka"])  # one Ka spw
    scan_ids = [1, 2, 3]
    scan_spws = {1: [0], 2: [0], 3: [0]}
    scan_t_start = {1: 0.0, 2: 100.0, 3: 200.0}
    scan_t_end = {1: 90.0, 2: 190.0, 3: 290.0}

    out_scan_ids, _, _, _, _ = _apply_selection(
        scan_ids, scan_spws, scan_t_start, scan_t_end, spw_bands, [2], None
    )
    assert out_scan_ids == [2]


def test_apply_selection_explicit_scan_dropped_by_band_filter_raises() -> None:
    """`scans=[X]` where X has only band-rejected SPWs must raise, not drop."""
    from tipopac.readers.ms import _apply_selection

    # scan 1 has an L SPW (rejected by default Ku/K/Ka/Q), scan 2 has Ka
    spw_bands = np.array(["L", "Ka"])
    scan_ids = [1, 2]
    scan_spws = {1: [0], 2: [1]}
    scan_t_start = {1: 0.0, 2: 100.0}
    scan_t_end = {1: 90.0, 2: 190.0}

    with pytest.raises(ValueError, match=r"requested scan\(s\) \[1\]"):
        _apply_selection(
            scan_ids, scan_spws, scan_t_start, scan_t_end, spw_bands, [1, 2], None
        )


def test_read_weather_honors_all_flag_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TEMPERATURE_FLAG, PRESSURE_FLAG, and REL_HUMIDITY_FLAG mask rows to NaN."""
    from types import SimpleNamespace

    from tipopac.readers import ms as ms_module

    # Unsorted TIME verifies flag masking stays aligned after sorting.
    cols = {
        "TIME": np.array([20.0, 10.0, 30.0]),
        "TEMPERATURE": np.array([285.0, 280.0, 290.0]),
        "PRESSURE": np.array([785.0, 780.0, 790.0]),  # hPa → ×100 Pa
        "REL_HUMIDITY": np.array([50.0, 40.0, 60.0]),  # % → ÷100 frac
        "TEMPERATURE_FLAG": np.array([False, True, False]),
        "PRESSURE_FLAG": np.array([True, False, False]),
        "REL_HUMIDITY_FLAG": np.array([False, False, True]),
    }

    class _Table:
        def open(self, path: str) -> None: ...

        def colnames(self) -> list[str]:
            return list(cols.keys())

        def getcol(self, name: str) -> np.ndarray:
            return cols[name]

        def close(self) -> None: ...

    monkeypatch.setattr(
        ms_module, "import_casatools", lambda: SimpleNamespace(table=_Table)
    )
    t, temp, pres, rh = ms_module._read_weather(Path("synth.ms"))
    np.testing.assert_array_equal(t, [10.0, 20.0, 30.0])
    assert np.isnan(temp[0])
    np.testing.assert_allclose(temp[1:], [285.0, 290.0])
    assert np.isnan(pres[1])
    np.testing.assert_allclose(pres[[0, 2]], [78000.0, 79000.0])
    assert np.isnan(rh[2])
    np.testing.assert_allclose(rh[:2], [0.40, 0.50])

    # Missing flag columns must still work without KeyError.
    for k in ("TEMPERATURE_FLAG", "PRESSURE_FLAG", "REL_HUMIDITY_FLAG"):
        cols.pop(k)
    t2, temp2, pres2, rh2 = ms_module._read_weather(Path("synth.ms"))
    np.testing.assert_array_equal(t2, [10.0, 20.0, 30.0])
    np.testing.assert_allclose(temp2, [280.0, 285.0, 290.0])
    np.testing.assert_allclose(pres2, [78000.0, 78500.0, 79000.0])
    np.testing.assert_allclose(rh2, [0.40, 0.50, 0.60])


def _make_fake_syspower_table(
    rows: dict[str, np.ndarray],
    *,
    fail_on_query: bool = False,
    fail_on_getcol: bool = False,
):
    """Build a fake casatools.table recording open/close lifecycle."""
    events: list[str] = []

    class _SubTable:
        def nrows(self) -> int:
            return len(rows["TIME"])

        def colnames(self) -> list[str]:
            return list(rows.keys())

        def getcol(self, name: str) -> np.ndarray:
            if fail_on_getcol:
                raise RuntimeError("sub.getcol boom")
            return rows[name]

        def close(self) -> None:
            events.append("sub.close")

    class _Table:
        def open(self, path: str) -> None:
            events.append("tb.open")

        def query(self, expr: str) -> _SubTable:
            if fail_on_query:
                raise RuntimeError("tb.query boom")
            events.append("sub.open")
            return _SubTable()

        def close(self) -> None:
            events.append("tb.close")

    return _Table, events


def _ms_build_kwargs(
    *,
    wx_t: np.ndarray,
    wx_T: np.ndarray,
    wx_P: np.ndarray,
    wx_RH: np.ndarray,
) -> dict:
    return dict(
        path=Path("synth.ms"),
        ant_names=["ea01"],
        ant_positions=np.array([[1.0, 2.0, 3.0]], dtype=np.float64),
        dish_diameter=np.array([25.0], dtype=np.float64),
        spw_freq=np.array([33.0e9], dtype=np.float64),
        spw_bw=np.array([128.0e6], dtype=np.float64),
        spw_bands=np.array(["Ka"], dtype="U4"),
        tip_spws=[0],
        spw_to_idx={0: 0},
        scan_ids=[1],
        scan_spws={1: [0]},
        scan_t_start={1: 10.0},
        scan_t_end={1: 25.0},
        tcal_ref=np.full((1, 1, 2), 10.0, dtype=np.float32),
        point_t=[np.array([10.0, 15.0, 20.0, 25.0])],
        point_za=[np.array([20.0, 30.0, 40.0, 50.0])],
        point_az=[np.array([180.0, 180.0, 180.0, 180.0])],
        wx_t=wx_t,
        wx_T=wx_T,
        wx_P=wx_P,
        wx_RH=wx_RH,
        scans_requested=None,
    )


def test_build_dataset_weather_interp_ignores_interior_and_boundary_nans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interior and boundary NaNs in weather columns do not poison interpolation."""
    from types import SimpleNamespace

    from tipopac.readers import ms as ms_module

    ts = np.array([10.0, 15.0, 20.0, 25.0], dtype=np.float64)
    sp_rows = {
        "TIME": ts,
        "ANTENNA_ID": np.zeros(4, dtype=np.int32),
        "SPECTRAL_WINDOW_ID": np.zeros(4, dtype=np.int32),
        "SWITCHED_DIFF": np.ones((2, 4), dtype=np.float32),
        "SWITCHED_SUM": np.full((2, 4), 10.0, dtype=np.float32),
        "INTERVAL": np.ones(4, dtype=np.float64),
    }
    fake_table, events = _make_fake_syspower_table(sp_rows)
    monkeypatch.setattr(
        ms_module, "import_casatools", lambda: SimpleNamespace(table=fake_table)
    )

    ds = ms_module._build_dataset(
        **_ms_build_kwargs(
            wx_t=np.array([5.0, 10.0, 15.0, 20.0, 25.0]),
            wx_T=np.array([np.nan, 280.0, np.nan, 290.0, np.nan]),
            wx_P=np.array([np.nan, 78000.0, 78500.0, np.nan, 79500.0]),
            wx_RH=np.array([np.nan, np.nan, np.nan, np.nan, np.nan]),
        )
    )
    np.testing.assert_allclose(ds["weather_T"].values[0], [280.0, 285.0, 290.0, 290.0])
    np.testing.assert_allclose(
        ds["weather_P"].values[0], [78000.0, 78500.0, 79000.0, 79500.0]
    )
    assert np.isnan(ds["weather_RH"].values[0]).all()
    assert events == ["tb.open", "sub.open", "sub.close", "tb.close"]


def test_build_dataset_closes_syspower_tables_on_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both SYSPOWER table and query subtable are closed when reading raises."""
    from types import SimpleNamespace

    from tipopac.readers import ms as ms_module

    sp_rows = {
        "TIME": np.array([10.0]),
        "ANTENNA_ID": np.zeros(1, dtype=np.int32),
        "SPECTRAL_WINDOW_ID": np.zeros(1, dtype=np.int32),
        "SWITCHED_DIFF": np.ones((2, 1), dtype=np.float32),
        "SWITCHED_SUM": np.full((2, 1), 10.0, dtype=np.float32),
    }
    wx = dict(
        wx_t=np.array([10.0]),
        wx_T=np.array([280.0]),
        wx_P=np.array([78000.0]),
        wx_RH=np.array([0.4]),
    )

    # Exception inside sub.getcol closes sub first, then tb.
    fake_table, events = _make_fake_syspower_table(sp_rows, fail_on_getcol=True)
    monkeypatch.setattr(
        ms_module, "import_casatools", lambda: SimpleNamespace(table=fake_table)
    )
    with pytest.raises(RuntimeError, match="sub.getcol boom"):
        ms_module._build_dataset(**_ms_build_kwargs(**wx))
    assert events == ["tb.open", "sub.open", "sub.close", "tb.close"]

    # Exception in tb.query still closes tb.
    fake_table2, events2 = _make_fake_syspower_table(sp_rows, fail_on_query=True)
    monkeypatch.setattr(
        ms_module, "import_casatools", lambda: SimpleNamespace(table=fake_table2)
    )
    with pytest.raises(RuntimeError, match="tb.query boom"):
        ms_module._build_dataset(**_ms_build_kwargs(**wx))
    assert events2 == ["tb.open", "tb.close"]


# ---------------------------------------------------------------------------
# Slow test — requires data/tip_test.ms
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_ms_reader_schema_validates(ds_ms) -> None:
    """MSReader.read() on the real MS must pass schema.validate()."""
    from tipopac import schema

    schema.validate(ds_ms)  # raises SchemaError on failure
    assert ds_ms.attrs["source_format"] == "ms"


@pytest.mark.slow
def test_ms_reader_dims_on_validation_ms() -> None:
    """Coords on data/tip_test.ms must match the known selection.

    All VLA bands are enabled, so the spw list is the unfiltered
    DO_SKYDIP set rather than the default high-frequency subset.
    """
    from tipopac.bands import VLA_BAND_LABELS
    from tipopac.readers.ms import MSReader

    # ea22 is absent from this observation.
    expected_antennas = [f"ea{i:02d}" for i in range(1, 29) if i != 22]

    reader = MSReader.from_path(MS_PATH, bands=list(VLA_BAND_LABELS))
    ds = reader.read()

    assert list(ds.coords["antenna"].values) == expected_antennas
    assert len(ds.coords["scan"]) == 7
    assert list(ds.coords["spw"].values) == list(range(112))
    assert list(ds.coords["polarization"].values) == ["R", "L"]


@pytest.mark.slow
def test_ms_reader_flag_pad_invariant(ds_ms) -> None:
    """flag must be True at every NaN-padded position (advisor requirement)."""
    ds = ds_ms

    # Every time index where time_utc is NaN must be fully flagged
    nan_mask = np.isnan(ds["time_utc"].values)  # (scan, time)
    for i_scan in range(nan_mask.shape[0]):
        pad_start = int(np.argmax(nan_mask[i_scan]))
        if not nan_mask[i_scan, pad_start]:
            continue  # no padding for this scan
        flag_at_pad = ds["flag"].values[i_scan, :, :, :, pad_start:]
        assert flag_at_pad.all(), (
            f"scan index {i_scan}: flag not True at NaN-pad positions"
        )


@pytest.mark.slow
def test_ms_reader_no_data_in_flagged_cells(ds_ms) -> None:
    """switched_diff must be NaN wherever flag is True for all (ant, spw, pol, t)."""
    diff = ds_ms["switched_diff"].values
    fl = ds_ms["flag"].values != 0
    # All flagged cells must be NaN
    assert np.all(np.isnan(diff[fl])), "flagged cells contain non-NaN switched_diff"


@pytest.mark.slow
def test_ms_reader_default_keeps_only_high_freq_bands(ds_ms) -> None:
    """Default `bands=None` keeps only Ku/K/Ka/Q SPWs."""
    bands = set(ds_ms.coords["band"].values.tolist())
    assert bands <= {"Ku", "K", "Ka", "Q"}, f"unexpected low band(s) survived: {bands}"


@pytest.mark.slow
def test_ms_reader_explicit_band_filter_narrows(ds_ms) -> None:
    """`bands=["Ka"]` keeps only Ka-band SPWs (covers low-Ka + high-Ka)."""
    from tipopac.readers.ms import MSReader

    ds_ka = MSReader.from_path(MS_PATH, bands=["Ka"]).read()
    assert set(ds_ka.coords["band"].values.tolist()) == {"Ka"}
    assert ds_ka.sizes["spw"] <= ds_ms.sizes["spw"]


@pytest.mark.slow
def test_ms_reader_scan_subset_keeps_only_requested(ds_ms) -> None:
    """`scans=[first]` returns a dataset with exactly that scan."""
    from tipopac.readers.ms import MSReader

    first_scan = int(ds_ms.coords["scan"].values[0])
    ds_one = MSReader.from_path(MS_PATH, scans=[first_scan]).read()
    assert ds_one.sizes["scan"] == 1
    assert int(ds_one.coords["scan"].values[0]) == first_scan


@pytest.mark.slow
def test_ms_reader_invalid_scan_raises() -> None:
    """Requesting a non-DO_SKYDIP scan number raises `ValueError`."""
    from tipopac.readers.ms import MSReader

    with pytest.raises(ValueError, match="not DO_SKYDIP scans"):
        MSReader.from_path(MS_PATH, scans=[999_999]).read()


@pytest.mark.slow
def test_ms_reader_no_match_band_raises() -> None:
    """`bands=["L"]` on an MS with no L SPWs raises with band hint."""
    from tipopac.readers.ms import MSReader

    with pytest.raises(ValueError, match="observed bands"):
        MSReader.from_path(MS_PATH, bands=["L"]).read()


@pytest.mark.slow
def test_ms_reader_sets_provenance_attrs(ds_ms) -> None:
    """Selection attrs are set by the reader itself, not the api layer."""
    from tipopac.readers.ms import MSReader

    ds = ds_ms
    assert ds.attrs["scans_requested"] == "all"
    assert ds.attrs["bands_requested"] == "default_high_freq"
    assert ds.attrs["selected_scans"] == [int(s) for s in ds.coords["scan"].values]
    assert ds.attrs["selected_bands"] == sorted(
        {str(b) for b in ds.coords["band"].values.tolist()}
    )

    first = int(ds.coords["scan"].values[0])
    ds2 = MSReader.from_path(MS_PATH, scans=[first], bands=["K"]).read()
    assert ds2.attrs["scans_requested"] == [first]
    assert ds2.attrs["bands_requested"] == ["K"]
    assert ds2.attrs["selected_bands"] == ["K"]
    assert ds2.attrs["selected_scans"] == [first]


@pytest.mark.slow
def test_ms_reader_azimuth_and_dish_diameter(ds_ms) -> None:
    """Every VLA dish is 25 m; azimuth is present wherever zenith_angle is."""
    np.testing.assert_array_equal(ds_ms.coords["dish_diameter"].values, 25.0)
    za = ds_ms["zenith_angle"].values
    az = ds_ms["azimuth"].values
    np.testing.assert_array_equal(np.isfinite(az), np.isfinite(za))
    assert np.isfinite(az).any()
