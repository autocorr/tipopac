"""Unit tests for tipopac.atmosphere (design.md §7)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import xarray as xr

from tipopac import atmosphere as _atm_module
from tipopac import schema
from tipopac.atmosphere import attach_profile
from tipopac.timeutils import MJD_UNIX_EPOCH as _MJD_UNIX_EPOCH
from tipopac.timeutils import mjd_s_to_unix_s as _mjd_s_to_unix_s

_REAL_FETCH_CLOUD_COVER = _atm_module._fetch_cloud_cover


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_CLOUD_CALLS: list[tuple[str, str]] = []


@pytest.fixture(autouse=True)
def _stub_cloud_cover(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep unit tests off the GFS cloud-cover endpoint."""
    import tipopac.atmosphere as atm_mod

    _CLOUD_CALLS.clear()

    def _fake(lat, lon, date_start, date_end):
        _CLOUD_CALLS.append((date_start, date_end))
        hour_unix_s = _mjd_s_to_unix_s(np.array([5212036800.0, 5212040400.0]))
        cover = np.array([[0.5, 0.0, 0.5, 0.1], [1.0, 0.0, 0.9, 0.2]])
        return hour_unix_s, cover, {"model": "gfs_global"}

    monkeypatch.setattr(atm_mod, "_fetch_cloud_cover", _fake)


def _make_fitted_ds(
    tau0: float = 0.04,
    n_scan: int = 2,
    n_ant: int = 3,
    n_spw: int = 2,
    freqs_Hz: list[float] | None = None,
) -> xr.Dataset:
    """Return a minimal dataset with synthetic tau_zenith / tau_err."""
    if freqs_Hz is None:
        freqs_Hz = [22.2e9, 43.3e9]
    n_spw = len(freqs_Hz)
    rng = np.random.default_rng(42)

    tau = np.full((n_scan, n_ant, n_spw), tau0, dtype=np.float32)
    tau += rng.normal(0, 0.001, tau.shape).astype(np.float32)
    tau_err = np.full((n_scan, n_ant, n_spw), 0.005, dtype=np.float32)
    success = np.ones((n_scan, n_ant, n_spw), dtype=bool)

    n_time = 10
    return xr.Dataset(
        data_vars={
            "switched_diff": (
                ("scan", "antenna", "spw", "polarization", "time"),
                np.zeros((n_scan, n_ant, n_spw, 2, n_time), dtype=np.float32),
            ),
            "switched_sum": (
                ("scan", "antenna", "spw", "polarization", "time"),
                np.zeros((n_scan, n_ant, n_spw, 2, n_time), dtype=np.float32),
            ),
            "zenith_angle": (
                ("scan", "antenna", "time"),
                np.full((n_scan, n_ant, n_time), 45.0, dtype=np.float32),
            ),
            "azimuth": (
                ("scan", "antenna", "time"),
                np.full((n_scan, n_ant, n_time), 5.0, dtype=np.float32),
            ),
            "tcal_ref": (
                ("antenna", "spw", "polarization"),
                np.full((n_ant, n_spw, 2), 5.0, dtype=np.float32),
            ),
            "weather_T": (
                ("scan", "time"),
                np.full((n_scan, n_time), 280.0, dtype=np.float32),
            ),
            "weather_P": (
                ("scan", "time"),
                np.full((n_scan, n_time), 85000.0, dtype=np.float32),
            ),
            "weather_RH": (
                ("scan", "time"),
                np.full((n_scan, n_time), 0.3, dtype=np.float32),
            ),
            "exposure_time": (
                ("scan", "time"),
                np.full((n_scan, n_time), 1.0, dtype=np.float32),
            ),
            "flag": (
                ("scan", "antenna", "spw", "polarization", "time"),
                np.zeros((n_scan, n_ant, n_spw, 2, n_time), dtype=np.uint8),
            ),
            "tau_zenith": (("scan", "antenna", "spw"), tau),
            "tau_err": (("scan", "antenna", "spw"), tau_err),
            "fit_success": (("scan", "antenna", "spw"), success),
            "fit_reason": (
                ("scan", "antenna", "spw"),
                np.full((n_scan, n_ant, n_spw), "ok", dtype=object),
            ),
        },
        coords={
            "scan": np.arange(1, n_scan + 1, dtype=np.intp),
            "antenna": [f"ea{i + 1:02d}" for i in range(n_ant)],
            "spw": np.arange(n_spw, dtype=np.intp),
            "polarization": list(schema.POL_VALUES),
            "xyz": ["X", "Y", "Z"],
            "frequency": (("spw",), np.array(freqs_Hz, dtype=np.float64)),
            "bandwidth": (("spw",), np.full(n_spw, 2e9, dtype=np.float64)),
            "antenna_position": (
                ("antenna", "xyz"),
                np.zeros((n_ant, 3), dtype=np.float64),
            ),
            "dish_diameter": (("antenna",), np.full(n_ant, 25.0)),
            # MJD seconds for 2024-01-15T12:00:00 UTC (~5.13e9)
            "scan_time_start": (
                ("scan",),
                np.array([5212036800.0, 5212036920.0], dtype=np.float64)[:n_scan],
            ),
            "scan_time_end": (
                ("scan",),
                np.array([5212036890.0, 5212037010.0], dtype=np.float64)[:n_scan],
            ),
            "time_utc": (
                ("scan", "time"),
                np.tile(np.linspace(0, 90, n_time), (n_scan, 1)).astype(np.float64)
                + np.array([5212036800.0, 5212036920.0], dtype=np.float64)[
                    :n_scan, None
                ],
            ),
        },
        attrs={
            "source_path": "fake.ms",
            "source_format": "ms",
            "observatory": "VLA",
            "mode": "tcal_solve",
        },
    )


# ---------------------------------------------------------------------------
# _mjd_s_to_unix_s
# ---------------------------------------------------------------------------


def test_mjd_s_to_unix_s_at_unix_epoch() -> None:
    """MJD of the Unix epoch must map to Unix second 0."""
    assert _mjd_s_to_unix_s(_MJD_UNIX_EPOCH * 86400.0) == 0.0


def test_mjd_s_to_unix_s_one_day_after_epoch() -> None:
    """One MJD day after the Unix epoch is exactly 86400 Unix seconds."""
    assert _mjd_s_to_unix_s((_MJD_UNIX_EPOCH + 1.0) * 86400.0) == 86400.0


def test_mjd_s_to_unix_s_known_datetime() -> None:
    """Round-trip through datetime for a known observation timestamp."""
    # 5212036800.0 MJD-s is used in _make_fitted_ds with comment 2024-01-15T12:00:00 UTC.
    unix_s = _mjd_s_to_unix_s(5212036800.0)
    dt = datetime.fromtimestamp(unix_s, tz=timezone.utc)
    assert dt == datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone.utc)


def test_mjd_s_to_unix_s_array() -> None:
    """Vectorised call works element-wise on a numpy array."""
    mjd_s = np.array([_MJD_UNIX_EPOCH * 86400.0, (_MJD_UNIX_EPOCH + 1.0) * 86400.0])
    result = _mjd_s_to_unix_s(mjd_s)
    np.testing.assert_array_equal(result, [0.0, 86400.0])


# ---------------------------------------------------------------------------
# attach_profile() — AFGL path (no HTTP)
# ---------------------------------------------------------------------------


def test_attach_profile_afgl_writes_atm_vars() -> None:
    ds = _make_fitted_ds(freqs_Hz=[22.2e9])
    attach_profile(ds, source="afgl", afgl_climatology="midlatitude_summer")

    assert "atm_pressure" in ds.data_vars
    assert "atm_temperature" in ds.data_vars
    assert "atm_h2o_vmr" in ds.data_vars
    assert ds["atm_pressure"].dims == ("scan", "atm_level")
    assert ds["atm_temperature"].dims == ("scan", "atm_level")
    assert ds.attrs["atm_profile_source"] == "afgl_midlatitude_summer"

    # surface_pressure_hPa is a data var (so the dataset can round-trip
    # through netCDF), one entry per scan in hPa.
    assert "surface_pressure_hPa" in ds.data_vars
    assert ds["surface_pressure_hPa"].dims == ("scan",)
    assert ds["surface_pressure_hPa"].dtype == np.float64
    np.testing.assert_allclose(
        ds["surface_pressure_hPa"].values,
        np.full(ds.sizes["scan"], 850.0),
    )


def test_attach_profile_afgl_per_scan_surface_clip_differs() -> None:
    """Per-scan weather_P drives a per-scan surface clip on atm_pressure[i, 0]."""
    ds = _make_fitted_ds(n_scan=2, freqs_Hz=[22.2e9])
    # Distinct per-scan surface pressures: scan 0 has 850 hPa, scan 1 has 800 hPa.
    weather_P_Pa = ds["weather_P"].values.copy()
    weather_P_Pa[0, :] = 85000.0
    weather_P_Pa[1, :] = 80000.0
    ds["weather_P"] = (ds["weather_P"].dims, weather_P_Pa)

    attach_profile(ds, source="afgl", afgl_climatology="midlatitude_summer")

    atm_p_Pa = ds["atm_pressure"].values  # (scan, atm_level)
    assert atm_p_Pa.shape[0] == 2
    np.testing.assert_allclose(atm_p_Pa[0, 0], 85000.0)
    np.testing.assert_allclose(atm_p_Pa[1, 0], 80000.0)


def test_attach_profile_no_weather_P_uses_vla_default() -> None:
    """No weather_P at all → fall back to the VLA site default (~794 hPa)."""
    ds = _make_fitted_ds(freqs_Hz=[22.2e9]).drop_vars("weather_P")
    attach_profile(ds, source="afgl", afgl_climatology="midlatitude_summer")

    atm_p_Pa = ds["atm_pressure"].values
    np.testing.assert_allclose(atm_p_Pa[:, 0], 79400.0, rtol=0, atol=1.0)


def test_attach_profile_omits_surface_pressure_when_no_weather_P() -> None:
    """No weather_P → no surface_pressure_hPa data var (optional schema entry)."""
    ds = _make_fitted_ds(freqs_Hz=[22.2e9]).drop_vars("weather_P")
    attach_profile(ds, source="afgl", afgl_climatology="midlatitude_summer")

    assert "surface_pressure_hPa" not in ds.data_vars


def test_attach_profile_afgl_auto_picks_winter_in_winter() -> None:
    """auto climatology picks midlatitude_winter for a Jan observation."""
    ds = _make_fitted_ds(freqs_Hz=[22.2e9])
    # _make_fitted_ds uses MJD ~5.13e9 = 2024-01-15 — January.
    attach_profile(ds, source="afgl", afgl_climatology="auto")

    assert ds.attrs["atm_profile_source"] == "afgl_midlatitude_winter"


# ---------------------------------------------------------------------------
# _fetch_open_meteo — monkeypatching test
# ---------------------------------------------------------------------------


def test_attach_profile_falls_back_to_afgl_on_fetch_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If _fetch_open_meteo raises, attach_profile() falls back to AFGL."""
    import tipopac.atmosphere as atm_mod

    def _fail(*args: object, **kwargs: object) -> object:
        raise RuntimeError("simulated network failure")

    # Skip the retry-backoff sleep so the test stays fast.
    monkeypatch.setattr(atm_mod, "_fetch_open_meteo", _fail)
    monkeypatch.setattr(atm_mod.time, "sleep", lambda _s: None)

    ds = _make_fitted_ds(freqs_Hz=[22.2e9])
    attach_profile(ds, source="open-meteo", afgl_climatology="auto")

    # Jan obs → winter pick
    assert ds.attrs["atm_profile_source"] == "afgl_midlatitude_winter"
    assert "atm_pressure" in ds.data_vars


def test_attach_profile_raises_on_post_processing_error_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the HTTP call is retried; a local processing bug must raise."""
    import astropy.units as u

    import tipopac.atmosphere as atm_mod

    calls = {"n": 0}

    def _fake_fetch(*args: object, **kwargs: object) -> object:
        calls["n"] += 1
        pressure = np.array([900.0, 500.0]) * u.hPa
        temperature = np.array([[280.0, 240.0]]) * u.K
        h2o_vmr = np.array([[1e-3, 1e-5]]) * u.dimensionless_unscaled
        return pressure, temperature, h2o_vmr, np.array([0.0]), {}

    def _broken(*args: object, **kwargs: object) -> object:
        raise ValueError("simulated stitch bug")

    monkeypatch.setattr(atm_mod, "_fetch_open_meteo", _fake_fetch)
    monkeypatch.setattr(atm_mod, "_stitch_afgl_upper", _broken)
    monkeypatch.setattr(atm_mod.time, "sleep", lambda _s: None)

    ds = _make_fitted_ds(freqs_Hz=[22.2e9])
    with pytest.raises(ValueError, match="simulated stitch bug"):
        attach_profile(ds, source="open-meteo")
    assert calls["n"] == 1


def test_attach_profile_pre_2021_skips_open_meteo_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Observations before the gfs_hrrr archive cutoff bypass open-meteo entirely."""
    import tipopac.atmosphere as atm_mod

    def _fail_if_called(*args: object, **kwargs: object) -> object:
        raise AssertionError("open-meteo must not be called for pre-2021 dates")

    monkeypatch.setattr(atm_mod, "_fetch_open_meteo", _fail_if_called)

    ds = _make_fitted_ds(freqs_Hz=[22.2e9])
    # MJD seconds for 2020-06-01T12:00:00 UTC — clearly before 2021-03-23.
    pre_cutoff_mjd_s = 5097729600.0
    n_scan = ds.sizes["scan"]
    ds = ds.assign_coords(
        scan_time_start=(
            ("scan",),
            np.array(
                [pre_cutoff_mjd_s + 120.0 * i for i in range(n_scan)], dtype=np.float64
            ),
        ),
        scan_time_end=(
            ("scan",),
            np.array(
                [pre_cutoff_mjd_s + 120.0 * i + 90.0 for i in range(n_scan)],
                dtype=np.float64,
            ),
        ),
    )

    attach_profile(ds, source="open-meteo", afgl_climatology="auto")

    # June obs → summer climatology
    assert ds.attrs["atm_profile_source"] == "afgl_midlatitude_summer"
    assert "open_meteo_query" not in ds.attrs
    assert "atm_pressure" in ds.data_vars


def test_attach_profile_open_meteo_called_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single open-meteo call regardless of scan count."""
    import astropy.units as u

    import tipopac.atmosphere as atm_mod

    call_count = {"n": 0}

    def _fake_fetch(lat, lon, date_start, date_end):
        call_count["n"] += 1
        # 2 hourly slices x 2 levels
        pressure = np.array([900.0, 500.0]) * u.hPa
        temperature = np.array([[280.0, 240.0], [281.0, 241.0]]) * u.K
        h2o_vmr = np.array([[1e-3, 1e-5], [1.1e-3, 1.05e-5]]) * u.dimensionless_unscaled
        hour_unix_s = np.array([0.0, 3600.0])
        return pressure, temperature, h2o_vmr, hour_unix_s, {"endpoint": "fake"}

    monkeypatch.setattr(atm_mod, "_fetch_open_meteo", _fake_fetch)

    ds = _make_fitted_ds(n_scan=2, freqs_Hz=[22.2e9])
    attach_profile(ds, source="open-meteo")

    assert call_count["n"] == 1
    assert ds.attrs["atm_profile_source"] == "open_meteo"
    assert "atm_pressure" in ds.data_vars
    for i in range(ds.sizes["scan"]):
        p_hPa = ds["atm_pressure"].values[i] / 100.0
        keep = np.isfinite(p_hPa)
        p_hPa = p_hPa[keep]
        assert np.all(np.diff(p_hPa) < 0)
        assert p_hPa[2] < 500.0
        assert p_hPa[-1] >= 1.0
        assert np.all(np.isfinite(ds["atm_temperature"].values[i][keep]))
        assert np.all(np.isfinite(ds["atm_h2o_vmr"].values[i][keep]))
    # attr is JSON, not a dict: NetCDF attrs take no dicts (design.md §4)
    assert json.loads(ds.attrs["open_meteo_query"]) == {"endpoint": "fake"}
    assert ds["cloud_cover"].dims == ("scan", "cloud_layer")
    np.testing.assert_allclose(ds["cloud_cover"].values[:, 0], [0.5, 0.5])
    assert json.loads(ds.attrs["cloud_cover_query"]) == {"model": "gfs_global"}


def test_attach_profile_cloud_failure_keeps_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tipopac.atmosphere as atm_mod

    def _fail(*_a, **_k):
        raise RuntimeError("boom")

    monkeypatch.setattr(atm_mod, "_fetch_cloud_cover", _fail)
    monkeypatch.setattr(atm_mod, "_fetch_open_meteo", _fail)
    monkeypatch.setattr(atm_mod.time, "sleep", lambda _s: None)
    ds = _make_fitted_ds(n_scan=2, freqs_Hz=[22.2e9])
    attach_profile(ds, source="open-meteo")
    assert "atm_pressure" in ds.data_vars
    assert "cloud_cover" not in ds.data_vars


def test_attach_profile_afgl_skips_cloud_cover() -> None:
    ds = _make_fitted_ds(n_scan=2, freqs_Hz=[22.2e9])
    attach_profile(ds, source="afgl")
    assert not _CLOUD_CALLS
    assert "cloud_cover" not in ds.data_vars


def test_attach_profile_surface_on_a_level_stays_monotonic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import astropy.units as u

    import tipopac.atmosphere as atm_mod

    def _fake_fetch(lat, lon, date_start, date_end):
        pressure = np.array([825.0, 800.0, 775.0, 500.0]) * u.hPa
        temperature = np.array([[290.0, 285.0, 280.0, 250.0]]) * u.K
        h2o_vmr = np.array([[1e-2, 9e-3, 8e-3, 1e-3]]) * u.dimensionless_unscaled
        return pressure, temperature, h2o_vmr, np.array([0.0]), {"endpoint": "fake"}

    monkeypatch.setattr(atm_mod, "_fetch_open_meteo", _fake_fetch)
    ds = _make_fitted_ds(n_scan=2, freqs_Hz=[22.2e9])
    weather_P_Pa = ds["weather_P"].values.copy()
    weather_P_Pa[0, :] = 80000.0
    weather_P_Pa[1, :] = 77500.0
    ds["weather_P"] = (ds["weather_P"].dims, weather_P_Pa)

    attach_profile(ds, source="open-meteo")

    for i, surface_Pa in enumerate((80000.0, 77500.0)):
        p_Pa = ds["atm_pressure"].values[i]
        p_Pa = p_Pa[np.isfinite(p_Pa)]
        np.testing.assert_allclose(p_Pa[0], surface_Pa)
        assert np.all(np.diff(p_Pa) < 0)


def test_om_pressure_levels_825_to_100_by_25() -> None:
    from tipopac.atmosphere import _OM_PRESSURE_LEVELS

    assert _OM_PRESSURE_LEVELS[0] == 825
    assert _OM_PRESSURE_LEVELS[-1] == 100
    assert set(np.diff(_OM_PRESSURE_LEVELS)) == {-25}


def test_stitch_afgl_upper() -> None:
    import astropy.units as u

    from tipopac.atmosphere import _stitch_afgl_upper

    p = np.array([800.0, 400.0, 100.0]) * u.hPa
    t = np.array([[280.0, 250.0, 205.0], [281.0, 251.0, 206.0]]) * u.K
    h = (
        np.array([[1e-2, 1e-3, 4e-6], [1.1e-2, 1.1e-3, 5e-6]])
        * u.dimensionless_unscaled
    )
    out = {
        name: _stitch_afgl_upper(p, t, h, f"midlatitude_{name}")
        for name in ("summer", "winter")
    }
    ps, ts, hs = out["summer"]
    m = ps.size - p.size
    assert m > 0
    assert ts.shape == hs.shape == (2, 3 + m)
    np.testing.assert_array_equal(ts[:, :3], t)
    np.testing.assert_array_equal(ts[0, 3:], ts[1, 3:])
    np.testing.assert_array_equal(hs[0, 3:], hs[1, 3:])
    p_up = ps[3:].to_value(u.hPa)
    assert p_up[0] < 100.0
    assert p_up[-1] >= 1.0
    assert np.all(np.diff(p_up) < 0)
    assert not np.array_equal(ts[0, 3:], out["winter"][1][0, 3:])


# ---------------------------------------------------------------------------
# Slow tests — network-gated
# ---------------------------------------------------------------------------


@pytest.mark.network
def test_fetch_open_meteo_live() -> None:
    """Live open-meteo call — shape and sign checks only."""
    import astropy.units as u

    from tipopac.atmosphere import _VLA_LAT, _VLA_LON, _fetch_open_meteo

    # 90 days back: before today, so we hit the archive endpoint,
    # recent enough that open-meteo hasn't pruned
    # the gfs_hrrr pressure-level data (early-2024 dates have been
    # pruned upstream).
    date_str = (datetime.now(tz=timezone.utc) - timedelta(days=90)).strftime("%Y-%m-%d")

    pressure, temperature, h2o_vmr, hour_unix_s, meta = _fetch_open_meteo(
        _VLA_LAT, _VLA_LON, date_str, date_str
    )

    t_K = temperature.to(u.K).value
    h_vmr = np.asarray(h2o_vmr.value)
    assert pressure.size > 0
    assert t_K.shape == (hour_unix_s.size, pressure.size)
    assert h_vmr.shape == t_K.shape
    assert (pressure.to(u.hPa).value > 0).all()
    assert np.any(np.isfinite(t_K), axis=0).all()
    assert np.any(np.isfinite(h_vmr), axis=0).all()
    assert (t_K[np.isfinite(t_K)] > 0).all()
    assert (h_vmr[np.isfinite(h_vmr)] >= 0).all()
    assert "endpoint" in meta


def test_fetch_open_meteo_retains_level_with_single_hour_nan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A NaN at an unused UTC hour must not drop that pressure level globally."""
    import astropy.units as u
    import openmeteo_requests

    from tipopac.atmosphere import (
        _OM_PRESSURE_LEVELS,
        _VLA_LAT,
        _VLA_LON,
        _fetch_open_meteo,
    )

    # Hour 0 = 2024-01-15T11:00Z (unused), Hour 1 = 2024-01-15T12:00Z (scan hour).
    t_scan_unix = int(_mjd_s_to_unix_s(5212036800.0))
    t_start_unix = t_scan_unix - 3600

    class _FakeVar:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def ValuesAsNumpy(self) -> np.ndarray:
            return self._arr

    class _FakeHourly:
        def __init__(self, vars_list: list[_FakeVar]) -> None:
            self._vars = vars_list

        def Time(self) -> int:
            return t_start_unix

        def TimeEnd(self) -> int:
            return t_start_unix + 2 * 3600

        def Interval(self) -> int:
            return 3600

        def VariablesLength(self) -> int:
            return len(self._vars)

        def Variables(self, idx: int) -> _FakeVar:
            return self._vars[idx]

    class _FakeResponse:
        def __init__(self, hourly: _FakeHourly) -> None:
            self._hourly = hourly

        def Hourly(self) -> _FakeHourly:
            return self._hourly

    vars_list: list[_FakeVar] = []
    for p in _OM_PRESSURE_LEVELS:
        if p == 825:
            # All-NaN level → must be dropped.
            t_vals = np.array([np.nan, np.nan], dtype=np.float32)
            rh_vals = np.array([np.nan, np.nan], dtype=np.float32)
        elif p == 800:
            # Partial-NaN at unused hour 0, valid at hour 1 → must be retained.
            t_vals = np.array([np.nan, 12.0], dtype=np.float32)
            rh_vals = np.array([np.nan, 45.0], dtype=np.float32)
        else:
            t_vals = np.array([-20.0 + 0.04 * p, -19.0 + 0.04 * p], dtype=np.float32)
            rh_vals = np.array([30.0, 35.0], dtype=np.float32)
        vars_list.append(_FakeVar(t_vals))
        vars_list.append(_FakeVar(rh_vals))

    class _FakeClient:
        def weather_api(self, url: str, params: dict, timeout: float) -> list:
            return [_FakeResponse(_FakeHourly(vars_list))]

    monkeypatch.setattr(openmeteo_requests, "Client", _FakeClient)

    pressure, temperature, h2o_vmr, hour_unix_s, _meta = _fetch_open_meteo(
        _VLA_LAT, _VLA_LON, "2024-01-15", "2024-01-15"
    )
    p_hPa = pressure.to_value(u.hPa)
    assert 825.0 not in p_hPa
    assert 800.0 in p_hPa
    idx_800 = int(np.where(p_hPa == 800.0)[0][0])
    assert np.isnan(temperature.to_value(u.K)[0, idx_800])
    assert np.isfinite(temperature.to_value(u.K)[1, idx_800])
    assert np.isnan(h2o_vmr.value[0, idx_800])
    assert np.isfinite(h2o_vmr.value[1, idx_800])

    # End-to-end attach_profile picks hour 1 and keeps 800 hPa cleanly.
    ds = _make_fitted_ds(n_scan=1, freqs_Hz=[22.2e9])
    ds["weather_P"] = (
        ds["weather_P"].dims,
        np.full_like(ds["weather_P"].values, 80000.0),
    )
    attach_profile(ds, source="open-meteo")
    assert ds.attrs["atm_profile_source"] == "open_meteo"
    p_out = ds["atm_pressure"].values[0]
    keep = np.isfinite(p_out)
    np.testing.assert_allclose(p_out[keep][0], 80000.0)
    assert np.all(np.isfinite(ds["atm_temperature"].values[0][keep]))
    assert np.all(np.isfinite(ds["atm_h2o_vmr"].values[0][keep]))


def test_attach_profile_drops_single_nan_level_at_scan_hour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single NaN level at the scan's hour is skipped while finite levels are used."""
    import astropy.units as u

    import tipopac.atmosphere as atm_mod

    t_scan_unix = _mjd_s_to_unix_s(5212036800.0)

    def _fake_fetch(lat, lon, date_start, date_end):
        pressure = np.array([825.0, 800.0, 775.0, 500.0]) * u.hPa
        # 775 hPa has NaN temperature; 825, 800, 500 hPa are finite.
        temperature = np.array([[290.0, 285.0, np.nan, 250.0]]) * u.K
        h2o_vmr = np.array([[1e-2, 9e-3, 8e-3, 1e-3]]) * u.dimensionless_unscaled
        return (
            pressure,
            temperature,
            h2o_vmr,
            np.array([t_scan_unix]),
            {"endpoint": "fake"},
        )

    monkeypatch.setattr(atm_mod, "_fetch_open_meteo", _fake_fetch)

    ds = _make_fitted_ds(n_scan=1, freqs_Hz=[22.2e9])
    ds["weather_P"] = (
        ds["weather_P"].dims,
        np.full_like(ds["weather_P"].values, 80000.0),
    )
    attach_profile(ds, source="open-meteo")

    assert ds.attrs["atm_profile_source"] == "open_meteo"
    p_Pa = ds["atm_pressure"].values[0]
    keep = np.isfinite(p_Pa)
    p_Pa = p_Pa[keep]
    np.testing.assert_allclose(p_Pa[0], 80000.0)
    assert not np.any(np.isclose(p_Pa, 77500.0))
    assert np.any(np.isclose(p_Pa, 50000.0))
    assert np.all(np.diff(p_Pa) < 0)
    assert np.all(np.isfinite(ds["atm_temperature"].values[0][keep]))
    assert np.all(np.isfinite(ds["atm_h2o_vmr"].values[0][keep]))


def test_attach_profile_all_nan_scan_hour_falls_back_to_afgl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All-NaN Open-Meteo at the scan's hour falls back to AFGL, never stratosphere-only."""
    import astropy.units as u

    import tipopac.atmosphere as atm_mod

    t_scan_unix = _mjd_s_to_unix_s(5212036800.0)

    def _fake_fetch(lat, lon, date_start, date_end):
        # Hour 0 (1 h earlier) is valid; Hour 1 (the scan's hour) is all-NaN.
        pressure = np.array([800.0, 500.0]) * u.hPa
        temperature = np.array([[280.0, 240.0], [np.nan, np.nan]]) * u.K
        h2o_vmr = np.array([[1e-3, 1e-5], [np.nan, np.nan]]) * u.dimensionless_unscaled
        hour_unix_s = np.array([t_scan_unix - 3600.0, t_scan_unix])
        return pressure, temperature, h2o_vmr, hour_unix_s, {"endpoint": "fake"}

    monkeypatch.setattr(atm_mod, "_fetch_open_meteo", _fake_fetch)

    ds = _make_fitted_ds(n_scan=1, freqs_Hz=[22.2e9])
    attach_profile(ds, source="open-meteo", afgl_climatology="midlatitude_winter")

    assert ds.attrs["atm_profile_source"] == "afgl_midlatitude_winter"
    assert "open_meteo_query" not in ds.attrs
    p_Pa = ds["atm_pressure"].values[0]
    keep = np.isfinite(p_Pa)
    # Full AFGL clipped to scan surface (850 hPa), not stratosphere-only (<100 hPa).
    np.testing.assert_allclose(p_Pa[keep][0], 85000.0)
    assert np.all(np.isfinite(ds["atm_temperature"].values[0][keep]))
    assert np.all(np.isfinite(ds["atm_h2o_vmr"].values[0][keep]))


def test_pick_hourly_per_scan_and_clip_raises_on_all_nan_hour() -> None:
    """Direct call to _pick_hourly_per_scan_and_clip raises _NoPressureLevelData if empty."""
    import astropy.units as u

    from tipopac.atmosphere import _NoPressureLevelData, _pick_hourly_per_scan_and_clip

    t_scan_mjd_s = np.array([5212036800.0])
    t_scan_unix = _mjd_s_to_unix_s(t_scan_mjd_s)
    p = np.array([800.0, 500.0]) * u.hPa
    t = np.array([[np.nan, np.nan]]) * u.K
    h = np.array([[np.nan, np.nan]]) * u.dimensionless_unscaled
    with pytest.raises(_NoPressureLevelData):
        _pick_hourly_per_scan_and_clip(
            p, t, h, t_scan_unix, t_scan_mjd_s, np.array([794.0])
        )


@pytest.mark.parametrize(
    ("t_row", "ok"),
    [
        ([290.0, 285.0, np.nan, 250.0], True),
        ([np.nan, 285.0, 270.0, 250.0], False),
        ([290.0, np.nan, np.nan, np.nan], False),
    ],
)
def test_require_finite_open_meteo_needs_surface_bracket_and_half_the_levels(
    t_row: list[float], ok: bool
) -> None:
    """A scan hour needs a finite level below the surface and ≥ half the levels finite."""
    import astropy.units as u

    from tipopac.atmosphere import (
        _NoPressureLevelData,
        _require_finite_open_meteo_per_scan,
    )

    t_scan_mjd_s = np.array([5212036800.0])
    args = (
        np.array([825.0, 800.0, 775.0, 500.0]) * u.hPa,
        np.array([t_row]) * u.K,
        np.array([[1e-2, 9e-3, 8e-3, 1e-3]]) * u.dimensionless_unscaled,
        _mjd_s_to_unix_s(t_scan_mjd_s),
        t_scan_mjd_s,
        np.array([810.0]),
    )
    if ok:
        _require_finite_open_meteo_per_scan(*args)
    else:
        with pytest.raises(_NoPressureLevelData):
            _require_finite_open_meteo_per_scan(*args)


@pytest.mark.parametrize("days_ago", [1, 2])
def test_fetch_open_meteo_recent_archive_falls_back_to_forecast(
    monkeypatch: pytest.MonkeyPatch, days_ago: int
) -> None:
    """Within 2 days of UTC today, archive _NoPressureLevelData retries _OM_FORECAST_URL."""
    import astropy.units as u

    import tipopac.atmosphere as atm_mod
    from tipopac.atmosphere import (
        _OM_ARCHIVE_URL,
        _OM_FORECAST_URL,
        _VLA_LAT,
        _VLA_LON,
        _NoPressureLevelData,
        _fetch_open_meteo,
    )

    called_urls: list[str] = []

    def _fake_fetch_url(lat, lon, date_start, date_end, url):
        called_urls.append(url)
        if url == _OM_ARCHIVE_URL:
            raise _NoPressureLevelData("archive lag")
        return (
            np.array([800.0, 500.0]) * u.hPa,
            np.array([[280.0, 240.0]]) * u.K,
            np.array([[1e-3, 1e-5]]) * u.dimensionless_unscaled,
            np.array([0.0]),
            {"endpoint": url},
        )

    monkeypatch.setattr(atm_mod, "_fetch_open_meteo_url", _fake_fetch_url)

    date_str = (datetime.now(tz=timezone.utc) - timedelta(days=days_ago)).strftime(
        "%Y-%m-%d"
    )
    _p, _t, _h, _ts, meta = _fetch_open_meteo(_VLA_LAT, _VLA_LON, date_str, date_str)
    assert called_urls == [_OM_ARCHIVE_URL, _OM_FORECAST_URL]
    assert meta["endpoint"] == _OM_FORECAST_URL


@pytest.mark.parametrize("days_ago", [3, 10])
def test_fetch_open_meteo_old_archive_does_not_retry_forecast(
    monkeypatch: pytest.MonkeyPatch, days_ago: int
) -> None:
    """Dates older than 2 days do not retry _OM_FORECAST_URL on _NoPressureLevelData."""
    import tipopac.atmosphere as atm_mod
    from tipopac.atmosphere import (
        _OM_ARCHIVE_URL,
        _VLA_LAT,
        _VLA_LON,
        _NoPressureLevelData,
        _fetch_open_meteo,
    )

    called_urls: list[str] = []

    def _fake_fetch_url(lat, lon, date_start, date_end, url):
        called_urls.append(url)
        raise _NoPressureLevelData("no archive data")

    monkeypatch.setattr(atm_mod, "_fetch_open_meteo_url", _fake_fetch_url)

    date_str = (datetime.now(tz=timezone.utc) - timedelta(days=days_ago)).strftime(
        "%Y-%m-%d"
    )
    with pytest.raises(_NoPressureLevelData):
        _fetch_open_meteo(_VLA_LAT, _VLA_LON, date_str, date_str)
    assert called_urls == [_OM_ARCHIVE_URL]


def test_fetch_open_meteo_today_does_not_retry_forecast_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Today (UTC) already uses _OM_FORECAST_URL; _NoPressureLevelData does not retry."""
    import tipopac.atmosphere as atm_mod
    from tipopac.atmosphere import (
        _OM_FORECAST_URL,
        _VLA_LAT,
        _VLA_LON,
        _NoPressureLevelData,
        _fetch_open_meteo,
    )

    called_urls: list[str] = []

    def _fake_fetch_url(lat, lon, date_start, date_end, url):
        called_urls.append(url)
        raise _NoPressureLevelData("no forecast data")

    monkeypatch.setattr(atm_mod, "_fetch_open_meteo_url", _fake_fetch_url)

    today_str = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    with pytest.raises(_NoPressureLevelData):
        _fetch_open_meteo(_VLA_LAT, _VLA_LON, today_str, today_str)
    assert called_urls == [_OM_FORECAST_URL]


def test_om_endpoint_uses_archive_before_today() -> None:
    from tipopac.atmosphere import _OM_ARCHIVE_URL, _OM_FORECAST_URL, _om_endpoint

    now = datetime.now(tz=timezone.utc)
    assert _om_endpoint(now.strftime("%Y-%m-%d")) == _OM_FORECAST_URL
    for days in (1, 11, 90):
        date = (now - timedelta(days=days)).strftime("%Y-%m-%d")
        assert _om_endpoint(date) == _OM_ARCHIVE_URL


@pytest.mark.network
def test_fetch_cloud_cover_live() -> None:
    from tipopac.atmosphere import _VLA_LAT, _VLA_LON, _fetch_cloud_cover

    date_str = (datetime.now(tz=timezone.utc) - timedelta(days=90)).strftime("%Y-%m-%d")
    hour_unix_s, cover, meta = _fetch_cloud_cover(
        _VLA_LAT, _VLA_LON, date_str, date_str
    )
    assert cover.shape == (hour_unix_s.size, 4)
    assert np.nanmax(cover) <= 1.0
    assert meta["model"] == "gfs_global"


# ---------------------------------------------------------------------------
# Phase 6.4: partial-day recent-archive fallback (upper-air & cloud cover)
# ---------------------------------------------------------------------------


def _make_recent_ds(days_ago: int, hour_utc: int = 20) -> tuple[xr.Dataset, float, str]:
    """Return a 1-scan dataset at ``days_ago`` UTC date and ``hour_utc``:00Z."""
    ds = _make_fitted_ds(n_scan=1, freqs_Hz=[22.2e9])
    target_dt = datetime.now(tz=timezone.utc).replace(
        hour=hour_utc, minute=0, second=0, microsecond=0
    ) - timedelta(days=days_ago)
    t_unix = target_dt.timestamp()
    t_mjd_s = t_unix + _MJD_UNIX_EPOCH * 86400.0
    ds = ds.assign_coords(
        scan_time_start=(("scan",), np.array([t_mjd_s], dtype=np.float64)),
        scan_time_end=(("scan",), np.array([t_mjd_s + 90.0], dtype=np.float64)),
    )
    return ds, t_unix, target_dt.strftime("%Y-%m-%d")


def test_attach_profile_partial_day_recent_archive_retries_forecast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial-day recent archive (morning finite, evening scan NaN) retries /v1/forecast."""
    import astropy.units as u

    import tipopac.atmosphere as atm_mod
    from tipopac.atmosphere import _OM_ARCHIVE_URL, _OM_FORECAST_URL

    ds, t_scan_unix, _date_str = _make_recent_ds(days_ago=1, hour_utc=20)
    hour_unix_s = np.array([t_scan_unix - 12 * 3600.0, t_scan_unix])
    called_urls: list[str] = []

    def _fake_fetch_url(lat, lon, date_start, date_end, url):
        called_urls.append(url)
        pressure = np.array([900.0, 500.0]) * u.hPa
        if url == _OM_ARCHIVE_URL:
            # Morning (hour 0) finite, evening scan (hour 1) all-NaN -> passes
            # np.any(np.isfinite) in _fetch_open_meteo_url, fails per-scan check.
            temperature = np.array([[280.0, 240.0], [np.nan, np.nan]]) * u.K
            h2o_vmr = (
                np.array([[1e-3, 1e-5], [np.nan, np.nan]]) * u.dimensionless_unscaled
            )
        else:
            temperature = np.array([[280.0, 240.0], [285.0, 245.0]]) * u.K
            h2o_vmr = (
                np.array([[1e-3, 1e-5], [1.2e-3, 1.5e-5]]) * u.dimensionless_unscaled
            )
        return pressure, temperature, h2o_vmr, hour_unix_s, {"endpoint": url}

    monkeypatch.setattr(atm_mod, "_fetch_open_meteo_url", _fake_fetch_url)

    attach_profile(ds, source="open-meteo", afgl_climatology="midlatitude_winter")

    assert called_urls == [_OM_ARCHIVE_URL, _OM_FORECAST_URL]
    assert ds.attrs["atm_profile_source"] == "open_meteo"
    assert json.loads(ds.attrs["open_meteo_query"])["endpoint"] == _OM_FORECAST_URL
    p_Pa = ds["atm_pressure"].values[0]
    keep = np.isfinite(p_Pa)
    assert np.all(np.isfinite(ds["atm_temperature"].values[0][keep]))
    assert np.all(np.isfinite(ds["atm_h2o_vmr"].values[0][keep]))


def test_attach_profile_partial_day_old_archive_falls_back_to_afgl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial-day archive NaN older than 2 days does not retry /v1/forecast."""
    import astropy.units as u

    import tipopac.atmosphere as atm_mod
    from tipopac.atmosphere import _OM_ARCHIVE_URL

    ds, t_scan_unix, _date_str = _make_recent_ds(days_ago=10, hour_utc=20)
    hour_unix_s = np.array([t_scan_unix - 12 * 3600.0, t_scan_unix])
    called_urls: list[str] = []

    def _fake_fetch_url(lat, lon, date_start, date_end, url):
        called_urls.append(url)
        pressure = np.array([800.0, 500.0]) * u.hPa
        temperature = np.array([[280.0, 240.0], [np.nan, np.nan]]) * u.K
        h2o_vmr = np.array([[1e-3, 1e-5], [np.nan, np.nan]]) * u.dimensionless_unscaled
        return pressure, temperature, h2o_vmr, hour_unix_s, {"endpoint": url}

    monkeypatch.setattr(atm_mod, "_fetch_open_meteo_url", _fake_fetch_url)

    attach_profile(ds, source="open-meteo", afgl_climatology="midlatitude_winter")

    assert called_urls == [_OM_ARCHIVE_URL]
    assert ds.attrs["atm_profile_source"] == "afgl_midlatitude_winter"
    assert "open_meteo_query" not in ds.attrs


def test_attach_profile_partial_day_recent_archive_forecast_failure_falls_back_to_afgl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the forecast fallback on a recent partial-day archive also fails, fall back to AFGL."""
    import astropy.units as u

    import tipopac.atmosphere as atm_mod
    from tipopac.atmosphere import _OM_ARCHIVE_URL, _OM_FORECAST_URL

    ds, t_scan_unix, _date_str = _make_recent_ds(days_ago=1, hour_utc=20)
    hour_unix_s = np.array([t_scan_unix - 12 * 3600.0, t_scan_unix])
    called_urls: list[str] = []

    def _fake_fetch_url(lat, lon, date_start, date_end, url):
        called_urls.append(url)
        if url == _OM_ARCHIVE_URL:
            pressure = np.array([800.0, 500.0]) * u.hPa
            temperature = np.array([[280.0, 240.0], [np.nan, np.nan]]) * u.K
            h2o_vmr = (
                np.array([[1e-3, 1e-5], [np.nan, np.nan]]) * u.dimensionless_unscaled
            )
            return pressure, temperature, h2o_vmr, hour_unix_s, {"endpoint": url}
        raise RuntimeError("forecast unreachable")

    monkeypatch.setattr(atm_mod, "_fetch_open_meteo_url", _fake_fetch_url)

    attach_profile(ds, source="open-meteo", afgl_climatology="midlatitude_winter")

    assert called_urls == [_OM_ARCHIVE_URL, _OM_FORECAST_URL]
    assert ds.attrs["atm_profile_source"] == "afgl_midlatitude_winter"
    assert "open_meteo_query" not in ds.attrs


@pytest.mark.parametrize("archive_mode", ["error", "all_nan"])
def test_fetch_cloud_cover_recent_archive_retries_forecast(
    monkeypatch: pytest.MonkeyPatch, archive_mode: str
) -> None:
    """Recent archive cloud-cover error or all-NaN retries _OM_FORECAST_URL once."""
    import tipopac.atmosphere as atm_mod
    from tipopac.atmosphere import (
        _OM_ARCHIVE_URL,
        _OM_FORECAST_URL,
        _VLA_LAT,
        _VLA_LON,
    )

    called_urls: list[str] = []
    hour_unix_s = np.array([1000.0, 4600.0])

    def _fake_cloud_url(lat, lon, date_start, date_end, url):
        called_urls.append(url)
        if url == _OM_ARCHIVE_URL:
            if archive_mode == "error":
                raise RuntimeError("archive lag")
            return hour_unix_s, np.full((2, 4), np.nan), {"endpoint": url}
        return (
            hour_unix_s,
            np.array([[0.2, 0.1, 0.1, 0.0], [0.4, 0.2, 0.2, 0.1]]),
            {"endpoint": url},
        )

    monkeypatch.setattr(atm_mod, "_fetch_cloud_cover", _REAL_FETCH_CLOUD_COVER)
    monkeypatch.setattr(atm_mod, "_fetch_cloud_cover_url", _fake_cloud_url)

    date_str = (datetime.now(tz=timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
    _ts, cover, meta = atm_mod._fetch_cloud_cover(
        _VLA_LAT, _VLA_LON, date_str, date_str
    )
    assert called_urls == [_OM_ARCHIVE_URL, _OM_FORECAST_URL]
    assert meta["endpoint"] == _OM_FORECAST_URL
    assert np.all(np.isfinite(cover))


def test_fetch_cloud_cover_old_archive_failure_does_not_retry_forecast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Archive cloud-cover error older than 2 days does not retry /v1/forecast."""
    import tipopac.atmosphere as atm_mod
    from tipopac.atmosphere import _OM_ARCHIVE_URL, _VLA_LAT, _VLA_LON

    called_urls: list[str] = []

    def _fake_cloud_url(lat, lon, date_start, date_end, url):
        called_urls.append(url)
        raise RuntimeError("archive down")

    monkeypatch.setattr(atm_mod, "_fetch_cloud_cover", _REAL_FETCH_CLOUD_COVER)
    monkeypatch.setattr(atm_mod, "_fetch_cloud_cover_url", _fake_cloud_url)

    date_str = (datetime.now(tz=timezone.utc) - timedelta(days=10)).strftime("%Y-%m-%d")
    with pytest.raises(RuntimeError, match="archive down"):
        atm_mod._fetch_cloud_cover(_VLA_LAT, _VLA_LON, date_str, date_str)
    assert called_urls == [_OM_ARCHIVE_URL]


def test_attach_profile_cloud_cover_partial_day_recent_archive_retries_forecast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial-day recent archive cloud cover (NaN at scan hour) retries /v1/forecast."""
    import astropy.units as u

    import tipopac.atmosphere as atm_mod
    from tipopac.atmosphere import _OM_ARCHIVE_URL, _OM_FORECAST_URL

    ds, t_scan_unix, _date_str = _make_recent_ds(days_ago=1, hour_utc=20)
    hour_unix_s = np.array([t_scan_unix - 12 * 3600.0, t_scan_unix])
    cloud_urls: list[str] = []

    def _fake_om_fetch(lat, lon, date_start, date_end):
        return (
            np.array([800.0, 500.0]) * u.hPa,
            np.array([[280.0, 240.0], [285.0, 245.0]]) * u.K,
            np.array([[1e-3, 1e-5], [1.2e-3, 1.5e-5]]) * u.dimensionless_unscaled,
            hour_unix_s,
            {"endpoint": _OM_FORECAST_URL},
        )

    def _fake_cloud_url(lat, lon, date_start, date_end, url):
        cloud_urls.append(url)
        if url == _OM_ARCHIVE_URL:
            # Morning finite, evening scan hour NaN.
            cover = np.array([[0.3, 0.1, 0.2, 0.0], [np.nan, np.nan, np.nan, np.nan]])
        else:
            cover = np.array([[0.3, 0.1, 0.2, 0.0], [0.7, 0.2, 0.5, 0.1]])
        return hour_unix_s, cover, {"endpoint": url, "model": "gfs_global"}

    monkeypatch.setattr(atm_mod, "_fetch_open_meteo", _fake_om_fetch)
    monkeypatch.setattr(atm_mod, "_fetch_cloud_cover", _REAL_FETCH_CLOUD_COVER)
    monkeypatch.setattr(atm_mod, "_fetch_cloud_cover_url", _fake_cloud_url)

    attach_profile(ds, source="open-meteo")

    assert cloud_urls == [_OM_ARCHIVE_URL, _OM_FORECAST_URL]
    np.testing.assert_allclose(ds["cloud_cover"].values[0], [0.7, 0.2, 0.5, 0.1])
    assert json.loads(ds.attrs["cloud_cover_query"])["endpoint"] == _OM_FORECAST_URL
