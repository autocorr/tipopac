"""Unit tests for tipopac.atmosphere (design.md §7)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import xarray as xr

from tipopac import schema
from tipopac.atmosphere import attach_profile
from tipopac.timeutils import MJD_UNIX_EPOCH as _MJD_UNIX_EPOCH
from tipopac.timeutils import mjd_s_to_unix_s as _mjd_s_to_unix_s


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
        pressure = np.array([800.0, 500.0]) * u.hPa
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
        pressure = np.array([800.0, 500.0]) * u.hPa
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

    assert pressure.size > 0
    assert temperature.shape == (hour_unix_s.size, pressure.size)
    assert h2o_vmr.shape == temperature.shape
    assert (pressure.to(u.hPa).value > 0).all()
    assert (temperature.to(u.K).value > 0).all()
    assert (h2o_vmr.value >= 0).all()
    assert "endpoint" in meta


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
