"""Atmospheric opacity model: am + open-meteo or AFGL fallback (design.md §7).

Public entry point
------------------
``attach_profile(ds, *, source, afgl_climatology, …)``
    The single network-touching stage. Runs open-meteo once (full hourly
    grid for the observation date range, topped with AFGL levels up to
    1 hPa) or builds an AFGL profile, picks
    the closest hour per scan, clips at each scan's own surface pressure,
    and writes ``atm_pressure``, ``atm_temperature``, ``atm_h2o_vmr``, and
    ``surface_pressure_hPa(scan,)`` to *ds*. Provenance lands in
    ``ds.attrs`` (``atm_profile_source``, ``open_meteo_query``).
"""

from __future__ import annotations

import json
import logging
import time
import warnings
from datetime import date, datetime, timezone
from typing import Any

import astropy.units as u
import numpy as np
import xarray as xr

from tipopac.timeutils import mjd_s_to_unix_s as _mjd_s_to_unix_s

__all__ = ["attach_profile"]


class _NoPressureLevelData(RuntimeError):
    """open-meteo response was structurally valid but carried no upper-air data.

    Raised when no pressure-level variables in the response have non-NaN
    values — usually because the requested date predates the gfs_hrrr
    pressure-level archive (≈ 2021-03-23). Deterministic, so the
    :func:`attach_profile` retry loop should *not* retry on this; it bails
    straight to AFGL.
    """


_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# VLA site constants
# ---------------------------------------------------------------------------

_VLA_LAT: float = 34.0784  # degrees N
_VLA_LON: float = -107.6177  # degrees E
# Fallback when no scan has a finite weather_P sample (~794 hPa for the VLA
# site at ~2115 m altitude).
_VLA_DEFAULT_SURFACE_P_hPa: float = 794.0

# ---------------------------------------------------------------------------
# open-meteo configuration
# ---------------------------------------------------------------------------

_OM_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
# Historical archive of past *forecast* runs (not ERA5 reanalysis). The
# regular `archive-api` ERA5 endpoint does not expose pressure-level
# (upper-air) variables — units come back as "undefined" and all values are
# null. Past forecasts from gfs_hrrr include pressure-level data for dates
# >= ~2021-03-23.
_OM_ARCHIVE_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
_OM_MODEL = "gfs_hrrr"
_OM_TIMEOUT_S = 15.0
# Earliest date with pressure-level data in the gfs_hrrr historical-forecast
# archive (empirical lower bound, no authoritative reference). Observations
# starting before this are routed to AFGL without an HTTP round-trip.
_OM_HRRR_ARCHIVE_START = "2021-03-23"
# The historical-forecast archive can lag 1–2 days behind UTC today while
# /v1/forecast still serves recent gfs_hrrr runs; retry once against forecast
# on _NoPressureLevelData within this window.
_OM_RECENT_ARCHIVE_FALLBACK_DAYS: int = 2

_OM_PRESSURE_LEVELS: list[int] = list(range(825, 75, -25))
_OM_CLOUD_MODEL = "gfs_global"
CLOUD_LAYERS: tuple[str, ...] = ("total", "low", "mid", "high")
_AFGL_STITCH_TOP_hPa: float = 1.0

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def attach_profile(
    ds: xr.Dataset,
    *,
    source: str = "open-meteo",
    afgl_climatology: str = "auto",
    retry_delays_s: tuple[float, ...] = (5.0, 15.0, 45.0),
) -> None:
    """Fetch the atmospheric profile once and attach it to *ds*.

    Adds data vars ``atm_pressure(scan, atm_level)``, ``atm_temperature(
    scan, atm_level)``, ``atm_h2o_vmr(scan, atm_level)``,
    ``surface_pressure_hPa(scan,)`` (omitted when no scan has finite
    weather_P) and attrs ``atm_profile_source``, ``open_meteo_query``.

    Behaviour:

    * ``source="open-meteo"`` issues **one** HTTP call covering the full
      observation date range. The closest hourly slice is picked per
      scan. Retries the HTTP call on transient failures, waiting
      ``retry_delays_s`` between attempts (default 5, 15 and 45 s); on
      deterministic failure (``_NoPressureLevelData``) bails to AFGL
      immediately. If the observation starts before
      ``_OM_HRRR_ARCHIVE_START`` (the gfs_hrrr pressure-level archive
      lower bound), the network call is skipped and AFGL is used.
    * ``source="afgl"`` skips the network call entirely.
    * ``afgl_climatology="auto"`` resolves to summer/winter from the
      observation's median month.
    * The open-meteo profile is topped with that climatology's levels
      above the highest returned level, up to ``_AFGL_STITCH_TOP_hPa``.

    The surface clip is applied per scan: index 0 of ``atm_level`` is
    each scan's own surface, increasing index moves up in altitude.
    Scans whose clip lands one level shorter than the longest get
    trailing NaN padding. Scans without a finite ``surface_pressure_hPa``
    fall back to the cross-scan median; if no scan has WEATHER data, to
    the VLA site default (~794 hPa).
    """
    if source not in ("open-meteo", "afgl"):
        raise ValueError(f"unknown atmospheric profile source: {source!r}")

    scan_starts = ds.coords["scan_time_start"].values  # (scan,), MJD seconds
    scan_ends = ds.coords["scan_time_end"].values

    median_obs_time_mjd_s = float(np.nanmedian(scan_starts))
    if afgl_climatology == "auto":
        afgl_climatology = _pick_climatology_for_date(median_obs_time_mjd_s)

    surface_pressures_hPa = _compute_surface_pressure(ds)
    per_scan_surface_hPa = _resolve_per_scan_surface_hPa(surface_pressures_hPa)

    open_meteo_query: dict | None = None
    used_source: str | None = None
    pressure_per_scan: u.Quantity | None = None
    temperature_per_scan: u.Quantity | None = None
    h2o_vmr_per_scan: u.Quantity | None = None

    if source == "open-meteo":
        date_start, date_end = _utc_date_range(scan_starts, scan_ends)
        if date_start >= _OM_HRRR_ARCHIVE_START:
            _attach_cloud_cover(ds, scan_starts, date_start, date_end)
        if date_start < _OM_HRRR_ARCHIVE_START:
            _log.warning(
                "observation start %s predates open-meteo gfs_hrrr "
                "pressure-level archive (%s); using AFGL %r without HTTP request",
                date_start,
                _OM_HRRR_ARCHIVE_START,
                afgl_climatology,
            )
        else:
            last_exc: Exception | None = None
            fetched = None
            for attempt, delay in enumerate((0.0,) + retry_delays_s):
                if delay > 0:
                    _log.info(
                        "open-meteo attempt %d/%d after %.0fs backoff",
                        attempt + 1,
                        len(retry_delays_s) + 1,
                        delay,
                    )
                    time.sleep(delay)
                try:
                    fetched = _fetch_open_meteo(
                        _VLA_LAT, _VLA_LON, date_start, date_end
                    )
                    break
                except _NoPressureLevelData as exc:
                    _log.warning(
                        "open-meteo has no upper-air data for this date range "
                        "(%s); falling back to AFGL %r",
                        exc,
                        afgl_climatology,
                    )
                    last_exc = exc
                    break
                except Exception as exc:
                    last_exc = exc
                    _log.warning("open-meteo attempt %d failed: %s", attempt + 1, exc)
            else:
                _log.warning(
                    "open-meteo exhausted %d attempts; falling back to AFGL %r (last: %s)",
                    len(retry_delays_s) + 1,
                    afgl_climatology,
                    last_exc,
                )
            if fetched is not None:
                p_grid, t_grid, h_grid, hour_unix_s, fetched_query = fetched
                try:
                    (
                        pressure_per_scan,
                        temperature_per_scan,
                        h2o_vmr_per_scan,
                    ) = _process_open_meteo_grid(
                        p_grid,
                        t_grid,
                        h_grid,
                        hour_unix_s,
                        scan_starts,
                        per_scan_surface_hPa,
                        afgl_climatology,
                    )
                except _NoPressureLevelData as exc:
                    if _is_recent_archive(fetched_query.get("endpoint"), date_end):
                        _log.info(
                            "open-meteo archive has no finite upper-air levels "
                            "for one or more scan hours on recent date %s (%s); "
                            "retrying against forecast endpoint",
                            date_end,
                            exc,
                        )
                        try:
                            fetched_fc = _fetch_open_meteo_url(
                                _VLA_LAT,
                                _VLA_LON,
                                date_start,
                                date_end,
                                _OM_FORECAST_URL,
                            )
                        except Exception as fc_exc:
                            _log.warning(
                                "open-meteo forecast fallback failed (%s); "
                                "falling back to AFGL %r",
                                fc_exc,
                                afgl_climatology,
                            )
                        else:
                            (
                                p_fc,
                                t_fc,
                                h_fc,
                                hour_fc,
                                fetched_query_fc,
                            ) = fetched_fc
                            try:
                                (
                                    pressure_per_scan,
                                    temperature_per_scan,
                                    h2o_vmr_per_scan,
                                ) = _process_open_meteo_grid(
                                    p_fc,
                                    t_fc,
                                    h_fc,
                                    hour_fc,
                                    scan_starts,
                                    per_scan_surface_hPa,
                                    afgl_climatology,
                                )
                            except _NoPressureLevelData as fc_exc:
                                _log.warning(
                                    "open-meteo forecast fallback also has no "
                                    "finite upper-air levels for one or more "
                                    "scan hours (%s); falling back to AFGL %r",
                                    fc_exc,
                                    afgl_climatology,
                                )
                            else:
                                open_meteo_query = fetched_query_fc
                                used_source = "open_meteo"
                    else:
                        _log.warning(
                            "open-meteo has no finite upper-air levels for one or "
                            "more scan hours (%s); falling back to AFGL %r",
                            exc,
                            afgl_climatology,
                        )
                else:
                    open_meteo_query = fetched_query
                    used_source = "open_meteo"

    if used_source is None:
        (
            pressure_per_scan,
            temperature_per_scan,
            h2o_vmr_per_scan,
        ) = _afgl_profile_per_scan(afgl_climatology, per_scan_surface_hPa)
        used_source = f"afgl_{afgl_climatology}"

    assert pressure_per_scan is not None
    assert temperature_per_scan is not None
    assert h2o_vmr_per_scan is not None

    ds["atm_pressure"] = (
        ("scan", "atm_level"),
        pressure_per_scan.to(u.Pa).value.astype(np.float64),
    )
    ds["atm_temperature"] = (
        ("scan", "atm_level"),
        temperature_per_scan.to(u.K).value.astype(np.float32),
    )
    ds["atm_h2o_vmr"] = (
        ("scan", "atm_level"),
        np.asarray(h2o_vmr_per_scan.value, dtype=np.float32),
    )
    ds.attrs["atm_profile_source"] = used_source
    if open_meteo_query is not None:
        ds.attrs["open_meteo_query"] = json.dumps(open_meteo_query, default=str)
    if np.any(np.isfinite(surface_pressures_hPa)):
        ds["surface_pressure_hPa"] = (("scan",), surface_pressures_hPa)


def _compute_surface_pressure(ds: xr.Dataset) -> np.ndarray:
    """Return the per-scan median weather_P sample in hPa (NaN where missing)."""
    if "weather_P" not in ds.data_vars:
        return np.full(int(ds.sizes["scan"]), np.nan, dtype=np.float64)
    # Weather is station-level: skipna over the time pad, no flag masking. An
    # all-NaN scan medians to NaN; suppress the benign warning, matching the
    # prior finite-sample loop.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median_Pa = ds["weather_P"].median("time", skipna=True).values
    return median_Pa.astype(np.float64) / 100.0


def _utc_date_range(
    scan_starts_mjd_s: np.ndarray, scan_ends_mjd_s: np.ndarray
) -> tuple[str, str]:
    """UTC date span covering all scans, as ``("YYYY-MM-DD", "YYYY-MM-DD")``."""
    t_min = float(np.nanmin(scan_starts_mjd_s))
    t_max = float(np.nanmax(scan_ends_mjd_s))
    dt_min = datetime.fromtimestamp(_mjd_s_to_unix_s(t_min), tz=timezone.utc)
    dt_max = datetime.fromtimestamp(_mjd_s_to_unix_s(t_max), tz=timezone.utc)
    return dt_min.strftime("%Y-%m-%d"), dt_max.strftime("%Y-%m-%d")


def _nearest_hour_idx(
    hour_unix_s: np.ndarray, scan_starts_mjd_s: np.ndarray
) -> np.ndarray:
    """Index of the hourly slice closest to each scan start."""
    scan_unix_s = _mjd_s_to_unix_s(scan_starts_mjd_s)
    return np.argmin(np.abs(scan_unix_s[:, None] - hour_unix_s[None, :]), axis=1)


def _attach_cloud_cover(
    ds: xr.Dataset, scan_starts_mjd_s: np.ndarray, date_start: str, date_end: str
) -> None:
    """Write GFS ``cloud_cover(scan, cloud_layer)``; log and skip on failure."""
    try:
        hour_unix_s, cover, meta = _fetch_cloud_cover(
            _VLA_LAT, _VLA_LON, date_start, date_end
        )
    except Exception as exc:
        _log.warning("GFS cloud-cover fetch failed; no cloud_cover written: %s", exc)
        return
    idx = _nearest_hour_idx(hour_unix_s, scan_starts_mjd_s)
    scan_cover = cover[idx]
    if not np.all(np.isfinite(scan_cover)) and _is_recent_archive(
        meta.get("endpoint"), date_end
    ):
        _log.info(
            "GFS archive cloud-cover has NaN at one or more scan hours for "
            "recent date %s; retrying against forecast endpoint",
            date_end,
        )
        try:
            fc_hour_unix_s, fc_cover, fc_meta = _fetch_cloud_cover_url(
                _VLA_LAT, _VLA_LON, date_start, date_end, _OM_FORECAST_URL
            )
        except Exception as exc:
            _log.warning(
                "GFS cloud-cover forecast fallback failed (%s); keeping archive data",
                exc,
            )
        else:
            fc_idx = _nearest_hour_idx(fc_hour_unix_s, scan_starts_mjd_s)
            fc_scan_cover = fc_cover[fc_idx]
            if np.isfinite(fc_scan_cover).sum() > np.isfinite(scan_cover).sum():
                scan_cover = fc_scan_cover
                meta = fc_meta
    ds.coords["cloud_layer"] = list(CLOUD_LAYERS)
    ds["cloud_cover"] = (("scan", "cloud_layer"), scan_cover.astype(np.float32))
    ds.attrs["cloud_cover_query"] = json.dumps(meta, default=str)


def _process_open_meteo_grid(
    p_grid: u.Quantity,
    t_grid: u.Quantity,
    h_grid: u.Quantity,
    hour_unix_s: np.ndarray,
    scan_starts: np.ndarray,
    per_scan_surface_hPa: np.ndarray,
    afgl_climatology: str,
) -> tuple[u.Quantity, u.Quantity, u.Quantity]:
    """Validate per-scan finiteness, stitch AFGL upper levels, and clip per scan."""
    _require_finite_open_meteo_per_scan(t_grid, h_grid, hour_unix_s, scan_starts)
    p_grid, t_grid, h_grid = _stitch_afgl_upper(
        p_grid, t_grid, h_grid, afgl_climatology
    )
    return _pick_hourly_per_scan_and_clip(
        p_grid,
        t_grid,
        h_grid,
        hour_unix_s,
        scan_starts,
        per_scan_surface_hPa,
    )


def _require_finite_open_meteo_per_scan(
    t_grid: u.Quantity,
    h_grid: u.Quantity,
    hour_unix_s: np.ndarray,
    scan_starts_mjd_s: np.ndarray,
) -> None:
    """Verify every scan's selected hour has ≥ 1 finite (T, H₂O) Open-Meteo level.

    Must run *before* :func:`_stitch_afgl_upper` so an all-NaN Open-Meteo hour
    cannot silently survive as a stratosphere-only AFGL-topped profile.
    """
    hour_idx = _nearest_hour_idx(hour_unix_s, scan_starts_mjd_s)
    t_K = t_grid.to(u.K).value
    h_vmr = np.asarray(h_grid.value)
    for scan_i, h_i in enumerate(hour_idx):
        finite = np.isfinite(t_K[h_i]) & np.isfinite(h_vmr[h_i])
        if not np.any(finite):
            raise _NoPressureLevelData(
                f"no finite open-meteo pressure levels for scan index {scan_i} "
                f"(hour index {int(h_i)})"
            )


def _pick_hourly_per_scan_and_clip(
    p_grid: u.Quantity,
    t_grid: u.Quantity,
    h_grid: u.Quantity,
    hour_unix_s: np.ndarray,
    scan_starts_mjd_s: np.ndarray,
    surface_pressures_hPa: np.ndarray,
) -> tuple[u.Quantity, u.Quantity, u.Quantity]:
    """Pick closest hourly slice per scan, then apply each scan's own surface clip.

    ``p_grid`` is (n_level,); ``t_grid``, ``h_grid`` are (n_hour, n_level).
    ``surface_pressures_hPa`` is (n_scan,) of finite floats (NaN already
    resolved by the caller). Levels that are NaN at a scan's chosen hour are
    dropped before clipping; raises :class:`_NoPressureLevelData` if no finite
    levels remain. Returns three per-scan arrays NaN-padded at the trailing
    edge to a common ``n_level'`` (= max clipped length); index 0 is each
    scan's own surface, increasing index moves up in altitude.
    """
    hour_idx = _nearest_hour_idx(hour_unix_s, scan_starts_mjd_s)

    n_scan = hour_idx.size
    p_hPa = p_grid.to(u.hPa).value
    t_K = t_grid.to(u.K).value  # (n_hour, n_level)
    h_vmr = np.asarray(h_grid.value)  # (n_hour, n_level)

    p_rows: list[np.ndarray] = []
    t_rows: list[np.ndarray] = []
    h_rows: list[np.ndarray] = []
    for i in range(n_scan):
        h_i = int(hour_idx[i])
        finite = np.isfinite(p_hPa) & np.isfinite(t_K[h_i]) & np.isfinite(h_vmr[h_i])
        if not np.any(finite):
            raise _NoPressureLevelData(
                f"no finite pressure levels for scan index {i} (hour index {h_i})"
            )
        p_valid = p_hPa[finite] * u.hPa
        t_valid = t_K[h_i, finite] * u.K
        h_valid = h_vmr[h_i, finite] * u.dimensionless_unscaled
        p_q_i = float(surface_pressures_hPa[i]) * u.hPa
        p_rows.append(
            _clip_or_fallback(p_valid, p_valid, p_q_i, "pressure").to(u.Pa).value
        )
        t_rows.append(
            _clip_or_fallback(t_valid, p_valid, p_q_i, "temperature").to(u.K).value
        )
        h_rows.append(
            np.asarray(_clip_or_fallback(h_valid, p_valid, p_q_i, "h2o_vmr").value)
        )

    return (
        _pad_rows_to_max(p_rows) * u.Pa,
        _pad_rows_to_max(t_rows) * u.K,
        _pad_rows_to_max(h_rows) * u.dimensionless_unscaled,
    )


def _clip_or_fallback(
    values: u.Quantity,
    pressure: u.Quantity,
    pressure_base: u.Quantity,
    label: str,
) -> u.Quantity:
    """``amwrap.interp_by_pressure`` with graceful out-of-range fallback.

    Returns the unclipped values when ``pressure_base`` is outside the data
    range — matches the prior single-clip behaviour at atmosphere.py:350-358.
    """
    import amwrap as _amwrap

    try:
        return _amwrap.interp_by_pressure(values, pressure, pressure_base)
    except ValueError as exc:
        _log.debug(
            "%s profile not clipped: surface_pressure %.1f hPa outside "
            "bounds [%.1f, %.1f] hPa (%s)",
            label,
            pressure_base.to(u.hPa).value,
            pressure.to(u.hPa).value.min(),
            pressure.to(u.hPa).value.max(),
            exc,
        )
        return values


def _pad_rows_to_max(rows: list[np.ndarray]) -> np.ndarray:
    """Stack 1-D rows into ``(n_row, max_len)`` with trailing NaN padding."""
    L = max(r.size for r in rows)
    out = np.full((len(rows), L), np.nan, dtype=np.float64)
    for i, r in enumerate(rows):
        out[i, : r.size] = r
    return out


def _resolve_per_scan_surface_hPa(
    surface_pressures_hPa: np.ndarray,
) -> np.ndarray:
    """Return finite per-scan surface pressures in hPa.

    NaN entries fall back to the cross-scan median; if no scan has a finite
    sample, all fall back to the VLA site default.
    """
    out = np.asarray(surface_pressures_hPa, dtype=np.float64).copy()
    finite = out[np.isfinite(out)]
    if finite.size == 0:
        out[:] = _VLA_DEFAULT_SURFACE_P_hPa
    else:
        out[~np.isfinite(out)] = float(np.median(finite))
    return out


def _pick_climatology_for_date(obs_time_mjd_s: float) -> str:
    """Return midlatitude_summer / midlatitude_winter based on N-hemisphere month.

    Apr–Sep → midlatitude_summer; Oct–Mar → midlatitude_winter.
    VLA (34° N) is well into the northern mid-latitudes so this is unambiguous.
    """
    obs_dt = datetime.fromtimestamp(_mjd_s_to_unix_s(obs_time_mjd_s), tz=timezone.utc)
    return "midlatitude_summer" if 4 <= obs_dt.month <= 9 else "midlatitude_winter"


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _is_recent_archive(url: str | None, date_end: str) -> bool:
    """True if *url* is the archive endpoint and *date_end* is within the lag window."""
    if url != _OM_ARCHIVE_URL:
        return False
    today_utc = datetime.now(tz=timezone.utc).date()
    return (
        today_utc - date.fromisoformat(date_end)
    ).days <= _OM_RECENT_ARCHIVE_FALLBACK_DAYS


def _fetch_open_meteo(
    lat: float,
    lon: float,
    date_start: str,
    date_end: str,
) -> tuple[u.Quantity, u.Quantity, u.Quantity, np.ndarray, dict]:
    """Fetch the full hourly vertical-profile grid from open-meteo.

    Returns
    -------
    pressure : Quantity, shape (n_level,)
        Pressure levels (hPa) actually returned for this location — open-
        meteo omits levels below the station surface (e.g. 1000 hPa at
        the VLA's ~2115 m altitude).
    temperature : Quantity, shape (n_hour, n_level)
        Hourly temperature profiles (K). Individual hours may be NaN when a
        level is partially populated; per-scan picking filters them.
    h2o_vmr : Quantity, shape (n_hour, n_level)
        Hourly H₂O volume mixing ratio (dimensionless).
    hour_unix_s : ndarray, shape (n_hour,)
        UTC Unix-second timestamps for each hourly profile; used by the
        caller to pick the closest hour per scan.
    query_meta : dict
        ``(lat, lon, date_start, date_end, endpoint, model)`` — provenance
        recorded on the dataset.

    If the historical-forecast archive returns no upper-air data for a recent
    observation (``date_end`` within ``_OM_RECENT_ARCHIVE_FALLBACK_DAYS`` of
    UTC today), retries once against ``_OM_FORECAST_URL`` before raising.
    Raises on HTTP error / timeout (caller falls back to AFGL).
    """
    url = _om_endpoint(date_end)
    try:
        return _fetch_open_meteo_url(lat, lon, date_start, date_end, url)
    except _NoPressureLevelData:
        if _is_recent_archive(url, date_end):
            _log.info(
                "open-meteo archive has no upper-air data yet for recent date "
                "%s; retrying against forecast endpoint",
                date_end,
            )
            return _fetch_open_meteo_url(
                lat, lon, date_start, date_end, _OM_FORECAST_URL
            )
        raise


def _fetch_open_meteo_url(
    lat: float,
    lon: float,
    date_start: str,
    date_end: str,
    url: str,
) -> tuple[u.Quantity, u.Quantity, u.Quantity, np.ndarray, dict]:
    """Fetch the hourly vertical-profile grid from a specific open-meteo *url*."""
    import openmeteo_requests

    # The SDK's `var.PressureLevel()` returns 0 for every variable in the
    # response (at least with the current openmeteo_sdk wire format), so we
    # cannot key by it. Instead pair variables by index — they come back in
    # the same order we requested, alternating (T, RH) per level.
    hourly_pairs: list[tuple[int, str]] = []
    for p in _OM_PRESSURE_LEVELS:
        hourly_pairs.append((p, "temperature"))
        hourly_pairs.append((p, "relative_humidity"))
    hourly_vars = [f"{v}_{p}hPa" for p, v in hourly_pairs]
    params: dict = {
        "latitude": lat,
        "longitude": lon,
        "hourly": hourly_vars,
        "start_date": date_start,
        "end_date": date_end,
        "models": _OM_MODEL,
        "timezone": "UTC",
    }
    query_meta = {
        "lat": lat,
        "lon": lon,
        "date_start": date_start,
        "date_end": date_end,
        "endpoint": url,
        "model": _OM_MODEL,
    }

    client = openmeteo_requests.Client()
    responses = client.weather_api(url, params=params, timeout=_OM_TIMEOUT_S)
    hourly: Any = responses[0].Hourly()
    if hourly is None:
        raise RuntimeError("open-meteo response contained no hourly data")

    n_vars = hourly.VariablesLength()
    if n_vars != len(hourly_pairs):
        raise RuntimeError(
            f"open-meteo returned {n_vars} variables, expected {len(hourly_pairs)}"
        )

    hour_unix_s = np.arange(hourly.Time(), hourly.TimeEnd(), hourly.Interval()).astype(
        np.float64
    )
    n_hour = hour_unix_s.size

    # Collect per-level arrays of shape (n_hour,). Retain any level with at
    # least one finite hour; per-scan filtering drops individual NaN hours
    # when picking each scan's hourly slice.
    temp_by_level: dict[int, np.ndarray] = {}
    rh_by_level: dict[int, np.ndarray] = {}
    for i, (p_level, vname) in enumerate(hourly_pairs):
        var: Any = hourly.Variables(i)
        if var is None:
            continue
        vals = var.ValuesAsNumpy()
        if vals.size < n_hour:
            continue
        vals = vals[:n_hour]
        if not np.any(np.isfinite(vals)):
            continue
        if vname == "temperature":
            temp_by_level[p_level] = vals.astype(np.float64)
        elif vname == "relative_humidity":
            rh_by_level[p_level] = vals.astype(np.float64)

    valid_levels = [
        p
        for p in _OM_PRESSURE_LEVELS
        if p in temp_by_level
        and p in rh_by_level
        and np.any(np.isfinite(temp_by_level[p]) & np.isfinite(rh_by_level[p]))
    ]
    if not valid_levels:
        raise _NoPressureLevelData(
            f"no upper-air data from {_OM_MODEL} for {date_start}..{date_end} "
            f"(endpoint={url})"
        )

    n_level = len(valid_levels)
    pressure_hPa = np.array(valid_levels, dtype=np.float64)
    temperature_C = np.empty((n_hour, n_level), dtype=np.float64)
    rh_frac = np.empty((n_hour, n_level), dtype=np.float64)
    for j, p in enumerate(valid_levels):
        temperature_C[:, j] = temp_by_level[p]
        rh_frac[:, j] = rh_by_level[p] / 100.0

    pressure_q = pressure_hPa * u.hPa
    temperature_q = (temperature_C + 273.15) * u.K
    rh_q = rh_frac * u.dimensionless_unscaled

    import amwrap as _amwrap

    # mixing_ratio_from_relative_humidity broadcasts pressure (n_level,)
    # against T/RH (n_hour, n_level) — astropy handles this elementwise.
    h2o_vmr = _amwrap.mixing_ratio_from_relative_humidity(
        pressure_q[np.newaxis, :], temperature_q, rh_q
    )

    return pressure_q, temperature_q, h2o_vmr, hour_unix_s, query_meta


def _om_endpoint(date_end: str) -> str:
    """Historical-forecast endpoint unless the observation ends today (UTC)."""
    today = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    return _OM_FORECAST_URL if date_end >= today else _OM_ARCHIVE_URL


def _fetch_cloud_cover(
    lat: float, lon: float, date_start: str, date_end: str
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fetch hourly GFS cloud cover as ``(hour_unix_s, cover(n_hour, 4), meta)``.

    If the historical-forecast archive fails or returns no finite data for a
    recent observation (``date_end`` within ``_OM_RECENT_ARCHIVE_FALLBACK_DAYS``
    of UTC today), retries once against ``_OM_FORECAST_URL``.
    """
    url = _om_endpoint(date_end)
    try:
        hour_unix_s, cover, meta = _fetch_cloud_cover_url(
            lat, lon, date_start, date_end, url
        )
    except Exception as exc:
        if _is_recent_archive(url, date_end):
            _log.info(
                "GFS archive cloud-cover fetch failed for recent date %s "
                "(%s); retrying against forecast endpoint",
                date_end,
                exc,
            )
            return _fetch_cloud_cover_url(
                lat, lon, date_start, date_end, _OM_FORECAST_URL
            )
        raise
    if not np.any(np.isfinite(cover)) and _is_recent_archive(url, date_end):
        _log.info(
            "GFS archive cloud-cover has no finite data yet for recent date "
            "%s; retrying against forecast endpoint",
            date_end,
        )
        return _fetch_cloud_cover_url(lat, lon, date_start, date_end, _OM_FORECAST_URL)
    return hour_unix_s, cover, meta


def _fetch_cloud_cover_url(
    lat: float, lon: float, date_start: str, date_end: str, url: str
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fetch hourly GFS cloud cover from a specific open-meteo *url*."""
    import openmeteo_requests

    names = [
        "cloud_cover" if k == "total" else f"cloud_cover_{k}" for k in CLOUD_LAYERS
    ]
    params: dict = {
        "latitude": lat,
        "longitude": lon,
        "hourly": names,
        "start_date": date_start,
        "end_date": date_end,
        "models": _OM_CLOUD_MODEL,
        "timezone": "UTC",
    }
    client = openmeteo_requests.Client()
    responses = client.weather_api(url, params=params, timeout=_OM_TIMEOUT_S)
    hourly: Any = responses[0].Hourly()
    if hourly is None or hourly.VariablesLength() != len(names):
        raise RuntimeError("open-meteo cloud-cover response is incomplete")
    hour_unix_s = np.arange(hourly.Time(), hourly.TimeEnd(), hourly.Interval()).astype(
        np.float64
    )
    n_hour = hour_unix_s.size
    cover = np.stack(
        [hourly.Variables(i).ValuesAsNumpy()[:n_hour] for i in range(len(names))],
        axis=1,
    ).astype(np.float64)
    meta = {
        "lat": lat,
        "lon": lon,
        "date_start": date_start,
        "date_end": date_end,
        "endpoint": url,
        "model": _OM_CLOUD_MODEL,
    }
    return hour_unix_s, cover / 100.0, meta


def _stitch_afgl_upper(
    p_grid: u.Quantity,
    t_grid: u.Quantity,
    h_grid: u.Quantity,
    climatology: str,
) -> tuple[u.Quantity, u.Quantity, u.Quantity]:
    """Append AFGL levels above the open-meteo top, up to ``_AFGL_STITCH_TOP_hPa``."""
    import amwrap as _amwrap

    clim = _amwrap.Climatology(climatology)
    p_afgl = clim.pressure.to_value(u.hPa)
    p_om = p_grid.to_value(u.hPa)
    upper = (p_afgl < p_om.min()) & (p_afgl >= _AFGL_STITCH_TOP_hPa)
    n_hour = t_grid.shape[0]
    t_up = np.broadcast_to(clim.temperature.to_value(u.K)[upper], (n_hour, upper.sum()))
    h_up = np.broadcast_to(
        clim.mixing_ratio["h2o"].to_value("")[upper], (n_hour, upper.sum())
    )
    return (
        np.concatenate([p_om, p_afgl[upper]]) * u.hPa,
        np.concatenate([t_grid.to_value(u.K), t_up], axis=1) * u.K,
        np.concatenate([np.asarray(h_grid.to_value("")), h_up], axis=1)
        * u.dimensionless_unscaled,
    )


def _afgl_profile_per_scan(
    name: str,
    surface_pressures_hPa: np.ndarray,
) -> tuple[u.Quantity, u.Quantity, u.Quantity]:
    """Return per-scan ``(pressure, temperature, h2o_vmr)`` from an AFGL climatology.

    Each scan's profile is clipped at its own surface pressure (finite floats
    only — caller resolves NaN beforehand). AFGL profiles run from sea-level
    (~1018 hPa) up, so the clip drops sub-surface levels and interpolates a
    new lowest level at each scan's surface — without it a high-elevation site
    like the VLA (~794 hPa) gets several mm of phantom sub-surface H₂O.

    Returns three ``(n_scan, n_level)`` Quantities, NaN-padded at the trailing
    end when per-scan clip lengths differ.
    """
    import amwrap as _amwrap

    clim = _amwrap.Climatology(name)
    p_full, t_full, h_full = clim.pressure, clim.temperature, clim.mixing_ratio["h2o"]

    p_rows: list[np.ndarray] = []
    t_rows: list[np.ndarray] = []
    h_rows: list[np.ndarray] = []
    for p_hPa in surface_pressures_hPa:
        p_base = float(p_hPa) * u.hPa
        p_rows.append(
            _clip_or_fallback(p_full, p_full, p_base, "pressure").to(u.Pa).value
        )
        t_rows.append(
            _clip_or_fallback(t_full, p_full, p_base, "temperature").to(u.K).value
        )
        h_rows.append(
            np.asarray(_clip_or_fallback(h_full, p_full, p_base, "h2o_vmr").value)
        )

    return (
        _pad_rows_to_max(p_rows) * u.Pa,
        _pad_rows_to_max(t_rows) * u.K,
        _pad_rows_to_max(h_rows) * u.dimensionless_unscaled,
    )
