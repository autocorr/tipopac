"""SDMReader — read a VLA/ALMA Science Data Model into the canonical xarray.Dataset.

Reads DO_SKYDIP tipping scans from `sdmpy` binary and XML tables.
Returns a schema-valid `xr.Dataset` per design.md §4; flag application
(online Flag.xml) is deferred to `flags.py`.

Unit notes (verified against tip_test.sdm):
  - SysPower.timeMid / Pointing.timeMid: ASDM nanoseconds → MJD-sec (÷1e9)
  - Weather.pressure:    already in Pa
  - Weather.relHumidity: stored in %  → fraction (÷100)
  - Weather.temperature: K, correct as stored
  - Pointing.encoder[row, 0, 1]: elevation in AZELGEO radians;
    zenith_angle = 90 − deg(elevation)
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from tipopac import schema
from tipopac.bands import attach_selection_attrs, band_for_spw_name
from tipopac.readers import _fastbin
from tipopac.readers.base import (
    SkydipScanInfo,
    _apply_selection,
    _drop_empty_scans,
    _interp_finite,
    _map_ids,
    _sample_pointing,
    _scatter_syspower,
    _slot_indices,
    _slot_medians,
    build_canonical_dataset,
)

_log = logging.getLogger(__name__)


def _fast_or_sdmpy(table: Any, fast: Callable[[Any], np.ndarray]) -> np.ndarray:
    """Return ``fast(table)``, falling back to sdmpy ``table.data`` on drift.

    The fast binary readers assume the VLA column layout; if a future sdmpy
    changes it, or a payload does not decode row-by-row, degrade to the (slow
    but correct) sdmpy unpack rather than returning wrong or truncated bytes.
    """
    try:
        return fast(table)
    except _fastbin.FastBinLayoutError as exc:
        _log.warning("fast binary reader disabled for %s: %s", table.name, exc)
        return table.data


class SDMReader:
    """Read a VLA/ALMA SDM into the canonical xr.Dataset.

    `scans` and `bands` filter the DO_SKYDIP set at read time so excluded
    data is never loaded. `scans=None` keeps all DO_SKYDIP scans;
    `bands=None` keeps only the high-frequency receivers (Ku, K, Ka, Q).
    """

    def __init__(
        self,
        path: Path,
        *,
        scans: Sequence[int] | None = None,
        bands: Sequence[str] | None = None,
    ) -> None:
        self._path = Path(path)
        self._scans_requested = scans
        self._bands_requested = bands

    @classmethod
    def supports(cls, path: Path) -> bool:
        return (Path(path) / "ASDM.xml").exists()

    @classmethod
    def from_path(
        cls,
        path: Path,
        *,
        scans: Sequence[int] | None = None,
        bands: Sequence[str] | None = None,
    ) -> "SDMReader":
        return cls(path, scans=scans, bands=bands)

    @classmethod
    def list_skydip_scans(cls, path: Path) -> list[SkydipScanInfo]:
        """Return scan-level metadata for every DO_SKYDIP scan in `path`.

        Lightweight: opens the SDM and reads Scan / SpectralWindow /
        SysPower (the same tables the full read uses to derive scan
        metadata), without any pointing / weather / caldevice load. Used
        by ``tipopac.summary``.
        """
        import sdmpy

        sdm = sdmpy.SDM(str(Path(path)), use_xsd=False)
        sp_data = _fast_or_sdmpy(sdm["SysPower"], _fastbin.unpack_syspower)
        _, _, spw_bands, spw_id_to_idx = _read_spectral_window(sdm)
        scan_ids, scan_spws, scan_t_start, _, _ = _read_scan_meta(
            sdm, sp_data, spw_id_to_idx
        )

        out: list[SkydipScanInfo] = []
        for sc in scan_ids:
            spws = tuple(scan_spws[sc])
            bands = tuple(sorted({str(spw_bands[s]) for s in spws}))
            out.append(
                SkydipScanInfo(
                    scan_id=sc,
                    start_mjd_s=scan_t_start[sc],
                    spw_ids=spws,
                    bands=bands,
                )
            )
        return out

    def read(self) -> xr.Dataset:
        import sdmpy

        sdm = sdmpy.SDM(str(self._path), use_xsd=False)

        # SysPower is the largest binary table; parse it once (fast reader,
        # sdmpy fallback on layout drift) and thread it to both consumers.
        sp_data = _fast_or_sdmpy(sdm["SysPower"], _fastbin.unpack_syspower)

        ant_names, ant_positions, dish_diameter, ant_id_to_idx = _read_antenna(sdm)
        spw_freq, spw_bw, spw_bands, spw_id_to_idx = _read_spectral_window(sdm)
        scan_ids, scan_spws, scan_t_start, scan_t_end, scan_bounds_ns = _read_scan_meta(
            sdm, sp_data, spw_id_to_idx
        )

        scan_ids, scan_spws, _, _, tip_spws = _apply_selection(
            scan_ids,
            scan_spws,
            scan_t_start,
            scan_t_end,
            spw_bands,
            self._scans_requested,
            self._bands_requested,
        )
        scan_bounds_ns = {sc: scan_bounds_ns[sc] for sc in scan_ids}
        spw_to_idx = {s: i for i, s in enumerate(tip_spws)}

        tcal_ref = _read_caldevice(
            sdm, len(ant_names), ant_id_to_idx, tip_spws, spw_to_idx, spw_id_to_idx
        )
        point_t, point_za, point_az = _read_pointing(sdm, len(ant_names), ant_id_to_idx)
        wx_t, wx_T, wx_P, wx_RH = _read_weather(sdm)

        ds = _build_dataset(
            path=self._path,
            ant_names=ant_names,
            ant_positions=ant_positions,
            dish_diameter=dish_diameter,
            spw_freq=spw_freq,
            spw_bw=spw_bw,
            spw_bands=spw_bands,
            tip_spws=tip_spws,
            spw_to_idx=spw_to_idx,
            spw_id_to_idx=spw_id_to_idx,
            scan_ids=scan_ids,
            scan_spws=scan_spws,
            scan_bounds_ns=scan_bounds_ns,
            tcal_ref=tcal_ref,
            point_t=point_t,
            point_za=point_za,
            point_az=point_az,
            wx_t=wx_t,
            wx_T=wx_T,
            wx_P=wx_P,
            wx_RH=wx_RH,
            sp_data=sp_data,
            ant_id_to_idx=ant_id_to_idx,
            scans_requested=self._scans_requested,
        )

        attach_selection_attrs(ds, self._scans_requested, self._bands_requested)
        schema.validate(ds)
        return ds


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _read_antenna(
    sdm: Any,
) -> tuple[list[str], np.ndarray, np.ndarray, dict[str, int]]:
    """Return (names, positions, dish_diameters, ant_id_to_idx) from Antenna + Station.

    positions is (n_ant, 3) ITRF metres; dish_diameters is (n_ant,) metres.
    ant_id_to_idx maps 'Antenna_N' → row index in Antenna table.
    """
    ant_rows = list(sdm["Antenna"])  # type: ignore[index]
    stations = {str(s.stationId): s for s in sdm["Station"]}  # type: ignore[index]

    names: list[str] = []
    positions: list[list[float]] = []
    diameters: list[float] = []
    ant_id_to_idx: dict[str, int] = {}

    for i, a in enumerate(ant_rows):
        ant_id = str(a.antennaId)
        ant_id_to_idx[ant_id] = i
        names.append(str(a.name))
        diameters.append(float(a.dishDiameter))
        st = stations[str(a.stationId)]
        parts = str(st.position).split()
        # format: '1 3 X Y Z'
        positions.append([float(parts[2]), float(parts[3]), float(parts[4])])

    return (
        names,
        np.array(positions, dtype=np.float64),
        np.array(diameters, dtype=np.float64),
        ant_id_to_idx,
    )


def _read_spectral_window(
    sdm: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Return (centre_frequency, total_bandwidth, band_labels, spw_id_to_idx).

    The centre is the mean channel frequency; ``refFreq`` is the first
    channel. spw_id_to_idx maps 'SpectralWindow_N' → row index.
    """
    spw_rows = list(sdm["SpectralWindow"])  # type: ignore[index]
    freq = np.array(
        [
            float(s.chanFreqStart) + float(s.chanFreqStep) * (int(s.numChan) - 1) / 2
            for s in spw_rows
        ],
        dtype=np.float64,
    )
    bw = np.array([float(s.totBandwidth) for s in spw_rows], dtype=np.float64)
    bands = np.array(
        [band_for_spw_name(str(s.name)) for s in spw_rows],
        dtype="U4",
    )
    spw_id_to_idx = {str(s.spectralWindowId): i for i, s in enumerate(spw_rows)}
    return freq, bw, bands, spw_id_to_idx


def _read_scan_meta(
    sdm: Any,
    sp_data: np.ndarray,
    spw_id_to_idx: dict[str, int],
) -> tuple[
    list[int],
    dict[int, list[int]],
    dict[int, float],
    dict[int, float],
    dict[int, tuple[int, int]],
]:
    """Return scan metadata and exact nanosecond bounds for DO_SKYDIP scans.

    Returns ``(scan_ids, scan_spws, scan_t_start, scan_t_end, scan_bounds_ns)``.
    ``scan_t_start`` and ``scan_t_end`` are MJD-seconds; ``scan_bounds_ns``
    preserves exact integer ``(t0_ns, t1_ns)`` bounds so SysPower slicing
    avoids ``float64`` round-trip precision loss. Per-scan SPW lists are
    SpectralWindow row indices, via *spw_id_to_idx*, of the SysPower rows in
    that scan's time window.
    """
    scan_rows = list(sdm["Scan"])  # type: ignore[index]

    skydip_rows = [r for r in scan_rows if "DO_SKYDIP" in str(r.scanIntent)]

    scan_ids: list[int] = []
    scan_spws: dict[int, list[int]] = {}
    scan_t_start: dict[int, float] = {}
    scan_t_end: dict[int, float] = {}
    scan_bounds_ns: dict[int, tuple[int, int]] = {}

    for r in sorted(skydip_rows, key=lambda x: int(str(x.scanNumber))):
        sc = int(str(r.scanNumber))
        t0_ns = int(str(r.startTime))
        t1_ns = int(str(r.endTime))

        mask = (sp_data["timeMid"] >= t0_ns) & (sp_data["timeMid"] <= t1_ns)
        spw_ids_in_scan = np.unique(sp_data["spectralWindowId"][mask])
        spw_ints = sorted(
            spw_id_to_idx[str(s)] for s in spw_ids_in_scan if str(s) in spw_id_to_idx
        )

        if not spw_ints:
            continue

        scan_ids.append(sc)
        scan_spws[sc] = spw_ints
        scan_t_start[sc] = t0_ns / 1e9
        scan_t_end[sc] = t1_ns / 1e9
        scan_bounds_ns[sc] = (t0_ns, t1_ns)

    return scan_ids, scan_spws, scan_t_start, scan_t_end, scan_bounds_ns


def _read_caldevice(
    sdm: Any,
    n_ant: int,
    ant_id_to_idx: dict[str, int],
    tip_spws: list[int],
    spw_to_idx: dict[int, int],
    spw_id_to_idx: dict[str, int],
) -> np.ndarray:
    """Return tcal_ref (n_ant, n_spw, 2) from CalDevice load 0; NaN where missing."""
    n_spw = len(tip_spws)
    out = np.full((n_ant, n_spw, 2), np.nan, dtype=np.float32)

    tip_spw_set = set(tip_spws)

    for row in sdm["CalDevice"]:  # type: ignore[index]
        ant_id = str(row.antennaId)
        spw_id = str(row.spectralWindowId)

        a = ant_id_to_idx.get(ant_id)
        spw_int = spw_id_to_idx.get(spw_id)
        if a is None or spw_int is None or spw_int not in tip_spw_set:
            continue

        w = spw_to_idx[spw_int]
        # coupledNoiseCal is 2D: [numReceptor][numCalload], format '2 R C v00 v01 v10 v11'
        # Element [receptor, calload=0] is the noise-tube value for that receptor.
        parts = str(row.coupledNoiseCal).split()
        ncols = int(parts[2])  # number of cal loads
        out[a, w, 0] = float(parts[3])  # receptor R, noise tube (load 0)
        out[a, w, 1] = float(parts[3 + ncols])  # receptor L, noise tube (load 0)

    return out


def _read_pointing(
    sdm: Any,
    n_ant: int,
    ant_id_to_idx: dict[str, int],
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Return per-antenna (times_MJD_sec, zenith_angles_deg, azimuths_deg) lists.

    Each list entry is a 1-D float64 array sorted by time.
    encoder[row, 0, :] is the AZELGEO (azimuth, elevation) in radians.
    """
    pt_data = _fast_or_sdmpy(sdm["Pointing"], _fastbin.unpack_pointing)

    times_ns = pt_data["timeMid"]
    encoders = pt_data["encoder"]  # (n_rows, 1, 2)
    ant_ids = pt_data["antennaId"]

    # elevation is encoder[:, 0, 1]; zenith_angle = 90 − deg(el)
    el_rad = encoders[:, 0, 1]
    za_all = 90.0 - np.rad2deg(el_rad)
    az_all = np.rad2deg(encoders[:, 0, 0])
    t_all_s = times_ns.astype(np.float64) / 1e9

    point_t = [np.empty(0, dtype=np.float64) for _ in range(n_ant)]
    point_za = [np.empty(0, dtype=np.float64) for _ in range(n_ant)]
    point_az = [np.empty(0, dtype=np.float64) for _ in range(n_ant)]

    for ant_id, idx in ant_id_to_idx.items():
        mask = ant_ids == ant_id
        t_a = t_all_s[mask]
        order = np.argsort(t_a)
        point_t[idx] = t_a[order]
        point_za[idx] = za_all[mask][order]
        point_az[idx] = az_all[mask][order]

    return point_t, point_za, point_az


def _optional_weather_float(row: Any, field: str) -> float:
    """Read an optional float field from an ASDM WeatherRow; NaN if absent."""
    if not getattr(row, f"{field}Exists", True):
        return np.nan
    try:
        return float(getattr(row, field))
    except (AttributeError, TypeError, ValueError):
        return np.nan


def _read_weather(
    sdm: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (times_MJD_sec, T_K, P_Pa, RH_frac) from Weather table.

    Only rows from the WX monitor station (Station_0) are used.
    timeInterval format: 'startTime_ns duration_ns'.
    """
    wx_t: list[float] = []
    wx_T: list[float] = []
    wx_P: list[float] = []
    wx_RH: list[float] = []

    for row in sdm["Weather"]:  # type: ignore[index]
        # filter to WX station only
        if str(row.stationId) != "Station_0":
            continue

        parts = str(row.timeInterval).split()
        t_start_ns = int(parts[0])
        duration_ns = int(parts[1])
        t_mid_s = (t_start_ns + duration_ns // 2) / 1e9

        wx_t.append(t_mid_s)
        wx_T.append(_optional_weather_float(row, "temperature"))
        wx_P.append(_optional_weather_float(row, "pressure"))
        wx_RH.append(_optional_weather_float(row, "relHumidity") / 100.0)

    t_arr = np.array(wx_t, dtype=np.float64)
    order = np.argsort(t_arr)
    return (
        t_arr[order],
        np.array(wx_T, dtype=np.float64)[order],
        np.array(wx_P, dtype=np.float64)[order],
        np.array(wx_RH, dtype=np.float64)[order],
    )


def _build_dataset(
    *,
    path: Path,
    ant_names: list[str],
    ant_positions: np.ndarray,
    dish_diameter: np.ndarray,
    spw_freq: np.ndarray,
    spw_bw: np.ndarray,
    spw_bands: np.ndarray,
    tip_spws: list[int],
    spw_to_idx: dict[int, int],
    spw_id_to_idx: dict[str, int],
    scan_ids: list[int],
    scan_spws: dict[int, list[int]],
    scan_bounds_ns: dict[int, tuple[int, int]],
    tcal_ref: np.ndarray,
    point_t: list[np.ndarray],
    point_za: list[np.ndarray],
    point_az: list[np.ndarray],
    wx_t: np.ndarray,
    wx_T: np.ndarray,
    wx_P: np.ndarray,
    wx_RH: np.ndarray,
    sp_data: np.ndarray,
    ant_id_to_idx: dict[str, int],
    scans_requested: Sequence[int] | None,
) -> xr.Dataset:
    n_ant = len(ant_names)
    n_spw = len(tip_spws)

    # per-scan time axis: unique SysPower timestamps across all antennas/spws
    # (shared dump cadence); n_time is the maximum over scans
    scan_times: list[np.ndarray] = []
    for sc in scan_ids:
        t0_ns, t1_ns = scan_bounds_ns[sc]
        mask = (sp_data["timeMid"] >= t0_ns) & (sp_data["timeMid"] <= t1_ns)
        ts_ns = np.unique(sp_data["timeMid"][mask])
        scan_times.append(ts_ns.astype(np.float64) / 1e9)

    scan_ids, scan_times = _drop_empty_scans(scan_ids, scan_times, scans_requested)
    n_scan = len(scan_ids)
    n_time = max(len(t) for t in scan_times)

    # allocate output arrays
    switched_diff = np.full((n_scan, n_ant, n_spw, 2, n_time), np.nan, dtype=np.float32)
    switched_sum = np.full((n_scan, n_ant, n_spw, 2, n_time), np.nan, dtype=np.float32)
    zenith_angle = np.full((n_scan, n_ant, n_time), np.nan, dtype=np.float32)
    azimuth = np.full((n_scan, n_ant, n_time), np.nan, dtype=np.float32)
    weather_T = np.full((n_scan, n_time), np.nan, dtype=np.float32)
    weather_P = np.full((n_scan, n_time), np.nan, dtype=np.float32)
    weather_RH = np.full((n_scan, n_time), np.nan, dtype=np.float32)
    exposure_time = np.full((n_scan, n_time), np.nan, dtype=np.float32)
    flag = np.full(
        (n_scan, n_ant, n_spw, 2, n_time), schema.FlagBit.NO_DATA, dtype=np.uint8
    )

    sp_field_names = set(sp_data.dtype.names or ())
    sp_interval_field: str | None = None
    for cand in ("interval", "duration", "integrationTime"):
        if cand in sp_field_names:
            sp_interval_field = cand
            break
    time_utc = np.full((n_scan, n_time), np.nan, dtype=np.float64)
    scan_time_start_arr = np.full(n_scan, np.nan, dtype=np.float64)
    scan_time_end_arr = np.full(n_scan, np.nan, dtype=np.float64)

    for i, sc in enumerate(scan_ids):
        ts = scan_times[i]
        n_t = len(ts)

        scan_time_start_arr[i] = ts[0]
        scan_time_end_arr[i] = ts[-1]
        time_utc[i, :n_t] = ts

        sc_spw_set = set(scan_spws[sc])

        # --- weather (interpolated to SysPower timestamps) ---
        if len(wx_t) > 0:
            weather_T[i, :n_t] = _interp_finite(ts, wx_t, wx_T).astype(np.float32)
            weather_P[i, :n_t] = _interp_finite(ts, wx_t, wx_P).astype(np.float32)
            weather_RH[i, :n_t] = _interp_finite(ts, wx_t, wx_RH).astype(np.float32)

        # --- zenith angle, azimuth (nearest Pointing sample per antenna) ---
        for a in range(n_ant):
            if len(point_t[a]) == 0:
                continue
            zenith_angle[i, a, :n_t], azimuth[i, a, :n_t] = _sample_pointing(
                point_t[a], point_za[a], point_az[a], ts
            )

        # --- SysPower: one scan-wide mask then iterate rows ---
        t0_ns, t1_ns = scan_bounds_ns[sc]
        sc_mask = (sp_data["timeMid"] >= t0_ns) & (sp_data["timeMid"] <= t1_ns)
        sc_sp = sp_data[sc_mask]

        if sc_sp.shape[0] == 0:
            continue

        sp_times = sc_sp["timeMid"].astype(np.float64) / 1e9
        sp_diff = sc_sp["switchedPowerDifference"]  # (n_rows, 2)
        sp_sum = sc_sp["switchedPowerSum"]  # (n_rows, 2)
        slot_idx = _slot_indices(ts, sp_times)

        # exposure per scan-local time slot: SysPower interval is in ns
        if sp_interval_field is not None:
            sp_dur_s = sc_sp[sp_interval_field].astype(np.float64) / 1e9
            matched = slot_idx >= 0
            exposure_time[i, :n_t] = _slot_medians(
                slot_idx[matched], sp_dur_s[matched], n_t
            )
        if not np.isfinite(exposure_time[i, :n_t]).any() and n_t >= 2:
            dt = np.diff(ts)
            exposure_time[i, :n_t] = float(np.median(dt))

        ant_idx = _map_ids(sc_sp["antennaId"], lambda a: ant_id_to_idx.get(str(a), -1))
        spw_idx = _map_ids(
            sc_sp["spectralWindowId"],
            lambda w: spw_to_idx.get(spw_id_to_idx.get(str(w), -1), -1),
        )
        in_scan = np.zeros(n_spw, dtype=bool)
        for spw_int in sc_spw_set & spw_to_idx.keys():
            in_scan[spw_to_idx[spw_int]] = True
        keep = (ant_idx >= 0) & (spw_idx >= 0) & (slot_idx >= 0) & in_scan[spw_idx]
        ant_idx, spw_idx, slot_idx = ant_idx[keep], spw_idx[keep], slot_idx[keep]

        _scatter_syspower(
            scan=i,
            ant_idx=ant_idx,
            spw_idx=spw_idx,
            slot_idx=slot_idx,
            diff=sp_diff[keep],
            total=sp_sum[keep],
            switched_diff=switched_diff,
            switched_sum=switched_sum,
            flag=flag,
        )

    return build_canonical_dataset(
        path=path,
        source_format="sdm",
        scan_ids=scan_ids,
        ant_names=ant_names,
        tip_spws=tip_spws,
        ant_positions=ant_positions,
        dish_diameter=dish_diameter,
        spw_freq=spw_freq,
        spw_bw=spw_bw,
        spw_bands=spw_bands,
        switched_diff=switched_diff,
        switched_sum=switched_sum,
        zenith_angle=zenith_angle,
        azimuth=azimuth,
        tcal_ref=tcal_ref,
        weather_T=weather_T,
        weather_P=weather_P,
        weather_RH=weather_RH,
        exposure_time=exposure_time,
        flag=flag,
        scan_time_start=scan_time_start_arr,
        scan_time_end=scan_time_end_arr,
        time_utc=time_utc,
    )
