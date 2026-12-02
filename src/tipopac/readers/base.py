"""TippingReader Protocol and shared MS/SDM reader helpers.

Both ``MSReader`` and ``SDMReader`` parse their format-specific tables into
the *same* canonical :class:`xarray.Dataset` (design.md §4). The selection,
nearest-sample, and final-assembly logic is identical between them and lives
here so the two readers cannot drift — the SDM↔MS parity contract.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import xarray as xr

from tipopac import schema
from tipopac.bands import normalize_bands, select_spws_by_band, validate_scan_selection
from tipopac.pointing import despike_encoder

_log = logging.getLogger(__name__)

_POINTING_GAP_FACTOR = 2.0


class TippingReader(Protocol):
    """Parse a tipping-data source into the canonical xarray.Dataset (design.md §4)."""

    @classmethod
    def supports(cls, path: Path) -> bool: ...

    @classmethod
    def from_path(
        cls,
        path: Path,
        *,
        scans: Sequence[int] | None = None,
        bands: Sequence[str] | None = None,
    ) -> "TippingReader": ...

    def read(self) -> xr.Dataset: ...


@dataclass(frozen=True)
class SkydipScanInfo:
    """Lightweight DO_SKYDIP scan record used by `summarize_skydip_scans`.

    Populated by ``MSReader.list_skydip_scans`` /
    ``SDMReader.list_skydip_scans`` without invoking the full dataset
    read.
    """

    scan_id: int
    start_mjd_s: float
    spw_ids: tuple[int, ...]
    bands: tuple[str, ...]


def _apply_selection(
    scan_ids: list[int],
    scan_spws: dict[int, list[int]],
    scan_t_start: dict[int, float],
    scan_t_end: dict[int, float],
    spw_bands: np.ndarray,
    scans_requested: Sequence[int] | None,
    bands_requested: Sequence[str] | None,
) -> tuple[
    list[int],
    dict[int, list[int]],
    dict[int, float],
    dict[int, float],
    list[int],
]:
    """Apply the user's scan + band selection to reader metadata.

    Shared by both readers. Raises `ValueError` if the resulting set is empty.
    """
    scan_ids = validate_scan_selection(scans_requested, scan_ids)
    scan_spws = {sc: scan_spws[sc] for sc in scan_ids}
    scan_t_start = {sc: scan_t_start[sc] for sc in scan_ids}
    scan_t_end = {sc: scan_t_end[sc] for sc in scan_ids}

    tip_spws_all = sorted({s for spws in scan_spws.values() for s in spws})

    allowed_bands = normalize_bands(bands_requested)
    tip_spws = select_spws_by_band(tip_spws_all, spw_bands, allowed_bands)
    if not tip_spws:
        observed = sorted({str(spw_bands[s]) for s in tip_spws_all})
        raise ValueError(
            f"no SPWs match bands={list(allowed_bands)!r}; "
            f"observed bands in this dataset: {observed}"
        )

    keep_set = set(tip_spws)
    kept_scan_ids: list[int] = []
    for sc in scan_ids:
        scan_spws[sc] = [s for s in scan_spws[sc] if s in keep_set]
        if scan_spws[sc]:
            kept_scan_ids.append(sc)
    if not kept_scan_ids:
        raise ValueError(
            f"no scans retain any SPW after bands={list(allowed_bands)!r} "
            "filter; widen the band selection or pick different scans"
        )

    dropped = [sc for sc in scan_ids if sc not in kept_scan_ids]
    # When the user named scans explicitly, a band-filter drop of any of
    # those is a contract violation — match the "raise on miss" behavior
    # of `validate_scan_selection`.
    if scans_requested is not None and dropped:
        raise ValueError(
            f"requested scan(s) {dropped} have no SPWs in "
            f"bands={list(allowed_bands)!r}; either widen the band "
            "selection or drop these scans from the request"
        )
    for sc in dropped:
        scan_spws.pop(sc, None)
        scan_t_start.pop(sc, None)
        scan_t_end.pop(sc, None)

    return kept_scan_ids, scan_spws, scan_t_start, scan_t_end, tip_spws


def _drop_empty_scans(
    scan_ids: list[int],
    scan_times: list[np.ndarray],
    scans_requested: Sequence[int] | None,
) -> tuple[list[int], list[np.ndarray]]:
    """Drop scans with an empty SYSPOWER time axis; raise when explicitly requested."""
    dropped = [sc for sc, ts in zip(scan_ids, scan_times) if len(ts) == 0]
    if not dropped:
        return scan_ids, scan_times
    if scans_requested is not None:
        raise ValueError(
            f"requested scan(s) {dropped} have no SYSPOWER samples in their "
            "time window; drop these scans from the request"
        )
    if len(dropped) == len(scan_ids):
        raise ValueError("no scan has any SYSPOWER samples in its time window")
    for sc in dropped:
        _log.warning(
            "scan %d has no SYSPOWER samples in its time window — dropping it", sc
        )
    kept = [(sc, ts) for sc, ts in zip(scan_ids, scan_times) if len(ts) > 0]
    return [sc for sc, _ in kept], [ts for _, ts in kept]


def _interp_finite(
    t_target: np.ndarray,
    t_src: np.ndarray,
    y_src: np.ndarray,
) -> np.ndarray:
    """1-D linear interpolation using only finite ``(t_src, y_src)`` samples.

    Returns an all-NaN ``float64`` array matching ``t_target`` when no finite
    source samples exist.
    """
    finite = np.isfinite(t_src) & np.isfinite(y_src)
    if not finite.any():
        return np.full(np.shape(t_target), np.nan, dtype=np.float64)
    return np.interp(t_target, t_src[finite], y_src[finite]).astype(
        np.float64, copy=False
    )


def _nearest_idx(ref_times: np.ndarray, query_times: np.ndarray) -> np.ndarray:
    """Return indices into `ref_times` nearest to each value in `query_times`."""
    idx = np.searchsorted(ref_times, query_times)
    idx = np.clip(idx, 0, len(ref_times) - 1)
    left = np.clip(idx - 1, 0, len(ref_times) - 1)
    use_left = np.abs(query_times - ref_times[left]) < np.abs(
        query_times - ref_times[idx]
    )
    idx[use_left] = left[use_left]
    return idx


def _sample_pointing(
    point_t: np.ndarray,
    point_za: np.ndarray,
    point_az: np.ndarray,
    ts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-row (za, az) at *ts*; NaN beyond two pointing intervals from any row."""
    idx = _nearest_idx(point_t, ts)
    za = point_za[idx].astype(np.float32)
    az = point_az[idx].astype(np.float32)
    if len(point_t) >= 2:
        max_gap = _POINTING_GAP_FACTOR * float(np.median(np.diff(point_t)))
        far = np.abs(ts - point_t[idx]) > max_gap
        za[far] = np.nan
        az[far] = np.nan
    return za, az


def _map_ids(ids: np.ndarray, key: Callable[[Any], int]) -> np.ndarray:
    """Map an id column to row indices through `key`, which returns -1 when unmapped."""
    uniq, inv = np.unique(ids, return_inverse=True)
    lut = np.array([key(u) for u in uniq], dtype=np.intp)
    return lut[inv]


def _slot_indices(ts: np.ndarray, row_times: np.ndarray) -> np.ndarray:
    """Map row timestamps onto scan-local time slots; -1 where no slot matches exactly."""
    j = np.clip(np.searchsorted(ts, row_times), 0, len(ts) - 1)
    return np.where(ts[j] == row_times, j, -1)


def _scatter_syspower(
    *,
    scan: int,
    ant_idx: np.ndarray,
    spw_idx: np.ndarray,
    slot_idx: np.ndarray,
    diff: np.ndarray,
    total: np.ndarray,
    switched_diff: np.ndarray,
    switched_sum: np.ndarray,
    flag: np.ndarray,
) -> None:
    """Scatter one scan's SYSPOWER rows into the (ant, spw, pol, time) cubes."""
    for pol in (0, 1):
        switched_diff[scan, ant_idx, spw_idx, pol, slot_idx] = diff[:, pol]
        switched_sum[scan, ant_idx, spw_idx, pol, slot_idx] = total[:, pol]
        flag[scan, ant_idx, spw_idx, pol, slot_idx] = 0


def _slot_medians(slot_idx: np.ndarray, values: np.ndarray, n_t: int) -> np.ndarray:
    """Per-time-slot median of `values`, grouped by scan-local slot index."""
    out = np.full(n_t, np.nan, dtype=np.float64)
    if slot_idx.size == 0:
        return out
    order = np.argsort(slot_idx, kind="stable")
    slots, values = slot_idx[order], values[order]
    uniq, starts = np.unique(slots, return_index=True)
    for slot, group in zip(uniq, np.split(values, starts[1:]), strict=True):
        out[slot] = np.nanmedian(group)
    return out


def build_canonical_dataset(
    *,
    path: Path,
    source_format: str,
    scan_ids: list[int],
    ant_names: np.ndarray | list[str],
    tip_spws: list[int],
    ant_positions: np.ndarray,
    dish_diameter: np.ndarray,
    spw_freq: np.ndarray,
    spw_bw: np.ndarray,
    spw_bands: np.ndarray,
    switched_diff: np.ndarray,
    switched_sum: np.ndarray,
    zenith_angle: np.ndarray,
    azimuth: np.ndarray,
    tcal_ref: np.ndarray,
    weather_T: np.ndarray,
    weather_P: np.ndarray,
    weather_RH: np.ndarray,
    exposure_time: np.ndarray,
    flag: np.ndarray,
    scan_time_start: np.ndarray,
    scan_time_end: np.ndarray,
    time_utc: np.ndarray,
) -> xr.Dataset:
    """Assemble already-built reader arrays into the canonical schema dataset.

    The single source of truth for the dataset layout both readers must emit
    (the SDM↔MS parity contract). ``spw_freq``/``spw_bw``/``spw_bands`` are the
    full per-spw arrays; they are indexed by ``tip_spws`` here. Encoder
    glitches are repaired here (`pointing.despike_encoder`) so both readers
    emit the same pointing.
    """
    _fill_missing_tcal(
        tcal_ref, ant_names, tip_spws, spw_bands[tip_spws], spw_freq[tip_spws]
    )
    _flag_missing_pointing(flag, zenith_angle, azimuth, time_utc, ant_names)
    _warn_missing_weather(weather_T, scan_ids)
    ds = xr.Dataset(
        data_vars={
            "switched_diff": (
                ("scan", "antenna", "spw", "polarization", "time"),
                switched_diff,
            ),
            "switched_sum": (
                ("scan", "antenna", "spw", "polarization", "time"),
                switched_sum,
            ),
            "zenith_angle": (("scan", "antenna", "time"), zenith_angle),
            "azimuth": (("scan", "antenna", "time"), azimuth),
            "tcal_ref": (("antenna", "spw", "polarization"), tcal_ref),
            "weather_T": (("scan", "time"), weather_T),
            "weather_P": (("scan", "time"), weather_P),
            "weather_RH": (("scan", "time"), weather_RH),
            "exposure_time": (("scan", "time"), exposure_time),
            "flag": (("scan", "antenna", "spw", "polarization", "time"), flag),
        },
        coords={
            "scan": np.array(scan_ids, dtype=np.intp),
            "antenna": ant_names,
            "spw": np.array(tip_spws, dtype=np.intp),
            "polarization": list(schema.POL_VALUES),
            "xyz": ["X", "Y", "Z"],
            "frequency": (("spw",), spw_freq[tip_spws].astype(np.float64)),
            "bandwidth": (("spw",), spw_bw[tip_spws].astype(np.float64)),
            "band": (("spw",), spw_bands[tip_spws].astype("U4")),
            "antenna_position": (("antenna", "xyz"), ant_positions.astype(np.float64)),
            "dish_diameter": (("antenna",), dish_diameter.astype(np.float64)),
            "scan_time_start": (("scan",), scan_time_start),
            "scan_time_end": (("scan",), scan_time_end),
            "time_utc": (("scan", "time"), time_utc),
        },
        attrs={
            "source_path": str(path),
            "source_format": source_format,
            "observatory": "VLA",
        },
    )
    return despike_encoder(ds)


def _warn_missing_weather(weather_T: np.ndarray, scan_ids: list[int]) -> None:
    """Warn once for scans with no station temperature; T_surf falls back for them."""
    missing = ~np.isfinite(weather_T).any(axis=1)
    if missing.any():
        _log.warning(
            "No station weather on scans %s; T_surf falls back to %.1f K",
            ", ".join(str(s) for s in np.asarray(scan_ids)[missing]),
            schema.VLA_CLIMATOLOGICAL_SURFACE_T_K,
        )


def _flag_missing_pointing(
    flag: np.ndarray,
    zenith_angle: np.ndarray,
    azimuth: np.ndarray,
    time_utc: np.ndarray,
    ant_names: np.ndarray | list[str],
) -> None:
    """OR ``NO_DATA`` into *flag* in place wherever a sample has no pointing."""
    missing = ~(np.isfinite(zenith_angle) & np.isfinite(azimuth))
    flag[np.broadcast_to(missing[:, :, None, None, :], flag.shape)] |= np.uint8(
        schema.FlagBit.NO_DATA
    )
    in_scan = missing & np.isfinite(time_utc)[:, None, :]
    for a in np.flatnonzero(in_scan.any(axis=(0, 2))):
        _log.warning(
            "No POINTING near %d samples of antenna %s; flagged as no data",
            int(in_scan[:, a].sum()),
            ant_names[a],
        )


def _fill_missing_tcal(
    tcal_ref: np.ndarray,
    ant_names: np.ndarray | list[str],
    tip_spws: list[int],
    bands: np.ndarray,
    freqs: np.ndarray,
) -> None:
    """Fill missing Tcal in place from the nearest-frequency spw of the same band."""
    for a in range(tcal_ref.shape[0]):
        missing = np.isnan(tcal_ref[a]).any(axis=-1)
        for w in np.flatnonzero(missing):
            donors = np.flatnonzero(~missing & (bands == bands[w]))
            if donors.size == 0:
                _log.warning(
                    "No CALDEVICE Tcal for antenna %s spw %d (band %s) and no "
                    "same-band spw to copy; its cells will fail",
                    ant_names[a],
                    tip_spws[w],
                    bands[w],
                )
                continue
            src = donors[np.argmin(np.abs(freqs[donors] - freqs[w]))]
            nan = np.isnan(tcal_ref[a, w])
            tcal_ref[a, w, nan] = tcal_ref[a, src, nan]
            _log.warning(
                "No CALDEVICE Tcal for antenna %s spw %d; using spw %d (band %s)",
                ant_names[a],
                tip_spws[w],
                tip_spws[src],
                bands[w],
            )
