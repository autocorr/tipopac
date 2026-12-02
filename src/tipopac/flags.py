"""Online, user-file, shadow and drive flag application for tipopac (design.md §8).

Public entry point: `apply(ds, online, file, shadow, shadow_tolerance,
drive, drive_settle_s)` — updates ds['flag'] in-place, each source OR-ing
its own `FlagBit`.

Application uses a single interval-overlap expression per flag command:
    (time_utc >= t_start) & (time_utc <= t_end)
broadcast over (scan, antenna, spw, polarization, time).  This replaces
v2.6's four-case interval expansion (task_tipopac.py:1116–1199).

Online flags go through `_apply_intervals`, which accumulates that same
expression at (scan, antenna, time) and broadcasts once for the whole
batch; user-file flags keep the per-command `_apply_interval` because
they may select an spw.

Both paths share order-insensitive field regexes: `timerange` is
required, an absent antenna field selects all antennas, and commands or
rows that do not parse are warned about with their count.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr

from tipopac._casa import import_casatools
from tipopac.defaults import DEFAULT_DRIVE_SETTLE_S, DEFAULT_SHADOW_TOLERANCE_M
from tipopac.pointing import drive_mask
from tipopac.schema import FlagBit
from tipopac.shadow import flag_mask

__all__ = ["apply"]

_log = logging.getLogger(__name__)

# Excluded REASON values from online FLAG_CMD / SDM Flag.xml (task_tipopac.py:886)
_REASON_EXCLUDE = frozenset({"ANTENNA_NOT_ON_SOURCE", "SHADOW", "CLIP_ZERO_ALL"})

# MJD epoch: 1858-11-17 00:00:00 UTC
_MJD_EPOCH = datetime(1858, 11, 17, tzinfo=timezone.utc)

# Field regexes for CASA FLAG_CMD COMMAND strings and user flag-file lines.
_KEY_EQ_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=")
_ANTENNA_AMP_RE = re.compile(r"^([^&]+)(&+)(.*)$")
_SPW_ITEM_RE = re.compile(r"^(\d+)(?:~(\d+))?$")


def _ymd_to_mjd_sec(s: str) -> float:
    """Parse 'YYYY/MM/DD/HH:MM:SS[.fff]' → MJD-seconds (float64)."""
    s = s.strip()
    try:
        dt = datetime.strptime(s, "%Y/%m/%d/%H:%M:%S.%f")
    except ValueError:
        dt = datetime.strptime(s, "%Y/%m/%d/%H:%M:%S")
    return (dt.replace(tzinfo=timezone.utc) - _MJD_EPOCH).total_seconds()


def _read_field_value(text: str, pos: int) -> tuple[str | None, int]:
    """Read one quoted (``'...'`` / ``"..."``) or unquoted CASA field value."""
    n = len(text)
    ch = text[pos]
    if ch in ("'", '"'):
        end = text.find(ch, pos + 1)
        if end == -1:
            return None, n
        if end + 1 < n and not text[end + 1].isspace():
            # Trailing characters attached to closing quote (or unclosed quote
            # that matched a later field's opening quote).
            return None, n
        return text[pos + 1 : end], end + 1

    end = pos
    while end < n and not text[end].isspace():
        end += 1
    raw = text[pos:end]
    if "=" in raw or "'" in raw or '"' in raw:
        return None, end
    return raw, end


def _parse_casa_fields(text: str) -> dict[str, str | None]:
    """Parse whitespace-separated CASA ``key=value`` fields from *text*.

    Supports single-quoted (``'...'``) and double-quoted (``"..."``) values
    (including spaces inside quotes), unquoted values, and empty unquoted
    ``key=`` followed by whitespace or end-of-string (stored as ``""``).
    A key with an unclosed quote, stray quote, or malformed unquoted value
    containing ``=`` maps to ``None`` so callers fail closed.
    """
    fields: dict[str, str | None] = {}
    pos = 0
    n = len(text)
    while pos < n:
        while pos < n and text[pos].isspace():
            pos += 1
        if pos >= n:
            break
        m = _KEY_EQ_RE.match(text, pos)
        if m is None:
            while pos < n and not text[pos].isspace():
                pos += 1
            continue
        key = m.group(1)
        pos = m.end()

        if pos >= n:
            val: str | None = ""
        elif text[pos].isspace():
            next_pos = pos
            while next_pos < n and text[next_pos].isspace():
                next_pos += 1
            if next_pos >= n or _KEY_EQ_RE.match(text, next_pos) is not None:
                val = ""
                pos = next_pos
            else:
                pos = next_pos
                val, pos = _read_field_value(text, pos)
        else:
            val, pos = _read_field_value(text, pos)

        if key in fields and fields[key] is None:
            continue
        fields[key] = val
    return fields


def _antenna_from_fields(fields: dict[str, str | None]) -> str | None:
    """Resolve the antenna selection from parsed CASA key-value fields.

    Returns:
      - ``"*"`` when absent, empty, ``"*"``, or legacy ``"-1"`` (all antennas).
      - A comma-separated list of antenna names for concrete or autocorrelation
        selections (stripping only ``eaXX&``, ``eaXX&*``, ``eaXX&&``,
        ``eaXX&&*``, and ``eaXX&&eaXX``).
      - ``""`` when all entries were pure cross-baselines (e.g. ``ea01&ea05``),
        which do not apply to single-dish total-power data.
      - ``None`` for malformed fields (unclosed quotes, embedded ``=``,
        unsupported ``!`` negation, or invalid ``&`` syntax).
    """
    if "antenna" not in fields:
        return "*"
    raw = fields["antenna"]
    if raw is None:
        return None
    if raw.strip() in ("", "-1", "*"):
        return "*"

    tokens: list[str] = []
    saw_all = False
    saw_cross = False
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        if "!" in item:
            return None
        if "&" in item:
            m = _ANTENNA_AMP_RE.match(item)
            if m is None:
                return None
            lhs = m.group(1).strip()
            amps = m.group(2)
            rhs = m.group(3).strip()
            if not lhs or "&" in rhs or len(amps) > 2:
                return None
            if (amps == "&" and rhs in ("", "*")) or (
                amps == "&&" and rhs in ("", "*", lhs)
            ):
                tok = lhs
            else:
                # Pure cross-baseline (e.g. ea01&ea05, ea01&&ea05, ea01&ea01).
                saw_cross = True
                continue
        else:
            tok = item

        if tok in ("*", "-1"):
            saw_all = True
        else:
            tokens.append(tok)

    if saw_all:
        return "*"
    if tokens:
        return ",".join(tokens)
    if saw_cross:
        return ""
    return None


def _antenna_field(text: str) -> str | None:
    """Extract the antenna name or comma-separated list from a flag command.

    ``'*'`` means all antennas, ``''`` means a pure cross-baseline selection
    that applies to no single-dish antenna, and ``None`` signals a malformed
    or unsupported field (unclosed quote, embedded ``=``, or ``!`` negation).
    """
    return _antenna_from_fields(_parse_casa_fields(text))


def _parse_timerange_fields(
    fields: dict[str, str | None],
) -> tuple[float, float] | None:
    """Extract (t_start, t_end) in MJD-seconds from parsed CASA fields."""
    raw = fields.get("timerange")
    if not raw:
        return None
    parts = raw.split("~")
    if len(parts) != 2:
        return None
    try:
        return _ymd_to_mjd_sec(parts[0]), _ymd_to_mjd_sec(parts[1])
    except ValueError:
        return None


def _parse_timerange(text: str) -> tuple[float, float] | None:
    """Extract (t_start, t_end) in MJD-seconds from a timerange field."""
    return _parse_timerange_fields(_parse_casa_fields(text))


def _parse_command(cmd: str) -> tuple[str, float, float] | None:
    """Parse a FLAG_CMD COMMAND string → (antenna_name, t_start, t_end).

    Field order is immaterial; an absent or empty antenna field selects all
    antennas (``'*'``). Pure cross-baseline selections return ``''`` as
    ``antenna_name`` so online flags can skip them silently. Returns None if
    no timerange is found, the times are unparseable, or the antenna or
    timerange field is malformed (including unsupported ``!`` negation).
    """
    fields = _parse_casa_fields(cmd)
    tr = _parse_timerange_fields(fields)
    if tr is None:
        return None
    antenna = _antenna_from_fields(fields)
    if antenna is None:
        return None
    return antenna, tr[0], tr[1]


def _parse_user_line(line: str) -> tuple[str, str, float, float] | None:
    """Parse a user flag-file line → (antenna, spw, t_start, t_end).

    Fields antenna and spw default to '*' (all) when absent, empty, or '*'.
    Legacy '-1' from v2.6 flag files is also treated as 'all'.
    Returns None if no timerange is found, the times are unparseable, or any
    of the antenna, spw, or timerange fields is malformed (including unclosed
    quotes or unsupported ``!`` antenna negation).
    """
    fields = _parse_casa_fields(line)
    tr = _parse_timerange_fields(fields)
    if tr is None:
        return None

    antenna = _antenna_from_fields(fields)
    if antenna is None:
        return None

    if "spw" not in fields:
        spw = "*"
    else:
        raw_spw = fields["spw"]
        if raw_spw is None:
            return None
        spw = raw_spw.strip()
        if spw in ("", "-1", "*"):
            spw = "*"

    return antenna, spw, tr[0], tr[1]


def _or_bit(ds: xr.Dataset, mask: xr.DataArray, bit: FlagBit) -> None:
    """OR ``bit`` into ``ds['flag']`` wherever the broadcast ``mask`` is True."""
    ds["flag"] = ds["flag"] | xr.where(mask, np.uint8(bit), np.uint8(0))


def _parse_spw_field(spw: str) -> list[int] | None:
    """Expand a CASA spw selection of ids and ``a~b`` ranges; None if unsupported."""
    ids: list[int] = []
    for item in spw.split(","):
        m = _SPW_ITEM_RE.match(item.strip())
        if m is None:
            return None
        lo = int(m.group(1))
        ids.extend(range(lo, int(m.group(2) or lo) + 1))
    return ids


def _apply_interval(
    ds: xr.Dataset,
    antenna: str,
    spw: str,
    t_start: float,
    t_end: float,
) -> str | None:
    """OR a time-interval flag into ``ds['flag']`` for the selected (antenna, spw).

    ``antenna='*'`` and ``spw='*'`` select all; *antenna* accepts
    comma-separated names (``'ea01,ea05'``) and *spw* also takes CASA lists
    and ranges (``'7,8'``, ``'7~9'``). Returns why the selection matches no
    (antenna, spw) cell, or None once the flag is applied. The (scan, time)
    interval mask broadcasts over the antenna/spw/polarization dims by name.
    """
    mask = (ds["time_utc"] >= t_start) & (ds["time_utc"] <= t_end)  # (scan, time)

    if antenna == "":
        return "cross-baseline selection does not apply to total-power data"

    if antenna != "*":
        ant_coord = ds["antenna"].astype(str)
        ant_set = set(ant_coord.values)
        ants = [a.strip() for a in antenna.split(",") if a.strip()]
        present = [a for a in ants if a in ant_set]
        if not present:
            return f"unknown antenna {antenna!r}"
        mask = mask & ant_coord.isin(present)

    if spw != "*":
        ids = _parse_spw_field(spw)
        if ids is None:
            return f"unsupported spw selection {spw!r}"
        present = [s for s in ids if s in ds["spw"].values]
        if not present:
            return f"no spw of {spw!r} in the dataset"
        mask = mask & ds["spw"].isin(present)

    _or_bit(ds, mask, FlagBit.USER)
    return None


def _apply_intervals(
    ds: xr.Dataset, commands: Sequence[tuple[str, float, float]]
) -> None:
    """OR a batch of (antenna, t_start, t_end) intervals into ``ds['flag']``.

    Same interval-overlap expression as ``_apply_interval``, accumulated at
    (scan, antenna, time) and broadcast over spw/polarization once rather
    than once per command. Unknown antenna names are silently skipped.
    """
    utc = ds["time_utc"].values
    ant_names = np.asarray(ds["antenna"].values, dtype=str)
    ant_idx = {name: i for i, name in enumerate(ant_names)}

    acc = np.zeros((utc.shape[0], len(ant_names), utc.shape[1]), dtype=bool)
    for antenna, t_start, t_end in commands:
        if not antenna:
            continue
        hit = (utc >= t_start) & (utc <= t_end)
        if antenna == "*":
            acc |= hit[:, None, :]
            continue
        for tok in antenna.split(","):
            name = tok.strip()
            if not name:
                continue
            if name == "*":
                acc |= hit[:, None, :]
                break
            a = ant_idx.get(name)
            if a is not None:
                acc[:, a, :] |= hit

    _or_bit(ds, xr.DataArray(acc, dims=("scan", "antenna", "time")), FlagBit.ONLINE)


def _warn_dropped(dropped: Sequence[str], label: str, n_total: int) -> None:
    """Warn that online flag commands or rows were unusable, with examples."""
    if not dropped:
        return
    examples = ", ".join(repr(d[:120]) for d in dropped[:3])
    _log.warning(
        "Dropped %d of %d online %ss (no usable timerange or antenna); first: %s",
        len(dropped),
        n_total,
        label,
        examples,
    )


def _warn_global(commands: Sequence[tuple[str, float, float]]) -> None:
    """Warn that antenna-less online flag commands flag every antenna."""
    n = sum(1 for antenna, _, _ in commands if antenna == "*")
    if n:
        _log.warning(
            "%d online flag commands carry no antenna field — "
            "applying them to all antennas",
            n,
        )


def apply(
    ds: xr.Dataset,
    online: bool,
    file: Path | None,
    shadow: bool = True,
    shadow_tolerance: float = DEFAULT_SHADOW_TOLERANCE_M,
    drive: bool = True,
    drive_settle_s: float = DEFAULT_DRIVE_SETTLE_S,
) -> xr.Dataset:
    """Apply online, user-file, shadow and drive flags into ds['flag'] in-place.

    online=True reads FLAG_CMD from an MS, or Flag.xml from an SDM, at
    ds.attrs['source_path'].
    file, if given, is a path to a text file with one flag command per line.
    shadow=True ORs the geometric shadow mask (`shadow.flag_mask`) in,
    with shadow_tolerance in metres.
    drive=True ORs the pre-drive, settle and trailing-hold mask
    (`pointing.drive_mask`) in last, with drive_settle_s in seconds.
    Returns ds (same object, flag variable updated).
    """
    if online:
        fmt = ds.attrs.get("source_format")
        if fmt == "ms":
            _apply_online_flags_ms(ds, ds.attrs["source_path"])
        elif fmt == "sdm":
            _apply_online_flags_sdm(ds, ds.attrs["source_path"])
        else:
            _log.debug("online=True ignored: unknown source_format %r", fmt)

    if file is not None:
        _apply_user_flags(ds, Path(file))

    if shadow:
        _apply_shadow_flags(ds, shadow_tolerance)

    if drive:
        _apply_drive_flags(ds, drive_settle_s)

    return ds


def _apply_shadow_flags(ds: xr.Dataset, tolerance: float) -> None:
    mask = flag_mask(ds, tolerance)
    _or_bit(ds, mask, FlagBit.SHADOW)
    ds.attrs["shadow_tolerance_m"] = float(tolerance)
    n = int(mask.sum())
    if n:
        names = mask["antenna"].values[mask.any(dim=("scan", "time")).values]
        _log.info(
            "Shadow-flagged %d (scan, antenna, time) samples on %s",
            n,
            ", ".join(str(a) for a in names),
        )


def _apply_drive_flags(ds: xr.Dataset, settle_s: float) -> None:
    mask = drive_mask(ds, settle_s)
    _or_bit(ds, mask, FlagBit.DRIVE)
    ds.attrs["drive_settle_s"] = float(settle_s)
    n = int(mask.sum())
    if n:
        _log.info("Drive-flagged %d (scan, antenna, time) samples", n)


def _apply_online_flags_ms(ds: xr.Dataset, source_path: str) -> None:
    _table = import_casatools().table

    flag_cmd_path = Path(source_path) / "FLAG_CMD"
    if not flag_cmd_path.exists():
        _log.warning(
            "FLAG_CMD subtable not found at %s — skipping online flags", flag_cmd_path
        )
        return

    tb = _table()
    try:
        tb.open(str(flag_cmd_path))
        if tb.nrows() == 0:
            _log.warning("FLAG_CMD subtable is empty — no online flags applied")
            return
        exclude_tql = " and ".join(f"REASON!='{r}'" for r in sorted(_REASON_EXCLUDE))
        sub = tb.query(exclude_tql)
        try:
            commands = list(sub.getcol("COMMAND")) if sub.nrows() > 0 else []
        finally:
            sub.close()
    finally:
        tb.close()

    # Online flags apply to all spws (v2.6 does not filter by spw)
    parsed: list[tuple[str, float, float]] = []
    dropped: list[str] = []
    for cmd in commands:
        p = _parse_command(str(cmd))
        if p is None:
            dropped.append(str(cmd))
        elif p[0]:
            parsed.append(p)

    _apply_intervals(ds, parsed)
    _log.debug("Applied %d online flag commands", len(parsed))
    _warn_dropped(dropped, "FLAG_CMD command", len(commands))
    _warn_global(parsed)


def _parse_antenna_ids(field: str) -> list[str]:
    """Parse an ASDM antenna-id array '1 N Antenna_a Antenna_b ...' → id list."""
    parts = field.split()
    if len(parts) < 2:
        return []
    try:
        n = int(parts[1])
    except ValueError:
        return []
    return parts[2 : 2 + n]


def _apply_online_flags_sdm(ds: xr.Dataset, source_path: str) -> None:
    import sdmpy

    flag_path = Path(source_path) / "Flag.xml"
    if not flag_path.exists():
        _log.warning("Flag.xml not found at %s — skipping online flags", flag_path)
        return

    sdm = sdmpy.SDM(str(source_path), use_xsd=False, lazy=True)
    rows = list(sdm["Flag"])
    if not rows:
        _log.warning("Flag.xml is empty — no online flags applied")
        return

    ant_names = {str(a.antennaId): str(a.name) for a in sdm["Antenna"]}

    commands: list[tuple[str, float, float]] = []
    dropped: list[str] = []
    n_considered = 0
    for row in rows:
        if str(row.reason) in _REASON_EXCLUDE:
            continue
        n_considered += 1
        try:
            t_start = int(str(row.startTime)) / 1e9
            t_end = int(str(row.endTime)) / 1e9
        except ValueError:
            dropped.append(f"startTime={row.startTime} endTime={row.endTime}")
            continue
        names = [
            name
            for ant_id in _parse_antenna_ids(str(row.antennaId))
            if (name := ant_names.get(ant_id)) is not None
        ]
        if not names:
            dropped.append(f"antennaId={row.antennaId}")
            continue
        commands.extend((name, t_start, t_end) for name in names)

    _apply_intervals(ds, commands)
    _log.debug(
        "Applied %d online flag commands from %d Flag.xml rows",
        len(commands),
        n_considered - len(dropped),
    )
    _warn_dropped(dropped, "Flag.xml row", n_considered)


def _apply_user_flags(ds: xr.Dataset, file: Path) -> None:
    n_applied = 0
    for line in file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parsed = _parse_user_line(line)
        if parsed is None:
            _log.warning("Could not parse user flag line: %r", line)
            continue
        antenna, spw, t_start, t_end = parsed
        reason = _apply_interval(ds, antenna, spw, t_start, t_end)
        if reason is not None:
            _log.warning("User flag line matches no data (%s): %r", reason, line)
            continue
        n_applied += 1
    _log.debug("Applied %d user flag commands from %s", n_applied, file)
