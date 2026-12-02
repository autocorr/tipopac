"""Unit tests for tipopac.flags (design.md §8).

The five interval-overlap cases confirm that one boolean expression
    (time_utc >= t_start) & (time_utc <= t_end)
subsumes v2.6's four-case block (task_tipopac.py:1116-1199).
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from tipopac import flags as flags_module
from tipopac.flags import (
    _apply_interval,
    _apply_intervals,
    _parse_antenna_ids,
    _parse_command,
    _parse_user_line,
    _ymd_to_mjd_sec,
    apply,
)
from tipopac import schema


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_flag_ds(n_time: int = 11) -> xr.Dataset:
    """Minimal dataset for flag tests.

    time_utc values are [0, 1, ..., n_time-1] (synthetic MJD-sec).
    All flags start as False (no flags).
    """
    n_scan, n_ant, n_spw, n_pol = 1, 2, 3, 2
    t = np.arange(n_time, dtype=np.float64)
    return xr.Dataset(
        data_vars={
            "switched_diff": (
                ("scan", "antenna", "spw", "polarization", "time"),
                np.ones((n_scan, n_ant, n_spw, n_pol, n_time), dtype=np.float32),
            ),
            "switched_sum": (
                ("scan", "antenna", "spw", "polarization", "time"),
                np.ones((n_scan, n_ant, n_spw, n_pol, n_time), dtype=np.float32),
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
                np.ones((n_ant, n_spw, n_pol), dtype=np.float32),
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
            "flag": (
                ("scan", "antenna", "spw", "polarization", "time"),
                np.zeros((n_scan, n_ant, n_spw, n_pol, n_time), dtype=np.uint8),
            ),
        },
        coords={
            "scan": np.array([1], dtype=np.intp),
            "antenna": ["ea01", "ea05"],
            "spw": np.array([0, 7, 15], dtype=np.intp),
            "polarization": list(schema.POL_VALUES),
            "xyz": ["X", "Y", "Z"],
            "frequency": (("spw",), np.array([5e9, 15e9, 30e9])),
            "bandwidth": (("spw",), np.array([2e9, 2e9, 2e9])),
            "antenna_position": (("antenna", "xyz"), np.zeros((2, 3))),
            "dish_diameter": (("antenna",), np.full(2, 25.0)),
            "scan_time_start": (("scan",), np.array([0.0])),
            "scan_time_end": (("scan",), np.array([float(n_time - 1)])),
            "time_utc": (("scan", "time"), t[np.newaxis, :]),
        },
        attrs={
            "source_path": "/fake/test.ms",
            "source_format": "ms",
            "observatory": "VLA",
        },
    )


# ---------------------------------------------------------------------------
# _apply_interval: five overlap cases
# ---------------------------------------------------------------------------


def _flag_vals(ds: xr.Dataset) -> np.ndarray:
    return ds["flag"].values != 0


def test_no_overlap() -> None:
    """Flag interval entirely before scan data → no flags added."""
    ds = _make_flag_ds()
    _apply_interval(ds, "*", "*", t_start=-20.0, t_end=-10.0)
    assert not _flag_vals(ds).any(), (
        "No flags should be set for a non-overlapping interval"
    )


def test_fully_contained() -> None:
    """Flag interval strictly inside scan → exactly those samples are flagged."""
    ds = _make_flag_ds()
    _apply_interval(ds, "*", "*", t_start=3.0, t_end=6.0)
    flagged_times = _flag_vals(ds)[0, 0, 0, 0, :]  # (n_time,)
    expected = np.array(
        [False, False, False, True, True, True, True, False, False, False, False]
    )
    np.testing.assert_array_equal(flagged_times, expected)


def test_partial_left() -> None:
    """Flag starts before scan, ends inside → overlap portion flagged."""
    ds = _make_flag_ds()
    _apply_interval(ds, "*", "*", t_start=-5.0, t_end=3.0)
    flagged_times = _flag_vals(ds)[0, 0, 0, 0, :]
    expected = np.array(
        [True, True, True, True, False, False, False, False, False, False, False]
    )
    np.testing.assert_array_equal(flagged_times, expected)


def test_partial_right() -> None:
    """Flag starts inside scan, ends after → overlap portion flagged."""
    ds = _make_flag_ds()
    _apply_interval(ds, "*", "*", t_start=7.0, t_end=20.0)
    flagged_times = _flag_vals(ds)[0, 0, 0, 0, :]
    expected = np.array(
        [False, False, False, False, False, False, False, True, True, True, True]
    )
    np.testing.assert_array_equal(flagged_times, expected)


def test_spanning() -> None:
    """Flag spans entire scan → all time samples flagged."""
    ds = _make_flag_ds()
    _apply_interval(ds, "*", "*", t_start=-5.0, t_end=100.0)
    assert _flag_vals(ds).all(), (
        "All samples should be flagged when interval spans the full scan"
    )


# ---------------------------------------------------------------------------
# _apply_interval: antenna and spw selectivity
# ---------------------------------------------------------------------------


def test_antenna_selectivity() -> None:
    """Flagging ea01 must not affect ea05 flags."""
    ds = _make_flag_ds()
    _apply_interval(ds, "ea01", "*", t_start=0.0, t_end=10.0)
    flag = _flag_vals(ds)
    # antenna index 0 = ea01, index 1 = ea05
    assert flag[:, 0, :, :, :].all(), "ea01 should be fully flagged"
    assert not flag[:, 1, :, :, :].any(), "ea05 must not be flagged"


def test_spw_selectivity() -> None:
    """Flagging spw=7 must not affect spw=0 or spw=15."""
    ds = _make_flag_ds()
    _apply_interval(ds, "*", "7", t_start=0.0, t_end=10.0)
    flag = _flag_vals(ds)
    # spw index 1 = id 7
    assert flag[:, :, 1, :, :].all(), "spw=7 should be fully flagged"
    assert not flag[:, :, 0, :, :].any(), "spw=0 must not be flagged"
    assert not flag[:, :, 2, :, :].any(), "spw=15 must not be flagged"


def test_unknown_antenna_is_skipped() -> None:
    """Flagging an antenna not in the dataset silently does nothing."""
    ds = _make_flag_ds()
    _apply_interval(ds, "ea99", "*", t_start=0.0, t_end=10.0)
    assert not _flag_vals(ds).any()


# ---------------------------------------------------------------------------
# _parse_command: regex on FLAG_CMD COMMAND strings
# ---------------------------------------------------------------------------


def test_parse_command_basic() -> None:
    """Parse a standard VLA FLAG_CMD COMMAND string."""
    cmd = (
        "antenna='ea14&&*' timerange='2021/02/01/01:02:29.060~2021/02/01/01:02:45.969'"
    )
    result = _parse_command(cmd)
    assert result is not None
    antenna, t_start, t_end = result
    assert antenna == "ea14"
    assert t_end > t_start


def test_parse_command_with_mode_prefix() -> None:
    """COMMAND strings with a mode= prefix are parsed correctly."""
    cmd = "mode='manual' antenna='ea05&&*' timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'"
    result = _parse_command(cmd)
    assert result is not None
    assert result[0] == "ea05"


def test_parse_command_no_timerange_returns_none() -> None:
    """COMMAND strings without a timerange field return None."""
    result = _parse_command("antenna='ea01&&*'")
    assert result is None


def test_parse_command_bad_time_returns_none() -> None:
    """Unparseable time strings return None."""
    result = _parse_command("antenna='ea01&&*' timerange='badtime~badtime'")
    assert result is None


def test_parse_command_reversed_field_order() -> None:
    """Field order is immaterial: timerange before antenna parses."""
    cmd = (
        "timerange='2021/02/01/01:02:29.060~2021/02/01/01:02:45.969' antenna='ea14&&*'"
    )
    result = _parse_command(cmd)
    assert result is not None
    assert result[0] == "ea14"


@pytest.mark.parametrize(
    "cmd",
    [
        "timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'",
        "antenna='*' timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'",
        "antenna='' timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'",
    ],
)
def test_parse_command_antenna_optional(cmd: str) -> None:
    """An absent, wildcard, or empty antenna field selects all antennas."""
    result = _parse_command(cmd)
    assert result is not None
    assert result[0] == "*"


def test_parse_command_antenna_less_flags_all_antennas() -> None:
    """A global command reaches every antenna through _apply_intervals."""
    ds = _make_flag_ds()
    parsed = _parse_command("timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'")
    assert parsed is not None
    antenna, _, _ = parsed
    _apply_intervals(ds, [(antenna, 3.0, 6.0)])

    flag = _flag_vals(ds)
    for ant_idx in range(flag.shape[1]):
        np.testing.assert_array_equal(
            flag[0, ant_idx, 0, 0, 3:7], np.array([True, True, True, True])
        )


@pytest.mark.parametrize(
    "cmd",
    [
        "antenna=ea01timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'",
        "antenna=ea01=ea02 timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'",
        "antenna=ea01' timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'",
    ],
)
def test_parse_command_malformed_antenna_returns_none(cmd: str) -> None:
    """An antenna value running into the next field or carrying stray quotes drops the command."""
    assert _parse_command(cmd) is None


def test_parse_command_ignores_other_fields_ending_in_antenna() -> None:
    """'refantenna=' does not supply the antenna field."""
    cmd = "refantenna=ea01 timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'"
    result = _parse_command(cmd)
    assert result is not None
    assert result[0] == "*"


@pytest.mark.parametrize(
    "cmd",
    [
        "mode='clip' clipzeros=True correlation='ABS_ALL'",
        "tolerance=0.0 mode='shadow'",
    ],
)
def test_parse_command_mode_directives_return_none(cmd: str) -> None:
    """Mode directives carry no timerange, so antenna-optional cannot admit them."""
    assert _parse_command(cmd) is None


def test_parse_command_fractional_seconds() -> None:
    """Fractional seconds in timerange are handled."""
    cmd = (
        "antenna='ea01&&*' timerange='2021/02/01/01:02:29.500~2021/02/01/01:02:45.999'"
    )
    result = _parse_command(cmd)
    assert result is not None
    _, t_start, t_end = result
    assert t_start < t_end


# ---------------------------------------------------------------------------
# _parse_user_line: user flag file parsing
# ---------------------------------------------------------------------------


def test_parse_user_line_all_fields() -> None:
    """Standard user flag line with explicit antenna, spw, timerange."""
    line = "antenna='ea05' spw='7' timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'"
    result = _parse_user_line(line)
    assert result is not None
    antenna, spw, t_start, t_end = result
    assert antenna == "ea05"
    assert spw == "7"
    assert t_end > t_start


def test_parse_user_line_wildcard_antenna() -> None:
    """Wildcard '*' antenna → 'all' selection."""
    line = "antenna='*' spw='7' timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'"
    result = _parse_user_line(line)
    assert result is not None
    assert result[0] == "*"


def test_parse_user_line_missing_antenna_defaults_all() -> None:
    """Missing antenna field defaults to '*'."""
    line = "spw='7' timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'"
    result = _parse_user_line(line)
    assert result is not None
    assert result[0] == "*"


def test_parse_user_line_missing_spw_defaults_all() -> None:
    """Missing spw field defaults to '*'."""
    line = "antenna='ea01' timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'"
    result = _parse_user_line(line)
    assert result is not None
    assert result[1] == "*"


def test_parse_user_line_legacy_minus1() -> None:
    """Legacy v2.6 '-1' values are treated as all-select."""
    line = "antenna='-1' spw='-1' timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'"
    result = _parse_user_line(line)
    assert result is not None
    assert result[0] == "*"
    assert result[1] == "*"


def test_parse_user_line_no_timerange_returns_none() -> None:
    """Line without timerange returns None."""
    result = _parse_user_line("antenna='ea01' spw='7'")
    assert result is None


# ---------------------------------------------------------------------------
# _ymd_to_mjd_sec
# ---------------------------------------------------------------------------


def test_ymd_to_mjd_sec_known_epoch() -> None:
    """MJD epoch (1858-11-17 00:00:00) maps to 0.0 seconds."""
    assert _ymd_to_mjd_sec("1858/11/17/00:00:00") == pytest.approx(0.0, abs=1e-3)


def test_ymd_to_mjd_sec_ordering() -> None:
    """Later timestamp produces a larger MJD-sec value."""
    t1 = _ymd_to_mjd_sec("2021/02/01/00:00:00")
    t2 = _ymd_to_mjd_sec("2021/02/01/01:00:00")
    assert t2 == pytest.approx(t1 + 3600.0, abs=1e-3)


# ---------------------------------------------------------------------------
# apply: user-file end-to-end
# ---------------------------------------------------------------------------


def test_apply_user_file_flags_correct_times(tmp_path: Path) -> None:
    """apply() with a user flag file sets the right time samples."""
    ds = _make_flag_ds(n_time=11)
    # time_utc is [0..10] synthetic MJD-sec; convert to real times for the flag file
    # Use dates that map to MJD-sec 3.0 and 6.0 via _ymd_to_mjd_sec
    from tipopac.flags import _MJD_EPOCH
    from datetime import timedelta

    def mjd_sec_to_ymd(mjd_sec: float) -> str:
        dt = _MJD_EPOCH + timedelta(seconds=mjd_sec)
        return dt.strftime("%Y/%m/%d/%H:%M:%S")

    # Set real time_utc values so our flag times make sense
    base = _ymd_to_mjd_sec("2021/02/01/01:00:00")
    time_utc = np.arange(11, dtype=np.float64) + base
    ds["time_utc"].values[:] = time_utc

    t_start_str = mjd_sec_to_ymd(base + 3.0)
    t_end_str = mjd_sec_to_ymd(base + 6.0)

    flag_file = tmp_path / "flags.txt"
    flag_file.write_text(
        f"antenna='ea01' spw='7' timerange='{t_start_str}~{t_end_str}'\n"
    )

    apply(ds, online=False, file=flag_file)

    flag = ds["flag"].values != 0
    spw_idx = int(np.where(ds.coords["spw"].values == 7)[0][0])  # index 1
    ant_idx = int(
        np.where(np.asarray(ds.coords["antenna"].values, dtype=str) == "ea01")[0][0]
    )

    # Times 3-6 relative to base should be flagged for ea01/spw=7
    flagged = flag[0, ant_idx, spw_idx, 0, :]
    expected = np.array(
        [False, False, False, True, True, True, True, False, False, False, False]
    )
    np.testing.assert_array_equal(flagged, expected)

    # Other antenna (ea05) should not be flagged
    ant_idx2 = int(
        np.where(np.asarray(ds.coords["antenna"].values, dtype=str) == "ea05")[0][0]
    )
    assert not flag[0, ant_idx2, spw_idx, 0, :].any()


def test_apply_user_file_comment_and_blank_lines(tmp_path: Path) -> None:
    """apply() skips comment and blank lines in the flag file."""
    ds = _make_flag_ds()
    flag_file = tmp_path / "flags.txt"
    flag_file.write_text("# this is a comment\n\n   \n")
    apply(ds, online=False, file=flag_file)
    assert not ds["flag"].values.any()


@pytest.mark.parametrize(
    ("spw", "flagged"),
    [
        ("7,15", [False, True, True]),
        ("0~7", [True, True, False]),
        ("7,99", [False, True, False]),
    ],
)
def test_apply_interval_accepts_casa_spw_lists(spw: str, flagged: list[bool]) -> None:
    ds = _make_flag_ds()
    assert _apply_interval(ds, "*", spw, t_start=-5.0, t_end=100.0) is None
    np.testing.assert_array_equal(_flag_vals(ds)[0, 0, :, 0, 0], flagged)


@pytest.mark.parametrize(
    ("antenna", "spw", "reason"),
    [
        ("ea99", "*", "unknown antenna"),
        ("*", "7:0~63", "unsupported spw selection"),
        ("*", "3,4", "no spw of"),
    ],
)
def test_apply_user_file_warns_on_lines_that_match_nothing(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    antenna: str,
    spw: str,
    reason: str,
) -> None:
    ds = _make_flag_ds()
    flag_file = tmp_path / "flags.txt"
    flag_file.write_text(
        f"antenna='{antenna}' spw='{spw}' "
        "timerange='1858/11/17/00:00:00~1858/11/17/00:01:00'\n"
    )
    with caplog.at_level(logging.WARNING, logger="tipopac.flags"):
        apply(ds, online=False, file=flag_file)
    assert not ds["flag"].values.any()
    assert any(reason in rec.getMessage() for rec in caplog.records)


def test_apply_online_skipped_when_flag_xml_missing(tmp_path: Path) -> None:
    """An SDM without Flag.xml skips online flags instead of raising."""
    ds = _make_flag_ds()
    ds.attrs["source_format"] = "sdm"
    ds.attrs["source_path"] = str(tmp_path)
    apply(ds, online=True, file=None)
    assert not ds["flag"].values.any()


def test_apply_online_skipped_for_unknown_format() -> None:
    """online=True is ignored for a dataset with no recognised source_format."""
    ds = _make_flag_ds()
    ds.attrs["source_format"] = "other"
    apply(ds, online=True, file=None)
    assert not ds["flag"].values.any()


# ---------------------------------------------------------------------------
# _apply_online_flags_ms: FLAG_CMD with a stubbed casatools.table
# ---------------------------------------------------------------------------


def _stub_flag_cmd(monkeypatch: pytest.MonkeyPatch, commands: list[str]) -> None:
    """Stub casatools.table so _apply_online_flags_ms sees `commands`."""

    class _Table:
        def open(self, path: str) -> None: ...

        def nrows(self) -> int:
            return len(commands)

        def query(self, tql: str) -> "_Table":
            return self

        def getcol(self, name: str) -> list[str]:
            return commands

        def close(self) -> None: ...

    monkeypatch.setattr(
        flags_module, "import_casatools", lambda: SimpleNamespace(table=_Table)
    )


def _ms_flag_ds(tmp_path: Path) -> xr.Dataset:
    ms = tmp_path / "synth.ms"
    (ms / "FLAG_CMD").mkdir(parents=True)
    ds = _make_flag_ds()
    ds.attrs["source_format"] = "ms"
    ds.attrs["source_path"] = str(ms)
    return ds


def test_ms_online_warns_on_dropped_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Commands surviving the REASON filter but not the parser are warned about."""
    good = "antenna='ea01&&*' timerange='1858/11/17/00:00:03~1858/11/17/00:00:06'"
    _stub_flag_cmd(
        monkeypatch, [good, "mode='clip' clipzeros=True", "tolerance=0.0 mode='shadow'"]
    )
    ds = _ms_flag_ds(tmp_path)

    with caplog.at_level(logging.WARNING, logger="tipopac.flags"):
        apply(ds, online=True, file=None)

    assert "Dropped 2 of 3" in caplog.text
    assert "clipzeros" in caplog.text
    np.testing.assert_array_equal(
        _flag_vals(ds)[0, 0, 0, 0, 3:7], np.array([True, True, True, True])
    )


def test_ms_online_warns_on_antenna_less_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A global command is applied to all antennas and announced."""
    _stub_flag_cmd(monkeypatch, ["timerange='1858/11/17/00:00:03~1858/11/17/00:00:06'"])
    ds = _ms_flag_ds(tmp_path)

    with caplog.at_level(logging.WARNING, logger="tipopac.flags"):
        apply(ds, online=True, file=None)

    assert "no antenna field" in caplog.text
    assert _flag_vals(ds)[0, :, 0, 0, 3:7].all()


def test_ms_online_quiet_when_all_commands_parse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No warning when every command parses and names an antenna."""
    _stub_flag_cmd(
        monkeypatch,
        ["antenna='ea01&&*' timerange='1858/11/17/00:00:03~1858/11/17/00:00:06'"],
    )
    ds = _ms_flag_ds(tmp_path)

    with caplog.at_level(logging.WARNING, logger="tipopac.flags"):
        apply(ds, online=True, file=None)

    assert not [r for r in caplog.records if r.name == "tipopac.flags"]


# ---------------------------------------------------------------------------
# _parse_antenna_ids: ASDM antenna-id arrays
# ---------------------------------------------------------------------------


def test_parse_antenna_ids_single() -> None:
    """The common one-antenna form yields a single id."""
    assert _parse_antenna_ids("1 1 Antenna_26") == ["Antenna_26"]


def test_parse_antenna_ids_multiple() -> None:
    """numAntenna > 1 expands to one id per antenna."""
    assert _parse_antenna_ids("1 3 Antenna_0 Antenna_5 Antenna_9") == [
        "Antenna_0",
        "Antenna_5",
        "Antenna_9",
    ]


def test_parse_antenna_ids_malformed_returns_empty() -> None:
    """Fields too short or with a non-integer count yield no ids."""
    assert _parse_antenna_ids("1") == []
    assert _parse_antenna_ids("1 x Antenna_0") == []


# ---------------------------------------------------------------------------
# _apply_online_flags_sdm: Flag.xml end-to-end on a synthetic SDM
# ---------------------------------------------------------------------------


def _write_sdm(tmp_path: Path, flag_rows: str) -> Path:
    """Build a minimal SDM containing only Antenna and Flag tables."""
    sdm = tmp_path / "synth.sdm"
    sdm.mkdir()

    def table(name: str, n_rows: int) -> str:
        return (
            f"<Table><Name>{name}</Name><NumberRows>{n_rows}</NumberRows>"
            f'<Entity entityId="uid://x/{name}" entityIdEncrypted="na" '
            f'entityTypeName="{name}Table" schemaVersion="4" documentVersion="1"/>'
            "</Table>"
        )

    (sdm / "ASDM.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<ASDM>'
        '<Entity entityId="uid://x/asdm" entityIdEncrypted="na" '
        'entityTypeName="ASDM" schemaVersion="4" documentVersion="1"/>'
        "<TimeOfCreation>2021-02-01T01:00:56.000089</TimeOfCreation>"
        f"{table('Antenna', 2)}{table('Flag', 1)}</ASDM>"
    )
    (sdm / "Antenna.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<AntennaTable>'
        "<row><antennaId>Antenna_0</antennaId><name>ea01</name></row>"
        "<row><antennaId>Antenna_1</antennaId><name>ea05</name></row>"
        "</AntennaTable>"
    )
    (sdm / "Flag.xml").write_text(
        f'<?xml version="1.0" encoding="UTF-8"?>\n<FlagTable>{flag_rows}</FlagTable>'
    )
    return sdm


def _flag_row(ant: str, t0: float, t1: float, reason: str) -> str:
    """One Flag.xml row; t0/t1 are MJD-seconds, written out as ASDM nanoseconds."""
    return (
        f"<row><flagId>Flag_0</flagId>"
        f"<startTime>{int(t0 * 1e9)}</startTime>"
        f"<endTime>{int(t1 * 1e9)}</endTime>"
        f"<reason>{reason}</reason>"
        f"<numAntenna>1</numAntenna>"
        f"<antennaId>1 1 {ant}</antennaId></row>"
    )


def _sdm_flag_ds(tmp_path: Path, sdm: Path) -> xr.Dataset:
    ds = _make_flag_ds(n_time=11)
    ds.attrs["source_format"] = "sdm"
    ds.attrs["source_path"] = str(sdm)
    return ds


def test_sdm_flag_xml_applies_interval(tmp_path: Path) -> None:
    """A Flag.xml row flags the matching antenna over its ns-precision interval."""
    pytest.importorskip("sdmpy")
    sdm = _write_sdm(tmp_path, _flag_row("Antenna_0", 3.0, 6.0, "FOCUS_ERROR"))
    ds = _sdm_flag_ds(tmp_path, sdm)

    apply(ds, online=True, file=None)

    flag = ds["flag"].values != 0
    expected = np.array(
        [False, False, False, True, True, True, True, False, False, False, False]
    )
    np.testing.assert_array_equal(flag[0, 0, 0, 0, :], expected)
    assert not flag[:, 1, :, :, :].any(), "ea05 must not be flagged"


def test_sdm_flag_xml_excludes_reasons(tmp_path: Path) -> None:
    """Rows whose reason is in the v2.6 exclusion set are not applied."""
    pytest.importorskip("sdmpy")
    rows = "".join(
        _flag_row("Antenna_0", 0.0, 10.0, r)
        for r in ("ANTENNA_NOT_ON_SOURCE", "SHADOW", "CLIP_ZERO_ALL")
    )
    ds = _sdm_flag_ds(tmp_path, _write_sdm(tmp_path, rows))

    apply(ds, online=True, file=None)

    assert not ds["flag"].values.any()


def test_sdm_flag_xml_multi_antenna_row(tmp_path: Path) -> None:
    """A single row naming several antennas flags each of them."""
    pytest.importorskip("sdmpy")
    row = (
        "<row><flagId>Flag_0</flagId>"
        f"<startTime>{int(3.0 * 1e9)}</startTime>"
        f"<endTime>{int(6.0 * 1e9)}</endTime>"
        "<reason>SUBREFLECTOR_ERROR</reason>"
        "<numAntenna>2</numAntenna>"
        "<antennaId>1 2 Antenna_0 Antenna_1</antennaId></row>"
    )
    ds = _sdm_flag_ds(tmp_path, _write_sdm(tmp_path, row))

    apply(ds, online=True, file=None)

    flag = ds["flag"].values != 0
    for ant_idx in (0, 1):
        np.testing.assert_array_equal(
            flag[0, ant_idx, 0, 0, 3:7], np.array([True, True, True, True])
        )


def test_sdm_flag_xml_unknown_antenna_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A row naming an antenna absent from the dataset is skipped, and reported."""
    pytest.importorskip("sdmpy")
    sdm = _write_sdm(tmp_path, _flag_row("Antenna_99", 0.0, 10.0, "FOCUS_ERROR"))
    ds = _sdm_flag_ds(tmp_path, sdm)

    with caplog.at_level(logging.WARNING, logger="tipopac.flags"):
        apply(ds, online=True, file=None)

    assert not ds["flag"].values.any()
    assert "Dropped 1 of 1" in caplog.text


def test_apply_preserves_existing_flags(tmp_path: Path) -> None:
    """apply() ORs new flags in; pre-existing flags are not cleared."""
    ds = _make_flag_ds(n_time=11)
    # Pre-set a flag at time index 0
    ds["flag"].values[0, 0, 0, 0, 0] = True

    from tipopac.flags import _MJD_EPOCH
    from datetime import timedelta

    def mjd_sec_to_ymd(mjd_sec: float) -> str:
        dt = _MJD_EPOCH + timedelta(seconds=mjd_sec)
        return dt.strftime("%Y/%m/%d/%H:%M:%S")

    base = _ymd_to_mjd_sec("2021/02/01/01:00:00")
    time_utc = np.arange(11, dtype=np.float64) + base
    ds["time_utc"].values[:] = time_utc

    flag_file_path = tmp_path / "flags.txt"
    t_start_str = mjd_sec_to_ymd(base + 5.0)
    t_end_str = mjd_sec_to_ymd(base + 7.0)
    flag_file_path.write_text(
        f"antenna='*' spw='*' timerange='{t_start_str}~{t_end_str}'\n"
    )

    apply(ds, online=False, file=flag_file_path)

    # Time 0 was pre-flagged → still flagged
    assert ds["flag"].values[0, 0, 0, 0, 0]
    # Times 5-7 are newly flagged
    assert ds["flag"].values[0, 0, 0, 0, 5]
    # Time 3 (not in either range) is not flagged
    assert not ds["flag"].values[0, 0, 0, 0, 3]


# ---------------------------------------------------------------------------
# _apply_intervals: batch path must match the per-command path
# ---------------------------------------------------------------------------


def test_apply_intervals_matches_per_command() -> None:
    """The batched online path is equivalent to repeated _apply_interval."""
    commands = [
        ("ea01", 3.0, 6.0),
        ("ea05", 0.0, 2.0),
        ("ea01", 7.0, 20.0),
        ("ea99", 0.0, 10.0),
        ("ea05", -5.0, 1.0),
    ]

    ds_batch = _make_flag_ds()
    _apply_intervals(ds_batch, commands)

    ds_loop = _make_flag_ds()
    for antenna, t_start, t_end in commands:
        _apply_interval(ds_loop, antenna, "*", t_start, t_end)

    np.testing.assert_array_equal(
        ds_batch["flag"].values != 0, ds_loop["flag"].values != 0
    )


def test_apply_intervals_wildcard_antenna() -> None:
    """antenna='*' in a batch flags every antenna."""
    ds = _make_flag_ds()
    _apply_intervals(ds, [("*", 3.0, 6.0)])
    flag = ds["flag"].values != 0
    for ant_idx in (0, 1):
        np.testing.assert_array_equal(
            flag[0, ant_idx, 0, 0, :],
            np.array(
                [False, False, False, True, True, True, True]
                + [False, False, False, False]
            ),
        )


def test_apply_intervals_preserves_existing_flags() -> None:
    """The batch OR does not clear flags already set."""
    ds = _make_flag_ds()
    ds["flag"].values[0, 0, 0, 0, 0] = True
    _apply_intervals(ds, [("ea01", 5.0, 6.0)])
    assert ds["flag"].values[0, 0, 0, 0, 0]
    assert ds["flag"].values[0, 0, 0, 0, 5]


def test_apply_intervals_empty_is_noop() -> None:
    """An empty command batch leaves the flag array untouched."""
    ds = _make_flag_ds()
    _apply_intervals(ds, [])
    assert not ds["flag"].values.any()


def test_online_and_user_flags_compose_as_bits() -> None:
    """Online and user flags on the same cell OR to ONLINE|USER."""
    ds = _make_flag_ds()
    _apply_intervals(ds, [("ea01", 3.0, 6.0)])
    _apply_interval(ds, "ea01", "*", 5.0, 8.0)
    flag = ds["flag"].values[0, 0, 0, 0, :]
    assert ds["flag"].dtype == np.uint8
    assert flag[3] == schema.FlagBit.ONLINE
    assert flag[5] == schema.FlagBit.ONLINE | schema.FlagBit.USER
    assert flag[8] == schema.FlagBit.USER
    assert flag[9] == 0
    assert not (ds["flag"].values[0, 1] != 0).any()


def _shadow_ds() -> xr.Dataset:
    """ea01 sits 35 m south of ea05; both look north, low for t<6 and high after."""
    from tipopac.shadow import _enu_basis

    ds = _make_flag_ds()
    ref = np.array([-1601185.4, -5041977.5, 3554875.9])
    enu = np.array([[0.0, -17.5, 0.0], [0.0, 17.5, 0.0]])
    ds["antenna_position"] = (("antenna", "xyz"), ref + enu @ _enu_basis(ref))
    ds["azimuth"].values[:] = 0.0
    ds["zenith_angle"].values[..., :6] = 80.0
    ds["zenith_angle"].values[..., 6:] = 30.0
    return ds


def test_shadow_sets_only_the_shadow_bit_on_the_blocked_antenna() -> None:
    ds = apply(_shadow_ds(), online=False, file=None)
    flag = ds["flag"].values
    assert (flag[0, 0, :, :, :6] == schema.FlagBit.SHADOW).all()
    assert not flag[0, 0, :, :, 6:].any()
    assert not flag[0, 1].any()
    assert ds.attrs["shadow_tolerance_m"] == 0.0


def test_shadow_composes_with_online_flags() -> None:
    ds = _shadow_ds()
    _apply_intervals(ds, [("ea01", 4.0, 8.0)])
    apply(ds, online=False, file=None)
    flag = ds["flag"].values[0, 0, 0, 0]
    assert flag[2] == schema.FlagBit.SHADOW
    assert flag[5] == schema.FlagBit.ONLINE | schema.FlagBit.SHADOW
    assert flag[7] == schema.FlagBit.ONLINE
    assert flag[9] == 0


def test_shadow_off_or_tolerant_sets_nothing() -> None:
    assert not apply(_shadow_ds(), online=False, file=None, shadow=False)[
        "flag"
    ].values.any()
    ds = apply(_shadow_ds(), online=False, file=None, shadow_tolerance=20.0)
    assert not ds["flag"].values.any()
    assert ds.attrs["shadow_tolerance_m"] == 20.0


def test_shadow_leaves_the_pad_as_no_data() -> None:
    ds = _shadow_ds()
    ds["time_utc"].values[0, -3:] = np.nan
    ds["zenith_angle"].values[..., -3:] = np.nan
    ds["azimuth"].values[..., -3:] = np.nan
    ds["flag"].values[..., -3:] = schema.FlagBit.NO_DATA
    flag = apply(ds, online=False, file=None)["flag"].values
    assert (flag[..., -3:] == schema.FlagBit.NO_DATA).all()


def test_factory_datasets_have_no_shadowing() -> None:
    from tests.factories import make_fitted_dataset, make_tipping_dataset

    for ds in (make_tipping_dataset(), make_fitted_dataset()):
        ds = apply(ds, online=False, file=None)
        assert not (ds["flag"].values & schema.FlagBit.SHADOW).any()


def _drive_ds() -> xr.Dataset:
    """Both antennas hold for t<5, then drive at 0.3 deg/s from t=5."""
    ds = _make_flag_ds(n_time=20)
    ds["zenith_angle"].values[..., 5:] = 45.0 - 0.3 * np.arange(1, 16)
    return ds


def test_drive_sets_only_the_drive_bit_before_onset_plus_settle() -> None:
    ds = apply(_drive_ds(), online=False, file=None)
    flag = ds["flag"].values
    assert (flag[..., :8] == schema.FlagBit.DRIVE).all()
    assert not flag[..., 8:].any()
    assert ds.attrs["drive_settle_s"] == 3.0


def test_drive_composes_with_online_flags() -> None:
    ds = _drive_ds()
    _apply_intervals(ds, [("ea01", 6.0, 9.0)])
    apply(ds, online=False, file=None, drive_settle_s=1.0)
    flag = ds["flag"].values[0, 0, 0, 0]
    assert flag[4] == schema.FlagBit.DRIVE
    assert flag[5] == schema.FlagBit.DRIVE
    assert flag[6] == schema.FlagBit.ONLINE
    assert flag[10] == 0
    assert ds.attrs["drive_settle_s"] == 1.0


def test_drive_off_sets_nothing() -> None:
    ds = apply(_drive_ds(), online=False, file=None, drive=False)
    assert not ds["flag"].values.any()
    assert "drive_settle_s" not in ds.attrs


# ---------------------------------------------------------------------------
# Comma-separated antenna lists and MS query handle cleanup (Phase 2.2 / 2.4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cmd", "expected_ant"),
    [
        (
            "antenna='ea01, ea05' timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'",
            "ea01,ea05",
        ),
        (
            "antenna='ea01&&*, ea05&&*' timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'",
            "ea01,ea05",
        ),
        (
            "antenna=ea01,ea05 timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'",
            "ea01,ea05",
        ),
        (
            "antenna='ea01, *' timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'",
            "*",
        ),
    ],
)
def test_parse_command_comma_separated_antennas(cmd: str, expected_ant: str) -> None:
    result = _parse_command(cmd)
    assert result is not None
    assert result[0] == expected_ant


def test_parse_command_unclosed_quote_returns_none() -> None:
    cmd = "timerange='2021/02/01/00:00:00~2021/02/01/00:05:00' antenna='ea01"
    assert _parse_command(cmd) is None


def test_apply_interval_comma_separated_antennas() -> None:
    ds = _make_flag_ds()
    assert _apply_interval(ds, "ea01, ea05", "*", t_start=3.0, t_end=5.0) is None
    flag = _flag_vals(ds)
    assert flag[0, 0, 0, 0, 3:6].all()
    assert flag[0, 1, 0, 0, 3:6].all()
    assert not flag[0, :, 0, 0, :3].any()


def test_apply_interval_partial_antenna_match_flags_present() -> None:
    ds = _make_flag_ds()
    assert _apply_interval(ds, "ea01,ea99", "*", t_start=3.0, t_end=5.0) is None
    flag = _flag_vals(ds)
    assert flag[0, 0, 0, 0, 3:6].all()
    assert not flag[0, 1].any()


def test_apply_user_file_comma_separated_antennas_and_all_unknown_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    ds = _make_flag_ds()
    flag_file = tmp_path / "flags.txt"
    flag_file.write_text(
        "antenna='ea01, ea05' spw='7' timerange='1858/11/17/00:00:03~1858/11/17/00:00:05'\n"
        "antenna='ea98, ea99' spw='7' timerange='1858/11/17/00:00:03~1858/11/17/00:00:05'\n"
    )
    with caplog.at_level(logging.WARNING, logger="tipopac.flags"):
        apply(ds, online=False, file=flag_file, shadow=False, drive=False)

    flag = _flag_vals(ds)
    assert flag[0, 0, 1, 0, 3:6].all()
    assert flag[0, 1, 1, 0, 3:6].all()
    assert not flag[0, :, 0].any()
    assert any(
        "unknown antenna 'ea98,ea99'" in rec.getMessage() for rec in caplog.records
    )


def test_apply_intervals_comma_separated_antennas_skips_absent_silently() -> None:
    ds = _make_flag_ds()
    _apply_intervals(ds, [("ea01,ea99", 3.0, 5.0), ("ea05, ea98", 7.0, 8.0)])
    flag = _flag_vals(ds)
    assert flag[0, 0, 0, 0, 3:6].all()
    assert not flag[0, 0, 0, 0, 7:9].any()
    assert flag[0, 1, 0, 0, 7:9].all()
    assert not flag[0, 1, 0, 0, 3:6].any()


def test_ms_online_flags_closes_subtable_on_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []

    class _SubTable:
        def nrows(self) -> int:
            return 1

        def getcol(self, name: str) -> list[str]:
            raise RuntimeError("boom reading COMMAND")

        def close(self) -> None:
            events.append("sub.close")

    class _Table:
        def open(self, path: str) -> None:
            events.append("tb.open")

        def nrows(self) -> int:
            return 1

        def query(self, tql: str) -> _SubTable:
            return _SubTable()

        def close(self) -> None:
            events.append("tb.close")

    monkeypatch.setattr(
        flags_module, "import_casatools", lambda: SimpleNamespace(table=_Table)
    )
    ds = _ms_flag_ds(tmp_path)
    with pytest.raises(RuntimeError, match="boom reading COMMAND"):
        apply(ds, online=True, file=None, shadow=False, drive=False)

    assert events == ["tb.open", "sub.close", "tb.close"]


# ---------------------------------------------------------------------------
# Phase 6.6: unified CASA key-value parser, cross-baselines, and '!' negation
# ---------------------------------------------------------------------------


def test_parse_spw_with_spaces_inside_quotes(tmp_path: Path) -> None:
    """spw='0, 7' with spaces inside quotes parses and flags the matching spws."""
    line = (
        "antenna='ea01' spw='0, 7' timerange='1858/11/17/00:00:03~1858/11/17/00:00:05'"
    )
    parsed = _parse_user_line(line)
    assert parsed is not None
    assert parsed[0] == "ea01"
    assert parsed[1] == "0, 7"

    ds = _make_flag_ds()
    flag_file = tmp_path / "flags.txt"
    flag_file.write_text(line + "\n")
    apply(ds, online=False, file=flag_file, shadow=False, drive=False)

    flag = _flag_vals(ds)
    assert flag[0, 0, 0, 0, 3:6].all()
    assert flag[0, 0, 1, 0, 3:6].all()
    assert not flag[0, 0, 2].any()
    assert not flag[0, 1].any()


@pytest.mark.parametrize(
    ("text", "expected_ant", "expected_spw"),
    [
        (
            "antenna= timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'",
            "*",
            "*",
        ),
        (
            "spw= timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'",
            "*",
            "*",
        ),
        (
            "antenna= spw= timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'",
            "*",
            "*",
        ),
        (
            "timerange='2021/02/01/00:00:00~2021/02/01/00:05:00' antenna=",
            "*",
            "*",
        ),
        (
            "antenna='ea01' timerange='2021/02/01/00:00:00~2021/02/01/00:05:00' spw=",
            "ea01",
            "*",
        ),
    ],
)
def test_parse_empty_unquoted_fields_as_wildcard(
    text: str, expected_ant: str, expected_spw: str
) -> None:
    """Empty unquoted key= before whitespace or end-of-line maps to wildcard '*'."""
    cmd = _parse_command(text)
    assert cmd is not None
    assert cmd[0] == expected_ant

    user = _parse_user_line(text)
    assert user is not None
    assert user[0] == expected_ant
    assert user[1] == expected_spw


def test_parse_double_quoted_fields() -> None:
    """Double-quoted antenna, spw, and timerange fields parse identically to single quotes."""
    line = (
        'antenna="ea01, ea05" spw="0, 1" '
        'timerange="2021/02/01/00:00:00~2021/02/01/00:05:00"'
    )
    user = _parse_user_line(line)
    assert user is not None
    assert user[0] == "ea01,ea05"
    assert user[1] == "0, 1"
    assert user[3] > user[2]

    cmd = _parse_command(
        'antenna="ea14&&*" timerange="2021/02/01/00:00:00~2021/02/01/00:05:00"'
    )
    assert cmd is not None
    assert cmd[0] == "ea14"


@pytest.mark.parametrize(
    "line",
    [
        "timerange='2021/02/01/00:00:00~2021/02/01/00:05:00' antenna='ea01",
        'timerange="2021/02/01/00:00:00~2021/02/01/00:05:00" antenna="ea01',
        "timerange='2021/02/01/00:00:00~2021/02/01/00:05:00' spw='0",
        'timerange="2021/02/01/00:00:00~2021/02/01/00:05:00" spw="0, 1',
        "antenna='ea01' timerange='2021/02/01/00:00:00~2021/02/01/00:05:00",
        "antenna='ea01 timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'",
        "antenna='ea01' spw='0, 1 timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'",
    ],
)
def test_parse_unclosed_quotes_rejected(line: str) -> None:
    """Unclosed single or double quotes in antenna, spw, or timerange return None."""
    assert _parse_user_line(line) is None


@pytest.mark.parametrize(
    ("ant_expr", "expected"),
    [
        ("ea01&", "ea01"),
        ("ea01&*", "ea01"),
        ("ea01&&*", "ea01"),
        ("ea01&&ea01", "ea01"),
        ("ea01&ea05", ""),
        ("ea01&&ea05", ""),
        ("ea01&ea01", ""),
        ("ea01&ea05, ea05&&*", "ea05"),
    ],
)
def test_antenna_autocorrelation_vs_cross_baseline_parsing(
    ant_expr: str, expected: str
) -> None:
    """Only autocorrelation forms strip '&'; pure cross-baselines yield ''."""
    cmd = f"antenna='{ant_expr}' timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'"
    parsed = _parse_command(cmd)
    assert parsed is not None
    assert parsed[0] == expected


def test_ms_online_cross_baseline_skipped_silently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Pure cross-baseline online FLAG_CMD rows are skipped silently with no flags."""
    _stub_flag_cmd(
        monkeypatch,
        ["antenna='ea01&ea05' timerange='1858/11/17/00:00:03~1858/11/17/00:00:06'"],
    )
    ds = _ms_flag_ds(tmp_path)

    with caplog.at_level(logging.WARNING, logger="tipopac.flags"):
        apply(ds, online=True, file=None, shadow=False, drive=False)

    assert not ds["flag"].values.any()
    assert not [r for r in caplog.records if r.name == "tipopac.flags"]


def test_user_file_cross_baseline_warns_and_flags_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Pure cross-baseline selections in user flag files warn and flag nothing."""
    ds = _make_flag_ds()
    flag_file = tmp_path / "flags.txt"
    flag_file.write_text(
        "antenna='ea01&ea05' timerange='1858/11/17/00:00:03~1858/11/17/00:00:06'\n"
    )
    with caplog.at_level(logging.WARNING, logger="tipopac.flags"):
        apply(ds, online=False, file=flag_file, shadow=False, drive=False)

    assert not ds["flag"].values.any()
    assert any("cross-baseline" in rec.getMessage() for rec in caplog.records)


@pytest.mark.parametrize(
    "ant_expr",
    [
        "!ea01",
        "!ea01&&*",
        "ea01,!ea05",
        "*, !ea01",
        "-1, !ea01",
        "*, ea01&&&",
        ",",
        " , , ",
    ],
)
def test_antenna_negation_rejected(ant_expr: str) -> None:
    """Negated or malformed antenna lists (even after '*') are rejected (return None)."""
    cmd = f"antenna='{ant_expr}' timerange='2021/02/01/00:00:00~2021/02/01/00:05:00'"
    assert _parse_command(cmd) is None
    assert _parse_user_line(cmd) is None


def test_antenna_negation_warns_in_online_and_user_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """'!' antenna negation emits a warning and sets no flags in both paths."""
    line = "antenna='!ea01' timerange='1858/11/17/00:00:03~1858/11/17/00:00:06'"

    # Online path
    _stub_flag_cmd(monkeypatch, [line])
    ds_online = _ms_flag_ds(tmp_path)
    with caplog.at_level(logging.WARNING, logger="tipopac.flags"):
        apply(ds_online, online=True, file=None, shadow=False, drive=False)
    assert not ds_online["flag"].values.any()
    assert "Dropped 1 of 1" in caplog.text

    # User flag file path
    caplog.clear()
    ds_user = _make_flag_ds()
    flag_file = tmp_path / "neg_flags.txt"
    flag_file.write_text(line + "\n")
    with caplog.at_level(logging.WARNING, logger="tipopac.flags"):
        apply(ds_user, online=False, file=flag_file, shadow=False, drive=False)
    assert not ds_user["flag"].values.any()
    assert "Could not parse user flag line" in caplog.text
