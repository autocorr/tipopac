"""Unit tests for tipopac.caltables (design.md §9.2)."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import xarray as xr

from tipopac import caltable_meta, caltables
from tipopac._casa import import_casatools
from tipopac._caltable_schema import table_desc
from tipopac.caltables import (
    _build_opacity_rows,
    _build_tcal_rows,
    write_opacity,
    write_tcal,
)
from tipopac.fit import fit_dataset

from tests.conftest import SDM_PATH
from tests.factories import make_tipping_dataset


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_tip_ds(**kwargs: object) -> xr.Dataset:
    defaults: dict[str, object] = {
        "T0_R": 50.0,
        "T0_L": 50.0,
        "seed": 0,
        "n_scan": 2,
        "n_ant": 3,
        "n_spw": 2,
        "with_cmb": False,
        "per_cell_noise": True,
        "attrs": {
            "source_path": "fake.ms",
            "source_format": "ms",
            "observatory": "VLA",
        },
    }
    return make_tipping_dataset(**{**defaults, **kwargs})  # type: ignore[arg-type]


def _make_fitted_ds(**kwargs: object) -> xr.Dataset:
    ds = _make_tip_ds(**kwargs)  # type: ignore[arg-type]
    fit_dataset(ds, "tau_per_antenna")
    return ds


def _make_tcalsolve_ds(**kwargs: object) -> xr.Dataset:
    ds = _make_tip_ds(**kwargs)  # type: ignore[arg-type]
    fit_dataset(ds, "tcal_solve")
    return ds


# ---------------------------------------------------------------------------
# _build_opacity_rows
# ---------------------------------------------------------------------------


def test_build_opacity_rows_count() -> None:
    n_scan, n_ant, n_spw = 2, 3, 2
    ds = _make_fitted_ds(n_scan=n_scan, n_ant=n_ant, n_spw=n_spw)
    rows = _build_opacity_rows(ds)
    assert len(rows) == n_scan * n_ant * n_spw


def test_build_opacity_rows_ordering() -> None:
    """scan slow, then spw, then antenna fastest — the gencal 'opac' order."""
    n_scan, n_ant, n_spw = 2, 3, 2
    ds = _make_fitted_ds(n_scan=n_scan, n_ant=n_ant, n_spw=n_spw)
    rows = _build_opacity_rows(ds)
    k = 0
    for i in range(n_scan):
        for s in range(n_spw):
            for a in range(n_ant):
                row = rows[k]
                assert row["SCAN_NUMBER"] == int(ds.coords["scan"].values[i])
                assert row["ANTENNA1"] == a
                assert row["SPECTRAL_WINDOW_ID"] == int(ds.coords["spw"].values[s])
                k += 1


def test_build_opacity_rows_time() -> None:
    ds = _make_fitted_ds(n_scan=2, n_ant=1, n_spw=1)
    rows = _build_opacity_rows(ds)
    for i in range(2):
        expected = float(
            (
                ds.coords["scan_time_start"].values[i]
                + ds.coords["scan_time_end"].values[i]
            )
            / 2.0
        )
        assert math.isclose(rows[i]["TIME"], expected)


def test_build_opacity_rows_successful_scan() -> None:
    ds = _make_fitted_ds(n_scan=1, n_ant=1, n_spw=1)
    row = _build_opacity_rows(ds)[0]
    # Good data → unflagged with positive tau and SNR
    assert not row["FLAG"][0, 0]
    assert row["FPARAM"][0, 0] > 0.0
    assert row["SNR"][0, 0] > 0.0
    assert row["PARAMERR"][0, 0] > 0.0


def test_build_opacity_rows_failed_scan() -> None:
    ds = _make_fitted_ds(n_scan=1, n_ant=1, n_spw=1)
    # Force all fits to fail by overwriting fit_success
    ds["fit_success"].values[:] = False
    row = _build_opacity_rows(ds)[0]
    assert row["FLAG"][0, 0]
    assert row["FPARAM"][0, 0] == 0.0
    assert row["PARAMERR"][0, 0] == 0.0
    assert row["SNR"][0, 0] == 1.0


def test_build_opacity_rows_tau_is_antenna_weighted_mean() -> None:
    """Every antenna in a (scan, spw) carries the same 1/σ²-weighted τ."""
    ds = _make_fitted_ds(n_scan=1, n_ant=2, n_spw=1)
    ds["tau_zenith"].values[0, :, 0] = [0.10, 0.20]
    ds["tau_err"].values[0, :, 0] = [0.01, 0.02]

    rows = _build_opacity_rows(ds)
    assert len(rows) == 2
    # w = [1e4, 2.5e3] → mean 0.12, σ = (1/1.25e4)**0.5
    for row in rows:
        assert math.isclose(row["FPARAM"][0, 0], 0.12, rel_tol=1e-6)
        assert math.isclose(row["PARAMERR"][0, 0], (1.0 / 1.25e4) ** 0.5, rel_tol=1e-6)
        assert not row["FLAG"][0, 0]


def test_build_opacity_rows_one_bad_antenna_does_not_flag_the_block() -> None:
    """A screened-out antenna still gets the block's τ — opacity is a sky property."""
    ds = _make_fitted_ds(n_scan=1, n_ant=2, n_spw=1)
    ds["fit_success"].values[0, 1, 0] = False

    rows = _build_opacity_rows(ds)
    assert [bool(r["FLAG"][0, 0]) for r in rows] == [False, False]
    assert rows[0]["FPARAM"][0, 0] == rows[1]["FPARAM"][0, 0]


def test_build_opacity_rows_excludes_unsuccessful_fits_from_the_mean() -> None:
    """Unlike measured_opacity_table, only fit_success cells reach the caltable."""
    ds = _make_fitted_ds(n_scan=1, n_ant=2, n_spw=1)
    ds["tau_zenith"].values[0, :, 0] = [0.10, 0.99]
    ds["tau_err"].values[0, :, 0] = [0.01, 0.01]
    ds["fit_success"].values[0, 1, 0] = False

    row = _build_opacity_rows(ds)[0]
    assert math.isclose(row["FPARAM"][0, 0], 0.10, rel_tol=1e-6)


def test_build_opacity_rows_array_shapes() -> None:
    ds = _make_fitted_ds(n_scan=1, n_ant=1, n_spw=1)
    row = _build_opacity_rows(ds)[0]
    assert row["FPARAM"].shape == (1, 1)
    assert row["PARAMERR"].shape == (1, 1)
    assert row["FLAG"].shape == (1, 1)
    assert row["SNR"].shape == (1, 1)


def test_build_opacity_rows_fixed_fields() -> None:
    ds = _make_fitted_ds(n_scan=1, n_ant=1, n_spw=1)
    row = _build_opacity_rows(ds)[0]
    assert row["FIELD_ID"] == -1
    assert row["ANTENNA2"] == -1


# ---------------------------------------------------------------------------
# _build_tcal_rows
# ---------------------------------------------------------------------------


def test_build_tcal_rows_count() -> None:
    n_scan, n_ant, n_spw = 2, 3, 2
    ds = _make_tcalsolve_ds(n_scan=n_scan, n_ant=n_ant, n_spw=n_spw)
    rows = _build_tcal_rows(ds)
    assert len(rows) == n_scan * n_ant * n_spw


def test_build_tcal_rows_noise_cal_shape() -> None:
    ds = _make_tcalsolve_ds(n_scan=1, n_ant=1, n_spw=1)
    row = _build_tcal_rows(ds)[0]
    assert row["NOISE_CAL"].shape == (2, 2)


def test_build_tcal_rows_zero_row1() -> None:
    ds = _make_tcalsolve_ds(n_scan=1, n_ant=1, n_spw=1)
    row = _build_tcal_rows(ds)[0]
    np.testing.assert_array_equal(row["NOISE_CAL"][1], [0.0, 0.0])


def test_build_tcal_rows_noise_cal_values() -> None:
    ds = _make_tcalsolve_ds(n_scan=1, n_ant=2, n_spw=1)
    rows = _build_tcal_rows(ds)
    tcal_R = float(ds["tcal_fit"].values[0, 0, 0, 0])
    tcal_L = float(ds["tcal_fit"].values[0, 0, 0, 1])
    assert np.isfinite(tcal_R) and np.isfinite(tcal_L)
    np.testing.assert_allclose(rows[0]["NOISE_CAL"][0], [tcal_R, tcal_L])


def test_build_tcal_rows_cal_load_names() -> None:
    ds = _make_tcalsolve_ds(n_scan=1, n_ant=1, n_spw=1)
    row = _build_tcal_rows(ds)[0]
    assert row["NUM_CAL_LOAD"] == 2
    assert row["NUM_RECEPTOR"] == 2
    assert row["CAL_LOAD_NAMES"][0, 0] == "NOISE_TUBE_LOAD"
    assert row["CAL_LOAD_NAMES"][1, 0] == "SOLAR_FILTER"


# ---------------------------------------------------------------------------
# write_tcal guard
# ---------------------------------------------------------------------------


def test_write_tcal_requires_tcal_vars(tmp_path: object) -> None:
    ds = _make_fitted_ds(n_scan=1, n_ant=1, n_spw=1).drop_vars("tcal_fit")
    with pytest.raises(ValueError, match="tcal_fit"):
        write_tcal(ds, tmp_path / "t.cal")  # type: ignore[arg-type]


def test_write_tcal_guard_ignores_the_mode_attr(tmp_path: object) -> None:
    # The old guard tested attrs["mode"] == "tcal_solve", but api.fit overwrites
    # that with the public label, so no API-produced dataset could ever pass.
    # Missing vars must now be the only path that raises.
    ds = _make_fitted_ds(n_scan=1, n_ant=1, n_spw=1)
    ds.attrs["mode"] = "independent_tau"
    with pytest.raises(ValueError, match="tcal_fit"):
        write_tcal(ds.drop_vars("tcal_fit"), tmp_path / "t.cal")  # type: ignore[arg-type]
    # With both vars present the guard passes and the row builder runs.
    assert len(_build_tcal_rows(ds)) == 1


def test_build_tcal_rows_falls_back_to_tcal_ref() -> None:
    ds = _make_tcalsolve_ds(n_scan=1, n_ant=2, n_spw=1)
    assert np.all(np.isfinite(ds["tcal_fit"].values[0, 0, 0, :]))
    ds["tcal_fit"].values[0, 0, 0, :] = np.nan
    row = _build_tcal_rows(ds)[0]
    np.testing.assert_allclose(
        row["NOISE_CAL"][0], ds["tcal_ref"].values[0, 0, :], rtol=1e-6
    )


# ---------------------------------------------------------------------------
# write_opacity guard
# ---------------------------------------------------------------------------


def test_write_opacity_requires_fit_vars(tmp_path: Path) -> None:
    ds = _make_tip_ds(n_scan=1, n_ant=1, n_spw=1)
    with pytest.raises(ValueError) as exc:
        write_opacity(ds, tmp_path / "o.cal")
    for name in ("tau_zenith", "tau_err", "fit_success"):
        assert name in str(exc.value)


@pytest.mark.parametrize("var", ["tau_zenith", "tau_err", "fit_success"])
def test_write_opacity_requires_each_fit_var(tmp_path: Path, var: str) -> None:
    ds = _make_fitted_ds(n_scan=1, n_ant=1, n_spw=1).drop_vars(var)
    with pytest.raises(ValueError, match=var):
        write_opacity(ds, tmp_path / "o.cal")


def test_write_opacity_guard_precedes_casa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guard runs before createcaltable, so no partial table is left behind."""

    def _boom() -> None:
        raise AssertionError("casatools imported before the guard raised")

    monkeypatch.setattr(caltables, "import_casatools", _boom)
    ds = _make_tip_ds(n_scan=1, n_ant=1, n_spw=1)
    with pytest.raises(ValueError, match="tau_zenith"):
        write_opacity(ds, tmp_path / "o.cal")


# ---------------------------------------------------------------------------
# Frozen table descriptions and synthesized subtables
# ---------------------------------------------------------------------------


def _meta(n_ant: int = 2, n_spw: int = 3) -> caltable_meta.CaltableMeta:
    return caltable_meta.CaltableMeta(
        source_name="fake.sdm",
        telescope="EVLA",
        ant_name=np.array([f"ea{i:02d}" for i in range(n_ant)]),
        ant_station=np.array([f"W{i}" for i in range(n_ant)]),
        ant_position=np.arange(n_ant * 3, dtype=np.float64).reshape(n_ant, 3),
        ant_offset=np.zeros((n_ant, 3)),
        ant_dish_diameter=np.full(n_ant, 25.0),
        spw_name=np.array([f"EVLA_KU#A#{i}" for i in range(n_spw)]),
        spw_ref_frequency=np.full(n_spw, 2.0e10) + np.arange(n_spw) * 1.28e8,
        spw_total_bandwidth=np.full(n_spw, 1.28e8),
        spw_net_sideband=np.full(n_spw, 2, dtype=np.int32),
    )


@pytest.mark.parametrize(
    "name",
    [
        "MAIN",
        "ANTENNA",
        "SPECTRAL_WINDOW",
        "FIELD",
        "OBSERVATION",
        "HISTORY",
        "CALDEVICE",
    ],
)
def test_table_desc_returns_an_independent_copy(name: str) -> None:
    first = table_desc(name)
    first.pop(next(iter(first)))
    assert table_desc(name) != first


def test_topac_main_desc_matches_the_written_columns() -> None:
    desc = table_desc("MAIN")
    assert set(desc) == {
        "TIME",
        "FIELD_ID",
        "SPECTRAL_WINDOW_ID",
        "ANTENNA1",
        "ANTENNA2",
        "INTERVAL",
        "SCAN_NUMBER",
        "OBSERVATION_ID",
        "FPARAM",
        "PARAMERR",
        "FLAG",
        "SNR",
        "WEIGHT",
    }
    assert desc["TIME"]["keywords"]["MEASINFO"]["type"] == "epoch"
    for name in ("FPARAM", "PARAMERR", "FLAG", "SNR", "WEIGHT"):
        assert desc[name]["ndim"] == -1


def test_spectral_window_rows_collapse_the_channel_axis() -> None:
    """A TOpac solution is one value per spw, so the subtable carries one channel."""
    rows = caltables._spectral_window_rows(_meta(n_spw=3))
    assert len(rows) == 3
    for s, row in enumerate(rows):
        assert row["NUM_CHAN"] == 1
        assert row["CHAN_FREQ"] == pytest.approx([row["REF_FREQUENCY"] + 1.28e8 / 2])
        for col in ("CHAN_WIDTH", "EFFECTIVE_BW", "RESOLUTION"):
            assert row[col] == pytest.approx([row["TOTAL_BANDWIDTH"]])
        assert row["NAME"] == f"EVLA_KU#A#{s}"
        assert row["MEAS_FREQ_REF"] == caltable_meta.MEAS_FREQ_REF


def test_antenna_rows_follow_source_order_and_default_the_absent_fields() -> None:
    rows = caltables._antenna_rows(_meta(n_ant=2))
    assert [r["NAME"] for r in rows] == ["ea00", "ea01"]
    assert all(r["MOUNT"] == caltable_meta.ANTENNA_MOUNT for r in rows)
    assert all(r["TYPE"] == caltable_meta.ANTENNA_TYPE for r in rows)


def test_field_subtable_is_never_empty() -> None:
    """A zero-row FIELD segfaults CASA's caltable reader; every row is FIELD_ID -1."""
    assert len(caltables._field_rows()) == 1


def test_observation_row_spans_the_scans_the_table_covers() -> None:
    ds = _make_fitted_ds(n_scan=2, n_ant=1, n_spw=1)
    row = caltables._observation_rows(ds, _meta())[0]
    assert row["TIME_RANGE"][0] == pytest.approx(
        float(ds.coords["scan_time_start"].values.min())
    )
    assert row["TIME_RANGE"][1] == pytest.approx(
        float(ds.coords["scan_time_end"].values.max())
    )
    assert row["TELESCOPE_NAME"] == "EVLA"


def test_check_spw_ids_rejects_a_non_sequential_table() -> None:
    """SPECTRAL_WINDOW is indexed by row position, so ids must match positions."""
    with pytest.raises(ValueError, match="row position"):
        caltable_meta._check_spw_ids(["SpectralWindow_0", "SpectralWindow_7"])


# ---------------------------------------------------------------------------
# Antenna-ID resolution, safe overwrite, and handle cleanup (Phase 2.4)
# ---------------------------------------------------------------------------


def _stub_casa_for_caltables(
    monkeypatch: pytest.MonkeyPatch,
    source_ants: list[str],
    *,
    n_source_spw: int = 4,
    fail_on_putcell: bool = False,
) -> dict[str, Any]:
    """Stub casatools.table / calibrater to record written rows and handle lifecycles."""
    state: dict[str, Any] = {
        "rows": {},
        "open_handles": 0,
        "closed_handles": 0,
    }

    class _Table:
        def __init__(self) -> None:
            self._path: Path | None = None
            self._is_open = False
            self._nrows = 0

        def _mark_open(self, path: str) -> None:
            self._path = Path(path)
            if not self._is_open:
                self._is_open = True
                state["open_handles"] += 1

        def open(self, path: str, nomodify: bool = True) -> None:
            self._mark_open(path)
            assert self._path is not None
            if self._path.name == "ANTENNA":
                self._nrows = len(source_ants)
            elif self._path.name == "SPECTRAL_WINDOW":
                self._nrows = n_source_spw
            else:
                self._nrows = len(state["rows"].get(str(self._path), []))

        def create(self, path: str, tabledesc: dict[str, Any]) -> bool:
            p = Path(path)
            if p.exists():
                raise RuntimeError(f"table already exists at {p}")
            p.mkdir(parents=True)
            (p / "table.dat").write_bytes(b"")
            self._mark_open(path)
            state["rows"][str(p)] = []
            self._nrows = 0
            return True

        def putinfo(self, info: dict[str, str]) -> None:
            pass

        def putkeyword(self, name: str, value: Any) -> None:
            pass

        def nrows(self) -> int:
            return self._nrows

        def getcol(self, name: str) -> list[str]:
            if name == "NAME":
                return list(source_ants)
            raise KeyError(name)

        def copy(
            self,
            newtablename: str,
            deep: bool = False,
            valuecopy: bool = False,
            norows: bool = False,
            returnobject: bool = False,
        ) -> "_Table":
            p = Path(newtablename)
            if p.exists():
                raise RuntimeError(f"table already exists at {p}")
            p.mkdir(parents=True)
            (p / "table.dat").write_bytes(b"")
            state["rows"][str(p)] = []
            newtab = _Table()
            newtab._mark_open(newtablename)
            return newtab

        def addrows(self, n: int) -> None:
            assert self._path is not None
            bucket = state["rows"].setdefault(str(self._path), [])
            bucket.extend({} for _ in range(n))
            self._nrows = len(bucket)

        def putcell(self, col: str, rownr: int, val: Any) -> None:
            if fail_on_putcell:
                raise RuntimeError("boom in putcell")
            assert self._path is not None
            state["rows"][str(self._path)][rownr][col] = val

        def flush(self) -> None:
            pass

        def close(self) -> None:
            if self._is_open:
                self._is_open = False
                state["open_handles"] -= 1
                state["closed_handles"] += 1

    class _Calibrater:
        def __init__(self) -> None:
            self._is_open = False

        def open(self, ms: str, *args: Any) -> None:
            self._is_open = True
            state["open_handles"] += 1

        def createcaltable(self, path: str, *args: Any) -> None:
            p = Path(path)
            if p.exists():
                raise RuntimeError(f"caltable already exists at {p}")
            p.mkdir(parents=True)
            (p / "table.dat").write_bytes(b"")
            state["rows"][str(p)] = []

        def close(self) -> None:
            if self._is_open:
                self._is_open = False
                state["open_handles"] -= 1
                state["closed_handles"] += 1

    monkeypatch.setattr(
        caltables,
        "import_casatools",
        lambda: SimpleNamespace(
            table=_Table,
            calibrater=_Calibrater,
            version_string=lambda: "6.6.0",
        ),
    )
    return state


def _make_fake_ms(
    tmp_path: Path,
    *,
    with_caldevice: bool = True,
    with_spw: bool = True,
) -> Path:
    ms = tmp_path / "source.ms"
    (ms / "ANTENNA").mkdir(parents=True)
    (ms / "table.dat").write_bytes(b"")
    if with_spw:
        (ms / "SPECTRAL_WINDOW").mkdir(parents=True)
    if with_caldevice:
        (ms / "CALDEVICE").mkdir(parents=True)
    return ms


def test_build_rows_respects_explicit_ant_ids() -> None:
    ds = _make_tcalsolve_ds(n_scan=1, n_ant=3, n_spw=1)
    # Assign distinct per-antenna tcal_fit values so positional indexing is verified.
    ds["tcal_fit"].values[0, :, 0, 0] = [10.0, 20.0, 30.0]
    ds["tcal_fit"].values[0, :, 0, 1] = [11.0, 21.0, 31.0]
    sliced = ds.sel(
        antenna=[ds.coords["antenna"].values[2], ds.coords["antenna"].values[0]]
    )

    op_rows = _build_opacity_rows(sliced, ant_ids=[2, 0])
    assert [r["ANTENNA1"] for r in op_rows] == [2, 0]

    tc_rows = _build_tcal_rows(sliced, ant_ids=[2, 0])
    assert [r["ANTENNA_ID"] for r in tc_rows] == [2, 0]
    np.testing.assert_allclose(tc_rows[0]["NOISE_CAL"][0], [30.0, 31.0])
    np.testing.assert_allclose(tc_rows[1]["NOISE_CAL"][0], [10.0, 11.0])


@pytest.mark.parametrize("fmt", ["ms", "sdm"])
def test_write_opacity_and_tcal_preserve_source_ant_ids_for_sliced_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str
) -> None:
    """TOpac spans all source antennas (sky opacity); Tcal stays scoped to sliced ant_ids."""
    ds = _make_tcalsolve_ds(n_scan=1, n_ant=3, n_spw=1)
    source_ants = [str(a) for a in ds.coords["antenna"].values]
    ds["tcal_fit"].values[0, :, 0, 0] = [10.0, 20.0, 30.0]
    ds["tcal_fit"].values[0, :, 0, 1] = [11.0, 21.0, 31.0]

    if fmt == "ms":
        src = _make_fake_ms(tmp_path)
    else:
        src = tmp_path / "source.sdm"
        src.mkdir()
        meta = dataclasses.replace(
            _meta(n_ant=3, n_spw=2), ant_name=np.array(source_ants)
        )
        monkeypatch.setattr(caltable_meta, "from_sdm", lambda p: meta)

    sliced = ds.sel(antenna=[source_ants[2], source_ants[0]])
    sliced.attrs["source_format"] = fmt
    sliced.attrs["source_path"] = str(src)

    state = _stub_casa_for_caltables(monkeypatch, source_ants)
    op_out = tmp_path / "out.opacity"
    tc_out = tmp_path / "out.tcal"
    write_opacity(sliced, op_out)
    write_tcal(sliced, tc_out)

    op_rows = state["rows"][str(op_out)]
    assert [r["ANTENNA1"] for r in op_rows] == [0, 1, 2]
    assert all(r["FPARAM"][0, 0] == op_rows[0]["FPARAM"][0, 0] for r in op_rows)
    assert all(r["PARAMERR"][0, 0] == op_rows[0]["PARAMERR"][0, 0] for r in op_rows)
    assert [r["ANTENNA_ID"] for r in state["rows"][str(tc_out)]] == [2, 0]
    np.testing.assert_allclose(
        state["rows"][str(tc_out)][0]["NOISE_CAL"][0], [30.0, 31.0]
    )
    np.testing.assert_allclose(
        state["rows"][str(tc_out)][1]["NOISE_CAL"][0], [10.0, 11.0]
    )
    assert state["open_handles"] == 0
    assert state["closed_handles"] > 0


@pytest.mark.parametrize("fmt", ["ms", "sdm"])
@pytest.mark.parametrize("writer", [write_opacity, write_tcal])
def test_writers_raise_on_unknown_antenna_without_deleting_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str, writer: Any
) -> None:
    ds = _make_tcalsolve_ds(n_scan=1, n_ant=2, n_spw=1)
    if fmt == "ms":
        src = _make_fake_ms(tmp_path)
    else:
        src = tmp_path / "source.sdm"
        src.mkdir()
        monkeypatch.setattr(
            caltable_meta,
            "from_sdm",
            lambda p: dataclasses.replace(
                _meta(n_ant=1, n_spw=1), ant_name=np.array(["ea99"])
            ),
        )
    ds.attrs["source_format"] = fmt
    ds.attrs["source_path"] = str(src)

    state = _stub_casa_for_caltables(monkeypatch, ["ea99"])

    existing = tmp_path / "existing.cal"
    existing.mkdir()
    (existing / "table.dat").write_bytes(b"")
    sentinel = existing / "keep.txt"
    sentinel.write_text("preserve me")

    with pytest.raises(ValueError, match="not found in source ANTENNA table"):
        writer(ds, existing)

    assert sentinel.exists(), (
        "existing output directory must not be deleted on validation error"
    )
    assert state["open_handles"] == 0


def test_writers_preserve_existing_output_on_missing_vars_or_source(
    tmp_path: Path,
) -> None:
    existing = tmp_path / "existing.cal"
    existing.mkdir()
    (existing / "table.dat").write_bytes(b"")
    sentinel = existing / "keep.txt"
    sentinel.write_text("preserve me")

    ds_unfit = _make_tip_ds(n_scan=1, n_ant=1, n_spw=1)
    with pytest.raises(ValueError, match="tau_zenith"):
        write_opacity(ds_unfit, existing)
    assert sentinel.exists()

    ds_missing_src = _make_tcalsolve_ds(n_scan=1, n_ant=1, n_spw=1)
    ds_missing_src.attrs["source_path"] = str(tmp_path / "does_not_exist.ms")
    with pytest.raises(FileNotFoundError):
        write_tcal(ds_missing_src, existing)
    assert sentinel.exists()

    ms_no_caldev = _make_fake_ms(tmp_path, with_caldevice=False)
    ds_missing_src.attrs["source_path"] = str(ms_no_caldev)
    with pytest.raises(FileNotFoundError, match="CALDEVICE"):
        write_tcal(ds_missing_src, existing)
    assert sentinel.exists()


@pytest.mark.parametrize("fmt", ["ms", "sdm"])
@pytest.mark.parametrize("writer", [write_opacity, write_tcal])
def test_writers_overwrite_existing_output_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str, writer: Any
) -> None:
    ds = _make_tcalsolve_ds(n_scan=1, n_ant=2, n_spw=1)
    source_ants = [str(a) for a in ds.coords["antenna"].values]
    if fmt == "ms":
        src = _make_fake_ms(tmp_path)
    else:
        src = tmp_path / "source.sdm"
        src.mkdir()
        meta = dataclasses.replace(
            _meta(n_ant=2, n_spw=1), ant_name=np.array(source_ants)
        )
        monkeypatch.setattr(caltable_meta, "from_sdm", lambda p: meta)
    ds.attrs["source_format"] = fmt
    ds.attrs["source_path"] = str(src)

    state = _stub_casa_for_caltables(monkeypatch, source_ants)
    out = tmp_path / "out.cal"
    out.mkdir()
    (out / "table.dat").write_bytes(b"")
    stale = out / "stale.txt"
    stale.write_text("old")

    writer(ds, out)
    assert out.is_dir()
    assert not stale.exists()
    assert len(state["rows"][str(out)]) == 2
    assert state["open_handles"] == 0


@pytest.mark.parametrize("fmt", ["ms", "sdm"])
@pytest.mark.parametrize("writer", [write_opacity, write_tcal])
def test_writers_close_handles_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str, writer: Any
) -> None:
    ds = _make_tcalsolve_ds(n_scan=1, n_ant=2, n_spw=1)
    source_ants = [str(a) for a in ds.coords["antenna"].values]
    if fmt == "ms":
        src = _make_fake_ms(tmp_path)
    else:
        src = tmp_path / "source.sdm"
        src.mkdir()
        meta = dataclasses.replace(
            _meta(n_ant=2, n_spw=1), ant_name=np.array(source_ants)
        )
        monkeypatch.setattr(caltable_meta, "from_sdm", lambda p: meta)
    ds.attrs["source_format"] = fmt
    ds.attrs["source_path"] = str(src)

    state = _stub_casa_for_caltables(monkeypatch, source_ants, fail_on_putcell=True)
    with pytest.raises(RuntimeError, match="boom in putcell"):
        writer(ds, tmp_path / "fail.cal")

    assert state["open_handles"] == 0
    assert state["closed_handles"] > 0


# ---------------------------------------------------------------------------
# Phase 6.1 & 6.2 regressions: shared-τ SNR/PARAMERR, path safety, spw bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["tcal_solve", "independent_tau_solve"])
def test_build_opacity_rows_shared_tau_preserves_joint_err_and_snr(mode: str) -> None:
    """Shared-τ TOpac rows carry the exact joint PARAMERR and SNR across N live + M dead antennas."""
    from tipopac.schema import FlagBit

    ds = _make_tip_ds(n_scan=1, n_ant=7, n_spw=1, tau0=0.05, noise_K=0.05)
    # 5 live antennas + 2 fully ONLINE-flagged dead antennas.
    ds["flag"].values[0, 5:, 0, :, :] = FlagBit.ONLINE
    fit_dataset(ds, "tcal_solve", spillover_model=False)
    ds.attrs["mode"] = mode

    joint_tau = float(ds["tau_zenith"].values[0, 0, 0])
    joint_err = float(ds["tau_err"].values[0, 0, 0])
    expected_snr = abs(joint_tau) / joint_err

    rows = _build_opacity_rows(ds)
    assert len(rows) == 7
    for row in rows:
        assert not bool(row["FLAG"][0, 0])
        assert row["FPARAM"][0, 0] == pytest.approx(joint_tau, rel=1e-6)
        assert row["PARAMERR"][0, 0] == pytest.approx(joint_err, rel=1e-6)
        assert row["SNR"][0, 0] == pytest.approx(expected_snr, rel=1e-6)


@pytest.mark.parametrize("fmt", ["ms", "sdm"])
@pytest.mark.parametrize("writer", [write_opacity, write_tcal])
def test_writers_refuse_non_caltable_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str, writer: Any
) -> None:
    """A non-empty directory without table.dat (e.g. parent output_dir) must never be rmtree'd."""
    ds = _make_tcalsolve_ds(n_scan=1, n_ant=2, n_spw=1)
    source_ants = [str(a) for a in ds.coords["antenna"].values]
    if fmt == "ms":
        src = _make_fake_ms(tmp_path)
    else:
        src = tmp_path / "source.sdm"
        src.mkdir()
        meta = dataclasses.replace(
            _meta(n_ant=2, n_spw=1), ant_name=np.array(source_ants)
        )
        monkeypatch.setattr(caltable_meta, "from_sdm", lambda p: meta)
    ds.attrs["source_format"] = fmt
    ds.attrs["source_path"] = str(src)
    state = _stub_casa_for_caltables(monkeypatch, source_ants)

    out_dir = tmp_path / "run_outputs"
    out_dir.mkdir()
    keep = out_dir / "tipopac.nc"
    keep.write_text("precious data")

    with pytest.raises(FileExistsError, match="table.dat"):
        writer(ds, out_dir)
    assert keep.exists()
    assert state["open_handles"] == 0


@pytest.mark.parametrize("fmt", ["ms", "sdm"])
@pytest.mark.parametrize("writer", [write_opacity, write_tcal])
def test_writers_refuse_source_parent_and_cwd_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str, writer: Any
) -> None:
    """Refuse overwriting source, a parent of source, or cwd / a parent of cwd."""
    ds = _make_tcalsolve_ds(n_scan=1, n_ant=2, n_spw=1)
    source_ants = [str(a) for a in ds.coords["antenna"].values]
    if fmt == "ms":
        src = _make_fake_ms(tmp_path)
    else:
        src = tmp_path / "source.sdm"
        src.mkdir()
        (src / "table.dat").write_bytes(b"")
        meta = dataclasses.replace(
            _meta(n_ant=2, n_spw=1), ant_name=np.array(source_ants)
        )
        monkeypatch.setattr(caltable_meta, "from_sdm", lambda p: meta)
    ds.attrs["source_format"] = fmt
    ds.attrs["source_path"] = str(src)
    state = _stub_casa_for_caltables(monkeypatch, source_ants)

    # Even though an MS contains table.dat, overwriting source or its parent is forbidden.
    with pytest.raises(ValueError, match="source directory"):
        writer(ds, src)
    assert src.is_dir()

    with pytest.raises(ValueError, match="source directory"):
        writer(ds, src.parent)
    assert src.is_dir()

    # Writing inside the source MS/SDM (including over an MS subtable that has
    # its own table.dat, or creating a new child path inside source) is forbidden.
    if fmt == "ms":
        for sub in ("ANTENNA", "CALDEVICE"):
            sub_dir = src / sub
            (sub_dir / "table.dat").write_bytes(b"")
            with pytest.raises(ValueError, match="source directory"):
                writer(ds, sub_dir)
            assert (sub_dir / "table.dat").is_file()
    with pytest.raises(ValueError, match="source directory"):
        writer(ds, src / "new_child.cal")
    assert not (src / "new_child.cal").exists()

    # Overwriting cwd or a parent of cwd (distinct from source.parent) is forbidden too.
    work_root = tmp_path / "workspace"
    work = work_root / "nested"
    work.mkdir(parents=True)
    (work / "table.dat").write_bytes(b"")
    (work_root / "table.dat").write_bytes(b"")
    monkeypatch.chdir(work)
    with pytest.raises(ValueError, match="current working directory"):
        writer(ds, Path("."))
    with pytest.raises(ValueError, match="current working directory"):
        writer(ds, work_root)
    assert work.is_dir()
    assert state["open_handles"] == 0


@pytest.mark.parametrize("fmt", ["ms", "sdm"])
@pytest.mark.parametrize("writer", [write_opacity, write_tcal])
def test_writers_refuse_dangling_and_live_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str, writer: Any
) -> None:
    """Symlinks (including dangling symlinks where exists() is False) must raise FileExistsError."""
    ds = _make_tcalsolve_ds(n_scan=1, n_ant=2, n_spw=1)
    source_ants = [str(a) for a in ds.coords["antenna"].values]
    if fmt == "ms":
        src = _make_fake_ms(tmp_path)
    else:
        src = tmp_path / "source.sdm"
        src.mkdir()
        meta = dataclasses.replace(
            _meta(n_ant=2, n_spw=1), ant_name=np.array(source_ants)
        )
        monkeypatch.setattr(caltable_meta, "from_sdm", lambda p: meta)
    ds.attrs["source_format"] = fmt
    ds.attrs["source_path"] = str(src)
    state = _stub_casa_for_caltables(monkeypatch, source_ants)

    dangling = tmp_path / "dangling.cal"
    dangling.symlink_to(tmp_path / "nonexistent_target")
    assert dangling.is_symlink() and not dangling.exists()
    with pytest.raises(FileExistsError, match="symlink"):
        writer(ds, dangling)
    assert dangling.is_symlink()

    target_dir = tmp_path / "real_target"
    target_dir.mkdir()
    (target_dir / "table.dat").write_bytes(b"")
    live = tmp_path / "live.cal"
    live.symlink_to(target_dir)
    with pytest.raises(FileExistsError, match="symlink"):
        writer(ds, live)
    assert live.is_symlink()
    assert target_dir.is_dir()
    assert state["open_handles"] == 0


@pytest.mark.parametrize("fmt", ["ms", "sdm"])
@pytest.mark.parametrize("writer", [write_opacity, write_tcal])
@pytest.mark.parametrize("bad_spw", [-1, 2, 99])
def test_writers_reject_out_of_range_spw_ids_without_deleting_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fmt: str,
    writer: Any,
    bad_spw: int,
) -> None:
    """Out-of-range spw IDs raise ValueError before touching any pre-existing caltable."""
    ds = _make_tcalsolve_ds(n_scan=1, n_ant=2, n_spw=1)
    ds = ds.assign_coords(spw=np.array([bad_spw], dtype=np.intp))
    source_ants = [str(a) for a in ds.coords["antenna"].values]
    if fmt == "ms":
        src = _make_fake_ms(tmp_path)
    else:
        src = tmp_path / "source.sdm"
        src.mkdir()
        meta = dataclasses.replace(
            _meta(n_ant=2, n_spw=2), ant_name=np.array(source_ants)
        )
        monkeypatch.setattr(caltable_meta, "from_sdm", lambda p: meta)
    ds.attrs["source_format"] = fmt
    ds.attrs["source_path"] = str(src)
    state = _stub_casa_for_caltables(monkeypatch, source_ants, n_source_spw=2)

    existing = tmp_path / "existing.cal"
    existing.mkdir()
    (existing / "table.dat").write_bytes(b"")
    sentinel = existing / "keep.txt"
    sentinel.write_text("preserve me")

    with pytest.raises(ValueError, match="spw id"):
        writer(ds, existing)
    assert sentinel.exists()
    assert state["open_handles"] == 0


# ---------------------------------------------------------------------------
# Slow integration tests — require data/tip_test.ms
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_write_opacity_roundtrip(tmp_path: Path, ds_ms, n_workers) -> None:
    """Write a real TOpac table and read it back via casatools.table."""
    casatools = import_casatools()

    ds = ds_ms
    fit_dataset(ds, "tau_per_antenna", n_workers=n_workers)
    out = tmp_path / "test_opacity.cal"
    write_opacity(ds, out)

    tb = casatools.table()
    tb.open(str(out))
    nrows = tb.nrows()
    n_expected = ds.sizes["scan"] * ds.sizes["antenna"] * ds.sizes["spw"]
    assert nrows == n_expected

    # All rows have the correct column presence
    assert "FPARAM" in tb.colnames()
    assert "FLAG" in tb.colnames()
    assert "PARAMERR" in tb.colnames()
    assert "SNR" in tb.colnames()

    # At least one row should be unflagged (good data)
    flags = tb.getcol("FLAG")  # shape (1, 1, nrows) for TOpac
    assert not flags.all(), "Expected at least one unflagged row in a good MS"

    tb.close()


@pytest.mark.slow
def test_write_tcal_roundtrip(tmp_path: Path, ds_ms, n_workers) -> None:
    """Write a real CALDEVICE Tcal table and read it back via casatools.table."""
    casatools = import_casatools()

    ds = ds_ms
    fit_dataset(ds, "tau_per_antenna", n_workers=n_workers)
    out = tmp_path / "test_tcal.cal"
    write_tcal(ds, out)

    tb = casatools.table()
    tb.open(str(out))
    assert tb.nrows() == ds.sizes["scan"] * ds.sizes["antenna"] * ds.sizes["spw"]
    for col in ("ANTENNA_ID", "SPECTRAL_WINDOW_ID", "TIME", "NOISE_CAL"):
        assert col in tb.colnames()

    noise_cal = tb.getcell("NOISE_CAL", 0)
    assert noise_cal.shape == (2, 2)
    # The tcal_ref fallback keeps every row finite and positive.
    assert np.all(np.isfinite(noise_cal))
    assert np.all(noise_cal[0] > 0.0)

    tb.close()


@pytest.mark.slow
def test_synthesized_opacity_matches_the_calibrater_table(
    tmp_path: Path, ds_ms, n_workers
) -> None:
    """Both schema paths on one dataset must agree bit for bit.

    `calanalysis` opens a table whose `SPECTRAL_WINDOW_ID` values overflow its
    own subtable, so it cannot serve as the acceptance check; this diff can.
    """
    casatools = import_casatools()

    ds = ds_ms
    fit_dataset(ds, "tau_per_antenna", n_workers=n_workers)
    cloned = tmp_path / "cloned.cal"
    write_opacity(ds, cloned)

    synthesized = tmp_path / "synthesized.cal"
    sdm_ds = ds.copy(deep=True)
    sdm_ds.attrs["source_format"] = "sdm"
    sdm_ds.attrs["source_path"] = str(SDM_PATH)
    write_opacity(sdm_ds, synthesized)

    # WEIGHT is the one column neither path populates, so it has no shape to read.
    written = [
        "TIME",
        "FIELD_ID",
        "SPECTRAL_WINDOW_ID",
        "ANTENNA1",
        "ANTENNA2",
        "INTERVAL",
        "SCAN_NUMBER",
        "OBSERVATION_ID",
        "FPARAM",
        "PARAMERR",
        "FLAG",
        "SNR",
    ]
    left, right = casatools.table(), casatools.table()
    left.open(str(cloned))
    right.open(str(synthesized))
    assert left.nrows() == right.nrows()
    assert left.info() == right.info()
    assert set(left.colnames()) == set(right.colnames()) == {*written, "WEIGHT"}
    for col in written:
        np.testing.assert_array_equal(
            left.getcol(col), right.getcol(col), err_msg=f"MAIN.{col}"
        )
    left.close()
    right.close()

    for sub in ("ANTENNA", "SPECTRAL_WINDOW"):
        left.open(f"{cloned}/{sub}")
        right.open(f"{synthesized}/{sub}")
        assert left.nrows() == right.nrows()
        for col in left.colnames():
            np.testing.assert_array_equal(
                left.getcol(col), right.getcol(col), err_msg=f"{sub}.{col}"
            )
        left.close()
        right.close()


@pytest.mark.slow
@pytest.mark.needs_sdm
def test_sdm_run_writes_both_caltables(tmp_path: Path, ds_sdm, n_workers) -> None:
    """The point of the synthesized schema: an SDM run with no MS in sight."""
    casatools = import_casatools()

    ds = ds_sdm
    fit_dataset(ds, "tau_per_antenna", n_workers=n_workers)
    opacity = tmp_path / "sdm.opacity"
    tcal = tmp_path / "sdm.tcal"
    write_opacity(ds, opacity)
    write_tcal(ds, tcal)

    n_cells = ds.sizes["scan"] * ds.sizes["antenna"] * ds.sizes["spw"]
    tb = casatools.table()
    tb.open(str(opacity))
    assert tb.nrows() == n_cells
    assert tb.info()["subType"] == "TOpac"
    tb.close()
    tb.open(f"{opacity}/SPECTRAL_WINDOW")
    n_source_spw = tb.nrows()
    tb.close()
    tb.open(str(tcal))
    assert tb.nrows() == n_cells
    tb.close()

    assert n_source_spw == len(caltable_meta.from_sdm(SDM_PATH).spw_name)
    assert n_source_spw >= int(ds.coords["spw"].values.max()) + 1

    ca = casatools.calanalysis()
    assert ca.open(str(opacity))
    assert ca.viscal() == "TOpac"
    assert ca.numantenna() == ds.sizes["antenna"]
    assert list(ca.field()) == [""]
    ca.close()
