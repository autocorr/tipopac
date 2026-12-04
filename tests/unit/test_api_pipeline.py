"""Unit tests for the public entry points: ``tipopac()``, ``write_outputs``, ``Result``.

The one-shot function is exercised with every stage monkeypatched, so what is
under test is the orchestration — stage order and argument forwarding — not the
stages themselves. ``write_outputs`` runs for real on a synthetic fitted
dataset; only the caltable writers (which need CASA) are stubbed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

from tests.factories import make_fitted_dataset, make_pwv_grid, make_tipping_dataset
from tipopac import caltables, schema
from tipopac.api import Result, TippingAnalysis, tipopac
from tipopac.bands import attach_selection_attrs


def _output_ds() -> xr.Dataset:
    """Default-mode fitted dataset with every optional output var present."""
    return make_fitted_dataset(
        n_scan=2,
        n_ant=3,
        n_spw=2,
        with_am=True,
        with_atm=True,
        with_stage_c=True,
        with_pwv=True,
        mode="independent_tau",
    )


@pytest.fixture
def stub_stages(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    """Replace every pipeline stage with a recorder; return the call log."""
    calls: list[tuple[str, dict[str, Any]]] = []
    ds = _output_ds()

    class _StubReader:
        @classmethod
        def from_path(cls, path: Path, **kwargs: Any) -> "_StubReader":
            calls.append(("from_path", {"path": path, **kwargs}))
            return cls()

        def read(self) -> xr.Dataset:
            return ds

    monkeypatch.setattr("tipopac.api._detect_reader", lambda p: _StubReader)

    def _record(name: str) -> Any:
        def _stage(self: TippingAnalysis, **kwargs: Any) -> None:
            calls.append((name, kwargs))
            if name == "fit":
                self._mode = kwargs["mode"]

        return _stage

    for name in ("apply_flags", "fetch_atm_profile", "build_atm_grids", "fit"):
        monkeypatch.setattr(TippingAnalysis, name, _record(name))

    def _write_outputs(
        self: TippingAnalysis, output_dir: str | Path = Path("."), **kwargs: Any
    ) -> None:
        calls.append(("write_outputs", {"output_dir": output_dir, **kwargs}))

    monkeypatch.setattr(TippingAnalysis, "write_outputs", _write_outputs)
    return calls


# ---------------------------------------------------------------------------
# tipopac() orchestration
# ---------------------------------------------------------------------------


def test_tipopac_rejects_unknown_mode() -> None:
    """The mode guard fires before the reader runs, so no I/O is attempted."""
    with pytest.raises(ValueError, match="mode must be one of"):
        tipopac("/no/such/path.ms", mode="joint_tau")


def test_tipopac_runs_the_stages_in_order(
    stub_stages: list[tuple[str, dict[str, Any]]],
) -> None:
    tipopac("fake.ms", output_dir="out")

    assert [name for name, _ in stub_stages] == [
        "from_path",
        "apply_flags",
        "fetch_atm_profile",
        "build_atm_grids",
        "fit",
        "write_outputs",
    ]


def test_tipopac_forwards_every_argument_to_its_stage(
    stub_stages: list[tuple[str, dict[str, Any]]], tmp_path: Path
) -> None:
    """Each keyword reaches the stage that owns it, unaltered."""
    flag_file = tmp_path / "flags.txt"
    tipopac(
        "fake.ms",
        scans=[3, 5],
        bands=["K"],
        mode="independent_tau_solve",
        flags_online=False,
        flags_file=flag_file,
        flags_shadow=False,
        shadow_tolerance=-2.5,
        flags_drive=False,
        drive_settle_s=5.0,
        atm_profile_source="afgl",
        afgl_climatology="midlatitude_winter",
        spillover_model=False,
        compression_fix=True,
        group_duration_s=None,
        min_airmass_span=0.7,
        n_workers=4,
        output_dir=tmp_path / "out",
        plot_elevation_curves=True,
        caltable_opacity=True,
        caltable_tcal=True,
    )
    by_name = dict(stub_stages)

    assert by_name["from_path"] == {
        "path": Path("fake.ms"),
        "scans": [3, 5],
        "bands": ["K"],
    }
    assert by_name["apply_flags"] == {
        "online": False,
        "file": flag_file,
        "shadow": False,
        "shadow_tolerance": -2.5,
        "drive": False,
        "drive_settle_s": 5.0,
    }
    assert by_name["fetch_atm_profile"] == {
        "source": "afgl",
        "afgl_climatology": "midlatitude_winter",
    }
    assert by_name["build_atm_grids"] == {"n_workers": 4}
    assert by_name["fit"] == {
        "mode": "independent_tau_solve",
        "n_workers": 4,
        "spillover_model": False,
        "compression_fix": True,
        "group_duration_s": None,
        "min_airmass_span": 0.7,
    }
    assert by_name["write_outputs"] == {
        "output_dir": tmp_path / "out",
        "plot_elevation_curves": True,
        "caltable_opacity": True,
        "caltable_tcal": True,
    }


def test_tipopac_str_flag_file_becomes_a_path(
    stub_stages: list[tuple[str, dict[str, Any]]],
) -> None:
    tipopac("fake.ms", flags_file="flags.txt", output_dir=None)
    assert dict(stub_stages)["apply_flags"]["file"] == Path("flags.txt")


def test_tipopac_output_dir_none_writes_nothing(
    stub_stages: list[tuple[str, dict[str, Any]]],
) -> None:
    """Compute-only mode: a Result comes back, but no writer runs."""
    result = tipopac("fake.ms", output_dir=None)

    assert "write_outputs" not in [name for name, _ in stub_stages]
    assert isinstance(result, Result)
    assert result.mode == "independent_tau"
    assert result.input_path == Path("fake.ms")


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


def test_result_before_fit_raises() -> None:
    ta = TippingAnalysis(_output_ds(), Path("fake.ms"))
    with pytest.raises(RuntimeError, match="call fit"):
        _ = ta.result


def test_result_carries_the_dataset_and_provenance() -> None:
    ds = _output_ds()
    ds.attrs["source_format"] = "sdm"
    ta = TippingAnalysis(ds, Path("fake.sdm"))
    ta._mode = "independent_tau"

    result = ta.result

    assert result.dataset is ds
    assert result.input_format == "sdm"
    assert result.software_versions == json.loads(ds.attrs["software_versions"])


def test_result_input_format_defaults_to_ms() -> None:
    """The readers always set ``source_format``; a hand-built dataset may not."""
    ta = TippingAnalysis(_output_ds(), Path("fake.ms"))
    ta._mode = "independent_tau"
    assert ta.result.input_format == "ms"


# ---------------------------------------------------------------------------
# write_outputs
# ---------------------------------------------------------------------------


def test_write_outputs_weblog_indexes_the_plots_it_wrote(tmp_path: Path) -> None:
    """The load-bearing ordering: plots are on disk before the weblog scans."""
    out = tmp_path / "run" / "outputs"
    TippingAnalysis(_output_ds(), Path("fake.ms")).write_outputs(
        out, caltable_opacity=False, caltable_tcal=False
    )

    body = (out / "index.html").read_text(encoding="utf-8")
    for rel in (
        "group_0/tau_vs_frequency.html",
        "group_0/summary.html",
        "group_0/tcal_fit_vs_frequency.html",
        "run_summary.html",
    ):
        assert f'"{rel}"' in body
        assert (out / rel).exists()


@pytest.mark.parametrize("enabled", [False, True])
def test_write_outputs_elevation_curves_are_opt_in(
    tmp_path: Path, enabled: bool
) -> None:
    TippingAnalysis(_output_ds(), Path("fake.ms")).write_outputs(
        tmp_path,
        plot_elevation_curves=enabled,
        caltable_opacity=False,
        caltable_tcal=False,
    )
    curves = list(tmp_path.glob("group_*/tippingcurve_*.html"))
    assert bool(curves) is enabled
    assert ("Elevation curve" in (tmp_path / "index.html").read_text()) is enabled


def test_write_outputs_writes_the_netcdf_and_both_tsvs(tmp_path: Path) -> None:
    ds = _output_ds()
    TippingAnalysis(ds, Path("fake.ms")).write_outputs(
        tmp_path, caltable_opacity=False, caltable_tcal=False
    )

    reopened = xr.open_dataset(tmp_path / "tipopac.nc")
    try:
        np.testing.assert_allclose(
            reopened["tau_zenith"].values, ds["tau_zenith"].values
        )
    finally:
        reopened.close()

    model = (tmp_path / "model_opacity.tsv").read_text().splitlines()
    assert model[0] == "group\tfrequency_Hz\ttau_model"
    assert len(model) > 1

    measured = (tmp_path / "measured_opacity.tsv").read_text().splitlines()
    assert measured[0].split("\t") == [
        "group",
        "scan",
        "spw",
        "band",
        "frequency_Hz",
        "tau_measured",
        "tau_err",
        "tau_model",
    ]
    # One row per (scan, spw) with a successful fit.
    assert len(measured) == 1 + ds.sizes["scan"] * ds.sizes["spw"]


def test_result_dataset_writes_netcdf_without_the_writer(tmp_path: Path) -> None:
    """design.md §9.1 offers ``result.dataset.to_netcdf(...)``; it must not raise.

    Every attr the pipeline sets has to be NetCDF-encodable on its own, so
    the documented archive call works without going through
    ``write_outputs``. The attrs here come from the real writers.
    """
    ds = _output_ds()
    ta = TippingAnalysis(ds, Path("fake.ms"))
    ta._mode = "independent_tau"
    attach_selection_attrs(ds, None, None)
    ds.attrs["source_path"] = "fake.ms"

    path = tmp_path / "direct.nc"
    ta.result.dataset.to_netcdf(path)

    reopened = xr.open_dataset(path)
    try:
        assert json.loads(reopened.attrs["software_versions"])["tipopac"]
        assert sorted(str(b) for b in reopened.attrs["selected_bands"]) == sorted(
            {str(b) for b in ds.coords["band"].values}
        )
        assert str(reopened["fit_reason"].values.ravel()[0]) == "ok"
    finally:
        reopened.close()


def _ms_backed_ds(ms: Path) -> xr.Dataset:
    """An output dataset whose ``source_path`` is a real MS-shaped directory."""
    ms.mkdir()
    ds = _output_ds()
    ds.attrs["source_path"] = str(ms)
    ds.attrs["source_format"] = "ms"
    return ds


def test_write_outputs_writes_both_caltables_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: list[tuple[str, Path]] = []
    monkeypatch.setattr(
        caltables, "write_opacity", lambda ds, p: written.append(("opacity", p))
    )
    monkeypatch.setattr(
        caltables, "write_tcal", lambda ds, p: written.append(("tcal", p))
    )
    ds = _ms_backed_ds(tmp_path / "fake.ms")

    out = tmp_path / "out"
    TippingAnalysis(ds, Path(ds.attrs["source_path"])).write_outputs(out)

    assert written == [
        ("opacity", out / "tipopac.opacity"),
        ("tcal", out / "tipopac.tcal"),
    ]


def test_write_outputs_caltable_flags_turn_the_tables_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(caltables, "write_opacity", lambda *a, **k: calls.append("op"))
    monkeypatch.setattr(caltables, "write_tcal", lambda *a, **k: calls.append("tcal"))
    ds = _ms_backed_ds(tmp_path / "fake.ms")

    TippingAnalysis(ds, Path(ds.attrs["source_path"])).write_outputs(
        tmp_path / "out", caltable_opacity=False, caltable_tcal=False
    )

    assert calls == []
    assert not (tmp_path / "out" / "tipopac.opacity").exists()


@pytest.mark.parametrize("fmt", ["sdm", "ms"])
def test_write_outputs_writes_caltables_for_either_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str
) -> None:
    """Both readers get caltables; the writers synthesize the schema for SDM."""
    calls: list[str] = []
    monkeypatch.setattr(caltables, "write_opacity", lambda *a, **k: calls.append("op"))
    monkeypatch.setattr(caltables, "write_tcal", lambda *a, **k: calls.append("tcal"))
    ds = _ms_backed_ds(tmp_path / "fake.ms")
    ds.attrs["source_format"] = fmt

    TippingAnalysis(ds, Path(ds.attrs["source_path"])).write_outputs(tmp_path / "out")

    assert calls == ["op", "tcal"]


@pytest.mark.parametrize("fmt", ["sdm", "ms"])
def test_write_outputs_skips_caltables_without_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str
) -> None:
    """The writers re-read the input, so a source that has moved skips them."""
    calls: list[str] = []
    monkeypatch.setattr(caltables, "write_opacity", lambda *a, **k: calls.append("op"))
    monkeypatch.setattr(caltables, "write_tcal", lambda *a, **k: calls.append("tcal"))
    ds = _ms_backed_ds(tmp_path / "fake.ms")
    ds.attrs["source_format"] = fmt
    (tmp_path / "fake.ms").rmdir()

    TippingAnalysis(ds, Path(ds.attrs["source_path"])).write_outputs(tmp_path / "out")

    assert calls == []


def test_write_caltables_writes_only_what_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``None`` means "do not write" for each table independently."""
    written: list[str] = []
    monkeypatch.setattr(
        caltables, "write_opacity", lambda ds, p: written.append("opacity")
    )
    monkeypatch.setattr(caltables, "write_tcal", lambda ds, p: written.append("tcal"))
    ta = TippingAnalysis(_output_ds(), Path("fake.ms"))

    ta.write_caltables()
    assert written == []

    ta.write_caltables(tcal=tmp_path / "t.cal")
    assert written == ["tcal"]


def test_fit_forwards_n_workers_to_the_auto_grid_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The staged auto-build path sizes the am pool from `fit`'s own argument."""
    seen: dict[str, Any] = {}

    class _Stop(Exception):
        pass

    def _record(self: TippingAnalysis, **kwargs: Any) -> None:
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(TippingAnalysis, "build_atm_grids", _record)
    ta = TippingAnalysis(_output_ds(), Path("fake.ms"))
    with pytest.raises(_Stop):
        ta.fit(n_workers=5)
    assert seen == {"n_workers": 5}


# ---------------------------------------------------------------------------
# TippingAnalysis.apply_flags idempotency (Phase 2.2)
# ---------------------------------------------------------------------------


def _flaggable_ds() -> xr.Dataset:
    """2-antenna dataset with shadow geometry (t < 6), drive hold (t < 5), and NO_DATA pad."""
    from tipopac.shadow import _enu_basis

    n_time = 20
    t = np.arange(n_time, dtype=np.float64)
    ref = np.array([-1601185.4, -5041977.5, 3554875.9])
    enu = np.array([[0.0, -17.5, 0.0], [0.0, 17.5, 0.0]])
    za = np.full((1, 2, n_time), 80.0, dtype=np.float32)
    za[..., 5:] = 80.0 - 0.5 * np.arange(1, n_time - 4)
    za[..., -2:] = np.nan
    az = np.zeros((1, 2, n_time), dtype=np.float32)
    az[..., -2:] = np.nan
    time_utc = t[np.newaxis, :].copy()
    time_utc[0, -2:] = np.nan

    flag = np.zeros((1, 2, 1, 2, n_time), dtype=np.uint8)
    flag[..., -2:] = schema.FlagBit.NO_DATA

    return xr.Dataset(
        data_vars={
            "zenith_angle": (("scan", "antenna", "time"), za),
            "azimuth": (("scan", "antenna", "time"), az),
            "flag": (("scan", "antenna", "spw", "polarization", "time"), flag),
        },
        coords={
            "scan": np.array([1], dtype=np.intp),
            "antenna": ["ea01", "ea05"],
            "spw": np.array([0], dtype=np.intp),
            "polarization": list(schema.POL_VALUES),
            "xyz": ["X", "Y", "Z"],
            "antenna_position": (("antenna", "xyz"), ref + enu @ _enu_basis(ref)),
            "dish_diameter": (("antenna",), np.full(2, 25.0)),
            "time_utc": (("scan", "time"), time_utc),
        },
        attrs={"source_path": "/fake/test.ms", "source_format": "ms"},
    )


def test_apply_flags_is_idempotent_across_drive_settle_changes() -> None:
    """Loosening drive_settle_s after a tighter run clears the stale DRIVE bits."""
    ta = TippingAnalysis(_flaggable_ds(), Path("fake.ms"))

    ta.apply_flags(online=False, shadow=False, drive=True, drive_settle_s=5.0)
    assert ta.dataset.attrs["drive_settle_s"] == 5.0
    assert (ta.dataset["flag"].values[0, 0, 0, 0, :10] == schema.FlagBit.DRIVE).all()

    ta.apply_flags(online=False, shadow=False, drive=True, drive_settle_s=1.0)
    flag = ta.dataset["flag"].values[0, 0, 0, 0]
    assert ta.dataset.attrs["drive_settle_s"] == 1.0
    assert (flag[:6] == schema.FlagBit.DRIVE).all()
    assert not flag[6:-2].any()
    assert (flag[-2:] == schema.FlagBit.NO_DATA).all()


def test_apply_flags_clears_shadow_and_drive_bits_and_stale_attrs_when_disabled() -> (
    None
):
    """Disabling shadow or drive removes both their bits and stale attrs."""
    ta = TippingAnalysis(_flaggable_ds(), Path("fake.ms"))

    ta.apply_flags(
        online=False, shadow=True, shadow_tolerance=0.0, drive=True, drive_settle_s=3.0
    )
    assert (ta.dataset["flag"].values[0, 0, 0, 0, :5] & schema.FlagBit.SHADOW).any()
    assert (ta.dataset["flag"].values[0, 0, 0, 0, :5] & schema.FlagBit.DRIVE).any()
    assert ta.dataset.attrs["shadow_tolerance_m"] == 0.0
    assert ta.dataset.attrs["drive_settle_s"] == 3.0

    ta.apply_flags(online=False, shadow=False, drive=True, drive_settle_s=2.0)
    assert not (ta.dataset["flag"].values & schema.FlagBit.SHADOW).any()
    assert "shadow_tolerance_m" not in ta.dataset.attrs
    assert ta.dataset.attrs["drive_settle_s"] == 2.0

    ta.apply_flags(online=False, shadow=False, drive=False)
    assert not (ta.dataset["flag"].values[..., :-2] != 0).any()
    assert (ta.dataset["flag"].values[..., -2:] == schema.FlagBit.NO_DATA).all()
    assert "shadow_tolerance_m" not in ta.dataset.attrs
    assert "drive_settle_s" not in ta.dataset.attrs


# ---------------------------------------------------------------------------
# TippingAnalysis stateful re-run invalidation (Phase 6.7 / §5.2.4)
# ---------------------------------------------------------------------------


def _fittable_analysis(n_scan: int = 2, n_ant: int = 2) -> TippingAnalysis:
    ds = make_tipping_dataset(n_scan=n_scan, n_ant=n_ant, freq_Hz=22.2e9)
    ta = TippingAnalysis(ds, Path("fake.ms"))
    ta._grids = {int(s): make_pwv_grid() for s in ds["scan"].values}
    return ta


def test_apply_flags_after_fit_invalidates_fit_outputs_and_resets_mode() -> None:
    """Re-flagging after fit() strips stale fit vars/attrs and resets result."""
    ta = _fittable_analysis()
    ta.fit(mode="independent_tau", spillover_model=False, compression_fix=False)
    assert ta.result.mode == "independent_tau"
    assert "tau_zenith" in ta.dataset.data_vars
    assert "sigma_tcal" in ta.dataset.data_vars
    assert "pwv" in ta.dataset.data_vars
    assert "pwv_grid_max_mm" in ta.dataset.attrs

    ta.apply_flags(online=False, shadow=False, drive=False)

    with pytest.raises(RuntimeError, match="call fit"):
        _ = ta.result
    for var in ("tau_zenith", "pwv", "sigma_tcal", "sigma_T0", "am_tau", "scan_group"):
        assert var not in ta.dataset.variables
    for attr in ("mode", "group_duration_s", "stage_b_tau_floor", "pwv_grid_max_mm"):
        assert attr not in ta.dataset.attrs


def test_build_atm_grids_after_fit_invalidates_fit_outputs_and_resets_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rebuilding grids after fit() clears stale fit outputs and resets result."""
    ds = make_tipping_dataset(n_scan=2, n_ant=2, freq_Hz=22.2e9)
    ds["atm_pressure"] = (
        ("scan", "atm_level"),
        np.broadcast_to(np.array([85000.0, 50000.0]), (2, 2)).copy(),
    )
    ds["atm_temperature"] = (
        ("scan", "atm_level"),
        np.full((2, 2), 270.0, dtype=np.float32),
    )
    ds["atm_h2o_vmr"] = (
        ("scan", "atm_level"),
        np.full((2, 2), 1e-3, dtype=np.float32),
    )
    ds.attrs["atm_profile_source"] = "afgl_midlatitude_summer"

    monkeypatch.setattr(
        "tipopac.atmgrid.build_pwv_grid", lambda *a, **kw: make_pwv_grid()
    )
    ta = TippingAnalysis(ds, Path("fake.ms"))
    ta.build_atm_grids()
    ta.fit(mode="independent_tau", spillover_model=False, compression_fix=False)
    assert ta.result.mode == "independent_tau"

    ta.build_atm_grids(pwv_step_mm=1.0)
    with pytest.raises(RuntimeError, match="call fit"):
        _ = ta.result
    assert "tau_zenith" not in ta.dataset.data_vars
    assert "pwv" not in ta.dataset.data_vars
    assert "mode" not in ta.dataset.attrs


def test_fetch_atm_profile_reruns_on_changed_params_and_invalidates_downstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same (source, afgl_climatology) is a no-op; changed args replace profile and clear grids/fits."""
    calls: list[tuple[str, str]] = []

    def _fake_attach(
        ds: xr.Dataset, *, source: str = "open-meteo", afgl_climatology: str = "auto"
    ) -> None:
        calls.append((source, afgl_climatology))
        n_scan = ds.sizes["scan"]
        # Vary atm_level length between calls to ensure old atm_level dim is cleared cleanly.
        n_lvl = 3 if afgl_climatology == "midlatitude_summer" else 5
        ds["atm_pressure"] = (
            ("scan", "atm_level"),
            np.broadcast_to(
                np.linspace(85000.0, 10000.0, n_lvl), (n_scan, n_lvl)
            ).copy(),
        )
        ds["atm_temperature"] = (
            ("scan", "atm_level"),
            np.full((n_scan, n_lvl), 270.0, dtype=np.float32),
        )
        ds["atm_h2o_vmr"] = (
            ("scan", "atm_level"),
            np.full((n_scan, n_lvl), 1e-3, dtype=np.float32),
        )
        ds.attrs["atm_profile_source"] = f"{source}_{afgl_climatology}"
        if source == "open-meteo":
            ds.attrs["open_meteo_query"] = '{"ok": true}'
            ds.coords["cloud_layer"] = ["total", "low", "mid", "high"]
            ds["cloud_cover"] = (
                ("scan", "cloud_layer"),
                np.zeros((n_scan, 4), dtype=np.float32),
            )

    monkeypatch.setattr("tipopac.atmosphere.attach_profile", _fake_attach)
    monkeypatch.setattr(
        "tipopac.atmgrid.build_pwv_grid", lambda *a, **kw: make_pwv_grid()
    )

    ta = TippingAnalysis(
        make_tipping_dataset(n_scan=2, n_ant=2, freq_Hz=22.2e9), Path("fake.ms")
    )
    ta.fetch_atm_profile(source="open-meteo", afgl_climatology="midlatitude_summer")
    ta.build_atm_grids()
    ta.fit(mode="independent_tau", spillover_model=False, compression_fix=False)
    assert len(calls) == 1
    assert "cloud_cover" in ta.dataset.data_vars
    assert "open_meteo_query" in ta.dataset.attrs

    # Repeat with identical request: no-op, grids and fit stay intact.
    ta.fetch_atm_profile(source="open-meteo", afgl_climatology="midlatitude_summer")
    assert len(calls) == 1
    assert ta._grids
    assert ta.result.mode == "independent_tau"

    # Change (source, afgl_climatology): replaces profile (new atm_level size),
    # drops stale open-meteo/cloud attrs, clears _grids and fit outputs.
    ta.fetch_atm_profile(source="afgl", afgl_climatology="midlatitude_winter")
    assert calls == [
        ("open-meteo", "midlatitude_summer"),
        ("afgl", "midlatitude_winter"),
    ]
    assert ta.dataset.sizes["atm_level"] == 5
    assert ta.dataset.attrs["atm_profile_source"] == "afgl_midlatitude_winter"
    assert "open_meteo_query" not in ta.dataset.attrs
    assert "cloud_cover" not in ta.dataset.data_vars
    assert ta._grids == {}
    assert "pwv_model" not in ta.dataset.data_vars
    assert "tau_zenith" not in ta.dataset.data_vars
    with pytest.raises(RuntimeError, match="call fit"):
        _ = ta.result

    reloaded = TippingAnalysis(ta.dataset, Path("fake.ms"))
    reloaded.fetch_atm_profile(source="afgl", afgl_climatology="midlatitude_winter")
    assert len(calls) == 2


def test_fetch_atm_profile_on_a_loaded_dataset_without_request_attr_is_a_no_op(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dataset that already carries a profile keeps it for the default request."""

    def _fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("attach_profile must not run")

    monkeypatch.setattr("tipopac.atmosphere.attach_profile", _fail)
    ds = make_tipping_dataset(n_scan=2, n_ant=2, freq_Hz=22.2e9)
    ds["atm_pressure"] = (("scan", "atm_level"), np.full((2, 3), 8e4))
    TippingAnalysis(ds, Path("fake.ms")).fetch_atm_profile()


def test_fit_strips_prefitted_stage_c_vars_when_wrapping_fitted_dataset() -> None:
    """Wrapping an already-fitted Dataset still strips stale Stage-C vars on refit."""
    first = _fittable_analysis(n_scan=2, n_ant=3)
    first.fit(mode="independent_tau", spillover_model=False, compression_fix=False)
    prefitted = first.dataset
    assert "sigma_tcal" in prefitted.data_vars
    assert "sigma_T0" in prefitted.data_vars
    assert prefitted.attrs["mode"] == "independent_tau"

    # Fresh TippingAnalysis wrapping the already-fitted dataset starts with empty _fit_vars.
    ta = TippingAnalysis(prefitted, Path("fake.ms"))
    ta._grids = {int(s): make_pwv_grid() for s in prefitted["scan"].values}
    ta.fit(mode="independent_tau_solve", spillover_model=False, compression_fix=False)

    assert "sigma_tcal" not in ta.dataset.data_vars
    assert "sigma_T0" not in ta.dataset.data_vars
    assert ta.dataset.attrs["mode"] == "independent_tau_solve"
    assert ta.result.mode == "independent_tau_solve"


def test_fit_partial_exception_resets_mode_and_cleans_up_on_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mid-fit exception resets result and never loses track of partial fit vars."""
    ta = _fittable_analysis()
    ta.fit(mode="independent_tau", spillover_model=False, compression_fix=False)
    assert ta.result.mode == "independent_tau"
    assert "sigma_tcal" in ta.dataset.data_vars

    def _boom(ds: xr.Dataset, *args: Any, **kwargs: Any) -> None:
        ds["_partial_marker"] = (("scan",), np.ones(ds.sizes["scan"]))
        raise RuntimeError("stage b failed")

    monkeypatch.setattr("tipopac.anchor.attach_stage_b", _boom)
    with pytest.raises(RuntimeError, match="stage b failed"):
        ta.fit(mode="independent_tau", spillover_model=False, compression_fix=False)

    with pytest.raises(RuntimeError, match="call fit"):
        _ = ta.result
    assert "_partial_marker" in ta._fit_vars

    monkeypatch.undo()
    ta.fit(mode="independent_tau_solve", spillover_model=False, compression_fix=False)
    assert "_partial_marker" not in ta.dataset.data_vars
    assert "sigma_tcal" not in ta.dataset.data_vars
    assert "sigma_T0" not in ta.dataset.data_vars
    assert ta.result.mode == "independent_tau_solve"
