"""Unit tests for tipopac.plot (design.md §9.3)."""

from __future__ import annotations

import logging
from pathlib import Path

import altair as alt
import numpy as np
import pytest
import vl_convert
import xarray as xr

from tests.factories import add_compression_vars
from tests.factories import make_fitted_dataset as _make_plot_ds
from tipopac import plot, schema
from tipopac.compression import PRIOR
from tipopac.plot import Plot, PlotData
from tipopac.tables import measured_opacity_table

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _g(root: Path, group: int = 0) -> Path:
    """save_all writes each time group's plot set into ``group_{k}/``."""
    return root / f"group_{group}"


def _tooltip_fields(layer_spec: dict) -> list[str]:
    tt = layer_spec.get("encoding", {}).get("tooltip", [])
    return [item.get("field") for item in tt]


# The charts whose quantity carries a polarization dim, and so a per-feed legend.
_FEED_CHARTS = ("tcal_fit", "tcal_ref", "c", "t0", "compression")


def _identity_field(kind: str) -> str:
    """Field a *-vs-frequency chart resolves its legend entries to."""
    return "antenna_feed" if kind in _FEED_CHARTS else "antenna"


def _samples_layer(spec: dict, kind: str) -> dict:
    """The per-sample scatter layer — the one carrying the identity legend."""
    return next(
        layer
        for layer in spec["layer"]
        if layer.get("encoding", {}).get("shape", {}).get("field")
        == _identity_field(kind)
    )


def _mean_rows(spec: dict) -> list[dict]:
    """Rows behind the firebrick mean overlay, found by its show_mean filter."""
    layer = next(
        lyr
        for lyr in spec["layer"]
        if lyr.get("transform") == [{"filter": "show_mean"}]
    )
    return spec["datasets"][layer["data"]["name"]]


# ---------------------------------------------------------------------------
# Per-method tests (return Plot subclasses; .build() yields the alt chart)
# ---------------------------------------------------------------------------


def test_elevation_curve_returns_layerchart() -> None:
    ds = _make_plot_ds(success=True)
    chart = PlotData(ds).elevation_curve(scan=1, antenna="ea01", spw=0).build()
    assert isinstance(chart, alt.LayerChart)
    spec = chart.to_dict()
    assert len(spec["layer"]) == 2  # scatter + model line
    marks = {layer["mark"]["type"] for layer in spec["layer"]}
    assert marks == {"point", "line"}


def test_elevation_curve_tooltip_has_polarization_and_tsys() -> None:
    ds = _make_plot_ds(success=True)
    spec = PlotData(ds).elevation_curve(scan=1, antenna="ea01", spw=0).build().to_dict()
    scatter_layer = next(
        layer for layer in spec["layer"] if layer["mark"]["type"] == "point"
    )
    fields = _tooltip_fields(scatter_layer)
    assert "polarization" in fields
    assert "Tsys" in fields
    assert "zenith_angle" in fields


def test_elevation_curve_drops_a_sample_flagged_in_one_polarization_only() -> None:
    """Masking is joint over R/L, matching the samples the fit kept."""
    ds = _make_plot_ds(success=True)
    ds["flag"].values[0, 0, 0, 1, 2] = True  # L only, third time sample
    chart = PlotData(ds).elevation_curve(scan=1, antenna="ea01", spw=0).build()
    df = chart.layer[0].data
    za_flagged = float(ds["zenith_angle"].values[0, 0, 2])
    assert not (df["zenith_angle"] == round(za_flagged, 2)).any()
    assert len(df) == 8


def test_tau_vs_frequency_with_am_overlay() -> None:
    ds = _make_plot_ds(n_ant=2, n_spw=4, success=True, with_am=True)
    chart = PlotData(ds).tau_vs_frequency(scans=1).build()
    assert isinstance(chart, alt.LayerChart)
    spec = chart.to_dict()
    # samples + weighted mean + am line
    assert len(spec["layer"]) == 3
    marks = [layer["mark"]["type"] for layer in spec["layer"]]
    assert "line" in marks  # am model line layer


def test_tau_vs_frequency_without_am() -> None:
    ds = _make_plot_ds(n_ant=2, n_spw=4, success=True, with_am=False)
    spec = PlotData(ds).tau_vs_frequency(scans=1).build().to_dict()
    assert len(spec["layer"]) == 2  # samples + weighted mean only
    marks = [layer["mark"]["type"] for layer in spec["layer"]]
    assert "line" not in marks


def test_tau_vs_frequency_uses_log_scale() -> None:
    ds = _make_plot_ds(n_ant=2, n_spw=3, success=True)
    spec = PlotData(ds).tau_vs_frequency(scans=1).build().to_dict()
    samples = spec["layer"][0]
    y_enc = samples["encoding"]["y"]
    assert y_enc["scale"]["type"] == "log"


def test_tau_vs_frequency_tooltip_carries_identity() -> None:
    ds = _make_plot_ds(n_ant=2, n_spw=3, success=True)
    spec = PlotData(ds).tau_vs_frequency(scans=1).build().to_dict()
    samples = spec["layer"][0]
    fields = _tooltip_fields(samples)
    for required in ("scan", "antenna", "spw", "frequency_GHz", "tau_zenith"):
        assert required in fields


def test_tau_vs_frequency_binds_antenna_selection_to_legend() -> None:
    ds = _make_plot_ds(n_ant=4, n_spw=3, success=True)
    spec = PlotData(ds).tau_vs_frequency(scans=1).build().to_dict()

    legend_params = [p for p in spec["params"] if p.get("bind") == "legend"]
    assert len(legend_params) == 1
    assert legend_params[0]["select"]["fields"] == ["antenna"]
    # No preset value — an empty point selection matches every antenna, so the
    # default view shows all of them undimmed.
    assert "value" not in legend_params[0]

    samples = spec["layer"][0]["encoding"]
    # Flat shape range: the legend is a click surface, every entry identical.
    assert samples["shape"]["field"] == "antenna"
    assert samples["shape"]["scale"]["range"] == ["circle"] * 4
    assert samples["opacity"]["condition"]["param"] == legend_params[0]["name"]
    assert samples["opacity"]["condition"]["value"] == 0.7
    assert samples["opacity"]["value"] == 0.08


def test_tau_vs_frequency_keeps_fit_success_colour() -> None:
    """The antenna selector must not displace the pass/fail colour coding."""
    ds = _make_plot_ds(n_ant=3, n_spw=3, success=True)
    spec = PlotData(ds).tau_vs_frequency(scans=1).build().to_dict()
    color = spec["layer"][0]["encoding"]["color"]
    assert color["field"] == "fit_success"
    assert color["scale"]["range"] == ["gray", "orangered"]


def test_tau_vs_frequency_mean_toggle_leaves_mean_unfiltered() -> None:
    """The checkbox hides the mean; the selection never re-aggregates it."""
    ds = _make_plot_ds(n_ant=4, n_spw=3, success=True)
    spec = PlotData(ds).tau_vs_frequency(scans=1).build().to_dict()

    checkbox = next(p for p in spec["params"] if p["name"] == "show_mean")
    assert checkbox["bind"]["input"] == "checkbox"
    assert checkbox["value"] is True

    mean_layer = spec["layer"][1]
    assert mean_layer["transform"] == [{"filter": "show_mean"}]
    # Pinned to all antennas: the mean reads its own pre-aggregated frame, so
    # it carries one row per (scan, spw) rather than one per antenna.
    mean_rows = spec["datasets"][mean_layer["data"]["name"]]
    assert "antenna" not in mean_rows[0]
    assert len(mean_rows) == 3  # n_spw, not n_ant * n_spw


def test_tau_vs_frequency_mean_survives_a_zero_tau_err_antenna() -> None:
    """A zero σ must be dropped from the weighting, not made an infinite weight."""
    ds = _make_plot_ds(n_ant=3, n_spw=2, success=True)
    ds["tau_err"].values[0, 0, 0] = 0.0

    spec = PlotData(ds).tau_vs_frequency(scans=1).build().to_dict()
    mean_rows = spec["datasets"][spec["layer"][1]["data"]["name"]]
    assert len(mean_rows) == 2  # both spws, not just the unaffected one
    row = next(r for r in mean_rows if r["spw"] == 0)
    assert np.isfinite(row["mean_tau"])


def test_tau_vs_frequency_mean_agrees_with_the_measured_opacity_table() -> None:
    """One reduction: the overlay and measured_opacity.tsv must not diverge."""
    ds = _make_plot_ds(n_ant=3, n_spw=2, success=True)
    ds["tau_err"].values[0, 0, 0] = 0.0

    spec = PlotData(ds).tau_vs_frequency(scans=1).build().to_dict()
    mean_rows = spec["datasets"][spec["layer"][1]["data"]["name"]]
    columns, rows = measured_opacity_table(ds)
    i_spw, i_tau = columns.index("spw"), columns.index("tau_measured")

    for row in rows:
        overlay = next(r for r in mean_rows if r["spw"] == row[i_spw])
        assert overlay["mean_tau"] == pytest.approx(row[i_tau], abs=5e-5)


def test_summary_mean_tau_survives_a_zero_tau_err_antenna() -> None:
    ds = _make_plot_ds(n_ant=3, n_spw=2, success=True, tau_shared=True)
    ds["tau_err"].values[0, 0, 0] = 0.0

    body = PlotData(ds).summary()._render()
    assert "<th>Mean τ</th><td>0.0500</td>" in body


def _frequency_charts(pd_obj: PlotData) -> dict[str, alt.LayerChart]:
    """The *-vs-frequency charts that carry the antenna selector."""
    return {
        "tau": pd_obj.tau_vs_frequency().build(),
        "tcal_fit": pd_obj.tcal_vs_frequency(kind="fit").build(),
        "tcal_ref": pd_obj.tcal_vs_frequency(kind="ref").build(),
        "c": pd_obj.c_vs_frequency().build(),
        "t0": pd_obj.t0_vs_frequency().build(),
        "compression": PlotData(add_compression_vars(pd_obj.ds))
        .compression_vs_frequency()
        .build(),
    }


@pytest.mark.parametrize("kind", ["tau", *_FEED_CHARTS])
def test_frequency_charts_carry_antenna_controls(kind: str) -> None:
    """Every *-vs-frequency chart gets the legend selector and mean toggle."""
    ds = _make_plot_ds(n_ant=4, n_spw=3, success=True, with_am=True)
    spec = _frequency_charts(PlotData(ds))[kind].to_dict()

    legend_params = [p for p in spec["params"] if p.get("bind") == "legend"]
    assert len(legend_params) == 1
    assert legend_params[0]["select"]["fields"] == [_identity_field(kind)]
    assert any(p["name"] == "show_mean" for p in spec["params"])

    samples = _samples_layer(spec, kind)["encoding"]
    expected_shapes = (
        ["circle", "triangle"] * 4 if kind in _FEED_CHARTS else ["circle"] * 4
    )
    assert samples["shape"]["scale"]["range"] == expected_shapes
    assert samples["opacity"]["value"] == 0.08


@pytest.mark.parametrize("kind", ["tau", *_FEED_CHARTS])
def test_frequency_charts_compile_to_vega(kind: str) -> None:
    """Full Vega-Lite → Vega compile: catches invalid params/transforms.

    Both controls carry a ``views`` pointer into one unit of the layer, and
    a pointer at the wrong unit compiles cleanly while producing a legend
    with no click handler and a zoom bound to the wrong fields.
    """
    ds = _make_plot_ds(n_ant=4, n_spw=3, success=True, with_am=True, tau_shared=False)
    vega = vl_convert.vegalite_to_vega(_frequency_charts(PlotData(ds))[kind].to_dict())

    signals = [s["name"] for s in vega["signals"]]
    suffix = f"_{_identity_field(kind)}_legend"
    assert any(name.endswith(suffix) for name in signals)
    zoomed = {
        s["name"]: s.get("domainRaw") for s in vega["scales"] if s["name"] in ("x", "y")
    }
    assert set(zoomed) == {"x", "y"}
    assert all(raw is not None for raw in zoomed.values())


def test_tau_vs_frequency_drops_scatter_when_tau_is_antenna_degenerate() -> None:
    """Shared-τ modes broadcast one τ per (scan, spw): mean layer only."""
    ds = _make_plot_ds(n_ant=4, n_spw=3, success=True, with_am=True, tau_shared=True)
    spec = PlotData(ds).tau_vs_frequency().build().to_dict()

    assert [layer["mark"]["type"] for layer in spec["layer"]] == ["point", "line"]
    assert not any(p.get("bind") == "legend" for p in spec["params"])
    assert "shape" not in spec["layer"][0]["encoding"]

    mean = spec["layer"][0]
    assert mean["transform"] == [{"filter": "show_mean"}]
    assert mean["encoding"]["y"]["scale"]["type"] == "log"


def test_tau_vs_frequency_keeps_scatter_when_one_antenna_survives() -> None:
    """A cell with a single non-NaN antenna is no evidence of a shared τ."""
    ds = _make_plot_ds(n_ant=4, n_spw=3, success=True)
    ds["tau_zenith"].values[:, 1:, :] = np.nan
    spec = PlotData(ds).tau_vs_frequency().build().to_dict()

    assert any(p.get("bind") == "legend" for p in spec["params"])
    assert spec["layer"][0]["encoding"]["shape"]["field"] == "antenna"


def test_tau_vs_frequency_degenerate_chart_renders() -> None:
    """The mean survives without the scatter: no dangling show_mean signal."""
    ds = _make_plot_ds(n_ant=4, n_spw=3, success=True, with_am=True, tau_shared=True)
    spec = PlotData(ds).tau_vs_frequency().build().to_dict()

    vl_convert.vegalite_to_png(spec)
    vega = vl_convert.vegalite_to_vega(spec)
    zoomed = {s["name"]: s.get("domainRaw") for s in vega["scales"]}
    assert zoomed["x"] is not None and zoomed["y"] is not None


def test_tcal_vs_frequency_returns_layerchart() -> None:
    ds = _make_plot_ds(n_spw=3, success=True)
    chart = PlotData(ds).tcal_vs_frequency(scans=1).build()
    assert isinstance(chart, alt.LayerChart)
    spec = chart.to_dict()
    # per-(antenna, spw, pol) scatter + polarization/antenna-averaged mean
    assert len(spec["layer"]) == 2


def test_tcal_vs_frequency_tooltip_has_polarization() -> None:
    ds = _make_plot_ds(n_spw=3, success=True)
    spec = PlotData(ds).tcal_vs_frequency(scans=1).build().to_dict()
    samples = spec["layer"][0]
    fields = _tooltip_fields(samples)
    for required in ("scan", "antenna", "spw", "polarization", "tcal_fit"):
        assert required in fields


def test_tcal_ref_vs_frequency_does_not_replicate_over_scans() -> None:
    """tcal_ref has no scan dim — samples must not be N_scan× duplicated."""
    n_scan, n_ant, n_spw, n_pol = 5, 3, 4, 2
    ds = _make_plot_ds(n_scan=n_scan, n_ant=n_ant, n_spw=n_spw, success=True)
    spec = PlotData(ds).tcal_vs_frequency(kind="ref").build().to_dict()
    samples = spec["layer"][0]
    rows = spec["datasets"][samples["data"]["name"]]
    assert len(rows) == n_ant * n_spw * n_pol


def test_tcal_ref_vs_frequency_tooltip_omits_scan_and_fit() -> None:
    """ref-mode tooltip carries only ref-relevant fields (no scan, no tcal_fit)."""
    ds = _make_plot_ds(n_spw=3, success=True)
    spec = PlotData(ds).tcal_vs_frequency(kind="ref").build().to_dict()
    samples = spec["layer"][0]
    fields = _tooltip_fields(samples)
    assert "scan" not in fields
    assert "tcal_fit" not in fields
    for required in ("antenna", "spw", "polarization", "tcal_ref"):
        assert required in fields


def test_c_vs_frequency_returns_layerchart() -> None:
    ds = _make_plot_ds(n_spw=3, success=True)
    ds["tcal_fit"].values *= 1.1
    chart = PlotData(ds).c_vs_frequency(scans=1).build()
    assert isinstance(chart, alt.LayerChart)
    spec = chart.to_dict()
    # ref rule + per-cell scatter + averaged mean
    assert len(spec["layer"]) == 3
    rule_layer = spec["layer"][0]
    assert rule_layer["mark"]["type"] == "rule"


def test_c_vs_frequency_tooltip_carries_c_ratio() -> None:
    ds = _make_plot_ds(n_spw=3, success=True)
    ds["tcal_fit"].values *= 1.1
    spec = PlotData(ds).c_vs_frequency(scans=1).build().to_dict()
    samples = spec["layer"][1]
    fields = _tooltip_fields(samples)
    assert "c_ratio" in fields
    assert "polarization" in fields


@pytest.mark.parametrize("kind", _FEED_CHARTS)
def test_feed_charts_mark_l_as_circles_and_r_as_triangles(kind: str) -> None:
    """Shape and colour both key on (antenna, feed), L first in every pair."""
    n_ant = 4
    ds = _make_plot_ds(n_ant=n_ant, n_spw=3, success=True)
    ds["tcal_fit"].values *= 1.1
    spec = _frequency_charts(PlotData(ds))[kind].to_dict()
    encoding = _samples_layer(spec, kind)["encoding"]

    shape, color = encoding["shape"], encoding["color"]
    assert color["field"] == shape["field"] == "antenna_feed"
    assert shape["scale"]["domain"] == color["scale"]["domain"]
    assert shape["scale"]["domain"][:2] == ["ea01 L", "ea01 R"]
    assert shape["scale"]["range"] == ["circle", "triangle"] * n_ant
    assert color["scale"]["range"] == [Plot.COLOR_L_POL, Plot.COLOR_R_POL] * n_ant


@pytest.mark.parametrize("kind", _FEED_CHARTS)
def test_feed_charts_sort_the_legend_by_antenna(kind: str) -> None:
    """Readers scan the legend by antenna number, not by MS row order.

    The feed legend pins an explicit scale domain, so unlike the τ legend it
    does not inherit vega-lite's implicit ascending sort and would otherwise
    follow whatever order the reader put on the ``antenna`` coord.
    """
    ds = _make_plot_ds(n_ant=5, n_spw=3, success=True)
    ds = ds.isel(antenna=[3, 0, 4, 1, 2])
    assert list(ds["antenna"].values) != sorted(ds["antenna"].values)

    spec = _frequency_charts(PlotData(ds))[kind].to_dict()
    domain = _samples_layer(spec, kind)["encoding"]["shape"]["scale"]["domain"]

    assert domain == [f"ea{i:02d} {feed}" for i in range(1, 6) for feed in ("L", "R")]


@pytest.mark.parametrize("kind", _FEED_CHARTS)
def test_feed_charts_carry_one_merged_two_column_legend(kind: str) -> None:
    """Sharing the field merges shape and colour into a single legend."""
    n_ant = 4
    ds = _make_plot_ds(n_ant=n_ant, n_spw=3, success=True)
    spec = _frequency_charts(PlotData(ds))[kind].to_dict()
    encoding = _samples_layer(spec, kind)["encoding"]

    legend = encoding["shape"]["legend"]
    assert legend == encoding["color"]["legend"]
    assert legend["columns"] == 2
    assert legend["direction"] == "horizontal"
    assert legend["symbolLimit"] == 2 * n_ant

    vega = vl_convert.vegalite_to_vega(spec)
    assert len(vega["legends"]) == 1
    assert {"fill", "shape"} <= set(vega["legends"][0])


@pytest.mark.parametrize("kind", _FEED_CHARTS)
def test_feed_charts_label_the_feed_in_the_tooltip(kind: str) -> None:
    ds = _make_plot_ds(n_spw=3, success=True)
    spec = _frequency_charts(PlotData(ds))[kind].to_dict()
    tooltip = _samples_layer(spec, kind)["encoding"]["tooltip"]

    feed = next(item for item in tooltip if item["field"] == "polarization")
    assert feed["title"] == "Feed"


@pytest.mark.parametrize("kind", _FEED_CHARTS)
def test_feed_charts_leave_the_mean_overlay_feed_collapsed(kind: str) -> None:
    """The scatter splits the feeds; the summary overlay still averages them."""
    n_spw = 3
    ds = _make_plot_ds(n_ant=4, n_spw=n_spw, success=True)
    spec = _frequency_charts(PlotData(ds))[kind].to_dict()

    rows = _mean_rows(spec)
    assert len(rows) == n_spw
    assert "polarization" not in rows[0]
    assert "antenna" not in rows[0]


def test_frequency_charts_share_one_plotting_area() -> None:
    """Switching plot types must not move the x-axis: same data rectangle.

    ``width`` has to keep meaning the data rectangle, so the legend grows the
    SVG to the right rather than eating the plot. An ``autosize`` of ``fit``
    would invert that silently, hence the range assertion.
    """
    ds = _make_plot_ds(n_ant=4, n_spw=3, success=True, with_am=True)
    charts = _frequency_charts(PlotData(ds))

    geometry = set()
    for chart in charts.values():
        spec = chart.to_dict()
        vega = vl_convert.vegalite_to_vega(spec)
        x_scale = next(s for s in vega["scales"] if s["name"] == "x")
        assert x_scale["range"] == [0, {"signal": "width"}]
        geometry.add((spec["width"], spec["height"]))
    assert len(geometry) == 1


@pytest.mark.parametrize("kind", _FEED_CHARTS)
def test_feed_charts_pad_the_grid_legend_rows(kind: str) -> None:
    """Vega packs two-column legend rows tighter than single-column ones.

    Without the padding the feed legends read visibly tighter than the τ
    legend when switching plot types in the weblog. The value is tuned
    against the browser, not measured here: vl_convert lays out entry
    heights with its own bundled fonts and does not reproduce the rendered
    geometry, so only the presence of the compensation is asserted.
    """
    ds = _make_plot_ds(n_ant=4, n_spw=3, success=True)
    spec = _frequency_charts(PlotData(ds))[kind].to_dict()
    legend = _samples_layer(spec, kind)["encoding"]["shape"]["legend"]
    assert legend["rowPadding"] == plot._FEED_LEGEND_ROW_PADDING


def test_tau_vs_frequency_accepts_scan_list() -> None:
    ds = _make_plot_ds(n_scan=3, n_ant=2, n_spw=2, success=True, with_am=True)
    chart = PlotData(ds).tau_vs_frequency(scans=[1, 2, 3]).build()
    assert isinstance(chart, alt.LayerChart)
    spec = chart.to_dict()
    assert len(spec["layer"]) == 3  # samples + mean + am line


def test_tau_vs_frequency_single_scan_via_list() -> None:
    ds = _make_plot_ds(success=True)
    chart = PlotData(ds).tau_vs_frequency(scans=[1]).build()
    assert isinstance(chart, alt.LayerChart)


def test_tcal_vs_frequency_accepts_scan_list() -> None:
    ds = _make_plot_ds(n_scan=2, n_spw=2, success=True)
    ds["tcal_fit"].values *= 1.1
    chart = PlotData(ds).tcal_vs_frequency(scans=[1, 2]).build()
    assert isinstance(chart, alt.LayerChart)


def test_c_vs_frequency_accepts_scan_list() -> None:
    ds = _make_plot_ds(n_scan=2, n_spw=2, success=True)
    ds["tcal_fit"].values *= 1.05
    chart = PlotData(ds).c_vs_frequency(scans=[1, 2]).build()
    assert isinstance(chart, alt.LayerChart)


def test_atmospheric_profile_returns_layerchart() -> None:
    ds = _make_plot_ds(n_scan=2, success=True, with_atm=True)
    chart = PlotData(ds).atmospheric_profile().build()
    assert isinstance(chart, alt.LayerChart)
    spec = chart.to_dict()
    # T line + mixing-ratio line.
    assert len(spec["layer"]) == 2
    marks = {layer["mark"]["type"] for layer in spec["layer"]}
    assert marks == {"line"}
    # x-scales must be independent so the two measures get separate axes.
    assert spec["resolve"]["scale"]["x"] == "independent"


def test_atmospheric_profile_axes_and_scales() -> None:
    ds = _make_plot_ds(success=True, with_atm=True)
    spec = PlotData(ds).atmospheric_profile().build().to_dict()
    orients: set[str] = set()
    x_scale_types: set[str] = set()
    for layer in spec["layer"]:
        x_enc = layer["encoding"]["x"]
        orients.add(x_enc["axis"]["orient"])
        x_scale_types.add(x_enc["scale"].get("type", "linear"))
        y_scale = layer["encoding"]["y"]["scale"]
        assert y_scale["type"] == "log"
        # Domain runs from 1 hPa at top to ≥850 hPa at bottom (reversed
        # so high pressure sits at the bottom of the chart).
        assert y_scale["domain"][0] == 1
        assert y_scale["domain"][1] >= 850
        assert y_scale["reverse"] is True
    assert orients == {"bottom", "top"}
    assert x_scale_types == {"linear", "log"}


def _profile_rows(spec: dict) -> list[dict]:
    """Extract the (deduped) row list from an AtmosphericProfile spec."""
    return spec["datasets"][spec["data"]["name"]]


def test_atmospheric_profile_kelvin_unit() -> None:
    ds = _make_plot_ds(success=True, with_atm=True)
    spec = PlotData(ds).atmospheric_profile(temperature_unit="K").build().to_dict()
    t_layer = next(
        layer
        for layer in spec["layer"]
        if layer["encoding"]["x"]["axis"]["orient"] == "bottom"
    )
    assert t_layer["encoding"]["x"]["field"] == "temperature_K"
    rows = _profile_rows(spec)
    # Synthetic profile uses 280 → 210 K; values must be in Kelvin range.
    assert max(row["temperature_K"] for row in rows) > 250


def test_atmospheric_profile_per_scan_selection() -> None:
    ds = _make_plot_ds(n_scan=3, success=True, with_atm=True)
    # Make scan 2 distinctive so we can verify selection.
    ds["atm_temperature"].values[1, :] = 250.0
    spec = PlotData(ds).atmospheric_profile(scan=2).build().to_dict()
    rows = _profile_rows(spec)
    # Scan 2 was set uniformly to 250 K → -23.15 °C.
    assert all(abs(row["temperature_C"] - (250.0 - 273.15)) < 1e-3 for row in rows)


def test_atmospheric_profile_rejects_bad_unit() -> None:
    import pytest

    ds = _make_plot_ds(success=True, with_atm=True)
    with pytest.raises(ValueError, match="temperature_unit"):
        PlotData(ds).atmospheric_profile(temperature_unit="F")


def test_atmospheric_profile_line_order_is_pressure() -> None:
    """Both lines must trace in pressure order, not in T/VMR order.

    Vega-Lite's default ``mark_line`` sort is by x; without an explicit
    ``order`` encoding a non-monotonic T or VMR profile renders as a
    zigzag instead of a smooth atmospheric trace.
    """
    ds = _make_plot_ds(success=True, with_atm=True)
    spec = PlotData(ds).atmospheric_profile().build().to_dict()
    for layer in spec["layer"]:
        order = layer["encoding"].get("order")
        assert order is not None
        assert order["field"] == "pressure_hPa"


def test_atmospheric_profile_pan_binds_all_axes() -> None:
    """Pan/zoom must cover both x axes and the shared y axis.

    The two x scales are independent, so each layer carries its own
    x-scale binding; y is bound once at the composition level. A drag
    fires all three so the user can pan both lines together on whichever
    axis they grab.
    """
    ds = _make_plot_ds(success=True, with_atm=True)
    spec = PlotData(ds).atmospheric_profile().build().to_dict()
    # Altair hoists layer-level params to the top of the layered spec.
    # Asserting by explicit name confirms none were deduplicated away
    # (the failure mode when autogen names collide).
    scale_params = {
        p["name"]: p["select"]["encodings"]
        for p in spec.get("params", [])
        if p.get("bind") == "scales"
    }
    assert scale_params == {"t_pan": ["x"], "q_pan": ["x"], "y_pan": ["y"]}


# ---------------------------------------------------------------------------
# fit_quality_heatmap
# ---------------------------------------------------------------------------


def test_fit_quality_heatmap_single_scan_is_rect_chart() -> None:
    ds = _make_plot_ds(n_ant=3, n_spw=2, success=True)
    chart = PlotData(ds).fit_quality_heatmap(scans=1).build()
    spec = chart.to_dict()
    # Single scan → no facet wrapper; a plain Chart with mark.rect.
    assert spec["mark"]["type"] == "rect"
    assert spec["encoding"]["x"]["field"] == "spw"
    assert spec["encoding"]["y"]["field"] == "antenna"


def test_fit_quality_heatmap_multi_scan_facets_by_scan() -> None:
    ds = _make_plot_ds(n_scan=3, n_ant=2, n_spw=2, success=True)
    chart = PlotData(ds).fit_quality_heatmap().build()
    spec = chart.to_dict()
    # Facet column carries scan; the inner spec is the rect chart.
    assert spec["facet"]["column"]["field"] == "scan"
    assert spec["spec"]["mark"]["type"] == "rect"


def test_fit_quality_heatmap_tooltip_carries_required_fields() -> None:
    ds = _make_plot_ds(n_ant=2, n_spw=2, success=True)
    spec = PlotData(ds).fit_quality_heatmap(scans=1).build().to_dict()
    fields = [item.get("field") for item in spec["encoding"]["tooltip"]]
    for required in ("antenna", "spw", "scan", "flag_fraction", "fit_reason"):
        assert required in fields


def test_fit_quality_heatmap_colors_by_fit_reason() -> None:
    ds = _make_plot_ds(n_ant=2, n_spw=2, success=True)
    spec = PlotData(ds).fit_quality_heatmap(scans=1).build().to_dict()
    color = spec["encoding"]["color"]
    assert color["field"] == "fit_reason"
    # Domain locks the categorical order so the legend renders consistently.
    assert "ok" in color["scale"]["domain"]
    assert "fit_failed" in color["scale"]["domain"]


def test_fit_quality_heatmap_flag_fraction_excludes_nan_pad() -> None:
    """Denominator must be n_real_samples, not n_time × n_pol.

    Both readers NaN-init switched_diff and only write observed cells,
    so the real-sample mask is `~isnan(switched_diff)`. A scan with 2 of
    5 time slots holding data and one (pol, time) cell flagged within
    the data region should report 1/(2*2)=0.25, not 1/(5*2)=0.10.
    """
    ds = _make_plot_ds(n_scan=1, n_ant=1, n_spw=1, success=True)
    # Mark the last 3 time samples as NaN-pad (no input data, flag=True).
    ds["switched_diff"].values[0, 0, 0, :, 2:] = np.nan
    ds["flag"].values[0, 0, 0, :, 2:] = True
    # One genuine flag in the real region: (pol=0, time=1).
    ds["flag"].values[0, 0, 0, 0, 1] = True
    spec = PlotData(ds).fit_quality_heatmap(scans=1).build().to_dict()
    rows = spec["datasets"][spec["data"]["name"]]
    [row] = rows
    assert abs(row["flag_fraction"] - 0.25) < 1e-6


def test_fit_quality_heatmap_drops_missing_spw_cells() -> None:
    """Cells the scan never observed must not render.

    Readers leave ``switched_diff`` all-NaN with ``flag=True`` for
    (scan, antenna, spw) cells the scan didn't observe (one band per
    scan on the VLA, ~108 spws). Without the drop, those cells
    dominate the heatmap as fully-flagged ``too_few_samples``.
    """
    ds = _make_plot_ds(n_scan=1, n_ant=1, n_spw=2, success=True)
    # spw=1 was never observed: no data, flag fully True.
    ds["switched_diff"].values[0, 0, 1, :, :] = np.nan
    ds["flag"].values[0, 0, 1, :, :] = True
    spec = PlotData(ds).fit_quality_heatmap(scans=1).build().to_dict()
    rows = spec["datasets"][spec["data"]["name"]]
    assert {row["spw"] for row in rows} == {0}


def test_fit_quality_heatmap_facet_x_scale_is_independent() -> None:
    """VLA scans observe disjoint spw blocks (one band per scan).

    Without independent x scales, every facet inherits the global spw
    domain and the data crowds into a thin scan-specific strip — cells
    outside the first facet end up at off-screen x positions. The fix
    is ``resolve_scale(x='independent')`` so each facet sizes its own
    x-axis to its actually-observed spws.
    """
    ds = _make_plot_ds(n_scan=3, n_ant=2, n_spw=2, success=True)
    spec = PlotData(ds).fit_quality_heatmap().build().to_dict()
    assert spec["resolve"]["scale"]["x"] == "independent"


def test_fit_quality_heatmap_accepts_scan_list() -> None:
    ds = _make_plot_ds(n_scan=3, n_ant=2, n_spw=2, success=True)
    chart = PlotData(ds).fit_quality_heatmap(scans=[1, 3]).build()
    spec = chart.to_dict()
    assert spec["facet"]["column"]["field"] == "scan"
    scans_in_data = {row["scan"] for row in spec["datasets"][spec["data"]["name"]]}
    assert scans_in_data == {1, 3}


# ---------------------------------------------------------------------------
# predicted_tsys helper + residual_rms_heatmap
# ---------------------------------------------------------------------------


def test_predicted_tsys_default_uses_zenith_angle_shape() -> None:
    from tipopac.physics import predicted_tsys

    ds = _make_plot_ds(n_scan=2, n_ant=3, n_spw=2, success=True)
    pred = predicted_tsys(ds)
    assert pred.dims == ("scan", "antenna", "spw", "polarization", "time")
    assert pred.shape == (2, 3, 2, 2, 5)


def test_predicted_tsys_dense_grid_overlay_matches_tsys_model() -> None:
    """Dense-grid call must equal tsys_model evaluated point-wise."""
    from tipopac.physics import predicted_tsys, tsys_model

    from tipopac.physics import T_CMB, k2nt

    ds = _make_plot_ds(n_scan=1, n_ant=1, n_spw=1, success=True)
    cell = ds.sel(scan=1, antenna="ea01", spw=0)
    z_grid = xr.DataArray(np.linspace(35.0, 75.0, 9), dims=("z",))
    pred = predicted_tsys(cell, z_deg=z_grid).sel(polarization="R").values
    expected = tsys_model(
        z_grid.values,
        float(cell["T0_tip"].sel(polarization="R")),
        float(cell["tau_zenith"]),
        float(cell["Twmt"]),
        float(k2nt(T_CMB, float(cell["frequency"]))),
    )
    # tcal_fit == tcal_ref in the fixture, so c == 1 and pred == tsys_model.
    np.testing.assert_allclose(pred, expected, rtol=1e-5)


def test_predicted_tsys_divides_by_c_in_tcal_solve_mode() -> None:
    """When tcal_fit/tcal_ref != 1, the prediction must divide by c."""
    from tipopac.physics import predicted_tsys, tsys_model

    from tipopac.physics import T_CMB, k2nt

    ds = _make_plot_ds(n_scan=1, n_ant=1, n_spw=1, success=True)
    ds["tcal_fit"].values[:] *= 1.2  # c = 1.2 for both pols
    cell = ds.sel(scan=1, antenna="ea01", spw=0)
    z_grid = xr.DataArray(np.linspace(35.0, 75.0, 5), dims=("z",))
    pred = predicted_tsys(cell, z_deg=z_grid).sel(polarization="R").values
    base = tsys_model(
        z_grid.values,
        float(cell["T0_tip"].sel(polarization="R")),
        float(cell["tau_zenith"]),
        float(cell["Twmt"]),
        float(k2nt(T_CMB, float(cell["frequency"]))),
    )
    np.testing.assert_allclose(pred, base / 1.2, rtol=1e-5)


def test_residual_rms_heatmap_zero_when_data_equals_model() -> None:
    """If Tsys is set exactly to the model, the heatmap RMS is 0."""
    from tipopac.physics import predicted_tsys

    ds = _make_plot_ds(n_scan=1, n_ant=1, n_spw=1, success=True)
    ds["Tsys"].values[:] = predicted_tsys(ds).values
    spec = PlotData(ds).residual_rms_heatmap(scans=1).build().to_dict()
    rows = spec["datasets"][spec["data"]["name"]]
    [row] = rows
    assert row["residual_rms_K"] == 0.0


def test_residual_rms_heatmap_matches_closed_form_offset() -> None:
    """Constant +2 K offset on Tsys yields RMS = 2 K everywhere."""
    from tipopac.physics import predicted_tsys

    ds = _make_plot_ds(n_scan=1, n_ant=1, n_spw=1, success=True)
    ds["Tsys"].values[:] = predicted_tsys(ds).values + 2.0
    spec = PlotData(ds).residual_rms_heatmap(scans=1).build().to_dict()
    rows = spec["datasets"][spec["data"]["name"]]
    [row] = rows
    assert abs(row["residual_rms_K"] - 2.0) < 1e-4


def test_residual_rms_heatmap_excludes_flagged_samples() -> None:
    """A flagged outlier leaves the closed-form 2 K RMS untouched."""
    from tipopac.physics import predicted_tsys

    ds = _make_plot_ds(n_scan=1, n_ant=1, n_spw=1, success=True)
    ds["Tsys"].values[:] = predicted_tsys(ds).values + 2.0
    ds["Tsys"].values[0, 0, 0, 0, 1] = 1e4
    ds["flag"].values[0, 0, 0, 0, 1] = True
    spec = PlotData(ds).residual_rms_heatmap(scans=1).build().to_dict()
    rows = spec["datasets"][spec["data"]["name"]]
    [row] = rows
    assert abs(row["residual_rms_K"] - 2.0) < 1e-4


def test_residual_rms_heatmap_drops_failed_fit_cells() -> None:
    """NaN fit params ⇒ NaN predicted Tsys ⇒ NaN RMS ⇒ row dropped."""
    ds = _make_plot_ds(n_scan=1, n_ant=2, n_spw=1, success=True)
    # ea02 has no valid fit: NaN out T0_tip and tau_zenith.
    ds["T0_tip"].values[0, 1, 0, :] = np.nan
    ds["tau_zenith"].values[0, 1, 0] = np.nan
    ds["fit_reason"].values[0, 1, 0] = "fit_failed"
    spec = PlotData(ds).residual_rms_heatmap(scans=1).build().to_dict()
    rows = spec["datasets"][spec["data"]["name"]]
    antennas = {row["antenna"] for row in rows}
    assert antennas == {"ea01"}


def test_residual_rms_heatmap_color_is_continuous_log() -> None:
    ds = _make_plot_ds(n_ant=2, n_spw=2, success=True)
    spec = PlotData(ds).residual_rms_heatmap(scans=1).build().to_dict()
    color = spec["encoding"]["color"]
    assert color["field"] == "residual_rms_K"
    assert color["type"] == "quantitative"
    assert color["scale"]["type"] == "log"


def test_residual_rms_heatmap_tooltip_carries_fit_reason() -> None:
    """fit_reason is the categorical diagnostic alongside the continuous RMS."""
    ds = _make_plot_ds(n_ant=2, n_spw=2, success=True)
    spec = PlotData(ds).residual_rms_heatmap(scans=1).build().to_dict()
    fields = [item.get("field") for item in spec["encoding"]["tooltip"]]
    for required in (
        "antenna",
        "spw",
        "scan",
        "flag_fraction",
        "residual_rms_K",
        "fit_reason",
    ):
        assert required in fields


def test_residual_rms_heatmap_multi_scan_facets_independent_x() -> None:
    ds = _make_plot_ds(n_scan=3, n_ant=2, n_spw=2, success=True)
    spec = PlotData(ds).residual_rms_heatmap().build().to_dict()
    assert spec["facet"]["column"]["field"] == "scan"
    assert spec["resolve"]["scale"]["x"] == "independent"


def test_save_all_writes_residual_rms_heatmap(tmp_path: Path) -> None:
    ds = _make_plot_ds(n_scan=2, n_ant=2, n_spw=2, success=True)
    PlotData(ds).save_all(tmp_path)
    assert (_g(tmp_path) / "residual_rms_heatmap.html").exists()


# ---------------------------------------------------------------------------
# save_all integration tests (write plot files only; no index.html — that
# lives in tipopac.weblog and is exercised in test_weblog.py).
# ---------------------------------------------------------------------------


def test_save_all_writes_tipping_curves(tmp_path: Path) -> None:
    ds = _make_plot_ds(success=True)
    PlotData(ds).save_all(tmp_path, plot_elev=True)
    htmls = list(_g(tmp_path).glob("tippingcurve_*.html"))
    assert len(htmls) == 1


def test_save_all_filename_convention(tmp_path: Path) -> None:
    ds = _make_plot_ds(success=True)
    PlotData(ds).save_all(tmp_path, plot_elev=True)
    [html] = list(_g(tmp_path).glob("tippingcurve_*.html"))
    assert html.name == "tippingcurve_spw_0_ea01_scan_1.html"


def test_save_all_skips_failed_cells(tmp_path: Path) -> None:
    ds = _make_plot_ds(success=False)
    PlotData(ds).save_all(tmp_path, plot_elev=True)
    assert list(_g(tmp_path).glob("tippingcurve_*.html")) == []
    # No index.html is written by save_all — that's weblog.build_weblog's job.
    assert not (tmp_path / "index.html").exists()


def test_save_all_creates_output_dir(tmp_path: Path) -> None:
    out = tmp_path / "new_subdir" / "plots"
    ds = _make_plot_ds(success=True)
    PlotData(ds).save_all(out, plot_elev=True)
    assert out.is_dir()
    assert len(list(_g(out).glob("tippingcurve_*.html"))) == 1


def test_save_all_with_am_overlay(tmp_path: Path) -> None:
    ds = _make_plot_ds(success=True, with_am=True)
    PlotData(ds).save_all(tmp_path, plot_elev=True)
    assert len(list(_g(tmp_path).glob("tippingcurve_*.html"))) == 1
    assert (_g(tmp_path) / "tau_vs_frequency.html").exists()


def test_save_all_multi_cell(tmp_path: Path) -> None:
    ds = _make_plot_ds(n_scan=2, n_ant=3, n_spw=2, success=True)
    PlotData(ds).save_all(tmp_path, plot_elev=True)
    assert len(list(_g(tmp_path).glob("tippingcurve_*.html"))) == 2 * 3 * 2
    # tau_vs_frequency is a single aggregate file across all scans.
    assert (_g(tmp_path) / "tau_vs_frequency.html").exists()


def test_save_all_partial_success(tmp_path: Path) -> None:
    ds = _make_plot_ds(n_scan=1, n_ant=2, n_spw=1, success=True)
    ds["fit_success"].values[0, 1, 0] = False
    PlotData(ds).save_all(tmp_path, plot_elev=True)
    htmls = list(_g(tmp_path).glob("tippingcurve_*.html"))
    assert len(htmls) == 1


def test_save_all_writes_only_html(tmp_path: Path) -> None:
    ds = _make_plot_ds(success=True, with_am=True)
    PlotData(ds).save_all(tmp_path)
    # No matplotlib-era extensions should leak through.
    for ext in ("pdf", "png", "svgz"):
        assert list(_g(tmp_path).glob(f"*.{ext}")) == []


def test_save_all_always_writes_tcal_ref(tmp_path: Path) -> None:
    ds = _make_plot_ds(success=True)
    PlotData(ds).save_all(tmp_path)
    assert (_g(tmp_path) / "tcal_ref_vs_frequency.html").exists()


def test_save_all_skips_tcal_fit_and_c_in_independent_tau_mode(
    tmp_path: Path,
) -> None:
    ds = _make_plot_ds(n_spw=2, success=True, mode="independent_tau")
    PlotData(ds).save_all(tmp_path)
    assert not (_g(tmp_path) / "tcal_fit_vs_frequency.html").exists()
    assert not (_g(tmp_path) / "c_vs_frequency.html").exists()


def test_save_all_emits_tcal_fit_and_c_when_stage_c_ran(tmp_path: Path) -> None:
    """independent_tau plus a Stage-C sigma_tcal is a fitted c, so it plots."""
    ds = _make_plot_ds(n_spw=2, success=True, mode="independent_tau")
    ds["tcal_fit"].values *= 1.05
    ds["sigma_tcal"] = (
        ("scan", "antenna", "spw", "polarization"),
        np.full(ds["tcal_fit"].shape, 0.05, dtype=np.float32),
    )
    PlotData(ds).save_all(tmp_path)
    assert (_g(tmp_path) / "tcal_fit_vs_frequency.html").exists()
    assert (_g(tmp_path) / "c_vs_frequency.html").exists()


def test_t0_vs_frequency_plots_t0_with_a_fixed_axis() -> None:
    ds = _make_plot_ds(n_spw=3, success=True, with_stage_c=True)
    spec = PlotData(ds).t0_vs_frequency(scans=1).build().to_dict()
    assert len(spec["layer"]) == 2
    samples = spec["layer"][0]
    assert samples["encoding"]["y"]["field"] == "T0"
    assert samples["encoding"]["y"]["scale"]["domain"] == [0.0, 150.0]
    assert {"T0", "sigma_T0", "polarization"} <= set(_tooltip_fields(samples))


def test_save_all_emits_t0_only_when_stage_c_ran(tmp_path: Path) -> None:
    PlotData(_make_plot_ds(success=True)).save_all(tmp_path / "a")
    assert not (_g(tmp_path / "a") / "t0_vs_frequency.html").exists()
    PlotData(_make_plot_ds(success=True, with_stage_c=True)).save_all(tmp_path / "b")
    assert (_g(tmp_path / "b") / "t0_vs_frequency.html").exists()


def _beta_layers(spec: dict) -> tuple[list[dict], list[dict]]:
    """Rows behind the open (fallback) and filled (fitted) β scatters."""
    points = [
        lyr
        for lyr in spec["layer"]
        if lyr["mark"]["type"] == "point"
        and "transform" in lyr
        and lyr["transform"] != [{"filter": "show_mean"}]
    ]
    by_fill = {
        lyr["mark"]["filled"]: spec["datasets"][lyr["data"]["name"]] for lyr in points
    }
    return by_fill[False], by_fill[True]


def test_compression_vs_frequency_splits_fits_from_fallbacks() -> None:
    """Fallbacks draw open, unapplied cells drop out, and the mean is over fits alone."""
    ds = _make_plot_ds(n_ant=4, n_spw=1, success=True, with_compression=True)
    ds["compression_beta"].values[0, :, 0, 0] = [0.04, 0.06, 0.0763, 0.0]
    ds["compression_beta"].values[0, :, 0, 1] = [0.04, 0.06, 0.0653, 0.0]
    ds["compression_reason"].values[0, :, 0, :] = [
        ["ok"] * 2,
        ["ok"] * 2,
        ["high_chi2"] * 2,
        ["no_data"] * 2,
    ]
    spec = PlotData(ds).compression_vs_frequency().build().to_dict()
    hollow, filled = _beta_layers(spec)

    assert {r["antenna"] for r in filled} == {"ea01", "ea02"}
    assert {(r["antenna"], r["compression_reason"]) for r in hollow} == {
        ("ea03", "high_chi2")
    }
    assert "fitted" not in filled[0]
    assert _mean_rows(spec)[0]["mean_beta"] == pytest.approx(0.05)
    domains = [
        lyr["encoding"]["shape"]["scale"]["domain"]
        for lyr in spec["layer"]
        if "shape" in lyr.get("encoding", {})
    ]
    assert domains == [[f"ea0{i} {f}" for i in (1, 2, 3) for f in ("L", "R")]] * 2


def test_compression_legend_matches_the_t0_legend_with_fallbacks_present() -> None:
    """Open fallback marks must not strip the legend's click handlers or resize its symbols."""
    ds = _make_plot_ds(n_ant=3, n_spw=2, with_compression=True, with_stage_c=True)
    ds["compression_reason"].values[0, 0, 0, :] = "high_chi2"
    pd_obj = PlotData(ds)
    beta, t0 = (
        vl_convert.vegalite_to_vega(c.build().to_dict())["legends"][0]
        for c in (pd_obj.compression_vs_frequency(), pd_obj.t0_vs_frequency())
    )
    assert beta["encode"] == t0["encode"]
    assert beta["encode"]["symbols"]["interactive"] is True
    assert beta["symbolStrokeWidth"] == 0


def test_compression_legend_selection_hides_fallbacks_and_fades_the_prior() -> None:
    """Fallbacks stack at the prior, so a dimmed opacity would sum back to opaque."""
    ds = _make_plot_ds(n_ant=3, n_spw=2, with_compression=True)
    ds["compression_reason"].values[0, 0, 0, :] = "high_chi2"
    spec = PlotData(ds).compression_vs_frequency().build().to_dict()
    param = next(p["name"] for p in spec["params"] if p.get("bind") == "legend")
    hollow = next(lyr for lyr in spec["layer"] if lyr["mark"].get("filled") is False)
    rules = [lyr for lyr in spec["layer"] if lyr["mark"]["type"] == "rule"]

    assert hollow["encoding"]["opacity"]["condition"]["param"] == param
    assert hollow["encoding"]["opacity"]["value"] == 0.0
    for rule in rules:
        assert rule["encoding"]["opacity"]["condition"]["param"] == param
        assert rule["encoding"]["opacity"]["value"] == Plot.OPACITY_DIMMED


def test_compression_vs_frequency_draws_the_prior_per_feed() -> None:
    ds = _make_plot_ds(n_spw=2, success=True, freq_Hz=19e9, with_compression=True)
    spec = PlotData(ds).compression_vs_frequency().build().to_dict()
    rules = [lyr for lyr in spec["layer"] if lyr["mark"]["type"] == "rule"]

    assert [r["mark"]["color"] for r in rules] == [Plot.COLOR_L_POL, Plot.COLOR_R_POL]
    rows = spec["datasets"][rules[1]["data"]["name"]]
    assert len(rows) == 2
    assert rows[0]["prior"] == pytest.approx(PRIOR[("K-wing", "R")])
    assert rows[0]["f_hi"] - rows[0]["f_lo"] == pytest.approx(2.0)


def test_save_all_emits_compression_only_when_the_fix_ran(tmp_path: Path) -> None:
    PlotData(_make_plot_ds(success=True)).save_all(tmp_path / "a")
    assert not (_g(tmp_path / "a") / "compression_vs_frequency.html").exists()
    ds = _make_plot_ds(success=True, with_compression=True)
    PlotData(ds).save_all(tmp_path / "b")
    assert (_g(tmp_path / "b") / "compression_vs_frequency.html").exists()


def test_save_all_emits_tcal_fit_and_c_in_solve_mode(tmp_path: Path) -> None:
    ds = _make_plot_ds(n_spw=2, success=True, mode="independent_tau_solve")
    ds["tcal_fit"].values *= 1.05
    PlotData(ds).save_all(tmp_path)
    assert (_g(tmp_path) / "tcal_fit_vs_frequency.html").exists()
    assert (_g(tmp_path) / "c_vs_frequency.html").exists()


def test_save_all_writes_fit_quality_heatmap(tmp_path: Path) -> None:
    ds = _make_plot_ds(n_scan=2, n_ant=2, n_spw=2, success=True)
    PlotData(ds).save_all(tmp_path)
    assert (_g(tmp_path) / "fit_quality_heatmap.html").exists()


def test_save_all_writes_atmospheric_profile_when_present(tmp_path: Path) -> None:
    ds = _make_plot_ds(success=True, with_atm=True)
    PlotData(ds).save_all(tmp_path)
    assert (_g(tmp_path) / "atmospheric_profile.html").exists()


def test_save_all_skips_atmospheric_profile_when_absent(tmp_path: Path) -> None:
    ds = _make_plot_ds(success=True)
    PlotData(ds).save_all(tmp_path)
    assert not (_g(tmp_path) / "atmospheric_profile.html").exists()


# ---------------------------------------------------------------------------
# Summary page
# ---------------------------------------------------------------------------


def _summary_html(**pwv: object) -> str:
    """Render the summary page for a 2-scan dataset with the given PWV vars."""
    ds = _make_plot_ds(n_scan=2, n_ant=2, n_spw=2)
    ds.attrs["atm_profile_source"] = "open_meteo"
    for name, values in pwv.items():
        arr = np.asarray(values, dtype=np.float32)
        if name.startswith("pwv_e") or name == "pwv":
            ds[name] = (("group", "antenna"), arr[None, :])
        else:
            ds[name] = (("scan",), arr)
    return PlotData(ds).summary()._render()


def test_summary_reports_fitted_pwv_with_error() -> None:
    body = _summary_html(pwv=[3.21, 3.21], pwv_err=[0.12, 0.12])
    assert "<dt>Fitted PWV (median ± typical σ)</dt><dd>3.21 ± 0.12 mm</dd>" in body


def test_summary_reports_fitted_pwv_without_error_var() -> None:
    body = _summary_html(pwv=[3.21, 3.21])
    assert "<dt>Fitted PWV (median ± typical σ)</dt><dd>3.21 mm</dd>" in body


def test_summary_notes_pwv_at_the_search_bound() -> None:
    body = _summary_html(pwv=[1.0, 3.21], pwv_err=[0.12, 0.12])
    assert "(1 at search bound)</dd>" in body


def test_summary_fitted_pwv_missing() -> None:
    assert "<dt>Fitted PWV (median ± typical σ)</dt><dd>—</dd>" in _summary_html()


def test_summary_row_labels_hrrr_pwv_on_open_meteo() -> None:
    body = _summary_html(pwv_model=[4.5, 4.75])
    assert "<th>HRRR PWV [mm]</th><td>4.50</td><td>4.75</td>" in body


def test_summary_row_labels_profile_pwv_on_afgl() -> None:
    ds = _make_plot_ds(n_scan=1)
    ds.attrs["atm_profile_source"] = "afgl_midlatitude_winter"
    ds["pwv_model"] = (("scan",), np.array([6.0], dtype=np.float32))
    body = PlotData(ds).summary()._render()
    assert "<th>Profile PWV [mm]</th><td>6.00</td>" in body


def test_summary_pwv_row_missing() -> None:
    body = _summary_html()
    assert "<th>HRRR PWV [mm]</th><td>—</td><td>—</td>" in body


# ---------------------------------------------------------------------------
# Opacity table pages
# ---------------------------------------------------------------------------


def test_model_opacity_table_renders_every_grid_row() -> None:
    ds = _make_plot_ds(with_am=True)
    body = PlotData(ds).model_opacity_table()._render()

    assert body.count("<tr>") == 1 + ds["am_freq_grid"].size  # header + rows
    assert "<th>Frequency [GHz]</th>" in body
    # Frequencies are shown in GHz, τ to five decimals.
    assert f"<td>{ds['am_freq_grid'].values[0] / 1e9:.3f}</td>" in body
    assert "<td>0.05000</td>" in body


def test_model_opacity_table_without_am_curve() -> None:
    body = PlotData(_make_plot_ds()).model_opacity_table()._render()
    assert "No am model curve on this dataset." in body
    assert "<table" not in body


def test_measured_opacity_table_renders_one_row_per_scan_spw() -> None:
    ds = _make_plot_ds(n_scan=2, n_spw=3, with_am=True)
    body = PlotData(ds).measured_opacity_table()._render()

    assert body.count("<tr>") == 1 + 2 * 3
    assert "<th>τ measured [nepers]</th>" in body
    assert "<td>0.0500</td>" in body


def test_measured_opacity_table_without_fits() -> None:
    ds = _make_plot_ds().drop_vars(["tau_zenith", "tau_err"])
    body = PlotData(ds).measured_opacity_table()._render()
    assert "No fitted opacities on this dataset." in body


def test_save_all_writes_table_pages(tmp_path: Path) -> None:
    PlotData(_make_plot_ds(with_am=True)).save_all(tmp_path)
    assert (_g(tmp_path) / "model_opacity_table.html").exists()
    assert (_g(tmp_path) / "measured_opacity_table.html").exists()


def test_save_all_skips_model_table_without_am_curve(tmp_path: Path) -> None:
    PlotData(_make_plot_ds()).save_all(tmp_path)
    assert not (_g(tmp_path) / "model_opacity_table.html").exists()
    assert (_g(tmp_path) / "measured_opacity_table.html").exists()


# ---------------------------------------------------------------------------
# Per-group save_all layout + RunSummary
# ---------------------------------------------------------------------------


def _regroup(ds: xr.Dataset, scan_group: list[int]) -> xr.Dataset:
    """Re-label scans into groups and resize the group-dimensioned coords."""
    groups = np.asarray(scan_group, dtype=np.int32)
    n_group = int(groups.max()) + 1
    ds = ds.drop_vars(["group", "group_time_start", "group_time_end"])
    if "am_tau" in ds.data_vars:
        ds["am_tau"] = (
            ("group", "frequency_dense"),
            np.repeat(ds["am_tau"].values[:1], n_group, axis=0),
        )
    ds.coords["group"] = np.arange(n_group, dtype=np.int32)
    ds.coords["scan_group"] = (("scan",), groups)
    t0 = ds.coords["scan_time_start"].values
    t1 = ds.coords["scan_time_end"].values
    ds.coords["group_time_start"] = (
        ("group",),
        np.array([t0[groups == k].min() for k in range(n_group)]),
    )
    ds.coords["group_time_end"] = (
        ("group",),
        np.array([t1[groups == k].max() for k in range(n_group)]),
    )
    return ds


def test_save_all_writes_run_summary_at_top_level(tmp_path: Path) -> None:
    PlotData(_make_plot_ds()).save_all(tmp_path)
    assert (tmp_path / "run_summary.html").exists()
    assert not (tmp_path / "summary.html").exists()
    assert (_g(tmp_path) / "summary.html").exists()


def test_save_all_skips_a_failing_page_and_keeps_going(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One dead diagnostic must not cost the reader every page after it.

    The residual-RMS heatmap is written mid-set, so raising there used to
    take tcal_fit_vs_frequency, c_vs_frequency and the weblog index with it.
    """
    monkeypatch.setattr(
        PlotData,
        "residual_rms_heatmap",
        lambda self, *a, **kw: (_ for _ in ()).throw(ValueError("boom")),
    )
    with caplog.at_level(logging.ERROR, logger="tipopac.plot"):
        PlotData(_make_plot_ds(success=True)).save_all(tmp_path)

    assert not (_g(tmp_path) / "residual_rms_heatmap.html").exists()
    assert "plot failed, skipping: residual_rms_heatmap" in caplog.text
    for stem in ("tau_vs_frequency", "tcal_fit_vs_frequency", "c_vs_frequency"):
        assert (_g(tmp_path) / f"{stem}.html").exists()


def test_save_all_writes_one_subdir_per_group(tmp_path: Path) -> None:
    ds = _regroup(_make_plot_ds(n_scan=4, with_am=True), [0, 0, 1, 1])
    PlotData(ds).save_all(tmp_path)

    assert sorted(p.name for p in tmp_path.glob("group_*")) == ["group_0", "group_1"]
    for k in (0, 1):
        assert (_g(tmp_path, k) / "tau_vs_frequency.html").exists()
        assert (_g(tmp_path, k) / "summary.html").exists()


def test_save_all_group_dir_holds_only_that_groups_scans(tmp_path: Path) -> None:
    ds = _regroup(_make_plot_ds(n_scan=4), [0, 0, 1, 1])
    PlotData(ds).save_all(tmp_path, plot_elev=True)

    names = {p.name for p in _g(tmp_path, 0).glob("tippingcurve_*.html")}
    assert names == {
        "tippingcurve_spw_0_ea01_scan_1.html",
        "tippingcurve_spw_0_ea01_scan_2.html",
    }


def test_save_all_without_scan_group_raises(tmp_path: Path) -> None:
    ds = _make_plot_ds().drop_vars("scan_group")
    with pytest.raises(schema.SchemaError, match="scan_group"):
        PlotData(ds).save_all(tmp_path)


def test_run_summary_lists_each_group_and_its_scans() -> None:
    ds = _regroup(_make_plot_ds(n_scan=4), [0, 0, 1, 1])
    ds["pwv"] = (("group", "antenna"), np.array([[3.0], [7.0]], dtype=np.float32))
    ds["pwv_err"] = (("group", "antenna"), np.array([[0.1], [0.2]], dtype=np.float32))

    body = PlotData(ds).run_summary()._render()
    assert "<td>1, 2</td>" in body
    assert "<td>3, 4</td>" in body
    assert "3.00 ± 0.10" in body
    assert "7.00 ± 0.20" in body


def test_run_summary_renders_array_valued_attrs() -> None:
    """``_write_dataset_netcdf`` stores list attrs as arrays; reading one back
    used to abort ``_attr`` on ``value == ""``."""
    ds = _make_plot_ds()
    ds.attrs["selected_scans"] = np.array([1, 2, 3], dtype=np.int64)
    ds.attrs["selected_bands"] = np.array([], dtype="U")

    body = PlotData(ds).run_summary()._render()
    assert "<dt>Selected scans</dt><dd>1, 2, 3</dd>" in body
    assert "<dt>Selected bands</dt><dd>—</dd>" in body


def test_run_summary_pwv_missing_renders_dash() -> None:
    body = PlotData(_make_plot_ds()).run_summary()._render()
    assert "Time groups" in body
    assert "—" in body


def test_summary_names_its_group() -> None:
    ds = _regroup(_make_plot_ds(n_scan=4), [0, 0, 1, 1])
    body = PlotData(schema.select_group(ds, 1)).summary()._render()
    assert "<dd>Group 1</dd>" in body


def _cloud_ds(rms: float, suspect: bool, pwv_kaq: list[float]) -> xr.Dataset:
    ds = _make_plot_ds(n_scan=2)
    ds.coords["cloud_layer"] = ["total", "low", "mid", "high"]
    ds["cloud_cover"] = (
        ("scan", "cloud_layer"),
        np.array([[1.0, 0.0, 0.9, 0.2], [0.5, 0.0, 0.5, 0.0]], dtype=np.float32),
    )
    ds["tau_resid_frac"] = (("scan",), np.array([0.1, -0.05], dtype=np.float32))
    ds["tau_resid_rms"] = (("group",), np.array([rms], dtype=np.float32))
    ds["tau_resid_mean"] = (("group",), np.array([0.025], dtype=np.float32))
    ds["pwv_kaq"] = (("scan",), np.array(pwv_kaq, dtype=np.float32))
    ds["cloud_suspect"] = (("group",), np.array([suspect]))
    return ds


def test_summary_cloud_rows_and_warning() -> None:
    body = PlotData(_cloud_ds(0.08, True, [35.0, 50.0])).summary()._render()
    assert "<th>Cloud coverage (L/M/H) [%]</th><td>0 / 90 / 20</td>" in body
    assert "<strong>Possible cloud contamination</strong><ul><li>" in body
    assert "am model" not in body
    assert "<td>+10.0%</td>" in body
    assert "<td>35.0</td><td>≥ 50</td>" in body
    assert "RMS 8.0%, mean +2.5% (2 scans)" in body
    assert 'class="warn"' in body and "scan(s) 1, 2" in body
    run = PlotData(_cloud_ds(0.08, True, [35.0, 50.0])).run_summary()._render()
    assert "<td>8.0%</td><td>suspect</td>" in run


def test_summary_cloud_insufficient_scans_and_absent() -> None:
    body = PlotData(_cloud_ds(np.nan, False, [5.0, 6.0])).summary()._render()
    assert "insufficient scans (2)" in body
    assert 'class="warn"' not in body
    assert "<th>Cloud coverage (L/M/H) [%]</th><td>—</td>" in _summary_html()


def test_summary_reports_hrrr_pwv_excess() -> None:
    ds = _cloud_ds(0.02, True, [20.0, 8.0])
    ds["pwv_kaq_excess"] = (("scan",), np.array([12.0, 1.5], dtype=np.float32))
    body = PlotData(ds).summary()._render()
    assert "<th>Ka/Q PWV − HRRR [mm]</th><td>+12.0</td><td>+1.5</td>" in body
    assert "exceeds HRRR by more than 10 mm on scan(s) 1" in body
    assert "τ scatter" not in body.split('class="warn"')[1].split("</div>")[0]


def test_tau_vs_frequency_filters_nonpositive_and_zero_rounded_values() -> None:
    """Log y-axis layers must never receive tau <= 0 (including sub-5e-5 rounded to 0)."""
    ds = _make_plot_ds(n_scan=1, n_ant=2, n_spw=2, with_am=True)
    # SPW 0: ant 0 clamped to 0.0, ant 1 tiny (< 5e-5, rounds to 0.0000 at 4 digits)
    ds["tau_zenith"].values[0, :, 0] = [0.0, 1e-5]
    ds["fit_success"].values[0, :, 0] = False
    # am_tau includes a 0.0 point
    ds["am_tau"].values[0, 0] = 0.0

    spec = PlotData(ds).tau_vs_frequency().build().to_dict()
    for dataset in spec.get("datasets", {}).values():
        for row in dataset:
            for col in ("tau_zenith", "mean_tau", "am_tau"):
                if col in row:
                    assert row[col] > 0.0, f"non-positive {col}={row[col]} on log axis"


def test_residual_rms_heatmap_ignores_unflagged_horizon_zenith_angles() -> None:
    """Unflagged z >= 89 deg samples must not overflow predicted_tsys in the RMS heatmap."""
    ds = _make_plot_ds(n_scan=1, n_ant=1, n_spw=1)
    ds.attrs["mode"] = "independent_tau"
    ds.attrs["spillover_model"] = "eta_band_poly_v3"
    ds["zenith_angle"].values[0, 0, 0] = 90.0
    ds["zenith_angle"].values[0, 0, 1] = 90.5

    metric = PlotData(ds).residual_rms_heatmap()._metric_array()
    val = float(metric.values[0, 0, 0])
    assert np.isfinite(val)
    assert val < 50.0


def test_elevation_curve_derives_domain_and_grid_from_wide_za_range() -> None:
    """Samples outside [30, 70] deg must not be clipped on either x-axis or model line."""
    ds = _make_plot_ds(n_scan=1, n_ant=1, n_spw=1, success=True)
    ds["zenith_angle"].values[0, 0, :] = [15.0, 30.0, 50.0, 70.0, 82.0]

    chart = PlotData(ds).elevation_curve(scan=1, antenna="ea01", spw=0).build()
    spec = chart.to_dict()
    x_domain = spec["layer"][0]["encoding"]["x"]["scale"]["domain"]
    z_lo, z_hi = x_domain
    assert z_lo < 15.0
    assert z_hi > 82.0
    assert z_lo >= 0.0
    assert z_hi < 89.0

    model_df = chart.layer[1].data
    assert not model_df["Tsys"].isna().any()
    assert float(model_df["zenith_angle"].min()) == pytest.approx(z_lo, abs=0.02)
    assert float(model_df["zenith_angle"].max()) == pytest.approx(z_hi, abs=0.02)
    svg = vl_convert.vegalite_to_svg(chart.to_json())
    assert svg.startswith("<svg")


def test_elevation_curve_single_point_flat_za_has_strictly_increasing_domain() -> None:
    """A flat-ZA or single-sample cell still produces a valid non-degenerate domain."""
    ds = _make_plot_ds(n_scan=1, n_ant=1, n_spw=1, success=True)
    ds["zenith_angle"].values[0, 0, :] = 45.0

    chart = PlotData(ds).elevation_curve(scan=1, antenna="ea01", spw=0).build()
    spec = chart.to_dict()
    z_lo, z_hi = spec["layer"][0]["encoding"]["x"]["scale"]["domain"]
    assert z_lo < 45.0 < z_hi
    assert z_hi - z_lo >= 2.0
    assert vl_convert.vegalite_to_svg(chart.to_json()).startswith("<svg")


def test_elevation_curve_empty_cell_falls_back_cleanly() -> None:
    """When all samples are flagged, ElevationCurve falls back to [30, 75] deg."""
    ds = _make_plot_ds(n_scan=1, n_ant=1, n_spw=1, success=True)
    ds["flag"].values[:] = 1

    chart = PlotData(ds).elevation_curve(scan=1, antenna="ea01", spw=0).build()
    spec = chart.to_dict()
    assert spec["layer"][0]["encoding"]["x"]["scale"]["domain"] == [30.0, 75.0]
    assert len(chart.layer[0].data) == 0
    assert len(chart.layer[1].data) > 0
    assert vl_convert.vegalite_to_svg(chart.to_json()).startswith("<svg")


def test_residual_rms_heatmap_preserves_sub_5mk_precision_and_positive_domain() -> None:
    """Sub-0.005 K RMS must not round to 0.0 and must carry a valid log color domain."""
    import re

    from tipopac.physics import predicted_tsys

    ds = _make_plot_ds(n_scan=1, n_ant=2, n_spw=1, success=True)
    pred = predicted_tsys(ds).values
    ds["Tsys"].values[0, 0, :, :, :] = pred[0, 0, :, :, :] + 0.002
    ds["Tsys"].values[0, 1, :, :, :] = pred[0, 1, :, :, :] + 2.0

    heatmap = PlotData(ds).residual_rms_heatmap(scans=1)
    metric = heatmap._metric_array()
    assert float(metric.sel(scan=1, antenna="ea01", spw=0)) == pytest.approx(
        0.002, abs=1e-4
    )

    chart = heatmap.build()
    spec = chart.to_dict()
    scale = spec["encoding"]["color"]["scale"]
    assert scale["type"] == "log"
    assert scale["domainMin"] > 0.0
    assert scale["domainMax"] > scale["domainMin"]
    assert scale["clamp"] is True

    svg = vl_convert.vegalite_to_svg(chart.to_json())
    m = re.search(r'class="mark-rect role-mark marks".*?</g>', svg, re.S)
    assert m is not None
    fills = re.findall(r'fill="([^"]+)"', m.group(0))
    assert len(fills) == 2
    assert fills[0] != fills[1]


def test_residual_rms_heatmap_all_zero_has_valid_log_domain() -> None:
    """Exact-zero RMS cells keep residual_rms_K == 0.0 and a valid positive log scale."""
    from tipopac.physics import predicted_tsys

    ds = _make_plot_ds(n_scan=1, n_ant=1, n_spw=1, success=True)
    ds["Tsys"].values[:] = predicted_tsys(ds).values

    chart = PlotData(ds).residual_rms_heatmap(scans=1).build()
    spec = chart.to_dict()
    [row] = spec["datasets"][spec["data"]["name"]]
    assert row["residual_rms_K"] == 0.0
    scale = spec["encoding"]["color"]["scale"]
    assert scale["type"] == "log"
    assert scale["domainMin"] > 0.0
    assert scale["domainMax"] > scale["domainMin"]
    assert vl_convert.vegalite_to_svg(chart.to_json()).startswith("<svg")


def test_elevation_curve_filters_out_of_range_zenith_angles_from_scatter_and_y_scale() -> (
    None
):
    """Unflagged z < 0 or z >= ZENITH_MAX_DEG samples drop from scatter df and y_scale."""
    ds = _make_plot_ds(n_scan=1, n_ant=1, n_spw=1, success=True)
    # Valid samples at indices 1, 2, 3 (z=35, 50, 70; Tsys=80 K);
    # unflagged out-of-range samples at index 0 (z=-5) and index 4 (z=90.5) with huge Tsys.
    ds["zenith_angle"].values[0, 0, :] = [-5.0, 35.0, 50.0, 70.0, 90.5]
    ds["Tsys"].values[0, 0, 0, :, 0] = 5000.0
    ds["Tsys"].values[0, 0, 0, :, 4] = 9000.0

    chart = PlotData(ds).elevation_curve(scan=1, antenna="ea01", spw=0).build()
    scatter_df = chart.layer[0].data
    assert len(scatter_df) == 6  # 3 valid timestamps × 2 polarizations
    assert (scatter_df["zenith_angle"] >= 0.0).all()
    assert (scatter_df["zenith_angle"] < 89.0).all()

    spec = chart.to_dict()
    x_lo, x_hi = spec["layer"][0]["encoding"]["x"]["scale"]["domain"]
    assert 0.0 <= x_lo < 35.0
    assert 70.0 < x_hi < 89.0
    y_lo, y_hi = spec["layer"][0]["encoding"]["y"]["scale"]["domain"]
    assert y_lo > 0.0
    assert y_hi < 200.0  # not blown up to 9000 K
    assert vl_convert.vegalite_to_svg(chart.to_json()).startswith("<svg")


def test_summary_and_run_summary_use_persisted_pwv_grid_bounds() -> None:
    """Summary and RunSummary bound notes and Ka/Q cap use ds.attrs grid bounds/step."""
    ds = _make_plot_ds(n_scan=2, n_ant=2, n_spw=2)
    ds.attrs["atm_profile_source"] = "open_meteo"
    ds.attrs["pwv_grid_min_mm"] = 1.0
    ds.attrs["pwv_grid_max_mm"] = 10.0
    ds.attrs["pwv_grid_step_mm"] = 0.5
    ds["pwv"] = (("group", "antenna"), np.array([[9.7, 5.0]], dtype=np.float32))
    ds["pwv_err"] = (("group", "antenna"), np.array([[0.1, 0.1]], dtype=np.float32))
    ds["pwv_kaq"] = (("scan",), np.array([9.99, 5.0], dtype=np.float32))

    summary_html = PlotData(ds).summary()._render()
    run_html = PlotData(ds).run_summary()._render()
    assert "(1 at search bound)</dd>" in summary_html
    assert "(1 at search bound)" in run_html
    assert "<td>≥ 10</td><td>5.0</td>" in summary_html

    # Larger step (2 mm) marks 2.5 mm as within one step of the 1 mm floor.
    ds.attrs["pwv_grid_max_mm"] = 50.0
    ds.attrs["pwv_grid_step_mm"] = 2.0
    ds["pwv"] = (("group", "antenna"), np.array([[2.5, 15.0]], dtype=np.float32))
    assert "(1 at search bound)</dd>" in PlotData(ds).summary()._render()
    assert "(1 at search bound)" in PlotData(ds).run_summary()._render()
