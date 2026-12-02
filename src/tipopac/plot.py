"""Interactive diagnostic plots for tipopac (design.md §9.3).

Each plot is a standalone vega-altair ``LayerChart`` that serialises to
one self-contained ``.html`` with hover tooltips disclosing the
``(scan, antenna, spw, polarization)`` identity of every point. Colour
encodes status (passed/flagged/weighted-mean) on the ``tau`` scatter, and
the feed on the ``T_cal`` / ``c`` scatters, whose quantities are per-feed.

Public surface:
  ``PlotData(ds)`` — wrapper around the canonical xarray.Dataset.
  ``PlotData.elevation_curve(scan, antenna, spw)``
  ``PlotData.tau_vs_frequency(scans=None)``
  ``PlotData.tcal_vs_frequency(scans=None, kind="fit")``
  ``PlotData.c_vs_frequency(scans=None)``
  ``PlotData.t0_vs_frequency(scans=None)``
  ``PlotData.compression_vs_frequency(scans=None)``
  ``PlotData.save_all(out_dir)`` — write every plot ``.html`` file.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from html import escape
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import xarray as xr

from tipopac.anchor import pwv_at_bound, pwv_grid_bounds
from tipopac.compression import applied_beta
from tipopac.physics import ZENITH_MAX_DEG, predicted_tsys
from tipopac.schema import (
    SchemaError,
    antenna_weighted_tau,
    apply_flags,
    flagged,
    inverse_variance_mean,
    select_group,
)
from tipopac.tables import am_tau_1d
from tipopac.timeutils import mjd_s_to_unix_s

__all__ = [
    "AtmosphericProfile",
    "CVsFrequency",
    "CompressionVsFrequency",
    "ElevationCurve",
    "FitQualityHeatmap",
    "MeasuredOpacityTable",
    "ModelOpacityTable",
    "Plot",
    "PlotData",
    "ResidualRmsHeatmap",
    "RunSummary",
    "Summary",
    "T0VsFrequency",
    "TauVsFrequency",
    "TcalVsFrequency",
]

_log = logging.getLogger(__name__)

# Embed all data inline in the HTML; default 5000-row cap is irrelevant
# for standalone diagnostic files that may have tens of thousands of
# tooltipped points.
alt.data_transformers.disable_max_rows()

# Fallback ZA domain [deg] and grid density for ElevationCurve when a cell has
# no valid zenith-angle samples.
_ELEV_CURVE_FALLBACK_Z_DOMAIN: tuple[float, float] = (30.0, 75.0)
_ELEV_CURVE_N_GRID: int = 60

# Lower/upper bounds on the residual-RMS heatmap log colour scale [K].
# A positive floor lets exact-zero and sub-millikelvin cells clamp cleanly to
# the bottom of viridis without collapsing Vega-Lite's log scale; the upper
# bound prevents a few outliers from washing out the range.
_RESIDUAL_RMS_COLOR_MIN_K: float = 1e-3
_RESIDUAL_RMS_COLOR_MAX_K: float = 100.0

_TAU_Y_DOMAIN: tuple[float, float] = (3e-3, 1.0)
_TCAL_Y_DOMAIN_K: tuple[float, float] = (0.0, 12.0)
_C_Y_DOMAIN: tuple[float, float] = (0.0, 2.0)
_T0_Y_DOMAIN_K: tuple[float, float] = (0.0, 150.0)
_BETA_Y_DOMAIN: tuple[float, float] = (-0.1, 0.25)

# Name of the checkbox param gating the mean overlay on the frequency plots.
_SHOW_MEAN_PARAM = "show_mean"

_FEED_FIELD = "antenna_feed"
_FEED_ORDER: tuple[str, ...] = ("L", "R")
_FEED_SHAPES: tuple[str, ...] = ("circle", "triangle")
_FEED_CALCULATE = "datum.antenna + ' ' + datum.polarization"
_FEED_LABEL_EXPR = "split(datum.label, ' ')[1] === 'R' ? 'R' : datum.label"
_FEED_TOOLTIP = alt.Tooltip("polarization:N", title="Feed")
_FEED_LEGEND_ROW_PADDING = 7


def _save_one(build: Callable[[], Plot | _HtmlPage], path: Path) -> None:
    """Write one page, logging and skipping it if building or saving raises.

    A diagnostic that cannot be drawn — an all-NaN metric, a degenerate
    axis — must not cost the reader every page after it in the set.
    """
    try:
        build().save(path)
    except Exception:
        _log.exception("plot failed, skipping: %s", path.name)


def _pwv_bound_note(pwv: np.ndarray, ds: xr.Dataset | None = None) -> str:
    """`` (N at search bound)`` when any antenna's PWV sits at a search bound."""
    if ds is not None:
        lo, hi, step = pwv_grid_bounds(ds)
        at_bound = pwv_at_bound(pwv, pwv_min_mm=lo, pwv_max_mm=hi, pwv_step_mm=step)
    else:
        at_bound = pwv_at_bound(pwv)
    n = int(at_bound.sum())
    return f" ({n} at search bound)" if n else ""


def _scan_title(scans: list[int]) -> str:
    """Title prefix: ``scan 3`` for one scan, ``scans 3, 5, 7`` for many."""
    if len(scans) == 1:
        return f"scan {scans[0]}"
    return f"scans {', '.join(str(s) for s in scans)}"


class Plot:
    """Base class. Subclasses implement :meth:`build`; :meth:`save` is shared."""

    # Colour palette — see module docstring.
    COLOR_GOOD = "gray"
    COLOR_FLAGGED = "orangered"
    COLOR_MEAN = "firebrick"
    COLOR_REF = "gray"
    COLOR_R_POL = "#CC8050"  # orange
    COLOR_L_POL = "#509CCC"  # blue
    COLOR_AM_MODEL = "black"

    WIDTH = 800
    HEIGHT = 600
    WIDTH_WIDE = 1200
    POINT_SIZE = 25
    MEAN_POINT_SIZE = 80
    MEAN_STROKE = 1.2
    LINE_STROKE = 2.0
    OPACITY_POINT = 0.7
    OPACITY_DIMMED = 0.08

    def __init__(self, ds: xr.Dataset) -> None:
        self.ds = ds

    def build(self) -> alt.Chart | alt.LayerChart | alt.FacetChart:
        raise NotImplementedError

    def save(self, path: Path) -> None:
        """Serialise the chart to ``path.html`` (standalone, inline data)."""
        path = Path(path).with_suffix(".html")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.build().save(path)
        _log.info("plot saved: %s", path)

    def _finalize(
        self,
        chart: alt.LayerChart | alt.FacetChart,
        *,
        title: str,
        width: int | None = None,
        interactive: bool = True,
    ) -> alt.LayerChart | alt.FacetChart:
        chart = chart.properties(
            width=width if width is not None else self.WIDTH,
            height=self.HEIGHT,
            title=title,
        )
        return chart.interactive() if interactive else chart


def _validate_scans(ds: xr.Dataset, scans: int | list[int] | None) -> list[int]:
    if scans is None:
        return [int(s) for s in ds["scan"].values]
    return [int(s) for s in np.atleast_1d(scans)]


def _to_df(
    obj: xr.Dataset | xr.DataArray,
    *,
    name: str | None = None,
    dropna: str | list[str] | None = None,
    keep: list[str] | None = None,
) -> pd.DataFrame:
    """Convert an xarray object to a tidy DataFrame for Altair.

    ``keep`` projects the result to those columns, dropping the non-dim
    coords xarray drags along (frequency_GHz, band, scan_time_*, …) that
    would otherwise be repeated on every JSON row in the embedded data.
    """
    if isinstance(obj, xr.DataArray):
        obj = obj.to_dataset(name=name) if name is not None else obj.to_dataset()
    subset = dropna if dropna is not None else name
    if isinstance(subset, str):
        subset = [subset]
    df = obj.to_dataframe().reset_index().dropna(subset=subset)
    if keep is not None:
        df = df[list(keep)]
    return df


def _antenna_degenerate(da: xr.DataArray, rtol: float = 1e-3) -> bool:
    """True when ``da`` carries no antenna-to-antenna variation."""
    spread = da.max(dim="antenna") - da.min(dim="antenna")
    comparable = da.count(dim="antenna") >= 2
    ratio = (spread / abs(da.mean(dim="antenna"))).where(comparable).values
    finite = np.isfinite(ratio)
    return bool(finite.any() and (ratio[finite] < rtol).all())


def _round(df: pd.DataFrame, **digits: int) -> pd.DataFrame:
    """Round selected float columns to trim JSON precision.

    Up-casts float32 to float64 first; rounding a float32 in place keeps
    it float32, and the eventual float64 JSON cast then surfaces the
    original 8-decimal noise (e.g. ``0.05 → 0.05000000074505806``).
    """
    for col, n in digits.items():
        if col in df.columns:
            df[col] = df[col].astype(np.float64).round(n)
    return df


def _collapse(value: xr.DataArray, err: xr.DataArray | None) -> xr.DataArray:
    """Collapse antenna and polarization, 1/σ²-weighted when ``err`` is given."""
    dim = [d for d in ("antenna", "polarization") if d in value.dims]
    if err is None:
        return value.mean(dim=dim)
    mean, _ = inverse_variance_mean(value, err, dim=dim)
    return mean


def _mean_frame(mean_da: xr.DataArray, *, name: str, digits: int) -> pd.DataFrame:
    """Tidy a collapsed mean into the frame :meth:`_mean_layer` plots."""
    keep = [d for d in ("scan", "spw") if d in mean_da.dims]
    df = _to_df(mean_da, name=name, keep=[*keep, "frequency_GHz", name])
    return _round(df, frequency_GHz=3, **{name: digits})


class _QuantityVsFrequency(Plot):
    """Shared scaffolding for multi-scan plots.

    ``HAS_FEEDS`` selects the identity the legend resolves and the sample
    marks encode: the bare antenna, or the ``(antenna, feed)`` pair for the
    quantities that carry a ``polarization`` dim.
    """

    HAS_FEEDS = False

    def __init__(self, ds: xr.Dataset, scans: int | list[int] | None = None) -> None:
        super().__init__(ds)
        self.scans = _validate_scans(ds, scans)
        self.ds_sub = ds.sel(scan=self.scans)
        self.width = self.WIDTH_WIDE if len(self.scans) > 1 else self.WIDTH

    @property
    def freq_domain(self) -> tuple[float, float]:
        f_min = self.ds_sub["frequency_GHz"].min() - 2
        f_max = self.ds_sub["frequency_GHz"].max() + 2
        return float(f_min), float(f_max)

    @property
    def legend_field(self) -> str:
        """Field the legend entries — and so the selection — resolve to."""
        return _FEED_FIELD if self.HAS_FEEDS else "antenna"

    def _controls(self) -> tuple[alt.Parameter, alt.Parameter]:
        """Legend-bound identity selection + a checkbox toggling the mean overlay.

        An empty selection matches everything, so the default view is
        unchanged: click a legend entry to isolate it, shift-click for
        several, click off to go back to all. Where the legend is per-feed,
        an antenna is both of its entries.
        """
        selection = alt.selection_point(fields=[self.legend_field], bind="legend")
        show_mean = alt.param(
            name=_SHOW_MEAN_PARAM,
            bind=alt.binding_checkbox(name="Mean "),
            value=True,
        )
        return selection, show_mean

    def _x_encoding(self, field: str = "frequency_GHz") -> alt.X:
        """Frequency axis, shared so every chart in the set spans the same range."""
        return alt.X(
            f"{field}:Q",
            title="Frequency [GHz]",
            scale=alt.Scale(domain=self.freq_domain, nice=False),
        )

    def _identity_encoding(
        self, selection: alt.Parameter, df: pd.DataFrame | None = None
    ) -> dict[str, Any]:
        """Legend-bearing identity encoding, plus the selection dimming.

        Without feeds the legend is a flat-valued shape scale over ``antenna``
        — a click surface, every entry identical. With feeds, ``shape`` and
        ``color`` share the composite field so vega-lite merges them into one
        two-column legend whose symbols carry both the feed shape and its
        colour.
        """
        encoding: dict[str, Any] = {
            "opacity": alt.condition(
                selection,
                alt.value(self.OPACITY_POINT),
                alt.value(self.OPACITY_DIMMED),
            ),
        }
        if not self.HAS_FEEDS:
            n_ant = int(self.ds_sub.sizes["antenna"])
            encoding["shape"] = alt.Shape(
                "antenna:N",
                scale=alt.Scale(range=["circle"] * n_ant),
                legend=alt.Legend(title="Antenna", symbolLimit=n_ant),
            )
            return encoding

        if df is None:
            raise ValueError("a feed-carrying legend needs the sample frame")
        antennas = sorted({str(a) for a in df["antenna"]})
        domain = [f"{a} {feed}" for a in antennas for feed in _FEED_ORDER]
        legend = alt.Legend(
            title="Antenna",
            direction="horizontal",
            columns=2,
            symbolLimit=len(domain),
            labelExpr=_FEED_LABEL_EXPR,
            rowPadding=_FEED_LEGEND_ROW_PADDING,
            symbolStrokeWidth=0,
        )
        feed_colors = [self.COLOR_L_POL, self.COLOR_R_POL]
        encoding["shape"] = alt.Shape(
            f"{_FEED_FIELD}:N",
            scale=alt.Scale(domain=domain, range=list(_FEED_SHAPES) * len(antennas)),
            legend=legend,
        )
        encoding["color"] = alt.Color(
            f"{_FEED_FIELD}:N",
            scale=alt.Scale(domain=domain, range=feed_colors * len(antennas)),
            legend=legend,
        )
        return encoding

    def _scatter_layer(
        self,
        df: pd.DataFrame,
        *,
        selection: alt.Parameter,
        value_col: str,
        y_title: str,
        y_scale: alt.Scale,
        tooltip: list[Any],
        filled: bool = True,
        legend_df: pd.DataFrame | None = None,
        **encodings: Any,
    ) -> alt.Chart:
        """Per-sample scatter carrying the legend-bound identity encoding.

        *legend_df* sets the legend domain when the scatter shares its legend
        with another; it defaults to *df*.
        """
        return (
            alt.Chart(df)
            .mark_point(filled=filled, size=self.POINT_SIZE)
            .encode(
                x=self._x_encoding(),
                y=alt.Y(f"{value_col}:Q", title=y_title, scale=y_scale),
                tooltip=tooltip,
                **encodings,
                **self._identity_encoding(
                    selection, df if legend_df is None else legend_df
                ),
            )
        )

    def _selectable(self, chart: alt.Chart, selection: alt.Parameter) -> alt.Chart:
        """Bind the identity selection and the scale zoom to the scatter unit.

        Both carry a ``views`` pointer, and adding them to the enclosing
        layer aims it at whichever unit comes first — on the ``c`` chart the
        reference rule, which has neither the legend nor an x encoding.
        """
        return self._with_feed_field(chart).add_params(selection).interactive()

    def _with_feed_field(self, chart: alt.Chart) -> alt.Chart:
        """Derive the composite legend field on a per-feed scatter."""
        if self.HAS_FEEDS:
            chart = chart.transform_calculate(**{_FEED_FIELD: _FEED_CALCULATE})
        return chart

    def _feed_frame(
        self,
        ds: xr.Dataset,
        cols: list[str],
        digits: int,
        *,
        labels: tuple[str, ...] = (),
        extra: tuple[str, ...] = (),
    ) -> tuple[pd.DataFrame, list[Any]]:
        """Per-scan samples of *cols* (the first is plotted) and their tooltip.

        *labels* join the tooltip as nominal fields; *extra* are carried
        untooltipped for the caller to split on.
        """
        df = _to_df(
            ds[[*cols, *labels, *extra]],
            dropna=cols[0],
            keep=[
                "scan",
                "antenna",
                "spw",
                "polarization",
                "frequency_GHz",
                *cols,
                *labels,
                *extra,
            ],
        )
        _round(df, frequency_GHz=3, **dict.fromkeys(cols, digits))
        tooltip = [
            "scan:N",
            "antenna:N",
            "spw:N",
            _FEED_TOOLTIP,
            alt.Tooltip("frequency_GHz:Q", format=".3f"),
            *(alt.Tooltip(f"{c}:Q", format=f".{digits}f") for c in cols),
            *(f"{c}:N" for c in labels),
        ]
        return df, tooltip

    def _feed_chart(
        self,
        df: pd.DataFrame,
        mean_df: pd.DataFrame,
        *,
        value_col: str,
        mean_col: str,
        tooltip: list[Any],
        y_title: str,
        y_scale: alt.Scale,
        value_fmt: str,
        under: tuple[alt.Chart, ...] = (),
        faded_under: tuple[alt.Chart, ...] = (),
        hollow_df: pd.DataFrame | None = None,
    ) -> alt.LayerChart | alt.FacetChart:
        """Per-feed scatter and mean overlay with the legend selector and "Mean" checkbox.

        *faded_under* layers carry no identity, so they fade whenever a legend
        selection is active. *hollow_df* rows draw as open marks under the same
        legend and selection, hidden rather than dimmed when deselected since
        they stack at identical values. The selectable scatter precedes them: vega-lite
        builds a merged legend, click handlers included, from the first layer
        carrying it.
        """
        selection, show_mean = self._controls()
        faded = tuple(
            layer.encode(
                opacity=alt.condition(
                    selection, alt.value(1.0), alt.value(self.OPACITY_DIMMED)
                )
            )
            for layer in faded_under
        )
        scatter = partial(
            self._scatter_layer,
            selection=selection,
            value_col=value_col,
            y_title=y_title,
            y_scale=y_scale,
            tooltip=tooltip,
            legend_df=None if hollow_df is None else pd.concat([df, hollow_df]),
        )
        hollow = (
            ()
            if hollow_df is None
            else (
                self._with_feed_field(
                    scatter(hollow_df, filled=False).encode(
                        opacity=alt.condition(
                            selection, alt.value(self.OPACITY_POINT), alt.value(0.0)
                        )
                    )
                ),
            )
        )
        mean = self._mean_layer(
            mean_df,
            value_col=mean_col,
            y_title=y_title,
            y_scale=y_scale,
            value_fmt=value_fmt,
        )
        return self._finalize(
            alt.layer(
                *under,
                *faded,
                self._selectable(scatter(df), selection),
                *hollow,
                mean,
            ).add_params(show_mean),
            title=_scan_title(self.scans),
            width=self.width,
            interactive=False,
        )

    def _mean_layer(
        self,
        df: pd.DataFrame,
        *,
        value_col: str,
        y_title: str,
        y_scale: alt.Scale,
        value_fmt: str = ".4f",
        x: alt.X | None = None,
    ) -> alt.Chart:
        return (
            alt.Chart(df)
            .mark_point(
                filled=True,
                size=self.MEAN_POINT_SIZE,
                color=self.COLOR_MEAN,
                stroke="black",
                strokeWidth=self.MEAN_STROKE,
            )
            .transform_filter(_SHOW_MEAN_PARAM)
            .encode(
                x=x
                if x is not None
                else alt.X("frequency_GHz:Q", title="Frequency [GHz]"),
                y=alt.Y(f"{value_col}:Q", title=y_title, scale=y_scale),
                tooltip=[
                    "scan:N",
                    "spw:N",
                    alt.Tooltip("frequency_GHz:Q", format=".3f"),
                    alt.Tooltip(f"{value_col}:Q", format=value_fmt),
                ],
            )
        )


class ElevationCurve(Plot):
    """Tsys vs zenith angle for one ``(scan, antenna, spw)`` cell.

    Two layered scatters (R/L polarisation) + two fitted model curves on a
    dense ZA grid. Hover tooltip carries (polarization, ZA, Tsys, UTC).
    """

    def __init__(self, ds: xr.Dataset, scan: int, antenna: str, spw: int) -> None:
        super().__init__(ds)
        self.scan = int(scan)
        self.antenna = str(antenna)
        self.spw = int(spw)

    def build(self) -> alt.LayerChart | alt.FacetChart:
        cell = self.ds.sel(scan=self.scan, antenna=self.antenna, spw=self.spw)

        tsys_masked = apply_flags(cell, "Tsys", joint_over=("polarization",))
        df = _to_df(
            xr.Dataset({"Tsys": tsys_masked, "zenith_angle": cell["zenith_angle"]}),
            dropna=["Tsys", "zenith_angle"],
            keep=["polarization", "zenith_angle", "Tsys", "time_utc"],
        )
        za_vals = df["zenith_angle"].to_numpy(dtype=np.float64)
        df = df[
            np.isfinite(za_vals) & (za_vals >= 0.0) & (za_vals < ZENITH_MAX_DEG)
        ].copy()
        if not df.empty:
            z_min = float(df["zenith_angle"].min())
            z_max = float(df["zenith_angle"].max())
            pad = max(1.0, 0.05 * (z_max - z_min))
            z_lo = max(0.0, z_min - pad)
            z_hi = min(ZENITH_MAX_DEG - 0.1, z_max + pad)
        else:
            z_lo, z_hi = _ELEV_CURVE_FALLBACK_Z_DOMAIN

        _round(df, zenith_angle=2, Tsys=2, time_utc=1)

        tau0 = float(cell["tau_zenith"])
        tau_err_val = float(cell["tau_err"])
        T0_R = float(cell["T0_tip"].sel(polarization="R"))
        T0_L = float(cell["T0_tip"].sel(polarization="L"))
        c_ratio = float(np.exp(cell["rho"]))

        z_vals = np.linspace(z_lo, z_hi, _ELEV_CURVE_N_GRID)
        z_grid = xr.DataArray(
            z_vals, dims=("zenith_angle",), coords={"zenith_angle": z_vals}
        )
        pred = predicted_tsys(cell, z_deg=z_grid).rename("Tsys")
        model_df = (
            pred.to_dataframe()
            .reset_index()[["zenith_angle", "Tsys", "polarization"]]
            .dropna(subset=["Tsys"])
        )
        _round(model_df, zenith_angle=2, Tsys=2)

        pol_scale = alt.Scale(
            domain=["R", "L"], range=[self.COLOR_R_POL, self.COLOR_L_POL]
        )
        x_enc = alt.X(
            "zenith_angle:Q",
            title="Zenith angle [deg]",
            scale=alt.Scale(domain=[z_lo, z_hi], nice=False),
        )
        y_vals = df["Tsys"] if not df.empty else model_df["Tsys"]
        y_vals = y_vals[np.isfinite(y_vals)]
        y_scale = (
            alt.Scale(
                domain=[float(y_vals.min()) / 1.05, float(y_vals.max()) * 1.05],
                nice=False,
            )
            if not y_vals.empty
            else alt.Scale(nice=False)
        )
        y_enc = alt.Y(
            "Tsys:Q",
            title="System Temperature [K]",
            scale=y_scale,
        )

        scatter = (
            alt.Chart(df)
            .mark_point(filled=True, size=self.POINT_SIZE)
            .encode(
                x=x_enc,
                y=y_enc,
                color=alt.Color(
                    "polarization:N", scale=pol_scale, legend=alt.Legend(title=None)
                ),
                tooltip=[
                    "polarization:N",
                    alt.Tooltip("zenith_angle:Q", format=".2f"),
                    alt.Tooltip("Tsys:Q", format=".2f"),
                    alt.Tooltip("time_utc:Q", format=".1f"),
                ],
            )
        )
        model = (
            alt.Chart(model_df)
            .mark_line(strokeWidth=self.LINE_STROKE, opacity=0.75)
            .encode(
                x=x_enc,
                y=y_enc,
                color=alt.Color("polarization:N", scale=pol_scale, legend=None),
            )
        )

        title = (
            f"{self.antenna}  spw {self.spw}  scan {self.scan} | "
            f"τ = {tau0:.3f} ± {tau_err_val:.3f} | "
            f"T_0,R = {T0_R:.1f} K  T_0,L = {T0_L:.1f} K  c_L/c_R = {c_ratio:.3f}"
        )
        return self._finalize(scatter + model, title=title)


class TauVsFrequency(_QuantityVsFrequency):
    """Zenith opacity vs spw centre frequency.

    Per-sample scatter (gray=passed, orangered=failed-fit) + antenna-weighted
    mean per spw (firebrick) + optional AM model line (black). Log y-axis.
    Hover discloses (scan, antenna, spw, frequency, τ, σ, fit_success).
    Click the antenna legend to isolate antennas; the mean stays over all of
    them and hides with the "Mean" checkbox.

    Modes that solve one τ per (scan, spw) leave every antenna coincident,
    so there the scatter and its legend are dropped and the mean stands alone.
    """

    def build(self) -> alt.LayerChart | alt.FacetChart:
        ds_sub = self.ds_sub
        y_title = "Zenith optical depth [nepers]"
        per_antenna = not _antenna_degenerate(ds_sub["tau_zenith"])

        mean_da, _ = antenna_weighted_tau(ds_sub)
        mean_df = _mean_frame(mean_da, name="mean_tau", digits=4)
        mean_df = mean_df[mean_df["mean_tau"] > 0.0]

        x_enc = self._x_encoding()
        y_scale = alt.Scale(type="log", domain=list(_TAU_Y_DOMAIN), nice=False)

        selection, show_mean = self._controls()
        layers: list[alt.Chart] = []
        if per_antenna:
            df = _to_df(
                ds_sub[["tau_zenith", "tau_err", "fit_success"]],
                dropna="tau_zenith",
                keep=[
                    "scan",
                    "antenna",
                    "spw",
                    "frequency_GHz",
                    "tau_zenith",
                    "tau_err",
                    "fit_success",
                ],
            )
            _round(df, frequency_GHz=3, tau_zenith=4, tau_err=4)
            # Log y-axis rejects zero/negative values (e.g. clamped tau_zenith == 0).
            df = df[df["tau_zenith"] > 0.0]
            status_scale = alt.Scale(
                domain=[True, False], range=[self.COLOR_GOOD, self.COLOR_FLAGGED]
            )
            samples = self._scatter_layer(
                df,
                selection=selection,
                value_col="tau_zenith",
                y_title=y_title,
                y_scale=y_scale,
                tooltip=[
                    "scan:N",
                    "antenna:N",
                    "spw:N",
                    alt.Tooltip("frequency_GHz:Q", format=".3f"),
                    alt.Tooltip("tau_zenith:Q", format=".4f"),
                    alt.Tooltip("tau_err:Q", format=".4f"),
                    "fit_success:N",
                ],
                color=alt.Color("fit_success:N", scale=status_scale, legend=None),
            )
            layers.append(self._selectable(samples, selection))

        # Axis scales ride on the mean: it is the first layer, and so the one
        # Altair binds the zoom to, whenever the scatter above is dropped.
        layers.append(
            self._mean_layer(
                mean_df,
                value_col="mean_tau",
                y_title=y_title,
                x=x_enc,
                y_scale=y_scale,
            )
        )
        if "am_freq_grid" in ds_sub.data_vars and "am_tau" in ds_sub.data_vars:
            am_df = pd.DataFrame(
                {
                    "frequency_GHz": ds_sub["am_freq_grid"].values / 1e9,
                    "am_tau": am_tau_1d(ds_sub),
                }
            )
            _round(am_df, frequency_GHz=3, am_tau=4)
            am_df = am_df[am_df["am_tau"] > 0.0]
            am_line = (
                alt.Chart(am_df, title="am model")
                .mark_line(color=self.COLOR_AM_MODEL, strokeWidth=self.LINE_STROKE)
                .encode(
                    x=x_enc,
                    y=alt.Y("am_tau:Q", title=y_title, scale=y_scale),
                    tooltip=[
                        alt.Tooltip("frequency_GHz:Q", format=".3f"),
                        alt.Tooltip("am_tau:Q", format=".4f"),
                    ],
                )
            )
            layers.append(am_line)

        return self._finalize(
            alt.layer(*layers).add_params(show_mean),
            title=_scan_title(self.scans),
            width=self.width,
            interactive=not per_antenna,
        )


class TcalVsFrequency(_QuantityVsFrequency):
    """Fitted Tcal vs frequency, with per-feed/antenna scatter + summary mean.

    Feeds are drawn apart — circles for L, triangles for R, coloured to
    match — behind a two-column per-(antenna, feed) legend selector and the
    "Mean" checkbox.
    """

    HAS_FEEDS = True

    def __init__(
        self,
        ds: xr.Dataset,
        scans: int | list[int] | None = None,
        kind: str = "fit",
    ) -> None:
        super().__init__(ds, scans)
        self.kind = str(kind)

    def build(self) -> alt.LayerChart | alt.FacetChart:
        ds_sub = self.ds_sub
        y_title = f"Calibration device temperature ({self.kind}) [K]"

        col = f"tcal_{self.kind}"
        if self.kind == "ref":
            # tcal_ref has no scan dim; pulling it alongside tcal_fit into a
            # joint Dataset broadcasts it N_scan-fold (~7× empirically) and
            # bloats the embedded data. Plot it from the bare DataArray.
            df = _to_df(
                ds_sub["tcal_ref"],
                name="tcal_ref",
                keep=[
                    "antenna",
                    "spw",
                    "polarization",
                    "frequency_GHz",
                    "tcal_ref",
                ],
            )
            _round(df, frequency_GHz=3, tcal_ref=3)
            tooltip = [
                "antenna:N",
                "spw:N",
                _FEED_TOOLTIP,
                alt.Tooltip("frequency_GHz:Q", format=".3f"),
                alt.Tooltip("tcal_ref:Q", format=".3f"),
            ]
        else:
            df, tooltip = self._feed_frame(ds_sub, ["tcal_fit", "tcal_ref"], digits=3)
        sigma = ds_sub.get("sigma_tcal") if self.kind == "fit" else None
        mean_df = _mean_frame(_collapse(ds_sub[col], sigma), name="mean_tcal", digits=3)

        return self._feed_chart(
            df,
            mean_df,
            value_col=col,
            mean_col="mean_tcal",
            tooltip=tooltip,
            y_title=y_title,
            y_scale=alt.Scale(domain=list(_TCAL_Y_DOMAIN_K), nice=False),
            value_fmt=".3f",
        )


class CVsFrequency(_QuantityVsFrequency):
    """Tcal correction multiplier c = tcal_fit / tcal_ref vs frequency.

    Dashed reference line at c=1 + per-(antenna, spw, feed) scatter, circles
    for L and triangles for R + polarisation/antenna-averaged firebrick
    scatter. Carries the two-column per-(antenna, feed) legend selector and
    the "Mean" checkbox.
    """

    HAS_FEEDS = True

    def build(self) -> alt.LayerChart | alt.FacetChart:
        ds_sub = self.ds_sub
        y_title = "Cal. device scaling (c = T_cal,fit / T_cal,ref)"

        c_da = ds_sub["tcal_fit"] / ds_sub["tcal_ref"]
        df, tooltip = self._feed_frame(
            ds_sub.assign(c_ratio=c_da), ["c_ratio"], digits=4
        )

        sigma = ds_sub.get("sigma_tcal")
        if sigma is not None:
            sigma = sigma / ds_sub["tcal_ref"]
        mean_df = _mean_frame(_collapse(c_da, sigma), name="mean_c", digits=4)

        y_scale = alt.Scale(domain=list(_C_Y_DOMAIN), nice=False)
        ref = (
            alt.Chart(pd.DataFrame({"c": [1.0]}))
            .mark_rule(color=self.COLOR_REF, strokeDash=[4, 2], strokeWidth=0.8)
            .encode(y=alt.Y("c:Q", title=y_title, scale=y_scale))
        )
        return self._feed_chart(
            df,
            mean_df,
            value_col="c_ratio",
            mean_col="mean_c",
            tooltip=tooltip,
            y_title=y_title,
            y_scale=y_scale,
            value_fmt=".4f",
            under=(ref,),
        )


class AtmosphericProfile(Plot):
    """Vertical T and H₂O mixing-ratio profiles vs pressure.

    Pressure on a log y-axis (850 → 10 hPa, high pressure at the bottom).
    Temperature on a linear x-axis (bottom edge, firebrick) and H₂O
    volume mixing ratio on an independent log x-axis (top edge,
    dodgerblue). ``scan=None`` plots the across-scan mean; an int picks
    a single scan.
    """

    def __init__(
        self,
        ds: xr.Dataset,
        scan: int | None = None,
        temperature_unit: str = "C",
    ) -> None:
        super().__init__(ds)
        if temperature_unit not in ("C", "K"):
            raise ValueError(
                f"temperature_unit must be 'C' or 'K', got {temperature_unit!r}"
            )
        self.scan = None if scan is None else int(scan)
        self.temperature_unit = temperature_unit

    def build(self) -> alt.LayerChart | alt.FacetChart:
        if self.scan is None:
            pressure_hPa = self.ds["atm_pressure"].mean(dim="scan").values / 100.0
            temp_K = self.ds["atm_temperature"].mean(dim="scan").values
            vmr = self.ds["atm_h2o_vmr"].mean(dim="scan").values
        else:
            pressure_hPa = self.ds["atm_pressure"].sel(scan=self.scan).values / 100.0
            temp_K = self.ds["atm_temperature"].sel(scan=self.scan).values
            vmr = self.ds["atm_h2o_vmr"].sel(scan=self.scan).values
        keep = np.isfinite(pressure_hPa)
        pressure_hPa = pressure_hPa[keep]
        temp_K = temp_K[keep]
        vmr = vmr[keep]

        temp_C = temp_K - 273.15
        temp_col = "temperature_C" if self.temperature_unit == "C" else "temperature_K"
        temp_values = temp_C if self.temperature_unit == "C" else temp_K
        temp_title = (
            "Temperature [°C]" if self.temperature_unit == "C" else "Temperature [K]"
        )

        # Floor VMR for the log axis — open-meteo + amwrap never emit zeros
        # in practice, but ``mark_line`` with a log scale silently drops any
        # non-positive sample, which would leave a misleading gap.
        df = pd.DataFrame(
            {
                "pressure_hPa": pressure_hPa,
                temp_col: temp_values,
                "h2o_vmr": np.clip(vmr, 1e-12, None),
            }
        )

        y_enc = alt.Y(
            "pressure_hPa:Q",
            title="Pressure [hPa]",
            scale=alt.Scale(type="log", domain=[1, 875], reverse=True, nice=False),
        )
        # Vega-Lite sorts ``mark_line`` points by the x channel by default,
        # which would draw the temperature and VMR lines in value order
        # rather than profile order. Force the trace to follow pressure.
        line_order = alt.Order("pressure_hPa:Q")
        # Pan/zoom selections: the two x scales are independent so each
        # layer carries its own x-scale binding; y is shared at the layer
        # composition. A single drag fires all three selections, so the
        # user pans both lines together on whichever axis they grab.
        t_pan = alt.selection_interval(bind="scales", encodings=["x"], name="t_pan")
        q_pan = alt.selection_interval(bind="scales", encodings=["x"], name="q_pan")
        y_pan = alt.selection_interval(bind="scales", encodings=["y"], name="y_pan")
        t_line = (
            alt.Chart(df)
            .mark_line(color=self.COLOR_R_POL, strokeWidth=self.LINE_STROKE)
            .encode(
                x=alt.X(
                    f"{temp_col}:Q",
                    title=temp_title,
                    scale=alt.Scale(domain=[-80, 40], nice=False),
                    axis=alt.Axis(
                        orient="bottom",
                        titleColor=self.COLOR_R_POL,
                        labelColor=self.COLOR_R_POL,
                    ),
                ),
                y=y_enc,
                order=line_order,
                tooltip=[
                    alt.Tooltip("pressure_hPa:Q", format=".1f"),
                    alt.Tooltip(f"{temp_col}:Q", format=".2f"),
                ],
            )
            .add_params(t_pan)
        )
        q_line = (
            alt.Chart(df)
            .mark_line(color=self.COLOR_L_POL, strokeWidth=self.LINE_STROKE)
            .encode(
                x=alt.X(
                    "h2o_vmr:Q",
                    title="H₂O volume mixing ratio",
                    scale=alt.Scale(type="log", domain=[2e-6, 0.01], nice=False),
                    axis=alt.Axis(
                        orient="top",
                        titleColor=self.COLOR_L_POL,
                        labelColor=self.COLOR_L_POL,
                    ),
                ),
                y=y_enc,
                order=line_order,
                tooltip=[
                    alt.Tooltip("pressure_hPa:Q", format=".1f"),
                    alt.Tooltip("h2o_vmr:Q", format=".2e"),
                ],
            )
            .add_params(q_pan)
        )

        if self.scan is None:
            n_scan = int(self.ds.sizes["scan"])
            title = f"mean profile across {n_scan} scan{'s' if n_scan != 1 else ''}"
        else:
            title = f"scan {self.scan}"
        source = self.ds.attrs.get("atm_profile_source")
        if source:
            title = f"{title} — {source}"

        chart = (
            alt.layer(t_line, q_line).resolve_scale(x="independent").add_params(y_pan)
        )
        return self._finalize(chart, title=title, interactive=False)


class _Heatmap(Plot):
    """Per-(antenna, spw) ``mark_rect`` heatmap, faceted by scan when many.

    Shared scaffolding for the categorical fit-quality and continuous
    residual-RMS heatmaps. Subclasses provide a metric DataArray, a
    column name, a colour encoding, and a tooltip entry; the base handles
    flag-fraction computation, dropping unobserved cells, facet layout,
    and ``resolve_scale(x="independent")`` so each scan sizes to its own
    observed spws (VLA scans observe disjoint spw blocks).
    """

    CELL_HEIGHT = 16
    CELL_WIDTH = 22

    def __init__(self, ds: xr.Dataset, scans: int | list[int] | None = None) -> None:
        super().__init__(ds)
        self.scans = _validate_scans(ds, scans)
        self.ds_sub = ds.sel(scan=self.scans)

    # Hooks ----------------------------------------------------------------
    def _metric_name(self) -> str:
        raise NotImplementedError

    def _metric_array(self) -> xr.DataArray:
        raise NotImplementedError

    def _color_encoding(self, metric: xr.DataArray) -> alt.Color:
        raise NotImplementedError

    def _metric_tooltip(self) -> alt.Tooltip:
        raise NotImplementedError

    def _extra_tooltip(self) -> list[alt.Tooltip]:
        """Subclass hook for extra tooltip entries beyond the shared four."""
        return []

    def _extra_data_arrays(self) -> dict[str, xr.DataArray]:
        """Subclass hook for extra columns to merge into the DataFrame.

        Use this to surface columns referenced by ``_extra_tooltip`` (the
        flag-fraction and metric columns are always present).
        """
        return {}

    # ----------------------------------------------------------------------
    def _flag_fraction(self) -> xr.DataArray:
        # Both readers NaN-init switched_diff and only write observed cells,
        # so ``~isnan(switched_diff)`` masks out NaN time-pad AND missing-spw
        # cells in one shot. Cells with zero real samples drop out below.
        has_data = ~self.ds_sub["switched_diff"].isnull()
        denom = has_data.sum(dim=("polarization", "time"))
        n_flagged = (flagged(self.ds_sub["flag"]) & has_data).sum(
            dim=("polarization", "time")
        )
        return (n_flagged / denom.where(denom > 0)).astype(np.float32)

    def build(self) -> alt.Chart | alt.FacetChart:
        metric_name = self._metric_name()
        metric = self._metric_array()
        extras = self._extra_data_arrays()
        plot_ds = xr.Dataset(
            {
                "flag_fraction": self._flag_fraction(),
                metric_name: metric,
                **extras,
            }
        )
        df = plot_ds.to_dataframe().reset_index()
        df = df[df["flag_fraction"].notna() & df[metric_name].notna()]
        # Drop non-dim coords (frequency_GHz, band, scan_time_*, …) xarray
        # carries through from ds_sub — they bloat the embedded JSON.
        base_cols = ["antenna", "spw", "scan", "flag_fraction", metric_name]
        extra_cols = list(extras)
        df = df[base_cols + extra_cols]
        _round(df, flag_fraction=3)

        tooltip: list = [
            "antenna:N",
            "spw:N",
            "scan:N",
            alt.Tooltip("flag_fraction:Q", format=".1%", title="Flagged fraction"),
            self._metric_tooltip(),
            *self._extra_tooltip(),
        ]

        chart_h = max(120, self.ds_sub.sizes["antenna"] * self.CELL_HEIGHT)
        # Width is sized from the busiest facet's spw count, not the global
        # spw axis. Without independent x scales the data would otherwise
        # crowd into a thin scan-specific strip and the rest go off-screen.
        max_spws_per_facet = int(df.groupby("scan")["spw"].nunique().max())
        facet_w = max(120, max_spws_per_facet * self.CELL_WIDTH)

        base = (
            alt.Chart(df)
            .mark_rect(stroke="white", strokeWidth=0.5)
            .encode(
                x=alt.X("spw:O", title="Spectral window"),
                y=alt.Y("antenna:N", title="Antenna"),
                color=self._color_encoding(metric),
                tooltip=tooltip,
            )
            .properties(width=facet_w, height=chart_h)
        )

        title = _scan_title(self.scans)
        if len(self.scans) == 1:
            return base.properties(title=title)
        return (
            base.facet(column=alt.Column("scan:N", title="Scan"))
            .resolve_scale(x="independent")
            .properties(title=title)
        )


class FitQualityHeatmap(_Heatmap):
    """Per-(antenna, spw) fit-quality heatmap, faceted by scan when many.

    Cell colour encodes ``fit_reason``; tooltip carries antenna, spw,
    scan, the fraction of flagged time/polarisation samples within the
    tipping scan (NaN time-pad excluded from the denominator), and the
    fit quality label.
    """

    # Categorical palette ordered best → worst so the legend ranks
    # failures intuitively. "ok" is a low-contrast grey so failures pop.
    _REASON_DOMAIN: tuple[str, ...] = (
        "ok",
        "poorly_identified",
        "high_chi2",
        "fit_failed",
        "too_few_samples",
    )
    _REASON_RANGE: tuple[str, ...] = (
        "lightgray",
        "khaki",
        "orange",
        "orangered",
        "firebrick",
    )

    def _metric_name(self) -> str:
        return "fit_reason"

    def _metric_array(self) -> xr.DataArray:
        return self.ds_sub["fit_reason"]

    def _color_encoding(self, metric: xr.DataArray) -> alt.Color:
        return alt.Color(
            "fit_reason:N",
            scale=alt.Scale(
                domain=list(self._REASON_DOMAIN), range=list(self._REASON_RANGE)
            ),
            legend=alt.Legend(title="Fit quality"),
        )

    def _metric_tooltip(self) -> alt.Tooltip:
        return alt.Tooltip("fit_reason:N", title="Fit quality")


class ResidualRmsHeatmap(_Heatmap):
    """Per-(antenna, spw) Tsys-fit residual RMS in Kelvin, faceted by scan.

    The predicted Tsys curve is reconstructed from the persisted fit
    parameters (``T0_tip``, ``rho`` or ``tcal_fit/tcal_ref``, ``tau_zenith``,
    ``Twmt``)
    via :func:`tipopac.physics.predicted_tsys`. RMS is taken over
    ``(polarization, time)`` of the un-normalised Kelvin residual after
    masking ``flag``. Failed-fit cells have NaN parameters and drop out;
    use :class:`FitQualityHeatmap` to see *which* category they fell
    into.
    """

    def _metric_name(self) -> str:
        return "residual_rms_K"

    def _metric_array(self) -> xr.DataArray:
        tsys = apply_flags(self.ds_sub, "Tsys")
        pred = predicted_tsys(self.ds_sub).astype(tsys.dtype)
        resid = (tsys - pred).astype(np.float64)
        return (resid**2).mean(dim=("polarization", "time")) ** 0.5

    def _color_encoding(self, metric: xr.DataArray) -> alt.Color:
        vals = metric.values[np.isfinite(metric.values)]
        pos = vals[vals > 0.0]
        if pos.size > 0 and not (vals <= 0.0).any():
            vmin = min(
                max(float(pos.min()), _RESIDUAL_RMS_COLOR_MIN_K),
                _RESIDUAL_RMS_COLOR_MAX_K / 10.0,
            )
        else:
            vmin = _RESIDUAL_RMS_COLOR_MIN_K
        max_val = float(pos.max()) if pos.size > 0 else 0.0
        raw_max = min(max_val, _RESIDUAL_RMS_COLOR_MAX_K)
        vmax = raw_max if raw_max > vmin else vmin * 10.0
        return alt.Color(
            "residual_rms_K:Q",
            scale=alt.Scale(
                type="log",
                scheme="viridis",
                domainMin=vmin,
                domainMax=vmax,
                clamp=True,
            ),
            legend=alt.Legend(title="Residual RMS [K]"),
        )

    def _metric_tooltip(self) -> alt.Tooltip:
        return alt.Tooltip("residual_rms_K:Q", format=".2f", title="Residual RMS [K]")

    def _extra_tooltip(self) -> list[alt.Tooltip]:
        return [alt.Tooltip("fit_reason:N", title="Fit quality")]

    def _extra_data_arrays(self) -> dict[str, xr.DataArray]:
        return {"fit_reason": self.ds_sub["fit_reason"]}


_PAGE_CSS = """\
  body {
    margin: 0; padding: 1.2em 1.6em;
    font-family: -apple-system, system-ui, sans-serif;
    color: #222;
  }
  h2 {
    font-size: 1.1em; margin: 1.4em 0 0.5em;
    border-bottom: 1px solid #ccc; padding-bottom: 0.2em;
  }
  h2:first-of-type { margin-top: 0; }
  dl.meta {
    display: grid; grid-template-columns: max-content 1fr;
    column-gap: 1.2em; row-gap: 0.25em; margin: 0;
  }
  dl.meta dt { font-weight: 600; color: #555; }
  dl.meta dd { margin: 0; word-break: break-all; }
  table.stats { border-collapse: collapse; width: auto; }
  table.stats th, table.stats td {
    padding: 0.3em 0.8em; border-bottom: 1px solid #eee;
    text-align: right; white-space: nowrap;
  }
  table.stats thead th {
    border-bottom: 2px solid #999; text-align: center;
  }
  table.stats thead th:first-child { border-bottom: 2px solid #999; }
  table.stats tbody th {
    font-weight: 600; color: #555; text-align: left;
  }
  div.scroll { max-height: calc(100vh - 8em); overflow: auto; }
  div.scroll thead th { position: sticky; top: 0; background: #fff; }
  p.note { color: #666; font-size: 0.85em; max-width: 42em; }
  div.warn {
    color: #8a5300; background: #fff4e0; border-left: 4px solid #e69500;
    padding: 0.5em 0.8em; margin: 1em 0; max-width: 48em;
  }
  div.warn ul { margin: 0.3em 0 0; padding-left: 1.4em; }
"""


def _document(title: str, body: str) -> str:
    """Wrap ``body`` in a self-contained HTML page with the shared inline CSS."""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
{_PAGE_CSS}</style>
</head>
<body>
{body}
</body>
</html>
"""


class _HtmlPage:
    """Static HTML page — written straight to disk, not an altair chart."""

    _MISSING = "—"

    def __init__(self, ds: xr.Dataset) -> None:
        self.ds = ds

    def save(self, path: Path) -> None:
        """Write the page to ``path`` (``.html`` suffix forced)."""
        path = Path(path).with_suffix(".html")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self._render(), encoding="utf-8")
        _log.info("plot saved: %s", path)

    def _render(self) -> str:
        raise NotImplementedError

    def _fmt(self, value: float, spec: str) -> str:
        if not np.isfinite(value):
            return self._MISSING
        return format(float(value), spec)


class Summary(_HtmlPage):
    """Textual run summary: input + run metadata and a per-scan stats table.

    Robust to missing optional vars: any feeder that's absent or all-NaN
    renders as ``—``. Surfaced as the weblog's landing view.
    """

    # ------------------------------------------------------------------
    def _attr(self, key: str) -> str:
        value = self.ds.attrs.get(key)
        if isinstance(value, (list, tuple, np.ndarray)):
            return ", ".join(str(v) for v in value) if len(value) else self._MISSING
        if value is None or value == "":
            return self._MISSING
        return str(value)

    def _format_mjd(self, mjd_s: float) -> str:
        if not np.isfinite(mjd_s):
            return self._MISSING
        dt = datetime.fromtimestamp(mjd_s_to_unix_s(float(mjd_s)), tz=timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M:%S UTC")

    def _fitted_pwv(self) -> str:
        """Median PWV ± median σ over antennas, ``—`` when Stage B didn't run."""
        if "pwv" not in self.ds.data_vars:
            return self._MISSING
        pwv = float(self.ds["pwv"].median(skipna=True))
        if not np.isfinite(pwv):
            return self._MISSING
        err = (
            float(self.ds["pwv_err"].median(skipna=True))
            if "pwv_err" in self.ds.data_vars
            else np.nan
        )
        note = _pwv_bound_note(self.ds["pwv"].values, self.ds)
        if not np.isfinite(err):
            return f"{pwv:.2f} mm{note}"
        return f"{pwv:.2f} ± {err:.2f} mm{note}"

    def _render(self) -> str:
        meta_rows = (
            ("Input", self._attr("source_path")),
            ("Source format", self._attr("source_format")),
            ("Observatory", self._attr("observatory")),
            ("Mode", self._attr("mode")),
            ("Atmospheric profile", self._attr("atm_profile_source")),
            ("Selected bands", self._attr("selected_bands")),
            ("Time group", self._group_row_label()),
            ("Fitted PWV (median ± typical σ)", self._fitted_pwv()),
            ("τ scatter vs model (K/Ka/Q)", self._tau_scatter()),
        )
        meta_html = "\n".join(
            f"  <dt>{escape(label)}</dt><dd>{escape(value)}</dd>"
            for label, value in meta_rows
        )

        scans, stat_rows = self._scan_stats()
        scan_headers = "".join(f"<th>{scan}</th>" for scan in scans)
        body_rows = "\n".join(
            "    <tr><th>{label}</th>{cells}</tr>".format(
                label=escape(label),
                cells="".join(f"<td>{escape(v)}</td>" for v in values),
            )
            for label, values in stat_rows
        )

        return _document(
            "tipopac summary",
            f"""<h2>Run</h2>
<dl class="meta">
{meta_html}
</dl>
{self._cloud_warning()}<h2>Per-scan statistics</h2>
<table class="stats">
  <thead>
    <tr><th>Scan</th>{scan_headers}</tr>
  </thead>
  <tbody>
{body_rows}
  </tbody>
</table>""",
        )

    def _tau_scatter(self) -> str:
        """Group τ-residual RMS and mean, or why it is missing."""
        if "tau_resid_rms" not in self.ds.data_vars:
            return self._MISSING
        n = int(np.isfinite(self.ds["tau_resid_frac"].values).sum())
        rms = float(self.ds["tau_resid_rms"].values[0])
        if not np.isfinite(rms):
            return f"insufficient scans ({n})"
        mean = float(self.ds["tau_resid_mean"].values[0])
        return f"RMS {rms:.1%}, mean {mean:+.1%} ({n} scans)"

    def _cloud_warning(self) -> str:
        """Warning banner when the group is flagged as cloud-suspect."""
        if "cloud_suspect" not in self.ds.data_vars:
            return ""
        if not bool(self.ds["cloud_suspect"].values[0]):
            return ""
        from tipopac.clouds import (
            KAQ_PWV_EXCESS_MAX_MM,
            KAQ_PWV_MAX_MM,
            TAU_RESID_RMS_MAX,
        )

        reasons = []
        rms = float(self.ds["tau_resid_rms"].values[0])
        if rms > TAU_RESID_RMS_MAX:
            reasons.append(
                f"Scan-to-scan τ scatter {rms:.1%} exceeds {TAU_RESID_RMS_MAX:.0%}"
            )
        wet = self.ds["scan"].values[self.ds["pwv_kaq"].values > KAQ_PWV_MAX_MM]
        if wet.size:
            reasons.append(
                f"Ka/Q-implied PWV above {KAQ_PWV_MAX_MM:.0f} mm on scan(s) "
                + ", ".join(str(int(s)) for s in wet)
            )
        if "pwv_kaq_excess" in self.ds.data_vars:
            over = self.ds["scan"].values[
                self.ds["pwv_kaq_excess"].values > KAQ_PWV_EXCESS_MAX_MM
            ]
            if over.size:
                reasons.append(
                    f"Ka/Q-implied PWV exceeds HRRR by more than "
                    f"{KAQ_PWV_EXCESS_MAX_MM:.0f} mm on scan(s) "
                    + ", ".join(str(int(s)) for s in over)
                )
        items = "".join(f"<li>{escape(r)}</li>" for r in reasons)
        return (
            '<div class="warn"><strong>Possible cloud contamination</strong>'
            f"<ul>{items}</ul></div>\n"
        )

    # ------------------------------------------------------------------
    def _group_row_label(self) -> str:
        """``Group k`` when the slice carries one group, else ``—``."""
        if "group" not in self.ds.dims or self.ds.sizes["group"] != 1:
            return self._MISSING
        return f"Group {int(self.ds.coords['group'].values[0])}"

    def _scan_stats(self) -> tuple[list[str], list[tuple[str, list[str]]]]:
        ds = self.ds
        scans = [str(int(s)) for s in ds["scan"].values]

        # Observed-cell masks (heatmap pattern, plot.py:640).
        has_data = ~ds["switched_diff"].isnull()
        per_scan_spw = has_data.any(dim=("antenna", "polarization", "time"))
        per_scan_ant_spw = has_data.any(dim=("polarization", "time"))

        # Row 1: UTC start.
        utc_starts = [self._format_mjd(t) for t in ds["scan_time_start"].values]

        # Row 2: bands observed (unique, in spw order).
        band = ds["band"].values.astype(str)
        bands_per_scan: list[str] = []
        for s in range(ds.sizes["scan"]):
            observed = per_scan_spw.isel(scan=s).values
            seen = [b for b in pd.unique(band[observed]) if b]
            bands_per_scan.append(", ".join(seen) if seen else self._MISSING)

        # Row 3: center frequency [GHz], mean over observed spws.
        freq_ghz = ds["frequency"].astype(np.float64) / 1e9
        center_freq = freq_ghz.where(per_scan_spw).mean(dim="spw")
        center_freq_strs = [self._fmt(v, ".2f") for v in center_freq.values]

        # Row 4: weighted mean tau across (antenna, spw).
        if "tau_zenith" in ds.data_vars and "tau_err" in ds.data_vars:
            tau_mean, tau_err_mean = antenna_weighted_tau(ds)
            mean_tau, _ = inverse_variance_mean(tau_mean, tau_err_mean, dim="spw")
            mean_tau_strs = [self._fmt(v, ".4f") for v in mean_tau.values]
        else:
            mean_tau_strs = [self._MISSING] * len(scans)

        # Row 5: flag fraction over observed (ant, spw, pol, time) cells.
        reduce_dims = ("antenna", "spw", "polarization", "time")
        denom = has_data.sum(dim=reduce_dims)
        n_flagged = (flagged(ds["flag"]) & has_data).sum(dim=reduce_dims)
        frac = (n_flagged / denom.where(denom > 0)).values
        flag_frac_strs = [self._fmt(v, ".1%") for v in frac]

        # Row 6: PWV of the un-scaled atmospheric profile.
        if "pwv_model" in ds.data_vars:
            pwv_model_strs = [self._fmt(v, ".2f") for v in ds["pwv_model"].values]
        else:
            pwv_model_strs = [self._MISSING] * len(scans)

        # Row 7: fit success fraction over observed (ant, spw) cells.
        if "fit_success" in ds.data_vars:
            denom_as = per_scan_ant_spw.sum(dim=("antenna", "spw"))
            succ = (ds["fit_success"] & per_scan_ant_spw).sum(dim=("antenna", "spw"))
            succ_frac = (succ / denom_as.where(denom_as > 0)).values
            succ_strs = [self._fmt(v, ".1%") for v in succ_frac]
        else:
            succ_strs = [self._MISSING] * len(scans)

        source = str(ds.attrs.get("atm_profile_source", ""))
        pwv_label = "HRRR PWV [mm]" if source.startswith("open") else "Profile PWV [mm]"

        rows: list[tuple[str, list[str]]] = [
            ("UTC start", utc_starts),
            ("Bands", bands_per_scan),
            ("Center freq [GHz]", center_freq_strs),
            ("Mean τ", mean_tau_strs),
            (pwv_label, pwv_model_strs),
            ("Flag fraction", flag_frac_strs),
            ("Fit success", succ_strs),
            *self._cloud_rows(len(scans)),
        ]
        return scans, rows

    def _cloud_rows(self, n_scan: int) -> list[tuple[str, list[str]]]:
        """Per-scan GFS cloud cover, τ excess, and Ka/Q-implied PWV rows."""
        ds = self.ds
        missing = [self._MISSING] * n_scan
        if "cloud_cover" in ds.data_vars:
            cover = [
                " / ".join(self._fmt(100.0 * v, ".0f") for v in row)
                for row in ds["cloud_cover"]
                .sel(cloud_layer=["low", "mid", "high"])
                .values
            ]
        else:
            cover = missing
        resid = (
            [self._fmt(v, "+.1%") for v in ds["tau_resid_frac"].values]
            if "tau_resid_frac" in ds.data_vars
            else missing
        )
        _, pwv_max, _ = pwv_grid_bounds(ds)

        pwv = (
            [
                f"≥ {pwv_max:g}" if v >= pwv_max - 0.01 else self._fmt(v, ".1f")
                for v in ds["pwv_kaq"].values
            ]
            if "pwv_kaq" in ds.data_vars
            else missing
        )
        excess = (
            [self._fmt(v, "+.1f") for v in ds["pwv_kaq_excess"].values]
            if "pwv_kaq_excess" in ds.data_vars
            else missing
        )
        return [
            ("Cloud coverage (L/M/H) [%]", cover),
            ("τ excess vs model", resid),
            ("Ka/Q-implied PWV [mm]", pwv),
            ("Ka/Q PWV − HRRR [mm]", excess),
        ]


class RunSummary(Summary):
    """Run-global landing page: whole-run metadata plus the time-group index.

    Everything else in the weblog is per group; this is the one page that
    describes the run as a whole and says which scans landed where.
    """

    def _render(self) -> str:
        meta_rows = (
            ("Input", self._attr("source_path")),
            ("Source format", self._attr("source_format")),
            ("Observatory", self._attr("observatory")),
            ("Mode", self._attr("mode")),
            ("Atmospheric profile", self._attr("atm_profile_source")),
            ("Selected bands", self._attr("selected_bands")),
            ("Selected scans", self._attr("selected_scans")),
            ("Group duration [s]", self._attr("group_duration_s")),
        )
        meta_html = "\n".join(
            f"  <dt>{escape(label)}</dt><dd>{escape(value)}</dd>"
            for label, value in meta_rows
        )

        headers, rows = self._group_table()
        header_html = "".join(f"<th>{escape(h)}</th>" for h in headers)
        body_rows = "\n".join(
            "    <tr>{cells}</tr>".format(
                cells="".join(f"<td>{escape(v)}</td>" for v in row)
            )
            for row in rows
        )

        return _document(
            "tipopac run summary",
            f"""<h2>Run</h2>
<dl class="meta">
{meta_html}
</dl>
<h2>Time groups</h2>
<table class="stats">
  <thead>
    <tr>{header_html}</tr>
  </thead>
  <tbody>
{body_rows}
  </tbody>
</table>""",
        )

    # ------------------------------------------------------------------
    def _group_table(self) -> tuple[list[str], list[list[str]]]:
        headers = [
            "Group",
            "Scans",
            "UTC start",
            "UTC end",
            "Fitted PWV [mm] (median ± typical σ)",
            "τ scatter RMS",
            "Cloud",
        ]
        if "scan_group" not in self.ds.coords:
            return headers, []

        scan_group = self.ds.coords["scan_group"].values
        scans = self.ds.coords["scan"].values
        t_start = self.ds.coords.get("group_time_start")
        t_end = self.ds.coords.get("group_time_end")

        rows: list[list[str]] = []
        for k in range(int(self.ds.sizes["group"])):
            members = ", ".join(str(int(s)) for s in scans[scan_group == k])
            rows.append(
                [
                    str(k),
                    members or self._MISSING,
                    self._format_mjd(float(t_start.values[k]))
                    if t_start is not None
                    else self._MISSING,
                    self._format_mjd(float(t_end.values[k]))
                    if t_end is not None
                    else self._MISSING,
                    self._group_pwv(k),
                    self._fmt(float(self.ds["tau_resid_rms"].values[k]), ".1%")
                    if "tau_resid_rms" in self.ds.data_vars
                    else self._MISSING,
                    "suspect"
                    if "cloud_suspect" in self.ds.data_vars
                    and bool(self.ds["cloud_suspect"].values[k])
                    else self._MISSING,
                ]
            )
        return headers, rows

    def _group_pwv(self, group: int) -> str:
        if "pwv" not in self.ds.data_vars:
            return self._MISSING
        pwv = float(self.ds["pwv"].isel(group=group).median(skipna=True))
        if not np.isfinite(pwv):
            return self._MISSING
        err = (
            float(self.ds["pwv_err"].isel(group=group).median(skipna=True))
            if "pwv_err" in self.ds.data_vars
            else np.nan
        )
        note = _pwv_bound_note(self.ds["pwv"].isel(group=group).values, self.ds)
        text = f"{pwv:.2f}" if not np.isfinite(err) else f"{pwv:.2f} ± {err:.2f}"
        return text + note


class _OpacityTablePage(_HtmlPage):
    """Frequency-major HTML rendering of a :mod:`tipopac.tables` table.

    Every row of the matching TSV is rendered — the two must not diverge —
    so the table scrolls inside the page with a sticky header.
    """

    _TITLE: str = ""
    _HEADING: str = ""
    _COLUMNS: tuple[tuple[str, str], ...] = ()  # (header, format spec)
    _EMPTY: str = ""

    def _rows(self) -> list[tuple[Any, ...]]:
        raise NotImplementedError

    def _cell(self, value: Any, spec: str) -> str:
        return escape(self._fmt(value, spec) if spec else str(value))

    def _render(self) -> str:
        rows = self._rows()
        if not rows:
            return _document(self._TITLE, f'<p class="note">{self._EMPTY}</p>')

        header = "".join(f"<th>{escape(h)}</th>" for h, _ in self._COLUMNS)
        body = "\n".join(
            "    <tr>{cells}</tr>".format(
                cells="".join(
                    f"<td>{self._cell(v, spec)}</td>"
                    for v, (_, spec) in zip(row, self._COLUMNS, strict=True)
                )
            )
            for row in rows
        )
        return _document(
            self._TITLE,
            f"""<h2>{self._HEADING}</h2>
<div class="scroll">
<table class="stats">
  <thead>
    <tr>{header}</tr>
  </thead>
  <tbody>
{body}
  </tbody>
</table>
</div>""",
        )


class ModelOpacityTable(_OpacityTablePage):
    """Model τ(ν) on the uniform am grid — the ``model_opacity.tsv`` rows."""

    _TITLE = "tipopac model opacity"
    _HEADING = "Model opacity vs frequency"
    _COLUMNS = (("Frequency [GHz]", ".3f"), ("τ model [nepers]", ".5f"))
    _EMPTY = "No am model curve on this dataset."

    def _rows(self) -> list[tuple[Any, ...]]:
        from tipopac.tables import model_opacity_table

        _, rows = model_opacity_table(self.ds)
        return [(nu / 1e9, tau) for nu, tau in rows]


class MeasuredOpacityTable(_OpacityTablePage):
    """Fitted and model τ at the spw centres — the ``measured_opacity.tsv`` rows."""

    _TITLE = "tipopac measured opacity"
    _HEADING = "Measured and model opacity at the spw centre frequencies"
    _COLUMNS = (
        ("Scan", ""),
        ("spw", ""),
        ("Band", ""),
        ("Frequency [GHz]", ".3f"),
        ("τ measured [nepers]", ".4f"),
        ("τ error [nepers]", ".4f"),
        ("τ model [nepers]", ".4f"),
    )
    _EMPTY = "No fitted opacities on this dataset."

    def _rows(self) -> list[tuple[Any, ...]]:
        from tipopac.tables import measured_opacity_table

        _, rows = measured_opacity_table(self.ds)
        return [(*row[:3], row[3] / 1e9, *row[4:]) for row in rows]


class T0VsFrequency(_QuantityVsFrequency):
    """Stage-C receiver temperature T0 = A/B vs frequency.

    Per-(antenna, spw, feed) scatter, circles for L and triangles for R, and a
    1/σ²-weighted firebrick mean from ``sigma_T0``. Carries the two-column
    per-(antenna, feed) legend selector and the "Mean" checkbox.
    """

    HAS_FEEDS = True

    def build(self) -> alt.LayerChart | alt.FacetChart:
        ds_sub = self.ds_sub
        sigma = ds_sub.get("sigma_T0")
        cols = ["T0"] if sigma is None else ["T0", "sigma_T0"]
        df, tooltip = self._feed_frame(ds_sub, cols, digits=2)
        mean_df = _mean_frame(_collapse(ds_sub["T0"], sigma), name="mean_T0", digits=2)
        return self._feed_chart(
            df,
            mean_df,
            value_col="T0",
            mean_col="mean_T0",
            tooltip=tooltip,
            y_title="Receiver temperature T0 (Stage C) [K]",
            y_scale=alt.Scale(domain=list(_T0_Y_DOMAIN_K), nice=False),
            value_fmt=".2f",
        )


class CompressionVsFrequency(_QuantityVsFrequency):
    """Applied PDIF compression index β vs frequency.

    Per-tip fits draw filled and prior fallbacks open, both per (antenna,
    feed), over dashed per-feed segments at the band-class prior across each
    spw's band. Cells with
    no β applied are dropped, and the firebrick mean is over the fits alone.
    """

    HAS_FEEDS = True

    def build(self) -> alt.LayerChart | alt.FacetChart:
        ds_sub = self.ds_sub
        y_title = "PDIF compression index β"
        y_scale = alt.Scale(domain=list(_BETA_Y_DOMAIN), nice=False)

        beta = applied_beta(ds_sub)
        df, tooltip = self._feed_frame(
            ds_sub.assign(beta=beta["beta"], fitted=beta["fitted"]),
            ["beta", "compression_sref"],
            digits=4,
            labels=("compression_reason",),
            extra=("fitted",),
        )
        fitted = df.pop("fitted").astype(bool)
        mean_df = _mean_frame(
            _collapse(beta["beta"].where(beta["fitted"]), None),
            name="mean_beta",
            digits=4,
        )
        return self._feed_chart(
            df[fitted],
            mean_df,
            value_col="beta",
            mean_col="mean_beta",
            tooltip=tooltip,
            y_title=y_title,
            y_scale=y_scale,
            value_fmt=".4f",
            faded_under=self._prior_layers(beta["prior"], y_title, y_scale),
            hollow_df=df[~fitted],
        )

    def _prior_layers(
        self, prior: xr.DataArray, y_title: str, y_scale: alt.Scale
    ) -> tuple[alt.Chart, ...]:
        """Dashed per-feed rules at the prior, each spanning its spw's band."""
        half = self.ds_sub["bandwidth"] / 2e9
        prior = prior.assign_coords(
            f_lo=self.ds_sub["frequency_GHz"] - half,
            f_hi=self.ds_sub["frequency_GHz"] + half,
        )
        df = _to_df(
            prior,
            name="prior",
            keep=["band_class", "polarization", "f_lo", "f_hi", "prior"],
        )
        _round(df, f_lo=3, f_hi=3, prior=4)
        return tuple(
            alt.Chart(df[df["polarization"] == feed])
            .mark_rule(color=color, strokeDash=[4, 2], strokeWidth=self.LINE_STROKE)
            .encode(
                x=self._x_encoding("f_lo"),
                x2="f_hi:Q",
                y=alt.Y("prior:Q", title=y_title, scale=y_scale),
                tooltip=[
                    alt.Tooltip("band_class:N", title="Band class"),
                    _FEED_TOOLTIP,
                    alt.Tooltip("prior:Q", title="Prior β", format=".4f"),
                ],
            )
            for feed, color in zip(_FEED_ORDER, (self.COLOR_L_POL, self.COLOR_R_POL))
        )


class PlotData:
    """Wrap the canonical tipopac dataset and dispatch the four plot types.

    Convenience methods (``elevation_curve`` etc.) return ``alt.LayerChart``
    objects so callers can inspect or render them; :meth:`save_all` writes
    every applicable plot to ``out_dir`` as ``.html``.
    """

    def __init__(self, ds: xr.Dataset) -> None:
        self.ds = ds.assign_coords(frequency_GHz=ds.frequency / 1e9)

    def elevation_curve(self, scan: int, antenna: str, spw: int) -> ElevationCurve:
        return ElevationCurve(self.ds, scan, antenna, spw)

    def tau_vs_frequency(self, scans: int | list[int] | None = None) -> TauVsFrequency:
        return TauVsFrequency(self.ds, scans)

    def tcal_vs_frequency(
        self, scans: int | list[int] | None = None, kind: str = "fit"
    ) -> TcalVsFrequency:
        return TcalVsFrequency(self.ds, scans, kind)

    def c_vs_frequency(self, scans: int | list[int] | None = None) -> CVsFrequency:
        return CVsFrequency(self.ds, scans)

    def t0_vs_frequency(self, scans: int | list[int] | None = None) -> T0VsFrequency:
        return T0VsFrequency(self.ds, scans)

    def compression_vs_frequency(
        self, scans: int | list[int] | None = None
    ) -> CompressionVsFrequency:
        return CompressionVsFrequency(self.ds, scans)

    def atmospheric_profile(
        self, scan: int | None = None, temperature_unit: str = "C"
    ) -> AtmosphericProfile:
        return AtmosphericProfile(self.ds, scan, temperature_unit)

    def fit_quality_heatmap(
        self, scans: int | list[int] | None = None
    ) -> FitQualityHeatmap:
        return FitQualityHeatmap(self.ds, scans)

    def residual_rms_heatmap(
        self, scans: int | list[int] | None = None
    ) -> ResidualRmsHeatmap:
        return ResidualRmsHeatmap(self.ds, scans)

    def summary(self) -> Summary:
        return Summary(self.ds)

    def run_summary(self) -> RunSummary:
        return RunSummary(self.ds)

    def model_opacity_table(self) -> ModelOpacityTable:
        return ModelOpacityTable(self.ds)

    def measured_opacity_table(self) -> MeasuredOpacityTable:
        return MeasuredOpacityTable(self.ds)

    def save_all(
        self, out_dir: str | Path = Path("."), plot_elev: bool = False
    ) -> None:
        """Write ``run_summary.html`` plus one full plot set per time group.

        Group ``k``'s plots land in ``out_dir/group_{k}/``. Each set is built
        from a :func:`tipopac.schema.select_group` slice, so every chart class
        sees an ordinary single-group dataset and needs no group awareness.
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        _save_one(self.run_summary, out / "run_summary")

        if "scan_group" not in self.ds.coords:
            raise SchemaError(
                "save_all requires the 'scan_group' coord; run fit() first"
            )
        for k in range(int(self.ds.sizes["group"])):
            PlotData(select_group(self.ds, k))._save_group(
                out / f"group_{k}", plot_elev
            )

    def _save_group(self, out_dir: Path, plot_elev: bool) -> None:
        """Write one group's plot set — the pre-grouping ``save_all`` body.

        - ``tippingcurve_spw_{spw}_{ant}_scan_{scan}`` per successful cell,
          only with *plot_elev*.
        - ``tau_vs_frequency`` over the group's scans.
        - ``tcal_ref_vs_frequency`` over the group's scans.
        - ``tcal_fit_vs_frequency`` and ``c_vs_frequency`` additionally when a
          Tcal scale was fitted — Stage C (``sigma_tcal`` present) or the
          legacy ``independent_tau_solve`` joint fit.
        - ``t0_vs_frequency`` when Stage C ran (``sigma_T0`` present).
        - ``compression_vs_frequency`` when the compression fix ran
          (``compression_beta`` present).
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        _save_one(self.summary, out / "summary")

        # Table pages — the HTML twins of model_opacity.tsv / measured_opacity.tsv.
        if "am_freq_grid" in self.ds.data_vars:
            _save_one(self.model_opacity_table, out / "model_opacity_table")
        if "tau_zenith" in self.ds.data_vars:
            _save_one(self.measured_opacity_table, out / "measured_opacity_table")

        success = self.ds["fit_success"]
        if not bool(success.any()):
            _log.warning("%s: no successful fits; no plots will be written", out.name)

        # Per-cell elevation curves.
        if plot_elev:
            cells = success.stack(cell=("scan", "antenna", "spw"))
            for scan_raw, ant_raw, spw_raw in cells.cell.values[cells.values]:
                scan_id, ant, spw_id = int(scan_raw), str(ant_raw), int(spw_raw)
                stem = f"tippingcurve_spw_{spw_id}_{ant}_scan_{scan_id}"
                _save_one(
                    partial(self.elevation_curve, scan_id, ant, spw_id), out / stem
                )

        # Parameter versus frequency plots.
        _save_one(self.tau_vs_frequency, out / "tau_vs_frequency")
        _save_one(
            partial(self.tcal_vs_frequency, kind="ref"), out / "tcal_ref_vs_frequency"
        )

        # Fit-quality heatmap over every scan.
        if "fit_reason" in self.ds.data_vars:
            _save_one(self.fit_quality_heatmap, out / "fit_quality_heatmap")

        # Residual-RMS heatmap. Requires the fitted parameter vars that
        # ``predicted_tsys`` reconstructs the model from.
        residual_rms_deps = (
            "T0_tip",
            "rho",
            "tau_zenith",
            "Twmt",
            "tcal_fit",
            "tcal_ref",
            "Tsys",
        )
        if all(v in self.ds.data_vars for v in residual_rms_deps):
            _save_one(self.residual_rms_heatmap, out / "residual_rms_heatmap")

        # Atmospheric profile (mean across scans); skip when the optional
        # atm vars are not on the dataset.
        if "atm_pressure" in self.ds.data_vars:
            _save_one(self.atmospheric_profile, out / "atmospheric_profile")

        # Fitted Tcal and "c" plots are only meaningful when a per-cell tcal
        # was solved — Stage C, or the legacy joint fit.
        if (
            "sigma_tcal" in self.ds.data_vars
            or self.ds.attrs["mode"] != "independent_tau"
        ):
            _save_one(
                partial(self.tcal_vs_frequency, kind="fit"),
                out / "tcal_fit_vs_frequency",
            )
            _save_one(self.c_vs_frequency, out / "c_vs_frequency")

        if "sigma_T0" in self.ds.data_vars:
            _save_one(self.t0_vs_frequency, out / "t0_vs_frequency")

        if "compression_beta" in self.ds.data_vars:
            _save_one(self.compression_vs_frequency, out / "compression_vs_frequency")
