---
icon: material/rocket-launch
---

# Quickstart

This page walks through a full run: pointing at an input, listing its
tipping scans, fitting, and opening the results. For the precise argument
lists see the [API reference](api.md).

## 1. Inputs: MS or SDM

`tipopac` accepts a path to **either** a CASA Measurement Set **or** an SDM
directory. The format is auto-detected:

- a path containing `table.dat` and a `SYSPOWER/` subdirectory is read as
  an **MS**;
- a path containing `ASDM.xml` is read as an **SDM** (via `sdmpy`, with no
  BDF required).

Both produce the same canonical `xarray.Dataset`, so everything downstream
is identical regardless of input format — including online flags, which come
from `FLAG_CMD` for an MS and `Flag.xml` for an SDM.

## 2. List the tipping scans

Before fitting, see which `DO_SKYDIP` scans an input contains:

```bash
uv run python -m tipopac.summary data/tip_test.ms
```

This prints a table of scan id, UTC start, band, and SPW ids. Add
`-o scans.txt` to write it to a file instead of stdout. Use the scan ids
and bands you see here to drive the `scans=` / `bands=` selection below.

## 3. Run the pipeline (one-shot)

The simplest path is the `tipopac()` function. It runs every stage and,
when `output_dir` is set, writes all artifacts:

```python
from tipopac import tipopac

if __name__ == "__main__":
    result = tipopac(
        "data/tip_test.ms",
        n_workers=8,                # am-grid and Stage-A pool size (None = serial)
        output_dir="run",           # write outputs here; None = compute-only
    )

    ds = result.dataset             # the canonical xarray.Dataset
    print(ds["tau_zenith"], ds["pwv"], ds["tcal_fit"])
```

With `n_workers` set, the Stage-A fit starts worker processes with the
`spawn` method, which re-imports the calling script. In a script, keep the
pipeline calls under `if __name__ == "__main__":`; notebooks need no guard.

### Common arguments

| Argument | Meaning |
| --- | --- |
| `scans` | `DO_SKYDIP` scan numbers to keep. `None` keeps all skydip scans. |
| `bands` | VLA receiver bands (case-insensitive, e.g. `["Ku", "K"]`). `None` keeps the well-conditioned high bands `Ku, K, Ka, Q`. |
| `mode` | The fit mode. Defaults to `"independent_tau"`, the three-stage pipeline described in [Theory](theory.md); see the [API reference](api.md) for the alternative. |
| `flags_online` | Apply online flags (MS `FLAG_CMD` / SDM `Flag.xml`). Default `True`. |
| `flags_file` | Path to a user flag file (`antenna/spw/timerange` per line). |
| `flags_shadow` / `shadow_tolerance` | Flag samples where another dish blocks the antenna (default `True`). The tolerance is in metres, with CASA sign: positive allows overlap. Default `0.0`. |
| `flags_drive` / `drive_settle_s` | Flag the samples before each tip's elevation drive starts, the first `drive_settle_s` seconds of the drive, and any hold after it ends (default `True`, `3.0` s). |
| `atm_profile_source` | `"open-meteo"` (default, one HTTP call) or `"afgl"` (offline). |
| `afgl_climatology` | Which AFGL profile the `"afgl"` source (or an Open-Meteo fallback) uses. Default `"auto"` picks summer/winter from the observation month. |
| `spillover_model` | Model instrumental ground pickup inside the Stage-A fit. Default `True`. |
| `compression_fix` | Correct the power-law compression of the switched difference, per tip, before Tsys is formed. Default `True`. |
| `group_duration_s` | Stage-B time-grouping window in seconds. Default `7200.0`; `None` fits one PWV over all scans. |
| `min_airmass_span` | Minimum airmass leverage a cell needs before Stage C reports a Tcal. Default `0.3`. |
| `n_workers` | Worker pool size for the am grid build (`ThreadPoolExecutor`) and the Stage-A fit (process pool). `None` runs both serially. |
| `output_dir` | Where artifacts are written; `None` for compute-only. |
| `plot_elevation_curves` | Also write one elevation (tipping) curve per fitted `(scan, antenna, spw)`. Default `False`, for speed and size. |
| `caltable_opacity` / `caltable_tcal` | CASA caltables. Default `True`, for MS and SDM input alike. |

## 4. Run the pipeline (staged)

For notebooks or to inspect the dataset between stages, drive
[`TippingAnalysis`](api.md#tipopac.TippingAnalysis) directly. Each stage
mutates the dataset in place:

```python
from tipopac import TippingAnalysis

ta = TippingAnalysis.from_path("data/tip_test.ms", bands=["K", "Ka"])
ta.apply_flags(online=True)
ta.fetch_atm_profile(source="open-meteo")   # the only network stage
ta.build_atm_grids(n_workers=8)              # runs `am` once per scan
ta.fit(n_workers=8)

ds = ta.dataset
ta.write_outputs("run")                      # or ta.plot(...) / ta.weblog(...)
```

The order is fixed: `from_path` → `apply_flags` → `fetch_atm_profile` →
`build_atm_grids` → `fit`. `apply_flags` applies the online, user-file,
shadow and drive flags; each one sets its own bit in `ds["flag"]`.
`build_atm_grids` will call `fetch_atm_profile` with defaults if you
skipped it, and `fit` will build grids if needed —
but calling them explicitly lets you choose the profile source and inspect
intermediate state.

!!! tip "Offline / reproducible runs"
    Pass `source="afgl"` to `fetch_atm_profile` (or
    `atm_profile_source="afgl"` to `tipopac()`) to skip the network
    entirely and use AFGL climatologies. This is what the integration test
    uses for determinism.

## 5. Outputs and the weblog

When `output_dir` is set, every run writes into that directory:

| File | Contents |
| --- | --- |
| `tipopac.nc` | The full canonical `xarray.Dataset` as NetCDF. |
| `model_opacity.tsv` | Stage-B model opacity $\tau(\nu)$ on the uniform 1–51 GHz am grid across all time groups — `group`, `frequency_Hz`, `tau_model`. |
| `measured_opacity.tsv` | Fitted and model $\tau$ at the SPW centre frequencies across all time groups, one row per `(group, scan, spw)` — `group`, `scan`, `spw`, `band`, `frequency_Hz`, `tau_measured`, `tau_err`, `tau_model`. |
| `*.html` plots | Interactive Vega-Altair charts (opacity vs frequency, Tcal, fit-quality and residual heatmaps, atmospheric profile, …). |
| `index.html` | The **weblog** — a self-contained browser for all the plots. |
| `tipopac.opacity` / `tipopac.tcal` | CASA caltables (`caltable_opacity` / `caltable_tcal`). The Tcal table holds per-scan estimates for inspection; average over a window before applying it as a Tcal correction. |

Open the weblog in a browser to explore the results:

```bash
xdg-open run/index.html      # or just open run/index.html
```

It provides a dropdown to switch between plot types, with per-scan,
per-antenna, and per-SPW selectors for the elevation (tipping) curves
when `plot_elevation_curves=True`.

## 6. Inspect results programmatically

The returned `Result` exposes the dataset, the resolved input format, and
the software versions used:

```python
result.input_format          # "ms" or "sdm"
result.mode                  # the fit mode label
result.software_versions     # {"am": ..., "casatools": ..., "tipopac": ...}

ds = result.dataset
ds["tau_zenith"]             # zenith opacity (scan, antenna, spw)
ds["tau_err"]                # its 1-sigma uncertainty
ds["pwv"], ds["pwv_err"]     # precipitable water vapor (group, antenna) [mm]
ds["tcal_fit"]               # fitted Tcal; NaN where not measured
ds["sigma_tcal"]             # its 1-sigma uncertainty (Stage C)
ds["T0"], ds["sigma_T0"]     # Stage-C receiver temperature and its 1-sigma [K]
ds["fit_reason"]             # per-cell QA label (ok, poorly_identified, ...)
```

Reductions over the (NaN-padded, per-scan-local) `time` axis must respect
the `flag` array — go through `tipopac.schema.apply_flags(ds, var)` rather
than indexing `ds[var]` directly.

See [Data model & flagging](data_model.md) for the full list of variables
and flag bits.
