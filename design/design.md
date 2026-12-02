# `tipopac` — Design Specification

A clean, importable Python rewrite of the CASA `tipopac` task. Estimates
VLA zenith opacity and noise-diode temperatures from `DO_SKYDIP`
tipping-scan data, without requiring a CASA runtime.

> **Scope of this document.** Requirements / contract for the current
> implementation. This file supersedes the earlier design notes. When
> implementation drifts from this spec, this file is updated in the same
> commit (see AGENTS.md).

---

## 1. Overview & goals

### Preserved from `tipopac_v2.6`

- The physical model, plus the attenuated CMB v2.6 omitted:
  `Tsys = T0 + Tcmb·exp(−τ₀/cos z) + Twmt'·(1 − exp(−τ₀/cos z))`, with
  `Twmt'` the Nyquist-corrected weighted-mean atmospheric temperature.
- VLA-specific assumptions: dual circular (R/L) polarization,
  two-row CALDEVICE (noise-tube + solar-filter), AZELGEO encoder
  elevation, MS/SDM scan-intent `*DO_SKYDIP*`.
- Application of online and user-file flagging before fit acceptance.

### Changed vs `tipopac_v2.6`

- Plain Python package; no `buildmytasks` / CASA-task wrapper.
  `casatools` is an ordinary library import for table I/O and the
  caltable writers.
- In-memory representation is one canonical `xarray.Dataset` produced
  by either an MS or SDM reader.
- Atmospheric modelling moves from `casatools.atmosphere` to Scott
  Paine's `am`, accessed via the local `amwrap` Python wrapper.
- Vertical profiles come from open-meteo's `historical-forecast-api`
  pressure-level grid (gfs_hrrr model), topped with an amwrap AFGL
  climatology above 100 hPa; offline fallback is the AFGL climatology
  alone.
- Fit architecture is **Stage A + Stage B (+ Stage C)**: per-spw
  zenith-opacity fit from the observed data (one τ per tip, with a
  per-pol L/R scale under a geometric-mean gauge), then a post-hoc
  per-antenna PWV anchor against the resulting `τ_z(ν)` samples via a
  precomputed `PwvGrid`, then — under `independent_tau` — a
  closed-form Tcal scale pinned to that anchor (§6.1). am is run
  **once per analysis** (during grid build), never inside the
  per-sample fit loop.
- Shadowed samples are flagged geometrically from the encoder pointing
  (§8); v2.6 applied no shadow flags to switched power. Samples before
  the elevation drive, and its first 3 s, are flagged too (§8).
- Modern Python: `pyproject.toml` with `uv`, type hints, `ty` for
  type-checking, `ruff` for lint/format, `pytest` for tests.

---

## 2. Public API

Two surfaces over the same internal stages.

```python
# --- functional one-shot ---
from tipopac import tipopac, Result

result: Result = tipopac(
    path,                                            # MS or SDM (auto-detected)
    *,
    scans=None,                                      # iterable[int] of DO_SKYDIP scan numbers; None = all
    bands=None,                                      # iterable[str] of VLA bands; None = ("Ku","K","Ka","Q")
    mode="independent_tau",                          # | "independent_tau_solve" (legacy)
    flags_online=True,
    flags_file=None,
    flags_shadow=True,                               # geometric antenna shadowing (§8)
    shadow_tolerance=0.0,                            # m, CASA sign: > 0 allows overlap
    flags_drive=True,                                # pre-drive, settle and trailing-hold samples (§8)
    drive_settle_s=3.0,                              # s after drive onset
    atm_profile_source="open-meteo",                 # | "afgl"
    afgl_climatology="auto",                         # | "midlatitude_summer" | ...
    group_duration_s=7200.0,                         # Stage-B time grouping; None = one group
    min_airmass_span=0.3,                            # Stage-C leverage floor; below it c is NaN
    spillover_model=True,                            # in-fit η(ν) ground-pickup term (§6)
    compression_fix=True,                            # per-tip PDIF compression fix (§5.2a)
    n_workers=None,                                  # pool size for the am grid and Stage A; None = serial
    output_dir=Path("."),                            # dir for all outputs; None = compute-only
    plot_elevation_curves=False,                     # opt-in per-cell elevation curves (§9.3)
    caltable_opacity=True,                           # CASA TOpac table → output_dir/tipopac.opacity
    caltable_tcal=True,                              # CALDEVICE-style table → output_dir/tipopac.tcal
)

# --- class-based for staged / notebook use ---
from tipopac import TippingAnalysis

ta = TippingAnalysis.from_path("data/tip_test.ms", scans=None, bands=None)
ta.apply_flags(online=True, file=None, shadow=True, shadow_tolerance=0.0,
               drive=True, drive_settle_s=3.0)
ta.fetch_atm_profile(source="open-meteo")
ta.build_atm_grids()
ta.fit(mode="independent_tau")
ta.write_outputs("out/")
result = ta.result
```

By default the readers keep only the high-frequency VLA bands (`Ku, K,
Ka, Q`) where tipping-curve fits are well-conditioned. Pass
`bands=["L", "S", ...]` to opt into low bands explicitly. Scan
filtering further narrows the DO_SKYDIP set — e.g. on a 24-hour
observation with a tipping scan every six hours, `scans=[12]` fits
only that block. Filtering is applied at read time; excluded scans
and SPWs are never loaded.

`Result` is a frozen dataclass:

```python
@dataclass(frozen=True)
class Result:
    dataset: xr.Dataset                   # the canonical schema (§4)
    mode: str                             # the public mode used
    input_path: Path
    input_format: Literal["ms", "sdm"]
    software_versions: dict[str, str]     # tipopac, casatools, sdmpy, amwrap, am
```

The freeze applies to the dataclass field bindings, not the underlying
`xr.Dataset`. Callers that need an unchanging snapshot take
`result.dataset.copy(deep=True)`.

### 2.1 Modes

Two public modes; both run **Stage A → Stage B**. They differ in the
Stage-A fit routing and in whether Stage C runs.

| Mode                      | Stage-A unit           | Stage-A free parameters                                 | Stage C |
| ------------------------- | ---------------------- | ------------------------------------------------------- | ------- |
| `independent_tau`         | `(scan, antenna, spw)` | `T0_R, T0_L, ρ, τ_z`                                    | yes     |
| `independent_tau_solve`   | `(scan, spw)`          | per-antenna `(T0_R, c_R, T0_L, c_L)` + one shared `τ_z` | no      |

`independent_tau` is the default: it fits τ with a per-pol scale
`c_R = e^{−ρ/2}`, `c_L = e^{+ρ/2}` (so `c_R·c_L = 1`), which leaves the
absolute scale to Stage C, and then estimates it against the Stage-B
anchor in Stage C (§6.1).

`independent_tau_solve` is **legacy**, retained for reproducing earlier
runs. Its free per-curve gain buys no fit quality — the tipping curve
cannot separate a change in τ from a gain over the sampled airmass — while
biasing `tau_zenith` high against an independent atmospheric prediction
and adding cell-to-cell scatter to it. Since `tau_zenith` is the primary
science product, that trade is not worth a `c` the data cannot identify.

### 2.2 Staging contract

Each `TippingAnalysis` method mutates `self._ds` in place:

- `from_path(path, scans=None, bands=None)` — auto-detect reader,
  apply scan and band selection at read time, build dataset, validate
  against §4 schema. Defaults: every DO_SKYDIP scan, only high-
  frequency receivers (`Ku, K, Ka, Q`).
- `apply_flags(online, file, shadow, shadow_tolerance, drive,
  drive_settle_s)` — populate `ds["flag"]` (§8). Idempotent: restores
  `ds["flag"]` to the reader baseline and clears stale
  `shadow_tolerance_m` / `drive_settle_s` attrs before calling the
  additive low-level `flags.apply`.
- `fetch_atm_profile(source, afgl_climatology)` — attach atmospheric
  profile to `ds` (§7.1). Idempotent.
- `build_atm_grids(pwv_step_mm, freq_step_Hz, n_workers)` — precompute
  per-scan `PwvGrid` and stash on `self._grids` (§7.2). Auto-calls
  `fetch_atm_profile` if needed.
- `fit(mode, n_workers, group_duration_s, min_airmass_span,
  spillover_model, compression_fix)` — Stage A + Stage B, plus Stage C under
  `independent_tau`. Auto-calls `build_atm_grids` if needed, passing its
  own `n_workers`. After this `result` is available.
- `plot(out_dir)` — interactive plot `.html` files via
  `plot.PlotData(ds).save_all`.
- `weblog(plot_dir)` — self-contained GUI `index.html` over the
  `group_{k}/` plot directories via `weblog.build_weblog`. Group is the
  outermost selector; the plot-type, scan, antenna, and spw menus are
  all scoped to it.
- `write_caltables(opacity, tcal)` — CASA-format outputs at the given
  paths; `None` skips one.
- `write_outputs(output_dir, caltable_opacity, caltable_tcal)` —
  bundle: NetCDF (`tipopac.nc`), the two τ(ν) TSVs
  (`model_opacity.tsv`, `measured_opacity.tsv` — §9), plots, weblog,
  and the caltables all into one directory.

---

## 3. Reader abstraction

A single Protocol; two concrete implementations; one dispatcher.

```python
class TippingReader(Protocol):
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
```

`tipopac.api` walks the registered readers; the first whose
`supports(path)` returns True is constructed and `read()`. Heuristics:

- **MSReader.supports**: directory containing `table.dat` and a
  `SYSPOWER/` subtable.
- **SDMReader.supports**: directory containing `ASDM.xml`.

Both readers apply scan and band selection at read time so excluded
scans and SPWs are never loaded. Scan filtering narrows the
DO_SKYDIP set returned by `scansforintent` (MS) or `Scan.scanIntent`
(SDM); band filtering reads the receiver-set band label from the
SPW NAME (`SPECTRAL_WINDOW.NAME` in the MS, `SpectralWindow.xml`
`<name>` in the SDM) — both carry the same `EVLA_<BAND>#…` string —
and drops SPWs whose band is not in the user's allowlist. The SDM's
`Receiver.xml` `<frequencyBand>` carries the same information and is
the equivalent SDM-only source. A scan whose SPWs are all dropped by
the band filter is removed from the dataset — or raises if it was
explicitly requested, matching `validate_scan_selection`'s raise-on-miss
behaviour. The selection helpers
(`band_for_spw_name`, `normalize_bands`, `validate_scan_selection`,
`select_spws_by_band`) live in `tipopac.bands` and are shared between
both readers — the MS↔SDM parity contract extends to selection
behaviour.

The per-scan `time` axis is the unique SYSPOWER timestamps across all
antennas and SPWs in the scan window (the correlator shares one dump
clock, so any antenna with data yields the same axis). A scan with no
SYSPOWER samples is dropped with a warning — or raises if it was
explicitly requested — via the shared `_drop_empty_scans` helper.

Each sample takes the nearest POINTING row of its antenna. A sample more
than twice the antenna's median POINTING interval from any row gets NaN
pointing and the `no_data` flag, with a WARNING per antenna.
`build_canonical_dataset` ends with `pointing.despike_encoder`, so both
readers emit the same pointing. The VLA encoder has isolated single-bit
errors (jumps of 360°/256 … 360°/8). Per (scan, antenna), a
`zenith_angle` or unwrapped `azimuth` sample more than 1° from the
5-sample running median of the detrended series is replaced by linear
interpolation in `time_utc`. The two samples at each end are tested
against, and repaired by, a linear extrapolation from the nearest good
inner samples. The count goes to `attrs["n_encoder_glitches"]`.

Two divergences the parity contract tolerates, because the formats offer
no equivalent path: the MS takes each scan's SPW set from
`msmd.spwsforscan`, while the SDM derives it from the SPWs present in a
SysPower time mask over the scan window; and SDM weather reads only the
`Station_0` rows, the WX monitor, where the MS WEATHER subtable is
already single-station.

The scan windows differ too: the SDM (`Scan.xml`) keeps 1–4 samples at
each scan start and end that the MS (`msmd.timesforscan`) drops. The
leading ones all fall inside the `drive` flag (§8). The trailing ones are
mostly still in the drive and are fit.

### SDM ↔ MS column mapping

Both readers must produce datasets that pass `schema.validate(ds)` —
identical dims, coords, dtypes. The mapping below is the parity
contract.

| MS subtable / column                                      | SDM table                  | SDM access pattern                                                  |
| --------------------------------------------------------- | -------------------------- | ------------------------------------------------------------------- |
| `ANTENNA.NAME`                                            | `Antenna.xml`              | `sdm['Antenna'][i].name`                                            |
| `ANTENNA.POSITION`                                        | `Station.xml`              | `station.position`, ITRF metres, via each antenna's `stationId`      |
| `SPECTRAL_WINDOW.CHAN_FREQ/TOTAL_BANDWIDTH/NAME`          | `SpectralWindow.xml`       | `sdm['SpectralWindow'][spw_id]`; centre = mean `CHAN_FREQ` = `chanFreqStart + chanFreqStep·(numChan−1)/2`; `NAME`/`<name>` carries the band label |
| `ANTENNA.DISH_DIAMETER`                                   | `Antenna.xml`              | `dishDiameter`, metres                                              |
| `POINTING.TIME/ENCODER`                                   | `Pointing.xml`             | `_fastbin.unpack_pointing`, sdmpy fallback; encoder AZELGEO az and el |
| `SYSPOWER.TIME/SWITCHED_DIFF/SWITCHED_SUM`                | `SysPower.xml`             | `_fastbin.unpack_syspower`, sdmpy fallback                          |
| `SYSPOWER.INTERVAL` (when present)                        | `SysPower.xml`             | first of `interval`/`duration`/`integrationTime` present, ns         |
| `CALDEVICE.NOISE_CAL/ANTENNA_ID/SPECTRAL_WINDOW_ID`       | `CalDevice.xml`            | iterate rows; row key `(antennaId, feedId, spectralWindowId)`; load 0 = noise tube; R = col 3, L = col 3+ncols |
| `ANTENNA.STATION` (caltable only)                         | `Station.xml`              | `station.name` via each antenna's `stationId`                        |
| `ANTENNA.OFFSET` (caltable only)                          | `Antenna.xml`              | `offset` (`'1 3 X Y Z'`)                                             |
| `OBSERVATION.TELESCOPE_NAME` (caltable only)              | `ExecBlock.xml`            | `telescopeName`; falls back to `attrs["observatory"]`                |
| `WEATHER.TIME/TEMPERATURE/REL_HUMIDITY/PRESSURE`          | `Weather.xml`              | iterate rows; `Station_0` only; optional fields absent in a row become NaN |
| `WEATHER.{TEMPERATURE,PRESSURE,REL_HUMIDITY}_FLAG` (when present) | —                  | MS-only; flagged values become NaN (NaNs excluded before interpolation) |
| scan intent `*DO_SKYDIP*`                                 | `Scan.xml`                 | `sdm['Scan'][i].scanIntent`                                         |
| `FLAG_CMD` (online flags)                                 | `Flag.xml`                 | iterate rows; `reason`, `startTime`/`endTime` ns, `antennaId` array  |

The two binary-heavy tables go through `readers/_fastbin.py`, a direct
walker over the `.bin` payloads; sdmpy is the fallback when the layout
does not parse.

---

## 4. Canonical `xarray.Dataset` schema

The single in-memory representation. Optional vars are tolerated when
absent but must conform when present.

```text
Dimensions
  scan           (n_scans,)         int        DO_SKYDIP scan numbers
  antenna        (n_antennas,)      str        e.g. "ea05"
  spw            (n_spw,)           int        spectral-window id
  polarization   (2,)               str        "R", "L"
  time           (n_time,)          int        per-scan local sample index
                                               (0..max_n_samples−1); ragged
                                               across scans, padding masked by
                                               the flag array
  xyz            (3,)               -          ITRF axis label for antenna_position
  atm_level      (n_levels,)        -          pressure-level axis from §7.1
  frequency_dense (n_freq,)         -          dense am output grid axis
  cloud_layer    (4,)               str        "total", "low", "mid", "high"
  group          (n_groups,)        int        Stage-B time group (§6); post-fit only

Coords
  frequency(spw)                   Hz             spw centre (mean channel frequency)
  bandwidth(spw)                   Hz             spw total bandwidth
  band(spw)                        str (U4)       VLA receiver band label ("Ku","K","Ka","Q","X","C","S","L","P","4")
  antenna_position(antenna, xyz)   m              ITRF X, Y, Z
  dish_diameter(antenna)           m              ANTENNA.DISH_DIAMETER / Antenna dishDiameter
  scan_time_start(scan)            s              UTC MJD-seconds
  scan_time_end(scan)              s              UTC MJD-seconds
  group(group)                     int32          Stage-B time group index (post-fit)
  scan_group(scan)                 int32          each scan's group (post-fit)
  group_time_start(group)          s              UTC MJD-seconds (post-fit)
  group_time_end(group)            s              UTC MJD-seconds (post-fit)
  time_utc(scan, time)             float64        non-dim 2D coord; per-sample
                                                  UTC MJD-seconds, NaN at the pad

Data variables — inputs (filled by readers)
  switched_diff (scan, antenna, spw, polarization, time)   float32
  switched_sum  (scan, antenna, spw, polarization, time)   float32
  zenith_angle  (scan, antenna, time)                      float32   deg
  azimuth       (scan, antenna, time)                      float32   deg raw AZELGEO encoder; the VLA wrap lets it exceed 360
  tcal_ref      (antenna, spw, polarization)               float32   K   (CALDEVICE row 0; a missing cell copies the nearest-frequency spw of its band)
  weather_T     (scan, time)                               float32   K   surface kinetic T
  weather_P     (scan, time)                               float32   Pa
  weather_RH    (scan, time)                               float32   fractional (0–1)
  exposure_time (scan, time)                               float32   s   per-sample integration
  flag          (scan, antenna, spw, polarization, time)   uint8     reason bitmask, 0 = unflagged

Flag bits (schema.FlagBit; CF flag_masks/flag_meanings on the NetCDF var)
  1  no_data    reader: no SYSPOWER row, no POINTING row within 2 intervals, or the NaN pad
  2  online     MS FLAG_CMD / SDM Flag.xml
  4  user       user flag file
  8  shadow     geometric antenna shadowing (§8)
  16 drive      before elevation-drive onset + settle, or after drive end (§8)

Data variables — fit results (filled by fit.py)
  Tsys          (scan, antenna, spw, polarization, time)   float32   K
  sigma_Tsys    (scan, antenna, spw, polarization, time)   float32   K   radiometer-eq per-sample σ
  compression_beta   (scan, antenna, spw, polarization)    float32       applied PDIF compression index β (§5.2a); absent when the fix is off
  compression_sref   (scan, antenna, spw, polarization)    float32       S_ref of the correction; NaN for no_data
  compression_reason (scan, antenna, spw, polarization)    str           ok | no_data | no_prior | few_samples | low_span | high_chi2 | beta_range
  tau_zenith    (scan, antenna, spw)                       float32   nepers
  tau_err       (scan, antenna, spw)                       float32
  T0            (scan, antenna, spw, polarization)         float32   K   Stage C A/B (the joint fit under independent_tau_solve); NaN where not measured
  sigma_T0      (scan, antenna, spw, polarization)         float32   K   Stage C only; finite ⇔ Stage C measured T0
  T0_tip        (scan, antenna, spw, polarization)         float32   K   Stage-A intercept on the gauge scale; rebuilds the fit and labels the elevation curve
  rho           (scan, antenna, spw)                       float32       ln(c_L/c_R) from the Stage-A fit
  rho_err       (scan, antenna, spw)                       float32       σ_ρ; NaN under independent_tau_solve
  tcal_fit      (scan, antenna, spw, polarization)         float32   K   Stage C (or the legacy joint fit); NaN where not measured
  sigma_tcal    (scan, antenna, spw, polarization)         float32   K   Stage C only; finite ⇔ tcal_fit was measured
  Twmt          (scan, spw)                                float32   K   the Twmt each cell was fitted with (grid T_mean, or the Ulvestad fallback)
  fit_success   (scan, antenna, spw)                       bool
  fit_reason    (scan, antenna, spw)                       str

Data variables — atmospheric profile (filled by atmosphere.attach_profile)
  atm_pressure         (scan, atm_level)                   float64   Pa  per-scan; NaN-padded at trailing edge
  atm_temperature      (scan, atm_level)                   float32   K
  atm_h2o_vmr          (scan, atm_level)                   float32   volumetric mixing ratio
  surface_pressure_hPa (scan,)                             float64   hPa  per-scan median (NaN when no weather_P)
  pwv_profile_source   (scan,)                             str       per-scan grid provenance (set by build_atm_grids)
  pwv_model            (scan,)                             float32   mm   PWV of the un-scaled profile (set by build_atm_grids)
  cloud_cover          (scan, cloud_layer)                 float32   GFS cloud fraction 0–1, layers total/low/mid/high

Data variables — atmospheric anchor (filled by anchor.attach_stage_b)
  pwv              (group, antenna)                        float32   mm   per-antenna fitted PWV, per time group
  pwv_err          (group, antenna)                        float32   mm   1σ from Cramér–Rao
  am_freq_grid     (frequency_dense,)                      float64   Hz   dense am output axis (1–51 GHz), shared by all groups
  am_tau           (group, frequency_dense)                float64   nepers, at each group's representative PWV

Data variables — cloud diagnostics (filled by clouds.attach_cloud_diagnostics, §6.2)
  tau_resid_frac   (scan,)                                 float32   τ/τ_am − 1, K/Ka/Q
  tau_resid_rms    (group,)                                float32
  tau_resid_mean   (group,)                                float32
  pwv_kaq          (scan,)                                 float32   mm   Ka/Q-implied PWV
  pwv_kaq_err      (scan,)                                 float32   mm
  pwv_kaq_excess   (scan,)                                 float32   mm   pwv_kaq − pwv_model (open-meteo only)
  cloud_suspect    (group,)                                bool

Attrs
  source_path         : str
  source_format       : "ms" | "sdm"
  observatory         : "VLA"
  mode                : str  (the public mode used)
  group_duration_s    : float | "none"  (Stage-B grouping window)
  software_versions   : str  (JSON of dict[str, str]; NetCDF attrs take no dicts)
  scans_requested     : "all" | list[int]   (user-supplied scans argument, or "all")
  bands_requested     : "default_high_freq" | list[str]  (user-supplied bands argument)
  selected_scans      : list[int]           (resolved DO_SKYDIP scans kept after filtering)
  selected_bands      : list[str]           (sorted unique band labels present after filtering)
  atm_profile_source  : "open_meteo" | "afgl_<climatology>"
  open_meteo_query    : str  (JSON; provenance: lat, lon, time, endpoint, model; absent when unused)
  cloud_cover_query   : str  (JSON; same fields, for the GFS cloud-cover call; absent when unused)
  spillover_model     : str              (η(ν) model label; absent when the term is off)
  spillover_eta_coef  : str  (JSON; per-band η(ν) ranges and coefficients; absent when the term is off)
  compression_fix     : str              (compression-fix label, §5.2a; absent when the fix is off)
  compression_gates   : str  (JSON; gate thresholds, prior and χ² references; absent when the fix is off)
  stage_b_tau_floor   : str  (JSON; per-band fractional τ floor of the Stage-B cost, §6)
  pwv_grid_min_mm     : float            (lower bound of the active Stage-B PWV search grid, mm)
  pwv_grid_max_mm     : float            (upper bound of the active Stage-B PWV search grid, mm)
  pwv_grid_step_mm    : float            (step of the active Stage-B PWV grid, mm)
  n_encoder_glitches  : int              (pointing samples repaired by the reader despike, §3)
  shadow_tolerance_m  : float            (tolerance of the shadow flagging, §8; absent when off)
  drive_settle_s      : float            (settle window after drive onset, §8; absent when off)
```

### 4.1 Representation choices

- **`band(spw)` is a label, not a unique key.** Multiple SPWs may
  share the same band label — e.g. a single tipping scan often covers
  both low-Ka and high-Ka, and both SPWs label as `"Ka"`. Likewise for
  low-Q / high-Q. Code that groups by band must not assume one SPW
  per band.
- **Antenna dim is retained even when degenerate.** Under
  `independent_tau_solve` the Stage-A `tau_zenith(scan, spw)` is
  broadcast to every antenna (so caltable writers see the same shape
  regardless of mode), while `tau_err` is written only on passing
  antennas so screened-out antennas cannot contribute weight.
  `schema.antenna_weighted_tau` recognizes shared-τ modes (and
  antenna-degenerate arrays when `mode` is absent) and returns the
  joint `(tau, err)` directly without deflating `err` by √K. The
  per-antenna PWV anchor likewise emits identical `pwv[ant]` across
  antennas. This is deliberate.
- **Time axis is per-scan-local and NaN-padded.** No MultiIndex.
  `ds["flag"]` masks the pad and any flagged sample.
- **`flag` is a reason bitmask.** Any nonzero value is flagged; test
  with `schema.flagged(flag)` or `flag != 0`, never `~flag`, which on
  `uint8` is a silent no-op mask.
- **Flag-respecting projections.** `schema.apply_flags(ds, var)`
  returns `ds[var].where(ds.flag == 0)` (with `flag` reduced over any
  dims missing from `var`, plus any named in `joint_over` —
  `joint_over=("polarization",)` masks a sample in both pols if
  either is flagged). All reductions over `time` must go
  through this helper; touching `ds[var]` directly silently
  contaminates the reduction with NaN-padding and flagged samples.
  Two sanctioned exceptions: `fit.valid_samples`, the numpy joint-R/L
  mask shared by Stage A and Stage C, which adds positivity and
  finiteness screens the helper cannot express; and station-level
  weather (`weather_T`, `weather_P`), which skips the NaN pad but takes
  no flag mask, since collapsing per-antenna flags onto a station
  quantity would reject weather samples for unrelated reasons —
  `schema.surface_T_mean` is the canonical `T_surf` reduction.
- **Pure-Python `xr.Dataset` is the science output.** Caltable writers
  (§9.2) are optional, gated, and the only path that links
  `casatools`. `result.dataset.to_netcdf(...)` / `.to_zarr(...)` is
  the recommended archive format.

---

## 5. Physics and fit

### 5.1 Physics primitives (`physics.py`)

- `tsys_model(z_deg, T0, tau0, Twmt, Tcmb, spillover) = T0 + Tcmb·exp(−τ₀/cos z)
  + Twmt·(1 − exp(−τ₀/cos z)) + spillover`, `Tcmb = k2nt(T_CMB, ν)`. The tipping
  amplitude is `(Twmt − Tcmb)`; omitting the CMB term biases τ low by
  ~0.8%. `spillover = η(ν)·k2nt(T_surf,ν)·airmass` is the fixed
  (τ-independent) spillover term (§6); `spillover = 0` disables it.
- `T_CMB = 2.725` K (Fixsen 2009).
- `k2nt(T_K, ν_Hz) = T·(hν/kT) / (exp(hν/kT) − 1)` — Nyquist
  (Rayleigh-Jeans) correction.
- `mean_radiating_T(T_surf_K) = 256.9 + 0.445·T_surf°C` — Ulvestad (1987)
  eq. (A-1). Used inside Stage A only as the fallback when the grid-derived
  `T_mean` is unavailable for a (scan, spw) cell.

Airmass `1/cos(z)` and zenith angle `90° − rad2deg(el_encoder_rad)`
(flat-earth, no refraction; AZELGEO encoder elevation is geodetic) are
inlined where used — in the Stage-A T0 init and the readers respectively.

### 5.2 Per-sample noise model

`sigma_Tsys` is added to the dataset by Stage A. Derivation: `Tsys =
(S/2)·T_c/D` with `S = switched_sum`, `D = switched_diff`,
`T_c = tcal_ref`. In steady state `D ≈ T_c`, so the dominant error
propagation gives

```
σ_Tsys ≈ 2 · Tsys² / (T_c · √(Δν · τ_int))
```

with `Δν` the per-spw bandwidth and `τ_int` the per-sample
`exposure_time` (the total ON+OFF Walsh interval; each state
accumulates `τ_int / 2`). The `Tsys / T_c` amplification (~10–60× for
VLA bands) is the physically essential part — dropping it would
mis-scale σ and trip 4σ residual rejection on most samples.

### 5.2a Compression fix (`compression.py`)

The switched difference compresses as a power law in the switched sum,
`D ∝ S^(−β)`, while `S` is linear. Tsys then rises as `Tsys^(1+β)` and τ is
biased by about `+1.25β` (β ≈ 0.03–0.08 across C–Q). The cause is not known;
the fix is empirical. With `compression_fix=True` (the default), Tsys and σ
are formed from `D′ = D·(S/S_ref)^β`; `switched_diff` stays as read.
`False` uses `D` as read and is bit-identical to the fit before the fix.

Per (scan, antenna, spw, pol), β is the negated weighted least-squares slope of
`ln(D/D_ref)` on `ln(S/S_ref)` over the samples with `flag == 0`, finite
positive `S` and `D`, and valid zenith angle (`0 ≤ z < 89°`), with weight
`Δν·τ_int·(D/S)²`.
`S_ref` and `D_ref` are the medians over the lowest-airmass quarter of those
samples. Gates, first failure wins: `n < 20` → `few_samples`; S span
`< 0.05` in ln S → `low_span`; χ²/dof above 3× the median of the cells of the
same band in the execution that pass the first two gates (the per-band
`CHI2_REF` when fewer than 50) → `high_chi2`; `|β − prior| > 0.20` →
`beta_range`. A failed cell takes the prior β of its (band class, feed), with
classes C, X, Ku, K-wing, K-line (21.5–23.5 GHz), Ka, Q-low and Q-wing
(≥ 45 GHz), and that β is still applied. A cell with no valid sample
(`no_data`) or outside C–Q (`no_prior`) gets β = 0. The prior is the archive
median β of the cells that pass all gates, and `CHI2_REF` the archive median
χ²/dof of the cells that pass the first two, over the Ku–Q archive and the
C/X wide executions with DRIVE samples flagged.

The correction is the identity at the lowest-airmass quarter of each tip. The
absolute zero-compression level cannot be observed from tips; it is a common
scale, like the common Tcal level (§6.1). The fix adds no flag bit; erratic
channels fall back to the prior and keep their reason code.

### 5.3 Stage A fit

Computes `Tsys = (S/2)/D′ · T_c` and `sigma_Tsys` per §5.2 from the
compression-fixed `D′` (§5.2a; `D′ = D` with the fix off), then fits the
tipping curve. Two routings:

| Mode                    | Unit                   | Free parameters per fit                                   |
| ----------------------- | ---------------------- | --------------------------------------------------------- |
| `independent_tau`       | `(scan, antenna, spw)` | `T0_R, T0_L, ρ, τ_z`                                      |
| `independent_tau_solve` | `(scan, spw)`          | `T0_R_a, c_R_a, T0_L_a, c_L_a` ∀ passing antenna; `τ_z`  |

Both use `scipy.optimize.least_squares` with `soft_l1` robust loss
(`f_scale = 3.0`) and σ-weighted residuals
`r_i = (Tsys_i − model_i) / σ_Tsys,i`. `model_i` carries the fixed
spillover term (§6), added before the residual; it is not a fit parameter
(the stored `η(ν)` supplies it), so `dpred/dτ` is unchanged.

**`independent_tau` gauge.** `Tsys_p = (T0_p + pred(τ)) / c_p` with
`c_R = e^{−ρ/2}`, `c_L = e^{+ρ/2}`. Each pol gets its own slope, and τ is
their geometric mean. A shared slope with `c ≡ 1` would lean τ toward the
pol with the lower Tsys, because its σ is smaller; a per-pol scale error
lowers both that pol's Tsys and its slope, so τ is biased low. The
`independent_tau_solve` per-antenna screen uses the same gauge fit.

**`independent_tau_solve` Jacobian.** Sparse CSR — block-diagonal in
the per-antenna `(T0, c)` columns, dense in the shared `τ_z` column.
SciPy's TRF then dispatches `tr_solver='lsmr'`. The `independent_tau`
opacity fit uses the dense default; the matrix is too small for the
sparse path to pay.

**T_mean atmospheric input.** Per (scan, spw), noise-K
`T_mean(spw)` is sampled from each scan's `PwvGrid` at the profile's
native PWV via `anchor.compute_t_mean_grid`; it is already
Rayleigh-Jeans noise K, so no further `k2nt` is applied. NaN cells fall
back to `k2nt(mean_radiating_T(T_surface))` — that path *does* apply
`k2nt`, its input being kinetic. `T_surface` is `schema.surface_T_mean`,
the per-scan NaN-tolerant mean of `weather_T`, shared with the spillover
term and `physics.predicted_tsys`; a scan with no finite weather sample
is warned once at `WARNING` during read (`readers/base.py`), and
`surface_T_mean` falls back to `schema.VLA_CLIMATOLOGICAL_SURFACE_T_K`
(logged at `DEBUG`).

**Single physical bound set** (no escalation ladder):

- `T0 ∈ [0, 300 K]`
- `τ ∈ [0, 1.0]` (covers all VLA bands)
- `ρ ∈ [−ln 8, ln 8]` (wider than the `c` prior; rarely reached)
- `c ∈ [0.5, 2.0]` (Tcal correction; physical receiver prior)

**Initialisation.** A per-(antenna, spw, pol) linear `Tsys` vs.
`airmass` fit gives intercept `a_p` and slope `b_p`. `ρ_init =
ln(b_R/b_L)`, clipped to `±0.9·ln 8` (0 if either slope ≤ 0), `T0_init =
a_p·c_p(ρ_init)`, `τ_init = 0.05`. A failed linear fit starts at
`T0_init = 50 K`; a cell with no airmass spread starts at the mean `Tsys`. The `independent_tau_solve` global
fit starts from the screen's `T0` and `c_p(ρ)`, clipped to the `c`
bounds.

**Per-fit loop.**

1. σ-weighted `soft_l1` `least_squares` with the bounds above.
2. Drop time samples whose `χ² = ((Tsys − model)/σ)² > 16` (4σ) in
   *either* polarization; refit. Repeat up to 3 iterations or until
   no sample is rejected. A rejection on the final iteration is
   discarded, so the reported fit and its kept-sample set always come
   from the same mask.
3. For `independent_tau_solve` the per-antenna screening above
   produces a passing set; one global LM follows over all passing
   antennas.

**Per-parameter error.** From `OptimizeResult.jac` via SVD:
`J̃ = U S Vᵀ → cov = σ² · V S⁻² Vᵀ`, with `σ² = Σr̃² / (n−p)`. The
diagonal entry on `τ_z` (the last parameter) is stored as `tau_err`, and
the entry on `ρ` as `rho_err`.

**Identifiability and QA gates.** Single tier, five reason strings:

- `ok` — fit converged, reduced χ² ≤ 5, `0 < τ_z < τ_upper` (outside
  `1e-6` bound margin), airmass span ≥ `1e-6`, `|ρ| < ln 8`, and σ_τ / τ < 0.5.
- `poorly_identified` — fit converged but σ_τ / τ > 0.5, σ_τ is
  non-finite, airmass span < `1e-6`, `τ_z` sits within `1e-6` of `0`
  (snapped to `0.0`) or `τ_upper`. Fit values are still written;
  `fit_success` is False so downstream callers decide whether to
  consume them. The τ_z ≤ 0 route is the replacement for v2.6's
  retired negative-τ fallback (§11): non-physical opacity is reported
  as unidentified, not repaired.
- `too_few_samples` — fewer than 3 unflagged valid samples (`0 ≤ z < 89°`)
  after rejection.
- `high_chi2` — reduced χ² > 5 after iterative rejection (both per-antenna
  and global solves).
- `fit_failed` — `least_squares` raised, returned `success=False`, or
  railed `|ρ|` at `ln 8`.

The legacy v2.6 cascade (`_STD_RESI`, freq-dependent `_stdtsys` bins,
`_DZ_MIN`, `_MZ_MIN`, mean-Tsys upper-limit, 3-pass bound escalation)
is gone. The behaviours it guarded are captured by the χ² gate and
the identifiability ratio.

**Parallelism.** When `n_workers > 1`, Stage A units are dispatched
through `multiprocessing.Pool` with the `spawn` start method; `None`
or `≤ 1` runs serially in the calling process. Each
worker exports `OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=OMP_NUM_THREADS=1`.
Package import sets these env vars by default (BLAS multithreading on
the per-fit matrix sizes here is pure overhead and 20× slower at
scale).

---

## 6. Stage B atmospheric anchor

A 1-D bounded scalar fit per (time group, antenna) against the
precomputed `PwvGrid`. The grid is built once per scan during
`build_atm_grids` and is never recomputed inside Stage B.

**Inputs.** `tau_zenith(scan, ant, spw)`, `tau_err(scan, ant, spw)`,
the per-scan `PwvGrid` dict, the spectral-window centre frequencies,
and the group assignment.

**Time grouping.** `timeutils.assign_groups` partitions scans into
greedy sequential windows: open a group at the earliest ungrouped scan
and admit scans while `t_start − group_start ≤ group_duration_s`. A
group therefore never spans more than the window, and a tight
same-set K/Ka pair is never split. `group_duration_s=None` puts every
scan in group 0 — the same shapes as any other single-group run, not a
separate code path. The atmosphere varies over a day-long execution
block; pooling every scan into one PWV would average that away and
report a σ_PWV shrunk by the whole block's cell count.

**Cost** for antenna `a` in group `g`:

```
χ²(PWV; a, g) = Σ_{scan ∈ g, spw}  [(τ_z(scan, a, spw) − τ_grid(PWV, ν_spw)) / σ_eff(scan, a, spw)]²
σ_eff² = σ_τ² + (f_band · τ_grid(pwv_unscaled_mm, ν_spw))²
```

`f_band` (`anchor._TAU_FLOOR_FRAC`, K 4.8 %, Ka 4.4 %, Q 4.6 %; other bands
take the largest) is the per-spw instrument scale in τ — Tcal and gain error
that Stage A reads as opacity. It is the robust (1.4826·MAD) scatter of
`ln(τ_z/τ_am)` about each (scan, antenna, band) median, pooled over the
cloud-free groups of the archive with the compression fix and the current η. The floor uses the model τ at the profile's
native PWV, not the measured τ: σ_τ scales with the Tcal error, and weighting
by it alone pulls PWV low. `ds.attrs["stage_b_tau_floor"]` records the table;
the Ka/Q cloud PWV (§6.2) uses the same floor.

Cells with non-finite `τ_z`, bound-clamped `τ_z` (`τ_z ≤ 0` or `τ_z`
within `1e-6` of `τ_upper`), non-finite or non-positive `σ_τ`, or hard
Stage-A failures are dropped across all bands. On high-frequency tipping
bands (`Ku`, `K`, `Ka`, `Q`), `attach_stage_b` additionally masks
`fit_success == False` cells so cloud-flattened near-zero opacities do
not pull PWV low; on explicit low-frequency runs (`L`, `S`, `C`, `X`),
positive interior `poorly_identified` cells are retained to avoid upward
2σ Eddington truncation bias. Under shared-τ global modes, `tau_err`
and `fit_success` are collapsed over antennas so every antenna sees the
same SPW set and keeps identical shared PWV. Minimisation is
`scipy.optimize.minimize_scalar(method="bounded")` against the intersection
of the configured PWV search range and each contributing grid's `pwv_mm` axis,
persisting `pwv_grid_min_mm`, `pwv_grid_max_mm`, and `pwv_grid_step_mm` in
`ds.attrs`.

**σ_PWV.** Cramér–Rao at the fitted PWV:

```
σ_PWV² = 1 / Σ_{scan ∈ g, spw}  (∂τ_grid/∂PWV)² / σ_eff²
```

The floor treats the instrument term as independent per spw; its share
common to a receiver tip is not modelled, so σ_PWV is still an underestimate.

A PWV within one grid step of the active search bounds (`anchor.pwv_at_bound`
with `anchor.pwv_grid_bounds(ds)`, falling back to default bounds when the
attrs are absent) logs a WARNING per group, and both summaries note the
antenna count: the true PWV may lie outside the range, and σ_PWV there
means little.

`∂τ_grid/∂PWV` is the analytical slope of the bilinear interpolant
(`PwvGrid.dtau_dpwv`). No Hessian inversion, no SVD.

**am curve.** One dense τ(ν) per group, sampled at that group's median
fitted PWV; a group whose antennas are all NaN falls back to its own
grid's `pwv_unscaled_mm`. `am_freq_grid` is shared by every group.

**Per-mode semantics.** Under `independent_tau` the per-antenna
τ_z varies, so `pwv[group, ant]` differs across antennas — a true
per-antenna PWV. Under `independent_tau_solve` the Stage-A τ_z is
broadcast equal across antennas, so the per-antenna anchor returns
identical `pwv[group, ant]` (shared-PWV semantics fall out of the
per-antenna fit).

**Spillover (Tsys forward model).** Instrumental ground pickup enters the
antenna sidelobes unattenuated by the sky, adding a Tsys term
`η(ν)·k2nt(T_surf,ν)·airmass` that a naive fit absorbs into `tau_zenith`.
Rather than de-bias post-hoc, Stage A carries this term *inside* the model
(§5.1, §5.3): `η(ν)` is the stored, sampling-independent spillover efficiency
(`spillover.ETA_BANDS`, one polynomial per receiver band — quadratic in C
and X, linear in Ku/K/Ka/Q — over 3.9–50.5 GHz, 0 outside; the edges at 8, 12,
18, 26.47 and 39.97 GHz fall between adjacent bands' spw centres), and the fit supplies each scan's airmass
integral, so the emergent δτ is sampling-independent by construction. η falls
within each band (flat in lower X) and steps up at every band edge but C→X,
from ≈0.8 % at 4 GHz to ≈0.05 % at the top of Ka. It was derived
(`eta_band_poly_v3`) from a joint fit of per-group PWV and η, with a water
term in 18–24.5 and 40–50.5 GHz, over 99 cloud-free `wide_CXUKAQ` executions
with amwrap 0.2.1 and the compression fix (§5.2a) on. Q η is negative above
≈41.5 GHz (−0.3 % at band centre) and is kept as fitted: EVLA Memo 137 also
found a low-elevation excess at the bottom of Q band and a deficit at the top.
The Q value also absorbs any am O₂-wing error. Re-derive η
only with PWV floated, never against `am(hrrr_pwv)`, and after any change to
how Tsys is formed.
`tau_zenith` is therefore spillover-free at the Stage-A output and Stage B
anchors PWV on it directly — no add-back. The term is `∝ airmass` and τ-independent, i.e. a fixed additive
offset (no new fit parameter, `dpred/dτ` unchanged). The `tipopac(...,
spillover_model=)` flag toggles it (default `True`, the physically-correct
post-CMB model; `False` reproduces the pre-spillover fit).
`ds.attrs["spillover_model"]` / `["spillover_eta_coef"]` record the applied η,
and `physics.predicted_tsys` re-adds `η·Bg·airmass` (inside `/c`) so the Tsys
overlay matches the measured data. This supersedes the retired flat δτ de-bias;
its stale `0.0036` is intentionally not preserved (η is freshly derived post-CMB
from the `THIG0007_wide_CXUKAQ` campaign — a single config, so a config-dependent
η may be needed later).

**Outputs on the dataset.**

- `pwv(group, antenna)`, `pwv_err(group, antenna)`.
- `am_freq_grid(frequency_dense)` — the axis, shared by all groups —
  and `am_tau(group, frequency_dense)`, a representative am τ(ν) slice
  per group, sampled from the reference grid at that group's median
  fitted PWV (falling back to `pwv_unscaled_mm` if every antenna is
  NaN). Used for the plot overlay.

---

## 6.1 Stage C — anchor-pinned Tcal scale (`tcal.py`)

Runs after Stage B under `independent_tau` only. With τ pinned to the
group's `am_tau` at the spw centre, the Stage-A model is linear in
`(T0/c, 1/c)`:

    Tsys(z) = (T0 + Tcmb·e^{−τ_am·a} + Twmt·(1−e^{−τ_am·a}) + spill(z)) / c
            = A + B·pred(z),   A = T0/c,  B = 1/c

so `c = 1/B` is a σ-weighted regression slope from the 2×2 normal
equations — exact in τ, no optimizer, no second am run — with
`σ_c = σ_B/B²`. `spill` stays inside the numerator, matching §5.3.
Screening and the joint-R/L 4σ rejection ladder are Stage A's
(`fit.valid_samples`, `_RES_REJECT_*`); the unit is `(scan, antenna,
spw, polarization)`.

**Gauge.** The anchor is am at the group's fitted PWV, itself derived
from these opacities, so one scalar per group is absorbed by
construction. The array-common level of `c` is not a measurement; only
the per-antenna contrast and the per-spw shape are.

**Leverage gate.** Cells whose kept-sample airmass span is below
`min_airmass_span` (default 0.3) get NaN — `c` is a level measurement
and a short tip does not constrain it.

**Not calibration-grade per scan.** A single tip's `c` carries a
~12–15 % rms term an order of magnitude above σ_c, and the reproducible
per-antenna contrast itself drifts a few percent per year. Callers must
average over a window before treating `c` as a Tcal correction.

**Outputs.** `tcal_fit = c·tcal_ref` and `sigma_tcal = σ_c·tcal_ref`,
both NaN where no estimate was made. `T0 = A/B`, the per-pol receiver
temperature on the fitted-diode scale, with the delta-method `sigma_T0`;
both NaN under the same gates. `sigma_tcal` finite is the
measured-ness flag. `physics.predicted_tsys` ignores Stage C and rebuilds
the Stage-A fit from `T0_tip` and `rho`: Stage C's `c` belongs to a
different fit (τ pinned to the anchor).

Skipped under `independent_tau_solve`: the anchor is fit to that mode's
`tau_zenith`, so `c` would absorb its opacity bias.

## 6.2 Cloud diagnostics (`clouds.py`)

Report-only; runs after Stage B in both modes. am models no cloud liquid
or ice, so cloud shows up as excess opacity against the group's `am_tau`.

- **Scatter.** Per `(scan, spw)` over K/Ka/Q, `δ = τ/τ_am − 1` on the
  antenna-weighted τ. Each scan's inverse-variance mean is
  `tau_resid_frac(scan)`. Over the group's scans, the RMS and mean are
  `tau_resid_rms(group)` and `tau_resid_mean(group)`, NaN below
  `MIN_SCATTER_SCANS`. The fitted PWV absorbs part of any cloud excess,
  so δ understates it.
- **Ka/Q PWV.** For the few-scan case: `pwv_kaq(scan)` is `anchor_pwv` on
  that scan's Ka/Q cells alone. Ka/Q is dry-dominated, so an implausible
  water column there flags excess opacity. The value is capped at the
  grid top.
- **Ka/Q PWV − HRRR.** `pwv_kaq_excess(scan) = pwv_kaq − pwv_model`. It is
  one-sided and works on a single scan, and the Stage-B fit does not dilute
  it. It is NaN without an open-meteo profile.
- **Verdict.** `cloud_suspect(group)` is set when any of three tests fires:
  `tau_resid_rms > TAU_RESID_RMS_MAX` (6 %), any
  `pwv_kaq > KAQ_PWV_MAX_MM` (30 mm), or any
  `pwv_kaq_excess > KAQ_PWV_EXCESS_MAX_MM` (10 mm). The thresholds come
  from the `THIG0007_wide_CXUKAQ` archive, split by GFS cover. With all
  layers clear, 3 of 641 Ka/Q scans exceed 10 mm of excess. GFS high-layer
  cover is not benign: excess and scatter rise with it.
  The verdict feeds nothing back into the fit or the caltables.

---

## 7. Atmospheric profile pipeline (contract)

Two stages, both attached to `TippingAnalysis`. Neither is invoked
inside the per-sample fit loop.

### 7.1 `attach_profile(ds, source, afgl_climatology)`

The **single** network-touching stage. `TippingAnalysis.fetch_atm_profile`
is idempotent for identical `(source, afgl_climatology)` when
`atm_pressure` is already present; calling it again with changed
parameters clears the cached grids and any downstream fit outputs and
re-fetches.

- **Cloud cover.** On the open-meteo route (on or after the archive
  start), one more call fetches `cloud_cover{,_low,_mid,_high}` from
  `models=gfs_global`: a ~13–25 km cell, since one 3 km HRRR cell can miss
  cloud over the Plains. The nearest hour is written per scan to
  `cloud_cover(scan, cloud_layer)`. On recent archive dates (within the
  2-day lag window), a fetch failure or `NaN` scan-hour slice retries once
  against `/v1/forecast`; otherwise a failure logs a warning, omits the
  var, and never affects the profile.

- **`source="open-meteo"` (default).** One HTTP call against
  `historical-forecast-api.open-meteo.com/v1/forecast` (the forecast API
  only when the observation ends today UTC; it drops HRRR pressure levels
  after a few days) with `models=gfs_hrrr` and pressure-level variables (temperature,
  relative humidity) on 825 → 100 hPa in 25 hPa steps, topped
  unblended with the `afgl_climatology` levels up to 1 hPa.
  The fetch covers the full observation UTC date span;
  the closest hourly slice is selected per scan (dropping any `NaN`
  levels on that scan's hour rather than discarding a level across all
  hours). Transient HTTP failures
  retry with backoff (default 4 attempts, waiting 5, 15 and 45 s); the
  local stitch and per-scan pick are not retried and raise on error.
  When the historical archive returns no pressure-level data for a recent
  observation (`date_end` within 2 days of UTC today, before archive
  ingestion catches up), the fetch falls back once to `/v1/forecast`;
  otherwise deterministic failure (no pressure-level data in the response —
  date predates the gfs_hrrr archive, ≈ 2021-03-23) bails to AFGL
  immediately without retrying.
- **`source="afgl"`.** Skip the network call entirely.
  `afgl_climatology="auto"` (default) resolves to
  `midlatitude_summer` / `midlatitude_winter` from the observation's
  median UTC month. Explicit names are passed through to
  `amwrap.Climatology`.

The fetched profile is clipped at each scan's own `weather_P` median.
Scans without a finite sample fall back to the cross-scan median; if
no scan has WEATHER data, to the VLA site default (~794 hPa).
`atm_level` is per-scan-local: index 0 is each scan's own surface,
increasing index moves up; ragged clip lengths are NaN-padded at the
trailing edge.

**Writes to `ds`:**

- Data vars `atm_pressure(scan, atm_level)` (Pa),
  `atm_temperature(scan, atm_level)` (K),
  `atm_h2o_vmr(scan, atm_level)` (dimensionless VMR),
  `surface_pressure_hPa(scan,)` (per-scan provenance; omitted when no
  scan has finite weather_P).
- Attrs `atm_profile_source` (e.g. `"open_meteo"` or
  `"afgl_midlatitude_summer"`), `open_meteo_query` (lat, lon, time
  range, endpoint, model; absent on AFGL path).

### 7.2 `build_atm_grids(pwv_step_mm, freq_step_Hz, n_workers)`

Precomputes one `PwvGrid` per scan from the attached profile and
stores them on `TippingAnalysis._grids[scan_id]`. Auto-calls
`fetch_atm_profile` if `atm_pressure` is not yet on the dataset.
Writes the `pwv_profile_source(scan,)` data var for provenance.
`n_workers` sizes the am thread pool (each worker thread holds its own
`am` cache directory); `None` (default) or `≤ 1`
builds the grids serially, the same convention and default Stage A uses.

Scans whose am inputs match — identical profile above the surface level
and surface pressures within 0.2 hPa — share one grid object, so a short
observation on a single hourly profile costs one am run rather than one
per scan. `PwvGrid` is frozen and read-only downstream, so sharing is
safe. This is the whole of the analysis's am work: §1's "am runs once
per analysis" means no am call happens after this step.

The frequency axis spans 1–51 GHz on exact `freq_step_Hz` nodes,
extended outward in whole steps when the observed spws plus a ±5 %
margin fall outside it. The span is wider than the tipping data so
the exported model τ(ν) curve covers the full VLA tuning range.

### 7.3 `PwvGrid` contract

A frozen dataclass — bilinear lookup table for
`τ_z(PWV, ν)` and zenith brightness temperature `Tb_z(PWV, ν)`:

```python
@dataclass(frozen=True)
class PwvGrid:
    pwv_mm: np.ndarray              # (n_pwv,) ascending PWV axis, mm
    freq_Hz: np.ndarray             # (n_freq,) ascending freq axis, Hz
    tau_z: np.ndarray               # (n_pwv, n_freq) zenith opacity, nepers
    tb_z: np.ndarray                # (n_pwv, n_freq) zenith Tb, K
    pwv_unscaled_mm: float          # am's PWV of the un-scaled profile (amwrap Model.pwv)
    profile_source: str             # provenance label
```

Two `cached_property` fields derive from those: `trj_z` (`tb_z` in
Rayleigh-Jeans noise K — the linear coordinate for any arithmetic
combining sky terms) and `tmean` (the atmosphere-only radiating
temperature, CMB-subtracted). Both are `(n_pwv, n_freq)` and back the
`T_mean` returned by `lookup`:

- `lookup(pwv_mm, freqs_Hz) -> (τ, T_mean)` — `T_mean` is the
  atmosphere-only mean brightness in **RJ noise K**, derived from
  `trj_z = k2nt(tb_z, ν)` with `k2nt(T_CMB, ν)·e^{−τ}` subtracted and
  divided by the absorbed fraction `(1 − e^{−τ})`. am still emits Planck
  `tb_z`; the Planck→RJ conversion precedes the subtraction, since the
  decomposition is linear in radiance, not in Planck temperature.
- `dtau_dpwv(pwv_mm, freqs_Hz) -> ∂τ/∂pwv` — the analytical slope of
  the linear interpolant in the PWV direction, zero outside the grid
  range; used by Stage B's Cramér–Rao σ_PWV.

Each grid row is an am run with amwrap's `target_pwv = pwv_mm`, so
the axis is the water column am actually holds. amwrap (≥ 0.2.0)
treats the profile VMRs as level values and gives each am layer the
exact log-linear-in-P mean. A trapezoid ∫v dP is not used: it
disagrees with am's column by ~1 % on HRRR levels (the base-level VMRs
of amwrap < 0.2.0 were ~11 % high). The same underlying profile drives
both Stage A's `T_mean` input (sampled at `pwv_unscaled_mm`) and
Stage B's PWV fit — there is no second am run downstream.

---

## 8. Flagging

A single entry point: `flags.apply(ds, online: bool, file: Path |
None, shadow: bool = True, shadow_tolerance: float = 0.0, drive: bool =
True, drive_settle_s: float = 3.0)` updates `ds["flag"]` in place.

- **Online flags.** Rows whose `REASON` is **not** in
  `{ANTENNA_NOT_ON_SOURCE, SHADOW, CLIP_ZERO_ALL}` — the v2.6
  inclusion contract. MS: `FLAG_CMD`, each `COMMAND` parsed into
  `(antenna_name, t_start, t_end)` by order-insensitive field regexes;
  `timerange` is required, a missing antenna field means "all", and
  commands that do not parse are logged at warning level with their
  count. SDM: `Flag.xml`,
  the table `importasdm` writes `FLAG_CMD` from, so both readers apply
  the same commands. `spectralWindowId` / `polarizationType` are
  ignored even when present — `importasdm` drops them, so honouring
  them would break MS/SDM equivalence.
- **Shadowing.** Geometric, from `antenna_position`, `dish_diameter`
  and the per-sample encoder `azimuth` / `zenith_angle`, applied last.
  `shadow.py` ports CASA's `FlagAgentShadow::decideBaselineShadow` to
  the victim frame: antenna *i* is shadowed when a dish *j* is in front
  of it along *i*'s line of sight and closer across it than
  `(D_i + D_j)/2 − shadow_tolerance`. This is CASA's test when all
  dishes point the same way, with CASA's tolerance sign. CASA's own
  `flagdata` cannot be used: it writes MAIN`.FLAG` only (`SYSPOWER`
  has no flag column), and it projects on the FIELD phase centre, which
  for tips is the az/el end point mislabelled J2000. Every ANTENNA row
  is a blocker, including dishes without switched power or pointing.
  The default tolerance is 0 because even a small blocked area raises
  Tsys measurably. The `SHADOW` / `CLIP_ZERO_ALL` `FLAG_CMD` rows are
  mode directives with no timerange, not per-integration flags, so they
  stay excluded.
- **Drive transients.** `pointing.drive_mask`, applied after shadowing.
  Per (scan, antenna), a sample is moving when its encoder elevation
  rate since the previous sample is ≥ 0.2 °/s; qualifying runs have
  length ≥ 3 moving samples. Adjacent same-direction runs not separated
  by an opposing qualifying run are merged, and the drive spans the
  dominant uninterrupted segment by total elevation travel (preventing
  reverse pre-slews or trailing slews from being bridged across). Samples
  before onset + `drive_settle_s` and after the drive end are flagged. Each tip opens with about 6
  samples at a constant stored elevation, or slewing the other way,
  that sit off the moving-tip model by a step whose sign follows the tip
  direction; the first seconds of the drive are still biased, which
  fits slow ACUs lagging the command. 3 s removes most of that bias at
  Ka. The stored encoder equals the target, so the true antenna position
  in these samples is unknown.
- **User file.** Lines of the form
  `antenna='ea05' spw='7' timerange='YYYY/MM/DD/HH:MM:SS~YYYY/MM/DD/HH:MM:SS'`.
  Same field regexes as the online path, plus one for `spw`. `*`,
  empty, or missing means "all" for the corresponding field. `antenna`
  accepts comma-separated antenna lists (`'ea01,ea05'`, with optional
  spaces inside quotes or baseline suffixes), matching the online path;
  `spw` also takes CASA lists and ranges (`'7,8'`, `'7~9'`), while
  channel selections are rejected. A line that selects no (antenna, spw)
  cell logs a WARNING and is not counted as applied.
- **Application.** One interval-overlap mask broadcast across
  `(scan, antenna, spw, polarization, time)` via the `time_utc`
  coord:
  `(ds.time_utc >= t_start) & (ds.time_utc <= t_end)`. The v2.6
  four-case interval expansion (start-inside, end-inside,
  spanning, etc.) collapses to this single expression. Online flags
  accumulate it at `(scan, antenna, time)` and broadcast once per
  batch rather than once per command; user-file flags broadcast per
  command, since they may select an spw. Each source ORs its own bit
  (`ONLINE`, `USER`, `SHADOW`, `DRIVE`) into `ds["flag"]`, so a cell
  keeps every reason. The shadow and drive masks are `(scan, antenna,
  time)` and broadcast the same way; `attrs["shadow_tolerance_m"]` and
  `attrs["drive_settle_s"]` record the settings used.

---

## 9. Outputs

### 9.1 Primary

`Result.dataset` — the canonical `xarray.Dataset`. Persistable via
`.to_netcdf(...)` or `.to_zarr(...)`.

### 9.2 CASA caltables

Gated by the corresponding `caltable_*` argument: a boolean on the
public `tipopac()` / `write_outputs()` surface, default `True`, which
resolves it to the output path (or `None`) that the inner
`write_caltables` gates on. Both formats are supported. MS input clones
the on-disk schema (`calibrater.createcaltable` for TOpac, a `CALDEVICE`
table copy for Tcal); SDM input creates the table from the frozen
descriptions in `_caltable_schema.py` and synthesizes the subtables from
`caltable_meta.from_sdm`. Either way the writers re-read the input for
antenna and spw metadata — mapping each dataset antenna name to its
row index in the source `ANTENNA` table (`ANTENNA1` / `ANTENNA_ID`) so
antenna-sliced datasets preserve true source antenna IDs, and raising
`ValueError` if any dataset antenna is absent from the source. A
pre-existing output directory is replaced only after required-variable,
source-path, antenna-ID, and spectral-window-ID validation succeeds, and
only if an existing target is an empty directory or an existing casacore
table (`table.dat` present), never a symlink, source path, or current
working directory. Because the writers
re-read the source, `write_outputs` skips them with a warning
when the source directory has moved; `write_caltables`, which takes
explicit paths, still raises there.
Both keep `casatools.calibrater` / `casatools.table` as runtime
imports. "No CASA at runtime" in this project means we don't depend
on `buildmytasks` or a `casa` process; it does not mean zero
`casatools` imports.

- **Opacity caltable (`TOpac`).** `cb.createcaltable(name, "Real",
  "TOpac", True)`, then `tb.putcell` row-by-row with TIME, FIELD_ID,
  SPECTRAL_WINDOW_ID, ANTENNA1, ANTENNA2=−1, SCAN_NUMBER, FPARAM,
  PARAMERR, FLAG, SNR. Schema matches v2.6 so downstream `applycal`
  works unchanged. Requires `tau_zenith`, `tau_err`, `fit_success`.
  Rows are enumerated `(scan, spw, antenna)` — spw slow, antenna fast
  within a scan, matching `gencal`'s `caltype='opac'` order.
  The synthesized form carries ANTENNA and SPECTRAL_WINDOW at full
  fidelity — every spw in the source, in id order, since
  `SPECTRAL_WINDOW_ID` is a row index — with the channel axis collapsed
  to the single band-centre channel `createcaltable` writes for a scalar
  solution (`NUM_CHAN=1`, `CHAN_FREQ=REF_FREQUENCY+TOTAL_BANDWIDTH/2`,
  the width columns equal to `TOTAL_BANDWIDTH`). FIELD and OBSERVATION
  carry one row; a zero-row FIELD crashes CASA's caltable reader.
  `MOUNT` (`ALT-AZ`), `MEAS_FREQ_REF` (5, TOPO) and `TYPE`
  (`GROUND-BASED`) are absent from the SDM and set by convention.
  `FPARAM`/`PARAMERR` are `schema.antenna_weighted_tau` over the
  `fit_success` cells (returning the joint uncertainty without √K
  deflation in shared-τ modes), so all antennas in a `(scan, spw)` share
  one value; opacity is a sky property and per-antenna tipping τ is noisy.
  Rows are emitted for every antenna in the source `ANTENNA` table
  (`range(n_source_ant)`) even when `ds` is antenna-sliced, and `FLAG` is
  set per `(scan, spw)`, never per antenna — missing or flagged antenna
  rows would make `applycal` drop those antennas' data.
- **Tcal caltable (CALDEVICE clone).** Copy the source CALDEVICE
  subtable and write `[[tcal_fit_R, tcal_fit_L], [0., 0.]]` per
  `(antenna, spw)` cell — row 0 is the fitted noise-tube values, row
  1 (solar-filter slot) is zeroed for v2.6 output-format parity.
  Row order stays `(scan, antenna, spw)`, unaffected by the opacity
  table's ordering. Requires `tcal_fit` and `tcal_ref`; cells with no
  fitted value fall back to `tcal_ref`, since CALDEVICE carries no FLAG
  column to mark them. The rows are per-scan estimates for inspection,
  not calibration-grade (§6.1); they must be window-averaged before
  anyone applies them as a Tcal correction.

### 9.3 Plots

`plot.PlotData(ds).save_all(out_dir=...)` writes one interactive
vega-altair `.html` per plot. Hover tooltips carry
`(scan, antenna, spw, polarization)` identity; colour encodes status
(good / flagged / weighted mean), not identity. Per successfully-fit
`(scan, antenna, spw)`, only with `plot_elevation_curves=True` (off by
default, for speed and size): an elevation curve (Tsys vs. zenith angle,
both pols, fitted curve overlaid, labelled with `T0_tip` and
`c_L/c_R = e^ρ`). Per scan with any successful fit:
a τ vs frequency log-scatter with optional am τ(ν) overlay from
`am_freq_grid` / `am_tau`, and — when a Tcal scale was fitted
(`sigma_tcal` present, or the legacy joint fit) — a `T_cal` vs frequency and a
`c = T_cal,fit / T_cal,ref` plot; when Stage C ran (`sigma_T0` present),
a Stage-C `T0` vs frequency plot on a fixed 0–150 K axis; when the
compression fix ran (`compression_beta` present), an applied-β vs frequency
plot, per-tip fits filled and prior fallbacks open over dashed band-class
prior segments, with the mean over the fits alone. Each frequency
scatter carries a legend-bound identity selector and a checkbox over the
mean overlay. On the `T_cal`, `c`, `T0` and β scatters that identity is the `(antenna, feed)` pair —
L circles, R triangles, coloured to match, behind a two-column legend, so
a single-feed fault cannot hide — while the τ scatter, whose τ is fit
jointly over both feeds, keeps a per-antenna selector and drops the
per-antenna layer and that legend when τ carries no antenna variation, as
under `independent_tau_solve`. The mean overlay stays feed-collapsed.
Per dataset (when the optional `atm_*` vars are present): a vertical
T / H₂O mixing-ratio profile chart with pressure on a log y-axis (850 → 10 hPa) and T (linear) /
mixing ratio (log) on independent x-axes.

Everything above is written **per time group** into
`out_dir/group_{k}/`, built from a `schema.select_group(ds, k)` slice so
no chart class is group-aware. Per group: a textual `summary.html` (that
group's metadata + per-scan stats table). Per run: `run_summary.html` at
the top level — run-global metadata plus the group index (member scans,
UTC span, fitted PWV) — surfaced as the weblog's landing view.
When the §6.2 variables are present, `summary.html` adds the τ-scatter meta row,
the per-scan GFS low/mid/high cloud cover, τ excess, Ka/Q-implied PWV and PWV-excess rows, and a
warning banner for a `cloud_suspect` group. The run index adds τ-scatter RMS
and cloud-verdict columns.

Two τ tables, both built by `tables.py`: `model_opacity.tsv` is the
model curve on the uniform 1–51 GHz am grid; `measured_opacity.tsv` is
one row per fitted `(scan, spw)` — antenna-weighted τ, its error, and
the model τ at that spw centre — ascending in frequency. Each is a
single top-level file spanning every group, behind a leading `group`
column. The `*_table.html` page in `group_{k}/` shows **only** group
`k`'s rows and carries no `group` column; the TSV is the whole-run
artifact and the page is the per-group view. Sharing the builder keeps
the values identical, but the two are not row-for-row mirrors.

A page that raises while building or saving is logged and skipped, never
aborting the rest of the set; the weblog reports it as a missing file.

`weblog.build_weblog(plot_dir)` is an independent pipeline step that
scans `plot_dir`'s `group_{k}/` subdirectories and emits a
self-contained GUI `index.html` — group dropdown, then a plot-type
dropdown and `(scan, antenna, spw)` selectors, all scoped to the
selected group. Missing files surface as "Plot not found: …" rather
than broken iframes.

`out_dir` is created with `Path.mkdir(parents=True, exist_ok=True)`.

---

## 10. Acceptance criteria

- All unit tests pass (`uv run pytest`).
- `uv run ruff check .`, `uv run ruff format --check .`,
  `uv run ty check src/tipopac` all clean.
- **Synthetic Stage-A fixtures.** Well-leveraged synthetic tipping
  curves recover injected τ and `T0_tip` to within the σ-propagated
  bounds; flat-ZA / high-noise scans return `poorly_identified`
  rather than spurious values. This is the regression test for the
  legacy geometric-QA-gate removal (no `_DZ_MIN`, no `_MZ_MIN`).
- **Gauge injection.** Curves with an injected L/R scale
  (`c_R·c_L = 1`, `c_L/c_R ∈ {0.5, 1, 2}`) recover τ and
  `ρ = ln(c_L/c_R)` within 3σ.
- **PDIF injection recovery.** Synthetic tips with an injected compression
  `D ∝ S^(−β)` recover β, and with the fix on recover the uncompressed τ.
- **Compression-fix identity at β = 0.** β = 0 and `compression_fix=False`
  both give Tsys and τ bit-identical to the uncorrected fit.
- **Stage-B σ_PWV self-consistency.** On synthetic tipping curves
  with known injected PWV and noise, Cramér–Rao σ_PWV from
  `anchor.anchor_pwv` matches the empirical Monte-Carlo σ across
  realisations within √(2/(n−1)) — standard test for correct error
  propagation.
- **Shadow geometry vs CASA.** `shadow.shadow_mask` reproduces the
  antennas CASA `flagdata(mode='shadow')` flags on the committed
  D-configuration fixture (`tests/data/shadow_casa_dconfig.json`), at
  tolerances 0, ±3 and −10 m.
- Integration test on `data/tip_test.ms` runs both public modes
  end-to-end under forced AFGL climatology, so the slow suite needs no
  network. The three profile-source routes (open-meteo, pre-2021 skip
  to AFGL, fetch-failure fallback) are covered at the
  `atmosphere.attach_profile` seam in `tests/unit/test_atmosphere.py`;
  a separate `pytest -m network` test exercises the live endpoint.

---

## 11. Out of scope / explicitly retired

- **`tau_extrapolated(scan, spw_all)`.** The old per-spw am
  extrapolation written by the scalar `pwv_scaling` anchor. Removed
  with the single-anchor flow (commit `3e53b46`). Consumers read
  `tau_zenith` directly and use `PwvGrid.lookup` for off-grid spws.
- **`pwv_scaling` attr.** Replaced by the per-antenna `pwv(antenna)`
  data variable.
- **Legacy public modes** `global_tau`, `per_antenna_pwv`,
  `shared_pwv`. Gone. `tcal_solve` is retained as the private
  Stage-A backend for `independent_tau_solve`.
- **am-based forward fit with PWV as an inner fit parameter.** Reverted.
  PWV is fitted post-hoc against the per-spw τ samples (§6), never as
  an inner LM parameter.
- **Replacement of `mean_radiating_T` as the default Twmt.**
  Stage A uses grid-derived `T_mean` by default; the Ulvestad (1987)
  relation is the NaN-cell fallback only.
- **Pure-Python CASA-table writer.** Caltable output keeps
  `casatools.table`.
- **Standalone CLI entry point** (`python -m tipopac ...`). Easy to
  add but not in scope.
- **Multi-observatory support.** VLA-only assumptions (dual circular
  pol, CALDEVICE shape, AZELGEO encoder) are baked in.
- **Negative-τ mean fallback** (v2.6 `task_tipopac.py:1509–1511`).
  The rewrite returns the fitted τ as-is and lets `fit_reason`
  inform downstream decisions.
- **`besta` lowest-σ antenna rescue** (v2.6 lines 1480–1492).
  The rewrite emits no τ for a `(scan, spw)` where every antenna
  fails QA.
- **Upper-atmosphere splicing above 10 hPa.** Needed for accuracy at
  the top of K/Q bands; handled inside `amwrap` (external work).
  `tipopac` will accept the spliced profile transparently when that
  support lands.
