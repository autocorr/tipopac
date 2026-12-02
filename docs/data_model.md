---
icon: material/database-outline
---

# Data model &amp; flagging

This page describes the dataset that every run produces, how flags are
applied to it, and how the inputs and calibration tables relate to the two
input formats. The [Quickstart](quickstart.md) covers the output files and
how to run the pipeline.

## Inputs

The input format is detected from the path. A MeasurementSet is read
through `casatools`. An SDM is read directly and does not need the binary
visibility files (BDFs), because the switched-power, pointing and weather
data are all in the SDM tables. Scan and band selection are applied when
the data are read, so excluded data are never loaded.

Both readers produce the same dataset and must pass the same schema
validation. The SDM table that corresponds to each MeasurementSet column is
specified in §3 of
[`design/design.md`](https://github.com/autocorr/tipopac/blob/main/design/design.md);
that table is the parity contract
between the two readers.

Reading the data takes almost all of the run time for a typical SDM, mostly
in decoding the binary `Pointing` and `SysPower` tables. The SDM reader
therefore has a dedicated parser for these two tables. If a table layout
does not match what the parser expects, it logs a warning and falls back to
the general-purpose `sdmpy` reader.

### Reader conventions

Both readers apply the same VLA-specific rules:

- **Polarization.** The receivers are dual circular, so the `polarization`
  axis is exactly `R` and `L`.
- **Tipping scans.** Scans are selected by the intent `*DO_SKYDIP*`.
- **Pointing frame.** The elevation is the `AZELGEO` encoder value, which is
  geodetic.
- **Pointing per sample.** Each sample takes the nearest pointing record of
  its antenna. A sample more than twice the median pointing interval from
  that record gets the `NO_DATA` flag bit.
- **Encoder repair.** The encoder record has isolated single-sample errors
  of 360°/2ⁿ for n = 3 to 8, which are errors in single bits of the encoder
  word. The largest put the elevation near 0° for one sample. For each scan
  and antenna, the reader removes the median rate from the elevation and
  azimuth (unwrapped) series. It then marks a sample that is more than 1°
  from the five-sample running median, and replaces it by linear
  interpolation in time. At the two samples at each end of a scan there is
  no centered window, so these samples are tested against a linear
  extrapolation from the nearest good samples. The number of repaired
  samples is stored in the attribute `n_encoder_glitches`.
- **Noise-diode temperature.** The `CALDEVICE` table (`CalDevice` in an
  SDM) gives two calibration loads for each antenna and spectral window.
  Load zero is the noise diode and load one is the solar filter; only load
  zero is read (`NOISE_CAL` in an MS, `coupledNoiseCal` in an SDM). A missing
  value is copied from the spectral window of the same band that is
  nearest in frequency, and each copy is logged as a warning. If the band
  has no other value, the cells of that window fail.
- **Spectral-window frequency.** The `frequency` coordinate is the mean
  channel frequency, which is the center of the window. The reference
  frequency of the table (`REF_FREQUENCY`, `refFreq`) is the center of the
  first channel, not of the window: for N channels of width Δν it is
  (N − 1)·Δν/2 below the center. For the usual VLA windows of 64 channels
  this is 63 MHz for a 128 MHz window (2 MHz channels) and 31.5 MHz for a
  64 MHz window (1 MHz channels).

## The dataset

Every reader produces one `xarray.Dataset`. `tipopac.schema.validate`
checks it. Optional variables may be absent; if present, they must follow
the schema.

### Dimensions

| Dimension | Meaning |
| --- | --- |
| `scan` | Tipping scan numbers. |
| `antenna` | Antenna names, such as `ea05`. |
| `spw` | Spectral-window identifiers. |
| `polarization` | Exactly `R` and `L`. |
| `time` | Per-scan-local sample index, ragged across scans and NaN-padded. |
| `xyz` | ITRF axis label. |
| `atm_level` | Profile pressure levels. |
| `cloud_layer` | The four cloud-cover layers. |
| `frequency_dense` | The dense model-opacity frequency grid. |
| `group` | The Stage-B time group; present after the fit. |

### Coordinates

| Coordinate | Dims | Units / meaning |
| --- | --- | --- |
| `frequency`, `bandwidth` | `spw` | Hz |
| `band` | `spw` | Receiver band label |
| `antenna_position` | `antenna, xyz` | ITRF, m |
| `dish_diameter` | `antenna` | m |
| `scan_time_start`, `scan_time_end` | `scan` | UTC MJD seconds |
| `time_utc` | `scan, time` | Per-sample UTC, MJD seconds; NaN at the padding |
| `group` | `group` | Stage-B time group index, int32 (after the fit) |
| `scan_group` | `scan` | Stage-B group of each scan (after the fit) |
| `group_time_start`, `group_time_end` | `group` | UTC MJD seconds (after the fit) |

### Reader inputs

| Variable | Dims | Units / meaning |
| --- | --- | --- |
| `switched_diff`, `switched_sum` | `scan, antenna, spw, polarization, time` | Switched-power difference and sum |
| `zenith_angle`, `azimuth` | `scan, antenna, time` | Encoder pointing, degrees |
| `tcal_ref` | `antenna, spw, polarization` | Tabulated noise-diode temperature, K |
| `weather_T`, `weather_P`, `weather_RH` | `scan, time` | K, Pa, fraction |
| `exposure_time` | `scan, time` | s |
| `flag` | `scan, antenna, spw, polarization, time` | uint8 reason bitmask (see [Flag bits](#flag-bits)) |

See [Reader conventions](#reader-conventions) for how `tcal_ref` and the
pointing are filled.

### Fit results

| Variable | Dims | Units / meaning |
| --- | --- | --- |
| `Tsys`, `sigma_Tsys` | full five-dimensional shape | K, from the switched difference after the compression fix (when `compression_fix` is on) |
| `compression_beta` | `scan, antenna, spw, polarization` | Applied compression exponent β |
| `compression_sref` | same | Reference switched sum of the correction |
| `compression_reason` | same | `ok`, or the name of the test that failed |
| `tau_zenith`, `tau_err` | `scan, antenna, spw` | Zenith opacity, nepers |
| `rho`, `rho_err` | `scan, antenna, spw` | Stage-A scale ratio ln(c_L/c_R) |
| `T0_tip` | `scan, antenna, spw, polarization` | Stage-A offset, K |
| `T0`, `sigma_T0` | same | Stage-C receiver offset, K |
| `tcal_fit`, `sigma_tcal` | same | Stage-C noise-diode temperature, K |
| `Twmt` | `scan, spw` | Mean radiating temperature used in the fit, K |
| `fit_success`, `fit_reason` | `scan, antenna, spw` | Stage-A outcome and its QA label |
| `pwv`, `pwv_err` | `group, antenna` | Stage-B PWV, mm |
| `am_freq_grid` | `frequency_dense` | Hz, common to all groups |
| `am_tau` | `group, frequency_dense` | Model opacity at the median fitted PWV of the group, nepers |

`T0`, `tcal_fit` and their uncertainties are NaN where no estimate was
made. A finite uncertainty marks a measured cell. In the legacy mode, `T0`
is the offset of the joint fit and has no uncertainty.

### Atmospheric profile and cloud diagnostics

| Variable | Dims | Units / meaning |
| --- | --- | --- |
| `atm_pressure`, `atm_temperature`, `atm_h2o_vmr` | `scan, atm_level` | Pa, K, volume mixing ratio; NaN-padded at the top |
| `surface_pressure_hPa` | `scan` | hPa |
| `pwv_profile_source` | `scan` | Where the profile came from |
| `pwv_model` | `scan` | PWV of the unscaled profile, mm |
| `cloud_cover` | `scan, cloud_layer` | GFS total, low, middle and high cloud fraction |
| `tau_resid_frac` | `scan` | Weighted mean of τ/τ_am − 1 |
| `tau_resid_rms`, `tau_resid_mean` | `group` | Opacity residual statistics |
| `pwv_kaq`, `pwv_kaq_err` | `scan` | PWV implied by Ka and Q band, mm |
| `pwv_kaq_excess` | `scan` | `pwv_kaq` minus the profile PWV, mm |
| `cloud_suspect` | `group` | Cloud flag from the diagnostics above |

### Attributes

The dataset attributes record the provenance of a run: the input path and
format, the observatory, the fit mode, the Stage-B grouping window, the
software versions (as JSON), the requested and resolved scan and band
selections, the profile source and, when used, the weather and cloud-cover
queries (as JSON), the spillover model label and its coefficients, the
compression-fix label with its test thresholds and priors, the fractions
f_b of the Stage-B uncertainty limit, the number of repaired encoder
samples, the shadow tolerance, and the drive settle time.

### Conventions

- The `time` axis is local to each scan and padded with NaN; it is not a
  multi-index. Every reduction over `time` must apply the flag mask through
  `tipopac.schema.apply_flags(ds, var)`, not by direct indexing of
  `ds[var]`. The two sanctioned exceptions are `fit.valid_samples` (the
  joint R/L numpy mask shared by Stage A and Stage C) and station-level
  weather (`weather_T`, `weather_P`, `weather_RH`), which skips the NaN pad
  without collapsing per-antenna flags (`tipopac.schema.surface_T_mean` is
  the canonical surface-temperature reduction).
- The `antenna` dimension is kept even where the fit mode makes it
  degenerate, so array shapes do not depend on the mode.

## Flagging

### Flag bits

`flag` is a uint8 bitmask. Each source sets its own bit, so a non-zero
value means flagged. Test it with `tipopac.schema.flagged(ds.flag)` or
`ds.flag != 0`.

| Bit | Name | Source |
| --- | --- | --- |
| 1 | `NO_DATA` | Padding, missing data, and pointing gaps |
| 2 | `ONLINE` | Online flag commands |
| 4 | `USER` | User flag file |
| 8 | `SHADOW` | Geometric shadowing |
| 16 | `DRIVE` | Samples before the elevation drive, in its first `drive_settle_s` seconds, and after it ends |

### Online flags

Online flags are read from `FLAG_CMD` for a MeasurementSet and from
`Flag.xml` for an SDM. These are the same commands, because the
MeasurementSet table is written from `Flag.xml`. Commands with the reason
`ANTENNA_NOT_ON_SOURCE`, `SHADOW` or `CLIP_ZERO_ALL` are excluded; the last
two have no time range and are not per-integration flags. Each command is
applied with one interval-overlap test,
`(time_utc >= t_start) & (time_utc <= t_end)`, across the dataset.
Commands that do not parse are logged as a warning with their count.

### User flag file

A user flag file has one command per line, with CASA-style fields:

```text
antenna='ea05' spw='0~3,8' timerange='2024/05/17/10:00:00~2024/05/17/10:05:00'
```

`timerange` is required. Field values may be single- or double-quoted (with
optional spaces inside quotes) or unquoted; an absent, empty, `*` or `-1`
antenna or spw field selects all. The `antenna` field accepts
comma-separated antenna lists (e.g. `antenna='ea01, ea05'`) and
autocorrelation wildcards (`ea05&`, `ea05&*`, `ea05&&*`, `ea05&&ea05`);
pure cross-baselines (`ea01&ea05`) and `!` negation are not applied and
log a warning. The `spw` field accepts lists and `a~b` ranges. A line that
does not parse, or that selects no data, is logged as a warning.

### Shadowing

Shadowed samples are flagged by default, after the online and user flags.
The CASA shadow flags cannot be used for tipping scans: `flagdata` writes
them to the main data table, but the switched-power data are in
`SYSPOWER`, which has no flag column; and CASA projects the baselines
toward the field phase center, which for a tipping scan holds an end point
of the tip read as J2000, not the direction in which the antennas point.

`tipopac` computes the shadowing from the antenna positions, the dish
diameters and the encoder azimuth and elevation of each antenna at each
sample. Antenna *i* is shadowed when another dish *j* is in front of it
along the line of sight of *i*, and the separation of the two dishes
perpendicular to that line is less than (D_i + D_j)/2 − t, where D is the
dish diameter and t is `shadow_tolerance`. When all antennas point in the
same direction this is the `flagdata` test, with the same sign convention:
a positive t allows that much overlap. With the phase-center direction as
input, the implementation reproduces the `flagdata` flags of a
D-configuration test MeasurementSet exactly; in the A configuration it
differs only on baselines that are at the threshold to within the
difference between the coordinate frames of the two calculations.

Every antenna in the antenna table acts as a blocker, including antennas
with no switched-power data. Only the direction of the shadowed antenna
enters the test, so an antenna with no pointing data can shadow other
antennas but is not flagged itself. The inputs come from the antenna,
station and pointing tables, so the flags are the same for a
MeasurementSet and an SDM, and no visibility data are needed. The default
tolerance is 0 m.

## Calibration tables

Two CASA calibration tables are written by default, for either input
format: an opacity table in the `TOpac` format that `applycal` accepts
directly, and a noise-diode table in the `CALDEVICE` format. Because sky
opacity is antenna-independent and `applycal` drops antennas missing from
a `TOpac` table, `write_opacity` emits rows for every antenna in the
source `ANTENNA` table even when the dataset was sliced to a subset of
antennas; `write_tcal` stays scoped to the dataset's antennas. Both
writers validate dataset antenna names and spectral-window IDs against the
source before touching an existing output table (and refuse to overwrite
non-table directories, symlinks, the source, or the working directory).
The noise-diode table holds the Stage-C value of each scan; average these over
many scans before using them as a correction.

For an SDM, the writers build each table from a stored schema and create
the antenna and spectral-window metadata from the SDM tables, so an archive
SDM gives a table that `applycal` can use without an intermediate
MeasurementSet. Given the same canonical dataset, tables written via the
SDM and MeasurementSet paths are bit-identical in all populated columns,
including the subtables; independent reads of an SDM versus its
MeasurementSet can differ by 1–4 scan-boundary samples (`Scan.xml` vs.
`msmd.timesforscan`), where leading samples fall inside the `DRIVE` flag
and trailing samples are mostly still in the drive.
