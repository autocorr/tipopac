# σ_Tsys derivation for VLA switched-power Tsys

Reference / pedagogical writeup of the formula computed in
`tipopac.fit._compute_sigma_tsys`. The canonical implementation contract
is `design/design.md` §5.2; this file shows the math step by step and
spells out the assumptions.

The headline result:

```
σ_Tsys  ≈  2 · Tsys² / ( T_c · √(Δν · τ_int) )
```

where `τ_int` is the **total ON+OFF Walsh interval** (≈1 s), as
reported by the MS `EXPOSURE` column for SYSPOWER rows.

The surprising piece is the **Tsys²**, not the textbook Tsys you get
from the radiometer equation. The reason is that VLA switched-power
uses the noise tube as its own gain calibrator, and the SNR of *that*
calibration is what limits σ.

---

## 1. Physical setup

Each VLA front end injects a stable noise tube of equivalent input
temperature `T_c` (Kelvin) into the signal path through a Walsh-switched
coupler. During every correlator integration `τ_int` (~1 s), the noise
tube is keyed ON and OFF at f_W ≈ 10 Hz, and the correlator accumulates
two sums per (antenna, spw, polarization):

```
P_off = G · T_sys,off                           ← mean digital power, tube OFF
P_on  = G · (T_sys,off + T_c)                   ← mean digital power, tube ON

S  = P_on + P_off  =  G · (2 T_sys,off + T_c)   ← MS column SWITCHED_SUM
D  = P_on − P_off  =  G · T_c                   ← MS column SWITCHED_DIFF
```

Symbols:

| symbol      | meaning                                                              |
| ----------- | -------------------------------------------------------------------- |
| `G`         | receiver chain gain (counts/K). Unknown, drifts slowly.              |
| `T_sys,off` | diode-off system temperature (K).                                    |
| `Tsys`      | cycle-mean system temperature `T_sys,off + T_c/2` (K). What the code computes. |
| `T_c`       | noise-tube equivalent input temperature (K). Known from CALDEVICE.   |
| `Δν`        | bandwidth (Hz). Per-spw `bandwidth` coord.                           |
| `τ_int`     | total ON+OFF Walsh integration time (s). Per-sample `exposure_time`. |

The whole point of the switching scheme is that `T_c` is stable and
known to ≲1% from on-table calibration, while `G` is none of those
things. The combination `S/D` cancels `G` and lets us back out `Tsys`
in absolute Kelvin without ever measuring `G` directly.

Solving for the system temperature: from `D = G T_c` we have `G = D/T_c`.
Plugging into `S` gives the **exact cycle-mean system temperature** used by
the code:

```
Tsys       = (S/2) · T_c / D  =  T_sys,off + T_c/2      ← exact cycle-mean (used by code)
T_sys,off  = T_c · (S − D) / (2 D)  =  Tsys − T_c/2     ← diode-off
T_sys,on   = T_sys,off + T_c        =  Tsys + T_c/2     ← diode-on
```

The cycle-mean `Tsys` differs from diode-off `T_sys,off` solely by the
elevation-independent constant `+T_c/2` (≈1–3 K, or `T_c/(2 Tsys) ≈ 2.5%`
at VLA-typical `Tsys/T_c ≈ 20`). Because `+T_c/2` does not depend on
elevation, Stage A's `τ₀` and `ρ` are strictly invariant under this
convention, while `T0_tip` and Stage C's `T0` absorb `+T_c/2`. Likewise,
`σ_Tsys,off = σ_Tsys` identically because the constant shift has zero
variance.

---

## 2. The standard radiometer equation (baseline)

For a power measurement integrating bandwidth `Δν` over time `τ`, the
fractional uncertainty in the measured power is

```
σ_P / ⟨P⟩  =  1 / √(Δν · τ)
```

For VLA switched power, `EXPOSURE` for SYSPOWER rows records the
**total ON+OFF interval** `τ_int` (≈1 s), so each Walsh state
accumulates `τ_state = τ_int / 2` of integration time. Expressing the
two states symmetrically around the cycle-mean `Tsys` (`T_sys,off =
Tsys − T_c/2`, `T_sys,on = Tsys + T_c/2`), the per-state power
uncertainties are **exact** without any `Tsys ≫ T_c` approximation:

```
σ_P_off = √2 · G · T_sys,off / √(Δν τ_int)  =  √2 · G · (Tsys − T_c/2) / √(Δν τ_int)
σ_P_on  = √2 · G · T_sys,on  / √(Δν τ_int)  =  √2 · G · (Tsys + T_c/2) / √(Δν τ_int)
```

`Cov(P_on, P_off) = 0` because the two accumulators draw from disjoint
time samples at the Walsh rate. Crucially, when the two per-state
variances add in `Var(S)` and `Var(D)`, the linear `± Tsys · T_c`
cross-terms cancel identically:

```
T_sys,off² + T_sys,on²  =  (Tsys − T_c/2)² + (Tsys + T_c/2)²
                        =  2 Tsys² + ½ T_c²
```

There is **zero** `O(T_c / Tsys)` term in `Var(S)` or `Var(D)`.

> **Convention note.** Earlier versions of this derivation used the
> "per-state" convention (`τ_int` = time on each state), which gave
> the same algebra with a `√2` prefactor instead of `2`. The empirical
> ≈1.8× shortfall reported in §7 was the symptom; confirmation that
> VLA `EXPOSURE` is the total ON+OFF interval resolves it.
> `_compute_sigma_tsys` should produce the `2`-prefactor form to match.

---

## 3. Step-by-step propagation of σ_Tsys

Given `Tsys(S, D) = (S/2) · T_c / D`, the general first-order
propagation is:

```
σ²_Tsys = (∂Tsys/∂S)² · σ²_S
        + (∂Tsys/∂D)² · σ²_D
        + 2 · (∂Tsys/∂S) · (∂Tsys/∂D) · Cov(S, D)
```

### 3.1 Partials

```
∂Tsys/∂S  =  T_c / (2 D)                =  Tsys / S
∂Tsys/∂D  =  −(S/2) · T_c / D²          =  −Tsys / D
```

The minus sign in `∂Tsys/∂D` is the noise-tube calibration mechanism:
a positive noise excursion in `D` makes the implied gain too large,
which makes the inferred Tsys too small. The magnitude is the
fractional gain uncertainty — exactly what we expect from any
self-calibrated measurement.

### 3.2 Variances of S and D

S and D are linear combinations of P_on and P_off; with `Cov(P_on,
P_off) = 0`, each per-state variance carrying a factor of 2 from
`τ_state = τ_int/2`, and the exact cycle-mean cancellation
`T_sys,off² + T_sys,on² = 2 Tsys² + ½ T_c²`:

```
Var(S) = Var(P_on + P_off) = Var(P_on) + Var(P_off)
       = (2 G² / (Δν τ_int)) · (T_sys,off² + T_sys,on²)
       = (4 G² Tsys² / (Δν τ_int)) · [1 + ¼ (T_c / Tsys)²]

Var(D) = Var(P_on − P_off) = Var(P_on) + Var(P_off)
       = (4 G² Tsys² / (Δν τ_int)) · [1 + ¼ (T_c / Tsys)²]

  →  σ_S = σ_D ≈ 2 · G Tsys / √(Δν τ_int)      (up to O((T_c/Tsys)²))
```

That factor of 2 over an unswitched total-power measurement of the
same wall-clock `τ_int` is the well-known Dicke penalty: √2 from each
state seeing only half the integration time, another √2 from the
variance summing across two independent accumulators.

### 3.3 Covariance of S and D

```
Cov(S, D)  =  Cov(P_on + P_off, P_on − P_off)
           =  Var(P_on) − Var(P_off)
           =  (2 G² / (Δν τ_int)) · [(Tsys + T_c/2)² − (Tsys − T_c/2)²]
           =  4 G² Tsys T_c / (Δν τ_int)
```

With `∂Tsys/∂S = T_c/(2D)` and `∂Tsys/∂D = −Tsys/D`, the cross-term in
`σ²_Tsys` is **exact**:

```
2 (∂Tsys/∂S)(∂Tsys/∂D) Cov(S, D)  =  −4 Tsys² / (Δν τ_int)
                                  =  −(T_c/Tsys)² · [4 Tsys⁴ / (T_c² Δν τ_int)]
```

It is strictly negative and reduces the variance by `(T_c/Tsys)²`
relative to the leading D-side term.

### 3.4 Plugging in

Let `V₀ = 4 Tsys⁴ / (T_c² · Δν τ_int)` and `u = T_c / Tsys`. Using
`G = D/T_c` ⇒ `G²/D² = 1/T_c²`:

S-side contribution:

```
(∂Tsys/∂S)² σ²_S  =  ( T_c / (2D) )² · (4 G² Tsys² / (Δν τ_int)) · (1 + ¼ u²)
                  =  ( Tsys² / (Δν τ_int) ) · (1 + ¼ u²)
                  =  V₀ · (¼ u² + (1/16) u⁴)
```

The factor inside the parentheses simplifies because the explicit `D²`
in the variance cancels the implicit one hidden in `G`. The leading
piece `Tsys²/(Δν τ_int)` is exactly the **naive radiometer-equation
variance** — the contribution you would get from a perfectly known
calibrator.

D-side contribution, same substitution:

```
(∂Tsys/∂D)² σ²_D  =  ( Tsys / D )² · (4 G² Tsys² / (Δν τ_int)) · (1 + ¼ u²)
                  =  V₀ · (1 + ¼ u²)
```

### 3.5 Exact delta-method sum and ratio of D-side to S-side

```
D-side / S-side  =  4 · (Tsys / T_c)²
```

For VLA `Tsys/T_c ≈ 10–50`, the D-side dominates by 400–10000× —
**three orders of magnitude or more**. Summing all three exact
first-order contributions (D-side, S-side, and `Cov(S, D)`):

```
σ²_Tsys,exact  =  V₀ · [ (1 + ¼ u²) + (¼ u² + (1/16) u⁴) − u² ]
               =  V₀ · [ 1 − ½ (T_c/Tsys)² + (1/16) (T_c/Tsys)⁴ ]
               =  V₀ · [ 1 − ¼ (T_c/Tsys)² ]²

→  σ_Tsys,exact  =  (2 Tsys² / (T_c √(Δν τ_int))) · [ 1 − ¼ (T_c/Tsys)² ]
                 =  σ_Tsys · [ 1 − ¼ (T_c/Tsys)² ]
```

where the formula implemented in `tipopac` is the leading term:

```
σ_Tsys  =  2 · Tsys² / ( T_c · √(Δν τ_int) )
```

There is **zero** `O(T_c/Tsys)` error: the `¼ u²` excess in `Var(D)`,
the `¼ u²` signal-side term, and the `−u²` covariance term combine to
`−½ u²` in variance, so `tipopac`'s formula is net conservative
(slightly larger than exact) by `+¼ (T_c/Tsys)² ≤ 0.25%` at VLA
(`Tsys/T_c ≥ 10`).

---

## 4. The physical intuition

It is worth pausing to understand *why* the answer has Tsys² rather
than Tsys.

Conceptually:

- A direct calibrated total-power measurement of Tsys is limited by
  the fundamental shot/thermal noise in the integrated power, giving
  σ ≈ Tsys/√(Δν τ). That's the textbook radiometer equation.
- The VLA switched-power scheme does **not** have an externally
  calibrated gain. It invents a calibrator on the fly: the noise tube,
  whose K-value is known.
- But the *signal* from that calibrator — the digital power difference
  `D = G T_c` — is buried in the bath of Tsys K of receiver noise. With
  σ_D = 2 G Tsys / √(Δν τ_int):

  ```
  SNR(D)  =  D / σ_D  =  T_c · √(Δν τ_int) / (2 Tsys)
  ```

  At VLA with Tsys = 100 K, T_c = 5 K, Δν = 128 MHz, τ_int = 1 s, that
  comes out to ≈ 283 — fine, but **not** the 10⁴–10⁵ that an external
  calibrator would give you.
- The fractional uncertainty in the *gain* you derive from the noise
  tube is just 1/SNR(D) ≈ 2 Tsys / (T_c · √(Δν τ_int)).
- And the fractional uncertainty in Tsys equals the fractional
  uncertainty in 1/G, which equals the fractional uncertainty in D.
  So:

  ```
  σ_Tsys / Tsys  ≈  2 · Tsys / ( T_c · √(Δν τ_int) )

  σ_Tsys  ≈  2 · Tsys² / ( T_c · √(Δν τ_int) )
  ```

The Tsys² is the fingerprint of a self-calibrating measurement where
the calibration signal is small compared to the noise background.
Whenever you see σ ∝ T_signal² / T_calibrator in radio astronomy, that
is what is going on.

A useful reframe: σ_Tsys is what you'd get from the naive radiometer
equation **multiplied by the Tsys/T_c amplification factor**. If you
forget the amplification (e.g., by using a flat or v2.6-style unit
weighting), at VLA bands you underweight high-Tsys samples by a factor
of 10–70, which is exactly the wrong direction for tipping fits where
the high-airmass samples carry most of the τ leverage.

---

## 5. Assumptions, sanity checks, and where this breaks

Approximations made and their cost (all small at VLA):

| Convention or approximation                  | Effect |
| -------------------------------------------- | ------ |
| Cycle-mean `Tsys = (S/2) T_c / D`            | Exact `+T_c/2` constant offset (Stage-A `τ₀`, `ρ` invariant; `T_sys,off² + T_sys,on² = 2 Tsys² + ½ T_c²` cancels the `O(T_c/Tsys)` variance term identically) |
| Dropping `O((T_c/Tsys)²)` in `Var(D)`, S-side, and `Cov(S, D)` | Zero `O(T_c/Tsys)` term; net conservative by `+¼(T_c/Tsys)² ≤ 0.25%` for `Tsys/T_c ≥ 10` (`√(1 − ½ u² + (1/16) u⁴)`) |
| `Cov(P_on, P_off) = 0`                       | true to ≲1% from gain drift on > τ_int timescales |
| Linearization (first-order propagation)      | `(σ_D/D)²` higher-order, ≲ 0.5% |

The dominant *uncontrolled* corrections are not in the math above:

- **Quantization noise**: negligible. VLA tipping scans (and tipping
  data by convention) use the 8-bit samplers, where the Van Vleck /
  quantization-noise penalty is well below the percent level. The
  3-bit sampler correction (~1.13× excess noise) does not apply here.
- **Gain drift within τ_int**: G isn't perfectly constant across one
  switching cycle. If σ_G/G ~ ε, this adds ε² · Tsys² in quadrature
  to σ²_Tsys. For the VLA cryogenic chain over 1 s this is sub-percent.
- **Atmospheric fluctuation** on sub-second timescales: real sky noise
  that the radiometer equation does not see.

Failure modes worth knowing:

- **High-band (K, Q) at low elevation, no noise tube**: if T_c → 0 or
  is mis-tabulated, the formula blows up. `_compute_sigma_tsys` masks
  cells with `tcal_ref ≤ 0` to NaN.
- **Sun in sidelobe, RFI**: those raise Tsys real-time and the formula
  faithfully tracks it, *but* the assumption of stationary Tsys
  underlying the radiometer equation is violated. Garbage in, garbage
  out.
- **T_c retabulation between observation and analysis**: if the
  CALDEVICE column was patched after the data was taken, the gain you
  back out is wrong by `T_c_recorded / T_c_true`. σ_Tsys scales as
  1/T_c so a 10% error in T_c is a 10% error in σ. Worth checking
  before running the fit on archival data.

---

## 6. Choice of T_c: `tcal_ref` vs `tcal_fit`

In `independent_tau_solve` (tcal_solve) mode, the fit produces a per-cell
`tcal_fit = c · tcal_ref`, where `c` is the solved Tcal-correction
factor in the (T_0, c, τ) model. One might naively expect that the
"true" Tcal for the noise budget is `tcal_fit` rather than `tcal_ref`.

Empirically, substituting
`tcal_fit` for `tcal_ref` slightly **degrades** the agreement between
predicted and empirical σ:

| Tcal source                            | emp/pred median ratio | MR exponents (Tsys, T_c) |
| -------------------------------------- | --------------------- | ------------------------ |
| `tcal_ref` (`independent_tau` mode)    | 1.83                  | (+1.82, −0.89)           |
| `tcal_fit` (`independent_tau_solve`)   | 1.93                  | (+1.68, −0.79)           |

The reason: `tcal_fit` is a fitted parameter sitting near a (T_0, c, τ)
degeneracy ridge. It carries trajectory noise from the optimizer that
is decorrelated with the real switched-power noise budget. Better to
use the stable reference value.

A useful side effect of this choice is that `σ_Tsys` is identical
across `independent_tau` and `independent_tau_solve` modes (it's
computed pre-fit), so χ² and σ_τ are directly comparable across modes.

---

## 7. Empirical confirmation summary

From an out-of-tree archive probe over 6048 (scan, ant, spw, pol)
cells:

```
sig_emp = MAD * 1.4826 of Tsys(t) detrended against a quadratic in 1/cos(z)
sig_pred = ds["sigma_Tsys"]      (= the formula above)
sig_naive = Tsys / √(Δν τ_int)
```

Findings (recorded with the **historical** `sig_pred` that used the
`√2` per-state prefactor — predates the §2 convention correction):

```
median sig_emp / sig_pred   = 1.83     ← absolute scale ~1.8× off
median sig_emp / sig_naive  = 54       ← matches Tsys/T_c × 2 × ~1.3
                                         residual = 21 × 2 × 1.3 ≈ 55

multiple-regression slopes on log Tsys, log T_c, holding log(BT) at −0.5:
    log Tsys exponent:  +1.82          (rewrite expects +2, naive +1)
    log T_c  exponent:  −0.89          (rewrite expects −1, naive  0)
```

Reinterpretation under the corrected formula (`2` prefactor with
`τ_int` = total interval): the absolute-scale ratio is
`1.83 / √2 ≈ 1.29`, i.e. the convention factor accounts for most of
the discrepancy and leaves a ~30% residual plausibly attributable to
gain drift within τ_int and sub-second atmospheric fluctuation (both
of which add in the direction of underprediction; the dropped
`O((T_c/Tsys)²)` delta-method terms have zero `O(T_c/Tsys)` component
and are net conservative by `+¼(T_c/Tsys)² ≤ 0.25%`, §3.5). The shape
diagnostics (Tsys exponent ≈ +2, T_c exponent ≈ −1) are unaffected by
the prefactor and confirm the Tsys²/T_c functional form over the naive
Tsys/√BT.

---

## 8. Pointers

- Implementation: `src/tipopac/fit.py` → `_compute_sigma_tsys`
- Spec contract: `design/design.md` §5.2
- Empirical validation: out-of-tree archive probe (§7); not in this
  repository
- Related: AIPS Memo 199 (Perley/Butler) on VLA switched power; Rohlfs
  & Wilson *Tools of Radio Astronomy* §4 on the Dicke radiometer.
