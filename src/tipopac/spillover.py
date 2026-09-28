"""Instrumental spillover as a Tsys forward-model term (design.md §5.1, §6).

Ground emission entering the antenna sidelobes is *not* attenuated by the sky
column, so it adds a Tsys contribution ``∝ airmass`` that a naive opacity fit
partly absorbs into ``tau_zenith``. The physically-correct treatment carries it
inside the Tsys forward model as

    dTsys(ν, z) = η(ν) · k2nt(T_surf, ν) · airmass ,   airmass = 1/cos z

with ``η(ν)`` the *stored, sampling-independent* spillover efficiency
(dimensionless). δτ is then an emergent per-observation quantity, not a stored
constant — which is exactly why η, not δτ, is what we store. Injecting this term
into the Stage-A model makes ``tau_zenith`` spillover-free at the fit output, so
Stage B anchors PWV on it directly with no add-back.

``ETA_BANDS`` holds η per receiver band (quadratic in C and X, linear above),
from a joint fit of per-group PWV and η over the wide multi-band executions
with amwrap 0.2.1. The Q-band value also absorbs any am O₂-wing error.
"""

from __future__ import annotations

import json

import numpy as np
import xarray as xr

from tipopac.physics import k2nt

_Numeric = float | np.ndarray | xr.DataArray

__all__ = [
    "ETA_BANDS",
    "ETA_MODEL_NAME",
    "ETA_VALID_GHZ",
    "eta_bands_json",
    "eta_of_nu",
    "spillover_tsys",
]

ETA_BANDS: tuple[tuple[str, float, float, tuple[float, ...]], ...] = (
    (
        "C",
        3.9,
        7.94,
        (0.00032800236019941547, -0.0050425218153125565, 0.02365954402396408),
    ),
    (
        "X",
        7.94,
        11.94,
        (-0.00019258222281051446, 0.0034128720892864805, -0.010979051926567014),
    ),
    ("Ku", 11.94, 17.94, (-0.00031764792439700675, 0.008436807528958225)),
    ("K", 17.94, 26.47, (-0.00020490133566505487, 0.008085842344590703)),
    ("Ka", 26.47, 39.97, (-0.00016092065458708774, 0.008425181925529358)),
    ("Q", 39.97, 50.5, (-0.00018480905873318742, 0.009506291486008003)),
)
ETA_MODEL_NAME: str = "eta_band_poly_v2"
ETA_VALID_GHZ: tuple[float, float] = (ETA_BANDS[0][1], ETA_BANDS[-1][2])


def eta_bands_json() -> str:
    """``ETA_BANDS`` as a JSON string for the provenance attr."""
    return json.dumps(
        {
            name: {"range_GHz": [lo, hi], "coef": list(coef)}
            for name, lo, hi, coef in ETA_BANDS
        }
    )


def eta_of_nu(freq_Hz: _Numeric) -> _Numeric:
    """Spillover efficiency η(ν) [dimensionless]; 0 outside ``ETA_VALID_GHZ``."""
    nu_GHz = freq_Hz / 1e9
    eta = 0.0 * nu_GHz
    last = len(ETA_BANDS) - 1
    for i, (_, lo, hi, coef) in enumerate(ETA_BANDS):
        val = 0.0 * nu_GHz
        for c in coef:
            val = val * nu_GHz + c
        upper = (nu_GHz <= hi) if i == last else (nu_GHz < hi)
        eta = eta + val * ((nu_GHz >= lo) & upper)
    return eta


def spillover_tsys(
    freq_Hz: _Numeric,
    T_surf_K: _Numeric,
    z_deg: _Numeric,
) -> _Numeric:
    """Forward-model spillover term ``η(ν)·k2nt(T_surf,ν)·(1/cos z)`` [noise K].

    Added to the Stage-A model before forming residuals; ground pickup precedes
    the Tcal gain, so in ``tcal_solve`` mode it sits inside ``(T0 + pred)/c``.
    Inputs may be ndarrays (fit) or ``DataArray``s (reconstruction), broadcast
    positionally or by dim name respectively.
    """
    eta = eta_of_nu(freq_Hz)
    Bg = k2nt(T_surf_K, freq_Hz)
    airmass = 1.0 / np.cos(np.deg2rad(z_deg))
    return eta * Bg * airmass
