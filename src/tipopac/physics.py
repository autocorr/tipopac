"""Physics primitives for tipopac (design.md §5.1).

Constants match v2.6 (task_tipopac.py:109-112).
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from tipopac.schema import POL_VALUES, surface_T_mean

# Scalar-or-array type accepted by all public functions here. DataArray is
# included so callers can keep xarray's broadcast-by-dim-name semantics.
_Numeric = float | np.ndarray | xr.DataArray

__all__ = [
    "T_CMB",
    "ZENITH_MAX_DEG",
    "k2nt",
    "mean_radiating_T",
    "predicted_tsys",
    "tsys_model",
]

_H: float = 6.6261e-34  # J·s
_K: float = 1.3806e-23  # J/K

T_CMB: float = 2.725  # K (Fixsen 2009)
ZENITH_MAX_DEG: float = 89.0  # deg — reject horizon / sub-horizon samples

_GAUGE_MODES: frozenset[str] = frozenset({"independent_tau", "tau_per_antenna"})


def k2nt(T_K: _Numeric, nu_Hz: _Numeric) -> _Numeric:
    """Nyquist-correct kinetic temperature to noise temperature.

    In the Rayleigh-Jeans limit (hν ≪ kT) this approaches T_K.
    """
    x = _H * nu_Hz / (_K * T_K)
    return T_K * x / np.expm1(x)


def tsys_model(
    z_deg: _Numeric,
    T0: float,
    tau0: float,
    Twmt: float,
    Tcmb: float = 0.0,
    spillover: _Numeric = 0.0,
) -> _Numeric:
    """Tipping-curve Tsys model: T0 + Tcmb·e^{−τ₀/cos z} + Twmt·(1 − e^{−τ₀/cos z}).

    All temperatures in noise K; z_deg in degrees. ``Tcmb`` is the CMB
    radiation temperature ``k2nt(T_CMB, ν)``; ``Tcmb=0`` reproduces the
    pre-2026-07 model, which biased τ low by ~0.8%.
    ``spillover`` is a pre-evaluated per-z ground-pickup term (0 disables it);
    see :func:`tipopac.spillover.spillover_tsys`.
    """
    transp = np.exp(-tau0 / np.cos(np.deg2rad(z_deg)))
    return T0 + Tcmb * transp + Twmt * (1.0 - transp) + spillover


def predicted_tsys(
    ds: xr.Dataset,
    z_deg: xr.DataArray | None = None,
) -> xr.DataArray:
    """xarray-aware Tsys reconstruction: ``(T0 + Tcmb·e^−τa + Twmt·(1−e^−τa) + spill) / c``.

    Rebuilds the Stage-A fit from the persisted ``T0_tip``, ``tau_zenith`` and
    ``Twmt``. Under ``independent_tau`` the per-pol scale is the gauge fit's
    ``c_R = e^{−ρ/2}``, ``c_L = e^{+ρ/2}`` from ``rho``: the Stage-C
    ``tcal_fit`` comes from a different fit (τ pinned to the anchor) and does
    not describe this model. Under ``independent_tau_solve`` the joint fit's
    scale ``c = tcal_fit / tcal_ref`` applies. With ``z_deg=None`` the
    per-sample ``ds["zenith_angle"]`` is used and the result has shape
    ``(scan, antenna, spw, polarization, time)``; pass a 1-D DataArray
    (e.g. ``dims=("z",)``) for a dense-grid overlay.

    When the fit ran with the spillover forward model
    (``ds.attrs["spillover_model"]`` set), ``tau_zenith`` is already
    spillover-free, so the same ``η(ν)·Bg·airmass`` term is *added* to the
    model here (inside ``/c`` — ground pickup precedes the Tcal gain) to match
    the measured Tsys. ``Bg`` uses ``schema.surface_T_mean(ds)`` —
    the same per-scan ``T_surf`` the fit used — which broadcasts cleanly over
    both the per-sample and dense-grid ``z_deg`` shapes.

    ``Tcmb`` is derived from the ``frequency`` coord rather than persisted:
    it is a pure function of ν, so storing it would be redundant state.
    """
    if z_deg is None:
        z_deg = ds["zenith_angle"]
    z_deg = z_deg.where((z_deg >= 0.0) & (z_deg < ZENITH_MAX_DEG))
    if ds.attrs.get("mode") in _GAUGE_MODES:
        sign = xr.DataArray(
            [-0.5, 0.5],
            dims="polarization",
            coords={"polarization": list(POL_VALUES)},
        )
        if "polarization" in ds.coords:
            sign = sign.sel(polarization=ds["polarization"])
        c = np.exp(sign * ds["rho"])
    else:
        ratio = ds["tcal_fit"] / ds["tcal_ref"]
        c = ratio.where(np.isfinite(ratio) & (ratio > 0), 1.0)
    transp = np.exp(-ds["tau_zenith"] / np.cos(np.deg2rad(z_deg)))
    tcmb = k2nt(T_CMB, ds["frequency"])
    pred = ds["T0_tip"] + tcmb * transp + ds["Twmt"] * (1.0 - transp)
    if ds.attrs.get("spillover_model"):
        from tipopac.spillover import spillover_tsys

        T_surf = surface_T_mean(ds)
        pred = pred + spillover_tsys(ds["frequency"], T_surf, z_deg)
    return pred / c


def mean_radiating_T(T_surf_K: _Numeric) -> _Numeric:
    """Ulvestad (1987) eq. (A-1): T_atm = 256.9 + 0.445·T_surf, T_surf in °C.

    Takes and returns K; the °C conversion is internal.
    """
    return 256.9 + 0.445 * (T_surf_K - 273.15)
