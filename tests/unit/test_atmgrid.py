"""Unit tests for atmgrid.PwvGrid and the am-based builder.

The forward-model consistency check (`test_t_sky_at_zenith_equals_trj_z`) is
the most important here — if T_sky(airmass=1) computed from the grid does not
equal the RJ sky brightness from am at the same PWV, the entire Stage-2 fit is biased.
"""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest

from tipopac.atmgrid import (
    PwvGrid,
    _am_model,
    build_pwv_grid,
    grid_freq_span,
)
from tipopac.physics import _H, _K, k2nt


# ---------------------------------------------------------------------------
# Profile water column
# ---------------------------------------------------------------------------


_P17_HPA = np.array(
    [
        800,
        775,
        750,
        700,
        650,
        600,
        550,
        500,
        450,
        400,
        350,
        300,
        250,
        200,
        150,
        100,
        50.0,
    ]
)
_T17_K = np.linspace(285.0, 215.0, _P17_HPA.size)
_V17 = 0.012 * (_P17_HPA / _P17_HPA[0]) ** 3.5


def _power_law_pwv_mm() -> float:
    """Dry-hydrostatic PWV of ``_V17``: exact ∫v dP plus the isobaric top slab."""
    p_Pa, p_top = _P17_HPA[0] * 100, _P17_HPA[-1] * 100
    integral = _V17[0] * (p_Pa - p_top * (p_top / p_Pa) ** 3.5) / 4.5 + _V17[-1] * p_top
    return 18.015 / 28.964 / (9.80665 * 1000.0) * integral * 1e3


def test_pwv_unscaled_is_am_column_not_base_level(monkeypatch) -> None:
    """17 coarse levels: the old base-level column was 12.9 % above ∫v dP."""
    _stub_dispatch(monkeypatch)
    grid = build_pwv_grid(
        _P17_HPA * u.hPa,
        _T17_K * u.K,
        _V17 * u.dimensionless_unscaled,
        freq_min_Hz=20e9,
        freq_max_Hz=21e9,
        pwv_min_mm=1.0,
        pwv_max_mm=3.0,
        pwv_step_mm=1.0,
        n_workers=1,
    )
    assert grid.pwv_unscaled_mm == pytest.approx(_power_law_pwv_mm(), rel=0.01)


@pytest.mark.slow
@pytest.mark.parametrize("pwv_mm", [2.0, 12.0])
def test_am_reported_column_equals_grid_pwv(pwv_mm: float) -> None:
    """am's own column report matches the PWV a grid row is labelled with."""
    m = _am_model(
        _P17_HPA * 100, _T17_K, _V17, 22.1e9, 22.3e9, 100e6, target_pwv_mm=pwv_mm
    )
    df = m.run(parallel=False)
    assert df.attrs["pwv"].to_value(u.mm) == pytest.approx(pwv_mm, rel=5e-3)


# ---------------------------------------------------------------------------
# PwvGrid: pure-python lookup tests (no am dependency)
# ---------------------------------------------------------------------------


_T_ATM_TOY: float = 270.0
_T_CMB_TOY: float = 2.725  # must match atmgrid._T_CMB


def _tb_from_trj(trj: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """Exact inverse of :func:`k2nt`: RJ brightness → Planck brightness temp.

    ``k2nt(T,ν) = (hν/k) / (exp(hν/kT) − 1)`` inverts analytically to
    ``T = (hν/k) / ln(1 + (hν/k)/T_rj)``. Uses physics' own ``_H``/``_K`` so
    the round-trip is exact to machine precision rather than to CODATA.
    """
    hk = _H * nu / _K
    return hk / np.log1p(hk / trj)


def _toy_tb(tau: np.ndarray, freq: np.ndarray) -> np.ndarray:
    """am-style *Planck* Tb for a 270 K atmosphere over the attenuated CMB.

    Radiative transfer is linear in radiance, so the mixing is done in RJ
    space and the result is converted back to the Planck coordinate that am's
    ``brightness_temperature`` column actually reports. Building ``tb``
    linearly (as this fixture used to) is an RJ construction masquerading as
    a Planck one, and silently breaks the T_mean round-trip.
    """
    nu = freq[None, :]
    trj = np.asarray(k2nt(_T_ATM_TOY, nu)) * (1.0 - np.exp(-tau)) + np.asarray(
        k2nt(_T_CMB_TOY, nu)
    ) * np.exp(-tau)
    return _tb_from_trj(trj, nu)


def _toy_grid() -> PwvGrid:
    """Analytic mock with am-style Planck brightness.

    τ(PWV, ν) = PWV · (1 + 0.01·ν/1 GHz) · 0.01
    Trj(PWV, ν) = k2nt(T_atm)·(1 − exp(−τ)) + k2nt(T_cmb)·exp(−τ)
    Tb = k2nt⁻¹(Trj)

    so that ``PwvGrid.tmean`` recovers ``k2nt(T_atm, ν)`` exactly.
    """
    pwv = np.linspace(1.0, 10.0, 10)
    freq = np.linspace(10e9, 30e9, 21)
    tau = pwv[:, None] * (1.0 + 0.01 * freq[None, :] / 1e9) * 0.01
    return PwvGrid(pwv_mm=pwv, freq_Hz=freq, tau_z=tau, tb_z=_toy_tb(tau, freq))


def test_toy_grid_tmean_recovers_atmosphere() -> None:
    """The fixture must round-trip: tmean == k2nt(T_atm, ν), in RJ noise K.

    Note the expected value is k2nt(270 K), *not* 270 K — tmean is now a
    Rayleigh-Jeans noise temperature, not a kinetic one.
    """
    g = _toy_grid()
    expected = np.asarray(k2nt(_T_ATM_TOY, g.freq_Hz))[None, :]
    np.testing.assert_allclose(g.tmean, np.broadcast_to(expected, g.tmean.shape))


def test_pwvgrid_lookup_on_grid_node() -> None:
    g = _toy_grid()
    tau, tmean = g.lookup(g.pwv_mm[3], np.array([g.freq_Hz[2], g.freq_Hz[5]]))
    np.testing.assert_allclose(tau, g.tau_z[3, [2, 5]])
    np.testing.assert_allclose(tmean, g.tmean[3, [2, 5]])


def test_pwvgrid_lookup_between_nodes_is_linear_mix() -> None:
    g = _toy_grid()
    p_lo, p_hi = g.pwv_mm[2], g.pwv_mm[3]
    p = 0.5 * (p_lo + p_hi)
    tau, _ = g.lookup(p, np.array([g.freq_Hz[7]]))
    expected = 0.5 * (g.tau_z[2, 7] + g.tau_z[3, 7])
    np.testing.assert_allclose(tau, [expected], rtol=1e-12)


def test_pwvgrid_lookup_clips_at_range() -> None:
    g = _toy_grid()
    tau_low, _ = g.lookup(0.1, g.freq_Hz)
    tau_min, _ = g.lookup(g.pwv_mm[0], g.freq_Hz)
    np.testing.assert_allclose(tau_low, tau_min)
    tau_high, _ = g.lookup(1000.0, g.freq_Hz)
    tau_max, _ = g.lookup(g.pwv_mm[-1], g.freq_Hz)
    np.testing.assert_allclose(tau_high, tau_max)


def test_pwvgrid_grad_matches_finite_difference() -> None:
    g = _toy_grid()
    p_lo, p_hi = g.pwv_mm[2], g.pwv_mm[3]
    p = 0.5 * (p_lo + p_hi)
    f = np.array([15e9, 22e9])
    dtau_dpwv = g.dtau_dpwv(p, f)

    delta = 1e-3
    tau_plus, _ = g.lookup(p + delta, f)
    tau_minus, _ = g.lookup(p - delta, f)
    fd_dtau = (tau_plus - tau_minus) / (2 * delta)

    np.testing.assert_allclose(dtau_dpwv, fd_dtau, rtol=1e-9, atol=1e-15)


def test_pwvgrid_grad_zero_at_clipped_edge() -> None:
    g = _toy_grid()
    dtau = g.dtau_dpwv(0.0, g.freq_Hz)
    np.testing.assert_array_equal(dtau, np.zeros_like(dtau))


def test_pwvgrid_tmean_finite_at_zero_tau() -> None:
    pwv = np.array([0.0, 1.0, 2.0])
    freq = np.array([10e9, 20e9])
    # τ = 0 row + finite rows
    tau = np.array([[0.0, 0.0], [0.05, 0.05], [0.10, 0.10]])
    g = PwvGrid(pwv_mm=pwv, freq_Hz=freq, tau_z=tau, tb_z=_toy_tb(tau, freq))
    assert np.all(np.isfinite(g.tmean))


# ---------------------------------------------------------------------------
# Forward-model consistency: T_sky(A=1) MUST equal Trj_z (the linear coordinate)
# ---------------------------------------------------------------------------


def test_t_sky_at_zenith_equals_trj_z() -> None:
    """Critical: forward model at airmass=1 reproduces am's sky brightness exactly.

    The reconstruction is ``T_sky = T_mean·(1−e^−τ) + k2nt(T_cmb)·e^−τ``, and
    it must close against ``trj_z`` — the Rayleigh-Jeans coordinate — because
    that is the one in which the terms add. Closing it against Planck ``tb_z``
    (as this test used to) is the coordinate mismatch that biased every fit.
    If this drifts, the bias looks like a solver issue but is not.
    """
    g = _toy_grid()
    airmass = 1.0
    f = np.array([12e9, 18e9, 25e9])
    t_cmb_rj = np.asarray(k2nt(_T_CMB_TOY, f))
    for pwv_mm in g.pwv_mm[1:-1:2]:  # off-the-end PWV values
        tau_z, tmean = g.lookup(pwv_mm, f)
        transp = np.exp(-tau_z * airmass)
        t_sky = tmean * (1.0 - transp) + t_cmb_rj * transp
        # Reconstruct the RJ sky brightness at the same PWV by direct lookup.
        i = int(np.where(g.pwv_mm == pwv_mm)[0][0])
        trj_expected = np.interp(f, g.freq_Hz, g.trj_z[i, :])
        np.testing.assert_allclose(t_sky, trj_expected, rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# am-backed builder (slow: needs the am binary)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_build_pwv_grid_with_afgl_profile() -> None:
    """Smoke test: build a small grid via am and verify it's sane."""
    import amwrap

    clim = amwrap.Climatology("midlatitude_winter")
    grid = build_pwv_grid(
        clim.pressure,
        clim.temperature,
        clim.mixing_ratio["h2o"],
        freq_min_Hz=18e9,
        freq_max_Hz=26e9,
        profile_source="afgl_midlatitude_winter",
        pwv_min_mm=1.0,
        pwv_max_mm=10.0,
        pwv_step_mm=1.0,  # coarse so the test runs fast
        n_workers=2,
    )
    assert grid.pwv_mm.size == 10
    assert grid.tau_z.shape == (10, grid.freq_Hz.size)
    # Monotone in PWV at any freq.
    for j in range(grid.freq_Hz.size):
        assert np.all(np.diff(grid.tau_z[:, j]) >= 0), (
            f"τ should be monotone increasing in PWV at freq idx {j}"
        )
    # Profile source is preserved.
    assert grid.profile_source == "afgl_midlatitude_winter"
    assert grid.pwv_unscaled_mm > 0


# ---------------------------------------------------------------------------
# Worker-pool dispatch (fast: am is stubbed out)
# ---------------------------------------------------------------------------


def _stub_dispatch(monkeypatch) -> dict[str, int]:
    """Replace both am dispatch paths with counters; return the counters."""
    import tipopac.atmgrid as ag

    calls = {"serial": 0, "pool": 0}
    freq = np.array([2.0e10, 2.1e10])

    def fake_serial(scalings, spec, base_cache_dir):
        calls["serial"] += 1
        return [(freq, np.full(2, 0.05 * s), np.full(2, 10.0)) for s in scalings]

    def fake_parallel(scalings, spec, base_cache_dir, n_workers):
        calls["pool"] += 1
        raise AssertionError("a thread pool was built where none was expected")

    monkeypatch.setattr(ag, "_run_serial", fake_serial)
    monkeypatch.setattr(ag, "_run_parallel", fake_parallel)
    return calls


def _build_stubbed(**kwargs) -> PwvGrid:
    return build_pwv_grid(
        np.array([1e5, 5e4]) * u.Pa,
        np.array([280.0, 250.0]) * u.K,
        np.array([1e-2, 1e-3]) * u.dimensionless_unscaled,
        freq_min_Hz=20e9,
        freq_max_Hz=21e9,
        pwv_min_mm=1.0,
        pwv_max_mm=3.0,
        pwv_step_mm=1.0,
        **kwargs,
    )


@pytest.mark.parametrize("n_workers", [None, 1, 0, -4])
def test_build_pwv_grid_runs_serially_without_a_pool(monkeypatch, n_workers) -> None:
    """`None` means serial, the same as `≤ 1` — never a pool (review L3)."""
    calls = _stub_dispatch(monkeypatch)
    grid = _build_stubbed(n_workers=n_workers)
    assert calls == {"serial": 1, "pool": 0}
    assert grid.pwv_mm.size == 3


def test_build_pwv_grid_uses_a_pool_when_asked(monkeypatch) -> None:
    """`n_workers > 1` still dispatches to the pool, so the guard is not blanket."""
    _stub_dispatch(monkeypatch)
    with pytest.raises(AssertionError, match="thread pool"):
        _build_stubbed(n_workers=2)


def test_build_pwv_grid_thread_pool_reuses_isolated_cache_dirs(monkeypatch) -> None:
    """Real multi-threaded build emits no DeprecationWarning and isolates cache dirs."""
    import threading
    import time
    import warnings
    from pathlib import Path

    import amwrap.driver as am_driver
    import pandas as pd

    import tipopac.atmgrid as ag

    probe_calls: list[tuple[bool, threading.Thread]] = []
    lock = threading.Lock()
    in_use: set[str] = set()
    seen_dirs: list[str] = []
    overlap_barrier = threading.Barrier(2, timeout=2.0)
    barrier_broken = False

    def fake_get_executable(parallel: bool = False) -> object:
        probe_calls.append((parallel, threading.current_thread()))
        return object()

    class _FakeModel:
        def __init__(self, target_pwv_mm: float | None) -> None:
            self.pwv = 5.0 * u.mm
            self._target_pwv_mm = target_pwv_mm

        def run(
            self, *, parallel: bool = False, cache_dir: str | None = None
        ) -> pd.DataFrame:
            nonlocal barrier_broken
            assert parallel is False
            assert cache_dir is not None
            assert Path(cache_dir).is_dir()
            assert probe_calls, "get_executable must run before worker tasks"

            with lock:
                assert cache_dir not in in_use, (
                    f"concurrent workers shared cache_dir {cache_dir}"
                )
                in_use.add(cache_dir)
                seen_dirs.append(Path(cache_dir).name)
                should_sync = not barrier_broken and len(seen_dirs) <= 2

            try:
                if should_sync:
                    try:
                        overlap_barrier.wait()
                    except threading.BrokenBarrierError:
                        barrier_broken = True
                else:
                    time.sleep(0.005)
                pwv = float(self._target_pwv_mm or 0.0)
                return pd.DataFrame(
                    {
                        "frequency": [20.0, 21.0],
                        "opacity": [0.05 * pwv, 0.06 * pwv],
                        "brightness_temperature": [10.0 + pwv, 11.0 + pwv],
                    }
                )
            finally:
                with lock:
                    in_use.remove(cache_dir)

    def fake_am_model(
        pressure_Pa,
        temperature_K,
        h2o_vmr,
        freq_min_Hz=18e9,
        freq_max_Hz=26.5e9,
        freq_step_Hz=10e6,
        target_pwv_mm=None,
    ):
        return _FakeModel(target_pwv_mm=target_pwv_mm)

    monkeypatch.setattr(am_driver, "get_executable", fake_get_executable)
    monkeypatch.setattr(ag, "_am_model", fake_am_model)

    # Keep a background thread alive so any fork() would trigger Python 3.13's
    # multi-threaded fork DeprecationWarning.
    stop_bg = threading.Event()
    bg = threading.Thread(target=stop_bg.wait, daemon=True)
    bg.start()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            grid = build_pwv_grid(
                np.array([1e5, 5e4]) * u.Pa,
                np.array([280.0, 250.0]) * u.K,
                np.array([1e-2, 1e-3]) * u.dimensionless_unscaled,
                freq_min_Hz=20e9,
                freq_max_Hz=21e9,
                pwv_min_mm=1.0,
                pwv_max_mm=6.0,
                pwv_step_mm=1.0,
                n_workers=2,
            )
    finally:
        stop_bg.set()
        bg.join(timeout=2.0)

    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert deprecations == [], f"unexpected DeprecationWarning(s): {deprecations}"
    assert probe_calls == [(False, threading.main_thread())]
    assert len(seen_dirs) == 6
    assert set(seen_dirs) == {"w0", "w1"}
    np.testing.assert_allclose(grid.pwv_mm, np.arange(1.0, 7.0))
    np.testing.assert_allclose(grid.tau_z[:, 0], 0.05 * grid.pwv_mm)


# ---------------------------------------------------------------------------
# Grid frequency span
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("obs_min_Hz", "obs_max_Hz", "expect"),
    [
        # K/Ka spws sit well inside 1–51 GHz — no extension either side.
        (19.2e9, 43.9e9, (1e9, 51e9)),
        # Q band: 50 GHz × 1.05 = 52.5 → 15 steps of 100 MHz above 51 GHz.
        (40e9, 50e9, (1e9, 52.5e9)),
        # L band: 1 GHz × 0.95 = 0.95 → one step below 1 GHz.
        (1e9, 2e9, (0.9e9, 51e9)),
    ],
)
def test_grid_freq_span(
    obs_min_Hz: float, obs_max_Hz: float, expect: tuple[float, float]
) -> None:
    """1–51 GHz on exact nodes, extended outward to keep the ±5 % margin."""
    got = grid_freq_span(obs_min_Hz, obs_max_Hz, 100e6)
    np.testing.assert_allclose(got, expect, rtol=0, atol=1e-3)
