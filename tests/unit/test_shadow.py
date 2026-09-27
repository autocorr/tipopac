"""Unit tests for `tipopac.shadow` (design.md §8)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from tipopac.shadow import _enu_basis, flag_mask, shadow_mask

FIXTURE = Path(__file__).parents[1] / "data" / "shadow_casa_dconfig.json"
VLA_CENTRE = np.array([-1601185.4, -5041977.5, 3554875.9])


def _pair(north_m: float = 35.0) -> np.ndarray:
    """ITRF positions of a south dish and a dish ``north_m`` due north of it."""
    enu = np.array([[0.0, -north_m / 2, 0.0], [0.0, north_m / 2, 0.0]])
    return VLA_CENTRE + enu @ _enu_basis(VLA_CENTRE)


def _mask(az_deg: float, el_deg: float, tolerance: float = 0.0, **kw) -> np.ndarray:
    pos = kw.get("pos", _pair())
    az = np.full((1, len(pos)), np.deg2rad(az_deg))
    el = np.full((1, len(pos)), np.deg2rad(el_deg))
    return shadow_mask(pos, np.full(len(pos), 25.0), az, el, tolerance)[0]


def test_looking_north_shadows_the_south_dish() -> None:
    np.testing.assert_array_equal(_mask(0.0, 10.0), [True, False])


def test_looking_south_shadows_the_north_dish() -> None:
    np.testing.assert_array_equal(_mask(180.0, 10.0), [False, True])


@pytest.mark.parametrize(("az", "el"), [(0.0, 90.0), (90.0, 10.0), (270.0, 10.0)])
def test_zenith_and_perpendicular_are_clear(az: float, el: float) -> None:
    assert not _mask(az, el).any()


def test_tolerance_follows_casa_sign() -> None:
    el_24m = np.rad2deg(np.arcsin(24.0 / 35.0))
    el_26m = np.rad2deg(np.arcsin(26.5 / 35.0))
    assert _mask(0.0, el_24m)[0]
    assert not _mask(0.0, el_24m, tolerance=3.0)[0]
    assert not _mask(0.0, el_26m)[0]
    assert _mask(0.0, el_26m, tolerance=-3.0)[0]


def test_antenna_without_pointing_still_blocks() -> None:
    az = np.array([[0.0, np.nan]])
    el = np.array([[np.deg2rad(10.0), np.nan]])
    mask = shadow_mask(_pair(), np.full(2, 25.0), az, el)
    np.testing.assert_array_equal(mask, [[True, False]])


def test_unequal_dishes_use_the_mean_diameter() -> None:
    el = np.rad2deg(np.arcsin(20.0 / 35.0))
    az = np.zeros((1, 2))
    els = np.full((1, 2), np.deg2rad(el))
    assert shadow_mask(_pair(), np.array([25.0, 16.0]), az, els)[0, 0]
    assert not shadow_mask(_pair(), np.array([25.0, 14.0]), az, els)[0, 0]


def _casa_cases() -> list[tuple[int, str]]:
    samples = json.loads(FIXTURE.read_text())["samples"]
    return [(i, tol) for i in range(len(samples)) for tol in samples[i]["shadowed"]]


@pytest.mark.parametrize(("i", "tol"), _casa_cases())
def test_matches_casa_flagdata_on_d_configuration(i: int, tol: str) -> None:
    fx = json.loads(FIXTURE.read_text())
    sample = fx["samples"][i]
    n_ant = len(fx["antenna"])
    az = np.full((1, n_ant), np.deg2rad(sample["az_deg"]))
    el = np.full((1, n_ant), np.deg2rad(sample["el_deg"]))
    mask = shadow_mask(
        np.array(fx["antenna_position"]),
        np.array(fx["dish_diameter"]),
        az,
        el,
        float(tol),
    )[0]
    got = [name for name, m in zip(fx["antenna"], mask, strict=True) if m]
    assert got == sample["shadowed"][tol]


def test_casa_fixture_covers_shadowed_and_clear_samples() -> None:
    samples = json.loads(FIXTURE.read_text())["samples"]
    assert any(s["shadowed"]["0.0"] for s in samples)
    assert any(not s["shadowed"]["0.0"] for s in samples)
    assert all(not s["shadowed"]["3.0"] for s in samples)


def _dataset(n_pad: int = 2) -> xr.Dataset:
    n_t = 4 + n_pad
    za = np.full((1, 2, n_t), 80.0, dtype=np.float32)
    az = np.zeros((1, 2, n_t), dtype=np.float32)
    za[..., 4:] = np.nan
    az[..., 4:] = np.nan
    return xr.Dataset(
        {
            "zenith_angle": (("scan", "antenna", "time"), za),
            "azimuth": (("scan", "antenna", "time"), az),
        },
        coords={
            "scan": [3],
            "antenna": ["ea01", "ea02"],
            "antenna_position": (("antenna", "xyz"), _pair()),
            "dish_diameter": (("antenna",), np.full(2, 25.0)),
        },
    )


def test_flag_mask_is_scan_antenna_time_and_skips_the_pad() -> None:
    mask = flag_mask(_dataset())
    assert mask.dims == ("scan", "antenna", "time")
    assert mask.dtype == bool
    np.testing.assert_array_equal(mask.values[0, 0], [True] * 4 + [False] * 2)
    assert not mask.values[0, 1].any()


def test_flag_mask_reads_degrees() -> None:
    ds = _dataset(n_pad=0)
    ds["zenith_angle"].values[:] = 10.0
    assert not flag_mask(ds).values.any()
