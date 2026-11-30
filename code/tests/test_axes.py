"""Проверка ядра Т-12 на синтетике: задаем известный поворот и сдвиг, программа должна их найти."""
import numpy as np
import pytest

from mone.binding.axes import bind_to_axes
from mone.geometry.rigid import RigidTransform, fit_rigid

# 4 знака по углам зоны 5x5 м + центр, мм
REF = {"A1": (0, 0), "A2": (5000, 0), "B1": (0, 5000), "B2": (5000, 5000), "C": (2500, 2500)}


def rot(yaw_deg, tilt_deg=0.0):
    a, b = np.radians(yaw_deg), np.radians(tilt_deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return Rz @ Rx


def simulate(ref, yaw=37.0, tilt=3.0, shift=(1200.0, -800.0, 2100.0), noise_mm=0.0, seed=0):
    """Возвращает измерения в системе Lighthouse: оси = T(lh) -> lh = T^-1(оси) + шум."""
    rng = np.random.default_rng(seed)
    T = RigidTransform(R=rot(yaw, tilt), t=np.array(shift))
    out = {}
    for n, (x, y) in ref.items():
        q = np.array([x, y, 0.0])
        lh = T.R.T @ (q - T.t)
        out[n] = tuple(lh + rng.normal(0, noise_mm, 3))
    return T, out


def test_exact_recovery():
    T, meas = simulate(REF)
    r = bind_to_axes(REF, meas)
    assert np.allclose(r.transform.R, T.R, atol=1e-9)
    assert np.allclose(r.transform.t, T.t, atol=1e-6)
    assert r.ok and r.max_residual_mm < 1e-6
    assert r.scale_diag == pytest.approx(1.0, abs=1e-9)


def test_small_noise_passes():
    _, meas = simulate(REF, noise_mm=0.3, seed=1)
    r = bind_to_axes(REF, meas)
    assert r.ok, r.problems
    assert 0 < r.max_residual_mm < 2.0


def test_bad_mark_caught():
    _, meas = simulate(REF, noise_mm=0.2, seed=2)
    x, y, z = meas["B2"]
    meas["B2"] = (x + 6.0, y, z)  # знак сбит на 6 мм
    r = bind_to_axes(REF, meas)
    assert not r.ok
    assert any("B2" in p for p in r.problems)


def test_too_few_marks():
    ref3 = {k: REF[k] for k in ["A1", "A2", "B1"]}
    _, meas = simulate(ref3)
    with pytest.raises(ValueError, match="не менее 4"):
        bind_to_axes(ref3, meas)


def test_collinear_rejected():
    line = np.array([[0, 0, 0], [1000, 0, 0], [2000, 0, 0], [3000, 0, 0]], float)
    with pytest.raises(ValueError, match="одной линии"):
        fit_rigid(line, line)


def test_missing_mark_reported():
    _, meas = simulate(REF)
    del meas["C"]
    r = bind_to_axes(REF, meas)
    assert any("без пары" in p for p in r.problems)
