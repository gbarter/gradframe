"""Awkward but legitimate models."""
import warnings

import numpy as np
import pytest
from helpers import STEEL
from test_physics import column

from gradframe import Frame, tube


def dense_frequencies(m, k):
    """Independent answer from LAPACK, solving M x = theta K x so that M may be singular."""
    import scipy.linalg as sl
    free = np.flatnonzero(~m.fixed.ravel())
    K = np.asarray(m._m.stiffness(0).todense())[np.ix_(free, free)]
    M = np.asarray(m._m.mass_matrix().todense())[np.ix_(free, free)]
    th = sl.eigh(0.5 * (M + M.T), 0.5 * (K + K.T), eigvals_only=True)[::-1][:k]
    return 1 / np.sqrt(th) / (2 * np.pi)


def test_singular_mass():
    """Massless beam with one tip mass: only three modes have finite frequency."""
    f = Frame.line(np.c_[np.zeros((6, 2)), np.linspace(0, 10, 6)]).fix(0)
    f.set_sections(**{**tube(0.5, 0.02, **STEEL), "rho": 0.0}).add_mass(5, 100.0)
    m = f.build()
    q = m.modes(3)
    np.testing.assert_allclose(q.freq, dense_frequencies(m, 3), rtol=1e-8)
    p = tube(0.5, 0.02, **STEEL)
    k = 1 / (1000 / (3 * p["E"] * p["Iy"]) + 10 / (p["G"] * p["Asy"]))
    np.testing.assert_allclose(q.freq[0], np.sqrt(k / 100) / (2 * np.pi), rtol=1e-8)


def test_lumped_mass():
    f = Frame.line(np.c_[np.zeros((21, 2)), np.linspace(0, 60, 21)], lumped_mass=True).fix(0)
    f.set_sections(**tube(4.0, 0.03, **STEEL))
    m = f.build()
    np.testing.assert_allclose(m.modes(8).freq, dense_frequencies(m, 8), rtol=1e-8)


@pytest.mark.parametrize("n", [1, 2, 300])
def test_small_and_large_models(n):
    f = Frame.line(np.c_[np.zeros((n + 1, 2)), np.linspace(0, 60, n + 1)]).fix(0)
    f.set_sections(**tube(4.0, 0.03, **STEEL))
    m = f.build()
    k = min(10, 6 * n)
    q = m.modes(k)
    assert len(q.freq) == k and q.count_ok
    np.testing.assert_allclose(q.freq, dense_frequencies(m, k), rtol=1e-6)


def test_space_frame_with_many_repeated_modes():
    """Three-fold symmetric lattice: repeated pairs and closely spaced local modes."""
    th = np.arange(3) * 2 * np.pi / 3
    lev = 6
    xyz = np.array([[4 * np.cos(t), 4 * np.sin(t), 5.0 * k] for k in range(lev) for t in th])
    conn = []
    for k in range(lev - 1):
        for i in range(3):
            a, b = 3 * k + i, 3 * k + (i + 1) % 3
            conn += [[a, a + 3], [a, b + 3], [b, a + 3], [a + 3, b + 3]]
    f = Frame(xyz, conn).set_sections(**tube(0.3, 0.01, **STEEL))
    for i in range(3):
        f.fix(i)
    m = f.build()
    q = m.modes(20)
    np.testing.assert_allclose(q.freq, dense_frequencies(m, 20), rtol=1e-8)
    assert q.count_ok
    M = m._m.mass_matrix()
    X = q.shapes.reshape(20, -1)
    np.testing.assert_allclose(X @ (M @ X.T), np.eye(20), atol=1e-7)


def test_extreme_stiffness_ratios():
    f = column(20, EI=1.0, EA=1e12, GJ=1e6, ratio=1e4).fix(0)
    m = f.build()
    np.testing.assert_allclose(m.modes(6).freq[:3], np.array([1.8751040687, 4.6940911330, 7.8547574382])**2 / (2 * np.pi), rtol=1e-3)


def test_self_weight_softening_matches_pybmodes():
    pytest.importorskip("pybmodes")
    from gradframe import bmodes
    from pybmodes.models import Tower
    from test_pybmodes import DECKS
    p = next(p for p in DECKS if p.stem == "01_nrel5mw_land_tower")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = np.array(Tower.from_bmi(p).run(4).frequencies)
        ref = np.array(Tower.from_bmi(p).run(4, gravity=9.81).frequencies)
    plain = bmodes.read(p).model(rotary_inertia=False, legacy_tip_mass=True).modes(4).freq
    heavy = bmodes.read(p).model(rotary_inertia=False, legacy_tip_mass=True, gravity=9.81).modes(4).freq
    assert np.all(ref < base)
    np.testing.assert_allclose(heavy / plain, ref / base, rtol=2e-3)
