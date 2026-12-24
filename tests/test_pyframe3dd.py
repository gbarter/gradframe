"""Comparison with pyFrame3DD, used as an independent reference."""
import contextlib
import io
import pathlib
import runpy

import numpy as np
import pytest

pyframe3dd = pytest.importorskip("pyframe3dd")
from frame3dd_bridge import from_pyframe3dd  # noqa: E402
from pyframe3dd import ElementData, NodeData, Options, ReactionData, StaticLoadCase  # noqa: E402

EXB = pathlib.Path(pyframe3dd.__file__).parents[1] / "examples" / "exB.py"
DISP = ("dx", "dy", "dz", "dxrot", "dyrot", "dzrot")
REAC = ("Fx", "Fy", "Fz", "Mxx", "Myy", "Mzz")
END = ("Nx", "Vy", "Vz", "Txx", "Myy", "Mzz")


def close(a, b, tol, what=""):
    """Agreement relative to the largest translation/force and rotation/moment."""
    a, b = np.asarray(a), np.asarray(b)
    for s in (slice(0, 3), slice(3, 6)):
        scale = np.abs(b[..., s]).max()
        err = np.abs(a[..., s] - b[..., s]).max()
        assert err <= tol * max(scale, 1e-30), (what, s, err / scale)


def exb(geom):
    if not EXB.exists():
        pytest.skip("pyFrame3DD examples are not installed")
    with contextlib.redirect_stdout(io.StringIO()):
        p = runpy.run_path(str(EXB))["frame"]
    p.options = p.options._replace(geom=geom)
    p.c_other.geom = geom
    return p


def compare(p, tol, modes=0, mode_tol=1e-3, skip=()):
    ref = p.run()
    m = from_pyframe3dd(p).build()
    for i in range(m.n_cases):
        s = m.static(i)
        close(s.disp, np.stack([getattr(ref[0], k)[i] for k in DISP], 1), tol, ("disp", i))
        at = np.array(p.reactions.node) - 1
        held = m.fixed[at]  # Frame3DD reports no reaction where a support is a spring
        close(s.reactions[at] * held, np.stack([getattr(ref[2], k)[i] for k in REAC], 1) * held, tol, ("reactions", i))
        F = np.stack([getattr(ref[1], k)[i] for k in END], 1).reshape(-1, 12)
        keep = [e for e in range(m.n_elem) if (i, e) not in skip]
        close(s.end_forces[keep].reshape(-1, 6), F[keep].reshape(-1, 6), tol, ("end forces", i))
    np.testing.assert_allclose(m.mass, ref[4].total_mass, rtol=1e-6)
    if modes:
        q = m.modes(modes, case=m.n_cases - 1)  # Frame3DD uses the last load case
        np.testing.assert_allclose(q.freq, ref[5].freq[:modes], rtol=mode_tol)
    return m, ref


def test_example_b_linear():
    compare(exb(0), 2e-5, modes=6)


def test_example_b_geometric():
    """Case 0 only.  The other cases bend the members so much that the shortening due to
    bending matters; Frame3DD leaves it out, while gradframe and GXBeam include it."""
    p = exb(1)
    del p.loadCases[1:]
    compare(p, 5e-3, modes=6)


def tower(geom, n=20, top=3.0e5, soft=False):
    """Tapered steel tower with a lumped top mass, wind load and self weight (SI units)."""
    z = np.linspace(0, 90.0, n + 1)
    i = np.arange(1, n + 2)
    zm = 0.5 * (z[1:] + z[:-1]) / 90
    D, t = 6 - 2 * zm, 0.035 - 0.015 * zm
    A, I = np.pi * D * t, np.pi * D**3 * t / 8
    o = np.ones(n)
    K = [np.array([v]) for v in ((3e9, 3e9, 5e10, 2e11, 2e11, 9e10) if soft else (1.0,) * 6)]
    p = pyframe3dd.Frame(NodeData(i, 0 * z, 0 * z, z, 0 * z), ReactionData(np.array([1]), *K, rigid=1),
                         ElementData(i[:-1], i[:-1], i[1:], A, A / 2, A / 2, 2 * I, I, I, 2.1e11 * o, 8.08e10 * o, 0 * o, 7850.0 * o),
                         Options(1, geom, 5.0))
    lc = StaticLoadCase(0.0, 0.0, -9.81)
    lc.changePointLoads(np.array([n + 1]), *[np.array([v]) for v in (8e5, 2e4, 0.0, 1e5, 4e6, 2e6)])
    p.addLoadCase(lc)
    p.changeExtraNodeMass(np.array([n + 1]), np.array([top]), *[np.array([v]) for v in (4e7, 2e7, 2e7, 0, 0, 0.0)],
                          *[np.array([0.0])] * 3, True)
    p.enableDynamics(8, 1, 0, 1e-9, 0.0)
    return p


@pytest.mark.parametrize("soft", [False, True])
def test_tower_linear(soft):
    compare(tower(0, soft=soft), 1e-5, modes=8)


@pytest.mark.parametrize("soft", [False, True])
def test_tower_geometric(soft):
    """Frame3DD uses one axial force per element and leaves out shortening, so the gap
    shrinks with the mesh to a small constant.  GXBeam agrees with gradframe here."""
    gap = []
    for n in (20, 40, 80):
        m, ref = compare(tower(1, n=n, soft=soft), 6e-3, modes=8)
        gap.append(abs(m.static().disp[-1, 0] / ref[0].dx[0, -1] - 1))
    assert gap[0] > gap[1] > gap[2] and gap[2] < 1e-3
