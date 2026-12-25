"""Buckling, vibration, prestress and rotation against published or closed-form results."""
import numpy as np
import pytest
from helpers import STEEL, kitchen_sink, section_mass

from gradframe import Frame, mac, track_modes, tube
from gradframe.modes import RIGID

BL = np.array([1.8751040687, 4.6940911330, 7.8547574382])  # clamped-free
FF = np.array([4.7300407449, 7.8532046241, 10.995607838])  # free-free


def column(n, L=1.0, EI=1.0, m=1.0, ratio=1.0, EA=1e7, GJ=10.0, inertia=1e-9, axis=2, **kw):
    """Slender uniform beam along an axis.  ratio = stiffness about the second bending axis."""
    x = np.zeros((n + 1, 3))
    x[:, axis] = np.linspace(0, L, n + 1)
    f = Frame.line(x, shear=False, **kw)
    K = np.diag([EA, EA, EA, GJ, EI, EI * ratio])
    M = np.diag([m, m, m, 2 * inertia, inertia, inertia])
    return f.set_section_matrices(K, M)


@pytest.mark.parametrize("ends,factor", [("fixed-free", 0.25), ("pinned", 1.0), ("fixed-pinned", 2.045748), ("fixed-fixed", 4.0)])
def test_euler_buckling(ends, factor):
    n = 16
    f = column(n, ratio=3.0)
    f.fix(0) if ends.startswith("fixed") else f.fix(0, ["x", "y", "z", "rz"])
    if ends == "fixed-fixed":
        f.fix(n, ["x", "y", "rx", "ry", "rz"])
    elif ends != "fixed-free":
        f.fix(n, ["x", "y"])
    f.add_case().add_node_force(n, [0, 0, -1.0])
    load, shape = f.build().buckling(2)
    np.testing.assert_allclose(load[0], factor * np.pi**2, rtol=1e-4)
    assert shape.shape == (2, n + 1, 6)


def test_greenhill_self_weight_buckling():
    """Critical weight per length of a clamped column is 7.8373 EI / L^3."""
    f = column(20, ratio=2.0, wagner=False).fix(0)
    f.add_case(gravity=(0, 0, -1.0))
    np.testing.assert_allclose(f.build().buckling(1)[0][0], 7.83735, rtol=1e-4)
    # just below and above that load the prestressed structure is stable, then unstable
    for g, stable in ((7.80, True), (7.88, False)):
        f = column(20, ratio=2.0, wagner=False).fix(0)
        f.add_case(gravity=(0, 0, -g), geometric=True)
        m = f.build()
        assert m.static().stable == stable
        assert (m.modes(2).freq[0] > 0) == stable


def test_lateral_torsional_buckling():
    """Strip bent in its stiff plane: pi sqrt(EI GJ)/L for uniform moment, 4.0126 sqrt(EI GJ)/L^2 for a tip load."""
    n, EI, GJ = 24, 1.0, 0.5
    def strip():
        return column(n, EI=1e5 * EI, ratio=1e-5, GJ=GJ, EA=1e9, wagner=False)
    f = strip().fix(0, ["x", "y", "z", "rz"]).fix(n, ["x", "y", "rz"])
    c = f.add_case()
    c.add_node_force(0, [0, 0, 0], [0, 1.0, 0]).add_node_force(n, [0, 0, 0], [0, -1.0, 0])
    np.testing.assert_allclose(f.build().buckling(1)[0][0], np.pi * np.sqrt(EI * GJ), rtol=2e-3)
    f = strip().fix(0)
    f.add_case().add_node_force(n, [1.0, 0, 0])
    np.testing.assert_allclose(f.build().buckling(1)[0][0], 4.0126 * np.sqrt(EI * GJ), rtol=2e-3)


def test_uniform_beam_frequencies():
    f = column(20, ratio=4.0).fix(0)
    q = f.build().modes(6)
    w = 2 * np.pi * q.freq
    both = np.sort(np.r_[BL**2, 2 * BL**2])[:6]
    np.testing.assert_allclose(w[:5], both[:5], rtol=1e-4)


def test_axial_load_changes_frequency():
    """Simply supported beam: w^2 = w0^2 (1 - P/Pcr)."""
    n, p = 16, np.pi**2
    for ratio in (0.6, -2.0):
        f = column(n, ratio=5.0).fix(0, ["x", "y", "z", "rz"]).fix(n, ["x", "y"])
        f.add_case(geometric=True).add_node_force(n, [0, 0, -ratio * p])
        w = 2 * np.pi * f.build().modes(1).freq[0]
        np.testing.assert_allclose(w, np.pi**2 * np.sqrt(1 - ratio), rtol=1e-4)


# Wright et al. (1982), Table 3a of Bir (2009): rotor speed and first three flap frequencies, rad/s
WRIGHT = np.array([[0, 3.516, 22.035, 61.697], [1, 3.682, 22.181, 61.842], [2, 4.137, 22.615, 62.273],
                   [3, 4.797, 23.320, 62.985], [4, 5.585, 24.273, 63.967], [5, 6.450, 25.446, 65.205],
                   [6, 7.360, 26.809, 66.684], [7, 8.300, 28.334, 68.386], [8, 9.257, 29.995, 70.293],
                   [9, 10.226, 31.771, 72.387], [10, 11.202, 33.640, 74.649], [11, 12.184, 35.589, 77.064],
                   [12, 13.170, 37.603, 79.615]])


def rotor_blade(omega, n=20, tip=0.0):
    f = column(n, L=31.623, EI=1e9, m=100.0, ratio=0.1, EA=1e13, GJ=1e5, inertia=1e-3).fix(0)
    if tip:
        f.add_mass(n, tip)
    f.add_case(omega=(0, omega, 0), geometric=True)  # spin axis y, so flap is along y
    return f.build().set_mode_axes(dir1=(0, 1, 0))


def test_rotating_blade_table():
    for row in WRIGHT:
        q = rotor_blade(row[0]).modes(12)
        flap = 2 * np.pi * q.freq[(q.family == 0)][:3]
        np.testing.assert_allclose(flap, row[1:], atol=1e-3, rtol=2e-5)


# Bir (2010), NREL/CP-500-47953, Table 5: the same blade with a tip mass equal to its own mass
WRIGHT_TIP = np.array([[0, 1.557, 16.25], [1, 1.902, 16.76], [2, 2.670, 18.19], [3, 3.582, 20.35], [4, 4.543, 23.03],
                       [5, 5.522, 26.04], [6, 6.509, 29.29], [7, 7.501, 32.70], [8, 8.495, 36.21], [9, 9.490, 39.80],
                       [10, 10.49, 43.45], [11, 11.48, 47.14], [12, 12.48, 50.86]])


def test_rotating_blade_with_tip_mass_table():
    for row in WRIGHT_TIP:
        q = rotor_blade(row[0], tip=3162.3).modes(12)
        np.testing.assert_allclose(2 * np.pi * q.freq[q.family == 0][:2], row[1:], atol=6e-3, rtol=2e-4)


def test_lag_and_flap_differ_by_spin_softening():
    """For equal stiffness, w_lag^2 = w_flap^2 - Omega^2 exactly."""
    f = column(16, L=31.623, EI=1e8, m=100.0, EA=1e11, GJ=1e5, inertia=1e-4).fix(0)
    f.add_case(omega=(0, 5.0, 0), geometric=True)
    q = f.build().set_mode_axes(dir1=(0, 1, 0)).modes(8)
    w2 = (2 * np.pi * q.freq) ** 2
    np.testing.assert_allclose(w2[q["SS1"]], w2[q["FA1"]] - 25.0, rtol=1e-5)


def test_tip_mass_beam():
    """1 + cos cosh + mu b (cos sinh - sin cosh) = 0."""
    from scipy.optimize import brentq
    for mu in (0.5, 1.0, 5.0):
        b = brentq(lambda x: 1 + np.cos(x) * np.cosh(x) + mu * x * (np.cos(x) * np.sinh(x) - np.sin(x) * np.cosh(x)), 0.3, 1.8)
        f = column(12, ratio=3.0).fix(0).add_mass(12, mu)
        np.testing.assert_allclose(2 * np.pi * f.build().modes(1).freq[0], b**2, rtol=1e-4)


def test_free_free_beam():
    q = column(20, ratio=4.0).build().modes(12)
    assert q.is_rigid[:6].all() and not q.is_rigid[6:].any()
    assert np.abs(q.freq[:6]).max() < 1e-3 * q.freq[6]
    np.testing.assert_allclose(2 * np.pi * q.freq[6], FF[0]**2, rtol=1e-4)


def test_torsion_and_axial_frequencies():
    n = 40
    f = column(n, EI=1e6, EA=100.0, GJ=2.0, inertia=0.05, m=1.0).fix(0)
    q = f.build().modes(6)
    np.testing.assert_allclose(q.freq[q["torsion1"]], np.sqrt(2.0 / 0.1) / 4, rtol=1e-3)
    np.testing.assert_allclose(q.freq[q["axial1"]], np.sqrt(100.0) / 4, rtol=1e-3)


@pytest.mark.parametrize("general", [False, True])
def test_results_do_not_depend_on_orientation(general):
    """Rotate structure, loads, spin and supports together."""
    from scipy.spatial.transform import Rotation
    Q = Rotation.from_rotvec([0.4, -0.7, 0.9]).as_matrix()
    base = kitchen_sink(general, True, symmetric_support=True)
    a = base.build()
    f = kitchen_sink(general, True, symmetric_support=True)
    f.xyz, f.ref = f.xyz @ Q.T, f.ref @ Q.T
    f.end_offset = np.c_[f.end_offset[:, :3] @ Q.T, f.end_offset[:, 3:] @ Q.T]
    f.fixed[4] = [True, True, True, False, False, False]  # full pin: independent of axes
    B = np.kron(np.eye(2), Q)
    n, p = f._mass[0]
    I = np.array([[p[4], p[7], p[8]], [p[7], p[5], p[9]], [p[8], p[9], p[6]]])
    I = Q @ I @ Q.T
    f._mass[0] = (n, np.r_[p[0], Q @ p[1:4], I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])
    n, p = f._matrix[0]
    f._matrix[0] = (n, np.r_[Q @ p[:3], (B @ p[3:39].reshape(6, 6) @ B.T).ravel(), (B @ p[39:].reshape(6, 6) @ B.T).ravel()])
    f.foundation = np.ones((4, 6)) * np.repeat(f.foundation[:, :1], 6, 1)  # isotropic soil
    base.foundation = f.foundation.copy()
    a = base.build()
    c = f.cases[0]
    c.gravity, c.omega, c.origin = Q @ c.gravity, Q @ c.omega, Q @ c.origin
    c.node_force, c.node_disp = c.node_force @ B.T, c.node_disp @ B.T
    c._dist = [(e, g, np.r_[p[:2], Q @ p[2:5], Q @ p[5:8]] if g else p) for e, g, p in c._dist]
    c._point = [(e, g, np.r_[p[:1], Q @ p[1:4], Q @ p[4:7]] if g else p) for e, g, p in c._point]
    c._arm = [(n, np.r_[Q @ p[:3], Q @ p[3:]]) for n, p in c._arm]
    b = f.build()
    np.testing.assert_allclose(b.static().disp, a.static().disp @ B.T, atol=1e-8 * np.abs(a.static().disp).max())
    np.testing.assert_allclose(b.modes(6).freq, a.modes(6).freq, rtol=1e-7)


def test_nonsymmetric_support_modes():
    """Left and right vectors satisfy their own eigenproblems and are biorthogonal."""
    f = kitchen_sink(False, True)
    m = f.build()
    q = m.modes(5)
    K, M = m._m.stiffness(0), m._m.mass_matrix(0)
    free = np.flatnonzero(~m.fixed.ravel())
    K, M = np.asarray(K.todense())[np.ix_(free, free)], np.asarray(M.todense())[np.ix_(free, free)]
    X, Y = q.shapes.reshape(5, -1)[:, free], q.left_shapes.reshape(5, -1)[:, free]
    for i, lam in enumerate(q.eigenvalues):
        assert np.linalg.norm(K @ X[i] - lam * M @ X[i]) < 1e-7 * np.linalg.norm(K @ X[i])
        assert np.linalg.norm(K.T @ Y[i] - lam * M.T @ Y[i]) < 1e-7 * np.linalg.norm(K.T @ Y[i])
    np.testing.assert_allclose(Y @ M @ X.T, np.eye(5), atol=1e-7)


def test_mass_offset_couples_bending_and_torsion():
    """A section mass offset matches point masses carried on rigid offsets."""
    n, L, e = 40, 10.0, 0.3
    K = np.diag([1e9, 1e9, 1e9, 2e6, 4e6, 9e6])
    a = column(n, L=L).set_section_matrices(K, section_mass(50.0, e, 0.0, 1.0, 2.0)).fix(0)
    b = column(n, L=L).set_section_matrices(K, section_mass(1e-6, 0, 0, 1e-8, 1e-8)).fix(0)
    y = a.build()._m  # noqa: F841
    h = L / n
    for i in range(n + 1):
        w = h * (0.5 if i in (0, n) else 1.0)
        off = np.cross(a.ref[0], [0, 0, 1.0])  # local y
        J = np.diag([1.0, 1.0, 3.0]) + np.diag([1.0, 0, 0]) * 0
        J = np.outer(off, off) * 1.0 + np.outer(np.cross([0, 0, 1.0], off), np.cross([0, 0, 1.0], off)) * 2.0 + np.diag([0, 0, 3.0])
        b.add_mass(i, 50.0 * w, cg=e * off, inertia=w * np.array([J[0, 0], J[1, 1], J[2, 2], 0, 0, 0]))
    np.testing.assert_allclose(a.build().modes(6).freq, b.build().modes(6).freq, rtol=3e-3)


def test_mode_tracking_through_a_crossing():
    """Flap 2 and lag 1 swap order as the stiffness ratio grows; tracking follows the shapes."""
    def model(r):
        return column(12, ratio=r).fix(0).build()
    r0, r1 = 35.0, 45.0  # crossing where sqrt(r) = 22.03/3.516, r = 39.3
    a, b = model(r0).modes(4), model(r1).modes(4)
    order, score = track_modes(a, b)
    assert list(order[:3]) == [0, 2, 1] and score[:3].min() > 0.99
    np.testing.assert_allclose(np.diag(mac(a, a)), 1.0, atol=1e-9)


def test_symmetric_tower_pairs_are_aligned():
    z = np.linspace(0, 80, 11)
    f = Frame.line(np.c_[0 * z, 0 * z, z]).set_sections(**tube(5.0, 0.03, **STEEL)).fix(0)
    m = f.build().set_mode_axes(dir1=(np.cos(0.6), np.sin(0.6), 0))
    q = m.modes(6)
    assert q.purity.min() > 0.999
    i = q["FA1"]
    d = q.shapes[i, -1, :2] / np.linalg.norm(q.shapes[i, -1, :2])
    np.testing.assert_allclose(np.abs(d), [np.cos(0.6), np.sin(0.6)], atol=1e-6)


def test_floating_body_names():
    """Rigid floater with uncoupled restoring: each motion at sqrt(k/m)."""
    f = column(4, L=10.0, EI=1e12, EA=1e13, GJ=1e12, m=1e-3, inertia=1e-3)
    m, k = np.array([2e6, 2e6, 3e6, 4e8, 5e8, 6e8]), np.array([1e5, 2e5, 9e5, 5e8, 9e8, 3e8])
    f.add_node_matrix(0, K=k, M=m)
    q = f.build().modes(6)
    w = dict(zip(q.labels, 2 * np.pi * q.freq))
    for name, a, b in zip(RIGID, k, m):
        np.testing.assert_allclose(w[name], np.sqrt(a / b), rtol=1e-4)


def test_messages():
    with pytest.raises(ValueError, match="zero length"):
        Frame([[0, 0, 0], [0, 0, 0]], [[0, 1]])
    with pytest.raises(ValueError, match="section properties"):
        Frame([[0, 0, 0], [1, 0, 0]], [[0, 1]]).build()
    f = column(4)
    f.add_case().add_node_force(4, [1.0, 0, 0])
    with pytest.raises(RuntimeError):
        f.build().static()  # no supports


def offset_top_mass(offset, soil=None, n=24):
    """Tower with a heavy top mass beside its axis, which couples side-side bending with torsion."""
    z = np.linspace(0, 145.0, n + 1)
    f = Frame.line(np.c_[0 * z, 0 * z, z])
    s = (z[1:] + z[:-1]) / 290
    f.set_sections(**tube(10 - 3.5 * s, 0.05 - 0.025 * s, 2e11, 7.93e10, 7800.0))
    f.add_mass(n, 1.0e6, cg=(offset, 0, 4.0), inertia=(1.0e8, 1.0e8, 9.0e7, 0, 0, 0))
    if soil is None:
        f.fix(0)
    else:
        f.add_node_matrix(0, K=np.diag([soil, soil, 1e12, 2e3 * soil, 2e3 * soil, 1e12]))
    f.add_case()
    return f


def test_second_side_side_mode_with_torsion():
    """Some torsion in the second bending mode is no reason to take the third one."""
    q = offset_top_mass(-6.0).build().modes(12)
    ss = np.flatnonzero(q.family == 1)
    assert 0.1 < q.family_energy[ss[1], 2] < 0.3
    fits = q.elastodyn("tower")
    assert [fits["TwSSM1Sh"].mode, fits["TwSSM2Sh"].mode] == ss[:2].tolist()


def test_fits():
    q = offset_top_mass(-5.0).build().modes(8)
    with pytest.raises(ValueError, match="request more modes"):
        q.fits(0, 6)
    short = q.fits(0, 6, strict=False)
    assert 2 <= len(short) < 6
    for family in range(3):
        for fit in q.fits(family, 1):
            assert abs(fit.coeffs.sum() - 1) < 1e-12
    # twist relative to the base
    m = q["torsion1"]
    s = np.linspace(0, 1, 25)
    y = (s[:, None] ** np.arange(2, 7)) @ q.polynomial(m).coeffs
    twist = q.shapes[m, :, 5] / q.shapes[m, -1, 5]
    assert np.sqrt(np.mean((y - twist) ** 2)) < 0.12


def test_fits_with_soft_soil():
    """The first modes on soft soil bend the soil more than the tower, but are tower modes nevertheless."""
    q = offset_top_mass(-5.0, soil=1e7).build().modes(10)
    first = np.flatnonzero(q.family == 0)[0]
    assert q.is_rigid[first]
    assert q.fits(0, 1, supports=True)[0].mode == first
    assert q.fits(0, 1)[0].mode != first
