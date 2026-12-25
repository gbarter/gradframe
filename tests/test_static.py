"""Static analysis against closed-form results and equilibrium."""
import numpy as np
import pytest
from helpers import STEEL, kitchen_sink

from gradframe import Frame, tube

L, E, G = 10.0, 2.0e11, 8.0e10
P = dict(A=0.02, Asy=0.011, Asz=0.013, J=3e-4, Iy=1.2e-4, Iz=2.0e-4, E=E, G=G, rho=7800.0)
EIy, EIz, GAy, GAz = E * P["Iy"], E * P["Iz"], G * P["Asy"], G * P["Asz"]


def beam(n=1, **kw):
    f = Frame.line(np.c_[np.linspace(0, L, n + 1), np.zeros(n + 1), np.zeros(n + 1)], **kw)
    f.set_sections(**P)
    return f


@pytest.mark.parametrize("n", [1, 3])
@pytest.mark.parametrize("shear", [True, False])
def test_cantilever_tip_loads(n, shear):
    f = beam(n, shear=shear).fix(0)
    f.add_case().add_node_force(n, [1e4, 2e3, -3e3], [500.0, 700.0, -900.0])
    s = f.build().static()
    k = float(shear)
    u = s.disp[n]
    np.testing.assert_allclose(u[0], 1e4 * L / (E * P["A"]), rtol=1e-10)
    np.testing.assert_allclose(u[1], 2e3 * L**3 / (3 * EIz) + k * 2e3 * L / GAy - 900 * L**2 / (2 * EIz), rtol=1e-10)
    np.testing.assert_allclose(u[2], -3e3 * L**3 / (3 * EIy) - k * 3e3 * L / GAz - 700 * L**2 / (2 * EIy), rtol=1e-10)
    np.testing.assert_allclose(u[3], 500 * L / (G * P["J"]), rtol=1e-10)
    np.testing.assert_allclose(u[4], 3e3 * L**2 / (2 * EIy) + 700 * L / EIy, rtol=1e-10)
    np.testing.assert_allclose(u[5], 2e3 * L**2 / (2 * EIz) - 900 * L / EIz, rtol=1e-10)
    np.testing.assert_allclose(s.reactions[0], [-1e4, -2e3, 3e3, -500, -700 - 3e3 * L, 900 - 2e3 * L], rtol=1e-9)


@pytest.mark.parametrize("n", [1, 4])
def test_distributed_loads(n):
    """Uniform load on simply supported and clamped beams; triangular load on a cantilever."""
    w = -1500.0
    f = beam(n).fix(0, ["x", "y", "z", "rx"]).fix(n, ["y", "z"])
    c = f.add_case()
    for e in range(n):
        c.add_dist_load(e, [0, 0, w])
    m = f.build(stations=np.linspace(0, 1, 5))
    s = m.static()
    x = (np.arange(n)[:, None] + m.stations) * L / n
    np.testing.assert_allclose(s.section_disp[:, :, 2], w * x * (L**3 - 2 * L * x**2 + x**3) / (24 * EIy)
                               + w * x * (L - x) / (2 * GAz), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(np.abs(s.section_forces[:, :, 4]), np.abs(w * x * (L - x) / 2), rtol=1e-9, atol=1e-6)

    f = beam(n).fix(0).fix(n)
    c = f.add_case()
    for e in range(n):
        c.add_dist_load(e, [0, w, 0])
    s = f.build().static()
    np.testing.assert_allclose(s.reactions[0], [0, -w * L / 2, 0, 0, 0, -w * L**2 / 12], rtol=1e-9, atol=1e-6)

    f = beam(n, shear=False).fix(0)
    c = f.add_case()
    for e in range(n):
        c.add_dist_load(e, [0, w * (1 - e / n), 0], [0, w * (1 - (e + 1) / n), 0])
    s = f.build().static()
    np.testing.assert_allclose(s.disp[n, 1], w * L**4 / (30 * EIz), rtol=1e-9)


def test_partial_load_equals_split_beam():
    """Loads and points inside one element match a mesh with nodes at the load edges."""
    a, b, c = 0.15, 0.55, 0.8
    w1, w2, F, M = [200, -900, 400], [-300, 700, 1200], [500, 800, -600], [90, -200, 300]
    one = beam().fix(0).fix(1, ["y", "z"])
    one.add_case(gravity=(0, 0, -9.81)).add_dist_load(0, w1, w2, a, b).add_point_load(0, c, F, M)
    s1 = one.build(stations=(0, 0.3, c - 1e-9, 1)).static()
    x = np.array([0, a, b, c, 1]) * L
    many = Frame.line(np.c_[x, 0 * x, 0 * x]).set_sections(**P).fix(0).fix(4, ["y", "z"])
    many.add_case(gravity=(0, 0, -9.81)).add_dist_load(1, w1, w2).add_node_force(3, F, M)
    s4 = many.build(stations=(0, (0.3 - a) / (b - a), 1)).static()
    np.testing.assert_allclose(s1.disp[1], s4.disp[4], rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(s1.reactions[[0, 1]], s4.reactions[[0, 4]], rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(s1.section_disp[0, 1], s4.section_disp[1, 1], rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(s1.section_forces[0, 1], s4.section_forces[1, 1], rtol=1e-8, atol=1e-5)
    np.testing.assert_allclose(s1.section_forces[0, 2], s4.section_forces[2, 2], rtol=1e-6, atol=1e-2)


def test_thermal():
    al = 1.2e-5
    f = beam().fix(0)
    f.add_case().add_temperature(0, al, 30.0, 8.0, -6.0, hy=0.4, hz=0.5)
    s = f.build().static()
    ky, kz = -al * 6.0 / 0.5, -al * 8.0 / 0.4  # curvatures about local y and z
    np.testing.assert_allclose(s.disp[1], [al * 30 * L, kz * L**2 / 2, -ky * L**2 / 2, 0, ky * L, kz * L], rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(s.end_forces, 0, atol=1e-6)  # free expansion is stress free
    f = beam().fix(0).fix(1)
    f.add_case().add_temperature(0, al, 30.0)
    np.testing.assert_allclose(f.build().static().reactions[0, 0], E * P["A"] * al * 30, rtol=1e-10)


def test_prescribed_displacement():
    f = beam(shear=False).fix(0).fix(1)
    f.add_case().prescribe(1, "y", 0.02)
    s = f.build().static()
    np.testing.assert_allclose(s.reactions[1, [1, 5]], [12 * EIz * 0.02 / L**3, -6 * EIz * 0.02 / L**2], rtol=1e-10)


def test_elastic_supports():
    f = beam(2).fix(0)
    f.add_node_matrix(2, K=[0, 3e5, 0, 0, 0, 0])
    f.add_case().add_node_force(2, [0, 1e4, 0])
    s = f.build().static()
    kb = 1 / (L**3 / (3 * EIz) + L / GAy)
    np.testing.assert_allclose(s.disp[2, 1], 1e4 / (kb + 3e5), rtol=1e-10)
    np.testing.assert_allclose(s.reactions[2, 1], -3e5 * s.disp[2, 1], rtol=1e-9)
    # long beam on a Winkler foundation: tip load on a free end
    n, k, W = 60, 2e6, 1e4
    f = Frame.line(np.c_[np.linspace(0, 40, n + 1), np.zeros((n + 1, 2))], shear=False).set_sections(**P)
    f.fix(0, ["x", "rx"])
    f.foundation = np.tile([0, k, k, 0, 0, 0.0], (n, 1))
    f.add_case().add_node_force(0, [0, W, 0])
    b = (k / (4 * EIz)) ** 0.25
    np.testing.assert_allclose(f.build().static().disp[0, 1], 2 * W * b / k, rtol=2e-3)


def test_foundation_that_varies_within_elements():
    """A rigid beam on springs that grow along it, and a flexible one against a fine mesh of constant springs."""
    q = dict(P, E=P["E"] * 1e6)
    f = Frame.line([[0, 0, 0], [L, 0, 0]], shear=False).set_sections(**q).fix(0, ["x", "rx"])
    k1, k2, W = 1e4, 5e4, 1e3
    f.foundation = np.array([[[0, k1, k1, 0, 0, 0], [0, k2, k2, 0, 0, 0.0]]])
    f.add_case().add_node_force(0, [0, W, 0])
    d = k2 - k1  # v = a + b s: equilibrium of forces and moments about the start
    a, b = np.linalg.solve(L * np.array([[k1 + d / 2, k1 / 2 + d / 3], [k1 / 2 + d / 3, k1 / 3 + d / 4]]), [W, 0])
    np.testing.assert_allclose(f.build().static().disp[:, 1], [a, a + b], rtol=1e-5)

    tip = []
    for n, linear in ((4, True), (8, True), (800, False)):
        s = np.linspace(0, 1, n + 1)
        f = Frame.line(np.c_[40 * s, np.zeros((n + 1, 2))], shear=False).set_sections(**P).fix(0, ["x", "rx"])
        k = np.array([0, 4e5, 4e5, 0, 0, 0])
        f.foundation = np.stack((np.outer(s[:-1], k), np.outer(s[1:], k)), 1) if linear else np.outer((s[:-1] + s[1:]) / 2, k)
        f.add_case().add_node_force(0, [0, W, 0])
        tip.append(f.build().static().disp[0, 1])
    error = np.abs(np.array(tip[:2]) / tip[2] - 1)
    assert error[0] < 0.02 and error[1] < error[0] / 8  # fourth order in the element length


def test_equal_values_at_both_ends_are_a_constant_foundation():
    f, g = kitchen_sink(True, True), kitchen_sink(True, True)
    g.foundation = np.stack((g.foundation, g.foundation), axis=1)
    a, b = f.build(stations=(0.0, 0.4, 1.0)), g.build(stations=(0.0, 0.4, 1.0))
    np.testing.assert_allclose(b.static().disp, a.static().disp, rtol=1e-12)
    np.testing.assert_allclose(b.modes(6).freq, a.modes(6).freq, rtol=1e-12)


@pytest.mark.parametrize("general", [False, True])
def test_nodal_equilibrium(general):
    """Element end forces, reactions, nodal loads and node masses balance at every node."""
    f = kitchen_sink(general, False)
    m = f.build()
    s, c = m.static(), f.cases[0]
    om = c.omega
    S = np.array([[0, -om[2], om[1]], [om[2], 0, -om[0]], [-om[1], om[0], 0]])
    res = -s.reactions[:, :3] - c.node_force[:, :3]
    for e, (a, b) in enumerate(m.conn):
        T = local_axes(f, e)
        res[a] += T.T @ s.end_forces[e, 0:3]
        res[b] += T.T @ s.end_forces[e, 6:9]
    res[3] -= node_mass_force(f, c, S)
    for node, p in c._arm:
        res[node] -= p[3:]
    assert np.abs(res).max() < 1e-9 * np.abs(s.reactions).max()


def local_axes(f, e):
    a, b = f.beam_ends(e)
    d = (b - a)[0]
    x = d / np.linalg.norm(d)
    y = np.cross(f.ref[e], x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    c, s = np.cos(f.roll[e]), np.sin(f.roll[e])
    return np.array([x, c * y + s * z, -s * y + c * z])


def node_mass_force(f, c, S):
    node, p = f._mass[0]
    return p[0] * (c.gravity - S @ S @ (f.xyz[node] + p[1:4] - c.origin))


def test_global_equilibrium():
    """Total force and moment about the origin vanish for a free-standing frame."""
    rng = np.random.default_rng(3)
    xyz = np.array([[0, 0, 0], [0, 0, 5.0], [4, 1, 6.0], [4, 0, 0.5]])
    f = Frame(xyz, [[0, 1], [1, 2], [2, 3], [0, 2]]).set_sections(**tube(0.5, 0.02, **STEEL), roll=0.3)
    f.fix(0).fix(3, ["x", "y", "z"])
    f.add_mass(2, 300.0, cg=(0.3, -0.2, 0.4), inertia=(10, 20, 30))
    g = np.array([0.4, -1.0, -9.81])
    c = f.add_case(gravity=g)
    F = rng.uniform(-1e4, 1e4, (4, 6))
    for i in range(4):
        c.add_node_force(i, F[i, :3], F[i, 3:])
    c.add_dist_load(1, [300, -200, 100])
    c.add_point_load(3, 0.4, [100, 900, -300], [20, 50, -70])
    m = f.build()
    r = m.static().reactions
    w = np.array([300, -200, 100]) * np.linalg.norm(xyz[2] - xyz[1])
    q = xyz[0] + 0.4 * (xyz[2] - xyz[0])
    force = r[:, :3].sum(0) + F[:, :3].sum(0) + m.mass * g + w + [100, 900, -300]
    moment = ((r[:, 3:] + F[:, 3:]).sum(0) + np.cross(xyz, r[:, :3] + F[:, :3]).sum(0) + np.cross(m.cg, m.mass * g)
              + np.cross(0.5 * (xyz[1] + xyz[2]), w) + np.cross(q, [100, 900, -300]) + [20, 50, -70])
    np.testing.assert_allclose(force, 0, atol=1e-7 * np.abs(r).max())
    np.testing.assert_allclose(moment, 0, atol=1e-6 * np.abs(r).max())


def test_beam_column_amplification():
    """Midspan deflection of an axially loaded beam: secant formula of a beam whose length
    changes by the factor s = 1 - P/EA,  EI w'''' + s P w'' = s^2 q."""
    n, w = 16, 200.0
    Pcr = np.pi**2 * EIy / L**2
    for ratio in (0.5, -0.8):
        f = beam(n, shear=False).fix(0, ["x", "y", "z", "rx"]).fix(n, ["y", "z"])
        c = f.add_case(geometric=True)
        c.add_node_force(n, [-ratio * Pcr, 0, 0])
        for e in range(n):
            c.add_dist_load(e, [0, 0, w])
        got = f.build().static().disp[n // 2, 2]
        s = 1 - ratio * Pcr / (E * P["A"])
        k = np.sqrt(complex(s * ratio * Pcr / EIy))
        h = k * L / 2
        exact = (s**2 * w / (EIy * k**4) * (1 / np.cos(h) - 1 - h**2 / 2)).real
        np.testing.assert_allclose(got, exact, rtol=1e-5)


@pytest.mark.parametrize("load, u, v, slope", [(1, 0.05643, 0.30172, 0.46135), (5, 0.38763, 0.71379, 1.21537),
                                               (10, 0.55500, 0.81061, 1.43029)])
def test_elastica(load, u, v, slope):
    """Cantilever with a tip force, bent by up to 80% of its length (Mattiasson, 1981)."""
    n = 16
    x = np.linspace(0, 1, n + 1)
    f = Frame.line(np.c_[x, 0 * x, 0 * x], shear=False).fix(0)
    f.set_sections(A=1e6, Asy=1.0, Asz=1.0, J=1.0, Iy=1.0, Iz=1.0, E=1.0, G=1.0, rho=1.0)
    f.add_case(geometric=True).add_node_force(n, [0, load, 0])
    np.testing.assert_allclose(f.build().static().disp[-1, [0, 1, 5]], [-u, v, slope], rtol=1e-4)


def test_beam_rolled_up_by_an_end_moment():
    """A pure moment bends the beam to a circular arc, here in a slanted plane."""
    n, a, T = 16, 3.0, np.linalg.qr(np.array([[1.0, 2, 0.5], [0.3, 1, -1], [0.2, 0.4, 2]]))[0].T
    x = np.linspace(0, 1, n + 1)
    f = Frame(x[:, None] * T[0], np.c_[:n, 1:n + 1], shear=False).fix(0)
    f.set_sections(A=1e6, Asy=1.0, Asz=1.0, J=1.0, Iy=1.0, Iz=1.0, E=1.0, G=1.0, rho=1.0)
    axis = np.cross(T[0], T[1])
    f.add_case(geometric=True).add_node_force(n, [0, 0, 0], a * axis)
    d = f.build().static().disp[-1]
    exact = (np.sin(a) / a - 1) * T[0] + (1 - np.cos(a)) / a * T[1]
    np.testing.assert_allclose(d, np.r_[exact, a * axis], atol=2e-5)
