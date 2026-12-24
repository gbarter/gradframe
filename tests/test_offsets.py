"""Rigid end offsets and node radii."""
import numpy as np
import pytest
from gxbeam_cases import braced_frame, explicit_links
from helpers import STEEL, kitchen_sink

from gradframe import Frame, sections, tube

P = tube(0.5, 0.02, **STEEL)
EI, GA = P["E"] * P["Iy"], P["G"] * P["Asy"]


def test_cantilever_with_radii():
    """Flexible length L - r1 - r2 between two rigid ends."""
    L, r1, r2, F = 10.0, 1.5, 0.8, 1e4
    f = Frame([[0, 0, 0], [L, 0, 0]], [[0, 1]]).set_sections(**{**P, "rho": 0.0}).fix(0)
    f.set_node_radius(0, r1).set_node_radius(1, r2)
    f.add_case().add_node_force(1, [0, F, 0])
    s = f.build().static()
    # clamped beam of length a, loaded by F at its end and by the moment F r2
    a = L - r1 - r2
    y = F * a**3 / (3 * EI) + F * a / GA + F * r2 * a**2 / (2 * EI)
    th = F * a**2 / (2 * EI) + F * r2 * a / EI
    np.testing.assert_allclose(s.disp[1, [1, 5]], [y + th * r2, th], rtol=1e-9)
    np.testing.assert_allclose(s.reactions[0, [1, 5]], [-F, -F * L], rtol=1e-9)
    np.testing.assert_allclose(s.end_forces[0, [5, 11]], [-F * (L - r1), F * r2], rtol=1e-9)


def test_eccentric_axial_load():
    """A beam hung below its nodes bends under axial load: M = N e."""
    L, e, N = 8.0, 0.3, 1e5
    f = Frame([[0, 0, 0], [L, 0, 0]], [[0, 1]]).set_sections(**{**P, "rho": 0.0}).fix(0)
    f.set_end_offset(0, start=[0, 0, -e], end=[0, 0, -e])
    f.add_case().add_node_force(1, [N, 0, 0])
    u = f.build().static().disp[1]
    k = N * e / EI  # curvature
    np.testing.assert_allclose(u[4], k * L, rtol=1e-9)
    np.testing.assert_allclose(u[2], -k * L**2 / 2, rtol=1e-9)
    np.testing.assert_allclose(u[0], N * L / (P["E"] * P["A"]) + k * L * e, rtol=1e-9)


@pytest.mark.parametrize("general", [False, True])
@pytest.mark.parametrize("geometric", [False, True])
def test_same_as_explicit_rigid_links(general, geometric):
    """Every feature at once, against very stiff elements in place of the links."""
    f = kitchen_sink(general, geometric)
    a, b = f.build(), explicit_links(f, stiff=1e5).build()
    n = a.n_nodes
    u, v = a.static().disp, b.static().disp[:n]
    np.testing.assert_allclose(u, v, atol=2e-4 * np.abs(v).max())
    r = b.static().reactions[:n]
    np.testing.assert_allclose(a.static().reactions, r, atol=2e-4 * np.abs(r).max())
    np.testing.assert_allclose(a.modes(6).freq, b.modes(6).freq, rtol=3e-4)
    np.testing.assert_allclose([a.mass, *a.cg], [b.mass, *b.cg], rtol=1e-5)


def test_node_radius_against_statics_and_frame3dd():
    """Corner frame with rigid zones at the base and corner, loaded in every direction.

    Frame3DD's own node radius leaves out the lever arm of the rigid zone, so its support
    moments do not balance the load.  Modelled with stiff elements, Frame3DD agrees."""
    X, C = np.array([[0, 0, 0], [0, 0, 6.0], [5.0, 3.0, 6.0]]), np.array([[0, 1], [1, 2]])
    p = dict(A=0.02, Asy=0.011, Asz=0.013, J=3e-4, Iy=1.2e-4, Iz=2e-4)
    F, M = np.array([1e3, 2e3, -3e3]), np.array([400.0, -500.0, 600.0])
    f = Frame(X, C).set_sections(**p, E=2e11, G=8e10, rho=1e-3).fix(0)
    f.set_node_radius(0, 0.7).set_node_radius(1, 0.9)
    f.add_case().add_node_force(2, F, M)
    s = f.build().static()
    need = -np.r_[F, M + np.cross(X[2], F)]
    np.testing.assert_allclose(s.reactions[0], need, rtol=1e-9)

    f3 = pytest.importorskip("pyframe3dd")

    def frame3dd(xyz, conn, radius, factor):
        n, e, o = len(xyz), len(conn), np.ones(len(conn))
        q = f3.Frame(f3.NodeData(np.arange(1, n + 1), *xyz.T, np.array(radius, float)),
                     f3.ReactionData(np.array([1]), *[np.ones(1)] * 6, rigid=1),
                     f3.ElementData(np.arange(1, e + 1), *(conn.T + 1), *(v * np.array(factor) for v in p.values()),
                                    2e11 * o, 8e10 * o, 0 * o, 1e-3 * o), f3.Options(1, 0, 100.0))
        c = f3.StaticLoadCase(0, 0, 0)
        c.changePointLoads(np.array([3]), *np.r_[F, M][:, None])
        q.addLoadCase(c)
        d, _, r, *_ = q.run()
        return (np.array([getattr(d, k)[0, 2] for k in ("dx", "dy", "dz", "dxrot", "dyrot", "dzrot")]),
                np.array([getattr(r, k)[0, 0] for k in ("Fx", "Fy", "Fz", "Mxx", "Myy", "Mzz")]))
    along = (X[2] - X[1]) / np.linalg.norm(X[2] - X[1])
    more = np.vstack([X, [0, 0, 0.7], [0, 0, 5.1], X[1] + 0.9 * along])
    d, r = frame3dd(more, np.array([[0, 3], [3, 4], [4, 1], [1, 5], [5, 2]]), [0] * 6, [1e4, 1, 1e4, 1e4, 1])
    np.testing.assert_allclose(s.disp[2], d, rtol=1e-4)
    np.testing.assert_allclose(r, need, rtol=1e-6)
    _, r = frame3dd(X, C, [0.7, 0.9, 0], [1, 1])
    assert np.abs(r[3:] - need[3:]).max() > 0.1 * np.abs(need).max()


def test_rigid_motion_needs_no_force():
    f = kitchen_sink(True, False)
    f.fixed[:], f._matrix, f.foundation = False, [], None
    m = f.build()
    m.static(check=False)
    K, x = m._m.stiffness(0), m.get("xyz")
    for v, w in (([1.0, -2, 3], [0, 0, 0]), ([0.3, 0.1, -0.2], [0.2, -0.3, 0.5])):
        u = np.c_[np.array(v) + np.cross(w, x), np.tile(np.array(w, float), (len(x), 1))].ravel()
        assert np.linalg.norm(K @ u) < 1e-12 * abs(K).max() * np.linalg.norm(u)


def test_buckling_with_rigid_ends():
    """Clamped-clamped column with rigid ends buckles at 4 pi^2 EI / (flexible length)^2."""
    n, L, r = 16, 10.0, 0.9
    z = np.linspace(0, L, n + 1)
    f = Frame.line(np.c_[0 * z, 0 * z, z], shear=False, wagner=False).set_sections(**P).fix(0).fix(n, ["x", "y", "rx", "ry", "rz"])
    f.set_node_radius(0, r / 2).set_node_radius(n, r / 2)
    f.add_case().add_node_force(n, [0, 0, -1.0])
    np.testing.assert_allclose(f.build().buckling(1)[0][0], 4 * np.pi**2 * EI / (L - r) ** 2, rtol=1e-3)
    # pinned at the far ends of rigid links: tan(k a / 2) = 1 / (k c), with links c and beam a
    from scipy.optimize import brentq
    c, a = 1.2, L - 2.4
    k = brentq(lambda k: k * c * np.sin(k * a / 2) - np.cos(k * a / 2), 1e-3, np.pi / a)
    f = Frame.line(np.c_[0 * z, 0 * z, z], shear=False, wagner=False).set_sections(**P)
    f.fix(0, ["x", "y", "z", "rz"]).fix(n, ["x", "y"])
    f.set_node_radius(0, c).set_node_radius(n, c).space_nodes(range(n))
    np.testing.assert_allclose(np.diff(np.stack(f.beam_ends(), 1)[:, :, 2], axis=1), a / n)
    f.add_case().add_node_force(n, [0, 0, -1.0])
    np.testing.assert_allclose(f.build().buckling(1)[0][0], EI * k**2, rtol=1e-3)


def test_mode_stiffness_is_the_tangent_at_large_joint_rotation():
    f = braced_frame(1.5, k=4)
    m = f.build()
    assert np.abs(m.static().disp[:, 3:]).max() > 0.01
    free = np.flatnonzero(~m.fixed.ravel())
    K = np.asarray(m._m.stiffness(0).todense())[np.ix_(free, free)]
    J = m.jacobian("case0.disp", "case0.node_force")["case0.disp", "case0.node_force"][np.ix_(free, free)]
    np.testing.assert_allclose(K @ J, np.eye(len(free)), atol=1e-7)


def test_radius_follows_the_member_but_offsets_do_not():
    f = Frame([[0, 0, 0], [10.0, 0, 0]], [[0, 1]]).set_sections(**P).set_end_radius(0, start=1.0, end=2.0)
    np.testing.assert_allclose(np.concatenate(f.beam_ends()), [[1, 0, 0], [8, 0, 0]])
    f.xyz[1] = [0, 0, 10.0]
    np.testing.assert_allclose(np.concatenate(f.beam_ends()), [[0, 0, 1], [0, 0, 8]])
    f.set_end_offset(0, start=[0, 0, 0.5])
    np.testing.assert_allclose(np.concatenate(f.beam_ends()), [[0, 0, 1.5], [0, 0, 8]])


def test_node_radius_selects_elements():
    f = Frame([[0, 0, 0], [0, 0, 5.0], [0, 0, 9], [6, 0, 5]], [[0, 1], [1, 2], [3, 1]]).set_sections(**P)
    f.set_node_radius(1, 0.7, elems=[2])
    np.testing.assert_array_equal(f.end_radius, [[0, 0], [0, 0], [0, 0.7]])
    f.set_node_radius(1, 0.2)
    np.testing.assert_array_equal(f.end_radius, [[0, 0.2], [0.2, 0], [0, 0.2]])
    with pytest.raises(ValueError, match="attached"):
        f.set_node_radius(3, 0.2, elems=[0])


def test_too_large_offsets_are_refused():
    f = Frame([[0, 0, 0], [10.0, 0, 0]], [[0, 1]]).set_sections(**P).fix(0)
    f.set_node_radius(0, 4.0).set_node_radius(1, 3.0)
    m = f.build()
    before = m.modes(2).freq
    with pytest.raises(ValueError, match="no flexible length"):
        m.set("end_radius", [[6.0, 5.0]])
    np.testing.assert_allclose(m.modes(2).freq, before)
    f.set_node_radius(0, 7.5)
    with pytest.raises(ValueError, match="no flexible length"):
        f.build()


def test_pontoon_cut_at_the_column_wall():
    """Shorter pontoons are lighter by the steel inside the column, and stiffer."""
    s = sections.box(6.0, 5.0, 0.03, **STEEL)

    def model(r):
        x = np.linspace(0, 50, 9)
        f = Frame.line(np.c_[x, 0 * x, 0 * x]).set_section(s).fix(0).fix(8)
        if r:
            f.set_node_radius(0, r).set_node_radius(8, r)
        return f.build()
    a, b = model(0), model(4.5)
    np.testing.assert_allclose(a.mass - b.mass, 9.0 * s.M[0][0, 0], rtol=1e-9)
    assert b.modes(2).freq[0] > 1.3 * a.modes(2).freq[0]
