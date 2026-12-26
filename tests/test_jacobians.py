"""Every analytic derivative against complex step, and a part of them against fourth-order finite differences."""
import numpy as np
import pytest
from helpers import STEEL, check_jacobian, complex_step, kitchen_sink

from gradframe import Frame, tube


def by_dof(period):
    """Scale each output by the largest value sharing its component (force vs moment...)."""
    def f(y):
        s = np.abs(y.reshape(-1, period)).max(0)
        kind = s.reshape(-1, 3).max(1)
        kind = np.maximum(kind, 0.01 * kind.max(0)).repeat(3)  # avoid 0/0 when a kind is absent
        return np.tile(kind, y.size // period)
    return f


GROUPS = {"case0.disp": by_dof(6), "case0.reactions": by_dof(6), "case0.end_forces": by_dof(6),
          "case0.section_forces": by_dof(6), "case0.section_disp": by_dof(6), "shapes": by_dof(6),
          "freq": lambda y: np.abs(y)}
STATIC = ["case0.disp", "case0.reactions", "case0.end_forces", "case0.section_forces", "case0.section_disp",
          "mass", "cg"]


def static_outputs(m):
    r = m.static()
    return {"case0.disp": r.disp, "case0.reactions": r.reactions, "case0.end_forces": r.end_forces,
            "case0.section_forces": r.section_forces, "case0.section_disp": r.section_disp,
            "mass": np.array([m.mass]), "cg": m.cg}


@pytest.mark.parametrize("general", [False, True])
@pytest.mark.parametrize("geometric", [False, True])
@pytest.mark.parametrize("options", [{}, dict(shear=False), dict(load_stiffness=False, wagner=False)])
def test_static_jacobian(general, geometric, options):
    m = kitchen_sink(general, geometric, options=options).build(stations=(0.0, 0.3, 0.85, 1.0))
    check_jacobian(m, static_outputs, lambda m, n: m.jacobian(STATIC, n), groups=GROUPS)
    if not options:
        check_jacobian(m, static_outputs, lambda m, n: m.jacobian(STATIC, n), tol=1e-7, rel=1e-4, groups=GROUPS)


@pytest.mark.parametrize("geometric", [False, True])
def test_jacobian_with_foundation_that_varies_within_elements(geometric):
    m = kitchen_sink(True, geometric, linear_foundation=True).build(stations=(0.0, 0.3, 1.0))
    assert m.inputs["foundation"] == (4, 2, 6)
    check_jacobian(m, static_outputs, lambda m, n: m.jacobian(STATIC, n), groups=GROUPS)
    m = kitchen_sink(True, geometric, linear_foundation=True).build()
    check_jacobian(m, lambda m: {"freq": m.modes(6).freq}, lambda m, n: (m.modes(6), m.jacobian(["freq"], n))[1], groups=GROUPS)


@pytest.mark.parametrize("general", [False, True])
@pytest.mark.parametrize("geometric", [False, True])
@pytest.mark.parametrize("symmetric", [False, True])
def test_modal_jacobian(general, geometric, symmetric):
    m = kitchen_sink(general, geometric, symmetric_support=symmetric).build()
    nm = 6

    def outputs(m):
        r = m.modes(nm)
        return {"freq": r.freq, "shapes": r.shapes}

    def analytic(m, names):
        r = m.modes(nm)
        assert r.count_ok and r.n_complex == 0
        assert np.min(np.diff(r.freq) / r.freq[1:]) > 1e-3  # well separated, so derivatives exist
        return m.jacobian(["freq", "shapes"], names)

    check_jacobian(m, outputs, analytic, groups=GROUPS)
    if general and not symmetric:
        check_jacobian(m, outputs, analytic, tol=2e-5, rel=1e-4, groups=GROUPS)


def test_lumped_mass_modal_jacobian():
    m = kitchen_sink(True, True, options=dict(lumped_mass=True)).build()
    check_jacobian(m, lambda m: {"freq": m.modes(5).freq},
                   lambda m, n: (m.modes(5), m.jacobian("freq", n))[1], groups=GROUPS)


@pytest.mark.parametrize("general", [False, True])
def test_buckling_jacobian(general):
    m = kitchen_sink(general, False, rotating=False, symmetric_support=True).build()
    for k in ({}, dict(tol=1e-5, rel=1e-4)):
        check_jacobian(m, lambda m: {"buckling": m.buckling(3)[0]},
                       lambda m, n: (m.buckling(3), m.jacobian("buckling", n))[1], groups={"buckling": np.abs}, **k)


def symmetric_tower(n=8, **kw):
    z = np.linspace(0, 90.0, n + 1)
    f = Frame.line(np.c_[0 * z, 0 * z, z], **kw)
    f.fix(0)
    zm = (z[1:] + z[:-1]) / 180.0
    f.set_sections(**tube(6 - 2 * zm, 0.035 - 0.015 * zm, **STEEL))
    f.add_mass(n, 3.5e5, cg=(0, 0, 2.0), inertia=(4e7, 4e7, 2e7))
    f.add_case(gravity=(0, 0, -9.81), geometric=True)
    return f


def test_repeated_modes_have_usable_derivatives():
    """Exact fore-aft/side-side pairs: derivatives exist for inputs that keep the planes apart."""
    m = symmetric_tower().build()
    r = m.modes(6)
    assert {"FA1", "SS1", "FA2", "SS2"} <= set(r.labels)
    assert abs(r.freq[0] / r.freq[1] - 1) < 1e-9
    c = m.mode_coupling("section")["section"] * scale_section(m)
    assert c.max() < 1e-6 * r.eigenvalues.max()

    def outputs(m):  # follow modes by name: a perturbation may reorder a split pair
        r = m.modes(6)
        i = [r[k] for k in ("FA1", "SS1", "FA2", "SS2")]
        return {"freq": r.freq[i], "shapes": r.shapes[i]}

    def analytic(m, names):
        r = m.modes(6)
        i = np.array([r[k] for k in ("FA1", "SS1", "FA2", "SS2")])
        J = m.jacobian(["freq", "shapes"], names)
        n = 6 * m.n_nodes
        rows = (i[:, None] * n + np.arange(n)).ravel()
        return {(o, w): J[o, w][i if o == "freq" else rows] for o, w in J}

    check_jacobian(m, outputs, analytic, names=["section", "case0.gravity"], groups=GROUPS)
    check_jacobian(m, outputs, analytic, names=["section", "case0.gravity"], tol=2e-5, groups=GROUPS,
                   rel=1e-2)  # a small step barely splits the pair and only measures round-off


def scale_section(m):
    return np.abs(m.get("section")).ravel()


def test_coupled_input_is_flagged():
    """A product of inertia mixes the pair, so the shape derivative is reported as undefined."""
    m = symmetric_tower().build()
    r = m.modes(4)
    c = m.mode_coupling("point_mass")["point_mass"]
    ixx, ixy = 4, 7
    assert c[0, ixy] * 4e7 > 1e-3 * r.eigenvalues[0]
    assert c[0, ixx] < 1e-9 * c[0, ixy]


@pytest.mark.parametrize("label", ["FA1", "FA2", "SS1"])
def test_polynomial_jacobian(label):
    m = symmetric_tower(n=12).build()
    m.modes(6)

    def analytic(m, names):
        r = m.modes(6)
        J = r.polynomial_jacobian(r.polynomial(label), names)
        return {("c", n): J[n] for n in names}

    def outputs(m):
        r = m.modes(6)
        return {"c": r.polynomial(label).coeffs}

    check_jacobian(m, outputs, analytic, names=["section", "case0.gravity"], tol=1e-9)
    # moving nodes along the axis changes the span coordinate itself
    z = np.arange(13) * 3 + 2
    cs, _ = complex_step(m, "xyz", outputs)
    J = analytic(m, ["xyz"])["c", "xyz"][:, z]
    np.testing.assert_allclose(J, cs["c"][:, z], atol=1e-9 * np.abs(J).max())


def test_complex_input():
    """Real parts of all results are those of real input, and real input ends the use of complex numbers."""
    m = kitchen_sink(True, True).build()
    before, q = static_outputs(m), m.modes(4)
    v = m.get("section")
    m.set("section", v * (1 + 1e-40j))
    after, c = static_outputs(m), m.modes(4)
    for k in before:
        assert np.iscomplexobj(after[k])
        np.testing.assert_allclose(np.real(after[k]), before[k], rtol=1e-9, atol=1e-9 * np.abs(before[k]).max())
    np.testing.assert_array_equal(np.real(c.freq), q.freq)
    assert c.labels == q.labels and np.iscomplexobj(m.get("section"))
    m.set("section", v)
    assert not np.iscomplexobj(m.get("section")) and isinstance(m.mass, float) and not np.iscomplexobj(m.static().disp)


def test_vertical_member_is_differentiable():
    """Tilting a vertical member must not hit a coordinate singularity."""
    m = symmetric_tower(n=3).build()
    check_jacobian(m, static_outputs, lambda m, n: m.jacobian(STATIC, n), names=["xyz"], groups=GROUPS)


def test_multiple_cases_are_independent():
    f = kitchen_sink(False, True)
    f.add_case(gravity=(0, 0, -9.81)).add_node_force(3, [1e4, 0, 0])
    m = f.build()
    J = m.jacobian(["case0.disp", "case1.disp"], ["case0.node_force", "case1.node_force", "section"])
    assert np.abs(J["case0.disp", "case1.node_force"]).max() == 0
    assert np.abs(J["case1.disp", "case0.node_force"]).max() == 0
    assert np.abs(J["case1.disp", "section"]).max() > 0


@pytest.mark.parametrize("general", [False, True])
def test_mode_stiffness_is_the_tangent(general):
    """Displacements change with nodal force by the inverse of the stiffness used for modes."""
    m = kitchen_sink(general, True).build()
    m.static()
    free = np.flatnonzero(~m.fixed.ravel())
    K = np.asarray(m._m.stiffness(0).todense())[np.ix_(free, free)]
    J = m.jacobian("case0.disp", "case0.node_force")["case0.disp", "case0.node_force"][np.ix_(free, free)]
    np.testing.assert_allclose(K @ J, np.eye(len(free)), atol=1e-8)


@pytest.mark.parametrize("general", [False, True])
@pytest.mark.parametrize("geometric", [False, True])
def test_products_with_directions(general, geometric):
    """Linearization.product against the whole Jacobian, for all inputs and for a few."""
    m = kitchen_sink(general, geometric).build(stations=(0.0, 0.3, 1.0))
    m.modes(6)
    of = STATIC + ["freq", "shapes"]
    J = m.jacobian(of)
    rng = np.random.default_rng(0)
    dx = {w: rng.uniform(-1, 1, (J["mass", w].shape[1], 3)) * (1 + np.abs(m.get(w)).reshape(-1, 1)) for w in m.inputs}
    for some in (list(dx), ["xyz", "section"], ["case0.node_force"]):
        for names in (of, ["freq"]):  # frequencies alone take another path
            y = m.linearize(names, some).product({w: dx[w] for w in some}, 3)
            for o in names:
                terms = [J[o, w] @ dx[w] for w in some]
                np.testing.assert_allclose(y[o], sum(terms), rtol=0, atol=1e-8 * np.max(sum(np.abs(t) for t in terms)) + 1e-20, err_msg=o)


def test_products_for_buckling():
    m = Frame.line(np.c_[np.zeros(9), np.zeros(9), np.linspace(0, 20, 9)])
    m.fix(0).set_sections(**tube(0.5, 0.01, **STEEL))
    m.add_case().add_node_force(8, [0, 0, -1e5])
    m = m.build()
    m.buckling(2)
    J = m.jacobian("buckling")
    dx = {w: np.ones((J["buckling", w].shape[1], 1)) for w in ("section", "case0.node_force")}
    y = m.linearize("buckling", list(dx)).product(dx)["buckling"]
    np.testing.assert_allclose(y, sum(J["buckling", w] @ v for w, v in dx.items()), rtol=1e-9)
