"""Reverse products against the Jacobian, and matrices and their derivatives against complex step."""
import numpy as np
import pytest
from helpers import kitchen_sink

STATIC = ["case0.disp", "case0.reactions", "case0.end_forces", "case0.section_forces", "case0.section_disp", "mass", "cg"]
MATRICES = ["stiffness", "mass_matrix", "element_stiffness", "element_mass_matrix"]


def model(general, geometric, **options):
    return kitchen_sink(general, geometric, **options).build(stations=(0.0, 0.3, 1.0))


@pytest.mark.parametrize("general", [False, True])
@pytest.mark.parametrize("geometric", [False, True])
@pytest.mark.parametrize("linear", [False, True])
def test_static_outputs(general, geometric, linear):
    m, rng = model(general, geometric, linear_foundation=linear), np.random.default_rng(3)
    m.modes(5)
    J = m.jacobian(STATIC + ["freq"])
    for of in STATIC + ["freq"]:
        w = rng.normal(size=J[of, "xyz"].shape[0])
        g = m.reverse({of: w})
        for wrt in m.inputs:
            exact = w @ J[of, wrt]
            scale = np.abs(w) @ np.abs(J[of, wrt])
            assert np.all(np.abs(g[wrt].ravel() - exact) <= 1e-9 * scale.max() + 1e-300), (of, wrt)


@pytest.mark.parametrize("general", [False, True])
@pytest.mark.parametrize("geometric", [False, True])
@pytest.mark.parametrize("options", [{}, dict(load_stiffness=False, wagner=False), dict(lumped_mass=True)])
def test_matrices(general, geometric, options):
    m, rng = model(general, geometric, options=options), np.random.default_rng(3)
    real = m.matrices()
    np.testing.assert_allclose(real.stiffness, m._m.stiffness(0).toarray(), rtol=1e-14)
    for name in MATRICES:
        y = getattr(real, name)
        W = rng.normal(size=y.shape) / np.abs(y).max()
        g = m.reverse({"case0." + name: W})
        for wrt in m.inputs:
            x, d = m.get(wrt), rng.normal(size=m.inputs[wrt])
            d *= np.maximum(np.abs(x), 1e-3 * np.abs(x).max() + 1e-6)
            m.set(wrt, x + 1e-30j * d)
            cs = np.sum(W * getattr(m.matrices(), name).imag) / 1e-30
            m.set(wrt, x)
            size = np.sum(np.abs(g[wrt] * d)) + 1e-9
            assert abs(np.sum(g[wrt] * d) - cs) < 1e-7 * size, (name, wrt)


def test_finite_differences():
    """Complex step uses the same formulas and branches: this is an independent check of a part of them."""
    m, rng = model(False, True), np.random.default_rng(4)
    W = rng.normal(size=m.matrices().stiffness.shape) / 1e9
    for wrt in ("xyz", "section", "point_mass", "case0.node_force"):
        g, x = m.reverse({"case0.stiffness": W}, wrt)[wrt], m.get(wrt)
        d = rng.normal(size=x.shape) * (np.abs(x) + (wrt == "xyz"))
        f = lambda s: np.sum(W * m.set(wrt, x + s * d).matrices().stiffness)
        h = 1e-4
        fd = (8 * (f(h) - f(-h)) - f(2 * h) + f(-2 * h)) / (12 * h)
        m.set(wrt, x)
        assert np.sum(g * d) == pytest.approx(fd, rel=1e-6), wrt


def test_dynamic_response():
    """Derivatives of the variance of a response to noise: one product for all frequencies and all inputs."""
    m = model(False, False)
    free = np.flatnonzero(~np.ravel(m.fixed))
    F, w = np.zeros(6 * m.n_nodes), np.linspace(1.0, 60.0, 40)
    F[18:21] = 1e4

    def solve(m):
        q = m.matrices()
        K, M = (np.asarray(x)[np.ix_(free, free)] for x in (q.stiffness, q.mass_matrix))
        Z = K * (1 + 0.02j) - w[:, None, None] ** 2 * M
        return Z, np.linalg.solve(Z, np.broadcast_to(F[free, None], (len(w), len(free), 1)))[..., 0]

    out = int(np.flatnonzero(free == 19)[0])
    Z, X = solve(m)
    seed = np.zeros((len(w), len(free), 1), complex)
    seed[:, out, 0] = 2 * np.conj(X[:, out])
    y = np.linalg.solve(np.swapaxes(Z, 1, 2), seed)[..., 0]
    WK, WM = np.zeros((2, 6 * m.n_nodes, 6 * m.n_nodes))
    WK[np.ix_(free, free)] = -np.einsum("fi,fj->ij", y * (1 + 0.02j), X).real
    WM[np.ix_(free, free)] = np.einsum("f,fi,fj->ij", w**2, y, X).real
    g = m.reverse({"case0.stiffness": WK, "case0.mass_matrix": WM})
    f = lambda: np.sum(np.abs(solve(m)[1][:, out]) ** 2)
    for wrt in ("section", "xyz", "point_mass", "node_matrix"):
        x = m.get(wrt)
        d = np.random.default_rng(1).normal(size=x.shape) * x
        h = 1e-5
        up = (m.set(wrt, x + h * d), f())[1]
        down = (m.set(wrt, x - h * d), f())[1]
        m.set(wrt, x)
        assert np.sum(g[wrt] * d) == pytest.approx((up - down) / (2 * h), rel=1e-4), wrt


def test_wrong_input():
    m = model(False, False)
    with pytest.raises(KeyError):
        m.reverse({"case0.shape": 1.0})
    with pytest.raises(ValueError):
        m.reverse({"case0.stiffness": np.ones(3)})


def test_several_sets_of_weights():
    m, rng = model(True, True), np.random.default_rng(6)
    m.modes(5)
    y = m.matrices()
    W = lambda x: rng.normal(size=x.shape) / np.abs(x).max()
    sets = [{"case0.stiffness": W(y.stiffness), "case0.section_forces": rng.normal(size=m.static().section_forces.shape)},
            {"case0.element_mass_matrix": W(y.element_mass_matrix)}, {}, {"mass": 2.0, "case0.reactions": rng.normal(size=6 * m.n_nodes)},
            {"freq": rng.normal(size=5), "cg": np.ones(3)}]
    together = m.reverse(sets)
    for i, w in enumerate(sets):
        for name, g in m.reverse(w).items():
            np.testing.assert_allclose(together[name][i], g, rtol=1e-10, atol=1e-13 * np.abs(g).max(), err_msg=name)
