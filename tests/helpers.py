"""Shared models and checkers of derivatives: complex step and finite differences."""
import numpy as np

from gradframe import Frame, isotropic_section_matrices, tube

STEEL = dict(E=2.1e11, G=8.08e10, rho=7850.0)


def spd(rng, base, eps=0.15):
    """Random symmetric coupling added to a diagonal matrix, kept positive definite."""
    d = np.sqrt(np.diag(base))
    R = rng.uniform(-eps, eps, (6, 6))
    return base + 0.5 * (R + R.T) * np.outer(d, d)


def section_mass(m, y, z, iy, iz):
    """Section mass matrix for a mass centre at (y, z) and inertias about it."""
    c = np.array([0.0, y, z])
    C = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])
    I = np.diag([iy + iz, iy, iz]) - m * C @ C
    return np.block([[m * np.eye(3), -m * C], [m * C, I]])


def kitchen_sink(general, geometric, rotating=True, seed=1, symmetric_support=False, options=None, linear_foundation=False):
    """Small 3D frame using every feature at once."""
    rng = np.random.default_rng(seed)
    xyz = np.array([[0, 0, 0], [0.3, 0.2, 9.0], [6.0, 1.0, 11.0], [12.0, -1.0, 10.0], [5.0, 7.0, 6.0]], float)
    f = Frame(xyz, [[0, 1], [1, 2], [2, 3], [4, 2]], **(options or {}))
    f.fix(0).fix(4, ["x", "y", "z"])
    f.set_node_radius(1, 0.6).set_node_radius(2, 0.4, elems=[3])
    f.set_end_offset(1, start=[0.2, -0.1, 0.3], end=[-0.3, 0.2, -0.5]).set_end_offset(0, start=[0.1, 0.3, 0.2])
    D, t = np.array([1.0, 0.8, 0.7, 0.6]), np.array([0.02, 0.02, 0.015, 0.015])
    p = tube(D, t, **STEEL)
    p["Iy"], p["Asy"] = p["Iy"] * 1.3, p["Asy"] * 0.8
    roll = np.array([0.2, -0.3, 0.5, 0.1])
    if general:
        K, M = [], []
        for i in range(4):
            k, _ = isotropic_section_matrices(**{n: np.broadcast_to(v, 4)[i] for n, v in p.items()})
            K.append(spd(rng, k))
            m = STEEL["rho"] * p["A"][i]
            M.append(section_mass(m, 0.1, -0.05, 0.2 * m, 0.3 * m))
        f.set_section_matrices(np.array(K), np.array(M), roll=roll)
    else:
        f.set_sections(roll=roll, **p)
    f.add_mass(3, 800.0, cg=(0.5, -0.3, 0.6), inertia=(300, 400, 500, 20, -30, 10))
    f.add_element_mass(1, 0.37, 500.0, cg=(0.1, 0.2, -0.3), inertia=(200, 150, 120, 10, -15, 20))
    f.add_element_mass(0, 0.81, 900.0, inertia=(500, 260, 240))
    k = np.diag([2e6, 3e6, 1e6, 4e6, 5e6, 6e6]) + 1e5 * rng.uniform(-1, 1, (6, 6))
    m = np.diag([100.0, 150, 200, 300, 200, 100]) + 5 * rng.uniform(-1, 1, (6, 6))
    if symmetric_support:
        k = 0.5 * (k + k.T)
    f.add_node_matrix(2, K=k, M=0.5 * (m + m.T), offset=(0.2, 0.1, -0.4))
    f.foundation = np.tile([1e5, 2e5, 5e4, 1e4, 2e4, 3e4], (4, 1)) * np.array([[1.0], [0.0], [0.5], [0.0]])
    if linear_foundation:
        f.foundation = np.stack((f.foundation, f.foundation[::-1] * 1.7), axis=1)
    f.added_mass = np.tile([5.0, 60.0, 80.0], (4, 1))
    lc = f.add_case(gravity=(0.5, -0.3, -9.81), omega=(0.4, 0.2, 1.5) if rotating else None,
                    origin=(0.2, 0.1, 0.3), geometric=geometric)
    lc.add_node_force(3, [2e4, 3e4, -6e4], [1e4, 5e3, -2e3])
    lc.add_node_force(2, [-3e4, 1e4, -8e4])
    lc.add_dist_load(1, [100, 200, -300], [500, -100, -800], 0.2, 0.7)
    lc.add_dist_load(0, [50, 900, -300], [400, 300, -100], 0.05, 0.95, frame="local")
    lc.add_point_load(2, 0.35, [1e3, -2e3, -5e3], [500, 300, -200])
    lc.add_point_load(3, 0.6, [1e3, 2e3, -3e3], frame="local")
    lc.add_arm_force(3, [0.4, -0.7, -1.5], [3e3, -2e3, 2e4]).add_arm_force(1, [0.0, 0.5, 0.2], [-1e3, 4e3, -5e3])
    lc.add_temperature(1, 1.2e-5, 15.0, 4.0, -6.0, 0.8, 0.8)
    lc.prescribe(0, "x", 0.003).prescribe(4, "z", -0.002)
    return f


def scales(model, name):
    """Typical magnitude of each entry of an input, for finite-difference steps."""
    v = model.get(name)
    if name in ("xyz", "end_offset", "end_radius"):
        return np.full(v.shape, 1.0)
    if name.endswith("node_force"):
        return np.full(v.shape, 1e4)
    if name.endswith("node_disp"):
        return np.full(v.shape, 1e-2)
    if name.endswith("strain0"):
        return np.full(v.shape, 1e-4)
    if name == "roll":
        return np.full(v.shape, 1.0)
    if name == "section" and model.general:
        iu = np.triu_indices(6)
        out = np.empty_like(v)
        for e in range(len(v)):
            for o in (0, 21):
                S = np.zeros((6, 6))
                S[iu] = v[e, o:o + 21]
                d = np.sqrt(np.diag(S))
                out[e, o:o + 21] = np.outer(d, d)[iu]
        return out
    if name == "node_matrix":
        out = np.empty_like(v)
        out[:, :3] = 1.0
        for i in range(len(v)):
            for o in (3, 39):
                d = np.sqrt(np.abs(np.diag(v[i, o:o + 36].reshape(6, 6))))
                d = np.where(d > 0, d, d[d > 0].min() if d.any() else 1.0)
                out[i, o:o + 36] = np.outer(d, d).ravel()
        return out
    if name == "element_mass":
        return np.broadcast_to([1.0, 1e3, 1, 1, 1] + [300.0] * 6, v.shape)
    if name in ("foundation", "added_mass", "point_mass"):
        s = np.abs(v).max(0, keepdims=True)
        return np.broadcast_to(np.where(s > 0, s, 1.0), v.shape)
    if name == "section":
        return np.broadcast_to(np.abs(v).max(0), v.shape)
    if name.endswith("_load"):  # positions are fractions; forces and moments share a scale
        n = 2 if name.endswith("dist_load") else 1
        out = np.full(v.shape, max(np.abs(v[:, n:]).max(), 1.0))
        out[:, :n] = 1.0
        return out
    if name.endswith("arm_force"):
        return np.broadcast_to([1.0] * 3 + [1e4] * 3, v.shape)
    s = np.abs(v).max()
    return np.full(v.shape, s if s > 0 else 1.0)


def complex_step(model, name, evaluate):
    """Derivatives of evaluate(model) (a dict of arrays), exact to rounding because nothing is subtracted.

    The real solution is that of the normal analysis, and the kernels are the same formulas in complex arithmetic.
    An error in a formula is therefore not found; finite differences are kept for that.
    """
    v0, h = model.get(name), 1e-40
    cols = {}
    for i in range(v0.size):
        v = v0.astype(complex)
        v.ravel()[i] += 1j * h
        for o, x in evaluate(model.set(name, v)).items():
            assert np.iscomplexobj(x), o
            cols.setdefault(o, []).append(np.imag(np.ravel(x)) / h)
    model.set(name, v0)
    return {o: np.array(c).T for o, c in cols.items()}, scales(model, name).ravel()


def finite_difference(model, name, evaluate, rel=1e-4):
    """Fourth-order central differences of evaluate(model) (a dict of arrays)."""
    v0, sc = model.get(name), scales(model, name)
    cols = {}
    for i in range(v0.size):
        h = rel * sc.ravel()[i]
        acc = None
        for k, w in ((1, 8.0), (-1, -8.0), (2, -1.0), (-2, 1.0)):
            v = v0.copy()
            v.ravel()[i] += k * h
            r = {o: w / (12 * h) * np.ravel(x) for o, x in evaluate(model.set(name, v)).items()}
            acc = r if acc is None else {o: acc[o] + r[o] for o in r}
        for o, x in acc.items():
            cols.setdefault(o, []).append(x)
    model.set(name, v0)
    return {o: np.array(c).T for o, c in cols.items()}, sc.ravel()


def check_jacobian(model, evaluate, analytic, names=None, tol=1e-10, rel=None, groups=None):
    """Compare every entry, scaled by input size and by the size of the output it belongs to.

    With complex step, or with finite differences of the relative step rel.
    """
    base = evaluate(model)
    names = names or list(model.inputs)
    J = analytic(model, names)
    worst = {}
    for n in names:
        fd, sc = finite_difference(model, n, evaluate, rel) if rel else complex_step(model, n, evaluate)
        for o, F in fd.items():
            A = J[o, n]
            assert A.shape == F.shape, (o, n, A.shape, F.shape)
            size = np.abs(np.ravel(base[o]))
            g = (groups or {}).get(o)
            size = np.full_like(size, size.max()) if g is None else g(np.ravel(base[o]))
            err = np.abs(A - F) * sc / size[:, None]
            mag = max(1.0, (np.abs(F) * sc / size[:, None]).max())
            worst[o, n] = err.max() / mag
    bad = {k: v for k, v in worst.items() if not v < tol}
    assert not bad, "\n".join(f"{k}: {v:.2e}" for k, v in sorted(bad.items(), key=lambda t: -t[1]))
    return worst
