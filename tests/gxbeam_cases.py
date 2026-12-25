"""Models compared with GXBeam, and their translation to its input.

Write the inputs with  python tests/gxbeam_cases.py , then run tests/gxbeam/run.jl .
"""
import json
import pathlib

import numpy as np

from gradframe import Frame, isotropic_section_matrices, tube

HERE = pathlib.Path(__file__).parent / "gxbeam"
STEEL = dict(E=2.1e11, G=8.08e10, rho=7850.0)
IU = np.triu_indices(6)


def element_axes(f, e):
    a, b = f.beam_ends(e)
    x = (b - a)[0]
    x = x / np.linalg.norm(x)
    y = np.cross(f.ref[e], x)
    y /= np.linalg.norm(y)
    c, s = np.cos(f.roll[e]), np.sin(f.roll[e])
    z = np.cross(x, y)
    return np.array([x, c * y + s * z, -s * y + c * z])


def section_matrices(f, e):
    if not f.general:
        return isotropic_section_matrices(*f.section[e])
    out = []
    for o in (0, 21):
        S = np.zeros((6, 6))
        S[IU] = f.section[e, o:o + 21]
        out.append(S + S.T - np.diag(np.diag(S)))
    return out


def skew(c):
    return np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])


def offset_matrix(c):
    A = np.eye(6)
    A[:3, 3:] = -skew(c)
    return A


def to_gxbeam(f, nev):
    if f.end_offset is not None:
        f = explicit_links(f)
    """f: the frame that build() analyses, so platform buoyancy must already be an arm force."""
    c = f.cases[0]
    comp, mass = [], []
    for e in range(len(f.conn)):
        K, M = section_matrices(f, e)
        comp.append(np.linalg.inv(K).tolist())
        mass.append(M.tolist())
    node_mass, springs = {}, []
    for n, p in f._mass:
        I = np.array([[p[4], p[7], p[8]], [p[7], p[5], p[9]], [p[8], p[9], p[6]]])
        C = skew(p[1:4])
        node_mass[n] = node_mass.get(n, 0) + np.block([[p[0] * np.eye(3), -p[0] * C], [p[0] * C, I - p[0] * C @ C]])
    for n, p in f._matrix:
        A = offset_matrix(p[:3])
        springs.append(dict(node=n, K=(A.T @ p[3:39].reshape(6, 6) @ A).tolist()))
        # added mass has no weight: balance the weight GXBeam gives it with an extra force
        M = A.T @ p[39:].reshape(6, 6) @ A
        if np.any(M):
            node_mass[n] = node_mass.get(n, 0) + M
            assert not np.any(c.gravity), "remove gravity from added mass by hand"
    dist = [dict(elem=e, w=(p[2:5] if g else element_axes(f, e).T @ p[2:5]).tolist()) for e, g, p in c._dist]
    return dict(points=f.xyz.tolist(), start=f.conn[:, 0].tolist(), stop=f.conn[:, 1].tolist(),
                frames=[element_axes(f, e).T.tolist() for e in range(len(f.conn))], compliance=comp, mass=mass,
                fixed=f.fixed.tolist(), node_force=c.node_force.tolist(), gravity=c.gravity.tolist(), omega=c.omega.tolist(),
                masses=[dict(node=n, M=np.asarray(M).tolist()) for n, M in node_mass.items()], springs=springs,
                arms=[dict(node=n, offset=p[:3].tolist(), force=p[3:].tolist()) for n, p in c._arm], dist=dist, nev=nev)


def explicit_links(f, stiff=1e4, massless=1e-9):
    """The same model with rigid end offsets replaced by very stiff, nearly massless elements.

    The original nodes keep their numbers.  Loads and masses stay on the flexible elements.
    """
    ends = np.stack(f.beam_ends(), 1)
    xyz, conn = list(f.xyz), f.conn.copy()
    links, KM = [], np.array([section_matrices(f, e) for e in range(len(f.conn))])
    K, M = list(KM[:, 0]), list(KM[:, 1])
    Kl, Ml = stiff * np.diag(np.diag(KM[:, 0].max(0))), massless * np.diag(np.diag(KM[:, 1].max(0)))
    ref, roll = list(f.ref), list(f.roll)
    for e in range(len(conn)):
        for k in (0, 1):
            if np.linalg.norm(ends[e, k] - f.xyz[conn[e, k]]) > 1e-9:
                links.append((conn[e, k], len(xyz)))
                conn[e, k] = len(xyz)
                xyz.append(ends[e, k])
    g = Frame(xyz, list(conn) + links, shear=f.opts["shear"], load_stiffness=f.opts["load_stiffness"], wagner=f.opts["wagner"])
    n = len(links)
    g.set_section_matrices(np.array(K + [Kl] * n), np.array(M + [Ml] * n))
    g.ref[:len(conn)], g.roll[:len(conn)] = ref, roll
    g.fixed[:len(f.xyz)] = f.fixed
    g._mass, g._matrix, g._elem_mass = f._mass, f._matrix, f._elem_mass
    for a, extra in (("foundation", 6), ("added_mass", 3)):
        v = getattr(f, a)
        setattr(g, a, None if v is None else np.r_[np.broadcast_to(v, (len(conn), extra)), np.zeros((n, extra))])
    for c in f.cases:
        d = g.add_case(gravity=c.gravity, omega=c.omega if c.rotating else None, origin=c.origin, geometric=c.geometric)
        d.node_force[:len(f.xyz)], d.node_disp[:len(f.xyz)], d.strain0[:len(conn)] = c.node_force, c.node_disp, c.strain0
        d._dist, d._point, d._arm = c._dist, c._point, c._arm
    return g


def braced_frame(scale=0.3, k=10):
    """Portal of wide columns and a beam, with rigid joints and an eccentric beam."""
    P = np.array([[0, 0, 0], [0, 0, 10.0], [12, 2, 10], [12, 2, 0]])
    xyz, conn = list(P), []
    for a, b in ((0, 1), (1, 2), (2, 3)):
        ids = [a] + [len(xyz) + i for i in range(k - 1)] + [b]
        xyz += [P[a] + (P[b] - P[a]) * i / k for i in range(1, k)]
        conn += list(zip(ids[:-1], ids[1:]))
    f = Frame(xyz, conn, wagner=False).set_sections(**tube(0.4, 0.01, **STEEL)).fix(0).fix(3)
    f.set_node_radius(1, 0.6).set_node_radius(2, 0.5)
    f.set_end_offset(k, start=[0, 0, 0.4]).set_end_offset(2 * k - 1, end=[0, 0, 0.3])
    for i in range(3):
        f.space_nodes(np.arange(i * k, (i + 1) * k))
    c = f.add_case(gravity=(0, 0, -9.81 * scale), geometric=True)
    c.add_node_force(1, np.array([6e4, 3e4, -2e5]) * scale).add_node_force(2, [0, 0, -2e5 * scale])
    return f


def tower(n=40, load=0.0, gravity=9.81):
    z = np.linspace(0, 90.0, n + 1)
    f = Frame.line(np.c_[0 * z, 0 * z, z], wagner=False).fix(0)
    zm = (z[1:] + z[:-1]) / 180
    f.set_sections(**tube(6 - 2 * zm, 0.035 - 0.015 * zm, **STEEL))
    f.add_mass(n, 3.5e5, cg=(-0.4, 0.1, 2.0), inertia=(4.4e7, 2.4e7, 2.5e7, 0, 1.2e6, 0))
    f.add_case(gravity=(0, 0, -gravity), geometric=True).add_node_force(n, [load, 0.3 * load, 0])
    return f


def space_frame(scale, k=10):
    """Three-legged frame with a cross beam, loads in every direction."""
    P = np.array([[0, 0, 0], [8, 0, 0], [4, 7, 0], [4, 2.5, 9], [10, 3, 11]], float)
    xyz, conn = list(P), []
    for a, b in ((0, 3), (1, 3), (2, 3), (3, 4)):
        ids = [a] + [len(xyz) + i for i in range(k - 1)] + [b]
        xyz += [P[a] + (P[b] - P[a]) * i / k for i in range(1, k)]
        conn += list(zip(ids[:-1], ids[1:]))
    f = Frame(xyz, conn, wagner=False).set_sections(**{**tube(0.3, 0.01, **STEEL), "Iy": 1.5e-4}, roll=0.4)
    for i in range(3):
        f.fix(i)
    c = f.add_case(gravity=(0, 0, -9.81 * scale), geometric=True)
    c.add_node_force(4, np.array([2e4, -1e4, -3e4]) * scale, np.array([1e4, 2e4, -1e4]) * scale)
    for e in range(k):
        c.add_dist_load(e, np.array([500.0, 800.0, -300.0]) * scale)
    return f


def blade(omega, n=40, twist=0.0, offset=0.0, coupling=0.0, sweep=0.0, flap_scale=1.0):
    """60 m blade along z turning about y; flap is along y, edge along x."""
    r = np.linspace(2.0, 62.0, n + 1)
    s = (r - 2) / 60
    x = np.where(s > 0.7, np.tan(sweep) * 60 * (s - 0.7), 0.0)
    f = Frame.line(np.c_[x, 0 * r, r], wagner=False).fix(0)
    sm = 0.5 * (s[1:] + s[:-1])
    t = (1 - 0.8 * sm)
    m, EA = 600 * t, 8e9 * t
    EIf, EIe, GJ = flap_scale * 4e9 * t**3, 8e9 * t**3, 1e9 * t**3
    K, M = np.zeros((n, 6, 6)), np.zeros((n, 6, 6))
    for i in range(n):
        # local y = flap (+Y), local z = -edge
        K[i] = np.diag([EA[i], EA[i] / 10, EA[i] / 10, GJ[i], EIe[i], EIf[i]])
        K[i, 3, 5] = K[i, 5, 3] = coupling * np.sqrt(GJ[i] * EIf[i])
        I = np.diag([m[i] * 0.6, m[i] * 0.5, m[i] * 0.1])
        C = skew([0, 0, offset * t[i]])
        M[i] = np.block([[m[i] * np.eye(3), -m[i] * C], [m[i] * C, I - m[i] * C @ C]])
    f.set_section_matrices(K, M, roll=twist * (1 - sm) ** 2)
    f.add_case(omega=(0, omega, 0), geometric=True)
    return f


def bent_blade(n=40):
    """Parked, twisted blade bent by about a third of its length."""
    f = blade(0.0, n, twist=0.25, coupling=0.1)
    f.cases[0].add_node_force(n, [-1.5e4, 1.2e5, -2e4])
    return f


# OC3 Hywind-like spar: hydrostatics and moorings about the waterline
SPAR = dict(mass=7.46633e6, cg=(0, 0, -89.9155), inertia=(4.22923e9, 4.22923e9, 1.6423e8))
SPAR_K = np.diag([4.118e4, 4.118e4, 3.4488e5, -4.999e9 + 3.111e8, -4.999e9 + 3.111e8, 1.0990e8])
SPAR_K[0, 4] = SPAR_K[4, 0] = -2.821e6
SPAR_K[1, 3] = SPAR_K[3, 1] = 2.821e6
SPAR_A = np.diag([7.98e6, 7.98e6, 2.4e5, 3.7936e10, 3.7936e10, 0.0])
SPAR_A[0, 4] = SPAR_A[4, 0] = -4.8314e8
SPAR_A[1, 3] = SPAR_A[3, 1] = 4.8314e8


def spar(n=40, gravity=9.80665, added=True, thrust=0.0):
    """Floating turbine.  The stiffness follows the WAMIT convention (no weight terms)."""
    z = np.linspace(10.0, 87.6, n + 1)
    f = Frame.line(np.c_[0 * z, 0 * z, z], wagner=False)
    s = (z[1:] + z[:-1] - 20) / (2 * 77.6)
    f.set_sections(**tube(6.5 - 2.63 * s, 0.027 - 0.008 * s, 2.1e11, 8.08e10, 8500.0))
    f.add_mass(n, 3.4731e5, cg=(-0.41378, 0, 1.96256), inertia=(4.37e7, 2.353e7, 2.542e7, 0, 1.169e6, 0))
    f.add_platform(0, **SPAR, K=SPAR_K, M=SPAR_A if added else None, ref=(0, 0, 0))
    f.add_case(gravity=(0, 0, -gravity), geometric=True).add_node_force(n, [thrust, 0, 0])
    return f


CASES = {  # name: (model for a mesh size, eigenvalues to request)
    "frame": (lambda n: space_frame(0.3, k=n // 4), 12),
    "rigid joints": (lambda n: braced_frame(k=n // 4), 12),
    "tower": (lambda n: tower(n, load=8e5), 16),
    "blade parked": (lambda n: blade(0.0, n), 16),
    "blade rotating": (lambda n: blade(1.3, n, twist=0.25), 16),
    "blade bent": (bent_blade, 16),
    "blade offset": (lambda n: blade(1.3, n, offset=0.3), 16),
    "blade bend-twist": (lambda n: blade(1.3, n, coupling=0.2), 16),
    "blade swept": (lambda n: blade(1.3, n, sweep=0.35), 16),
    "spar": (lambda n: spar(n, added=False), 20),
    "spar thrust": (lambda n: spar(n, added=False, thrust=1e5), 20),
    "spar added mass": (lambda n: no_gravity_spar(n), 20),
}
MESHES = (40, 80)


def no_gravity_spar(n=40):
    """Added mass included; weight terms folded into the stiffness, as in BModes decks."""
    f = spar(n, gravity=0.0)
    m = f.build()
    K = np.zeros((6, 6))
    K[3, 3] = K[4, 4] = -9.80665 * m.mass * m.cg[2]
    f._matrix[0][1][3:39] += K.ravel()
    return f


if __name__ == "__main__":
    out = {f"{k}|{n}": to_gxbeam(f(n).resolved(), nev) for k, (f, nev) in CASES.items() for n in MESHES}
    (HERE / "cases.json").write_text(json.dumps(out))
