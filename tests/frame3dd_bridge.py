"""Convert a pyFrame3DD model to gradframe (test use only)."""
import numpy as np

from gradframe import Frame


def from_pyframe3dd(p, geometric=None):
    """p: pyframe3dd.Frame.  Loads on elements are in local axes, as in Frame3DD."""
    n, e = p.nodes, p.elements
    assert not np.any(n.r), "rigid node radii are not supported"
    at = {int(k): i for i, k in enumerate(n.node)}
    f = Frame(np.c_[n.x, n.y, n.z], [[at[int(a)], at[int(b)]] for a, b in zip(e.N1, e.N2)],
              shear=bool(p.options.shear), lumped_mass=bool(p.lump))
    f.set_sections(A=e.Ax, Asy=e.Asy, Asz=e.Asz, J=e.Jx, Iy=e.Iy, Iz=e.Iz, E=e.E, G=e.G, rho=e.density,
                   roll=np.radians(e.roll))
    r = p.reactions
    K = np.c_[r.Kx, r.Ky, r.Kz, r.Ktx, r.Kty, r.Ktz].astype(float)
    for i, k in zip(r.node, K):
        f.fix(at[int(i)], np.flatnonzero(k == r.rigid))
        soft = np.where(k == r.rigid, 0.0, k)
        if soft.any():
            f.add_node_matrix(at[int(i)], K=soft)
    for j, i in enumerate(p.ENMnode):
        I = [getattr(p, "ENMI" + c)[j] for c in ("xx", "yy", "zz", "xy", "xz", "yz")]
        f.add_mass(at[int(i)], p.ENMmass[j], cg=(p.ENMrhox[j], p.ENMrhoy[j], p.ENMrhoz[j]), inertia=I)
    L = np.linalg.norm(f.xyz[f.conn[:, 1]] - f.xyz[f.conn[:, 0]], axis=1)
    geometric = bool(p.options.geom) if geometric is None else geometric
    for c in p.loadCases:
        g = np.array([c.gx, c.gy, c.gz], float)
        lc = f.add_case(gravity=g, geometric=geometric)
        for j, i in enumerate(c.NF):
            lc.add_node_force(at[int(i)], [c.Fx[j], c.Fy[j], c.Fz[j]], [c.Mxx[j], c.Myy[j], c.Mzz[j]])
        if not p.addGravityLoadForExtraNodeMass:  # gradframe always applies the weight of node masses
            for j, i in enumerate(p.ENMnode):
                w = -p.ENMmass[j] * g
                lc.add_node_force(at[int(i)], w, np.cross([p.ENMrhox[j], p.ENMrhoy[j], p.ENMrhoz[j]], w))
        for j, i in enumerate(c.ELU):
            lc.add_dist_load(int(i) - 1, [c.Ux[j], c.Uy[j], c.Uz[j]], frame="local")
        for j, i in enumerate(c.ELT):
            k = int(i) - 1
            for d, s in enumerate("xyz"):
                x1, x2, w1, w2 = (getattr(c, a)[j] for a in (f"x{s}1", f"x{s}2", f"w{s}1", f"w{s}2"))
                if w1 or w2:
                    lc.add_dist_load(k, np.eye(3)[d] * w1, np.eye(3)[d] * w2, x1 / L[k], x2 / L[k], frame="local")
        for j, i in enumerate(c.ELE):
            k = int(i) - 1
            lc.add_point_load(k, c.xE[j] / L[k], [c.Px[j], c.Py[j], c.Pz[j]], frame="local")
        for j, i in enumerate(c.ELTemp):
            t = [c.Typ[j], c.Tym[j], c.Tzp[j], c.Tzm[j]]
            lc.add_temperature(int(i) - 1, c.a[j], np.mean(t), t[0] - t[1], t[2] - t[3], c.hy[j], c.hz[j])
    return f
