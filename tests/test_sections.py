"""Rectangular and stiffened sections, bulkheads and ring frames."""
import json

import numpy as np
import pytest
from helpers import STEEL
from section_cases import CASES, HERE, section

from gradframe import Frame, sections, tube

FULL = dict(stringer_h=0.2, stringer_tw=0.01, stringer_bf=0.1, stringer_tf=0.012, ring_h=0.3, ring_tw=0.01,
            ring_bf=0.15, ring_tf=0.014, ring_spacing=2.0)
E, G, RHO = STEEL["E"], STEEL["G"], STEEL["rho"]


def test_plain_box_closed_form():
    b, d, t, ts = 4.0, 2.5, 0.03, 0.02
    s = sections.box(b, d, t, **STEEL, t_side=ts)
    bi, di, bm, dm = b - 2 * ts, d - 2 * t, b - ts, d - t
    K, M = s.K[0], s.M[0]
    np.testing.assert_allclose(K[0, 0], E * (b * d - bi * di), rtol=1e-12)
    np.testing.assert_allclose(K[4, 4], E * (b * d**3 - bi * di**3) / 12, rtol=2e-4)
    np.testing.assert_allclose(K[5, 5], E * (d * b**3 - di * bi**3) / 12, rtol=2e-4)
    np.testing.assert_allclose(K[3, 3], G * 4 * (bm * dm) ** 2 / (2 * bm / t + 2 * dm / ts), rtol=3e-4)  # Bredt
    np.testing.assert_allclose(M[:3, :3], RHO * (b * d - bi * di) * np.eye(3), rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(K - np.diag(np.diag(K)), 0, atol=1e-9 * K.max())


def test_two_cell_torsion():
    """Bredt-Batho for two equal cells: by symmetry the middle web carries no torsion."""
    a = sections.box(2.0, 1.0, 0.01, **STEEL).K[0]
    b = sections.box(2.0, 1.0, 0.01, **STEEL, webs=(1, 0), t_web=0.02).K[0]
    np.testing.assert_allclose((b[3, 3] - a[3, 3]) / a[3, 3], 0, atol=1e-4)
    assert b[2, 2] > 1.5 * a[2, 2] and b[4, 4] > a[4, 4]


def test_channel_shear_centre():
    h, b, t = 0.3, 0.1, 0.004
    y, z = np.array([[b, 0, 0, b]]), np.array([[-h / 2, -h / 2, h / 2, h / 2]])
    K, _ = sections.thin_wall(y, z, [[0, 1], [1, 2], [2, 3]], t, E, G, RHO)
    C = np.linalg.inv(K[0])
    np.testing.assert_allclose(C[3, 2] / C[3, 3], 3 * b**2 / (h + 6 * b), rtol=1e-10)
    np.testing.assert_allclose(1 / C[3, 3], G * t**3 * (h + 2 * b) / 3, rtol=1e-10)


def test_cylinder_matches_tube():
    s, p = sections.cylinder(6.0, 0.04, **STEEL).K[0], tube(6.0, 0.04, **STEEL)
    ref = [E * p["A"], G * p["Asy"], G * p["Asz"], G * p["J"], E * p["Iy"], E * p["Iz"]]
    np.testing.assert_allclose(np.diag(s), ref, rtol=1e-3)


def test_solid_rectangle():
    p = sections.rectangle([0.3, 0.2], [0.2, 0.2], **STEEL)
    np.testing.assert_allclose(p["J"] / (np.array([0.3, 0.2]) * 0.2**3), [0.1958, 0.1406], atol=2e-4)
    np.testing.assert_allclose(p["Iy"][0], 0.3 * 0.2**3 / 12)


@pytest.mark.parametrize("name", CASES)
def test_against_finite_elements(name):
    """GXBeam's 2D section analysis of the same box, webs and stiffeners."""
    r = json.loads((HERE / "sections_reference.json").read_text())[name]
    s = section(name)
    K = np.linalg.inv(np.array(r["S"], float))
    np.testing.assert_allclose(np.diag(s.K[0]), np.diag(K), rtol=2.5e-2)
    np.testing.assert_allclose(np.diag(s.K[0])[[0, 4, 5]], np.diag(K)[[0, 4, 5]], rtol=5e-3)
    np.testing.assert_allclose(np.diag(s.M[0]), np.diag(np.array(r["M"], float)), rtol=5e-3)


def layouts():
    return [sections.box([4.0, 3.5], 2.5, 0.02, **STEEL, t_side=0.018, webs=(1, 1), t_web=0.015, stringers=(2, 1), **FULL),
            sections.cylinder([6.0, 5.0], 0.03, **STEEL, stringers=16, **FULL)]


@pytest.mark.parametrize("s", layouts(), ids=["box", "cylinder"])
def test_section_and_lump_derivatives(s):
    J, bulk, ring = s.jacobian(), s.bulkhead(0.02, 1), s.ring(1)
    for k, v in s.params.items():
        h = 1e-5 * v
        a, b = s.update(**{k: v + h}), s.update(**{k: v - h})
        fd = (a.values - b.values) / (2 * h[:, None])
        np.testing.assert_allclose(J[k], fd, atol=1e-6 * np.abs(s.values / v[:, None]).max())
        for part, pa, pb in ((bulk, a.bulkhead(0.02, 1), b.bulkhead(0.02, 1)), (ring, a.ring(1), b.ring(1))):
            np.testing.assert_allclose(part.d[k], (pa.values - pb.values) / (2 * h[1]), atol=1e-6 * np.abs(part.values).max() / v[1])


def test_stringers_and_rings_add_what_they_should():
    n, h, tw = 16, 0.2, 0.01
    plain = sections.cylinder(6.0, 0.03, **STEEL)
    s = sections.cylinder(6.0, 0.03, **STEEL, stringers=n, stringer_h=h, stringer_tw=tw)
    np.testing.assert_allclose(s.K[0][0, 0] - plain.K[0][0, 0], E * n * h * tw, rtol=2e-3)
    np.testing.assert_allclose(s.K[0][4, 4], s.K[0][5, 5], rtol=1e-10)
    r = sections.cylinder(6.0, 0.03, **STEEL, ring_h=0.3, ring_tw=0.02, ring_spacing=2.5)
    np.testing.assert_allclose(r.K, plain.K, rtol=1e-12)  # rings carry no beam load
    ri = 3.0 - 0.03
    m = RHO * np.pi * (ri**2 - (ri - 0.3) ** 2) * 0.02
    np.testing.assert_allclose(r.M[0][0, 0] - plain.M[0][0, 0], m / 2.5, rtol=1e-9)
    np.testing.assert_allclose(r.ring().mass, m, rtol=1e-12)


def test_bad_input():
    with pytest.raises(ValueError, match="do not fit"):
        sections.box(1.0, 1.0, 0.6, **STEEL)
    with pytest.raises(ValueError, match="both needed"):
        sections.box(1.0, 1.0, 0.01, **STEEL, stringers=(1, 1), stringer_h=0.1)
    with pytest.raises(ValueError, match="webs and t_web"):
        sections.box(1.0, 1.0, 0.01, **STEEL, webs=(1, 0))
    with pytest.raises(ValueError, match="must be positive"):
        sections.box(1.0, 1.0, 0.0, **STEEL)
    f = Frame.line([[0, 0, 0], [1, 0, 0], [2, 0, 0]]).set_section(sections.box(1.0, 1.0, 0.01, **STEEL), [0])
    with pytest.raises(ValueError, match=r"elements \[1\]"):
        f.build()


def test_orientation():
    """Width along the requested direction, for a beam that is stiffer across its width."""
    for along in ([10.0, 0, 0], [0, 0, 10.0], [6, 5, 7.0]):
        want = np.cross(along, [0.3, -1, 0.5])
        want /= np.linalg.norm(want)
        f = Frame([[0, 0, 0], along], [[0, 1]]).orient(want).set_section(sections.box(2.0, 0.5, 0.01, **STEEL)).fix(0)
        f.add_case().add_node_force(1, 1e4 * want)
        u = f.build().static().disp[1, :3]
        np.testing.assert_allclose(np.cross(u, want), 0, atol=1e-9 * np.linalg.norm(u))
        L = np.linalg.norm(along)
        s = sections.box(2.0, 0.5, 0.01, **STEEL).K[0]
        np.testing.assert_allclose(u @ want, 1e4 * (L**3 / (3 * s[5, 5]) + L / s[1, 1]), rtol=1e-9)


@pytest.mark.parametrize("geometric", [False, True])
def test_mass_inside_an_element_equals_a_split_element(geometric):
    """Static results of one element with a bulkhead against a node placed at the bulkhead."""
    xyz, xi = np.array([[0, 0, 0], [3.0, 1.0, 12.0]]), 0.35
    s = sections.box(2.0, 1.2, 0.02, **STEEL)
    lump = dict(mass=400.0, cg=(0.1, 0.2, -0.1), inertia=(90.0, 50.0, 60.0))  # 3 % of the beam

    def run(split, n=1):
        x = np.unique(np.r_[np.linspace(0, 1, n + 1), xi if split else 0])
        f = Frame.line(xyz[0] + x[:, None] * (xyz[1] - xyz[0])).set_section(s).fix(0)
        e, at = f.locate(np.arange(len(x) - 1), xi)
        f.add_element_mass(e, at, **lump)
        f.add_case(gravity=(1.0, 2.0, -9.81), omega=(0, 0.8, 0), geometric=geometric).add_node_force(-1, [3e5, 2e5, -1e5])
        return f.build()
    a, b = run(False), run(True)
    if not geometric:
        np.testing.assert_allclose(a.static().disp[-1], b.static().disp[-1], rtol=1e-8)
        np.testing.assert_allclose(a.static().reactions[0], b.static().reactions[0], rtol=1e-8)
        np.testing.assert_allclose(a.static().section_forces[0, -1], b.static().section_forces[1, -1], rtol=1e-7, atol=1e-3)
    a, b = run(False, 12), run(True, 12)
    np.testing.assert_allclose(a.static().disp[-1], b.static().disp[-1], rtol=1e-4)
    np.testing.assert_allclose(a.modes(6).freq, b.modes(6).freq, rtol=5e-4)
    np.testing.assert_allclose([a.mass, *a.cg], [b.mass, *b.cg], rtol=1e-12)


def test_smeared_and_individual_rings_agree():
    """Twenty rings along a column, smeared or one by one."""
    dims = dict(D=8.0, t=0.03, **STEEL, ring_h=0.5, ring_tw=0.02)
    z = np.linspace(0, 40, 9)

    def model(smeared):
        s = sections.cylinder(**dims, ring_spacing=2.0 if smeared else None)
        f = Frame.line(np.c_[0 * z, 0 * z, z]).set_section(s).fix(0)
        if not smeared:
            for k in range(20):
                f.add_element_mass(*f.locate(np.arange(8), (k + 0.5) / 20), **s.ring().args)
        f.add_case(gravity=(0, 0, -9.81), geometric=True)
        return f.build()
    a, b = model(True), model(False)
    np.testing.assert_allclose(a.mass, b.mass, rtol=1e-12)
    np.testing.assert_allclose(a.modes(8).freq, b.modes(8).freq, rtol=1e-3)


def semi(E_factor=1.0, k=4):
    """Four columns joined by stiffened rectangular pontoons, with a tower on the deck centre."""
    R, zk, zt = 30.0, -20.0, 12.0
    m = dict(STEEL, E=E * E_factor, G=G * E_factor)
    P = [np.array([R * np.cos(a), R * np.sin(a), z]) for z in (zk, zt) for a in np.pi / 4 + np.arange(4) * np.pi / 2]
    P.append(np.array([0, 0, zt]))
    P.append(np.array([0, 0, 90.0]))
    xyz, conn, member = list(P), [], {}

    def add(name, a, b, n):
        ids = [a] + [len(xyz) + i for i in range(n - 1)] + [b]
        xyz.extend(P[a] + (P[b] - P[a]) * i / n for i in range(1, n))
        member[name] = np.arange(len(conn), len(conn) + n)
        conn.extend(zip(ids[:-1], ids[1:]))
    for i in range(4):
        add(f"column{i}", i, i + 4, k)
        add(f"pontoon{i}", i, (i + 1) % 4, k)
        add(f"deck{i}", i + 4, 8, 2)
    add("tower", 8, 9, 2 * k)
    f = Frame(xyz, conn)
    pontoon = sections.box(8.0, 5.0, 0.03, **m, t_side=0.025, stringers=(5, 3), stringer_h=0.25, stringer_tw=0.012, stringer_bf=0.12,
                           stringer_tf=0.015, webs=(1, 0), t_web=0.02, ring_h=0.6, ring_tw=0.015, ring_spacing=2.5)
    column = sections.cylinder(9.0, 0.03, **m, stringers=24, stringer_h=0.25, stringer_tw=0.012, ring_h=0.5, ring_tw=0.015, ring_spacing=2.5)
    for i in range(4):
        f.set_section(column, member[f"column{i}"]).set_section(pontoon, member[f"pontoon{i}"])
        f.set_section(sections.box(5.0, 5.0, 0.03, **m), member[f"deck{i}"])
        # members stop at the walls of the columns and the tower
        for name, ends in (("pontoon", (4.5, 4.5)), ("deck", (4.5, 3.25))):
            e = member[f"{name}{i}"]
            f.set_end_radius(e[0], start=ends[0]).set_end_radius(e[-1], end=ends[1]).space_nodes(e)
        f.orient([0, 0, 1], member[f"deck{i}"]).orient(np.cross([0, 0, 1], P[(i + 1) % 4] - P[i]), member[f"pontoon{i}"])
        for s in (0.2, 0.5, 0.8):
            f.add_element_mass(*f.locate(member[f"pontoon{i}"], s), **pontoon.bulkhead(0.02).args)
        f.add_mass(i, 2.2e6, inertia=(2e7, 2e7, 2e7))  # ballast at the keel
        # waterplane stiffness and buoyancy of each corner, at its centre of buoyancy
        rho_g, A = 1025 * 9.81, np.pi * 9.0**2 / 4
        f.add_platform(i, K=np.diag([2e4, 2e4, rho_g * A, rho_g * A * 9.0**2 / 16, rho_g * A * 9.0**2 / 16, 0]), ref=P[i] + [0, 0, 8.0])
    f.set_section(sections.cylinder(6.5, 0.03, **m), member["tower"])
    f.add_mass(9, 5e5, cg=(0, 0, 2.0), inertia=(3e7, 2e7, 2e7))
    f.add_case(gravity=(0, 0, -9.81), geometric=True)
    return f, member, pontoon, column


def test_flexible_semisubmersible():
    f, member, *_ = semi()
    m = f.build()
    s = m.static()
    assert s.stable and np.abs(s.disp[:, 2]).max() < 0.1
    q = m.modes(14)
    assert set(q.labels[:6]) == {"surge", "sway", "heave", "roll", "pitch", "yaw"}
    # with a rigid structure the platform frequencies follow from hydrostatics
    f, *_ = semi(1e4)
    m = f.build()
    r = m.modes(6)
    Mo = m._m.rigid_mass_matrix()
    A, rg, zb = np.pi * 81 / 4, 1025 * 9.81, -12.0
    C33 = 4 * rg * A
    C44 = 4 * rg * A * (81 / 16 + 30.0**2 / 2) + m.mass * 9.81 * (zb - m.cg[2])
    I = Mo[3, 3] - m.mass * m.cg[2] ** 2
    np.testing.assert_allclose(r.freq[r["heave"]], np.sqrt(C33 / m.mass) / (2 * np.pi), rtol=1e-3)
    np.testing.assert_allclose(r.freq[r["roll"]], np.sqrt(C44 / I) / (2 * np.pi), rtol=5e-3)
    assert q.freq[q["roll"]] < r.freq[r["roll"]]


def test_dimension_derivatives_through_the_model():
    """d(frequencies)/d(pontoon dimensions), including the bulkheads that change with them."""
    f, member, pontoon, _ = semi(k=2)
    m = f.build()
    elems = member["pontoon0"]
    q = m.modes(9)
    J = m.jacobian("freq", ["section", "element_mass"])
    d = pontoon.chain(J["freq", "section"], elems)
    lump = pontoon.bulkhead(0.02)
    which = [i for i, (e, _) in enumerate(f._elem_mass) if e in elems]
    base, base_mass = m.get("section"), m.get("element_mass")
    for k in ("width", "t", "stringer_h", "t_web", "ring_spacing"):
        total = d[k].sum(1) + sum(lump.chain(J["freq", "element_mass"], i).get(k, 0) for i in which)

        def freq(h):
            p = pontoon.update(**{k: pontoon.params[k] + h})
            S, E_ = base.astype(p.values.dtype), base_mass.astype(p.values.dtype)
            S[elems] = p.values
            E_[which, 1:] = p.bulkhead(0.02).values
            return m.set("section", S).set("element_mass", E_).modes(9).freq
        h = 1e-4 * pontoon.params[k][0]
        fd = (freq(h) - freq(-h)) / (2 * h)
        cs = freq(1e-40j).imag / 1e-40
        simple = np.diff(q.freq, prepend=0, append=1e9)  # skip near-repeated pairs
        ok = np.minimum(simple[:-1], simple[1:]) > 1e-3 * q.freq
        np.testing.assert_allclose(total[ok], fd[ok], atol=2e-5 * np.abs(fd).max() + 1e-9)
        np.testing.assert_allclose(total[ok], cs[ok], rtol=1e-8, atol=1e-9 * np.abs(cs).max())
        assert ok.sum() >= 3


def test_openmdao_section_component():
    om = pytest.importorskip("openmdao.api")
    from gradframe.omdao import FrameComp, SectionComp
    n = 5
    s = sections.box(np.linspace(6, 4, n), np.linspace(5, 3.5, n), 0.03, **STEEL, stringers=(3, 2), stringer_h=0.2, stringer_tw=0.012)
    z = np.linspace(0, 80, n + 1)
    f = Frame.line(np.c_[0 * z, 0 * z, z]).set_section(s).fix(0).add_mass(n, 3e5, cg=(0.5, 0.2, 1))
    f.add_case(gravity=(0, 0, -9.81), geometric=True)
    m = f.build()
    p = om.Problem(reports=False)
    p.model.add_subsystem("sec", SectionComp(model=m, sections={"leg": (s, np.arange(n))}, dimensions=["width", "depth", "t", "stringer_h"]), promotes=["*"])
    p.model.add_subsystem("frame", FrameComp(model=m, inputs=["section"], outputs=["mass", "freq"], n_modes=4), promotes=["*"])
    p.setup(force_alloc_complex=True)
    p.run_model()
    of, wrt = ["mass", "freq"], ["leg_width", "leg_depth", "leg_t", "leg_stringer_h"]
    for data in (p.check_totals(of, wrt, method="cs", out_stream=None), p.check_partials(method="cs", out_stream=None)["sec"]):
        for key, d in data.items():
            f = d["J_fd"]
            assert np.abs(f).max() > 0
            np.testing.assert_allclose(d["J_fwd"] if "J_fwd" in d else d["J_rev"], f, atol=1e-9 * np.abs(f).max(), err_msg=str(key))
