"""The BModes reader: every input variant, without needing BModes or pyBModes."""
import os
import pathlib

import numpy as np
import pytest

from gradframe import Frame, bmodes

EIF, EIL, GJ, EA, MASS = 2.0e9, 3.0e9, 1.5e9, 4.0e9, 1200.0

GENERAL = """==== Main Input File ====
A test deck

--- General parameters ---
false   Echo
{beam}  beam_type
{rpm}   rot_rpm:   rotor speed
1.0D0   rpm_mult:
{radius}  radius:
{hub}   hub_rad:
{cone}  precone:
{pitch} bl_thp:
{conn}  hub_conn:
20      modepr:
t       TabDelim
f       mid_node_tw

--- Blade-tip or tower-top mass properties ---
{tip}
--- Distributed-property identifiers ---
1       id_mat:
'secs with space.dat'   sec_props_file
Property scaling factors....
{scale}
--- Finite element discretization ---
10      nselt:
Distance of element boundary nodes
0. 0.1 0.2 0.3 0.4 0.5
0.6 0.7 0.8 0.9 1.0

"""
WIRES = """Tension wires data
2          n_attachments:
3 4        n_wires:
6 9        node_attach:
1.e6 2.d6  wire_stfness:
45. 30.    th_wire:
"""


def platform(draft, K, M, cm="60.0"):
    def rows(a):
        return "\n".join(" ".join(f"{v:.10e}" for v in r) for r in a)
    return f"""{draft}  draft :
{cm}  cm_pform : below MSL
5.0e6  mass_pform : (kg)
Platform mass inertia 3X3 matrix
{rows(np.diag([4e9, 5e9, 2e8]))}
2.0  ref_msl :
hydro_M:
{rows(M)}
hydro_K:
{rows(0.4 * K)}
mooring_K:
{rows(0.6 * K)}

Distributed added mass
0  n_secs_m_distr:
0. 0. : z_distr_m
0. 0. : distr_m

Distributed stiffness
3  n_secs_k_distr:
0. 10. 20. : z_distr_k
5.e6 4.e6 3.e6 : distr_k

"""


def write(tmp, support="", tip=(0,) * 9, scale=(1,) * 10, twist=0.0, offsets=(0, 0, 0), stations=2, **kw):
    v = dict(beam=2, rpm=0.0, radius=60.0, hub=0.0, cone=0.0, pitch=0.0, conn=1) | kw
    text = GENERAL.format(tip="".join(f"{x!r}  tip_{i}\n" for i, x in enumerate(tip)),
                          scale="".join(f"{x!r}  mult_{i}\n" for i, x in enumerate(scale)), **v)
    if v["beam"] == 2:
        text += "--- Tower support ---\n" + (support or "0  tow_support:\n")
    (tmp / "deck.bmi").write_text(text + "\nEND of Main Input File Data\n")
    table = f"Sections\n{stations}  n_secs:\n\nsec_loc str_tw ...\n(-) (deg) ...\n"
    for s in np.linspace(0, 1, stations):
        row = (s, twist * (1 - s), twist * (1 - s), MASS, 700.0, 900.0, EIF, EIL, GJ, EA, *offsets)
        table += " ".join(repr(float(x)) for x in row) + "\n"
    (tmp / "secs with space.dat").write_text(table)
    return bmodes.read(tmp / "deck.bmi")


def test_cantilever_tower(tmp_path):
    d = write(tmp_path, scale=(1.1, 1, 1, 1.2, 1.3, 1, 1, 1, 1, 1))
    q = d.model(rotary_inertia=False).modes(4)
    w = 1.8751040687**2 / 60**2 / (2 * np.pi)
    np.testing.assert_allclose(q.freq[q["SS1"]], w * np.sqrt(1.2 * EIF / (1.1 * MASS)), rtol=1e-4)
    np.testing.assert_allclose(q.freq[q["FA1"]], w * np.sqrt(1.3 * EIL / (1.1 * MASS)), rtol=1e-4)
    assert d.model(rotary_inertia=True).modes(4).freq[3] < q.freq[3]
    np.testing.assert_allclose(d.model(refine=3).n_nodes, 31)


def test_tip_mass_and_its_axes(tmp_path):
    tip = (5e4, -1.5, 2.0, 3e6, 2e6, 1e6, 1e5, -2e5, 3e4)
    f = write(tmp_path, tip=tip).frame()
    np.testing.assert_allclose(f._mass[0][1], [5e4, -1.5, 0, 2.0, 3e6, 2e6, 1e6, 1e5, -2e5, 3e4])
    f = write(tmp_path, tip=tip).frame(legacy_tip_mass=True)  # what BModes v3.00 does with the same file
    np.testing.assert_allclose(f._mass[0][1][:4], [5e4, 2.0, 0, 0])


def test_blade(tmp_path):
    """Hub radius, rotation, pitch and a twist that only turns the principal axes."""
    kw = dict(beam=1, rpm=12.0, radius=62.0, hub=2.0)
    d = write(tmp_path, **kw)
    m = d.model(rotary_inertia=False)
    np.testing.assert_allclose(m.get("xyz")[[0, -1], 2], [2.0, 62.0])
    f = Frame.line(np.c_[np.zeros((11, 2)), np.linspace(2, 62, 11)], shear=False, wagner=False).fix(0)
    f.set_section_matrices(np.diag([EA, EA, EA, GJ, EIL, EIF]), np.diag([MASS] * 3 + [1600.0, 1e-3, 1e-3]))
    f.add_case(omega=(0, 12 * np.pi / 30, 0), geometric=True)
    ref = f.build().set_mode_axes(dir1=(0, 1, 0)).modes(6)
    got = m.modes(6)
    np.testing.assert_allclose(got.freq, ref.freq, rtol=1e-5)
    assert got.labels == ref.labels and "FA1" in got.labels
    # a 90 degree pitch swaps flap and edge
    a = write(tmp_path, **{**kw, "pitch": 90.0, "rpm": 0.0}).model(rotary_inertia=False).modes(4)
    b = write(tmp_path, **{**kw, "rpm": 0.0}).model(rotary_inertia=False).modes(4)
    np.testing.assert_allclose(a.freq[a["FA1"]], b.freq[b["SS1"]], rtol=1e-6)
    # coning by B scales the pull by cos(B)^2 and softens flap by (W sin B)^2; stiff blade,
    # because a flexible one also bends out of its cone
    stiff, f = dict(scale=(1, 1, 1, 100, 100, 100, 100, 1, 1, 1)), {}
    for name, v in (("parked", dict(rpm=0.0)), ("flat", {}), ("coned", dict(cone=20.0))):
        q = write(tmp_path, **stiff, **{**kw, **v}).model(rotary_inertia=False).modes(4)
        f[name] = (2 * np.pi * q.freq[q["FA1"]]) ** 2
    W2, B = (12 * np.pi / 30) ** 2, np.radians(20)
    want = (f["flat"] - f["parked"]) * np.cos(B) ** 2 - W2 * np.sin(B) ** 2
    np.testing.assert_allclose(f["coned"] - f["parked"], want, rtol=2e-2)


def test_offsets_couple_bending_and_torsion(tmp_path):
    kw = dict(beam=1, radius=62.0, hub=2.0)
    a, b = (write(tmp_path, offsets=o, **kw).model(rotary_inertia=False).modes(8) for o in ((0, 0, 0), (0.4, 0, 0)))
    # flap is coupled to twist by the offset, edge is not
    assert b.freq[b["FA1"]] < a.freq[a["FA1"]] * (1 - 1e-6)
    np.testing.assert_allclose(b.freq[b["SS1"]], a.freq[a["SS1"]], rtol=1e-3)
    s = write(tmp_path, offsets=(0.4, 0.1, 0.3), scale=(1,) * 7 + (0.5, 1, 1), **kw).frame()
    np.testing.assert_allclose(s.section[0, [4, 25]], [EA * 0.2, MASS * 0.2])


def test_wires(tmp_path):
    f = write(tmp_path, support="1  tow_support:\n" + WIRES).frame()
    assert [n for n, _ in f._matrix] == [5, 8]
    np.testing.assert_allclose([p[3] for _, p in f._matrix], [3e6 * 0.5, 8e6 * 0.75])
    assert [n for n, _ in write(tmp_path, support="1  tow_support:\n" + WIRES).frame(refine=2)._matrix] == [10, 16]


@pytest.mark.parametrize("code", [1, 2])
def test_platform(tmp_path, code):
    """Both numberings of the platform variant; code 1 is followed by tension wires."""
    K, M = np.diag([4e4, 5e4, 3e5, 1.5e9, 1.6e9, 1e8]), np.diag([7e6, 7e6, 2e5, 3e10, 3.1e10, 1e7])
    K[0, 4] = K[4, 0] = -2e6
    text = f"{code}  tow_support:\n" + platform(-10.0, K, M) + (WIRES if code == 1 else "")
    d = write(tmp_path, support=text, conn=2, radius=70.0)
    f = d.frame()
    np.testing.assert_allclose(f.xyz[[0, -1], 2], [10.0, 70.0])
    body, water = f._matrix[-2][1], f._matrix[-1][1]
    np.testing.assert_allclose(body[:3], [0, 0, -70.0])  # 60 m below MSL, tower base 10 m above
    np.testing.assert_allclose(water[:3], [0, 0, -12.0])
    np.testing.assert_allclose(water[3:39].reshape(6, 6), K, atol=1e-3)
    np.testing.assert_allclose(water[39:].reshape(6, 6), M)
    np.testing.assert_allclose(f.foundation[[0, 1, 5], 0], [4.7e6, 4.1e6, 0])
    d.platform.distr_k = np.zeros(0)  # a floater has no soil springs
    q = d.model().modes(8)
    assert set(q.labels[:6]) == {"surge", "sway", "heave", "roll", "pitch", "yaw"}
    with pytest.raises(ValueError, match="weight terms"):
        d.frame(gravity=9.81)
    assert (d.wires is None) == (code == 2)


def test_offset_platform_and_monopile(tmp_path):
    K = np.diag([2e9, 2e9, 1e9, 2e11, 2e11, 1e10])
    text = "2  tow_support:\n" + platform(20.0, K, 0 * K, cm="0.0 1.5 -2.5")
    f = write(tmp_path, support=text, conn=3, radius=40.0).frame()
    np.testing.assert_allclose(f.xyz[[0, -1], 2], [-20.0, 40.0])
    np.testing.assert_allclose(f._matrix[0][1][:3], [1.5, -2.5, 20.0])
    np.testing.assert_array_equal(f.fixed[0], [False, False, True, False, False, True])


def test_errors_name_the_line(tmp_path):
    write(tmp_path)
    p = tmp_path / "deck.bmi"
    text = p.read_text()
    p.write_text(text.replace("60.0  radius:", "sixty  radius:"))
    with pytest.raises(ValueError, match=r"line 9: expected a number for radius in 'sixty"):
        bmodes.read(p)
    p.write_text(text.replace("0.9 1.0", "0.9"))
    with pytest.raises(ValueError, match="el_loc"):
        bmodes.read(p)
    p.write_text(text[:400])
    with pytest.raises(ValueError, match="ends too early"):
        bmodes.read(p)


# First ten frequencies (Hz) in the output files shipped with BModes v3.00
CERT = {
    "Test01_nonunif_blade": [1.7517, 1.9444, 4.1912, 6.3492, 8.2913, 10.250, 14.021, 14.536, 18.855, 21.607],
    "Test03_tower": [0.42074, 0.42099, 1.9573, 2.4718, 2.5392, 5.1412, 5.2958, 10.001, 11.107, 11.115],
    "Test04_wires_supported_tower": [1.1429, 1.1500, 1.9621, 5.2074, 5.4164, 9.9210, 19.273, 19.279, 19.948, 26.792],
}


@pytest.mark.parametrize("name", CERT)
def test_original_bmodes_certification(name):
    """Needs a copy of github.com/old-NWTC/BModes; point BMODES_DIR to it.

    Test02 is left out: BModes ignores the centrifugal pull of a blade tip mass, which
    gradframe includes (see test_rotating_blade_with_tip_mass_table in test_physics.py)."""
    path = pathlib.Path(os.environ.get("BMODES_DIR", "")) / "CertTest" / f"{name}.bmi"
    if "BMODES_DIR" not in os.environ or not path.exists():
        pytest.skip("BMODES_DIR is not set")
    q = bmodes.read(path).model(rotary_inertia=False, legacy_tip_mass=True).modes(10)
    blade = "blade" in name
    np.testing.assert_allclose(q.freq[:6], CERT[name][:6], rtol=3e-3 if blade else 2e-4)
    np.testing.assert_allclose(q.freq, CERT[name], rtol=1.2e-2 if blade else 1.2e-3)
