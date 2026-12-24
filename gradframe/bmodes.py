"""Read BModes input files (.bmi and section-property tables).

    from gradframe import bmodes
    deck = bmodes.read("OC3Hywind.bmi")
    model = deck.model()
    print(model.modes(10))

Accepted variants: blades and towers, tension wires, platforms and monopiles, both numberings
of tow_support used by BModes v3 (platform = 1 or 2), and the pinned root (hub_conn = 4) of
pyBModes.  The layout follows the BModes v3 manual and source.

Axes of the model: z runs along the span from the axis of rotation or, for towers, up from the
tower base.  For towers x is fore-aft (surge) and y side-side (sway).  For blades y is flap,
x is edge, and the rotor turns about y.

Differences from BModes: section rotary inertia in bending is included, a blade tip mass adds
its centrifugal pull, and a coned blade is first brought to its steady deflection.  The
options of Deck.frame reproduce the simplifications of BModes where that is useful.
"""
from __future__ import annotations

import pathlib
from types import SimpleNamespace

import numpy as np

from .frame import Frame

_COLUMNS = ("span_loc", "str_tw", "tw_iner", "mass_den", "flp_iner", "edge_iner", "flp_stff", "edge_stff",
            "tor_stff", "axial_stff", "cg_offst", "sc_offst", "tc_offst")
_SCALES = ("mass_den", "flp_iner", "edge_iner", "flp_stff", "edge_stff", "tor_stff", "axial_stff",
           "cg_offst", "sc_offst", "tc_offst")
_TIP = ("mass", "cm_loc", "cm_axial", "ixx", "iyy", "izz", "ixy", "izx", "iyz")


def _number(token):
    try:
        v = float(token.strip("'\"").lower().replace("d", "e"))
    except ValueError:
        return None
    return v if np.isfinite(v) else None


class _Lines:
    """Walks through a file; blank lines are skipped and errors name the line."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.lines = self.path.read_text(encoding="latin-1").splitlines()
        self.at = 0

    def fail(self, what):
        shown = self.lines[self.at - 1].strip() if 0 < self.at <= len(self.lines) else ""
        raise ValueError(f"{self.path}, line {self.at}: {what}" + (f" in {shown[:80]!r}" if shown else ""))

    def line(self):
        while self.at < len(self.lines):
            self.at += 1
            if self.lines[self.at - 1].strip():
                return self.lines[self.at - 1].strip()
        self.fail("the file ends too early")

    skip = line

    def starts_with_number(self):
        at = self.at
        try:
            return _number(self.line().split()[0]) is not None
        except ValueError:
            return False
        finally:
            self.at = at

    def value(self, name):
        v = _number(self.line().split()[0])
        if v is None:
            self.fail(f"expected a number for {name}")
        return v

    def integer(self, name):
        v = self.value(name)
        if v != int(v):
            self.fail(f"expected a whole number for {name}")
        return int(v)

    def text(self):
        s = self.line()
        return s[1:].split(s[0])[0] if s[0] in "'\"" else s.split()[0]

    def values(self, n, name):
        """n numbers, which may continue over several lines."""
        out = []
        while len(out) < n:
            v = [_number(t) for t in self.line().split()[:n - len(out)]]
            if None in v:
                self.fail(f"expected {n} numbers for {name}, found {len(out) + v.index(None)}")
            out += v
        return np.array(out)

    def matrix(self, n, name):
        self.skip()
        return np.array([self.values(n, name) for _ in range(n)])

    def leading(self, name):
        """One number, or three when horizontal offsets are given as well (pyBModes extension)."""
        v = []
        for t in self.line().split():
            if _number(t) is None:
                break
            v.append(_number(t))
        if len(v) not in (1, 3):
            self.fail(f"expected 1 or 3 numbers for {name}")
        return np.array(v + [0.0, 0.0])[:3]

    def distribution(self, name):
        self.skip()
        n = self.integer(f"number of {name} stations")
        if n == 0:
            for _ in range(2):  # unused rows are usually still there
                if self.starts_with_number():
                    self.skip()
            return np.zeros(0), np.zeros(0)
        return self.values(n, f"positions of {name}"), self.values(n, name)


class Deck(SimpleNamespace):
    """Contents of a BModes input, under the names used in the file.

    Main fields: title, beam_type (1 blade, 2 tower), hub_conn, rot_rpm (with its multiplier),
    radius, hub_rad, precone, bl_thp, tip, scale, el_loc, sections (table columns by name,
    unscaled), wires and platform (None when absent).  Change fields before calling frame().
    """

    @property
    def blade(self):
        return self.beam_type == 1

    @property
    def base(self):
        """Height of the flexible beam's lower end: hub radius, or tower base above MSL or ground."""
        return self.hub_rad - (self.platform.draft if self.platform else 0.0)

    def frame(self, refine=1, rotary_inertia=True, gravity=0.0, legacy_tip_mass=False):
        """Build a gradframe.Frame.

        refine            split every element of the file into this many
        rotary_inertia    BModes leaves out the rotary inertia of the section in bending; False
                          reproduces that
        gravity           adds the weight of tower and tower-top mass as a softening effect.
                          BModes has no gravity.  Not for floating decks, whose stiffness
                          matrices already contain weight terms.
        legacy_tip_mass   BModes v3.00 overwrites cm_loc with cm_axial, so cantilevered decks
                          get the axial offset as a transverse one.  True reproduces that.
        """
        k = np.arange(len(self.el_loc))
        s = np.interp(np.linspace(0, k[-1], refine * k[-1] + 1), k, self.el_loc)
        floating = self.platform is not None and self.hub_conn == 2
        length = self.radius - self.base
        z, mid = s * length, 0.5 * (s[1:] + s[:-1])
        p = {c: np.interp(mid, self.sections["span_loc"], self.sections[c]) * self.scale.get(c, 1.0) for c in _COLUMNS}
        n, m = len(mid), p["mass_den"]

        # element axes: local y = global y (flap), local z = -x, so edge offsets change sign for towers
        side = 1.0 if self.blade else -1.0
        tension = side * (p["tc_offst"] - p["sc_offst"])
        K, M = np.zeros((n, 6, 6)), np.zeros((n, 6, 6))
        K[:, 0, 0] = p["axial_stff"]
        K[:, 1, 1] = K[:, 2, 2] = p["axial_stff"]  # not used: BModes beams are shear rigid
        K[:, 3, 3], K[:, 4, 4], K[:, 5, 5] = p["tor_stff"], p["edge_stff"], p["flp_stff"]
        K[:, 0, 4] = K[:, 4, 0] = p["axial_stff"] * tension  # edge_stff is about the shear centre
        # section inertia about its own axes, turned from the inertia to the structural twist
        a = np.radians(p["tw_iner"] - p["str_tw"]) if self.blade else np.zeros(n)
        mean, half = 0.5 * (p["edge_iner"] + p["flp_iner"]), 0.5 * (p["edge_iner"] - p["flp_iner"])
        on = 1.0 if rotary_inertia else 1e-6
        for i in range(3):
            M[:, i, i] = m
        M[:, 3, 3] = 2 * mean
        M[:, 4, 4], M[:, 5, 5] = on * (mean + half * np.cos(2 * a)), on * (mean - half * np.cos(2 * a))
        M[:, 4, 5] = M[:, 5, 4] = -on * half * np.sin(2 * a)
        cg = side * p["cg_offst"]
        M[:, 0, 4] = M[:, 4, 0] = m * cg
        M[:, 1, 3] = M[:, 3, 1] = -m * cg

        f = Frame.line(np.c_[0 * z, 0 * z, z + self.base], shear=False, wagner=False)
        f.set_section_matrices(K, M, roll=-np.radians(p["str_tw"] + self.bl_thp) if self.blade else None)
        if self.hub_conn == 1:
            f.fix(0)
        elif self.hub_conn in (3, 4):
            f.fix(0, ["z", "rz"] if self.hub_conn == 3 else ["x", "y", "z", "rz"])

        t = self.tip
        if t.mass > 0 or max(t.ixx, t.iyy, t.izz) > 0:
            swap = legacy_tip_mass and self.hub_conn == 1
            across, along = (t.cm_axial, 0.0) if swap else (t.cm_loc, t.cm_axial)
            if self.blade:  # tip-section axes: x normal to the chord, y along it
                f.add_mass(n, t.mass, cg=(-across, 0, along), inertia=(t.iyy, t.ixx, t.izz, t.ixy, t.iyz, t.izx))
            else:
                f.add_mass(n, t.mass, cg=(across, 0, along), inertia=(t.ixx, t.iyy, t.izz, t.ixy, t.izx, t.iyz))
        if self.wires is not None:
            w = self.wires
            for count, node, k_wire, angle in zip(w.n_wires, w.node_attach, w.wire_stfness, w.th_wire):
                k = count * k_wire * np.cos(np.radians(angle)) ** 2
                f.add_node_matrix((int(node) - 1) * refine, K=[k, k, 0, 0, 0, 0])
        if self.platform is not None:
            q = self.platform
            inertia = np.diag([q.mass_pform] * 3 + [0.0] * 3)
            inertia[3:, 3:] = q.i_matrix_pform
            f.add_node_matrix(0, M=inertia, offset=(*q.cm_xy, -q.cm_pform - self.base))
            f.add_node_matrix(0, K=q.hydro_K + q.mooring_K, M=q.hydro_M, offset=(*q.ref_xy, -q.ref_msl - self.base))
            if len(q.distr_k):
                k = np.interp(mid * length, q.z_distr_k, q.distr_k, left=0, right=0)
                f.foundation = np.c_[k, k, np.zeros((n, 4))]
            if len(q.distr_m):
                k = np.interp(mid * length, q.z_distr_m, q.distr_m, left=0, right=0)
                f.added_mass = np.c_[0 * k, k, k]
        if self.rot_rpm and self.blade:
            w, cone = self.rot_rpm * np.pi / 30, np.radians(self.precone)
            f.add_case(omega=(0, w * np.cos(cone), w * np.sin(cone)), geometric=True)
        elif gravity:
            if floating:
                raise ValueError("platform matrices of a floating BModes deck already contain weight terms; leave gravity out")
            f.add_case(gravity=(0, 0, -gravity), geometric=True)
        return f

    def model(self, **options):
        """Build a Model whose modes are named flap ('FA') and edge ('SS') for blades."""
        m = self.frame(**options).build()
        return m.set_mode_axes(dir1=(0, 1, 0)) if self.blade else m


def read_sections(path):
    """Section-property table as {column: values}."""
    f = _Lines(path)
    f.at = 1  # title, possibly blank
    n = f.integer("n_secs")
    f.skip()
    f.skip()
    rows = np.array([f.values(len(_COLUMNS), "a section row") for _ in range(n)])
    if n < 2 or np.any(np.diff(rows[:, 0]) < 0):
        raise ValueError(f"{path}: needs at least two stations in increasing order")
    return dict(zip(_COLUMNS, rows.T))


def _wires(f):
    f.skip()
    n = f.integer("n_attachments")
    if n == 0:
        return None
    return SimpleNamespace(**{k: f.values(n, k) for k in ("n_wires", "node_attach", "wire_stfness", "th_wire")})


def _platform(f):
    p = SimpleNamespace(draft=f.value("draft"))
    p.cm_pform, *p.cm_xy = f.leading("cm_pform")
    p.mass_pform = f.value("mass_pform")
    p.i_matrix_pform = f.matrix(3, "i_matrix_pform")
    p.ref_msl, *p.ref_xy = f.leading("ref_msl")
    p.hydro_M, p.hydro_K, p.mooring_K = (f.matrix(6, k) for k in ("hydro_M", "hydro_K", "mooring_K"))
    p.z_distr_m, p.distr_m = f.distribution("distr_m")
    p.z_distr_k, p.distr_k = f.distribution("distr_k")
    return p


def read(path, sections=None):
    """Parse a .bmi file and the section table it names.  sections overrides that file name."""
    f = _Lines(path)
    d = Deck(path=f.path, title=f.lines[1].strip() if len(f.lines) > 1 else "", wires=None, platform=None)
    f.at = 2
    f.skip()  # general parameters
    f.skip()  # echo
    d.beam_type = f.integer("beam_type")
    if d.beam_type not in (1, 2):
        f.fail("beam_type must be 1 or 2")
    d.rot_rpm = f.value("rot_rpm") * f.value("rpm_mult")
    d.radius, d.hub_rad = f.value("radius"), f.value("hub_rad")
    d.precone, d.bl_thp = f.value("precone"), f.value("bl_thp")
    d.hub_conn = f.integer("hub_conn")
    if d.hub_conn not in (1, 2, 3, 4):
        f.fail("hub_conn must be 1, 2, 3 or 4")
    d.modepr = f.integer("modepr")
    f.skip()  # TabDelim
    f.skip()  # mid_node_tw
    f.skip()
    d.tip = SimpleNamespace(**{k: f.value(k) for k in _TIP})
    f.skip()
    if f.integer("id_mat") != 1:
        f.fail("only isotropic material (id_mat = 1) is supported")
    name = f.text()
    f.skip()
    d.scale = {k: f.value(f"multiplier of {k}") for k in _SCALES}
    f.skip()
    n = f.integer("nselt")
    f.skip()
    d.el_loc = f.values(n + 1, "el_loc")
    if n < 1 or abs(d.el_loc[0]) > 1e-9 or abs(d.el_loc[-1] - 1) > 1e-9 or np.any(np.diff(d.el_loc) <= 0):
        f.fail("el_loc must increase from 0 to 1")
    if not d.blade:
        f.skip()
        kind = f.integer("tow_support")
        if kind == 2 or kind == 1 and f.starts_with_number():
            d.platform = _platform(f)
            if kind == 1:  # this variant ends with tension wires
                d.wires = _wires(f)
        elif kind == 1:
            d.wires = _wires(f)
        elif kind != 0:
            f.fail("tow_support must be 0, 1 or 2")
        if d.wires is not None and np.any((d.wires.node_attach < 2) | (d.wires.node_attach > n + 1)):
            f.fail("node_attach must lie between 2 and nselt + 1")
    d.sections = read_sections(f.path.parent / name if sections is None else sections)
    return d
