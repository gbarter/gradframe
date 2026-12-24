"""The OpenMDAO component, checked with check_partials and in a small optimisation."""
import numpy as np
import pytest

om = pytest.importorskip("openmdao.api")
from helpers import STEEL, kitchen_sink, scales  # noqa: E402

from gradframe import Frame, tube  # noqa: E402
from gradframe.omdao import FrameComp  # noqa: E402


def problem(model, **kw):
    p = om.Problem(reports=False)
    p.model.add_subsystem("frame", FrameComp(model=model, **kw), promotes=["*"])
    p.setup(force_alloc_complex=False)
    p.run_model()
    return p


def check(p, model, tol):
    """check_partials with a step suited to the size of each input."""
    comp = p.model.frame
    for n in comp._in:
        opts = dict(step=1e-5 * float(np.median(scales(model, n))))
        if n == "point_mass":  # mixes masses, offsets and inertias
            opts = dict(step=1e-5, step_calc="rel_element", minimum_step=1e-5)
        comp.set_check_partial_options(wrt=n.replace(".", "_"), form="central", **opts)
    data = p.check_partials(out_stream=None, compact_print=True)["frame"]
    for (of, wrt), d in data.items():
        f, a = d["J_fd"], d["J_fwd"]
        assert np.abs(f - a).max() <= tol * max(np.abs(f).max(), np.abs(a).max(), 1e-300), (of, wrt)


def asymmetric_tower(n=8):
    z = np.linspace(0, 90.0, n + 1)
    f = Frame.line(np.c_[0 * z, 0 * z, z]).fix(0)
    zm = (z[1:] + z[:-1]) / 180
    s = tube(6 - 2 * zm, 0.035 - 0.015 * zm, **STEEL)
    s["Iz"] = 1.2 * s["Iz"]
    f.set_sections(**s)
    f.add_mass(n, 3.5e5, cg=(-0.4, 0, 2.0), inertia=(4e7, 2.4e7, 2.5e7, 0, 1e6, 0))
    f.add_case(gravity=(0, 0, -9.81), geometric=True).add_node_force(n, [8e5, 0, 0])
    return f.build()


def test_partials_static():
    m = kitchen_sink(False, False).build()
    p = problem(m, inputs=["section", "roll", "case0.node_force", "point_mass"],
                outputs=["mass", "cg", "case0.disp", "case0.reactions", "case0.section_forces"])
    check(p, m, 1e-4)


def test_partials_modes_and_polynomials():
    m = asymmetric_tower()
    p = problem(m, inputs=["section", "point_mass"], outputs=["freq", "shapes"], n_modes=8, elastodyn="tower")
    assert p["TwFAM1Sh"].shape == (5,)
    check(p, m, 1e-3)


def test_outputs_follow_modes_through_a_crossing():
    x = np.c_[np.zeros((13, 2)), np.linspace(0, 1, 13)]
    f = Frame.line(x, shear=False).fix(0).set_sections(A=1.0, J=1.0, Iy=1e-3, Iz=35e-3, E=1.0, G=1e3, rho=1.0)
    m = f.build()
    p = problem(m, inputs=["section"], outputs=["freq"], n_modes=6)
    before, names = p["freq"].copy(), list(p.model.frame.modes.labels)
    s = p["section"].copy()
    s[:, 5] = 45e-3
    p["section"] = s
    p.run_model()
    after = p["freq"]
    i = names.index("SS1") if before[names.index("SS1")] > before[names.index("FA1")] else names.index("FA1")
    np.testing.assert_allclose(after[i] / before[i], np.sqrt(45 / 35), rtol=2e-2)


def test_optimisation():
    """Lightest tube tower with a minimum first frequency."""
    n = 6
    z = np.linspace(0, 80.0, n + 1)
    f = Frame.line(np.c_[0 * z, 0 * z, z]).fix(0).set_sections(**tube(np.full(n, 5.0), 0.03, **STEEL)).add_mass(n, 3e5)
    m = f.build()

    class Tube(om.ExplicitComponent):
        def setup(self):
            self.add_input("t", np.full(n, 0.03))
            self.add_output("section", m.get("section"))
            self.declare_partials("*", "*", method="cs")

        def compute(self, i, o):
            t, r = i["t"], 2.5
            A, I = 2 * np.pi * r * t, np.pi * r**3 * t
            for k, v in enumerate((A, A / 2, A / 2, 2 * I, I, I)):
                o["section"][:, k] = v
            o["section"][:, 6:] = STEEL["E"], STEEL["G"], STEEL["rho"]

    p = om.Problem(reports=False)
    p.model.add_subsystem("tube", Tube(), promotes=["*"])
    p.model.add_subsystem("frame", FrameComp(model=m, inputs=["section"], outputs=["mass", "freq"], n_modes=4), promotes=["*"])
    p.model.add_design_var("t", lower=0.01, upper=0.1, ref=0.03)
    p.model.add_objective("mass", ref=5e5)
    p.model.add_constraint("freq", lower=0.35, indices=[0], ref=0.3)
    p.driver = om.ScipyOptimizeDriver(optimizer="SLSQP", tol=1e-8, disp=False)
    p.setup()
    p.run_model()
    p.run_driver()
    t = p["t"]
    np.testing.assert_allclose(p["freq"][0], 0.35, rtol=1e-5)
    assert np.all(np.diff(t) < 1e-9) and t[0] > 3 * t[-1]  # thicker towards the base, thin sections at the bound
