"""Floating turbines: weight and buoyancy, polynomials, derivatives and published frequencies."""
import numpy as np
import pytest
from gxbeam_cases import no_gravity_spar, spar
from helpers import complex_step, finite_difference

RIGID = {"surge", "sway", "heave", "roll", "pitch", "yaw"}


def test_weight_from_gravity_equals_weight_in_the_stiffness():
    """WAMIT-convention stiffness with gravity, or BModes-style stiffness without it.

    With a real tower gravity also softens the tower, which lowers roll and pitch by 0.7 %;
    a nearly rigid tower removes that."""
    a, b = spar(), no_gravity_spar()
    for f in (a, b):
        f.section[:, 6:8] *= 1e3
    a, b = a.build().modes(6), b.build().modes(6)
    assert set(a.labels[:6]) == set(b.labels[:6]) == RIGID
    for k in RIGID:
        np.testing.assert_allclose(a.freq[a[k]], b.freq[b[k]], rtol=1e-4)


def test_floats_without_drifting():
    """Buoyancy balances weight, so an unloaded turbine barely moves; heave follows F/k."""
    m = spar().build()
    s = m.static()
    assert s.stable and abs(s.disp[0, 2]) < 1e-3
    f = spar()
    f.cases[0].add_node_force(0, [0, 0, 3.4488e5])
    np.testing.assert_allclose(f.build().static().disp[0, 2] - s.disp[0, 2], 1.0, rtol=2e-2)


def test_oc3_published_frequencies():
    """Jonkman (2010), NREL/TP-500-47535: full-system frequencies of the OC3 Hywind."""
    q = spar().build().modes(8)
    for k, f in dict(surge=0.0080, sway=0.0080, heave=0.0324, roll=0.0342, pitch=0.0343, yaw=0.1210).items():
        np.testing.assert_allclose(q.freq[q[k]], f, rtol=3e-2)


def test_unstable_platform_is_reported():
    f = spar()
    f._matrix[0][1][3 + 21] -= 1e10  # roll stiffness
    m = f.build()
    assert not m.static().stable
    assert m.modes(8).freq[0] < 0


def test_large_thrust_converges():
    s = spar(thrust=1.5e6).build().static()
    assert s.converged and s.stable and np.degrees(s.disp[0, 4]) > 5


def test_jacobians():
    n = 6
    m = spar(n, thrust=4e5).build()
    q = m.modes(8)
    names = ["section", "point_mass", "node_matrix", "case0.node_force", "case0.arm_force"]
    J = m.jacobian(["case0.disp", "freq"], names)
    big = {"case0.disp": np.tile(np.repeat(np.abs(m.static().disp).reshape(-1, 2, 3).max((0, 2)), 3), n + 1), "freq": q.freq}
    for w in names:
        outputs = lambda m: {"case0.disp": m.static().disp, "freq": m.modes(8).freq}
        for (ref, sc), tol in ((complex_step(m, w, outputs), 1e-10), (finite_difference(m, w, outputs, rel=1e-4), 2e-5)):
            for o, F in ref.items():
                err = np.abs(J[o, w] - F) * sc / big[o][:, None]
                assert err.max() < tol * max(1.0, (np.abs(F) * sc / big[o][:, None]).max()), (o, w, err.max())


def test_clamped_basis_for_elastodyn():
    """ElastoDyn wants clamped-base shapes; clamped() gives them from the floating model."""
    f = spar()
    q = f.clamped(0).build().modes(10)
    assert not q.is_rigid.any()
    fits = q.elastodyn("tower")
    assert set(fits) == {"TwFAM1Sh", "TwFAM2Sh", "TwSSM1Sh", "TwSSM2Sh"}
    free = f.build().modes(10)
    assert free.freq[free["FA1"]] > 1.2 * q.freq[q["FA1"]]


def test_coupled_polynomials_match_pybmodes():
    pytest.importorskip("pybmodes")
    from pybmodes.elastodyn import compute_tower_params
    from pybmodes.elastodyn.diagnostics import _drop_rigid_body_shapes
    from test_pybmodes import TOWERS, compare_fits, solve
    done = 0
    for path in TOWERS:
        b, q, ref = solve(path, 16)
        if b.hub_conn != 2:
            continue
        mine, theirs = q.elastodyn("tower"), compute_tower_params(_drop_rigid_body_shapes(ref))
        # SS2 is left out: pyBModes measures its torsion share differently and picks a later mode
        for k, other in (("TwFAM1Sh", "TwSSM1Sh"), ("TwFAM2Sh", "TwSSM2Sh"), ("TwSSM1Sh", "TwFAM1Sh")):
            compare_fits(mine[k], getattr(theirs, other), 1e-6)
        done += 1
    assert done == 5
