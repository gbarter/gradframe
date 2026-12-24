"""Comparison with pyBModes on every deck it ships.

pyBModes leaves out the rotary inertia of the section in bending, so the comparison
models drop it too (rotary_inertia=False).  Both programs use cm_axial of cantilevered
decks as a transverse offset (legacy_tip_mass=True).

Naming: gradframe uses x = fore-aft, y = side-side.  For towers, pyBModes' internal
"flap" plane is the one its roll inertia (ixx) and platform sway act in, i.e. y, and
the original BModes prints it as "s-s".  pyBModes calls it fore-aft when it fits
ElastoDyn polynomials, so the two families are compared crosswise here.
"""
import pathlib
import warnings

import numpy as np
import pytest

from gradframe import bmodes

pybmodes = pytest.importorskip("pybmodes")
from pybmodes.elastodyn import compute_blade_params, compute_tower_params  # noqa: E402
from pybmodes.models import RotatingBlade, Tower  # noqa: E402

ROOT = pathlib.Path(pybmodes.__file__).parent / "_examples" / "sample_inputs"
DECKS = sorted(ROOT.glob("**/*.bmi"))
TOWERS = [p for p in DECKS if p.stem.endswith("_tower") or "topmass" in p.stem]


def solve(path, n=10, **kw):
    b = bmodes.read(path)
    m = b.model(rotary_inertia=False, legacy_tip_mass=True, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cls = RotatingBlade if b.beam_type == 1 else Tower
        ref = (cls(path) if b.beam_type == 1 else cls.from_bmi(path)).run(n)
    return b, m.modes(n), ref


@pytest.fixture(scope="module", params=DECKS, ids=lambda p: p.stem)
def deck(request):
    return request.param, *solve(request.param)


def test_decks_found():
    assert len(DECKS) >= 15


def test_frequencies(deck):
    path, b, q, ref = deck
    a = np.array(ref.frequencies)
    keep = a > 1e-3 * a.max()  # a pinned-free cable has a zero-frequency mode without spin
    tol = 1e-3 if b.beam_type == 1 else 2e-4
    np.testing.assert_allclose(q.freq[:len(a)][keep], a[keep], rtol=tol)
    assert q.count_ok


def test_mode_shapes(deck):
    """MAC of the lateral displacements, comparing subspaces when frequencies nearly repeat."""
    path, b, q, ref = deck
    A = np.array([np.r_[s.lag_disp, s.flap_disp] for s in ref.shapes])
    B = np.concatenate([q.shapes[:len(A), :, 0], q.shapes[:len(A), :, 1]], 1)
    f = np.array(ref.frequencies)
    checked = 0
    for i in range(len(A) - 1):
        lateral = np.abs(q.family_energy[i, :2]).sum()
        if lateral < 0.5 or f[i] < 1e-3 * f.max():
            continue
        near = np.flatnonzero(np.abs(f / f[i] - 1) < 5e-3)
        if near[-1] == len(f) - 1:
            continue  # the partner may be outside the window
        Q, _ = np.linalg.qr(B[near].T)
        captured = np.linalg.norm(Q.T @ A[i]) ** 2 / (A[i] @ A[i])
        assert captured > 0.9995, (i, f[i], q.labels[i], captured)
        checked += 1
    assert checked >= 3


def test_platform_names():
    """Same six names.  Roll and pitch follow the direction of motion (see below)."""
    found = 0
    for path in TOWERS:
        b, q, ref = solve(path)
        if ref.mode_labels is None:
            continue
        found += 1
        assert sorted(q.labels[:6]) == sorted(["surge", "sway", "heave", "roll", "pitch", "yaw"])
        for i, (mine, theirs) in enumerate(zip(q.labels[:6], ref.mode_labels[:6])):
            if mine not in ("roll", "pitch"):
                assert mine == theirs
            # roll moves the tower top along y, pitch along x
            top = np.abs(q.shapes[i, -1, :2])
            if mine in ("roll", "sway"):
                assert top[1] > 100 * top[0]
            if mine in ("pitch", "surge"):
                assert top[0] > 100 * top[1]
    assert found == 5


def compare_fits(mine, theirs, tol):
    s = np.linspace(0, 1, 41)
    P = s[:, None] ** np.arange(2, 7)
    a, b = P @ mine.coeffs, P @ np.asarray(theirs.coefficients())
    np.testing.assert_allclose(a / np.abs(a).max(), b / np.abs(b).max(), atol=tol)


@pytest.mark.parametrize("path", [p for p in DECKS if "blade" in p.stem], ids=lambda p: p.stem)
def test_blade_polynomials(path):
    _, q, ref = solve(path, 14)
    mine, theirs = q.elastodyn("blade"), compute_blade_params(ref)
    for k, fit in mine.items():
        compare_fits(fit, getattr(theirs, k), 2e-3)


@pytest.mark.parametrize("path", TOWERS, ids=lambda p: p.stem)
def test_tower_polynomials(path):
    b, q, ref = solve(path, 12)
    if b.hub_conn != 1:
        pytest.skip("pyBModes' fit takes platform modes as tower modes on floating decks")
    mine = q.elastodyn("tower")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = compute_tower_params(ref)
    for k, other in (("TwFAM1Sh", "TwSSM1Sh"), ("TwFAM2Sh", "TwSSM2Sh"), ("TwSSM1Sh", "TwFAM1Sh"), ("TwSSM2Sh", "TwFAM2Sh")):
        assert abs(mine[k].coeffs.sum() - 1) < 1e-9
        compare_fits(mine[k], getattr(theirs, other), 2e-3)
