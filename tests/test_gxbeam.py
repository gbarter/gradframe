"""Comparison with stored results of GXBeam (geometrically exact beams).

GXBeam's elements are second-order accurate, so its results on two meshes are extrapolated.
Its rotation unknowns are not rotation vectors; only small rotations are compared directly.
"""
import json

import numpy as np
import pytest
from gxbeam_cases import CASES, HERE, MESHES

REF = json.loads((HERE / "reference.json").read_text())


def extrapolate(coarse, fine):
    return fine + (fine - coarse) / ((MESHES[1] / MESHES[0]) ** 2 - 1)


@pytest.mark.parametrize("name", CASES)
def test_gxbeam(name):
    m = CASES[name][0](MESHES[1]).build()
    a, b = (REF[f"{name}|{n}"] for n in MESHES)
    assert m.static().converged
    u, ref = m.static().disp[:, :3], np.array(b["disp"], float)[:, :3]
    ref = ref[:len(u)]  # GXBeam models carry extra nodes for rigid links
    if np.abs(ref).max() > 1e-6:
        assert np.abs(u - ref).max() < 2.5e-3 * np.abs(ref).max()
    # |eigenvalue|: with a mass offset and spin GXBeam's eigenvalues have a real part
    fa, fb = (np.hypot(r["freq"], np.array(r["growth"]) / (2 * np.pi)) for r in (a, b))
    k = min(8, len(fb))
    f = extrapolate(fa[:k], fb[:k])
    tol = np.full(k, 2e-3 if name in ("frame", "rigid joints", "blade swept", "spar thrust") else 5e-4)
    np.testing.assert_array_less(np.abs(m.modes(k).freq / f - 1), tol)
