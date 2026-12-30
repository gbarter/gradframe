# gradframe

[![Tests](https://github.com/gbarter/gradframe/actions/workflows/tests.yml/badge.svg)](https://github.com/gbarter/gradframe/actions/workflows/tests.yml)

Static, modal and buckling analysis of 3D frames, towers, blades and floating
structures, with exact Jacobians of every output with respect to every input.
The aim is to combine what pyFrame3DD and pyBModes do in one small C++17 library
that is easy to call from Python.

Status: under development. The solver, derivatives and OpenMDAO component are
tested; released packages and a standalone executable are still to come.

## Install

From a copy of the repository, with a C++17 compiler (Visual Studio 2022 or newer on Windows):

```sh
python -m pip install .
```

or with everything, including the compiler, from conda-forge:

```sh
conda env create -f environment.yml
conda activate gradframe
python -m pip install . --no-build-isolation --no-deps
```

The Eigen headers are included in `third_party/eigen-5.0.1`; nanobind and Meson are fetched
by pip or Conda.

## Test

```sh
python -m pytest            # python -m pip install ".[test]" adds what the tests use
```

For development on macOS or Linux, `make` builds next to the sources and `make test` runs the
tests there. Every push is built and tested on Linux, Windows and macOS with packages from
PyPI and from conda-forge (`.github/workflows/tests.yml`).

## Example

```python
import numpy as np
from gradframe import Frame, tube

z = np.linspace(0, 90, 21)
f = Frame.line(np.c_[0*z, 0*z, z]).fix(0)
f.set_sections(**tube(D=np.linspace(6, 4, 20), t=0.03, E=2.1e11, G=8.08e10, rho=7850))
f.add_mass(20, 3.5e5, cg=(-0.4, 0, 2.0), inertia=(4.4e7, 2.4e7, 2.5e7))
f.add_case(gravity=(0, 0, -9.81), geometric=True).add_node_force(20, [8e5, 0, 0])
m = f.build()

print(m.static().disp[-1])
q = m.modes(10)
print(q)                                   # frequencies with FA/SS/torsion names
fits = q.elastodyn("tower")                # TwFAM1Sh, ...
J = m.jacobian(["case0.disp", "freq"])     # {("freq", "section"): array, ...}
dfit = q.polynomial_jacobian(fits["TwFAM1Sh"], "section")
```

`gradframe.omdao.FrameComp` wraps a model as an OpenMDAO component.

### Dynamic analyses and adjoints

`matrices()` gives the stiffness and mass matrices at the solution of a load case, and `reverse()` the derivatives of a
weighted sum of any outputs with respect to all inputs, at a cost that hardly depends on the number of either. In a
frequency domain analysis with `Z(w) = K + i w B - w^2 M`, responses `X(w)` and adjoint vectors `Y(w)`, the sums over all
frequencies are the weights, so that one product serves them all:

```python
A = m.matrices()                           # A.stiffness, A.mass_matrix, and those of the elements
WK = -np.einsum("fi,fj->ij", Y, X).real
WM = np.einsum("f,fi,fj->ij", w**2, Y, X).real
g = m.reverse({"case0.stiffness": WK, "case0.mass_matrix": WM})  # {"section": array, "xyz": array, ...}
```

## Floating turbines

```python
K = np.diag([4.118e4, 4.118e4, 3.4488e5, -4.688e9, -4.688e9, 1.099e8])  # hydrostatics + moorings
K[0, 4] = K[4, 0] = -2.821e6
K[1, 3] = K[3, 1] = 2.821e6
A = np.diag([7.98e6, 7.98e6, 2.4e5, 3.79e10, 3.79e10, 0.0])             # added mass
A[0, 4] = A[4, 0] = -4.83e8
A[1, 3] = A[3, 1] = 4.83e8

z = np.linspace(10, 87.6, 21)
t = Frame.line(np.c_[0*z, 0*z, z])
t.set_sections(**tube(D=np.linspace(6.5, 3.87, 20), t=0.023, E=2.1e11, G=8.08e10, rho=8500))
t.add_mass(20, 3.47e5, cg=(-0.4, 0, 1.96), inertia=(4.4e7, 2.4e7, 2.5e7))
t.add_platform(0, mass=7.466e6, cg=(0, 0, -89.9), inertia=(4.23e9, 4.23e9, 1.64e8), K=K, M=A)
t.add_case(gravity=(0, 0, -9.80665), geometric=True)
print(t.build().modes(10))                                       # surge ... yaw, then tower modes
clamped = t.clamped(0).build().modes(10).elastodyn("tower")      # the basis ElastoDyn expects
```

- `K` follows the WAMIT convention: buoyancy included, weight left out. gradframe adds
  the weight terms itself from gravity. If `K` already contains them, as in BModes
  decks, leave gravity out.
- Buoyancy balances the weight of the model as built. It then stays fixed, so adding mass
  later through `Model.set` makes the platform sink.
- `K`, moorings and added mass are constant matrices, with no frequency dependence. Their
  rotations are the components of the rotation vector. At several degrees of tilt, roll,
  pitch and yaw frequencies depend on that choice.

## Rectangular and stiffened members

```python
from gradframe import sections

steel = dict(E=2.1e11, G=8.08e10, rho=7850)
pontoon = sections.box(width=8, depth=5, t=0.03, **steel, t_side=0.025,
                       stringers=(5, 3), stringer_h=0.25, stringer_tw=0.012,   # flat bars; add _bf, _tf for T
                       webs=(1, 0), t_web=0.02,                                # longitudinal bulkhead
                       ring_h=0.6, ring_tw=0.015, ring_spacing=2.5)            # smeared ring frames
x = np.linspace(0, 40, 9)
p = Frame.line(np.c_[x, 0*x, 0*x]).fix(0)
p.orient([0, 1, 0]).set_section(pontoon)                                       # width along global y
for s in (0.25, 0.5, 0.75):                                                    # transverse bulkheads
    p.add_element_mass(*p.locate(range(8), s), **pontoon.bulkhead(0.02).args)
mp = p.build()
mp.modes(6)
J = mp.jacobian("freq", ["section", "element_mass"])
d = pontoon.chain(J["freq", "section"])        # {"width": ..., "stringer_h": ..., ...}
```

- `sections.box` and `sections.cylinder` take stringers, ring frames and, for boxes,
  longitudinal bulkheads. `sections.thin_wall` accepts any connected layout of flat plates
  and `sections.rectangle` gives solid sections. `set_section(section, elems)` assigns
  different sections to different members.
- Parts along the member contribute stiffness and mass, including multi-cell torsion, shear
  and shear-centre offsets. Parts across the member contribute mass and weight only.
  Neither needs extra nodes.
- All dimensions have exact derivatives: `Section.chain`, `Lump.chain`, or
  `gradframe.omdao.SectionComp` for section dimensions in OpenMDAO.
- Not modelled: local plate and stiffener buckling, shear lag, warping restraint, and the
  local flexibility of joints.

## Rigid joints and offsets

Members normally meet at a node. Where a pontoon meets a wide column, or a beam sits
off-centre, link the beam rigidly to the node:

```python
x = np.linspace(0, 50, 9)
j = Frame.line(np.c_[x, 0*x, 0*x]).fix(0).fix(8).set_section(pontoon)
j.set_node_radius(0, 4.5, elems=[0]).set_node_radius(8, 4.5, elems=[7])   # stop at the column walls
j.set_end_offset(0, start=[0, 0, -0.5]).set_end_offset(7, end=[0, 0, -0.5])   # and 0.5 m below the nodes
j.space_nodes(range(8))                                                   # equal elements in between
mj = j.build()
mj.modes(4)
dr = mj.jacobian("freq", ["end_radius", "end_offset"])
```

- `set_node_radius` shortens every member at a node unless `elems` is given; list the
  braces and leave out the column that passes through. `set_end_radius` works on elements
  directly, along the member; `set_end_offset` takes any global vector.
- Links have no mass, so steel inside the column is not counted twice. Element forces,
  stations, loads and inner masses refer to the beam between the links.
- Links follow large joint rotations. Joints are fully rigid; local flexibility of the
  column wall is not modelled.
- pyFrame3DD's node radius shortens the beam but leaves out the lever arm of the rigid
  part, so its support moments do not balance the loads. Results differ for that reason.

## BModes input files

```python
from gradframe import bmodes

deck = bmodes.read("OC3Hywind.bmi")      # also reads the section table named in the file
print(deck.model().modes(10))
frame = deck.frame(refine=2)             # a Frame, to change before building
```

Blades, towers, tension wires, platforms and monopiles are supported. Results differ from
BModes in three ways:

- Section rotary inertia in bending is included; `rotary_inertia=False` leaves it out.
- BModes v3.00 reads `cm_axial` into the variable for `cm_loc`, so its cantilevered towers
  use the axial offset of the top mass as a transverse one. gradframe uses both offsets as
  documented; `legacy_tip_mass=True` reproduces BModes.
- BModes leaves out the centrifugal pull of a blade tip mass; gradframe includes it.

## Theory in brief

- Two-node, 12-degree-of-freedom beams. The stiffness comes from exact
  integration of the section compliance, so there is no shear locking. Sections
  are isotropic or full 6x6 stiffness and mass matrices.
- `geometric=True` solves for equilibrium in the deflected position. It uses the
  second-order strain energy of the internal forces and moments, which covers P-delta,
  shortening due to bending and lateral-torsional buckling. Modes use the exact
  derivative of the same equations. The strains are measured in axes that turn with each
  element, so deflections and rotations can be large as long as each element bends only
  moderately. Results agree with GXBeam and with exact solutions for beams bent by 80% of
  their length. Offset masses and buoyancy follow finite rotations. Rotations are given as
  rotation vectors.
- Rotating cases include centrifugal stiffening and spin softening. Gyroscopic
  (Coriolis) terms are not included, as in BModes.
- Modes are found with a block Krylov solver. Non-symmetric support matrices are
  handled with left and right vectors.
- Element derivatives use forward automatic differentiation. Displacement and mode
  derivatives solve the differentiated equations with the assembled matrices.
- `Model.set` also takes complex numbers with tiny imaginary parts, for the complex step
  method. In OpenMDAO use `check_partials(method="cs")` after
  `setup(force_alloc_complex=True)`.
- Section rotary inertia in bending is included. BModes and pyBModes leave it out,
  which changes higher tower modes by roughly 0.05-0.3 %.

A shape in a repeated pair has no unique derivative for inputs that mix the pair.
`Model.mode_coupling()` identifies those inputs.

## Coverage

| Feature | pyFrame3DD | pyBModes | gradframe |
| --- | --- | --- | --- |
| General 3D frames, all load types, reactions, internal forces | yes | no | yes |
| Thermal loads, prescribed displacements | yes | no | yes |
| Axial-force stiffness | yes | yes | yes |
| Linear buckling | no | no | yes |
| Rotating blades, offsets, twist | no | yes | yes |
| Platform matrices, soil springs, tension wires | springs only | yes | yes |
| Springs along elements that vary linearly within them | no | no | yes |
| Floating platform with weight and buoyancy in equilibrium | no | rigid-body terms only | yes |
| Mode naming, ElastoDyn polynomials | no | yes | yes |
| Jacobians | no | no | yes |
| Rigid node radius | shortening only | no | yes |
| Rigid end offsets | no | no | yes |
| Matrix condensation | yes | no | no |
| Mass inside an element (bulkheads, equipment) | yes | yes | yes |
| Rectangular, stiffened and multi-cell section properties | no | no | yes |
| BModes input files | no | yes | yes |
| Other readers (ElastoDyn, WindIO, WAMIT, MoorDyn), Campbell, reports | no | yes | no |

## Tests

`tests/` checks closed-form results, published rotating-beam frequencies, all
decks bundled with pyBModes, pyFrame3DD on its example B and a tower, GXBeam on eleven
frames, towers, blades and floating spars, GXBeam's 2D section analysis on five stiffened
boxes, and Jacobians against the complex step method, which is exact to rounding, and
against finite differences.
GXBeam results are stored, so Julia is only needed to regenerate them:

```sh
python tests/gxbeam_cases.py
julia --project=tests/gxbeam tests/gxbeam/run.jl
python tests/section_cases.py
julia --project=tests/gxbeam tests/gxbeam/sections.jl
```
 Comparison tests are skipped if pyBModes,
pyFrame3DD or OpenMDAO is missing. Set `BMODES_DIR` to a copy of
[old-NWTC/BModes](https://github.com/old-NWTC/BModes) to run its certification cases too.

## Naming of tower directions

x is fore-aft (surge) and y is side-side (sway); change this with
`Model.set_mode_axes`. For the tower decks bundled with pyBModes, its "fore-aft"
family is the motion along y in these axes, so FA and SS appear exchanged. See
`tests/test_pybmodes.py`.

## Licence

Apache License 2.0, see `LICENSE`. Eigen is distributed under the Mozilla Public License 2.0
and other licences listed in `third_party/eigen-5.0.1`. Ideas for mode identification come
from [pyBModes](https://github.com/SMI-Lab-Inha/pyBModes) (Apache-2.0). No code comes from
Frame3DD or pyFrame3DD, which are only used for comparison in the tests.
