"""Optional OpenMDAO wrapper.  Importing this module requires openmdao."""
from __future__ import annotations

import numpy as np
import openmdao.api as om

from .modes import track_modes

FITS = {"tower": ("TwFAM1Sh", "TwFAM2Sh", "TwSSM1Sh", "TwSSM2Sh"), "blade": ("BldFl1Sh", "BldFl2Sh", "BldEdgSh")}


def _om(name):
    return name.replace(".", "_")  # OpenMDAO does not allow periods in variable names


class FrameComp(om.ExplicitComponent):
    """Static, modal and buckling outputs of a Model with analytic partials.

    Variables use the names of Model.jacobian with '.' replaced by '_', for example
    input 'case0_node_force' and output 'case0_disp'.  The model keeps its topology.

    With track_modes, 'freq' and 'shapes' keep the order and sign of the first
    evaluation, so an output stays with the same mode when frequencies cross.
    """

    def initialize(self):
        self.options.declare("model", recordable=False, desc="gradframe.Model")
        self.options.declare("inputs", default=None, allow_none=True, desc="input names (default: all)")
        self.options.declare("outputs", types=(list, tuple), desc="names accepted by Model.jacobian")
        self.options.declare("n_modes", default=10, types=int)
        self.options.declare("modal_case", default=0, types=int)
        self.options.declare("n_buckling", default=1, types=int)
        self.options.declare("buckling_case", default=0, types=int)
        self.options.declare("track_modes", default=True, types=bool)
        self.options.declare("elastodyn", default=None, values=[None, "tower", "blade"],
                             desc="also output ElastoDyn mode-shape coefficients")
        self.options.declare("fit_nodes", default=None, allow_none=True, desc="nodes of the fitted member, root first")

    def setup(self):
        opt, m = self.options, self.options["model"]
        self._in = list(m.inputs) if opt["inputs"] is None else list(opt["inputs"])
        self._out = list(opt["outputs"])
        self._fits = FITS.get(opt["elastodyn"], ())
        self._modal = bool(self._fits) or "freq" in self._out or "shapes" in self._out
        for n in self._in:
            self.add_input(_om(n), val=m.get(n))
        self._ref = None
        self._key = None
        res = self._evaluate()
        self._ref = None
        for n in self._out:
            self.add_output(_om(n), val=res[n])
        for n in self._fits:
            self.add_output(n, val=res[n])
        self.declare_partials("*", "*")

    def _evaluate(self):
        opt, m, res = self.options, self.options["model"], {}
        for n in self._out:
            if n in ("mass", "cg"):
                res[n] = np.atleast_1d(getattr(m, n))
            elif n == "buckling":
                res[n] = m.buckling(opt["n_buckling"], opt["buckling_case"])[0]
            elif n not in ("freq", "shapes"):
                case, name = n.split(".")
                res[n] = getattr(m.static(int(case[4:])), name)
        if self._modal:
            q = m.modes(opt["n_modes"], opt["modal_case"])
            k = len(q.freq)
            self._order, self._sign = np.arange(k), np.ones(k)
            if opt["track_modes"]:
                if self._ref is None or len(self._ref.freq) != k:
                    self._ref = q
                else:
                    self._order, _ = track_modes(self._ref, q)
                    A, B = self._ref.shapes.real.reshape(k, -1), q.shapes[self._order].real.reshape(k, -1)
                    self._sign = np.where(np.einsum("ij,ij->i", A, (m._m.mass_matrix() @ B.T).T) < 0, -1.0, 1.0)
            res["freq"] = q.freq[self._order]
            res["shapes"] = q.shapes[self._order] * self._sign[:, None, None]
            self.modes = q
            if self._fits:
                self._fit = q.elastodyn(opt["elastodyn"], opt["fit_nodes"])
                res.update({n: self._fit[n].coeffs for n in self._fits})
        return res

    def _load(self, inputs):
        """Solve for these inputs unless the current solution already belongs to them."""
        m = self.options["model"]
        key = [np.array(inputs[_om(n)]) for n in self._in]
        if self._key is None or any(not np.array_equal(a, b) for a, b in zip(key, self._key)):
            self._key = None
            for n, v in zip(self._in, key):
                m.set(n, v)
            self._res = self._evaluate()
            self._key = key

    def compute(self, inputs, outputs):
        self._load(inputs)
        for n in self._out:
            outputs[_om(n)] = self._res[n]
        for n in self._fits:
            outputs[n] = self._res[n]

    def compute_partials(self, inputs, partials):
        self._load(inputs)
        m = self.options["model"]
        need = list(dict.fromkeys(self._out + (["shapes"] if self._fits else [])))
        J = m.jacobian(need, self._in)
        for o in self._out:
            for w in self._in:
                a = J[o, w]
                if o in ("freq", "shapes"):
                    k = len(self._order)
                    a = a.reshape(k, -1, a.shape[1])[self._order]
                    if o == "shapes":
                        a = a * self._sign[:, None, None]
                    a = a.reshape(-1, a.shape[-1])
                partials[_om(o), _om(w)] = a
        for n in self._fits:
            for w, a in self.modes.polynomial_jacobian(self._fit[n], self._in, J).items():
                partials[n, _om(w)] = a




class SectionComp(om.ExplicitComponent):
    """Section dimensions -> the 'section' input of FrameComp, with analytic partials.

    sections: {prefix: (gradframe.sections.Section, elements)}.  Inputs are named
    prefix_dimension, for example 'pontoon_width', with one value per element.  The model
    must have been built from the same sections; elements not listed keep their values.
    """

    def initialize(self):
        self.options.declare("model", recordable=False, desc="gradframe.Model built with Frame.set_section")
        self.options.declare("sections", types=dict, recordable=False)
        self.options.declare("dimensions", default=None, allow_none=True, desc="names to expose (default: all)")

    def setup(self):
        m, wanted = self.options["model"], self.options["dimensions"]
        self._base = m.get("section")
        self.add_output("section", self._base)
        self._parts = []
        for name, (s, elems) in self.options["sections"].items():
            elems = np.atleast_1d(np.asarray(elems, int))
            s = s.update(**{k: np.broadcast_to(v, len(elems)) for k, v in s.params.items()})
            dims = [k for k in s.params if wanted is None or k in wanted]
            self._parts.append((name, s, elems, dims))
            rows = (elems[:, None] * 42 + np.arange(42)).ravel()
            for k in dims:
                self.add_input(f"{name}_{k}", s.params[k])
                self.declare_partials("section", f"{name}_{k}", rows=rows, cols=np.repeat(np.arange(len(elems)), 42))

    def _updated(self, inputs):
        for name, s, elems, dims in self._parts:
            yield name, s.update(**{k: np.array(inputs[f"{name}_{k}"]) for k in dims}), elems, dims

    def compute(self, inputs, outputs):
        out = self._base.astype(complex) if self.under_complex_step else self._base.copy()
        for _, s, elems, _ in self._updated(inputs):
            out[elems] = s.values
        outputs["section"] = out

    def compute_partials(self, inputs, partials):
        for name, s, _, dims in self._updated(inputs):
            J = s.jacobian()
            for k in dims:
                partials["section", f"{name}_{k}"] = J[k].ravel()
