"""Stiffened boxes drawn as unions of rectangles, for a 2D finite-element check.

python tests/section_cases.py  writes the input of tests/gxbeam/sections.jl .
"""
import json
import pathlib

from gradframe import sections

HERE = pathlib.Path(__file__).parent / "gxbeam"
STEEL = dict(E=2.1e11, G=8.08e10, rho=7850.0)
B, D, T, TS = 1.0, 0.7, 0.012, 0.009
bar = dict(stringer_h=0.08, stringer_tw=0.01)
tee = dict(bar, stringer_bf=0.05, stringer_tf=0.012)
CASES = {
    "box": dict(),
    "one web": dict(webs=(1, 0), t_web=0.01),
    "webs both ways": dict(webs=(2, 1), t_web=0.008),
    "flat bars": dict(stringers=(3, 2), **bar),
    "tees and web": dict(stringers=(1, 1), webs=(1, 0), t_web=0.01, **tee),
}


def section(name):
    return sections.box(B, D, T, **STEEL, t_side=TS, **CASES[name])


def rectangles(webs=(0, 0), t_web=0, stringers=(0, 0), stringer_h=0, stringer_tw=0, stringer_bf=0, stringer_tf=0):
    b, d = B - TS, D - T
    r = [[-B / 2, B / 2, s * d / 2 - T / 2, s * d / 2 + T / 2] for s in (-1, 1)]
    r += [[s * b / 2 - TS / 2, s * b / 2 + TS / 2, -D / 2, D / 2] for s in (-1, 1)]
    y = [b * (i / (webs[0] + 1) - 0.5) for i in range(webs[0] + 2)]
    z = [d * (j / (webs[1] + 1) - 0.5) for j in range(webs[1] + 2)]
    r += [[v - t_web / 2, v + t_web / 2, -d / 2, d / 2] for v in y[1:-1]]
    r += [[-b / 2, b / 2, v - t_web / 2, v + t_web / 2] for v in z[1:-1]]

    def between(c, n):
        return [p + (q - p) * k / (n + 1) for p, q in zip(c[:-1], c[1:]) for k in range(1, n + 1)]
    for v in between(y, stringers[0]):
        for s in (-1, 1):
            a = s * (D / 2 - T)  # inner face
            for w, h0, h1 in ((stringer_tw, 0, stringer_h), (stringer_bf, stringer_h, stringer_h + stringer_tf)):
                if w and h1 > h0:
                    r.append([v - w / 2, v + w / 2, *sorted((a - s * h0, a - s * h1))])
    for v in between(z, stringers[1]):
        for s in (-1, 1):
            a = s * (B / 2 - TS)
            for w, h0, h1 in ((stringer_tw, 0, stringer_h), (stringer_bf, stringer_h, stringer_h + stringer_tf)):
                if w and h1 > h0:
                    r.append([*sorted((a - s * h0, a - s * h1)), v - w / 2, v + w / 2])
    return r


if __name__ == "__main__":
    out = {k: dict(STEEL, rects=rectangles(**v), h=0.02) for k, v in CASES.items()}
    (HERE / "sections.json").write_text(json.dumps(out))
