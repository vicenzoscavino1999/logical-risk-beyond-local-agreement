"""Finite-noise conditional risks for observed unanimous Kunlun syndromes."""
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from nphys_hardware_strata import array, extract, kunlun_costs, mask, retained, seed

KEY = "k4Z1"
# Ordering changes contraction cost only. A closed detector can be checked
# against the target immediately, then removed from the active state.
ORDER = (3, 0, 1, 4, 2, 6, 5, 12, 9, 8, 11, 7, 10, 13)
SCALES = sorted({Fraction(1, 2**k) for k in range(7)} |
                {Fraction(3, 2**k) for k in range(2, 8)})


def witnesses(h):
    cell = extract("deployable")["cells"][KEY]
    y = array(cell["y"])
    ix = np.argsort(array(h["rows"]["idx"]))
    assert np.array_equal(y, array(h["rows"]["y"])[ix])
    packed = array(h["syndrome"])[ix]
    s = np.unpackbits(packed, axis=1, count=h["nd"], bitorder="little") @ (1 << np.arange(h["nd"]))
    pred = array(cell["pred"]["BP+LSD"])
    costs = kunlun_costs(h, packed)
    c = costs[np.arange(len(y)), pred].copy()
    costs[np.arange(len(y)), pred] = 255
    f = costs.min(axis=1)
    ties = np.random.default_rng(seed("empates/" + KEY)).permutation(len(y))
    keep = mask(np.lexsort((ties, array(cell["lee"]))), retained(len(y), 90))
    eligible = keep & array(cell["blind"]).astype(bool) & (s != 0)
    selected = []
    for relation in (f < c, f == c, f > c):
        take = eligible & relation
        freq = Counter(zip(s[take].tolist(), pred[take].tolist(), c[take].tolist(), f[take].tolist()))
        key = min(freq, key=lambda key: (-freq[key], key))
        selected.append(dict(zip(("syndrome", "prediction", "C", "F", "count"), (*key, freq[key]))))
    return selected


def sectors(columns, nd, syndrome, scale):
    order = sorted(columns, key=lambda col: min((i for i, v in enumerate(ORDER)
                                                 if col[0] & (1 << v)), default=nd))
    future = [0]
    for det, _, _ in reversed(order):
        future.append(future[-1] | det)
    states = {0: 1}
    for j, (det, mark, rate) in enumerate(order):
        q = rate * scale
        weights = (q.denominator-q.numerator, q.numerator)
        closed = det & ~future[-j-2]
        move = det | (mark << nd)
        updated = {}
        for state, mass in states.items():
            for target, weight in ((state, weights[0]), (state ^ move, weights[1])):
                if (target ^ syndrome) & closed:
                    continue
                parity = target & ~closed
                updated[parity] = updated.get(parity, 0) + mass * weight
        states = updated
    return states


def dense_risks(h, columns, selected, scale):
    # Independent unpruned convolution, keeping the full detector-and-mark state.
    nd = h["nd"]
    index = np.arange(1 << (nd + h["no"]))
    mass = np.zeros(index.size)
    mass[0] = 1
    for det, mark, rate in reversed(columns):
        q = float(scale*rate)
        mass = (1-q)*mass + q*mass[index ^ (det | (mark << nd))]
    assert abs(mass.sum()-1) < 1e-13
    risks = []
    for row in selected:
        v = mass[row["syndrome"] :: 1<<nd]
        risks.append(v[np.arange(v.size) != row["prediction"]].sum() / v.sum())
    return risks


def compute():
    h = extract("hardware")["cells"][KEY]
    nd = h["nd"]
    assert sorted(ORDER) == list(range(nd))
    columns = [(sum(1 << i for i in det), mark, Fraction.from_float(float.fromhex(rate)))
               for det, mark, rate in h["columns"]]
    selected = witnesses(h)
    points = []
    for scale in SCALES:
        fractions = []
        for row in selected:
            masses = sectors(columns, nd, row["syndrome"], scale)
            total = sum(masses.values())
            rival = total - masses[row["prediction"] << nd]
            fractions.append(Fraction(rival, total))
        if scale in (SCALES[0], SCALES[-1]):
            assert np.allclose([float(x) for x in fractions], dense_risks(h, columns, selected, scale),
                               rtol=1e-12, atol=0)
        points.append({"scale": str(scale), "risks": [str(v) for v in fractions]})
    return {"cell": KEY, "detectors": nd, "logicals": h["no"], "labels": len(columns),
            "witnesses": selected, "points": points}


if __name__ == "__main__":
    path = Path(__file__).with_suffix(".json")
    path.write_bytes((json.dumps(compute(), indent=2) + "\n").encode())
