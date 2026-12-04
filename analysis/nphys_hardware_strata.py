"""Hardware risk strata from the public shot records and detector matrices."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pymatching
from scipy.sparse import csc_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduccion_publica"))
from src.core.extracts import array, extract
from src.stage5_deployable.comparisons import mask, retained, seed


def kunlun_costs(h, packed):
    # Min-plus recurrence for every detector-and-mark parity. Every reachable
    # state has an independent column representation of weight at most nd+no.
    nd, no = h["nd"], h["no"]
    cols = {sum(1 << i for i in ends) | (mark << nd) for ends, mark, _ in h["columns"]}
    dist = np.array([0], dtype=np.uint8)
    for col in sorted(cols - {0}):
        size = 1 << col.bit_length()
        if size > len(dist):
            dist = np.pad(dist, (0, size - len(dist)), constant_values=100)
            indices = np.arange(size, dtype=np.uint32)
        dist = np.minimum(dist, 1 + dist[indices ^ col])
    syn = np.unpackbits(packed, axis=1, count=nd, bitorder="little") @ (1 << np.arange(nd))
    cost = dist[syn[:, None] | (np.arange(1 << no) << nd)]
    assert cost.max() <= nd + no
    return cost


def willow_costs(h, packed):
    nd = h["nd"]
    columns = [tuple(ends) + ((nd,) if mark else ()) for ends, mark, _ in h["columns"]]
    assert h["no"] == 1 and all(1 <= len(c) <= 2 for c in columns) and len(set(columns)) == len(columns)
    rows = [r for c in columns for r in c]
    graph = csc_matrix((np.ones(len(rows), dtype=np.uint8), rows,
                        np.cumsum([0] + [len(c) for c in columns])), shape=(nd+1,len(columns)))
    match = pymatching.Matching.from_check_matrix(graph, weights=np.ones(len(columns)))
    unique, inv = np.unique(packed, axis=0, return_inverse=True)
    syndrome = np.unpackbits(unique, axis=1, count=nd, bitorder="little")
    sectors = []
    for bit in (0, 1):
        rhs = np.column_stack([syndrome, np.full(len(unique), bit, np.uint8)])
        sol, cost = match.decode_batch(rhs, return_weights=True)
        assert np.array_equal(sol.sum(axis=1), cost) and np.array_equal((graph @ sol.T).T % 2, rhs)
        sectors.append(cost[inv.ravel()])
    return np.column_stack(sectors)


@lru_cache(maxsize=7)
def minimum_order(key):
    """Sign of F-C in acquisition order, with the BP+LSD prediction fixed."""
    h = extract("hardware")["cells"][key]
    cell = extract("deployable")["cells"][key]
    indices = array(h["rows"]["idx"])
    ix = np.argsort(indices)
    assert np.all(np.diff(indices[ix].astype(np.int64)) > 0)
    assert np.array_equal(array(h["rows"]["y"])[ix], array(cell["y"]))
    packed = array(h["syndrome"])[ix]
    costs = (kunlun_costs if key.startswith("k") else willow_costs)(h, packed)
    row = np.arange(len(ix))
    prediction = array(cell["pred"]["BP+LSD"])
    correct = costs[row, prediction].astype(np.int16)
    assert costs.max() < 255
    costs[row, prediction] = 255
    rival = costs.min(axis=1).astype(np.int16)
    return np.sign(rival - correct).astype(np.int8)


def lee_order(key, cell):
    ties = np.random.default_rng(seed("empates/" + key)).permutation(cell["n"])
    return np.lexsort((ties, array(cell["lee"]))), ties


@lru_cache(maxsize=1)
def hardware_strata():
    dep = extract("deployable")
    baseline, classes, exchanged = {}, {}, {}
    for key, cell in dep["cells"].items():
        if key[0] not in "wk":
            continue
        y = array(cell["y"])
        n = len(y)
        assert n == cell["n"]
        pos = cell["position"]
        assert pos is None or np.array_equal(array(pos), np.arange(n))
        ls = array(cell["pred"]["BP+LSD"])
        fail = ls != y
        unanimous = array(cell["blind"]).astype(bool)
        order, ties = lee_order(key, cell)
        keep = mask(order, retained(n, 90))
        baseline[key] = Counter(u=int(unanimous.sum()), v=int((~unanimous).sum()),
                                fu=int((unanimous & fail).sum()), fv=int((~unanimous & fail).sum()))
        if key.startswith("k") or key in ("w7X1", "w7Z1"):
            sign = minimum_order(key)
            for label, eligible in (("all", keep), ("unanimous", keep & unanimous)):
                groups = (eligible & (sign < 0), eligible & (sign == 0), eligible & (sign > 0))
                classes[key, label] = np.array([[m.sum(), (m & fail).sum()] for m in groups], dtype=int)
                assert np.array_equal(classes[key,label].sum(axis=0), [eligible.sum(), (eligible & fail).sum()])
        if key == "w3X10":
            q = retained(n,80)
            a = mask(order,q)
            b = mask(np.lexsort((ties,-array(cell["gap"][0]).astype(np.int64))),q)
            exchanged["size"] = int((a & ~b).sum())
            for name in ("Google-RL","PyMatching","BP+LSD"):
                error = array(cell["pred"][name]) != y
                groups = (unanimous & fail, unanimous & ~fail, ~unanimous)
                pair = np.array([[(error & group & m).sum() for m in (a & ~b,b & ~a)]
                                 for group in groups],dtype=int)
                assert np.diff(pair.sum(axis=0))[0] == int((b & error).sum())-int((a & error).sum())
                exchanged[name] = pair
    for tag in ("w","k"):
        baseline[tag] = sum((v for k,v in baseline.items() if k.startswith(tag) and k != tag),Counter())
    for label in ("all","unanimous"):
        classes["Kunlun",label] = sum(v for (k,l),v in classes.items() if k.startswith("k") and l==label)
    return baseline, classes, exchanged
