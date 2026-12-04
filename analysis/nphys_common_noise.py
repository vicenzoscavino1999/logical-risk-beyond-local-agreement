"""Compare two rankings on a common circuit-noise family at fixed yield."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import ldpc  # Initialize the base module before loading the ordered LSD extension.
import pymatching
from scipy.sparse import csc_matrix, vstack
import stim

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reproduccion_publica"))
from src.core.codes import build_surface_code_circuit, extract_exact_observable_sector_dem
from src.stage5_deployable.decoding import decoder, lee_score
from src.stage5_deployable.comparisons import mask
from src.stage5_deployable.metrics import div, interval

SHOTS, ROUNDS, RATE, SEED = 50000, 10, 0.005, 20261204


def run(distance, records_dir=None):
    circuit = build_surface_code_circuit(distance, ROUNDS, RATE)
    model, selected = extract_exact_observable_sector_dem("Z memory", circuit)
    assert not model.silent_probs
    full, readout = circuit.compile_detector_sampler(seed=SEED + distance).sample(
        shots=SHOTS, separate_observables=True)
    syndromes = full[:, selected].astype(np.uint8)
    truth = readout[:, 0]
    unique, inv = np.unique(syndromes, axis=0, return_inverse=True)
    inv = inv.ravel()
    h = model.H_csc
    weights = np.log((1 - model.probs) / model.probs)
    matcher = pymatching.Matching.from_check_matrix(h, weights=weights, faults_matrix=csc_matrix(model.obs_matrix))
    augmented = vstack([h, csc_matrix(model.obs_matrix)], format="csc")
    assert max(np.diff(augmented.indptr)) <= 2
    constrained = pymatching.Matching.from_check_matrix(augmented, weights=weights,
                                                        faults_matrix=csc_matrix((1, h.shape[1])))
    guess, best = matcher.decode_batch(unique, return_weights=True)
    sectors = []
    for bit in (0, 1):
        rhs = np.column_stack([unique, np.full(len(unique), bit, dtype=np.uint8)])
        _, cost = constrained.decode_batch(rhs, return_weights=True)
        sectors.append(cost)
    assert np.allclose(best, np.where(guess[:, 0], sectors[1], sectors[0]), atol=1e-6, rtol=0)
    unit = max(weights) / (2**24 - 1)
    integer_costs = np.rint(np.array(sectors) / unit)
    assert np.max(abs(integer_costs * unit - sectors)) < 1e-4 * unit
    gap = abs(integer_costs[1] - integer_costs[0])[inv]
    local = decoder(h, model.probs, always=True)
    model.llrs = weights
    lee = np.zeros(len(unique))
    total = float(np.sum(weights))
    hcsr = h.tocsr()
    for i, syndrome in enumerate(unique):
        if syndrome.any():
            correction = local.decode(syndrome)
            assert np.array_equal((hcsr @ correction) % 2, syndrome)
            lee[i] = lee_score(model, local.statistics, total)
    if records_dir is not None:
        np.savez_compressed(records_dir/f"d{distance}.npz", lee=lee[inv], gap=gap.astype(np.int64),
                            prediction=guess[:, 0][inv], truth=truth)
    result = compare_scores(distance, lee[inv], gap, guess[:, 0][inv], truth)
    result["circuit_sha256"] = hashlib.sha256(str(circuit).encode()).hexdigest()
    result["records_sha256"] = hashlib.sha256(np.packbits(np.column_stack([syndromes, truth]), axis=1,
                                                          bitorder="little").tobytes()).hexdigest()
    return result


def compare_scores(distance, lee, gap, prediction, truth):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, distance, 1]))
    tie = rng.permutation(SHOTS)
    quota = SHOTS * 9 // 10
    left = mask(np.lexsort((tie, lee)), quota)
    right = mask(np.lexsort((tie, -gap)), quota)
    fail = prediction != truth
    nb = SHOTS // 1000
    block_weights = rng.multinomial(nb, np.full(nb, 1/nb), size=4000)
    def bootstrap(x):
        return block_weights @ x.reshape(nb, 1000).sum(axis=1)
    ratio = div(div(bootstrap(left & fail), bootstrap(left)),
                div(bootstrap(right & fail), bootstrap(right)))
    a, b = int((left & fail).sum()), int((right & fail).sum())
    return dict(distance=distance, kept=quota, lee=a, gap=b, ratio=a/b if b else None,
                ci=interval(ratio), defined=int((~np.isnan(ratio)).sum()),
                lee_only=int((left & ~right & fail).sum()), gap_only=int((right & ~left & fail).sum()))


if __name__ == "__main__":
    import argparse
    from itertools import repeat
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, help="Also save the paired inputs to the risk comparison.")
    records = parser.parse_args().records
    if records is not None:
        records.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(run, (3, 5, 7), repeat(records)))
    result = dict(shots=SHOTS, seed=SEED, rounds=ROUNDS, rate=RATE, stim=stim.__version__,
                  pymatching=pymatching.__version__, cells=rows)
    (HERE / "nphys_common_noise.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf8", newline="\n")
    print(rows)
