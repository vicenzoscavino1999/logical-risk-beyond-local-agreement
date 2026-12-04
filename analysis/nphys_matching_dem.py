"""PyMatching control on the Willow samples used in Supplementary Table 7.

Use the Stage 5 hardware cache and reusable synthetic arrays from the public
replay (src.stage5_deployable.control_dem --scratch DIR). Run this script with
DIR as its argument. The decoder and the existing score rankings are fixed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pymatching
import stim

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reproduccion_publica"))
from src.core.extracts import extract
from src.stage4_hardware.sources import archivos, local
from src.stage5_deployable.control_dem import CELLS, willow_gap
from src.stage5_deployable.metrics import div, interval


def control(key, cache, archive):
    model = archive["cells"][key]["model"]
    seed = archive["seed"]
    model_file = local(archivos(key)[-1])
    assert hashlib.sha256(model_file.read_bytes()).hexdigest() == model["model_sha256"]
    dem = stim.DetectorErrorModel(archive["models"][key]["stim"])
    shots = archive["synthetic_shots_per_model"]
    syndromes, outcomes, _ = dem.compile_sampler(seed=seed).sample(shots=shots)
    packed = np.packbits(syndromes, axis=1, bitorder="little")
    truth = outcomes[:, 0].astype(np.uint8)
    assert hashlib.sha256(packed.tobytes()).hexdigest() == model["syndromes_sha256"]
    assert hashlib.sha256(truth.tobytes()).hexdigest() == model["logical_outcomes_sha256"]
    unique = np.load(cache / (key + "_U.npy"))
    with np.load(cache / (key + ".npz")) as saved:
        idx = saved["inv"].ravel()
        assert np.array_equal(unique[idx], packed) and np.array_equal(saved["y"], truth)
    decisions = np.load(cache / (key + "_decoded.npy"))[idx]
    gap = willow_gap(key, np.unpackbits(unique, axis=1, count=dem.num_detectors, bitorder="little"))[idx]
    graph = pymatching.Matching.from_detector_error_model(dem)
    failed = graph.decode_batch(syndromes.astype(np.uint8))[:, 0] != truth
    tie = np.random.default_rng(np.random.SeedSequence([seed, CELLS.index(key), 1])).permutation(shots)
    lee_order = np.lexsort((tie, decisions["lee"]))
    gap_order = np.lexsort((tie, -gap))
    block = archive["bootstrap"]["block"]
    nblocks = shots // block
    assert shots == nblocks * block
    rng = np.random.default_rng(np.random.SeedSequence([seed, CELLS.index(key), 2]))
    weights = rng.multinomial(nblocks, np.full(nblocks, 1 / nblocks), size=archive["bootstrap"]["replicates"])

    def resampled(mask):
        return weights @ mask.reshape(nblocks, block).sum(axis=1)

    points = []
    for percent in (90, 80, 50):
        kept = shots * percent // 100
        lee, gap_mask = np.zeros(shots, bool), np.zeros(shots, bool)
        lee[lee_order[:kept]] = True
        gap_mask[gap_order[:kept]] = True
        if percent == 90:
            ref = archive["cells"][key]["DEM"]["BP+LSD"]
            bp_failure = decisions["prediction"] != truth
            assert [int((bp_failure & m).sum()) for m in (lee, gap_mask)] == [ref["lee"]["k"], ref["gap"]["k"]]
            assert int((bp_failure & lee & ~gap_mask).sum()) == ref["b"]
            assert int((bp_failure & gap_mask & ~lee).sum()) == ref["c"]
        left, right = [int((m & failed).sum()) for m in (lee, gap_mask)]
        bootstrap = div(div(resampled(lee & failed), resampled(lee)),
                        div(resampled(gap_mask & failed), resampled(gap_mask)))
        points.append(dict(retention=percent, kept=kept, lee=left, gap=right,
                           rr=left / right if right else ("+inf" if left else None),
                           ci=interval(bootstrap), defined=int((~np.isnan(bootstrap)).sum())))
    return dict(model=model["model_sha256"], syndromes=model["syndromes_sha256"],
                outcomes=model["logical_outcomes_sha256"], points=points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    data = extract("dem_control")
    cells = {key: control(key, args.cache, data) for key in ("w3Z10", "w5Z10", "w7Z10")}
    result = dict(seed=data["seed"], shots=data["synthetic_shots_per_model"], bootstrap=data["bootstrap"], cells=cells)
    output = HERE / "nphys_matching_dem.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
