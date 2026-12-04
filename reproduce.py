"""Replay the article from the data in this directory, without network access."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parent


def resample_common_noise(out):
    from concurrent.futures import ProcessPoolExecutor
    from itertools import repeat
    import numpy as np
    from nphys_common_noise import run
    from nphys_numbers import common_noise

    records = out/"resampled"
    records.mkdir(exist_ok=True)
    distances = [3, 5, 7]
    with ProcessPoolExecutor(max_workers=len(distances)) as pool:
        summaries = list(pool.map(run, distances, repeat(records)))
    assert summaries == common_noise()["cells"], "Regenerated circuit, shot hashes or risk summaries differ"
    for d in distances:
        name = f"d{d}.npz"
        with np.load(records/name, allow_pickle=False) as actual, np.load(ROOT/"common_noise"/name, allow_pickle=False) as ref:
            assert set(actual.files) == set(ref.files), name
            for field in ref.files:
                assert actual[field].dtype == ref[field].dtype and np.array_equal(actual[field], ref[field]), (name, field)
    print("150,000 common-noise shots reproduced, with matching circuit and shot hashes, scores, predictions and outcomes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"output")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--tables-only", action="store_true", help="Reproduce all numerical checks and tables without rendering figures.")
    modes.add_argument("--resample-common-noise", action="store_true", help="Regenerate and verify the three common-noise samples using the compiled ordered LSD extension.")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run Python without -O so that all numerical comparisons are enabled.")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["QEC_HW_CACHE"] = str(ROOT/"matched_cache")
    os.environ.setdefault("MPLCONFIGDIR", str(out/".matplotlib"))
    sys.path.insert(0, str(ROOT/"analysis"))
    for name, expected in json.loads((ROOT/"SHA256.json").read_text()).items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    if args.resample_common_noise:
        resample_common_noise(out)
        return

    import numpy as np
    from nphys_numbers import archived_tables, common_noise, extract, products
    from nphys_si_tables import paired_tables
    from nphys_witness_curves import compute
    from nphys_common_noise import compare_scores
    from nphys_matching_dem import control

    witness = compute()
    assert witness == json.loads((ROOT/"analysis/nphys_witness_curves.json").read_bytes())
    print("Figure 1b: exact rational probabilities reproduced.", flush=True)
    matching = json.loads((ROOT/"analysis/nphys_matching_dem.json").read_bytes())
    for key, ref in matching["cells"].items():
        assert control(key, ROOT/"matched_cache", extract("dem_control")) == ref, key
    for ref in common_noise()["cells"]:
        d = ref["distance"]
        with np.load(ROOT/f"common_noise/d{d}.npz", allow_pickle=False) as x:
            scores = compare_scores(d, x["lee"], x["gap"], x["prediction"], x["truth"])
        assert scores == {k: v for k, v in ref.items() if not k.endswith("_sha256")}, d
    print("Matched and common-noise controls reproduced.", flush=True)

    reference = ROOT/"reference"
    fields = re.findall(r"\\csname np@(\w+)", (reference/"nphys_values.tex").read_text())
    generated = products(" ".join(r"\result{" + field + "}" for field in fields))
    generated.update(paired_tables())
    base, _ = archived_tables()
    for key in ("gap", "projection"):
        generated[key+".tex"] = base[key].rstrip("\n") + "\n"
    assert set(generated) == {p.name for p in reference.glob("*.tex")}, "Table inventory differs"
    for name, value in generated.items():
        assert value == (reference/name).read_text("utf8"), name
        (out/name).write_text(value, encoding="utf8", newline="\n")
    print("Article values and tables reproduced, including supplementary tables 13-16.", flush=True)
    if args.tables_only:
        return
    from generar_figuras_np import render
    render(out/"figures")
    expected = json.loads((reference/"figure_sha256.json").read_text())
    for name, value in expected.items():
        assert hashlib.sha256((out/"figures"/name).read_bytes()).hexdigest() == value, name
    print("Four vector figures reproduced byte for byte.")


if __name__ == "__main__":
    main()
