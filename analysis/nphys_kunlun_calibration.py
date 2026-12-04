"""Held-out Brier scores for Kunlun, conditional on Lee's score."""
from functools import lru_cache

import numpy as np

from nphys_hardware_strata import array, extract, minimum_order, retained, seed


def group_counts(group, train, errors, size):
    n = np.bincount(group[train], minlength=size)
    k = np.bincount(group[train], weights=errors[train], minlength=size)
    return n, k


def file_scores(key, cell):
    lee = array(cell["lee"])
    n = cell["n"]
    assert len(lee) == n and np.isfinite(lee).all()
    position = cell["position"]
    assert position is None or np.array_equal(array(position), np.arange(n))
    errors = array(cell["pred"]["BP+LSD"]) != array(cell["y"])
    sign = minimum_order(key).astype(np.intp) + 1
    half = n // 2
    # The random stream in acquisition order is independent of the file length.
    tie = np.random.default_rng(seed("empates/" + key)).random(n)
    quota = retained(half, 90)
    cutoff = np.lexsort((tie[:half], lee[:half]))[quota-1]
    kept = (lee < lee[cutoff]) | ((lee == lee[cutoff]) & (tie <= tie[cutoff]))
    assert kept[:half].sum() == quota
    eligible = kept & array(cell["blind"]).astype(bool)
    train = eligible & (np.arange(n) < half)
    test = eligible & (np.arange(n) >= half)

    cuts = np.unique(np.quantile(lee[train], np.arange(1, 20) / 20))
    band = np.searchsorted(cuts, lee, side="right")
    bands = len(cuts) + 1
    n_band, k_band = group_counts(band, train, errors, bands)
    p_band = (k_band + 0.5) / (n_band + 1)
    joint_band = 3 * band + sign
    n_bs, k_bs = group_counts(joint_band, train, errors, 3 * bands)
    p_bs = (k_bs + 2 * np.repeat(p_band, 3)) / (n_bs + 2)

    # The last key is reserved for scores not seen during training.
    levels = np.unique(lee[train])
    index = np.minimum(np.searchsorted(levels, lee), len(levels)-1)
    level = np.where(levels[index] == lee, index, len(levels))
    n_level, k_level = group_counts(level, train, errors, len(levels)+1)
    parent = p_band[np.searchsorted(cuts, levels, side="right")]
    p_level = (k_level + 10 * np.append(parent, 0.5)) / (n_level + 10)
    joint = 3 * level + sign
    n_joint, k_joint = group_counts(joint, train, errors, 3 * len(p_level))
    p_joint = (k_joint + 10 * np.repeat(p_level, 3)) / (n_joint + 10)
    multiple_signs = (n_joint.reshape(-1, 3) > 0).sum(axis=1) >= 2
    supported = multiple_signs[level[test]] & (n_joint[joint[test]] > 0)
    base = np.where(level[test] == len(levels), p_band[band[test]], p_level[level[test]])
    adjusted = np.where(supported, p_joint[joint[test]], base)

    # Count windows in incoming acquisition order, before applying the mask.
    block = (np.flatnonzero(test) - half) // 1000
    block_count = (n - half + 999) // 1000
    predictions = (base, adjusted, p_band[band[test]], p_bs[joint_band[test]])
    losses = [(p - errors[test])**2 for p in predictions]
    blocks = np.column_stack([np.bincount(block, minlength=block_count)] +
                             [np.bincount(block, weights=x, minlength=block_count) for x in losses])
    assert blocks[:, 0].sum() == test.sum() and np.all(base[~supported] == adjusted[~supported])
    return int(train.sum()), int(supported.sum()), blocks, int(kept[half:].sum()), n-half


def summarize(train, supported, sums):
    n = int(sums[0])
    base, adjusted, band_base, band_adjusted = sums[1:] / n
    return dict(train=train, test=n, supported=supported, base=base, adjusted=adjusted,
                gain=100*(1-adjusted/base), band_base=band_base, band_adjusted=band_adjusted,
                band_gain=100*(1-band_adjusted/band_base))


@lru_cache(maxsize=1)
def calibration():
    cells = extract("deployable")["cells"]
    keys = ("k4Z1", "k4X1", "k6Z1", "k6X1", "k4Z2")
    assert set(keys) == {key for key in cells if key.startswith("k")}
    rng = np.random.default_rng(12042026)
    bootstrap = np.zeros((4000, 3))
    totals = np.zeros(5)
    rows = {}
    for key in keys:
        train, supported, blocks, kept, incoming = file_scores(key, cells[key])
        sums = blocks.sum(axis=0)
        totals += sums
        rows[key] = summarize(train, supported, sums)
        rows[key].update(kept=kept, incoming=incoming)
        num = len(blocks)
        weights = rng.multinomial(len(blocks), np.full(num, 1 / num), size=len(bootstrap))
        bootstrap += weights @ blocks[:, :3]
    pooled = summarize(sum(row["train"] for row in rows.values()),
                       sum(row["supported"] for row in rows.values()), totals)
    gains = 100 * (1 - bootstrap[:, 2] / bootstrap[:, 1])
    pooled["interval"] = np.quantile(gains, [.025, .975])
    pooled["kept"] = sum(row["kept"] for row in rows.values())
    pooled["incoming"] = sum(row["incoming"] for row in rows.values())
    return rows, pooled
