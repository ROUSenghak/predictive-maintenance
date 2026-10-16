"""Partition engines before fitting any data-dependent transformation."""
import numpy as np
from sklearn.model_selection import KFold


def assert_disjoint(*groups) -> None:
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            if set(a) & set(b):
                raise ValueError("Engine partitions overlap.")


def engine_folds(ids, outer_seed=42, inner_seed=1042):
    ids = np.sort(np.unique(ids))
    folds = []
    for k, (tr, va) in enumerate(KFold(5, shuffle=True, random_state=outer_seed).split(ids), 1):
        outer_train, outer_valid = ids[tr], ids[va]
        shuffled = np.random.default_rng(inner_seed + k).permutation(outer_train)
        n = int(np.ceil(.2 * len(outer_train)))
        inner_valid, inner_train = np.sort(shuffled[:n]), np.sort(shuffled[n:])
        assert_disjoint(inner_train, inner_valid, outer_valid)
        folds.append(dict(fold=k, outer_train=outer_train.tolist(), outer_valid=outer_valid.tolist(),
                          inner_train=inner_train.tolist(), inner_valid=inner_valid.tolist()))
    return folds


def reliability_split(ids, seed=5042):
    shuffled = np.random.default_rng(seed).permutation(np.sort(np.unique(ids)))
    if len(shuffled) != 100:
        raise ValueError("Reliability protocol requires 100 development engines.")
    result = {"train": np.sort(shuffled[:60]).tolist(), "calibration": np.sort(shuffled[60:80]).tolist(),
              "evaluation": np.sort(shuffled[80:]).tolist()}
    assert_disjoint(*result.values())
    return result

