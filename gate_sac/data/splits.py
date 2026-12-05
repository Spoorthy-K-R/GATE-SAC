"""Make train / test scenario splits for a ScenarioNet database or procedural highway sandbox.

Scenarios where the logged ego car barely moves are dropped: there is nothing to drive.

    python -m gate_sac.data.splits --data highway --out splits/highway.json
    python -m gate_sac.data.splits --data waymo --out splits/waymo_sample.json
    python -m gate_sac.data.splits --data ~/data/waymo_scenarionet --out splits/waymo.json --test-frac 0.2
"""
import argparse
import json
from pathlib import Path

import numpy as np

from gate_sac.envs.scenario_env import resolve_data_dir


def make_highway_splits(n_train=100, n_test=30, start_seed=0):
    """Disjoint procedural seed splits for the MetaDrive curved highway loop (Dreamer-SAC style)."""
    train = list(range(start_seed, start_seed + n_train))
    test = list(range(start_seed + n_train, start_seed + n_train + n_test))
    return dict(data_dir="highway", n_total=n_train + n_test, dropped=[], train=train, test=test, failure=[])


def make_splits(data_dir, test_frac=0.2, min_ego_distance=20.0, seed=0):
    if str(data_dir) == "highway":
        n_test = max(1, int(round(test_frac * 50)))
        return make_highway_splits(n_train=50 - n_test, n_test=n_test, start_seed=seed)

    try:
        from metadrive.scenario.utils import read_dataset_summary
    except ImportError:
        from scenarionet.common_utils import read_dataset_summary

    summary, lookup, _ = read_dataset_summary(resolve_data_dir(data_dir))
    keep = []
    for idx, name in enumerate(lookup):
        meta = summary[name]
        if meta["object_summary"][meta["sdc_id"]]["moving_distance"] >= min_ego_distance:
            keep.append(idx)
    rng = np.random.default_rng(seed)
    keep = rng.permutation(keep).tolist()
    n_test = max(1, int(round(test_frac * len(keep)))) if len(keep) > 1 else 0
    return dict(
        data_dir=str(data_dir),
        n_total=len(lookup),
        dropped=sorted(set(range(len(lookup))) - set(keep)),
        train=sorted(keep[n_test:]),
        test=sorted(keep[:n_test]),
        failure=[],  # filled in by gate_sac.bc.mine_failures
    )


def load_splits(path):
    with open(path) as f:
        return json.load(f)


def save_splits(splits, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(splits, f, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--min-ego-distance", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-train", type=int, default=100)
    p.add_argument("--n-test", type=int, default=30)
    a = p.parse_args()
    s = make_highway_splits(a.n_train, a.n_test, a.seed) if a.data == "highway" else \
        make_splits(a.data, a.test_frac, a.min_ego_distance, a.seed)
    save_splits(s, a.out)
    print(f"{a.out}: {len(s['train'])} train, {len(s['test'])} test, {len(s['dropped'])} dropped")
