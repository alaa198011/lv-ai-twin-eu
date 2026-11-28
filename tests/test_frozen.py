"""The held-out test set is separate from training and validation seeds."""
from lvtwin.runner import seed_for
from lvtwin.scenarios import load_config

cfg, cc, study = load_config()


def test_splits_disjoint():
    tr = {seed_for(study, "train", c, i) for c in range(1, 16) for i in range(50)}
    va = {seed_for(study, "val", c, i) for c in range(1, 16) for i in range(50)}
    te = {seed_for(study, "test", c, i) for c in range(1, 16) for i in range(study["final_seeds_per_case"])}
    assert not tr & te and not va & te and not tr & va
