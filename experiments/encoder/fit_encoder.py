"""Prepare the compact and modality-specific programs for one primary split."""

import argparse
import encoding
import program_edit
import addresses
import bias_edit
import reassign_r2
import isolation
import forward_columns


def fit(ds, policy):
    encoding.encode(ds, "confirm")
    for k, name in ((3, "primary"), (2, "secondary")):
        program_edit.run(ds, k, policy, "confirm")
        addresses.run_address(ds, k, policy, "confirm", name)
    if policy != "standard":
        reassign_r2.reassign(ds, 3, policy, "confirm")
        isolation.run_isolation(ds, 3, policy, "confirm")
        return
    bias_edit.evaluate(ds, policy, "confirm")
    reassign_r2.reassign(ds, 3, policy, "confirm")
    isolation.run_isolation(ds, 3, policy, "confirm")
    forward_columns.compute(ds, "original")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("dataset", choices=["meld", "sims2"])
    args.add_argument("policy", choices=["standard", "group5", "new5"])
    cfg = args.parse_args()
    fit(cfg.dataset, cfg.policy)
