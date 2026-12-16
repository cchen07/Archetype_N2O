#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, PLANTS, WEIGHT_COUNTS, WEIGHT_SEEDS, fit_archetypes, read_plant, sample_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA, help="Directory with the plant tables.")
    parser.add_argument("--output", type=Path, help="Write the weight sets here instead of comparing them.")
    parser.add_argument("--tolerance", type=float, default=1e-9,
                        help="Largest accepted absolute difference from the archived weights.")
    args = parser.parse_args()

    largest = 0.0
    for plant in PLANTS:
        genus, _ = read_plant(plant, args.data_dir)
        ids = sample_ids(genus)
        for count in WEIGHT_COUNTS:
            for seed in WEIGHT_SEEDS:
                model = fit_archetypes(genus, count, seed)
                columns = [f"A{number}" for number in range(1, count + 1)]
                weights = pd.DataFrame(model.coefficients_, columns=columns)
                weights.insert(0, "sample_id", ids)
                name = Path(plant) / f"{count}A_seed{seed}.csv"
                if args.output:
                    path = args.output / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    weights.to_csv(path, index=False)
                    continue
                archived = pd.read_csv(args.data_dir / "archetype_weights" / name, float_precision="round_trip")
                if list(archived.columns) != list(weights.columns) or list(archived.sample_id) != list(ids):
                    raise SystemExit(f"Samples or columns differ from the archived weights in {name}")
                difference = float(np.abs(archived[columns].to_numpy() - model.coefficients_).max())
                largest = max(largest, difference)
                print(f"{plant} {count} archetypes, seed {seed}: max |difference| = {difference:.2e}", flush=True)
    if args.output:
        print(f"Wrote {len(PLANTS) * len(WEIGHT_COUNTS) * len(WEIGHT_SEEDS)} weight sets to {args.output}")
    elif largest > args.tolerance:
        raise SystemExit(f"Refitted weights differ from the archived sets by up to {largest:.2e}")
    else:
        print(f"All refitted weight sets match the archived sets (largest difference {largest:.2e}).")


if __name__ == "__main__":
    main()
