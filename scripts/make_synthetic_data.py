# Copyright (c) 2026, NVIDIA Corporation. All rights reserved.
#
# This work is made available under the NVIDIA Source Code License (1-way commercial).
# To view a copy of this license, check out LICENSE.txt

"""Generate the three Parquet inputs for the synthetic X4Val example."""

from pathlib import Path

import numpy as np
import pandas as pd


def main():
    output = Path("outputs/synthetic-data")
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    def scenarios(count):
        return pd.DataFrame({"x": rng.normal(size=count)})

    # The target population mean is 3. The auxiliary policy has a shifted mean
    # but shares the same relationship between the scenario and the metric.
    for name, count, offset in [("target", 128, 3), ("auxiliary", 512, 4)]:
        table = scenarios(count)
        table["score"] = offset + 2 * table["x"] + rng.normal(scale=0.5, size=count)
        table.to_parquet(output / f"{name}.parquet", index=False)
    scenarios(512).to_parquet(output / "scenarios.parquet", index=False)


if __name__ == "__main__":
    main()
