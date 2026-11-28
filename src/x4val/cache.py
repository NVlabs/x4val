# Copyright (c) 2026, NVIDIA Corporation. All rights reserved.
#
# This work is made available under the NVIDIA Source Code License (1-way commercial).
# To view a copy of this license, check out LICENSE.txt

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Callable, TypeVar

import pandas as pd

T = TypeVar("T")


def hash_training_inputs(
    algorithm_config: dict,
    datasets: list[pd.DataFrame],
    metric_key: str,
    feature_keys: list[str],
    paired_unpaired_ratio: float,
    random_seed: int,
) -> str:
    """Compute a content-based SHA-256 hash of the actual training inputs.

    Hashes algorithm config, dataset contents (metric and feature columns),
    and scalar training parameters. Returns a 16-char hex string.
    """
    h = hashlib.sha256()

    # Algorithm config
    h.update(json.dumps(algorithm_config, sort_keys=True).encode())

    # Dataset contents
    for df in datasets:
        h.update(len(df).to_bytes(8, "little"))
        for key in (metric_key, *feature_keys):
            if key not in df.columns:
                continue
            col = df[key]
            if col.dtype == object:
                # Object columns (e.g. embedding arrays): hash each element's bytes
                for val in col:
                    h.update(val.tobytes())
            else:
                h.update(col.values.tobytes())

    # Scalar training params
    h.update(metric_key.encode())
    h.update("".join(feature_keys).encode())
    h.update(str(paired_unpaired_ratio).encode())
    h.update(str(random_seed).encode())

    return h.hexdigest()[:16]


@dataclasses.dataclass
class CacheInfo:
    hit: bool
    cache_key: str
    cache_path: Path


class ModelCache:
    """Crash-safe model cache using a staging directory.

    Completed checkpoints live in ``cache_dir``. In-progress training writes
    to ``cache_dir/in_training/`` first, then atomically renames into the
    final location. This guarantees that a crash can never leave a corrupt
    checkpoint in the main cache directory.
    """

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.staging_dir = self.cache_dir / "in_training"

    def get_or_train(
        self,
        cache_key: str,
        train_fn: Callable[[], T],
        save_fn: Callable[[T, Path], None],
        load_fn: Callable[[Path], T],
    ) -> tuple[T, CacheInfo]:
        final_path = self.cache_dir / f"{cache_key}.pt"
        staging_path = self.staging_dir / f"{cache_key}.pt"

        # Cache hit
        if final_path.exists():
            print(f"Cache hit: loading from {final_path}")
            return load_fn(final_path), CacheInfo(
                hit=True, cache_key=cache_key, cache_path=final_path
            )

        # Clean up stale staging file from a previous crash
        staging_path.unlink(missing_ok=True)

        # Train
        print("Cache miss: training...")
        result = train_fn()

        # Save to staging, then atomic rename to final location
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        save_fn(result, staging_path)
        staging_path.rename(final_path)
        print(f"Cached to {final_path}")

        return result, CacheInfo(
            hit=False, cache_key=cache_key, cache_path=final_path
        )
