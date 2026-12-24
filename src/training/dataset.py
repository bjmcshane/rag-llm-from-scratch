"""Random fixed-length windows from the memory-mapped shards of tokenizer/pack_shards.py."""

import json
from pathlib import Path

import numpy as np
import torch


class TokenShards:
    def __init__(self, shard_dir: Path, split: str, block_size: int):
        shard_dir = Path(shard_dir)
        self.meta = json.loads((shard_dir / "meta.json").read_text())
        self.block_size = block_size
        shards = [
            np.memmap(shard_dir / name, dtype="<u2", mode="r")
            for name in self.meta["splits"][split]["shards"]
        ]
        # A window needs block_size + 1 tokens: inputs plus the targets shifted by one.
        self.shards = [s for s in shards if len(s) > block_size]
        if not self.shards:
            raise ValueError(f"no {split} shard in {shard_dir} has > {block_size} tokens")
        starts = np.array([len(s) - block_size for s in self.shards], dtype=np.float64)
        self.shard_probs = starts / starts.sum()  # every window start is equally likely

    def sample(self, batch_size: int, rng: np.random.Generator):
        """Return (x, y), both int64 tensors of shape (batch_size, block_size); y is x shifted."""
        windows = np.empty((batch_size, self.block_size + 1), dtype=np.int64)
        chosen = rng.choice(len(self.shards), size=batch_size, p=self.shard_probs)
        for i, shard_idx in enumerate(chosen):
            shard = self.shards[shard_idx]
            start = int(rng.integers(len(shard) - self.block_size))
            windows[i] = shard[start : start + self.block_size + 1]
        tensor = torch.from_numpy(windows)
        return tensor[:, :-1], tensor[:, 1:]
