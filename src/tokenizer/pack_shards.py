"""Tokenize the cached Common Crawl sample into memory-mappable uint16 shards for training.

    uv run --directory src python -m tokenizer.pack_shards

Output, in data/shards/<tokenizer name>/:
    train_00000.bin ...   little-endian uint16 ids, each doc followed by <|endoftext|>
    val_00000.bin ...     same, from the docs held out of tokenizer training
    tokenizer.json        copy of the tokenizer, so the shards are self-describing
    meta.json             vocab size, EOT id, and the doc/token counts and files of each split
"""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from tokenizer.bpe import BPETokenizer
from tokenizer.train_bpe import DATA, SAMPLE

DTYPE = np.dtype("<u2")


def write_split(docs: Iterable[list[int]], out_dir: Path, split: str, shard_tokens: int) -> dict:
    """Write token lists to `<split>_NNNNN.bin` files, rolling over after `shard_tokens` tokens.

    Docs are never cut across files, so a shard can run over by up to one doc.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob(f"{split}_*.bin"):
        stale.unlink()

    shards, buffer, buffered, n_docs, n_tokens = [], [], 0, 0, 0

    def flush():
        nonlocal buffer, buffered
        if buffered:
            name = f"{split}_{len(shards):05d}.bin"
            np.concatenate(buffer).tofile(out_dir / name)
            shards.append(name)
            buffer, buffered = [], 0

    for ids in docs:
        buffer.append(np.asarray(ids, dtype=DTYPE))
        buffered += len(ids)
        n_docs += 1
        n_tokens += len(ids)
        if buffered >= shard_tokens:
            flush()
    flush()
    return {"docs": n_docs, "tokens": n_tokens, "shards": shards}


def pack(texts: list[str], tok: BPETokenizer, out_dir: Path, shard_tokens: int = 50_000_000):
    """Tokenize `texts` into shards. The last 10% become val, matching train_bpe's held-out docs."""
    if tok.n_vocab > 2**16:
        raise ValueError(f"vocab of {tok.n_vocab} doesn't fit in uint16")
    n_val = max(1, len(texts) // 10)
    train, val = texts[:-n_val], texts[-n_val:]

    # encode_ordinary: a web page containing the literal string "<|endoftext|>" isn't a doc break.
    def encoded(docs):
        return (tok.encode_ordinary(t) + [tok.eot_token] for t in docs)

    meta = {
        "dtype": "uint16",
        "n_vocab": tok.n_vocab,
        "eot": tok.eot_token,
        "splits": {
            "train": write_split(encoded(train), out_dir, "train", shard_tokens),
            "val": write_split(encoded(val), out_dir, "val", shard_tokens),
        },
    }
    tok.save(out_dir / "tokenizer.json")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, default=DATA / "tokenizer" / "bpe_4096.json")
    ap.add_argument("--docs", type=Path, default=SAMPLE, help="JSONL with a 'text' field per line")
    ap.add_argument("--out", type=Path, default=None, help="default: data/shards/<tokenizer name>")
    ap.add_argument("--shard-tokens", type=int, default=50_000_000)
    args = ap.parse_args()

    out = args.out or DATA / "shards" / args.tokenizer.stem
    texts = [json.loads(line)["text"] for line in args.docs.read_text().splitlines()]
    meta = pack(texts, BPETokenizer.load(args.tokenizer), out, args.shard_tokens)
    for name, s in meta["splits"].items():
        print(f"{name}: {s['docs']} docs, {s['tokens']:,} tokens, {len(s['shards'])} shard(s)")
    print(f"wrote {out}")
