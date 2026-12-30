"""Evaluate a checkpoint: perplexity on a fixed held-out split, plus fixed-seed text samples.

    uv run --directory src python -m utils.evaluate
    uv run --directory src python -m utils.evaluate --checkpoint ../data/checkpoints/trial/best.pt
    uv run --directory src python -m utils.evaluate --baseline path/to/earlier/eval_best.json

The val loss printed during training uses random windows. This scores every token of the split
exactly once, in order, so two evaluations of the same split are directly comparable.

Reports both perplexity and bits per byte. Perplexity depends on the tokenizer (a bigger vocab
means fewer, harder predictions), so only compare it between models that share a tokenizer. Bits
per byte divides the same total loss by the size of the text in bytes instead, so it also compares
models with different tokenizers, as long as their val splits hold the same documents.

The report is saved as JSON next to the checkpoint (`eval_best.json` for `best.pt`). With
`--baseline`, the run fails (exit code 1) if bits per byte is worse than the baseline report's.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from inference.generate import (
    DEFAULT_CHECKPOINT,
    SamplingConfig,
    TextGenerator,
    find_tokenizer,
    load_checkpoint,
)
from tokenizer.bpe import BPETokenizer
from training.model import GPT
from training.train import pick_device

ROOT = Path(__file__).resolve().parents[2]

# Fixed prompts, sampled with a fixed seed, so runs can be compared by reading them side by side.
# Add prompts at the end; changing existing ones makes older reports harder to compare.
PROMPTS = [
    "",  # start from nothing: what does a typical document look like?
    "The history of",
    "In this article, we will",
    "The best way to learn a new skill is",
    "Scientists have discovered that",
    "Q: What is machine learning?\nA:",
]
SAMPLING = SamplingConfig(max_new_tokens=60, temperature=0.8, top_k=50, top_p=0.95, seed=0)


@torch.no_grad()
def score_tokens(model: GPT, tokens: np.ndarray, batch_size: int = 32) -> tuple[float, int]:
    """Total loss (nats) of predicting tokens[1:], each from the tokens before it in its window.

    The sequence is cut into windows of block_size + 1 tokens that overlap by one token, so every
    token after the first is a target exactly once. A token near the start of a window sees less
    context than one near the end, which makes the loss a little worse than the model's best, but
    it is the same for every run.
    """
    model.eval()
    device = model.embed.weight.device
    block = model.cfg.block_size
    windows = [tokens[s : s + block + 1] for s in range(0, len(tokens) - 1, block)]
    full = [w for w in windows if len(w) == block + 1]
    batches = [full[i : i + batch_size] for i in range(0, len(full), batch_size)]
    batches += [[w] for w in windows if len(w) < block + 1]  # the shorter last window

    total, count = 0.0, 0
    for batch in batches:
        ids = torch.from_numpy(np.stack(batch).astype(np.int64)).to(device)
        logits, _ = model(ids[:, :-1])
        targets = ids[:, 1:]
        loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction="sum")
        total += loss.item()
        count += targets.numel()
    return total, count


def token_byte_lengths(tok: BPETokenizer) -> np.ndarray:
    """Bytes of text per token id. Special tokens count as 0: they mark structure, not text."""
    specials = set(tok.special_tokens.values())
    return np.array(
        [0 if i in specials else len(tok.vocab[i]) for i in range(tok.n_vocab)], dtype=np.int64
    )


def perplexity(model: GPT, tok: BPETokenizer, shard_dir: Path, split: str = "val",
               batch_size: int = 32) -> dict:
    meta = json.loads((shard_dir / "meta.json").read_text())
    if meta["n_vocab"] != model.cfg.vocab_size:
        raise ValueError(f"shards use {meta['n_vocab']} tokens, the model {model.cfg.vocab_size}")
    byte_len = token_byte_lengths(tok)
    total, count, n_bytes = 0.0, 0, 0
    for name in meta["splits"][split]["shards"]:
        tokens = np.memmap(shard_dir / name, dtype="<u2", mode="r")
        if len(tokens) < 2:
            continue
        nll, n = score_tokens(model, tokens, batch_size)
        total, count = total + nll, count + n
        n_bytes += int(byte_len[tokens[1:]].sum())
    if count == 0:
        raise ValueError(f"the {split} split in {shard_dir} has nothing to score")
    loss = total / count
    return {
        "split": split,
        "tokens": count,
        "bytes": n_bytes,
        "loss": loss,
        "perplexity": math.exp(loss),
        "bits_per_byte": total / math.log(2) / max(n_bytes, 1),
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def evaluate(checkpoint: Path = DEFAULT_CHECKPOINT, shard_dir: Path | None = None,
             split: str = "val", batch_size: int = 32, device: str = "auto",
             prompts: list[str] = PROMPTS, sampling: SamplingConfig = SAMPLING) -> dict:
    """Score `checkpoint` on `split` of `shard_dir` (default: the shards it was trained on)."""
    checkpoint = Path(checkpoint)
    model, ckpt = load_checkpoint(checkpoint, pick_device(device))
    tokenizer_path = find_tokenizer(ckpt, checkpoint)
    tok = BPETokenizer.load(tokenizer_path)
    if shard_dir is None:
        shard_dir = Path(ckpt["config"]["shard_dir"])
    gen = TextGenerator(model, tok)
    return {
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": file_sha256(checkpoint),
        "step": ckpt.get("step"),
        "params": model.num_params(),
        "model_config": ckpt["model_config"],
        "tokenizer": str(tokenizer_path),
        "shard_dir": str(Path(shard_dir).resolve()),
        "git_commit": git_commit(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "eval": perplexity(model, tok, Path(shard_dir), split, batch_size),
        "sampling": sampling.model_dump(),
        "samples": [{"prompt": p, "completion": gen.complete(p, sampling)} for p in prompts],
    }


def compare(report: dict, baseline: dict) -> tuple[bool, list[str]]:
    """Pass if bits per byte is no worse than the baseline's. Returns (passed, lines to print)."""
    new, old = report["eval"], baseline["eval"]
    lines = []
    if new["split"] != old["split"] or new["bytes"] != old["bytes"]:
        lines.append(f"warning: different test text ({old['split']}, {old['bytes']:,} bytes "
                     f"in the baseline vs {new['split']}, {new['bytes']:,} bytes now)")
    same_tokenizer = report["model_config"]["vocab_size"] == baseline["model_config"]["vocab_size"]
    if same_tokenizer:
        lines.append(f"perplexity     {old['perplexity']:.2f} -> {new['perplexity']:.2f}")
    delta = new["bits_per_byte"] - old["bits_per_byte"]
    lines.append(f"bits per byte  {old['bits_per_byte']:.4f} -> {new['bits_per_byte']:.4f} "
                 f"({delta:+.4f})")
    passed = new["bits_per_byte"] <= old["bits_per_byte"]
    lines.append("PASS: no worse than the baseline" if passed else "FAIL: worse than the baseline")
    return passed, lines


def print_report(report: dict):
    e = report["eval"]
    print(f"{report['checkpoint']} (step {report['step']}, {report['params']:,} params)")
    print(f"{e['split']}: {e['tokens']:,} tokens, {e['bytes']:,} bytes")
    print(f"  loss {e['loss']:.4f} | perplexity {e['perplexity']:.2f} | "
          f"bits per byte {e['bits_per_byte']:.4f}")
    print(f"\nsamples (seed {report['sampling']['seed']}):")
    for s in report["samples"]:
        print(f"--- {s['prompt']!r}\n{s['prompt']}{s['completion']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--shards", type=Path, default=None,
                    help="default: the shard dir the checkpoint was trained on")
    ap.add_argument("--split", default="val")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: eval_<checkpoint name>.json next to the checkpoint")
    ap.add_argument("--baseline", type=Path, default=None,
                    help="an earlier report; exit 1 if bits per byte got worse")
    args = ap.parse_args()

    # Read the baseline first: it may be the very file this run is about to overwrite.
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    report = evaluate(args.checkpoint, args.shards, args.split, args.batch_size, args.device)
    print_report(report)
    out = args.out or args.checkpoint.with_name(f"eval_{args.checkpoint.stem}.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwrote {out}")

    if baseline:
        passed, lines = compare(report, baseline)
        print(f"\ncompared with {args.baseline}:")
        print("\n".join(f"  {line}" for line in lines))
        if not passed:
            sys.exit(1)


if __name__ == "__main__":
    main()
