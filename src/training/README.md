# src/training/

Pretraining the language model in PyTorch.

| File | What's there |
|---|---|
| [dataset.py](dataset.py) | Random fixed-length windows from the memory-mapped `uint16` shards |
| [model.py](model.py) | Small GPT-style decoder: pre-norm, RoPE, tied embeddings |
| [train.py](train.py) | AdamW, warmup + cosine decay, gradient accumulation, checkpoints, resume |

Shards come from [tokenizer/pack_shards.py](../tokenizer/pack_shards.py): each doc ends in
`<|endoftext|>`, and `val` is the 10% of docs held out of tokenizer training.

```bash
uv run --directory src python -m tokenizer.pack_shards
uv run --directory src python -m training.train
uv run --directory src python -m training.train --max-steps 6000 --resume
```

Every `TrainConfig` field is a flag (`--n-layer 6`, `--batch-size 64`). Checkpoints go to
`data/checkpoints/<tokenizer name>/`: `last.pt` to resume, `best.pt` for the lowest val loss.

- **Mixed precision** is bf16 on CUDA GPUs that support it; MPS and CPU run in full precision.
- **Weights & Biases** logging is off by default; turn it on with `--wandb`.

This stays in Python: the compute runs in CUDA kernels either way (see
[RUST_PYTHON.md](../../RUST_PYTHON.md)).
