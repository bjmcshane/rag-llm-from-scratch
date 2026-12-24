"""Pretrain the GPT on packed token shards.

    uv run --directory src python -m training.train
    uv run --directory src python -m training.train --max-steps 6000 --resume

Every field of TrainConfig is a flag. Checkpoints go to `out_dir`: last.pt (resume from here) and
best.pt (lowest validation loss so far).
"""

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict

from tokenizer.bpe import EOT, BPETokenizer
from training.dataset import TokenShards
from training.model import GPT, GPTConfig

DATA = Path(__file__).resolve().parents[2] / "data"


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shard_dir: Path = DATA / "shards" / "bpe_4096"
    out_dir: Path = DATA / "checkpoints" / "bpe_4096"
    resume: bool = False
    # model
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    # optimization
    batch_size: int = 32
    accum_steps: int = 1  # optimizer steps use accum_steps * batch_size windows
    max_steps: int = 3000  # optimizer steps
    lr: float = 1e-3
    min_lr: float = 1e-5
    warmup_steps: int = 200
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    # bookkeeping
    eval_every: int = 250
    eval_batches: int = 20
    log_every: int = 50
    sample_tokens: int = 60  # sampled at each eval so you can read progress; 0 disables
    wandb: bool = False
    wandb_project: str = "rag-llm-from-scratch"
    seed: int = 1337
    device: str = "auto"


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def autocast_for(device: torch.device):
    """bf16 needs no GradScaler; elsewhere (fp16-only GPUs, MPS, CPU) stay in full precision."""
    enabled = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled)


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warmup to cfg.lr, then cosine decay to cfg.min_lr at max_steps."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    span = max(1, cfg.max_steps - cfg.warmup_steps)
    progress = min(1.0, (step - cfg.warmup_steps) / span)
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def estimate_loss(model, data, cfg, device) -> float:
    """Mean loss over the same windows on every call (fixed seed), so evals are comparable."""
    model.eval()
    rng = np.random.default_rng(cfg.seed)
    losses = []
    for _ in range(cfg.eval_batches):
        x, y = data.sample(cfg.batch_size, rng)
        with autocast_for(device):
            _, loss = model(x.to(device), y.to(device))
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def save_checkpoint(path, model, optimizer, step, best_val, rng, cfg):
    """Write to a temp file first, so a crash mid-save can't destroy the previous checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "best_val": best_val,
            "numpy_rng": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "config": cfg.model_dump(mode="json"),
            "model_config": model.cfg.model_dump(),
        },
        tmp,
    )
    os.replace(tmp, path)


def sample_text(model, tok, cfg, device) -> str:
    start = torch.tensor([[tok.eot_token]], device=device)
    ids = model.generate(start, cfg.sample_tokens, top_k=50, stop_token=tok.eot_token)
    return tok.decode(ids[0, 1:].tolist()).replace(EOT, "")


def train(cfg: TrainConfig) -> list[dict]:
    """Run training and return the eval history: [{"step", "train_loss", "val_loss"}, ...]."""
    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    train_data = TokenShards(cfg.shard_dir, "train", cfg.block_size)
    val_data = TokenShards(cfg.shard_dir, "val", cfg.block_size)
    tok = BPETokenizer.load(cfg.shard_dir / "tokenizer.json")

    model = GPT(
        GPTConfig(
            vocab_size=train_data.meta["n_vocab"],
            block_size=cfg.block_size,
            n_layer=cfg.n_layer,
            n_head=cfg.n_head,
            n_embd=cfg.n_embd,
            dropout=cfg.dropout,
        )
    ).to(device)
    optimizer = torch.optim.AdamW(model.param_groups(cfg.weight_decay), lr=cfg.lr)

    start_step, best_val = 0, math.inf
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    last, best = cfg.out_dir / "last.pt", cfg.out_dir / "best.pt"
    if cfg.resume:
        ckpt = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step, best_val = ckpt["step"], ckpt["best_val"]
        rng.bit_generator.state = ckpt["numpy_rng"]
        torch.set_rng_state(ckpt["torch_rng"])
        print(f"resumed from {last} at step {start_step}")

    print(f"device {device}, {model.num_params():,} params, chance loss "
          f"{math.log(train_data.meta['n_vocab']):.2f}")

    run = None
    if cfg.wandb:
        import wandb

        run = wandb.init(
            project=cfg.wandb_project, dir=cfg.out_dir, config=cfg.model_dump(mode="json")
        )

    def evaluate(step, best_val):
        losses = {
            "train_loss": estimate_loss(model, train_data, cfg, device),
            "val_loss": estimate_loss(model, val_data, cfg, device),
        }
        print(f"step {step:>6} | train {losses['train_loss']:.4f} | val {losses['val_loss']:.4f}")
        if run:
            run.log(losses, step=step)
        if cfg.sample_tokens:
            print(f"  sample: {sample_text(model, tok, cfg, device)!r}")
        if losses["val_loss"] < best_val:
            best_val = losses["val_loss"]
            save_checkpoint(best, model, optimizer, step, best_val, rng, cfg)
        save_checkpoint(last, model, optimizer, step, best_val, rng, cfg)
        return {"step": step, **losses}, best_val

    history = []
    model.train()
    t0, running = time.perf_counter(), 0.0
    for step in range(start_step, cfg.max_steps):
        if step % cfg.eval_every == 0 and step != start_step:
            result, best_val = evaluate(step, best_val)
            history.append(result)

        lr = lr_at(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(cfg.accum_steps):
            x, y = train_data.sample(cfg.batch_size, rng)
            with autocast_for(device):
                _, loss = model(x.to(device), y.to(device))
            (loss / cfg.accum_steps).backward()
            step_loss += loss.item() / cfg.accum_steps
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        running += step_loss
        if (step + 1) % cfg.log_every == 0:
            elapsed, avg = time.perf_counter() - t0, running / cfg.log_every
            t0, running = time.perf_counter(), 0.0
            print(f"step {step + 1:>6} | loss {avg:.4f} | lr {lr:.2e} | "
                  f"grad {grad_norm.item():.2f} | {cfg.log_every / elapsed:.1f} steps/s")
            if run:
                run.log({"loss": avg, "lr": lr, "grad_norm": grad_norm.item()}, step=step + 1)

    if start_step < cfg.max_steps:
        result, best_val = evaluate(cfg.max_steps, best_val)
        history.append(result)
    if run:
        run.finish()
    return history


def parse_args() -> TrainConfig:
    ap = argparse.ArgumentParser()
    for name, field in TrainConfig.model_fields.items():
        flag = "--" + name.replace("_", "-")
        if field.annotation is bool:
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=field.default)
        else:
            ap.add_argument(flag, type=field.annotation, default=field.default)
    return TrainConfig(**vars(ap.parse_args()))


if __name__ == "__main__":
    train(parse_args())
