import math

import numpy as np
import pytest
import torch

from tokenizer.bpe import BPETokenizer
from tokenizer.pack_shards import pack, write_split
from training.dataset import TokenShards
from training.model import GPT, GPTConfig, apply_rope, rope_tables
from training.train import TrainConfig, lr_at, train

TEXTS = [f"the quick brown fox number {i} jumps over the lazy dog. " * 20 for i in range(20)]
SMALL = GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer.train(TEXTS, vocab_size=300)


@pytest.fixture(scope="module")
def shards(tok, tmp_path_factory):
    out = tmp_path_factory.mktemp("shards")
    pack(TEXTS, tok, out)
    return out


def test_pack_round_trips_and_terminates_docs(tok, shards):
    meta_split_ids = np.fromfile(shards / "train_00000.bin", dtype="<u2").tolist()
    expected = [i for t in TEXTS[:-2] for i in tok.encode_ordinary(t) + [tok.eot_token]]
    assert meta_split_ids == expected


def test_val_docs_are_the_held_out_tail(tok, shards):
    val = np.fromfile(shards / "val_00000.bin", dtype="<u2").tolist()
    assert tok.decode(val).split("<|endoftext|>")[:-1] == TEXTS[-2:]


def test_literal_eot_text_is_not_a_doc_break(tok, tmp_path):
    pack(["a<|endoftext|>b", "c"], tok, tmp_path)
    ids = np.fromfile(tmp_path / "train_00000.bin", dtype="<u2").tolist()
    assert ids.count(tok.eot_token) == 1 and ids[-1] == tok.eot_token


def test_shards_roll_over_without_splitting_docs(tmp_path):
    split = write_split([[1, 2], [3, 4], [5]], tmp_path, "train", shard_tokens=3)
    assert split == {"docs": 3, "tokens": 5, "shards": ["train_00000.bin", "train_00001.bin"]}
    assert np.fromfile(tmp_path / "train_00000.bin", dtype="<u2").tolist() == [1, 2, 3, 4]
    assert np.fromfile(tmp_path / "train_00001.bin", dtype="<u2").tolist() == [5]


def test_windows_are_shifted_slices(tok, shards):
    data = TokenShards(shards, "train", block_size=8)
    full = np.fromfile(shards / "train_00000.bin", dtype="<u2")
    x, y = data.sample(16, np.random.default_rng(0))
    assert x.shape == y.shape == (16, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])
    as_bytes = full.tobytes()
    for window in torch.cat([x, y[:, -1:]], dim=1).numpy().astype("<u2"):
        assert window.tobytes() in as_bytes


def test_short_split_is_an_error(shards):
    with pytest.raises(ValueError, match="no val shard"):
        TokenShards(shards, "val", block_size=10_000_000)


def test_rope_preserves_norm_and_position_zero_is_identity():
    cos, sin = rope_tables(8, 10)
    x = torch.randn(10, 8)
    rotated = apply_rope(x, cos, sin)
    assert torch.allclose(rotated.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    assert torch.allclose(rotated[0], x[0])


def test_embeddings_are_tied():
    model = GPT(SMALL)
    assert model.lm_head.weight is model.embed.weight
    assert sum(p is model.embed.weight for p in model.parameters()) == 1


def test_model_is_causal():
    model = GPT(SMALL).eval()
    a = torch.randint(0, 50, (1, 16))
    b = a.clone()
    b[0, 10:] = (b[0, 10:] + 1) % 50
    la, lb = model(a)[0], model(b)[0]
    assert torch.allclose(la[0, :10], lb[0, :10], atol=1e-5)
    assert not torch.allclose(la[0, 10:], lb[0, 10:], atol=1e-5)


def test_position_matters():
    model = GPT(SMALL).eval()
    x = torch.tensor([[1, 2, 3, 4, 5, 6]])
    swapped = torch.tensor([[2, 1, 3, 4, 5, 6]])
    assert not torch.allclose(model(x)[0][0, -1], model(swapped)[0][0, -1], atol=1e-5)


def test_initial_loss_is_near_chance():
    torch.manual_seed(0)
    _, loss = GPT(SMALL)(torch.randint(0, 50, (8, 16)), torch.randint(0, 50, (8, 16)))
    assert abs(loss.item() - math.log(50)) < 0.3


def test_overfits_one_batch():
    torch.manual_seed(0)
    model = GPT(SMALL)
    x = torch.randint(0, 50, (4, 16))
    y = torch.roll(x, -1, dims=1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(200):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_generate_respects_length_and_stop_token():
    model = GPT(SMALL)
    start = torch.zeros((1, 1), dtype=torch.long)
    out = model.generate(start, 40, top_k=1)  # longer than block_size, so the context is cropped
    assert out.shape == (1, 41)
    stopped = model.generate(start, 40, top_k=1, stop_token=out[0, 1].item())
    assert stopped.shape == (1, 2)


def test_lr_schedule():
    cfg = TrainConfig(lr=1.0, min_lr=0.1, warmup_steps=10, max_steps=110)
    assert lr_at(0, cfg) == pytest.approx(0.1)
    assert lr_at(9, cfg) == pytest.approx(1.0)
    assert lr_at(10, cfg) == pytest.approx(1.0)
    assert lr_at(60, cfg) == pytest.approx(0.55)
    assert lr_at(110, cfg) == pytest.approx(0.1)


def small_train_cfg(shards, out, **kw):
    return TrainConfig(
        shard_dir=shards, out_dir=out, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0,
        batch_size=8, warmup_steps=2, eval_every=1000, eval_batches=2, log_every=1000,
        sample_tokens=0, device="cpu", **kw,
    )


def test_training_reduces_loss(shards, tmp_path):
    history = train(small_train_cfg(shards, tmp_path, max_steps=120, lr=3e-3))
    assert history[-1]["train_loss"] < math.log(300) / 2
    assert (tmp_path / "last.pt").exists() and (tmp_path / "best.pt").exists()


def test_resume_matches_uninterrupted_run(shards, tmp_path):
    whole, resume_from = tmp_path / "whole", tmp_path / "resume"
    train(small_train_cfg(shards, whole, max_steps=8))

    partial = small_train_cfg(shards, resume_from, max_steps=8).model_copy(update={"eval_every": 4})
    _run_until(partial, stop_after_eval_at=4)
    train(partial.model_copy(update={"resume": True}))

    a = torch.load(whole / "last.pt", weights_only=True)["model"]
    b = torch.load(resume_from / "last.pt", weights_only=True)["model"]
    for name in a:
        assert torch.equal(a[name], b[name]), name


class _Stop(Exception):
    pass


def _run_until(cfg, stop_after_eval_at):
    """Run `train` but crash right after the checkpoint written at `stop_after_eval_at`."""
    import training.train as t

    original = t.save_checkpoint

    def stopping(path, model, optimizer, step, *rest):
        original(path, model, optimizer, step, *rest)
        if path.name == "last.pt" and step == stop_after_eval_at:
            raise _Stop

    t.save_checkpoint = stopping
    try:
        with pytest.raises(_Stop):
            train(cfg)
    finally:
        t.save_checkpoint = original
