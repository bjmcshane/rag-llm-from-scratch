import json
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from inference.generate import SamplingConfig
from tokenizer.bpe import BPETokenizer
from tokenizer.pack_shards import pack
from training.model import GPT, GPTConfig
from training.train import TrainConfig, save_checkpoint
from utils.evaluate import compare, evaluate, perplexity, score_tokens, token_byte_lengths

TEXTS = [f"the quick brown fox number {i} jumps over the lazy dog. " * 5 for i in range(20)]
SMALL = GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
QUICK = SamplingConfig(max_new_tokens=8, seed=0)


def model(cfg=SMALL):
    torch.manual_seed(0)
    return GPT(cfg).eval()


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer.train(TEXTS, vocab_size=300)


@pytest.fixture(scope="module")
def shards(tok, tmp_path_factory):
    out = tmp_path_factory.mktemp("shards")
    pack(TEXTS, tok, out)
    return out


def test_one_window_matches_a_plain_forward_pass():
    m, tokens = model(), np.random.default_rng(0).integers(50, size=17).astype("<u2")
    total, count = score_tokens(m, tokens)
    ids = torch.from_numpy(tokens.astype(np.int64))[None]
    logits, _ = m(ids[:, :-1])
    expected = F.cross_entropy(logits[0], ids[0, 1:], reduction="sum").item()
    assert count == 16 and total == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("n", [2, 17, 50, 64, 65])
def test_every_token_after_the_first_is_scored_once(n):
    tokens = np.random.default_rng(n).integers(50, size=n).astype("<u2")
    _, count = score_tokens(model(), tokens)
    assert count == n - 1


def test_batch_size_does_not_change_the_score():
    m, tokens = model(), np.random.default_rng(1).integers(50, size=200).astype("<u2")
    a, _ = score_tokens(m, tokens, batch_size=1)
    b, _ = score_tokens(m, tokens, batch_size=5)
    assert a == pytest.approx(b, rel=1e-5)


def test_uniform_model_has_perplexity_equal_to_vocab(tok, shards):
    # Zero embeddings make every activation zero, so the logits are all equal.
    m = model(GPTConfig(vocab_size=tok.n_vocab, block_size=16, n_layer=1, n_head=2, n_embd=16,
                        dropout=0.0))
    with torch.no_grad():
        m.embed.weight.zero_()
    result = perplexity(m, tok, shards, "val")
    assert result["perplexity"] == pytest.approx(tok.n_vocab, rel=1e-4)
    expected_bpb = result["tokens"] * math.log2(tok.n_vocab) / result["bytes"]
    assert result["bits_per_byte"] == pytest.approx(expected_bpb, rel=1e-4)


def test_byte_count_is_the_split_text(tok, shards):
    val_text = "".join(TEXTS[-2:])  # pack holds out the last 10%: 2 of 20 docs
    result = perplexity(model(GPTConfig(vocab_size=tok.n_vocab, block_size=16, n_layer=1,
                                        n_head=2, n_embd=16)), tok, shards, "val")
    first_token_bytes = len(tok.decode_bytes(tok.encode_ordinary(TEXTS[-2])[:1]))
    assert result["bytes"] == len(val_text.encode()) - first_token_bytes
    assert token_byte_lengths(tok)[tok.eot_token] == 0


def test_vocab_mismatch_is_an_error(tok, shards):
    with pytest.raises(ValueError, match="tokens"):
        perplexity(model(), tok, shards, "val")


def test_report_is_reproducible_and_serializable(tok, shards, tmp_path):
    cfg = GPTConfig(vocab_size=tok.n_vocab, block_size=16, n_layer=1, n_head=2, n_embd=16)
    m = model(cfg)
    ckpt = tmp_path / "best.pt"
    opt = torch.optim.AdamW(m.parameters())
    train_cfg = TrainConfig(shard_dir=shards, out_dir=tmp_path)
    save_checkpoint(ckpt, m, opt, 7, 0.0, np.random.default_rng(), train_cfg)

    a = evaluate(ckpt, device="cpu", prompts=["the", ""], sampling=QUICK)
    b = evaluate(ckpt, device="cpu", prompts=["the", ""], sampling=QUICK)
    assert a["step"] == 7 and a["eval"]["split"] == "val"
    assert a["samples"] == b["samples"] and a["eval"] == b["eval"]
    assert a["checkpoint_sha256"] == b["checkpoint_sha256"]
    json.dumps(a)


def _report(bpb, ppl=10.0, vocab=300, n_bytes=1000):
    return {"model_config": {"vocab_size": vocab},
            "eval": {"split": "val", "bytes": n_bytes, "perplexity": ppl, "bits_per_byte": bpb}}


def test_compare_passes_only_when_no_worse():
    assert compare(_report(1.0), _report(1.2))[0]
    assert compare(_report(1.2), _report(1.2))[0]
    assert not compare(_report(1.3), _report(1.2))[0]


def test_compare_skips_perplexity_across_tokenizers_and_flags_other_text():
    _, lines = compare(_report(1.0, vocab=300), _report(1.2, vocab=4096, n_bytes=999))
    assert not any(line.startswith("perplexity") for line in lines)
    assert lines[0].startswith("warning")
