import numpy as np
import pytest
import torch

from inference.generate import SamplingConfig, TextGenerator, sample_next, stream_ids
from tokenizer.bpe import BPETokenizer
from training.model import GPT, GPTConfig
from training.train import TrainConfig, save_checkpoint

SMALL = GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
GREEDY = SamplingConfig(temperature=0)


def model():
    torch.manual_seed(0)
    return GPT(SMALL).eval()


def test_cached_logits_match_full_forward():
    m = model()
    x = torch.randint(0, 50, (1, 12))
    full, _ = m(x)
    cache = m.new_cache()
    prefill, _ = m(x[:, :5], cache=cache)
    steps = [m(x[:, i : i + 1], cache=cache)[0] for i in range(5, 12)]
    assert torch.allclose(torch.cat([prefill, *steps], dim=1), full, atol=1e-5)
    assert cache.length == 12


def test_cached_multi_token_chunk_is_causal():
    m = model()
    x = torch.randint(0, 50, (1, 10))
    full, _ = m(x)
    cache = m.new_cache()
    m(x[:, :4], cache=cache)
    chunk, _ = m(x[:, 4:], cache=cache)  # 6 new tokens at once on top of a non-empty cache
    assert torch.allclose(chunk, full[:, 4:], atol=1e-5)


def test_cache_overflow_is_an_error():
    m = model()
    cache = m.new_cache()
    m(torch.zeros((1, 16), dtype=torch.long), cache=cache)
    with pytest.raises(ValueError, match="block_size"):
        m(torch.zeros((1, 1), dtype=torch.long), cache=cache)


def test_greedy_stream_matches_reference_generate():
    m = model()
    prompt = [3, 1, 4, 1, 5]
    n_new = 16 - len(prompt)  # stay inside one window: the reference never crops here
    ref = m.generate(torch.tensor([prompt]), n_new, top_k=1)[0, len(prompt) :].tolist()
    got = list(stream_ids(m, prompt, GREEDY.model_copy(update={"max_new_tokens": n_new})))
    assert got == ref


def test_stream_runs_past_block_size():
    out = list(stream_ids(model(), [1], GREEDY.model_copy(update={"max_new_tokens": 60})))
    assert len(out) == 60


def test_stream_stops_before_stop_token():
    m = model()
    first = next(stream_ids(m, [1], GREEDY))
    assert list(stream_ids(m, [1], GREEDY, stop_token=first)) == []


def test_seed_makes_sampling_reproducible():
    m = model()
    cfg = SamplingConfig(max_new_tokens=20, temperature=1.0, seed=7)
    assert list(stream_ids(m, [1], cfg)) == list(stream_ids(m, [1], cfg))


def test_top_k_and_top_p_restrict_candidates():
    logits = torch.tensor([5.0, 4.0, 1.0, 0.0, -1.0])
    gen = torch.Generator().manual_seed(0)
    top2 = SamplingConfig(temperature=1.0, top_k=2, top_p=1.0)
    assert {sample_next(logits, top2, gen) for _ in range(200)} == {0, 1}
    # p = [.71, .26, .01, ...]: token 0 alone covers 0.5, so it is the only candidate.
    nucleus = SamplingConfig(temperature=1.0, top_k=0, top_p=0.5)
    assert {sample_next(logits, nucleus, gen) for _ in range(200)} == {0}


def test_text_generator_round_trips_through_checkpoint(tmp_path):
    texts = ["héllo wörld, the cat sat on the mat. " * 10]
    tok = BPETokenizer.train(texts, vocab_size=300)
    tok.save(tmp_path / "tokenizer.json")
    cfg = GPTConfig(vocab_size=tok.n_vocab, block_size=16, n_layer=1, n_head=2, n_embd=16)
    m = GPT(cfg)
    train_cfg = TrainConfig(shard_dir=tmp_path, out_dir=tmp_path)
    opt = torch.optim.AdamW(m.parameters())
    save_checkpoint(tmp_path / "best.pt", m, opt, 0, 0.0, np.random.default_rng(), train_cfg)

    gen = TextGenerator.from_checkpoint(tmp_path / "best.pt", device="cpu")
    sampling = SamplingConfig(max_new_tokens=30, seed=0)
    pieces = list(gen.stream("the cat", sampling))
    assert all(isinstance(p, str) for p in pieces)
    assert "".join(pieces) == gen.complete("the cat", sampling)
