"""Generate text from a pretrained checkpoint: KV-cached decoding, streamed text output.

    uv run --directory src python -m inference.generate --prompt "The history of"
    uv run --directory src python -m inference.generate             # interactive prompt
    uv run --directory src python -m inference.generate --temperature 0 --prompt "..."  # greedy

`TextGenerator` is the API anything else (the RAG layer, a web server) should call:

    gen = TextGenerator.from_checkpoint(DEFAULT_CHECKPOINT)
    for piece in gen.stream("The history of", SamplingConfig(max_new_tokens=100)):
        print(piece, end="", flush=True)
"""

import argparse
import codecs
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import torch
from pydantic import BaseModel, ConfigDict

from tokenizer.bpe import BPETokenizer
from training.model import GPT, GPTConfig
from training.train import pick_device

DATA = Path(__file__).resolve().parents[2] / "data"
DEFAULT_CHECKPOINT = DATA / "checkpoints" / "bpe_4096" / "best.pt"


class SamplingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_new_tokens: int = 200
    temperature: float = 0.8  # 0 = greedy (always the most likely token)
    top_k: int = 50  # keep only the k most likely tokens; 0 = off
    top_p: float = 0.95  # keep the smallest set of tokens with this much probability; 1 = off
    seed: int | None = None  # fixed seed = reproducible output


def sample_next(logits: torch.Tensor, cfg: SamplingConfig, gen: torch.Generator) -> int:
    """Pick the next token id from the logits (vocab,) of one position."""
    logits = logits.float().cpu()
    if cfg.temperature <= 0:
        return int(logits.argmax())
    logits = logits / cfg.temperature
    if 0 < cfg.top_k < logits.numel():
        cutoff = logits.topk(cfg.top_k).values[-1]
        logits = logits.masked_fill(logits < cutoff, -torch.inf)
    probs = logits.softmax(-1)
    if cfg.top_p < 1.0:
        sorted_probs, order = probs.sort(descending=True)
        # Drop a token if the tokens ranked above it already cover top_p; the top one always stays.
        drop = sorted_probs.cumsum(-1) - sorted_probs >= cfg.top_p
        sorted_probs[drop] = 0.0
        probs = torch.zeros_like(probs).scatter_(0, order, sorted_probs)
    return int(torch.multinomial(probs, 1, generator=gen))


@torch.no_grad()
def stream_ids(
    model: GPT, prompt_ids: list[int], cfg: SamplingConfig, stop_token: int | None = None
) -> Iterator[int]:
    """Yield new token ids one at a time; stops before yielding `stop_token`.

    Each step feeds only the newest token and reuses the cached keys/values of the rest. The
    cache holds block_size positions; when it fills, it is rebuilt from the last half of the
    context, so long generations keep a sliding window at the cost of one re-prefill per
    block_size / 2 tokens.
    """
    if not prompt_ids:
        raise ValueError("prompt_ids is empty; start from the end-of-text token instead")
    model.eval()
    device = model.embed.weight.device
    block = model.cfg.block_size
    gen = torch.Generator()
    if cfg.seed is None:
        gen.seed()
    else:
        gen.manual_seed(cfg.seed)

    def prefill(context):
        cache = model.new_cache()
        logits, _ = model(torch.tensor([context], device=device), cache=cache)
        return cache, logits[0, -1]

    ids = list(prompt_ids)
    cache, logits = prefill(ids[-block:])
    for _ in range(cfg.max_new_tokens):
        next_id = sample_next(logits, cfg, gen)
        if next_id == stop_token:
            return
        yield next_id
        ids.append(next_id)
        if cache.length == block:
            cache, logits = prefill(ids[-(block // 2) :])
        else:
            logits, _ = model(torch.tensor([[next_id]], device=device), cache=cache)
            logits = logits[0, -1]


def load_checkpoint(path: Path, device: torch.device) -> tuple[GPT, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


def find_tokenizer(ckpt: dict, ckpt_path: Path) -> Path:
    """The tokenizer the shards were packed with, else data/tokenizer/<checkpoint dir>.json."""
    candidates = [DATA / "tokenizer" / f"{ckpt_path.parent.name}.json"]
    if shard_dir := ckpt.get("config", {}).get("shard_dir"):
        candidates.insert(0, Path(shard_dir) / "tokenizer.json")
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"no tokenizer found; tried {', '.join(map(str, candidates))}")


class TextGenerator:
    def __init__(self, model: GPT, tok: BPETokenizer):
        if tok.n_vocab != model.cfg.vocab_size:
            raise ValueError(
                f"tokenizer has {tok.n_vocab} tokens but the model expects {model.cfg.vocab_size}"
            )
        self.model, self.tok = model, tok

    @classmethod
    def from_checkpoint(cls, path=DEFAULT_CHECKPOINT, tokenizer=None, device="auto"):
        path = Path(path)
        model, ckpt = load_checkpoint(path, pick_device(device))
        tok = BPETokenizer.load(tokenizer or find_tokenizer(ckpt, path))
        return cls(model, tok)

    def stream(self, prompt: str, cfg: SamplingConfig | None = None) -> Iterator[str]:
        """Yield the continuation of `prompt` as text, piece by piece.

        Starts from end-of-text, like a fresh document in the packed training stream. The prompt
        is encoded as plain text, so a literal "<|endoftext|>" in it can't end the document.
        Tokens can split a multi-byte character, so bytes go through an incremental decoder.
        """
        cfg = cfg or SamplingConfig()
        eot = self.tok.eot_token
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        for token_id in stream_ids(self.model, [eot, *self.tok.encode_ordinary(prompt)], cfg, eot):
            if piece := decoder.decode(self.tok.decode_bytes([token_id])):
                yield piece
        if tail := decoder.decode(b"", final=True):
            yield tail

    def complete(self, prompt: str, cfg: SamplingConfig | None = None) -> str:
        return "".join(self.stream(prompt, cfg))


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--tokenizer", type=Path, default=None, help="default: found from checkpoint")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--prompt", default=None, help="omit for an interactive prompt")
    for name, field in SamplingConfig.model_fields.items():
        kind = int if name == "seed" else field.annotation
        ap.add_argument("--" + name.replace("_", "-"), type=kind, default=field.default)
    args = ap.parse_args()
    sampling = SamplingConfig(**{k: getattr(args, k) for k in SamplingConfig.model_fields})
    return args, sampling


def run(gen: TextGenerator, prompt: str, cfg: SamplingConfig):
    print(prompt, end="", flush=True)
    t0, n = time.perf_counter(), 0
    for piece in gen.stream(prompt, cfg):
        print(piece, end="", flush=True)
        n += 1
    print(f"\n[{n} pieces in {time.perf_counter() - t0:.2f}s]", file=sys.stderr)


def main():
    args, cfg = parse_args()
    gen = TextGenerator.from_checkpoint(args.checkpoint, args.tokenizer, args.device)
    print(
        f"loaded {args.checkpoint} ({gen.model.num_params():,} params, "
        f"device {gen.model.embed.weight.device})",
        file=sys.stderr,
    )
    if args.prompt is not None:
        run(gen, args.prompt, cfg)
        return
    print(
        "Type a prompt and press Enter (empty line = start from nothing, Ctrl-D quits).",
        file=sys.stderr,
    )
    while True:
        try:
            prompt = input("> ")
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            return
        run(gen, prompt, cfg)


if __name__ == "__main__":
    main()
