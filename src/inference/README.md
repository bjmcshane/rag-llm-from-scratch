# src/inference/

Text generation from a trained checkpoint.

| File | What's there |
|---|---|
| [generate.py](generate.py) | KV-cached decoding, temperature / top-k / top-p sampling, streamed text, CLI |

```bash
uv run --directory src python -m inference.generate --prompt "The history of"
uv run --directory src python -m inference.generate                 # interactive prompt
uv run --directory src python -m inference.generate --temperature 0 --prompt "..."   # greedy
uv run --directory src python -m inference.generate --seed 1 --top-p 0.9 --max-new-tokens 100
```

Defaults to `data/checkpoints/bpe_4096/best.pt`, and finds the tokenizer the checkpoint's shards
were packed with (`--checkpoint`, `--tokenizer` to override).

From Python, `TextGenerator` is what the RAG layer and a web server should call:

```python
from inference.generate import SamplingConfig, TextGenerator

gen = TextGenerator.from_checkpoint()
for piece in gen.stream("The history of", SamplingConfig(max_new_tokens=100)):
    print(piece, end="", flush=True)
```

- **KV cache:** each step feeds only the newest token. The cache holds `block_size` positions;
  when it fills, it is rebuilt from the last half of the context (a sliding window). The
  recompute-everything `GPT.generate` in [training/model.py](../training/model.py) is the
  reference the cached path is tested against.
- **Prompts** start from `<|endoftext|>`, like a new document in the packed training stream,
  and are encoded as plain text, so typing `<|endoftext|>` can't end the document.
- **Streaming** goes through an incremental UTF-8 decoder, since a token can end mid-character.

Planned:

- RAG mode: prepend passages retrieved by [src/rag/](../rag/) to the prompt.
- An HTTP endpoint (streaming) for the portfolio site.
- Optionally a Rust server with `candle` (see [RUST_PYTHON.md](../../RUST_PYTHON.md)).
