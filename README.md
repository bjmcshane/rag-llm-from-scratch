# rag-llm-from-scratch

Train a retrieval-augmented LLM from scratch: corpus → tokenizer → pretraining → retrieval → inference.
Python for anything that touches the GPU or changes often, Rust for CPU-bound passes over the
whole corpus. [RUST_PYTHON.md](RUST_PYTHON.md) explains the split and the order things get built in.

## Layout

| Path | What's there | Status |
|---|---|---|
| [src/one_doc.py](src/one_doc.py) | End-to-end: fetch → clean → tokenize one Common Crawl doc | Working |
| [src/data_fetch/](src/data_fetch/) | Downloaders per source; Common Crawl extraction + filters | Common Crawl working, others are stubs |
| [src/tokenizer/](src/tokenizer/) | Baseline byte-level BPE (Python) + GPT-2 comparison | Baseline working |
| [src/training/](src/training/) | Small GPT + pretraining loop (PyTorch) | Working on the sample corpus |
| [src/rag/](src/rag/) | Chunking, bge-small embeddings, vector search, retrieval eval | Retrieval working; not yet wired into generation |
| [src/inference/](src/inference/) | KV-cached generation, sampling, streaming CLI | Generation working, serving not started |
| [src/utils/](src/utils/) | Eval (perplexity, bits per byte, fixed samples) | Eval working |
| [rust/](rust/) | Rust crates exposed to Python via PyO3 + maturin | `dedup` working |
| [tests/](tests/) | pytest suite | BPE, shard, training and inference tests |
| `data/` | Downloaded and generated data (git-ignored) | Created by the scripts |

## Setup

Needs [uv](https://docs.astral.sh/uv/) and a Rust toolchain (for `rust/dedup`).

```bash
make install
```

`make help` lists every target. The ones for running the pipeline (each wraps a command below):

| Target | What it does |
|---|---|
| `make tokenizer`, `make shards` | Train the BPE, then tokenize the docs into training shards |
| `make train-trial`, `make generate-trial` | 200-step run in its own folder, then generate from it |
| `make train` | Full run; refuses to overwrite an existing checkpoint without `FORCE=1` |
| `make train-resume STEPS=6000` | Continue the last run up to 6000 total steps |
| `make generate PROMPT="..."`, `make chat` | One prompt, or an interactive prompt |
| `make eval`, `make eval BASELINE=old.json` | Score `best.pt` on the val split; with a baseline, fail if it got worse |
| `make ask QUESTION="..."` | Top passages from `corpus/` for a question, with sources and scores |
| `make eval-rag` | Retrieval recall and MRR on `corpus/eval.yaml` |

Extra flags go through `ARGS`: `make generate ARGS="--temperature 0"`. Dependencies are managed with
`make add PKG=...`, `remove`, `upgrade`, `outdated` and `lock-check`.

## Quick start

Pull Common Crawl WARCs, take the first doc that passes the filters, and tokenize it
(GPT-2 + our BPE). This is the file to hit "Run" on:

```bash
uv run python src/one_doc.py
```

Train the BPE it compares against (500 clean docs, 4096-token vocab):

```bash
uv run --directory src python -m tokenizer.train_bpe --n-docs 500 --vocab-size 4096
```

Pack the sample into token shards and pretrain a small GPT on them:

```bash
uv run --directory src python -m tokenizer.pack_shards
uv run --directory src python -m training.train
```

Generate text from the trained checkpoint (omit `--prompt` for an interactive prompt):

```bash
uv run --directory src python -m inference.generate --prompt "The history of"
```

## Pretrained models and downloads

The tokenizer and GPT are built from scratch and don't use Hugging Face. The one pretrained model
pulled from the Hugging Face Hub is the retrieval embedder.

| Where | What | Links |
|---|---|---|
| [src/rag/embed.py](src/rag/embed.py) | `from transformers import AutoModel, AutoTokenizer` | [transformers docs](https://huggingface.co/docs/transformers), [GitHub](https://github.com/huggingface/transformers) |
| [src/rag/embed.py](src/rag/embed.py) | `AutoTokenizer.from_pretrained(...)` / `AutoModel.from_pretrained(...)` download and cache the model | [Auto classes / `from_pretrained`](https://huggingface.co/docs/transformers/model_doc/auto) |
| [src/rag/embed.py](src/rag/embed.py) | `DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"` (33M params, 384 dims, ~130 MB) | [Model card](https://huggingface.co/BAAI/bge-small-en-v1.5), [FlagEmbedding (GitHub)](https://github.com/FlagOpen/FlagEmbedding), [BGE paper (C-Pack)](https://arxiv.org/abs/2309.07597) |
| `~/.cache/huggingface/hub/` | Where downloaded weights are stored (outside the repo) | [Hub cache docs](https://huggingface.co/docs/huggingface_hub/guides/manage-cache) |

Other downloads that are not from Hugging Face:

| Where | What | Links |
|---|---|---|
| [src/data_fetch/filters.py](src/data_fetch/filters.py) | `fast_langdetect`: fastText `lid.176` language ID. The small model ships in the package; the large one downloads from `dl.fbaipublicfiles.com`. | [fastText language ID](https://fasttext.cc/docs/en/language-identification.html), [fast-langdetect (GitHub)](https://github.com/LlmKira/fast-langdetect) |
| [pyproject.toml](pyproject.toml) | `tokenizers` and `tiktoken`: listed as reference tokenizers to benchmark against; not imported yet. `tiktoken` downloads its files from OpenAI. | [tokenizers docs](https://huggingface.co/docs/tokenizers), [tiktoken (GitHub)](https://github.com/openai/tiktoken) |

Open work is tracked in [TODO.md](TODO.md).
