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
| [src/training/](src/training/) | Pretraining loop (PyTorch) | Not started |
| [src/rag/](src/rag/) | Retrieval index + RAG orchestration | Not started |
| [src/inference/](src/inference/) | Generation / serving | Not started |
| [src/utils/](src/utils/) | Eval, configs, plotting | Not started |
| [rust/](rust/) | Rust crates exposed to Python via PyO3 + maturin | `dedup` working |
| [tests/](tests/) | pytest suite | BPE tests |
| `data/` | Downloaded and generated data (git-ignored) | Created by the scripts |

## Setup

Needs [uv](https://docs.astral.sh/uv/) and a Rust toolchain (for `rust/dedup`).

```bash
make install
```

`make help` lists every target (`lint`, `format`, `test`, `test-rust`, ...).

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

Open work is tracked in [TODO.md](TODO.md).
