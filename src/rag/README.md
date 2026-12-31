# src/rag/

Retrieval over [corpus/](../../corpus/README.md), the documents the recruiter chatbot answers from.
**Retrieval works; generation from the passages comes later** (roadmap steps 2 and 4 in
[TODO.md](../../TODO.md)).

```bash
make ask QUESTION="Are you open to remote work?"   # top passages, with scores and sources
make ask QUESTION="..." ARGS="-k 5 --rebuild"      # more passages; re-embed the corpus
make eval-rag                                      # score corpus/eval.yaml
make eval-rag BASELINE=old.json                    # fail if recall or unknown rejection got worse
```

The first run downloads the embedding model (~130 MB) into `~/.cache/huggingface`. Every
pretrained model and download the repo uses, with links, is listed in the
[root README](../../README.md#pretrained-models-and-downloads).

## Files

| File | What it does |
|---|---|
| [chunk.py](chunk.py) | Splits each corpus `.md` file into one passage per `## ` section (or per `### ` if a section is long). Drops HTML comments, TODO lines and empty templates. Each passage starts with "File title > Section" so it makes sense on its own. |
| [embed.py](embed.py) | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) via `transformers`: CLS pooling, unit-length vectors, bge's query prefix on questions. |
| [index.py](index.py) | Brute-force cosine search over a numpy matrix. Cached in `data/rag/` and rebuilt when the corpus text or model changes. |
| [ask.py](ask.py) | `retrieve()` and the `make ask` CLI. Below `--threshold`, says "I don't have that in my notes." |
| [evaluate.py](evaluate.py) | `make eval-rag`: validates `corpus/eval.yaml` and reports recall@1, recall@k, MRR, false-fallback rate, unknown rejection and a suggested threshold. |

## Why these choices

- **A pretrained embedder, not one built from scratch.** With a few hundred passages there's
  nothing to train one on. bge-small was trained on millions of question/passage pairs, is small
  (33M params) and runs on a laptop.
- **No FAISS or HNSW.** Approximate nearest-neighbor indexes pay off at hundreds of thousands
  of vectors. Here a full scan takes well under a millisecond and is exact.
- **Section-level chunks.** The corpus templates are written as self-contained `## ` sections, so
  splitting there keeps each answer whole instead of cutting at an arbitrary token count.
- **A similarity threshold for "I don't know".** The default (0.6) is a placeholder: once the
  corpus is filled in, `make eval-rag` prints the top scores of answerable and not-covered test
  questions, and the threshold goes between them.

## Next

- Add the retrieved passages to the prompt for the language model, and return them with every
  answer.
- A reranker (a cross-encoder over the top 20) if recall@1 is low once the corpus is larger.
