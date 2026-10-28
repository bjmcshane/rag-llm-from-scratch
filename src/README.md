# src/

Python source, one directory per pipeline stage. Data flows top to bottom:

1. [data_fetch/](data_fetch/): pull raw text from each source and clean it (filters + dedup).
2. [tokenizer/](tokenizer/): turn clean text into token ids.
3. [training/](training/): pretrain the LM on packed token shards.
4. [rag/](rag/): embed and index documents, retrieve passages for a query.
5. [inference/](inference/): generate from the trained model, with retrieved context.

[utils/](utils/) holds shared glue (eval, configs, plotting).

[one_doc.py](one_doc.py) runs the pipeline end to end on a single document: pull WARCs,
keep the first doc that passes the filters + dedup, tokenize it with GPT-2 and our BPE, and
write the ids to `data/one_doc/`.

## Imports and running scripts

Each stage directory is a package (it has an `__init__.py`), and `src/` itself is the import
root, not a package. Code imports across stages by package name:

```python
from data_fetch.common_crawl import first_clean_doc
from tokenizer.bpe import BPETokenizer
```

Python puts a script's own directory on `sys.path`, so how you run something decides whether
`src/` is the import root:

- **Scripts directly in `src/`** (like `one_doc.py`) run as files, and the editor's Run button
  works: `uv run python src/one_doc.py`.
- **Modules inside a package** (like `tokenizer/train_bpe.py` or `data_fetch/common_crawl.py`)
  run with `-m` from `src/`: `uv run --directory src python -m tokenizer.train_bpe`. Running
  them as files puts their own directory on the path instead, and `from data_fetch...` fails.
- **Tests**: pytest adds `src/` to the path (`pythonpath` in `pyproject.toml`).

There's no package install (`[tool.uv] package = false`), so nothing outside these routes can
import from `src/`.
