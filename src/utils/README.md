# src/utils/

Shared Python helpers used across stages.

| File | What's there |
|---|---|
| [evaluate.py](evaluate.py) | Perplexity and bits per byte on a fixed split, fixed-seed samples, baseline comparison |

```bash
make eval                                   # best.pt; writes data/checkpoints/bpe_4096/eval_best.json
make eval-trial                             # the `make train-trial` model
make eval BASELINE=path/to/old/eval_best.json   # exit 1 if bits per byte got worse
```

- **Fixed, not random.** Training's val loss averages random windows. `evaluate.py` scores every
  token of the split exactly once, in order, so the same checkpoint always gets the same number.
- **Perplexity vs bits per byte.** Perplexity is e^loss per token, so it depends on the tokenizer:
  compare it only between models with the same one. Bits per byte divides the same total loss by
  the text's size in bytes, so it also compares models with different tokenizers, as long as the
  val split holds the same documents. `--baseline` compares bits per byte for that reason.
- **The report** (JSON, next to the checkpoint) records the checkpoint's step and SHA-256, the git
  commit, the tokenizer and shards used, the scores, and the samples. A report whose SHA-256 no
  longer matches the checkpoint is stale.
- **Prompts** are in `PROMPTS`. Add new ones at the end so older reports stay comparable.

Planned: retrieval recall and recruiter test-question accuracy (see [TODO.md](../../TODO.md)),
config loading, plotting.
