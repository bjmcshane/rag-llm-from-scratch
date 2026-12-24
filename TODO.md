# TODO

**End goal:** host this RAG LLM on the in-house Mac mini and call it over HTTP from the portfolio
website. See [Hosting](#hosting-mac-mini--portfolio-website).

## Data: Common Crawl quality

- [ ] **Model-based spam / quality classifier.** The rule filters in `src/data_fetch/filters.py` miss
  machine-generated spam that looks like fluent English (e.g. the `actual-proof.de/.../ebook-...`
  pages that pass every heuristic).
  - [ ] Build labeled data: positives from high-quality sources (Wikipedia, arXiv, Stack Exchange,
    Gutenberg), negatives from random Common Crawl docs that pass the current filters.
    Optionally have an LLM score a few thousand CC samples for "educational value" 0–5
    (FineWeb-Edu approach) and use those as labels.
  - [ ] Train a cheap classifier: fastText supervised first (fast, CPU only), then compare against
    logistic regression on embeddings from a small encoder.
  - [ ] Add `classifier_filter(text)` to `filters.py`, run after `quality_filter` and before dedup;
    pick the score threshold by hand-reading samples around the cutoff.
  - [ ] Track kept-rate and drop reasons per WARC in the `stats` Counter.
- [ ] **URL / domain blocklist.** Drop known spam, adult and gambling domains before downloading
  the body (e.g. the UT1 blocklist used by FineWeb), plus a list of domains we find by hand.

## Hosting: Mac mini + portfolio website

Planned request path: browser → portfolio site backend → tunnel → API on the Mac mini → model.

Needed first:

- [ ] **A model worth serving.** The current one (1.3M parameters, 450 training docs) writes nonsense.
  Needs much more data and a larger model, sized to the Mac mini's memory.
- [ ] **Retrieval** ([src/rag/](src/rag/README.md)): chunk, embed, index, and add the retrieved
  passages to the prompt.

API server:

- [ ] Wrap `TextGenerator` in a small HTTP server (e.g. FastAPI): `POST /generate` that streams text
  as it is generated, and `GET /health`. Load the model once at startup.
- [ ] Limit prompt length, `max_new_tokens` and request time, and queue requests so only a set number
  generate at once.
- [ ] Add tests, and a `make serve` target to run it locally.

Mac mini:

- [ ] Record its chip and memory, then measure tokens/second and memory use on it.
- [ ] Copy over the checkpoint, tokenizer and retrieval index (`data/` is git-ignored, so a
  `git clone` won't include them).
- [ ] Run the server with `launchd` so it starts at boot and restarts after a crash; stop the Mac
  from sleeping.

Exposing it safely:

- [ ] Use a tunnel (e.g. Cloudflare Tunnel) for HTTPS without opening a port on the home router.
- [ ] Require an API key, kept on the site's backend and never in browser code.
- [ ] Rate-limit per visitor, and log errors and latency.

Portfolio website:

- [ ] Add a backend route that forwards to the API, and a chat UI that shows text as it streams in.
- [ ] Show a clear "offline" message when the Mac mini can't be reached.
