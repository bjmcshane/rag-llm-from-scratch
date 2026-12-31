# TODO

**End goal:** host this RAG LLM on the in-house Mac mini and call it over HTTP from the portfolio
website. See [Hosting](#hosting-mac-mini--portfolio-website).

## Roadmap

Stages 1–4 of the standard LLM pipeline (tokenizer, data, base model) work at toy scale. In order:

1. **Evaluation**: fixed tests, so runs can be compared. *Small.* → [Evaluation](#evaluation)
2. **Scale up the base model**: longer context, 100M+ parameters, rented GPU. *Big.*
   → [Base model scale-up](#base-model-scale-up), [Data](#data-common-crawl-quality)
3. **RAG over my documents**: embedding model, chunking, index. Independent of the language model,
   so it can be built alongside 1–2. *Medium.* → [src/rag/](src/rag/README.md),
   [Recruiter Q&A](#recruiter-qa-corpus-and-answers)
4. **Fine-tune to answer from passages**: a base model only continues text; it has to be taught
   to answer a question from retrieved passages. *Medium.*
   → [Fine-tuning](#fine-tuning-answering-from-retrieved-passages)
5. **Export and serve**: safetensors and a streaming HTTP endpoint. *Small.*
   → [Hosting](#hosting-mac-mini--portfolio-website)
6. **Pass/fail check, then deploy** to the Mac mini and the portfolio site. *Medium.*

Skipped on purpose: RLHF / DPO / Constitutional AI (not needed for a demo), multi-GPU training,
and quantization (a 125M–1B model fits on the Mac mini without it).

Reference: `ai-engineering-from-scratch/phases/10-llms-from-scratch/` (lessons 06, 10, 13, 14),
plus `phases/11-llm-engineering/06-rag` and `phases/05-nlp-foundations-to-advanced/23-chunking-strategies-rag`.

## Evaluation

- [x] Perplexity (and bits per byte) on a fixed held-out set, the same every run: `make eval`
  ([src/utils/evaluate.py](src/utils/evaluate.py)).
- [x] A fixed list of sample prompts, generated with a fixed seed, saved in each report.
- [x] `make eval BASELINE=old.json` fails if bits per byte got worse than an earlier report.
- [x] Recruiter test-question retrieval accuracy: `make eval-rag` (recall@k, MRR, unknown
  rejection), gated with `BASELINE=` like `make eval`.
- [ ] Before each training run, write down the pass/fail thresholds (e.g. val perplexity must beat
  the deployed model; recruiter test questions must reach X% correct). Deploy only if all pass.

## Base model scale-up

- [ ] Record the Mac mini's chip and memory; they cap the model size.
- [ ] Pick a target: context (`block_size`) ~1,024, ~100M+ parameters, a vocabulary size, and a
  token budget (~20 tokens per parameter, so ~2.5B tokens for 125M).
- [ ] Estimate compute before renting a GPU: 6 × parameters × tokens FLOPs → GPU hours → cost.
- [ ] Fetch and pack enough data (Common Crawl plus the other sources in `src/data_fetch/`); the
  Python BPE and packer may be too slow at this size (see RUST_PYTHON.md for porting to Rust).
- [ ] Optional cheap architecture upgrades first (lesson 14): RMSNorm, SwiGLU, grouped-query attention.
- [ ] Set up a rented-GPU workflow: copy shards up, train, copy checkpoints back.

Run tracking (lesson 13, scaled down):

- [ ] One folder per run (`data/runs/<name>/`) instead of overwriting `checkpoints/bpe_4096/best.pt`.
- [ ] A `manifest.json` per run: git commit, hashes of the tokenizer and shards, config, final metrics.
- [ ] Export the model to serve as safetensors (weights only); keep `.pt` for resuming training.
- [ ] Treat a good base checkpoint as fixed: fine-tuning, RAG and serving iterate on top of it.

## Fine-tuning: answering from retrieved passages

A base model asked a question tends to keep writing (more questions, more passage text) instead of
answering. This stage teaches it the format: passages + question → answer grounded in them.

- [ ] Add special tokens for the parts of a prompt (passages, question, answer) and a template that
  turns them into one token sequence (lesson 02). The tokenizer currently has only `<|endoftext|>`.
- [ ] Training data: a reading-comprehension dataset such as SQuAD (passage + question → answer),
  plus Q&A pairs written from my own documents. Keep the recruiter test questions out of it.
- [ ] Masked loss: compute the loss only on answer tokens, not on the passages and question (lesson 06).
- [ ] Training loop that starts from the base checkpoint and writes a separate fine-tuned checkpoint.
- [ ] Compare base vs fine-tuned on the recruiter test questions, and check general perplexity
  didn't get much worse.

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

## Recruiter Q&A: corpus and answers

Recruiters ask questions on the portfolio site; answers come from retrieved passages.

Corpus (aim for 10–30 pages of focused writing, not length for its own sake):

- [ ] Write a career history as short, self-contained sections: one role, project or decision
  each, 100–300 words.
- [ ] Repeat the context in every section ("At Company X (2022–2024), I built…"), since a
  retrieved chunk has to make sense on its own.
- [ ] Include concrete details: numbers, tech stack, my role, tradeoffs made.
- [ ] Optionally add Q&A pairs for common recruiter questions ("Q: Why did you move from X to Y?").
- [ ] Add existing writing: project READMEs (including this repo's), design docs, papers, blog
  posts, and write-ups like the Multi-Agent RAG design answer.
- [x] Record each chunk's source (file and section) so answers can cite it
  ([src/rag/chunk.py](src/rag/chunk.py)). Links still to add, from `links.md`.
- [ ] Build a small set of test questions with known answers, to check retrieval finds the right
  sections.

Corpus files (templates in `corpus/`, git-ignored except its README; fill in the TODOs):

- [ ] `questions/*.md`: answer the likely recruiter questions (screening, experience, AI/ML,
  technical deep dives, fit) and write the redirects in `06-off-limits.md`.
- [ ] `resume.md`: the resume as markdown, since PDF text breaks columns and bullets; keep the
  PDF for downloads.
- [ ] `jobs.md`: one page per job covering scope, team, what I owned, results and why I joined
  and left. The resume gives each job only a couple of lines.
- [ ] `projects.md`: a write-up per project covering problem, approach, tradeoffs, results,
  the hardest part and next steps. Include this repo.
- [ ] `bio.md`: one-sentence summary plus a 150–250 word answer to "tell me about yourself".
- [ ] `skills.md`: each skill with years, depth and where it was used, plus what I haven't used.
- [ ] `looking-for.md`: the general version of the cover letter. A company-specific letter
  would leak one company's name into answers to another.
- [ ] `evidence.md`: education, publications, talks, writing, certifications, awards, open source.
- [ ] `links.md`: GitHub, LinkedIn, portfolio, PDF resume, contact and project links, for citations.
- [ ] Add a `last updated:` date to time-sensitive files (bio, skills, looking-for, logistics)
  and refresh them, so the bot can say "as of <date>".
- [ ] `eval.yaml`: test questions worded differently from the corpus, each with
  `expect: answer | decline | unknown`, must/must-not-include facts and the source file.
  Scored by `make eval-rag`; once the corpus is filled in, set the fallback threshold from the
  score ranges it prints.
- [ ] Put the bot's rules (third person, decline salary, "I don't know" instead of guessing,
  cite sources) in the system prompt or chat template, not in the retrieved documents.

Answers (show the sources):

- [ ] Return the retrieved passages with every generated answer, from the API to the UI.
- [ ] In the UI, show the passages next to the answer, labeled with their source, so recruiters
  can check the facts even when the generated text is weak or wrong.
- [ ] Say "I don't have that in my notes" when nothing relevant is retrieved, instead of
  generating an answer anyway. (Retrieval side done: `make ask` prints the fallback below the
  similarity threshold. Still needed in generation and the API.)
- [ ] Optional second mode: a strong open model (e.g. 3–8B, 4-bit) on the Mac mini for recruiter
  Q&A, using the same retrieval, with the from-scratch model kept as the showcase.

## Hosting: Mac mini + portfolio website

Planned request path: browser → portfolio site backend → tunnel → API on the Mac mini → model.

Needed first:

- [ ] **A model worth serving.** The current one (1.3M parameters, 450 training docs) writes nonsense.
  Needs much more data and a larger model, sized to the Mac mini's memory.
- [ ] **Retrieval** ([src/rag/](src/rag/README.md)): chunk, embed and index are done
  (`make ask`); still need to add the retrieved passages to the generation prompt.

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

Hugging Face (publishing and a backup host):

- [ ] Publish the from-scratch model to the Hugging Face Hub: safetensors weights, the tokenizer
  file and config, and a model card (YAML metadata for license and tags, then architecture,
  training data, eval numbers from `make eval`, limitations). Push with `huggingface_hub`
  (`HfApi().upload_folder`), and pin the commit in the card.
- [ ] Publish only base or fine-tuned checkpoints that pass the eval gate, never the personal
  corpus or the retrieval index built from it.
- [ ] A Hugging Face Space (Gradio, free CPU tier) as a fallback demo for when the Mac mini is
  down: same retrieval and model. A public Space's files are public, so keep the corpus in a
  private dataset repo and fetch it at startup with a token stored as a Space secret.
  Link it from the portfolio's "offline" message.
