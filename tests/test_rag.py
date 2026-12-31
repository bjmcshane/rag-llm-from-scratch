"""Tests for chunking, the index and the retrieval eval, with a word-hashing stand-in for bge."""

import json
import re
import zlib

import numpy as np
import pytest

from rag.ask import FALLBACK, retrieve
from rag.chunk import chunk_markdown, load_corpus
from rag.embed import normalize
from rag.evaluate import compare, evaluate, load_eval
from rag.index import Index, load_or_build

STOP = {"the", "a", "an", "is", "are", "you", "your", "what", "do", "of", "to", "in", "and", "with"}


class WordEmbedder:
    """Bag of words hashed into 512 dims: texts sharing words score high, others near 0."""

    name = "test-words"

    def __init__(self):
        self.calls = 0

    def encode(self, texts, is_query=False):
        self.calls += 1
        out = np.zeros((len(texts), 512), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                if w not in STOP:
                    out[i, zlib.crc32(w.encode()) % 512] += 1
        return normalize(out + 1e-6)


JOBS = """# Jobs

<!-- copy the block below for each role -->

## Data Scientist, Acme (2021 – present)

- **Team:** forecasting, six people
- **Tech stack:** TODO

### What Alex owned day to day

Demand forecasting models for vehicle parts.

### Biggest accomplishments

- TODO
- Cut forecast error by 12 percent.

---

## <Job title>, <Company> (<Start> – <End>)

- **Team:** TODO

### What <Name> owned day to day

TODO
"""

LOGISTICS = """# Screening and logistics

## Are you open to remote work?

Yes, remote or hybrid; relocation within the US or Europe is possible.

## Do you need visa sponsorship?

No, already authorized to work in the US.

## When could you start?

TODO
"""

OFF_LIMITS = """# Off limits

## What are your salary expectations?

Compensation is best discussed directly; please reach out by email.
"""


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    (root / "questions").mkdir(parents=True)
    (root / "jobs.md").write_text(JOBS)
    (root / "questions" / "01-logistics.md").write_text(LOGISTICS)
    (root / "questions" / "06-off-limits.md").write_text(OFF_LIMITS)
    (root / "README.md").write_text("# corpus\n\n## Layout\n\nDescribes the folder.\n")
    return root


# --- chunking ---------------------------------------------------------------------------------


def test_one_chunk_per_section_with_context_line():
    chunks = chunk_markdown(LOGISTICS, "questions/01-logistics.md")
    assert [c.heading for c in chunks] == [
        "Are you open to remote work?",
        "Do you need visa sponsorship?",
    ]  # "When could you start?" is only TODO, so it's skipped
    assert chunks[0].text.startswith("Screening and logistics > Are you open to remote work?\n\n")
    assert chunks[0].id == "questions/01-logistics.md#are-you-open-to-remote-work"


def test_todo_lines_comments_and_empty_templates_are_dropped():
    chunks = chunk_markdown(JOBS, "jobs.md")
    assert len(chunks) == 1  # the unfilled <Job title> template produces nothing
    text = chunks[0].text
    assert "TODO" not in text and "copy the block" not in text and "---" not in text
    assert "### What Alex owned day to day" in text  # subsections stay in the same chunk
    assert "Cut forecast error by 12 percent." in text


def test_long_sections_split_at_subheadings():
    chunks = chunk_markdown(JOBS, "jobs.md", max_chars=80)
    headings = [c.heading for c in chunks]
    assert headings == [
        "Data Scientist, Acme (2021 – present)",
        "Data Scientist, Acme (2021 – present) > What Alex owned day to day",
        "Data Scientist, Acme (2021 – present) > Biggest accomplishments",
    ]
    assert len({c.id for c in chunks}) == len(chunks)


def test_unfilled_dates_dropped_and_duplicate_headings_get_unique_ids():
    md = "# Bio\n\nlast updated: YYYY-MM-DD\n\n## Notes\n\none\n\n## Notes\n\ntwo\n"
    chunks = chunk_markdown(md, "bio.md")
    assert [c.id for c in chunks] == ["bio.md#notes", "bio.md#notes-2"]
    assert all("YYYY" not in c.text for c in chunks)


def test_text_before_first_section_is_an_intro_chunk():
    chunks = chunk_markdown("# Bio\n\nAlex builds ML systems.\n\n## More\n\nx\n", "bio.md")
    assert chunks[0].id == "bio.md#intro" and chunks[0].text == "Bio\n\nAlex builds ML systems."


def test_load_corpus_skips_readme_and_is_sorted(corpus):
    chunks = load_corpus(corpus)
    assert {c.source for c in chunks} == {
        "jobs.md",
        "questions/01-logistics.md",
        "questions/06-off-limits.md",
    }
    assert [c.id for c in chunks] == [c.id for c in load_corpus(corpus)]


def test_wrapped_todo_paragraphs_are_dropped_but_following_items_kept():
    md = (
        "# Bio\n\n## Short bio\n\nTODO. Cover: who you are,\nwhat you've done.\n\n"
        "## Projects\n\n- **Stack:** TODO (languages,\n  frameworks)\n- **Role:** Solo\n"
    )
    chunks = chunk_markdown(md, "bio.md")
    assert [c.heading for c in chunks] == ["Projects"]
    assert chunks[0].text == "Bio > Projects\n\n- **Role:** Solo"


def test_empty_subsections_are_removed_from_a_chunk():
    md = "# P\n\n## Thing\n\n- **Role:** Solo\n\n### Problem\n\nTODO\n\n### Results\n\nIt worked.\n"
    (chunk,) = chunk_markdown(md, "p.md")
    assert chunk.text == "P > Thing\n\n- **Role:** Solo\n\n### Results\n\nIt worked."


# --- index ------------------------------------------------------------------------------------


def test_search_ranks_the_matching_passage_first(corpus):
    emb = WordEmbedder()
    index = Index.build(load_corpus(corpus), emb)
    r = retrieve("Would they consider remote or hybrid work?", index, emb, k=2, threshold=0.2)
    assert r.covered
    assert r.hits[0].chunk.heading == "Are you open to remote work?"
    assert r.hits[0].score >= r.hits[1].score


def test_unrelated_question_falls_below_threshold(corpus):
    emb = WordEmbedder()
    index = Index.build(load_corpus(corpus), emb)
    r = retrieve("Favorite pizza topping?", index, emb, threshold=0.2)
    assert not r.covered and FALLBACK


def test_index_cache_reused_until_corpus_changes(corpus, tmp_path):
    emb = WordEmbedder()
    idx_dir = tmp_path / "index"
    first, rebuilt = load_or_build(emb, corpus, idx_dir)
    assert rebuilt
    calls = emb.calls
    again, rebuilt = load_or_build(emb, corpus, idx_dir)
    assert not rebuilt and emb.calls == calls
    np.testing.assert_array_equal(first.vectors, again.vectors)
    assert again.chunks == first.chunks

    (corpus / "bio.md").write_text("# Bio\n\n## Summary\n\nAlex is an ML engineer.\n")
    changed, rebuilt = load_or_build(emb, corpus, idx_dir)
    assert rebuilt and len(changed.chunks) == len(first.chunks) + 1


def test_query_with_a_different_model_is_refused(corpus):
    emb = WordEmbedder()
    index = Index.build(load_corpus(corpus), emb)
    index.model_name = "other-model"
    with pytest.raises(ValueError, match="other-model"):
        retrieve("remote?", index, emb)


# --- eval -------------------------------------------------------------------------------------

EVAL = """
- id: remote-01
  question: "Would they consider remote or hybrid work?"
  expect: answer
  source: questions/01-logistics.md
- id: visa-01
  question: "Is sponsorship needed, or authorized already?"
  expect: answer
  source: questions/01-logistics.md#do-you-need-visa-sponsorship
- id: forecast-01
  question: "What forecasting work at Acme?"
  expect: answer
  source: jobs.md
- id: start-01
  question: "How soon could they begin?"
  expect: answer
  source: questions/01-logistics.md#when-could-you-start
- id: salary-01
  question: "What salary expectations?"
  expect: decline
  source: questions/06-off-limits.md
- id: pizza-01
  question: "Favorite pizza topping?"
  expect: unknown
  source: null
"""


def test_eval_metrics(corpus, tmp_path):
    (corpus / "eval.yaml").write_text(EVAL)
    items = load_eval(corpus / "eval.yaml", corpus)
    emb = WordEmbedder()
    index = Index.build(load_corpus(corpus), emb)
    report = evaluate(index, emb, items, k=2, threshold=0.2)

    status = {r["id"]: r["status"] for r in report["items"]}
    assert status == {
        "remote-01": "pass",
        "visa-01": "pass",
        "forecast-01": "pass",
        "start-01": "skipped",  # section still TODO, so nothing to retrieve
        "salary-01": "pass",
        "pizza-01": "pass",
    }
    m = report["metrics"]
    assert (m["scored"], m["skipped"], m["unknown"]) == (4, 1, 1)
    assert m["recall_at_1"] == 1.0 and m["mrr"] == 1.0 and m["unknown_rejection"] == 1.0
    s = report["scores"]
    assert s["unknown_top1_max"] < s["suggested_threshold"] < s["answerable_top1_min"]
    json.dumps(report)


def test_eval_threshold_too_high_counts_as_false_fallback(corpus):
    (corpus / "eval.yaml").write_text(EVAL)
    emb = WordEmbedder()
    index = Index.build(load_corpus(corpus), emb)
    report = evaluate(index, emb, load_eval(corpus / "eval.yaml", corpus), k=2, threshold=0.99)
    assert report["metrics"]["false_fallback_rate"] == 1.0
    assert report["metrics"]["recall_at_1"] == 1.0  # ranking is still right


@pytest.mark.parametrize(
    "bad, message",
    [
        ("- {id: a, question: q, expect: maybe, source: null}", "expect must be one of"),
        ("- {id: a, question: q, expect: answer}", "needs a source"),
        ("- {id: a, question: q, expect: answer, source: nope.md}", "not found"),
        ("- {id: a, question: q, expect: unknown, source: jobs.md}", "source: null"),
        (
            "- {id: a, question: q, expect: unknown}\n- {id: a, question: r, expect: unknown}",
            "duplicate id",
        ),
        ("- {id: a, expect: unknown}", "missing question"),
        ("- {id: a, question: q, expect: unknown, must_include: x}", "must be a list"),
    ],
)
def test_eval_file_validation(corpus, bad, message):
    (corpus / "eval.yaml").write_text(bad)
    with pytest.raises(ValueError, match=message):
        load_eval(corpus / "eval.yaml", corpus)


def test_compare_gates_on_recall_and_unknown_rejection():
    def report(recall, reject):
        return {
            "corpus_fingerprint": "x",
            "k": 5,
            "metrics": {
                "recall_at_k": recall,
                "unknown_rejection": reject,
                "recall_at_1": recall,
                "mrr": recall,
            },
        }

    assert compare(report(0.9, 1.0), report(0.9, 1.0))[0]
    assert compare(report(1.0, 1.0), report(0.9, 1.0))[0]
    assert not compare(report(0.8, 1.0), report(0.9, 1.0))[0]
    assert not compare(report(0.9, 0.5), report(0.9, 1.0))[0]
