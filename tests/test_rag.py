"""Tests for chunking, and the corpus loader."""

import pytest

from rag.chunk import chunk_markdown, load_corpus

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
