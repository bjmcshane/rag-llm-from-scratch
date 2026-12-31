"""Split the corpus's markdown files into passages for retrieval.

Each `## ` section is one chunk, including its `### ` subsections. A section longer than
`max_chars` is split at its `### ` headings instead. Every chunk's text starts with its file title
and section heading ("Jobs > Data Scientist, Ford"), so a passage still says what it is about
when retrieved on its own.

Unfinished template text is dropped: HTML comments, and any line containing TODO along with the
lines it wraps onto (up to the next blank line, heading or list item). A section with nothing left
after that is skipped, so empty templates never end up in the index.
"""

import re
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = ROOT / "corpus"
SKIP_FILES = {"README.md"}  # describes the corpus; not about the candidate

COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
PLACEHOLDER_DATE = re.compile(r"YYYY-MM-DD")
LIST_ITEM = re.compile(r"^\s*([-*+]|\d+\.)\s")


@dataclass(frozen=True)
class Chunk:
    id: str  # "<source>#<section-slug>", unique within the corpus
    source: str  # path relative to the corpus folder, e.g. "questions/03-ai-ml.md"
    title: str  # the file's "# " title
    heading: str  # "Section" or "Section > Subsection"
    text: str  # what gets embedded and shown: "Title > Heading" line, then the body

    def to_dict(self) -> dict:
        return asdict(self)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def clean_lines(text: str) -> list[str]:
    """Remove comments, TODO lines and unfilled dates; collapse runs of blank lines."""
    out: list[str] = []
    in_todo = False  # inside a TODO paragraph that wraps onto more lines
    for line in COMMENT.sub("", text).splitlines():
        line = line.rstrip()
        if "TODO" in line or PLACEHOLDER_DATE.search(line):
            in_todo = True
            continue
        starts_new = not line or HEADING.match(line) or LIST_ITEM.match(line)
        if in_todo and not starts_new:
            continue  # wrapped continuation of the TODO line above
        in_todo = False
        if not line and (not out or not out[-1]):
            continue
        out.append(line)
    while out and not out[-1]:
        out.pop()
    return out


def has_content(lines: list[str]) -> bool:
    """True if anything is left besides headings, rules and blank lines."""
    return any(ln.strip() and not HEADING.match(ln) and ln.strip() != "---" for ln in lines)


def _sections(lines: list[str], level: int) -> list[tuple[str, list[str]]]:
    """Split lines at headings of exactly `level`; text before the first one gets heading ''."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in lines:
        m = HEADING.match(line)
        if m and len(m.group(1)) == level:
            sections.append((m.group(2), []))
        else:
            sections[-1][1].append(line)
    return [(h, body) for h, body in sections if h or has_content(body)]


def _body(lines: list[str]) -> str:
    """Join a section's lines, without rules and without headings that have nothing under them."""
    kept = [ln for ln in lines if ln.strip() != "---"]
    out: list[str] = []
    for i, line in enumerate(kept):
        if HEADING.match(line):
            nxt = next((ln for ln in kept[i + 1 :] if ln.strip()), None)
            if nxt is None or HEADING.match(nxt):
                continue  # empty subsection
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def chunk_markdown(text: str, source: str, max_chars: int = 2000) -> list[Chunk]:
    lines = clean_lines(text)
    title = Path(source).stem
    for i, line in enumerate(lines):
        m = HEADING.match(line)
        if m and len(m.group(1)) == 1:
            title = m.group(2)
            lines = lines[:i] + lines[i + 1 :]
            break

    pieces: list[tuple[str, list[str]]] = []
    for heading, body in _sections(lines, level=2):
        if len(_body(body)) <= max_chars:
            pieces.append((heading, body))
            continue
        for sub, sub_body in _sections(body, level=3):  # too long: one chunk per "### "
            pieces.append((f"{heading} > {sub}" if sub else heading, sub_body))

    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for heading, body in pieces:
        if not has_content(body):
            continue
        slug = slugify(heading) if heading else "intro"
        seen[slug] = seen.get(slug, 0) + 1
        if seen[slug] > 1:
            slug = f"{slug}-{seen[slug]}"
        label = f"{title} > {heading}" if heading else title
        chunks.append(
            Chunk(
                id=f"{source}#{slug}",
                source=source,
                title=title,
                heading=heading,
                text=f"{label}\n\n{_body(body)}",
            )
        )
    return chunks


def load_corpus(corpus_dir: Path = CORPUS_DIR, max_chars: int = 2000) -> list[Chunk]:
    """Chunk every .md file under corpus_dir, in a stable (sorted) order."""
    corpus_dir = Path(corpus_dir)
    chunks: list[Chunk] = []
    for path in sorted(corpus_dir.rglob("*.md")):
        if path.name in SKIP_FILES:
            continue
        source = path.relative_to(corpus_dir).as_posix()
        chunks.extend(chunk_markdown(path.read_text(encoding="utf-8"), source, max_chars))
    return chunks
