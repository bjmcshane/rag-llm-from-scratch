"""Ask a question; print the passages retrieved from the corpus, with their sources.

    uv run --directory src python -m rag.ask "Are you open to remote work?"
    uv run --directory src python -m rag.ask "What have you built with RAG?" -k 3

Retrieval only, for now: the from-scratch model can't yet write an answer from the passages (see
roadmap steps 2 and 4 in TODO.md). If the best passage scores below --threshold, the question is
treated as not covered by the corpus and the fallback is printed instead.
"""

import argparse
import textwrap
from dataclasses import dataclass

from rag.embed import DEFAULT_MODEL, Embedder, HFEmbedder
from rag.index import Hit, Index, load_or_build

# Cosine similarity below which the corpus is assumed not to cover the question. A placeholder
# until there's real data: `make eval-rag` prints the scores of answerable vs not-covered test
# questions, so set it between the two.
DEFAULT_THRESHOLD = 0.6
FALLBACK = "I don't have that in my notes."


@dataclass
class Retrieval:
    question: str
    hits: list[Hit]
    covered: bool  # False: best score below threshold, so answer with FALLBACK


def retrieve(
    question: str,
    index: Index,
    embedder: Embedder,
    k: int = 5,
    threshold: float = DEFAULT_THRESHOLD,
) -> Retrieval:
    if index.model_name != embedder.name:
        raise ValueError(f"index built with {index.model_name}, query embedder is {embedder.name}")
    hits = index.search(embedder.encode([question], is_query=True)[0], k)
    covered = bool(hits) and hits[0].score >= threshold
    return Retrieval(question, hits, covered)


def print_retrieval(r: Retrieval, width: int = 100) -> None:
    print(f"\nQ: {r.question}\n")
    if not r.covered:
        best = f" (best score {r.hits[0].score:.3f})" if r.hits else ""
        print(f"{FALLBACK}{best}\n")
    for rank, hit in enumerate(r.hits, 1):
        c = hit.chunk
        print(f"[{rank}] {hit.score:.3f}  {c.source} > {c.heading or c.title}")
        body = c.text.split("\n\n", 1)[-1]
        for para in body.splitlines():
            print(textwrap.fill(para, width, initial_indent="    ", subsequent_indent="    "))
        print()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("question")
    p.add_argument("-k", type=int, default=3, help="passages to show")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--device", default="auto")
    p.add_argument("--rebuild", action="store_true", help="re-embed the corpus even if unchanged")
    args = p.parse_args()

    embedder = HFEmbedder(args.model, device=args.device)
    index, rebuilt = load_or_build(embedder, rebuild=args.rebuild)
    if rebuilt:
        print(f"Indexed {len(index.chunks)} passages with {embedder.name}.")
    print_retrieval(retrieve(args.question, index, embedder, args.k, args.threshold))


if __name__ == "__main__":
    main()
