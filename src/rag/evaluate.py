"""Retrieval eval: for each test question in corpus/eval.yaml, does the right passage come back?

    uv run --directory src python -m rag.evaluate
    uv run --directory src python -m rag.evaluate --baseline ../data/rag/eval_retrieval_old.json

Per question, by `expect`:
- answer / decline: the passage from `source` should be retrieved, ideally first. `source` is a
  file ("questions/01-screening-logistics.md") or one section ("bio.md#short-bio-150-250-words").
  Its best score should also clear the threshold, or the bot would wrongly say "I don't know".
- unknown: the corpus doesn't cover it, so the best score should fall below the threshold.

Questions whose source has no passages yet (the section is still TODO) are skipped and listed,
since that's a gap in the corpus, not a retrieval failure.

Metrics: recall@1 and recall@k (right source first / in the top k), MRR (mean of 1/rank),
false-fallback rate (answerable but below threshold) and unknown rejection (unknown and below
threshold). It also prints the score ranges of the two groups and a suggested threshold.

`must_include` / `must_not_include` are for checking generated answers, once there are any; they
are validated here but not scored.

With --baseline, exits 1 if recall@k or unknown rejection is worse than the baseline report's.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import yaml

from rag.ask import DEFAULT_THRESHOLD, retrieve
from rag.chunk import CORPUS_DIR
from rag.embed import DEFAULT_MODEL, Embedder, HFEmbedder
from rag.index import INDEX_DIR, Index, load_or_build
from utils.evaluate import git_commit

EXPECT = {"answer", "decline", "unknown"}
EVAL_FILE = CORPUS_DIR / "eval.yaml"


def load_eval(path: Path = EVAL_FILE, corpus_dir: Path = CORPUS_DIR) -> list[dict]:
    """Read and validate the test questions; raise ValueError listing every problem found."""
    items = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or []
    if not isinstance(items, list):
        raise ValueError(f"{path}: expected a list of questions")
    errors, seen = [], set()
    for n, item in enumerate(items, 1):
        where = f"item {n} ({item.get('id', '?') if isinstance(item, dict) else '?'})"
        if not isinstance(item, dict):
            errors.append(f"{where}: not a mapping")
            continue
        for key in ("id", "question", "expect"):
            if not item.get(key):
                errors.append(f"{where}: missing {key}")
        if item.get("id") in seen:
            errors.append(f"{where}: duplicate id")
        seen.add(item.get("id"))
        expect, source = item.get("expect"), item.get("source")
        if expect and expect not in EXPECT:
            errors.append(f"{where}: expect must be one of {sorted(EXPECT)}, got {expect!r}")
        if expect == "unknown" and source:
            errors.append(f"{where}: an unknown question has no source; use source: null")
        if expect in ("answer", "decline"):
            if not source:
                errors.append(f"{where}: needs a source file")
            elif not (Path(corpus_dir) / source.split("#")[0]).is_file():
                errors.append(f"{where}: source {source.split('#')[0]} not found in {corpus_dir}")
        for key in ("must_include", "must_not_include"):
            if not isinstance(item.get(key) or [], list):
                errors.append(f"{where}: {key} must be a list")
    if errors:
        raise ValueError(f"{path}:\n  " + "\n  ".join(errors))
    return items


def _matches(chunk, source: str) -> bool:
    return chunk.id == source if "#" in source else chunk.source == source


def score_item(item: dict, index: Index, embedder: Embedder, k: int, threshold: float) -> dict:
    r = retrieve(item["question"], index, embedder, k=len(index.chunks), threshold=threshold)
    top = r.hits[0] if r.hits else None
    row = {
        "id": item["id"],
        "expect": item["expect"],
        "source": item.get("source"),
        "top_score": round(top.score, 4) if top else None,
        "top_chunk": top.chunk.id if top else None,
        "covered": r.covered,
    }
    if item["expect"] == "unknown":
        row["status"] = "pass" if not r.covered else "fail"
        return row
    source = item["source"]
    if not any(_matches(c, source) for c in index.chunks):
        row["status"] = "skipped"  # nothing indexed from that source yet
        return row
    rank = next(i for i, h in enumerate(r.hits, 1) if _matches(h.chunk, source))
    row["rank"] = rank
    row["status"] = "pass" if rank <= k and r.covered else "fail"
    return row


def evaluate(
    index: Index,
    embedder: Embedder,
    items: list[dict],
    k: int = 5,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    rows = [score_item(item, index, embedder, k, threshold) for item in items]
    ranked = [r for r in rows if "rank" in r]
    unknown = [r for r in rows if r["expect"] == "unknown"]

    def frac(xs: list[bool]) -> float | None:
        return round(sum(xs) / len(xs), 4) if xs else None

    found = [r["top_score"] for r in ranked if r["rank"] == 1]
    unknown_scores = [r["top_score"] for r in unknown if r["top_score"] is not None]
    suggested = None
    if found and unknown_scores and min(found) > max(unknown_scores):
        suggested = round((min(found) + max(unknown_scores)) / 2, 4)

    return {
        "model": index.model_name,
        "corpus_fingerprint": index.fingerprint,
        "passages": len(index.chunks),
        "git_commit": git_commit(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "k": k,
        "threshold": threshold,
        "metrics": {
            "questions": len(rows),
            "scored": len(ranked),
            "skipped": sum(r["status"] == "skipped" for r in rows),
            "unknown": len(unknown),
            "recall_at_1": frac([r["rank"] == 1 for r in ranked]),
            "recall_at_k": frac([r["rank"] <= k for r in ranked]),
            "mrr": round(statistics.fmean(1 / r["rank"] for r in ranked), 4) if ranked else None,
            "false_fallback_rate": frac([not r["covered"] for r in ranked]),
            "unknown_rejection": frac([not r["covered"] for r in unknown]),
        },
        "scores": {
            "answerable_top1_min": min(found) if found else None,
            "answerable_top1_median": round(statistics.median(found), 4) if found else None,
            "unknown_top1_max": max(unknown_scores) if unknown_scores else None,
            "suggested_threshold": suggested,
        },
        "items": rows,
    }


def compare(report: dict, baseline: dict) -> tuple[bool, list[str]]:
    lines, passed = [], True
    if report["corpus_fingerprint"] != baseline.get("corpus_fingerprint"):
        lines.append("note: corpus or model changed since the baseline")
    if report["k"] != baseline.get("k"):
        lines.append(f"note: k differs ({baseline.get('k')} -> {report['k']})")
    for key in ("recall_at_k", "unknown_rejection", "recall_at_1", "mrr"):
        new, old = report["metrics"][key], baseline.get("metrics", {}).get(key)
        if new is None or old is None:
            continue
        worse = new < old
        gate = key in ("recall_at_k", "unknown_rejection")
        if worse and gate:
            passed = False
        lines.append(f"{key}: {old} -> {new}" + ("  WORSE" if worse else ""))
    lines.append("PASS" if passed else "FAIL")
    return passed, lines


def print_report(report: dict) -> None:
    m, s = report["metrics"], report["scores"]
    print(
        f"\n{report['passages']} passages, {report['model']}, k={report['k']}, "
        f"threshold={report['threshold']}"
    )
    print(
        f"questions {m['questions']}: {m['scored']} scored, {m['skipped']} skipped, "
        f"{m['unknown']} unknown"
    )
    for key in ("recall_at_1", "recall_at_k", "mrr", "false_fallback_rate", "unknown_rejection"):
        print(f"  {key:20s} {m[key]}")
    print(
        f"  answerable top-1 scores: min {s['answerable_top1_min']}, "
        f"median {s['answerable_top1_median']}; unknown max {s['unknown_top1_max']}"
    )
    if s["suggested_threshold"] is not None:
        print(f"  suggested threshold: {s['suggested_threshold']}")
    print()
    for r in report["items"]:
        rank = f"rank {r['rank']}" if "rank" in r else ""
        print(
            f"  {r['status']:7s} {r['id']:24s} {r['expect']:8s} {rank:8s} "
            f"top {r['top_score']}  {r['top_chunk']}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--eval", type=Path, default=EVAL_FILE)
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=INDEX_DIR / "eval_retrieval.json")
    p.add_argument("--baseline", type=Path)
    args = p.parse_args()

    items = load_eval(args.eval)
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None  # before --out
    embedder = HFEmbedder(args.model, device=args.device)
    index, _ = load_or_build(embedder)
    report = evaluate(index, embedder, items, k=args.k, threshold=args.threshold)
    print_report(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {args.out}")
    if baseline is not None:
        passed, lines = compare(report, baseline)
        print("\n".join(lines))
        if not passed:
            sys.exit(1)


if __name__ == "__main__":
    main()
