"""Retrieval evaluation: does the right document come back for each question?

    python -m eval.run_eval            # offline hashing embedder
    EMBEDDER=openai OPENAI_API_KEY=... python -m eval.run_eval

Reports hit rate@k (the right document is in the top k) and MRR (mean reciprocal rank of
the first chunk from the right document) for keyword-only, vector-only and hybrid search.
"""

import json
from pathlib import Path

from app.chunking import chunk_text
from app.config import get_settings
from app.main import build_services
from app.retrieval import Retriever
from app.store import InMemoryStore

ROOT = Path(__file__).resolve().parents[1]


def evaluate(k: int = 3) -> dict[str, dict[str, float]]:
    settings = get_settings()
    svc = build_services(settings.model_copy(update={"database_url": ""}))
    store = InMemoryStore()
    retriever = Retriever(store, svc["embedder"])
    for path in sorted((ROOT / "sample_docs").glob("*.md")):
        texts = [c.text for c in chunk_text(path.read_text(), settings.chunk_size, settings.chunk_overlap)]
        store.add(path.name, path.name, texts, svc["embedder"].embed(texts))

    questions = [json.loads(line) for line in (ROOT / "eval" / "questions.jsonl").read_text().splitlines() if line]
    results = {}
    for mode in ("keyword", "vector", "hybrid"):
        hits_at_k, rr = 0, 0.0
        for q in questions:
            ranked = [h.document_id for h in retriever.search(q["question"], 10, mode)]
            if q["source"] in ranked[:k]:
                hits_at_k += 1
            if q["source"] in ranked:
                rr += 1 / (ranked.index(q["source"]) + 1)
        results[mode] = {f"hit@{k}": hits_at_k / len(questions), "mrr": rr / len(questions)}
    return results


if __name__ == "__main__":
    settings = get_settings()
    n = len((ROOT / "eval" / "questions.jsonl").read_text().splitlines())
    print(f"embedder={settings.embedder}  questions={n}")
    print(f"{'mode':<8} {'hit@3':>6} {'MRR':>6}")
    for mode, m in evaluate().items():
        print(f"{mode:<8} {m['hit@3']:>6.2f} {m['mrr']:>6.2f}")
