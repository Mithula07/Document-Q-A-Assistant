"""Step 4: measure retrieval + answer quality on tests/test_set.json.
Run:  python -m src.evaluate
Metrics:
  - retrieval hit@k : did the expected source file appear in the retrieved chunks?
  - keyword recall  : fraction of expected keywords present in the answer
  - semantic sim    : cosine similarity between generated and expected answer
"""
import json
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from src.rag import RAG
from src import config

TEST_FILE = config.ROOT / "tests" / "test_set.json"


def main():
    tests = json.loads(TEST_FILE.read_text(encoding="utf-8"))
    rag = RAG()
    embedder = SentenceTransformer(config.EMBED_MODEL)
    rows = []
    for t in tests:
        out = rag.answer(t["question"])
        ans = out["answer"]
        retrieved = {s["source"] for s in out["sources"]}
        kws = t.get("keywords", [])
        kw_recall = sum(k.lower() in ans.lower() for k in kws) / len(kws) if kws else None
        sim = util.cos_sim(embedder.encode(ans), embedder.encode(t["expected_answer"])).item()
        rows.append({
            "question": t["question"],
            "retrieval_hit": t["expected_source"] in retrieved,
            "keyword_recall": kw_recall,
            "semantic_sim": round(sim, 3),
            "answer": ans,
            "expected": t["expected_answer"],
        })
        print(f'{"✓" if rows[-1]["retrieval_hit"] else "✗"} {t["question"]}')

    df = pd.DataFrame(rows)
    df.to_csv(config.ROOT / "tests" / "results.csv", index=False)
    print("\n=== SUMMARY ===")
    print(f'Retrieval hit@{config.TOP_K}: {df.retrieval_hit.mean():.0%}')
    print(f'Mean keyword recall : {df.keyword_recall.mean():.2f}')
    print(f'Mean semantic sim   : {df.semantic_sim.mean():.2f}')
    print("Details saved to tests/results.csv")


if __name__ == "__main__":
    main()
