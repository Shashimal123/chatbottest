import csv
import json
from app import core

queries = json.loads(
    (core.ROOT / "eval/queries.json").read_text(encoding="utf-8-sig")
)
relevance = json.loads(
    (core.ROOT / "eval/relevance.json").read_text(encoding="utf-8-sig")
)

relevance_map = {item["query"]: set(item["relevant"]) for item in relevance}
rows = []

for q, expected, doc in queries:
    for onto in (False, True):
        r = core.answer(q, onto)
        sources = [h["source"] for h in r["sources"]]
        unique_sources = list(dict.fromkeys(sources))
        relevant = relevance_map.get(q, set())

        if expected == "grounded" and relevant:
            relevant_found = len(set(unique_sources) & relevant)
            precision = relevant_found / core.TOP_K
            recall = relevant_found / len(relevant)
            f1 = (2 * precision * recall / (precision + recall)
                  if precision + recall else 0)
        else:
            precision = ""
            recall = ""
            f1 = ""

        rows.append({
            "query": q,
            "ontology": onto,
            "expected": expected,
            "actual": r["type"],
            "behaviour_ok": r["type"] == expected,
            "precision_at_k": round(precision, 3) if precision != "" else "",
            "recall_at_k": round(recall, 3) if recall != "" else "",
            "f1_at_k": round(f1, 3) if f1 != "" else "",
            "hit": doc in sources if doc else "",
            "relevant_documents": ";".join(sorted(relevant)),
            "sources": ";".join(sources),
            "answer": r["answer"],
            "correct_0to2": "",
            "faithful_0to2": "",
            "relevant_0to2": ""
        })

output = core.ROOT / "eval/results.csv"
with output.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

for onto in (False, True):
    subset = [r for r in rows if r["ontology"] == onto]
    grounded = [r for r in subset if r["expected"] == "grounded"]

    p = [r["precision_at_k"] for r in grounded]
    rec = [r["recall_at_k"] for r in grounded]
    f1 = [r["f1_at_k"] for r in grounded]

    print(f"ontology={onto}:")
    print(f"  behaviour: {sum(r['behaviour_ok'] for r in subset)}/{len(subset)}")
    print(f"  mean P@{core.TOP_K}: {sum(p)/len(p):.3f}")
    print(f"  mean R@{core.TOP_K}: {sum(rec)/len(rec):.3f}")
    print(f"  mean F1@{core.TOP_K}: {sum(f1)/len(f1):.3f}")

print(f"\nDetailed results saved to: {output}")
