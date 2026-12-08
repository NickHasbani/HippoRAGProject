import csv
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEGACY_OUT = REPO / "external/HippoRAG-legacy/output"
SEED = 42
N_TRIPLES_PER_DATASET = 10
N_MISSED_PASSAGES = 10


def load(ds):
    ids = json.load(open(REPO / "results/hipporag/full" / ds / "passage_ids.json"))
    docs = json.load(open(LEGACY_OUT / f"openie_{ds}_s200_results_ner_llama3.1_8b_{len(ids)}.json"))["docs"]
    corpus = {p["id"]: p for p in json.load(open(REPO / "data/subsets" / ds / "corpus.json", encoding="utf-8"))}
    return dict(zip(ids, docs)), corpus


def main():
    rng = random.Random(SEED)
    out_dir = REPO / "results/analysis"

    rows = []
    for ds in ["musique", "2wikimultihopqa"]:
        docs, corpus = load(ds)
        pool = [(pid, t) for pid in sorted(docs) for t in docs[pid]["extracted_triples"]]
        for pid, t in rng.sample(pool, N_TRIPLES_PER_DATASET):
            p = corpus[pid]
            rows.append({"item": f"A{len(rows) + 1:02d}", "dataset": ds, "passage_id": pid,
                         "passage": f"{p['title']}: {p['text']}", "triple": json.dumps(t, ensure_ascii=False),
                         "n_items": len(t), "verdict": "", "note": ""})
    with open(out_dir / "handcheck_triples.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    missed = json.load(open(out_dir / "missed_gold_passages.json", encoding="utf-8"))["musique"]
    pool = [m for m in missed if m["baseline_found_it"]]
    docs, corpus = load("musique")
    rows = []
    for m in rng.sample(pool, N_MISSED_PASSAGES):
        p = corpus[m["gold_passage"]]
        rows.append({"item": f"B{len(rows) + 1:02d}", "question_id": m["question_id"], "question": m["question"],
                     "auto_label": m["label"], "query_entities": json.dumps(m["query_entities"], ensure_ascii=False),
                     "linked_nodes": json.dumps(m["linked_nodes"], ensure_ascii=False),
                     "passage_id": m["gold_passage"], "passage": f"{p['title']}: {p['text']}",
                     "triples": json.dumps(docs[m["gold_passage"]]["extracted_triples"], ensure_ascii=False),
                     "verdict": "", "note": ""})
    with open(out_dir / "handcheck_missed_passages.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {2 * N_TRIPLES_PER_DATASET} triples and {len(rows)} missed passages")


if __name__ == "__main__":
    main()
