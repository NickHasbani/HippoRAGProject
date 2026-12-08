import json
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEGACY_OUT = REPO / "external/HippoRAG-legacy/output"
DATASETS = ["musique", "2wikimultihopqa"]
K = 5


def clean(phrase):
    # legacy processing_phrases
    return re.sub('[^A-Za-z0-9 ]', ' ', str(phrase).lower()).strip()


def padded(text):
    return " " + " ".join(clean(text).split()) + " "


def passage_nodes(ds):
    ids = json.load(open(REPO / "results/hipporag/full" / ds / "passage_ids.json"))
    openie = json.load(open(LEGACY_OUT / f"openie_{ds}_s200_results_ner_llama3.1_8b_{len(ids)}.json"))["docs"]
    assert len(openie) == len(ids)
    nodes = {}
    for pid, doc in zip(ids, openie):
        triples = [[str(s) for s in t] for t in doc["extracted_triples"]]
        nodes[pid] = {clean(t[i]) for t in triples if len(t) == 3 for i in (0, 2)}
    return nodes


def label(gold_pid, nodes, text, named_entities, linked_nodes):
    if not nodes:
        return "no_nodes"
    if {n[1] for n in linked_nodes} & nodes:
        return "seed_in_passage"
    ents = [" ".join(clean(e).split()) for e in named_entities if clean(e)]
    if any(f" {e} " in padded(text) for e in ents):
        return "query_entity_in_text_not_node"
    if ents:
        return "second_hop"
    return "no_query_entities"


def analyze(ds):
    questions = json.load(open(REPO / "data/subsets" / ds / "questions.json", encoding="utf-8"))
    corpus = {p["id"]: p for p in json.load(open(REPO / "data/subsets" / ds / "corpus.json", encoding="utf-8"))}
    base_ret = json.load(open(REPO / "results/baseline/full" / ds / "retrieval.json", encoding="utf-8"))
    hip_ret = json.load(open(REPO / "results/hipporag/full" / ds / "retrieval.json", encoding="utf-8"))
    base_ans = {a["id"]: a for a in json.load(open(REPO / "results/baseline/full" / ds / "answers.json", encoding="utf-8"))}
    hip_ans = {a["id"]: a for a in json.load(open(REPO / "results/hipporag/full" / ds / "answers.json", encoding="utf-8"))}
    nodes = passage_nodes(ds)

    by_type = defaultdict(lambda: {"n": 0, "em_baseline": 0.0, "em_hipporag": 0.0, "r5_baseline": 0.0, "r5_hipporag": 0.0})
    labels_all, labels_base_found, missed = Counter(), Counter(), []
    n_gold = n_hip_missed = n_base_found_hip_missed = n_hip_found_base_missed = 0
    for q in questions:
        gold = q["gold_passage_ids"]
        base_top, hip_top = set(base_ret[q["id"]]["rerank"][:K]), set(hip_ret[q["id"]]["hipporag"][:K])
        t = by_type[q["type"]]
        t["n"] += 1
        t["em_baseline"] += base_ans[q["id"]]["em"]
        t["em_hipporag"] += hip_ans[q["id"]]["em"]
        t["r5_baseline"] += sum(g in base_top for g in gold) / len(gold)
        t["r5_hipporag"] += sum(g in hip_top for g in gold) / len(gold)
        h = hip_ret[q["id"]]
        for g in gold:
            n_gold += 1
            n_hip_found_base_missed += (g in hip_top and g not in base_top)
            if g in hip_top:
                continue
            n_hip_missed += 1
            text = corpus[g].get("title", "") + " " + corpus[g]["text"]
            lab = label(g, nodes[g], text, h["named_entities"] or [], h["linked_nodes"] or [])
            labels_all[lab] += 1
            base_found = g in base_top
            if base_found:
                n_base_found_hip_missed += 1
                labels_base_found[lab] += 1
            missed.append({"question_id": q["id"], "question": q["question"], "type": q["type"], "gold_passage": g,
                           "label": lab, "baseline_found_it": base_found, "n_passage_nodes": len(nodes[g]),
                           "query_entities": h["named_entities"], "linked_nodes": [n[1] for n in h["linked_nodes"] or []]})
    types = {k: {"n": v["n"], **{m: round(v[m] / v["n"], 4) for m in v if m != "n"}} for k, v in sorted(by_type.items())}
    summary = {
        "by_question_type": types,
        "gold_passages": n_gold,
        "gold_missed_by_hipporag_top5": n_hip_missed,
        "gold_found_by_baseline_but_missed_by_hipporag": n_base_found_hip_missed,
        "gold_found_by_hipporag_but_missed_by_baseline": n_hip_found_base_missed,
        "labels_all_hipporag_misses": dict(labels_all.most_common()),
        "labels_baseline_found_hipporag_missed": dict(labels_base_found.most_common()),
        "passages_in_corpus_with_no_nodes": sum(not v for v in nodes.values()),
        "questions_with_no_query_entities": sum(not hip_ret[q["id"]]["named_entities"] for q in questions),
    }
    return summary, missed


def main():
    out_dir = REPO / "results/analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, missed = {}, {}
    for ds in DATASETS:
        summary[ds], missed[ds] = analyze(ds)
    summary["label_definitions"] = {
        "no_nodes": "OpenIE gave the passage no valid 3-item triple, so it is not in the graph",
        "seed_in_passage": "a node linked from the question is in the passage, but PPR ranked it below top 5",
        "query_entity_in_text_not_node": "a question entity is in the passage text but OpenIE did not make it a node of the passage",
        "second_hop": "no question entity in the passage; reachable only through graph edges",
        "no_query_entities": "query NER returned no entities",
    }
    (out_dir / "miss_analysis.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out_dir / "missed_gold_passages.json").write_text(json.dumps(missed, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
