import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEGACY = REPO / "external" / "HippoRAG-legacy"
MODEL_ALIAS = "llama3.1_8b"


def query_ner_costs(cache_file):
    out = {}
    if not cache_file.exists():
        return out
    for line in cache_file.open(encoding="utf-8"):
        r = json.loads(line)
        if r.get("task") != "ner_query" or "question_message" not in r:
            continue
        q = r["question_message"].strip()
        q = q[len("Question:"):].strip() if q.startswith("Question:") else q
        c = out.setdefault(q, {"latency_s": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "attempts": 0})
        c["latency_s"] = round(c["latency_s"] + r["latency_s"], 4)
        c["prompt_tokens"] += r["prompt_tokens"]
        c["completion_tokens"] += r["completion_tokens"]
        c["attempts"] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--datasets", nargs="+", default=["musique", "2wikimultihopqa"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--top_k", type=int, default=10, help="ranking depth saved (recall@2/@5 use the top 5)")
    ap.add_argument("--retriever", default="facebook/contriever")
    ap.add_argument("--syn_threshold", type=float, default=0.8)
    ap.add_argument("--damping", type=float, default=0.5, help="PPR damping (legacy default 0.1)")
    ap.add_argument("--llm", default="llama3.1:8b")
    args = ap.parse_args()

    os.chdir(LEGACY)
    sys.path.insert(0, str(LEGACY))
    sys.path.insert(1, str(REPO / "hippo_ext"))
    cache_file = REPO / "cache/hipporag_llm" / f"{args.llm.replace(':', '_')}.jsonl"
    os.environ.setdefault("HIPPO_LLM_CACHE", str(cache_file))
    os.environ.setdefault("HIPPO_OLLAMA_MODEL", args.llm)
    import pynvml
    import torch
    from src.hipporag import HippoRAG
    from src.langchain_util import LangChainModel

    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    out_root = REPO / "results/hipporag" / args.run_name
    config = {**vars(args), "stage": "retrieve", "doc_ensemble": False, "dpr_only": False,
              "node_specificity": True, "graph_alg": "ppr", "entry_point": "HippoRAG.rank_docs"}
    (out_root / "config_retrieve.json").write_text(json.dumps(config, indent=1), encoding="utf-8")

    for ds in args.datasets:
        name = f"{ds}_s{args.limit or 200}"
        out = out_root / ds
        passage_ids = json.load(open(out / "passage_ids.json"))
        questions = json.load(open(REPO / "data/subsets" / ds / "questions.json", encoding="utf-8"))
        if args.limit:
            questions = questions[:args.limit]

        idle = pynvml.nvmlDeviceGetMemoryInfo(gpu).used // 2**20
        t = time.perf_counter()
        # qa_model is unused by rank_docs; local client avoids needing an OpenAI key
        rag = HippoRAG(name, "ollama_openai", MODEL_ALIAS, args.retriever, doc_ensemble=False, dpr_only=False,
                       node_specificity=True, sim_threshold=args.syn_threshold, damping=args.damping, graph_alg="ppr",
                       qa_model=LangChainModel("ollama_openai", MODEL_ALIAS))
        load_s = round(time.perf_counter() - t, 3)
        n_cached_ner = sum(q["question"] in rag.named_entity_cache for q in questions)

        retrieval, latencies, peak = {}, [], 0
        for q in questions:
            t = time.perf_counter()
            ranks, scores, logs = rag.rank_docs(q["question"], top_k=args.top_k)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latencies.append(round(time.perf_counter() - t, 4))
            peak = max(peak, pynvml.nvmlDeviceGetMemoryInfo(gpu).used // 2**20)
            retrieval[q["id"]] = {"hipporag": [passage_ids[i] for i in ranks],
                                  "scores": [float(s) for s in scores],
                                  "named_entities": logs.get("named_entities"),
                                  "linked_nodes": logs.get("linked_node_scores")}
        (out / "retrieval.json").write_text(json.dumps(retrieval, indent=1, ensure_ascii=False), encoding="utf-8")
        ner_costs = query_ner_costs(cache_file)
        qner = [ner_costs.get(q["question"].strip()) for q in questions]
        costs = {"load_s": load_s, "n_questions": len(questions),
                 "questions_with_cached_query_ner": n_cached_ner,
                 "rank_docs_latency_s": latencies,
                 "query_ner_per_question": qner,
                 "query_ner_missing_cost_record": sum(c is None for c in qner), "gpu_idle_mib": idle, "gpu_peak_mib": peak,
                 "graph": {"vertices": rag.g.vcount(), "edges": rag.g.ecount()}}
        (out / "costs_retrieve.json").write_text(json.dumps(costs, indent=1), encoding="utf-8")
        print(f"{ds}: {len(questions)} questions, mean rank_docs {sum(latencies)/len(latencies):.3f} s, "
              f"graph {costs['graph']}, query NER cached for {n_cached_ner}", flush=True)
        del rag
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
