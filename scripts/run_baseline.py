import argparse
import json
import platform
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import transformers

from src.costs import GpuMemorySampler, dir_size_bytes, latency_summary
from src.data import DATASETS, load_subset, passage_string
from src.metrics import answer_scores, recall_at_k
from src.reader import Reader, build_messages, load_demos, load_ollama_model, parse_answer, unload_ollama_model
from src.retrieval import BM25, Contriever, Reranker, free_gpu, rrf, timed


def ollama_digest(model, host):
    tags = json.load(urllib.request.urlopen(f"{host}/api/tags"))
    for m in tags["models"]:
        if m["name"] == model:
            return m["digest"]
    return None


def mean(xs):
    return round(float(np.mean(xs)), 4) if len(xs) else None


def run_dataset(ds, args, out_root, sampler):
    questions, corpus = load_subset(ds)
    if args.limit:
        questions = questions[:args.limit]  # corpus stays full
    texts = [passage_string(p) for p in corpus]
    ids = [p["id"] for p in corpus]
    text_by_id = dict(zip(ids, texts))
    out = out_root / ds
    out.mkdir(parents=True, exist_ok=True)
    index_dir = Path("indexes") / "baseline" / ds
    index_dir.mkdir(parents=True, exist_ok=True)
    costs = {"n_questions": len(questions), "n_passages": len(corpus), "indexing": {}, "query": {}}
    lat = {"bm25": [], "dense": [], "rrf": [], "rerank": [], "reader": []}
    ranks = {q["id"]: {} for q in questions}
    print(f"\n=== {ds}: {len(questions)} questions, {len(corpus)} passages ===", flush=True)

    unload_ollama_model(args.llm, args.ollama_host)

    # BM25
    rec = {}
    with sampler.measure(rec):
        bm25 = BM25()
        bm25.index(texts)
    bm25.save(str(index_dir / "bm25"))
    rec["disk_bytes"] = dir_size_bytes(index_dir / "bm25")
    costs["indexing"]["bm25"] = rec
    for q in questions:
        (pos, _), dt = timed(bm25.search, q["question"], args.fusion_depth)
        ranks[q["id"]]["bm25"] = [ids[i] for i in pos]
        lat["bm25"].append(dt)
    print(f"bm25 done: index {rec['wall_s']} s", flush=True)

    # Contriever (model load timed separately)
    (dense, load_s) = timed(Contriever, args.dense_model)
    torch.cuda.reset_peak_memory_stats()
    rec = {"model_load_s": round(load_s, 3)}
    with sampler.measure(rec):
        dense.index(texts)
    np.save(index_dir / "contriever_vectors.npy", dense.passage_vectors)
    rec["disk_bytes"] = (index_dir / "contriever_vectors.npy").stat().st_size
    rec["torch_peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    costs["indexing"]["contriever"] = rec
    for q in questions:
        (pos, _), dt = timed(dense.search, q["question"], args.fusion_depth)
        ranks[q["id"]]["dense"] = [ids[i] for i in pos]
        lat["dense"].append(dt)
    dense_revision = getattr(dense.model.config, "_commit_hash", None)
    dense.unload()
    print(f"contriever done: index {rec['wall_s']} s, peak GPU +{rec['gpu_peak_minus_idle_mib']} MiB", flush=True)

    # RRF
    for q in questions:
        r = ranks[q["id"]]
        fused, dt = timed(rrf, [r["bm25"], r["dense"]], args.rrf_k)
        r["rrf"] = fused
        lat["rrf"].append(dt)

    # rerank
    (reranker, load_s) = timed(Reranker, args.reranker, fp16=args.reranker_fp16)
    torch.cuda.reset_peak_memory_stats()
    rec = {"model_load_s": round(load_s, 3)}
    with sampler.measure(rec):
        for q in questions:
            r = ranks[q["id"]]
            (reranked, _), dt = timed(reranker.rerank, q["question"], r["rrf"][:args.rerank_depth], text_by_id)
            r["rerank"] = reranked
            lat["rerank"].append(dt)
    rec["torch_peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    costs["query"]["rerank_stage_gpu"] = rec
    reranker.unload()
    print(f"rerank done: {rec['wall_s']} s total", flush=True)

    # reader
    demos = load_demos(Path("configs/prompts") / ds / "gold_with_3_distractors_context_cot_qa_codex.txt")[:args.num_demo]
    reader = Reader(args.llm, f"{args.ollama_host}/v1", Path("cache/reader") / f"{args.llm.replace(':', '_')}.jsonl",
                    max_tokens=args.max_tokens, seed=args.seed, context_window=args.context_window,
                    unload_every=args.unload_every, ollama_host=args.ollama_host)
    answers = []
    rec = {"model_load_s": load_ollama_model(args.llm, args.ollama_host)}
    with sampler.measure(rec):
        for i, q in enumerate(questions, 1):
            top = ranks[q["id"]]["rerank"][:args.top_k]
            res = reader.answer(build_messages(q["question"], [text_by_id[p] for p in top], demos))
            pred, parsed = parse_answer(res["response"])
            em, f1 = answer_scores(ds, pred, q["answers"])
            lat["reader"].append(res["latency_s"])
            answers.append({"id": q["id"], "question": q["question"], "gold": q["answers"],
                            "prediction": pred, "em": em, "f1": round(f1, 4), "parsed_ok": parsed,
                            "top_k_ids": top, "response": res["response"],
                            "finish_reason": res["finish_reason"], "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": res["completion_tokens"], "latency_s": res["latency_s"],
                            "possibly_truncated": res["possibly_truncated"], "from_cache": res["from_cache"]})
            if i % 10 == 0 or i == len(questions):
                print(f"reader {i}/{len(questions)}  EM so far {mean([a['em'] for a in answers])}", flush=True)
    # reloads are in wall_s but not in per-query latency
    rec["mid_run_reloads"] = {"count": len(reader.reloads), "total_s": round(sum(reader.reloads), 3),
                              "each_s": reader.reloads}
    costs["query"]["reader_stage_gpu"] = rec
    unload_ollama_model(args.llm, args.ollama_host)

    # scoring
    metrics = {"n_questions": len(questions)}
    for step in ("bm25", "dense", "rrf", "rerank"):
        for k in (2, 5):
            metrics[f"recall@{k}_{step}"] = mean(
                [recall_at_k(ranks[q["id"]][step], q["gold_passage_ids"], k) for q in questions])
    metrics["em"] = mean([a["em"] for a in answers])
    metrics["f1"] = mean([a["f1"] for a in answers])
    metrics["n_answer_parse_failures"] = sum(not a["parsed_ok"] for a in answers)
    metrics["n_hit_max_tokens"] = sum(a["finish_reason"] == "length" for a in answers)
    metrics["n_possibly_truncated_prompts"] = sum(a["possibly_truncated"] for a in answers)
    metrics["n_answers_from_cache"] = sum(a["from_cache"] for a in answers)

    retrieval_lat = [sum(x) for x in zip(lat["bm25"], lat["dense"], lat["rrf"], lat["rerank"])]
    costs["query"]["latency_retrieval"] = latency_summary(retrieval_lat)
    costs["query"]["latency_reader"] = latency_summary(lat["reader"])
    costs["query"]["latency_total"] = latency_summary([a + b for a, b in zip(retrieval_lat, lat["reader"])])
    costs["query"]["latency_by_step_mean_s"] = {k: mean(v) for k, v in lat.items()}
    costs["query"]["llm_tokens"] = {
        "prompt_total": sum(a["prompt_tokens"] for a in answers),
        "completion_total": sum(a["completion_tokens"] for a in answers),
        "prompt_mean": mean([a["prompt_tokens"] for a in answers]),
        "prompt_max": max(a["prompt_tokens"] for a in answers),
        "completion_mean": mean([a["completion_tokens"] for a in answers]),
    }
    costs["indexing"]["llm_tokens"] = {"prompt_total": 0, "completion_total": 0}
    costs["indexing"]["total_wall_s"] = round(sum(v["wall_s"] for k, v in costs["indexing"].items() if "wall_s" in v), 3)
    costs["indexing"]["total_disk_bytes"] = sum(v.get("disk_bytes", 0) for v in costs["indexing"].values() if isinstance(v, dict))

    json.dump({qid: r for qid, r in ranks.items()}, open(out / "retrieval.json", "w"), indent=1)
    json.dump(answers, open(out / "answers.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(metrics, open(out / "metrics.json", "w"), indent=1)
    json.dump(costs, open(out / "costs.json", "w"), indent=1)
    print(json.dumps(metrics, indent=1), flush=True)
    return dense_revision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (0 = all)")
    ap.add_argument("--dense_model", default="facebook/contriever")
    ap.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--llm", default="llama3.1:8b")
    ap.add_argument("--ollama_host", default="http://localhost:11434")
    ap.add_argument("--context_window", type=int, default=4096, help="Ollama num_ctx of the model used")
    ap.add_argument("--fusion_depth", type=int, default=100, help="passages taken from each ranking into RRF")
    ap.add_argument("--rrf_k", type=int, default=60)
    ap.add_argument("--rerank_depth", type=int, default=50)
    ap.add_argument("--reranker_fp16", type=int, default=1, help="1 = run the reranker in 16-bit")
    ap.add_argument("--top_k", type=int, default=5, help="passages given to the reader")
    ap.add_argument("--num_demo", type=int, default=1, help="few-shot examples in the QA prompt (legacy default 1)")
    # legacy has no cap; 1024 is ~3x the longest finished answer in the pilot
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    # reload the LLM every N calls (WSL runs out of RAM otherwise); 0 = never
    ap.add_argument("--unload_every", type=int, default=10)
    args = ap.parse_args()

    out_root = Path("results/baseline") / args.run_name
    out_root.mkdir(parents=True, exist_ok=True)
    sampler = GpuMemorySampler()
    config = {**vars(args), "temperature": 0.0, "answer_parsing": "text after first 'Answer:' (legacy rule)",
              "qa_prompt": "HippoRAG legacy qa_reader.py CoT prompt + gold_with_3_distractors demos",
              "bm25": {"library": "bm25s", "k1": 1.5, "b": 0.75, "stopwords": "en"},
              "llm_digest": ollama_digest(args.llm, args.ollama_host),
              "versions": {"python": platform.python_version(), "torch": torch.__version__,
                           "transformers": transformers.__version__},
              "gpu": torch.cuda.get_device_name(0)}
    json.dump(config, open(out_root / "config.json", "w"), indent=1)
    for ds in args.datasets:
        config.setdefault("dense_model_revision", run_dataset(ds, args, out_root, sampler))
        free_gpu()
    json.dump(config, open(out_root / "config.json", "w"), indent=1)
    print(f"\nresults in {out_root}")


if __name__ == "__main__":
    main()
