import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.costs import GpuMemorySampler, latency_summary  # noqa: E402
from src.data import load_subset, passage_string  # noqa: E402
from src.metrics import answer_scores, recall_at_k  # noqa: E402
from src.reader import Reader, build_messages, load_demos, load_ollama_model, parse_answer, unload_ollama_model  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def mean(xs):
    return round(float(np.mean(xs)), 4) if len(xs) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--datasets", nargs="+", default=["musique", "2wikimultihopqa"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--llm", default="llama3.1:8b")
    ap.add_argument("--ollama_host", default="http://localhost:11434")
    ap.add_argument("--context_window", type=int, default=4096)
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--num_demo", type=int, default=1)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--unload_every", type=int, default=10)
    args = ap.parse_args()

    out_root = REPO / "results/hipporag" / args.run_name
    config = {**vars(args), "stage": "read_and_score", "temperature": 0.0,
              "answer_parsing": "text after first 'Answer:' (legacy rule)",
              "qa_prompt": "HippoRAG legacy qa_reader.py CoT prompt + gold_with_3_distractors demos",
              "reader_cache": "cache/reader/llama3.1_8b.jsonl (shared with the baseline)"}
    (out_root / "config_read.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    sampler = GpuMemorySampler()

    for ds in args.datasets:
        out = out_root / ds
        questions, corpus = load_subset(ds)
        if args.limit:
            questions = questions[:args.limit]
        text_by_id = {p["id"]: passage_string(p) for p in corpus}
        retrieval = json.load(open(out / "retrieval.json", encoding="utf-8"))
        rcosts = json.load(open(out / "costs_retrieve.json", encoding="utf-8"))

        demos = load_demos(REPO / "configs/prompts" / ds / "gold_with_3_distractors_context_cot_qa_codex.txt")[:args.num_demo]
        reader = Reader(args.llm, f"{args.ollama_host}/v1", REPO / "cache/reader" / f"{args.llm.replace(':', '_')}.jsonl",
                        max_tokens=args.max_tokens, seed=args.seed, context_window=args.context_window,
                        unload_every=args.unload_every, ollama_host=args.ollama_host)
        answers, reader_lat = [], []
        rec = {"model_load_s": load_ollama_model(args.llm, args.ollama_host)}
        with sampler.measure(rec):
            for i, q in enumerate(questions, 1):
                top = retrieval[q["id"]]["hipporag"][:args.top_k]
                res = reader.answer(build_messages(q["question"], [text_by_id[p] for p in top], demos))
                pred, parsed = parse_answer(res["response"])
                em, f1 = answer_scores(ds, pred, q["answers"])
                reader_lat.append(res["latency_s"])
                answers.append({"id": q["id"], "question": q["question"], "gold": q["answers"],
                                "prediction": pred, "em": em, "f1": round(f1, 4), "parsed_ok": parsed,
                                "top_k_ids": top, "response": res["response"],
                                "finish_reason": res["finish_reason"], "prompt_tokens": res["prompt_tokens"],
                                "completion_tokens": res["completion_tokens"], "latency_s": res["latency_s"],
                                "possibly_truncated": res["possibly_truncated"], "from_cache": res["from_cache"]})
                if i % 10 == 0 or i == len(questions):
                    print(f"{ds} reader {i}/{len(questions)}  EM so far {mean([a['em'] for a in answers])}", flush=True)
        rec["mid_run_reloads"] = {"count": len(reader.reloads), "total_s": round(sum(reader.reloads), 3),
                                  "each_s": reader.reloads}
        unload_ollama_model(args.llm, args.ollama_host)

        metrics = {"n_questions": len(questions)}
        for k in (2, 5):
            metrics[f"recall@{k}_hipporag"] = mean(
                [recall_at_k(retrieval[q["id"]]["hipporag"], q["gold_passage_ids"], k) for q in questions])
        metrics["em"] = mean([a["em"] for a in answers])
        metrics["f1"] = mean([a["f1"] for a in answers])
        metrics["n_answer_parse_failures"] = sum(not a["parsed_ok"] for a in answers)
        metrics["n_hit_max_tokens"] = sum(a["finish_reason"] == "length" for a in answers)
        metrics["n_possibly_truncated_prompts"] = sum(a["possibly_truncated"] for a in answers)
        metrics["n_answers_from_cache"] = sum(a["from_cache"] for a in answers)

        rank_lat = rcosts["rank_docs_latency_s"]
        qner_lat = [(c or {}).get("latency_s", 0.0) for c in rcosts["query_ner_per_question"]]
        retrieval_lat = [a + b for a, b in zip(rank_lat, qner_lat)]
        costs = {"n_questions": len(questions), "reader_stage_gpu": rec,
                 "latency_rank_docs": latency_summary(rank_lat),
                 "latency_query_ner": latency_summary(qner_lat),
                 "latency_retrieval": latency_summary(retrieval_lat),
                 "latency_reader": latency_summary(reader_lat),
                 "latency_total": latency_summary([a + b for a, b in zip(retrieval_lat, reader_lat)]),
                 "query_ner_missing_cost_record": rcosts["query_ner_missing_cost_record"],
                 "llm_tokens_reader": {
                     "prompt_total": sum(a["prompt_tokens"] for a in answers),
                     "completion_total": sum(a["completion_tokens"] for a in answers),
                     "prompt_mean": mean([a["prompt_tokens"] for a in answers]),
                     "prompt_max": max(a["prompt_tokens"] for a in answers),
                     "completion_mean": mean([a["completion_tokens"] for a in answers])},
                 "llm_tokens_query_ner": {
                     "prompt_total": sum((c or {}).get("prompt_tokens", 0) for c in rcosts["query_ner_per_question"]),
                     "completion_total": sum((c or {}).get("completion_tokens", 0) for c in rcosts["query_ner_per_question"])}}
        json.dump(answers, open(out / "answers.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        json.dump(metrics, open(out / "metrics.json", "w"), indent=1)
        json.dump(costs, open(out / "costs_query.json", "w"), indent=1)
        print(json.dumps(metrics, indent=1), flush=True)


if __name__ == "__main__":
    main()
