import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.costs import GpuMemorySampler, dir_size_bytes  # noqa: E402
from src.reader import unload_ollama_model  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
LEGACY = REPO / "external" / "HippoRAG-legacy"
HIPPO_PY = Path.home() / "venvs" / "hipporag" / "bin" / "python"
DATASETS = ["musique", "2wikimultihopqa"]
MODEL_ALIAS = "llama3.1_8b"  # used in legacy file names, no ':' allowed


def passages_of(ds, legacy_q):
    if ds == "musique":
        return [(p["title"], p["paragraph_text"]) for p in legacy_q["paragraphs"]]
    return [(t, " ".join(sents)) for t, sents in legacy_q["context"]]


def prepare(ds, limit, name):
    corpus = json.load(open(REPO / "data/subsets" / ds / "corpus.json", encoding="utf-8"))
    legacy_qs = json.load(open(REPO / "data/subsets/legacy_format" / f"{ds}.json", encoding="utf-8"))
    if limit:
        legacy_qs = legacy_qs[:limit]
        by_key = {(p["title"], p["text"]): p for p in corpus}
        keep = {by_key[k]["id"] for q in legacy_qs for k in passages_of(ds, q)}
        corpus = [p for p in corpus if p["id"] in keep]
    (LEGACY / "data" / f"{name}_corpus.json").write_text(
        json.dumps([{"title": p["title"], "text": p["text"]} for p in corpus], ensure_ascii=False), encoding="utf-8")
    (LEGACY / "data" / f"{name}.json").write_text(json.dumps(legacy_qs, ensure_ascii=False), encoding="utf-8")
    return [p["id"] for p in corpus]


def run_step(cmd, env, log_file, rec):
    with open(log_file, "a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        t = time.perf_counter()
        p = subprocess.run(cmd, cwd=LEGACY, env=env, stdout=log, stderr=subprocess.STDOUT)
        rec["wall_s"] = round(time.perf_counter() - t, 3)
    rec["exit_code"] = p.returncode
    if p.returncode != 0:
        raise SystemExit(f"step failed (exit {p.returncode}): {' '.join(cmd)}  -> see {log_file}")


def llm_log_summary(cache_file, since_line):
    out = {"reloads": {"count": 0, "total_s": 0.0}, "fallback_empty": 0}
    lines = cache_file.read_text(encoding="utf-8").splitlines()[since_line:] if cache_file.exists() else []
    for line in lines:
        r = json.loads(line)
        if r.get("event") == "reload":
            out["reloads"]["count"] += 1
            out["reloads"]["total_s"] = round(out["reloads"]["total_s"] + r["seconds"], 3)
            continue
        if r.get("event") == "fallback_empty":
            out["fallback_empty"] += 1
            continue
        t = out.setdefault(r["task"], {"calls": 0, "first_attempts": 0, "retries": 0, "invalid": 0,
                                       "first_attempt_invalid": 0, "prompt_tokens": 0,
                                       "completion_tokens": 0, "latency_s": 0.0, "fills_context": 0,
                                       "hit_max_tokens": 0})
        t["calls"] += 1
        t["first_attempts" if r["attempt"] == 0 else "retries"] += 1
        t["invalid"] += not r["valid"]
        t["first_attempt_invalid"] += (r["attempt"] == 0 and not r["valid"])
        t["prompt_tokens"] += r["prompt_tokens"]
        t["completion_tokens"] += r["completion_tokens"]
        t["latency_s"] = round(t["latency_s"] + r["latency_s"], 3)
        t["fills_context"] += r["fills_context"]
        t["hit_max_tokens"] += r["finish_reason"] == "length"
    return out


def openie_stats(name):
    files = sorted((LEGACY / "output").glob(f"openie_{name}_results_ner_{MODEL_ALIAS}_*.json"))
    docs = json.load(open(files[-1], encoding="utf-8"))["docs"]
    triples = [t for d in docs for t in d["extracted_triples"]]
    return {"openie_file": files[-1].name, "passages": len(docs),
            "passages_with_no_entities": sum(not d["extracted_entities"] for d in docs),
            "passages_with_no_triples": sum(not d["extracted_triples"] for d in docs),
            "triples_total": len(triples),
            "triples_not_length_3": sum(len(t) != 3 for t in triples),
            "mean_triples_per_passage": round(len(triples) / len(docs), 3),
            "mean_entities_per_passage": round(sum(len(d["extracted_entities"]) for d in docs) / len(docs), 3)}


def index_dataset(ds, args, out_root, cache_file):
    name = f"{ds}_s{args.limit or 200}"
    out = out_root / ds
    out.mkdir(parents=True, exist_ok=True)
    passage_ids = prepare(ds, args.limit, name)
    (out / "passage_ids.json").write_text(json.dumps(passage_ids), encoding="utf-8")
    print(f"=== {ds}: {name}, {len(passage_ids)} passages", flush=True)

    env = {**os.environ, "PYTHONPATH": str(REPO / "hippo_ext"), "HIPPO_LLM_CACHE": str(cache_file),
           "HIPPO_OLLAMA_HOST": args.ollama_host, "HIPPO_OLLAMA_MODEL": args.llm,
           "HIPPO_UNLOAD_EVERY": str(args.unload_every), "HIPPO_NUM_CTX": str(args.context_window),
           "CUDA_VISIBLE_DEVICES": "0", "TOKENIZERS_PARALLELISM": "false"}
    py, log_file = str(HIPPO_PY), out / "legacy_stdout.log"
    llm = ["--llm", "ollama_openai", "--model_name", MODEL_ALIAS]
    steps = [
        ("openie", [py, "src/openie_with_retrieval_option_parallel.py", "--dataset", name, *llm,
                    "--run_ner", "--num_passages", "all", "--num_processes", "1"]),
        ("qner", [py, "src/named_entity_extraction_parallel.py", "--dataset", name, *llm, "--num_processes", "1"]),
        ("graph1", [py, "src/create_graph.py", "--dataset", name, "--model_name", args.retriever,
                    "--extraction_model", MODEL_ALIAS, "--threshold", str(args.syn_threshold),
                    "--extraction_type", "ner", "--cosine_sim_edges"]),
        ("knn_query_to_kb", [py, "src/RetrievalModule.py", "--retriever_name", args.retriever, "--string_filename", "output/query_to_kb.tsv"]),
        ("knn_kb_to_kb", [py, "src/RetrievalModule.py", "--retriever_name", args.retriever, "--string_filename", "output/kb_to_kb.tsv"]),
        ("knn_rel_kb_to_kb", [py, "src/RetrievalModule.py", "--retriever_name", args.retriever, "--string_filename", "output/rel_kb_to_kb.tsv"]),
        ("graph2", [py, "src/create_graph.py", "--dataset", name, "--model_name", args.retriever,
                    "--extraction_model", MODEL_ALIAS, "--threshold", str(args.syn_threshold),
                    "--create_graph", "--extraction_type", "ner", "--cosine_sim_edges"]),
    ]
    sampler = GpuMemorySampler()
    costs = {"corpus_name": name, "n_passages": len(passage_ids), "steps": {}}
    log_start = len(cache_file.read_text(encoding="utf-8").splitlines()) if cache_file.exists() else 0
    for step, cmd in steps:
        if step == "graph1":
            unload_ollama_model(args.llm, args.ollama_host)
        rec = {}
        with sampler.measure(rec):
            run_step(cmd, env, log_file, rec)
        costs["steps"][step] = rec
        print(f"{step} done: {rec['wall_s']} s, peak GPU {rec['gpu_peak_mib']} MiB", flush=True)
    unload_ollama_model(args.llm, args.ollama_host)

    llm_summary = llm_log_summary(cache_file, log_start)
    costs["llm_calls_this_run"] = llm_summary
    costs["note"] = ("LLM numbers count only calls made in this run (cached answers cost nothing "
                     "now). qner = query NER: legacy runs it during indexing, but it is a per-query "
                     "cost and is reported as such. Model reloads are inside the openie/qner wall "
                     "times and listed under llm_calls_this_run.reloads.")
    files = list((LEGACY / "output").glob(f"*{name}*")) + list((LEGACY / "data/lm_vectors").rglob("*"))
    costs["index_disk_bytes"] = sum(f.stat().st_size for f in files if f.is_file())
    stats = openie_stats(name)
    stats["llm"] = {k: v for k, v in llm_summary.items() if k in ("ner_passage", "openie", "fallback_empty")}
    (out / "costs_index.json").write_text(json.dumps(costs, indent=1), encoding="utf-8")
    (out / "openie_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--limit", type=int, default=0, help="first N questions and only their passages (0 = all)")
    ap.add_argument("--llm", default="llama3.1:8b")
    ap.add_argument("--ollama_host", default="http://localhost:11434")
    ap.add_argument("--context_window", type=int, default=4096)
    ap.add_argument("--unload_every", type=int, default=10)
    ap.add_argument("--retriever", default="facebook/contriever")
    ap.add_argument("--syn_threshold", type=float, default=0.8, help="synonym edge threshold")
    args = ap.parse_args()

    out_root = REPO / "results/hipporag" / args.run_name
    out_root.mkdir(parents=True, exist_ok=True)
    cache_file = REPO / "cache/hipporag_llm" / f"{args.llm.replace(':', '_')}.jsonl"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), "stage": "index", "legacy_commit": "b144c46",
              "legacy_patch": "patches/legacy_ollama_openai.patch",
              "llm_client": "hippo_ext/ollama_json_chat.py (JSON mode, temperature 0, "
                            "max 2 retries at temperature 0.5 with seeds 1-2)",
              "num_processes": 1, "extraction_type": "ner", "cosine_sim_edges": True}
    (out_root / "config_index.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    for ds in args.datasets:
        index_dataset(ds, args, out_root, cache_file)


if __name__ == "__main__":
    main()
