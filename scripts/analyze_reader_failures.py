import json
import sys
from collections import Counter
from pathlib import Path


def is_loop(text, n=8, min_repeats=4):
    words = text.split()
    grams = Counter(tuple(words[i:i + n]) for i in range(len(words) - n))
    return bool(grams) and grams.most_common(1)[0][1] >= min_repeats


def mean(xs):
    return round(sum(xs) / len(xs), 4) if xs else None


def analyze(run_dir, dataset):
    answers = json.load(open(run_dir / dataset / "answers.json", encoding="utf-8"))
    questions = json.load(open(Path("data/subsets") / dataset / "questions.json", encoding="utf-8"))
    gold = {q["id"]: set(q["gold_passage_ids"]) for q in questions}

    for a in answers:
        a["hit_cap"] = a["finish_reason"] == "length"
        a["all_gold_in_topk"] = gold[a["id"]] <= set(a["top_k_ids"])
    cap = [a for a in answers if a["hit_cap"]]
    finished = [a for a in answers if not a["hit_cap"]]
    all_gold = [a for a in answers if a["all_gold_in_topk"]]
    some_missing = [a for a in answers if not a["all_gold_in_topk"]]
    total_time = sum(a["latency_s"] for a in answers)
    return {
        "n_questions": len(answers),
        "n_hit_cap": len(cap),
        "n_hit_cap_repetition_loop": sum(is_loop(a["response"]) for a in cap),
        "n_no_answer_line": sum(not a["parsed_ok"] for a in answers),
        "n_no_answer_line_but_stopped_normally": sum(not a["parsed_ok"] and not a["hit_cap"] for a in answers),
        "loop_rate": mean([a["hit_cap"] for a in answers]),
        "loop_rate_when_all_gold_in_topk": mean([a["hit_cap"] for a in all_gold]),
        "n_all_gold_in_topk": len(all_gold),
        "loop_rate_when_some_gold_missing": mean([a["hit_cap"] for a in some_missing]),
        "n_some_gold_missing": len(some_missing),
        "em_finished": mean([a["em"] for a in finished]),
        "f1_finished": mean([a["f1"] for a in finished]),
        "em_hit_cap": mean([a["em"] for a in cap]),
        "latency_mean_finished_s": mean([a["latency_s"] for a in finished]),
        "latency_mean_hit_cap_s": mean([a["latency_s"] for a in cap]),
        "share_of_reader_time_on_cap_hits": round(sum(a["latency_s"] for a in cap) / total_time, 4),
        "completion_tokens_on_cap_hits": sum(a["completion_tokens"] for a in cap),
        "completion_tokens_total": sum(a["completion_tokens"] for a in answers),
    }


def main():
    run_dir = Path(sys.argv[1])
    datasets = [d.name for d in sorted(run_dir.iterdir()) if (d / "answers.json").exists()]
    out = {"loop_definition": "finish_reason == 'length' (hit max_tokens); repetition check: "
                              "an 8-word phrase repeated 4+ times",
           **{ds: analyze(run_dir, ds) for ds in datasets}}
    (run_dir / "reader_failures.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
