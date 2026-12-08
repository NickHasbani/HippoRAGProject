import argparse
import collections
import hashlib
import json
import random
import subprocess
from pathlib import Path

DATASETS = {"musique": "msq", "2wikimultihopqa": "2wk"}  # passage id prefixes


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def passages_of(ds, q):
    # (title, text, is_gold); 2Wiki sentences joined with a space, as in legacy's corpus file
    if ds == "musique":
        return [(p["title"], p["paragraph_text"], bool(p["is_supporting"])) for p in q["paragraphs"]]
    gold_titles = {t for t, _ in q["supporting_facts"]}
    return [(t, " ".join(sents), t in gold_titles) for t, sents in q["context"]]


def answers_of(ds, q):
    if ds == "musique":
        return [q["answer"]] + list(q["answer_aliases"])
    return [q["answer"]]


def build(ds, prefix, src, out, n, seed):
    questions = json.load(open(src / f"{ds}.json", encoding="utf-8"))
    legacy_corpus = json.load(open(src / f"{ds}_corpus.json", encoding="utf-8"))

    rng = random.Random(seed)
    picked = sorted(rng.sample(range(len(questions)), n))
    sample = [questions[i] for i in picked]

    # dedup on exact (title, text)
    pid_of = {}
    corpus = []
    out_questions = []
    for i, q in zip(picked, sample):
        gold_ids = []
        for title, text, is_gold in passages_of(ds, q):
            key = (title, text)
            if key not in pid_of:
                pid_of[key] = f"{prefix}-{len(corpus):05d}"
                corpus.append({"id": pid_of[key], "title": title, "text": text})
            if is_gold and pid_of[key] not in gold_ids:
                gold_ids.append(pid_of[key])
        out_questions.append({
            "id": q["id"] if ds == "musique" else q["_id"],
            "source_index": i,
            "question": q["question"],
            "answers": answers_of(ds, q),
            "gold_passage_ids": gold_ids,
            "type": q["id"].split("__")[0] if ds == "musique" else q["type"],
        })

    ids = {p["id"] for p in corpus}
    for q in out_questions:
        assert len(q["gold_passage_ids"]) >= 2, f"{q['id']}: fewer than 2 gold passages"
        assert all(g in ids for g in q["gold_passage_ids"]), f"{q['id']}: gold passage missing"
    assert len({(p["title"], p["text"]) for p in corpus}) == len(corpus), "duplicate passages"
    legacy_keys = {(d["title"], d["text"]) for d in legacy_corpus}
    not_in_legacy = [p for p in corpus if (p["title"], p["text"]) not in legacy_keys]

    d = out / ds
    d.mkdir(parents=True, exist_ok=True)
    json.dump(out_questions, open(d / "questions.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(corpus, open(d / "corpus.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    lg = out / "legacy_format"
    lg.mkdir(parents=True, exist_ok=True)
    json.dump(sample, open(lg / f"{ds}.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump([{"title": p["title"], "text": p["text"]} for p in corpus],
              open(lg / f"{ds}_corpus.json", "w", encoding="utf-8"), ensure_ascii=False)

    gold_counts = collections.Counter(len(q["gold_passage_ids"]) for q in out_questions)
    return {
        "n_questions": len(out_questions),
        "n_passages": len(corpus),
        "n_gold_passages_total": sum(len(q["gold_passage_ids"]) for q in out_questions),
        "gold_per_question": dict(sorted(gold_counts.items())),
        "types_in_sample": dict(collections.Counter(q["type"] for q in out_questions).most_common()),
        "types_in_full_1000": dict(collections.Counter(
            (q["id"].split("__")[0] if ds == "musique" else q["type"]) for q in questions).most_common()),
        "passages_not_in_legacy_corpus_file": [
            {"id": p["id"], "title": p["title"], "text": p["text"]} for p in not_in_legacy],
        "sampled_source_indices": picked,
        "source_files_sha256": {
            f"{ds}.json": sha256(src / f"{ds}.json"),
            f"{ds}_corpus.json": sha256(src / f"{ds}_corpus.json"),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--src", default="external/HippoRAG-legacy/data")
    ap.add_argument("--out", default="data/subsets")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)

    legacy_commit = subprocess.run(["git", "-C", str(src.parent), "rev-parse", "HEAD"],
                                   capture_output=True, text=True).stdout.strip()
    manifest = {"n_per_dataset": args.n, "seed": args.seed,
                "source": "OSU-NLP-Group/HippoRAG, branch legacy", "source_commit": legacy_commit,
                "dedup_rule": "exact match on (title, text)", "datasets": {}}
    for ds, prefix in DATASETS.items():
        manifest["datasets"][ds] = build(ds, prefix, src, out, args.n, args.seed)

    json.dump(manifest, open(out / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for ds, m in manifest["datasets"].items():
        print(f"{ds}: {m['n_questions']} questions, {m['n_passages']} passages, "
              f"gold per question {m['gold_per_question']}, "
              f"{len(m['passages_not_in_legacy_corpus_file'])} passage(s) not in legacy corpus file")
        print(f"   types in sample:   {m['types_in_sample']}")
        print(f"   types in full set: {m['types_in_full_1000']}")
    print(f"manifest written to {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
