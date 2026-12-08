import json
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATASETS = ["musique", "2wikimultihopqa"]
N_RESAMPLES = 10_000
SEED = 0


def recall_at_k(ranked, gold, k):
    top = set(ranked[:k])
    return sum(g in top for g in gold) / len(gold)


def per_question(ds):
    questions = json.load(open(REPO / "data/subsets" / ds / "questions.json", encoding="utf-8"))
    runs = {"baseline": ("results/baseline/full", "rerank"), "hipporag": ("results/hipporag/full", "hipporag")}
    scores = {}
    for system, (run, key) in runs.items():
        answers = {a["id"]: a for a in json.load(open(REPO / run / ds / "answers.json", encoding="utf-8"))}
        retrieval = json.load(open(REPO / run / ds / "retrieval.json", encoding="utf-8"))
        s = {"em": [], "f1": [], "recall@2": [], "recall@5": []}
        for q in questions:
            s["em"].append(float(answers[q["id"]]["em"]))
            s["f1"].append(float(answers[q["id"]]["f1"]))
            ranked = retrieval[q["id"]][key]
            s["recall@2"].append(recall_at_k(ranked, q["gold_passage_ids"], 2))
            s["recall@5"].append(recall_at_k(ranked, q["gold_passage_ids"], 5))
        scores[system] = {m: np.array(v) for m, v in s.items()}
    return scores, len(questions)


def mcnemar_exact(base, hippo):
    b = int(((hippo == 1) & (base == 0)).sum())  # only HippoRAG right
    c = int(((hippo == 0) & (base == 1)).sum())  # only baseline right
    n = b + c
    if n == 0:
        return b, c, 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return b, c, min(1.0, 2 * tail)


def bootstrap_ci(diff, rng):
    idx = rng.integers(0, len(diff), size=(N_RESAMPLES, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def permutation_p(diff, rng):
    signs = rng.choice([-1.0, 1.0], size=(N_RESAMPLES, len(diff)))
    null = np.abs((signs * diff).mean(axis=1))
    # +1: the observed assignment counts as a permutation
    return float((np.sum(null >= abs(diff.mean()) - 1e-12) + 1) / (N_RESAMPLES + 1))


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for ds in DATASETS:
        scores, n = per_question(ds)
        for metric in ["em", "f1", "recall@2", "recall@5"]:
            base, hippo = scores["baseline"][metric], scores["hipporag"][metric]
            diff = hippo - base
            row = {"dataset": ds, "metric": metric, "n_questions": n,
                   "baseline": round(float(base.mean()), 4), "hipporag": round(float(hippo.mean()), 4),
                   "difference": round(float(diff.mean()), 4)}
            lo, hi = bootstrap_ci(diff, rng)
            row["ci95_bootstrap"] = [round(lo, 4), round(hi, 4)]
            row["n_hipporag_better"] = int((diff > 0).sum())
            row["n_baseline_better"] = int((diff < 0).sum())
            row["n_tied"] = int((diff == 0).sum())
            if metric == "em":
                b, c, p = mcnemar_exact(base, hippo)
                row.update(test="McNemar exact (two-sided)", only_hipporag_right=b, only_baseline_right=c, p_value=p)
            else:
                row.update(test="paired permutation, sign-flip (two-sided)", p_value=permutation_p(diff, rng))
            rows.append(row)
    for row, p in zip(rows, holm([r["p_value"] for r in rows])):
        row["p_value"] = round(row["p_value"], 5)
        row["p_holm"] = round(p, 5)
        row["significant_at_0.05_holm"] = p < 0.05

    out_dir = REPO / "results/analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {"config": {"comparison": "HippoRAG (legacy, local) minus flat baseline (rerank)",
                      "bootstrap_resamples": N_RESAMPLES, "permutation_resamples": N_RESAMPLES, "seed": SEED,
                      "multiple_testing": "Holm over all 8 tests"},
           "tests": rows}
    (out_dir / "significance.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{'dataset':16} {'metric':9} {'base':>6} {'hippo':>6} {'diff':>7}  {'95% CI':17} {'p':>8} {'p_holm':>8}")
    for r in rows:
        ci = f"[{r['ci95_bootstrap'][0]:+.3f}, {r['ci95_bootstrap'][1]:+.3f}]"
        print(f"{r['dataset']:16} {r['metric']:9} {r['baseline']:6.3f} {r['hipporag']:6.3f} {r['difference']:+7.3f}  "
              f"{ci:17} {r['p_value']:8.4f} {r['p_holm']:8.4f}")
        if r["metric"] == "em":
            print(f"{'':26} only HippoRAG right: {r['only_hipporag_right']}, only baseline right: {r['only_baseline_right']}")


if __name__ == "__main__":
    main()
