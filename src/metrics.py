import collections
import re
import string


def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s, flags=re.UNICODE)
    return " ".join(s.split())


def _musique_f1(gold, pred):
    gold_toks, pred_toks = normalize_answer(gold).split(), normalize_answer(pred).split()
    if not gold_toks or not pred_toks:
        return float(gold_toks == pred_toks)
    num_same = sum((collections.Counter(gold_toks) & collections.Counter(pred_toks)).values())
    if num_same == 0:
        return 0.0
    p, r = num_same / len(pred_toks), num_same / len(gold_toks)
    return 2 * p * r / (p + r)


def _twowiki_f1(pred, gold):
    np_, ng = normalize_answer(pred), normalize_answer(gold)
    # yes/no answers only count on an exact match
    if np_ in ("yes", "no", "noanswer") and np_ != ng:
        return 0.0
    if ng in ("yes", "no", "noanswer") and np_ != ng:
        return 0.0
    pt, gt = np_.split(), ng.split()
    num_same = sum((collections.Counter(pt) & collections.Counter(gt)).values())
    if num_same == 0:
        return 0.0
    p, r = num_same / len(pt), num_same / len(gt)
    return 2 * p * r / (p + r)


def answer_scores(dataset, prediction, gold_answers):
    if dataset == "musique":
        em = max(int(normalize_answer(prediction) == normalize_answer(g)) for g in gold_answers)
        f1 = max(_musique_f1(g, prediction) for g in gold_answers)
    else:
        gold = gold_answers[0]
        em = int(normalize_answer(prediction) == normalize_answer(gold))
        f1 = _twowiki_f1(prediction, gold)
    return em, f1


def recall_at_k(ranked_ids, gold_ids, k):
    top = set(ranked_ids[:k])
    return sum(1 for g in gold_ids if g in top) / len(gold_ids)
