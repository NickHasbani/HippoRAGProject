import json
from pathlib import Path

DATASETS = ("musique", "2wikimultihopqa")


def load_subset(dataset, root="data/subsets"):
    d = Path(root) / dataset
    questions = json.load(open(d / "questions.json", encoding="utf-8"))
    corpus = json.load(open(d / "corpus.json", encoding="utf-8"))
    return questions, corpus


def passage_string(p):
    # same format legacy uses for Contriever and the QA reader
    return p["title"] + "\n" + p["text"]
