import csv
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/analysis"

VERDICTS = {
    "A01": ("correct", "loose relation ('was held in') but true"),
    "A02": ("correct", ""),
    "A03": ("correct", ""),
    "A04": ("correct", ""),
    "A05": ("partial", "vague: the passage says the Imperial Posts operated in British India"),
    "A06": ("correct", ""),
    "A07": ("correct", ""),
    "A08": ("partial", "drops the film: Eternity and a Day won the Palme d'Or at Cannes"),
    "A09": ("partial", "incomplete: it was the merger with the Kingdom of Ireland that formed it"),
    "A10": ("correct", ""),
    "A11": ("malformed", "2 items, relation and object merged; legacy drops it"),
    "A12": ("correct", "awkward relation but true"),
    "A13": ("correct", ""),
    "A14": ("correct", ""),
    "A15": ("correct", ""),
    "A16": ("correct", ""),
    "A17": ("correct", ""),
    "A18": ("correct", ""),
    "A19": ("partial", "overstated: he criticised the wording, 'opposes' is stronger than the text"),
    "A20": ("correct", ""),
    "B01": ("fact_missing", "needs 'abbreviated as NES'; Famicom/FC were extracted, NES was not. "
                            "The passage is also only reachable through the video-game passage (second hop)"),
    "B02": ("fact_garbled", "Wittenberg only appears inside 'sermon at Wittenberg' and 'at Wittenberg', "
                            "so no clean Wittenberg node; Marian devotion not linked to the sermon"),
    "B03": ("fact_missing", "'Northeast region' not extracted. Also a linking failure: legacy's cleaning turns "
                            "'Lâm Thao' into 'l m thao', so the question's 'lam thao' was linked to 'thao vang lor'"),
    "B04": ("fact_extracted", "'occurs in summer / fall' extracted; the miss is the second hop (state -> ocean)"),
    "B05": ("fact_partial", "Israel-Lebanon invasion extracted; 'secured southern Lebanon' and 1978 not"),
    "B06": ("fact_extracted", "'competes in American League' extracted; the miss is the second hop (player -> team)"),
    "B07": ("fact_extracted", "'originates from North America' extracted. The auto label is a heuristic "
                              "artefact: 'london' is part of the node 'london broil'"),
    "B08": ("fact_extracted", "Catalonia vs Castile extracted; Real Madrid node is in the passage, "
                              "PageRank still ranked it low (graph ranking)"),
    "B09": ("fact_extracted", "independent debuts extracted; one wrong triple (FRY 'broke up' Yugoslavia)"),
    "B10": ("fact_partial", "NFL-halftime show performers link extracted, but 'in charge of' is not explicit and "
                            "the Super Bowl nodes are specific (super bowl xxvii / xlix), so 'super bowl' did not match"),
}


def fill(name):
    path = OUT / name
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    for r in rows:
        r["verdict"], r["note"] = VERDICTS[r["item"]]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    summary = {"note": "Verdict counts per part; reasons per item are in the CSVs."}
    for part, name in [("A_triple_accuracy", "handcheck_triples.csv"), ("B_missed_gold_passages", "handcheck_missed_passages.csv")]:
        rows = fill(name)
        summary[part] = {"n": len(rows), "verdicts": dict(Counter(r["verdict"] for r in rows).most_common())}
    (OUT / "handcheck_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
