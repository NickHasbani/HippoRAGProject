# HippoRAG vs a strong flat baseline, run locally

COE749 final project.

## Environment

| Item | Value |
|---|---|
| OS | Windows 11 + WSL2, Ubuntu 24.04.5 LTS |
| GPU | RTX 4060 Laptop, 8188 MiB (about 1.3–1.5 GB is used by Windows apps) |
| RAM given to WSL | about 7.6 GB (WSL default: half of 16 GB) |
| LLM server | Ollama 0.40.17, OpenAI-compatible endpoint `http://localhost:11434/v1` |
| LLM | `llama3.1:8b` (Llama 3.1 8B Instruct, Q4_K_M 4-bit), Ollama default context 4096 tokens |
| Python env manager | uv 0.13.9 |

LLM test (`scripts/test_llm.py`), measured 2026-11-21:
- First call (includes loading the model into VRAM): 53.9 s, answer "Paris."
- Second call (model already loaded): 0.07 s, answer "Paris". Result file: `results/llm_test.json`.
- GPU memory in use with the model loaded: about 7.0 GB of 8.2 GB (whole GPU).

## Data subsets

Built by `scripts/build_subsets.py` from HippoRAG `legacy` commit b144c46 (seed 42,
200 questions per dataset). Full details, including the sampled indices and source checksums, are in
`data/subsets/manifest.json`.

| Dataset | Questions | Passages (deduplicated) | Gold passages per question |
|---|---|---|---|
| MuSiQue | 200 | 3,295 | 2: 101, 3: 62, 4: 37 |
| 2WikiMultiHopQA | 200 | 1,478 | 2: 156, 4: 44 |

Known quirk in the source: one 2Wiki distractor passage ("Tōku Made", question
2705d338093811ebbdaeac1f6bf848b6) is attached to a question but missing from HippoRAG's corpus
file. That question is not in our sample, so it does not affect our subsets.

## Flat baseline

Run: `results/baseline/full/` (config in `config.json`), made by `scripts/run_baseline.py`
with BM25 + Contriever, RRF (k = 60), `BAAI/bge-reranker-v2-m3` (fp16) on the top 50, and the
top 5 passages given to `llama3.1:8b` (Q4_K_M, Ollama) with HippoRAG legacy's CoT QA prompt,
temperature 0, seed 0, max_tokens 1,024.

Quality (recall@2 / recall@5 per retrieval stage, then QA):

| | BM25 | Dense | RRF | Reranked | EM | F1 |
|---|---|---|---|---|---|---|
| MuSiQue | 0.336 / 0.445 | 0.391 / 0.548 | 0.400 / 0.532 | 0.515 / 0.661 | 0.265 | 0.380 |
| 2Wiki | 0.561 / 0.681 | 0.505 / 0.649 | 0.578 / 0.679 | 0.695 / 0.744 | 0.455 | 0.488 |

Cost:

| | Index time | Index size | Latency mean / p50 / p95 | Reader tokens per query (in / out) |
|---|---|---|---|---|
| MuSiQue | 31.8 s | 12.0 MB | 9.06 / 5.14 / 27.3 s | 1,428 / 313 |
| 2Wiki | 21.6 s | 5.4 MB | 7.12 / 4.07 / 24.7 s | 1,202 / 261 |

Reader failures (`scripts/analyze_reader_failures.py` → `results/baseline/full/reader_failures.json`):
every answer that hit the 1,024-token cap was a repetition loop ("the text does not
provide..."), with no usable answer.

| | Loops | Loop rate: all gold in top 5 / some missing | EM finished / loops | Mean time finished / loop | Share of reader time on loops |
|---|---|---|---|---|---|
| MuSiQue | 36 / 200 | 3.2% / 24.8% | 0.323 / 0.0 | 4.6 / 26.4 s | 56% |
| 2Wiki | 25 / 200 | 5.4% / 18.5% | 0.520 / 0.0 | 4.0 / 24.2 s | 47% |

The reader was kept unchanged (legacy prompt, no repetition penalty) because it must be
identical across systems; loop rate is reported for every system as part of its cost.

How the run was done (needed to read the numbers correctly):
- **LLM reloads.** Ollama keeps old prompts in RAM (about 200 MB each). In WSL's 7.6 GB this got
  Ollama killed after about 30 questions. The reader therefore
  unloads and reloads the model every 10 new LLM calls (`--unload_every 10`; every 20 left only
  756 MB free). Reloads are excluded from per-query latency
  and logged in `costs.json` (2Wiki: 19 reloads, 76.8 s).
- **Interruptions.** Two power cuts at the wall stopped the run. Answers are
  cached as they are written, so each restart reused them.
- **MuSiQue latency comes from cached answers.** In the final run all 200 MuSiQue answers came
  from the cache; their latencies were measured in the earlier attempts (same hardware, model and
  settings, reload interval none / 20 / 10). MuSiQue's `reader_stage_gpu.wall_s` (0.4 s) is
  therefore not a real cost; use the per-query latencies. All 2Wiki answers were generated in the
  final run.
- **GPU during the final run:** peak 89.2 °C, peak power 131.9 W, thermal slowdown flagged in
  25 of 830 samples.

## HippoRAG, local

The authors' original code, the `legacy` branch (commit b144c46), cloned into
`external/HippoRAG-legacy` (not committed), in its own environment built by
`scripts/setup_hipporag_env.sh` (Python 3.9, torch 1.13.1+cu117, transformers 4.37.2; nothing
newer than the legacy commit date, 2025-02-25; versions in `configs/hipporag_env_freeze.txt`).

Pipeline, the same commands as legacy's `setup_hipporag.sh`, driven by our scripts:
- `scripts/hipporag_index.py`: passage NER + OpenIE, query NER, graph, 3 kNN steps (Contriever), graph again
- `scripts/hipporag_retrieve.py`: legacy's `HippoRAG.rank_docs` (Contriever, synonym
  threshold 0.8, PPR damping 0.5, node specificity on, no dense ensembling)
- `scripts/read_and_score.py`: the flat baseline's reader and scoring, unchanged

LLM calls (NER, OpenIE) go through `hippo_ext/ollama_json_chat.py`: legacy's own ChatOpenAI
JSON-mode path pointed at Ollama, plus a disk cache, output validation (parsed exactly as legacy
parses it), up to 2 retries at temperature 0.5 and a model reload every 10 calls.

Where we differ from legacy, and why (edits to legacy are in `patches/legacy_ollama_openai.patch`):
- **faiss on CPU.** faiss-gpu 1.7.2 silently returned all-zero similarity scores on the RTX 4060,
  which left the MuSiQue graph with 0 synonym edges (`results/hipporag/sample10_v1_first_try`).
  The CPU `IndexFlat` does the same exact search. After the fix: 688 / 176 synonym edges on the
  10-question graphs. Contriever vectors are identical in both environments (cosine 1.0).
- **Requirements.** Legacy's pins clash with its own code (it imports a class that only exists in
  langchain-community 0.2+), so the openai and tiktoken pins were lifted; `pytrec_eval` (demo
  only, needs a C compiler) and the unused llama-cpp / gritlm / together packages were dropped.
  See the header of `configs/hipporag_legacy_requirements.txt`.
- **Settings stated explicitly:** damping 0.5 (legacy's code default is 0.1), 1
  extraction process instead of 10 (Ollama serves one request at a time, and legacy's parallel
  path loses entity lists).
- **Passage NER fallback.** On unparseable output legacy retries forever at temperature 0. After
  2 failed retries we return an empty entity list and count it: it happened 0 times.
- **QA client.** HippoRAG builds a GPT-3.5 client at start-up; we pass the local one. It is
  never used to answer (the shared reader does).
- Kept as in legacy: the OpenIE one-shot example has a missing comma in its JSON.

10-question test: `results/hipporag/sample10/` (only those 10 questions' passages were
indexed, so its recall is not comparable with anything else).

## Full HippoRAG runs

`results/hipporag/full/` (configs per dataset), run by `scripts/hipporag_index.py` for 2Wiki and
then `scripts/run_hipporag_full.sh`. GPU peaks: 88.5 °C, 125.7 W (2Wiki indexing) and
86.8 °C, 133.9 W (the rest). No crash or power cut during these runs.

| | Recall@2 / @5 | EM / F1 | Graph (nodes / edges) | Index time | Index size |
|---|---|---|---|---|---|
| MuSiQue | 0.422 / 0.592 | 0.225 / 0.312 | 26,633 / 83,400 | 5.99 h | 868 MB |
| 2Wiki | 0.733 / 0.921 | 0.605 / 0.665 | 10,710 / 36,494 | 2.86 h | 321 MB |

Index time includes the extraction of the 194 / 99 passages the full run reused from the
10-question first try (see `results/tables.md`, Table 2).

OpenIE reliability (full runs): passage NER failed the first time on 1 / 3,101 (MuSiQue) and
7 / 1,379 (2Wiki) calls, OpenIE on 7 / 3,101 and 9 / 1,379. Causes (from the `invalid_reason` of
each attempt in the LLM log): every NER failure returned entities as `{"type", "name"}` objects
instead of strings; 15 of the 16 OpenIE failures hit the token cap, and 1 (2Wiki) wrote `null` as a
triple item. Every failure was fixed by a retry (two OpenIE calls needed a second retry), so 0
final failures. Triples that are not 3 items long (legacy
drops them): 1,525 of 37,019 (4.1%) on MuSiQue, 660 of 13,695 (4.8%) on 2Wiki.

## Analysis

All tables: [`results/tables.md`](results/tables.md) (built by `scripts/make_tables.py`).
Figures: `results/figures/`. Analysis files: `results/analysis/`.

- **Significance** (`scripts/significance.py`, paired tests on the same 200 questions, Holm
  correction over 8 tests): on 2Wiki, HippoRAG's gains in EM (+0.150), F1 (+0.177) and recall@5
  (+0.177) are significant; recall@2 (+0.037) is not. On MuSiQue, HippoRAG's lower recall@2
  (−0.092) and recall@5 (−0.070) are significant; its lower EM (−0.040) and F1 (−0.068) are not.
- **Cost per extra correct answer** (indexing + 200 queries, HippoRAG minus baseline): 2Wiki
  2.69 h for +30 correct answers, 5.4 min each. MuSiQue: 5.86 h for −8, so not defined.
- **By question type** (descriptive): on MuSiQue HippoRAG ties on 2-hop questions (recall@5
  0.703 both) and loses on 3- and 4-hop ones; on 2Wiki it gains most on compositional and
  bridge-comparison questions.
- **Why HippoRAG misses gold passages** (`scripts/miss_analysis.py`): of the 106 MuSiQue gold
  passages the baseline found and HippoRAG missed, 46 are second-hop passages (no question entity
  in them), 34 contain a question entity that OpenIE did not make a node, 24 contain a linked
  node but were ranked low by PageRank, 2 had no query entities. No missed passage was absent from
  the graph.
- **OpenIE hand-check** (`scripts/sample_handcheck.py`, seed 42; CSVs in `results/analysis/`):
  20 random triples and 10 missed MuSiQue gold passages. Triples: 15 correct, 4 partial, 0 wrong,
  1 malformed. Missed passages:
  the needed fact was extracted in 5 (so the miss came from the graph search), partly extracted
  in 2, and missing (2) or garbled (1) in 3 (the miss traces back to OpenIE). Reasons per item
  are in the CSVs (`note`), written by `scripts/handcheck_verdicts.py`.
- **Reader loops** fell with better retrieval: 2Wiki 25 → 5, MuSiQue 36 → 29 (Table 5).
- **Legacy cleaning drops accented letters**: `processing_phrases` turns every non-ASCII letter
  into a space, so "Lâm Thao" becomes `l m thao` and a question that writes "Lam Thao" cannot be
  linked to it (hand-check item B03). Not changed; reported as an observation.

## Layout

- `scripts/`: one script per step, run inside WSL from the repo root
- `results/`: measured outputs plus the config used for each run
- `hippo_ext/`, `patches/`: our LLM client for legacy, and the diff of our two edits to legacy
- `data/subsets/`: the sampled questions and corpora
- `indexes/`, `cache/`, `external/`, `logs/`: large or generated files, not committed
