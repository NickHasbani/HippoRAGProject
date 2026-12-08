# Project brief: HippoRAG vs a strong flat baseline, on a laptop

COE749 (Advanced LLMs, LAU, Dr. Samer Saab Jr) final project.
This file tells you what the experiment is, what must stay fixed, and how to work with me.

## Research question

Does HippoRAG's quality gain over a **strong flat baseline** justify its extra indexing
and query cost when everything runs **locally** on a resource-constrained GPU?

Target paper: Gutiérrez et al., "HippoRAG: Neurobiologically Inspired Long-Term Memory
for Large Language Models", NeurIPS 2024 (arXiv 2405.14831).

## Hardware

- Laptop, NVIDIA RTX 4060, **8 GB VRAM**.
- If the laptop runs Windows, work inside **WSL2 (Ubuntu)**. Check `nvidia-smi` works there first.
- Only one GPU model fits at a time. Run the LLM, the encoder and the reranker one after
  another, never all together.

## Systems to compare

1. **Strong flat baseline**
   - BM25 + a dense retriever (default: Contriever, `facebook/contriever`, the same
     encoder HippoRAG uses).
   - Fuse the two rankings with reciprocal rank fusion (k = 60).
   - Rerank the top 50 with a cross-encoder (a small one that fits in 8 GB).
2. **HippoRAG, local**
   - Use the authors' **original** code: the `legacy` branch of
     https://github.com/OSU-NLP-Group/HippoRAG. The `main` branch is HippoRAG 2, a
     different method. Do not use it.
   - OpenIE and NER by a **7–8B instruct model, 4-bit quantized**, served locally through
     an OpenAI-compatible endpoint (vLLM or Ollama, whichever works on 8 GB).
   - Keep the paper's settings: same encoder as the baseline, synonym threshold 0.8,
     PPR damping 0.5 (§3.4).
3. **Reference point (not rerun):** the paper's GPT-3.5 numbers (Tables 2 and 4,
   Appendix G). They are cited for comparison only.

## Controls (must be identical across systems)

- Same passages and questions.
- Same reader LLM and the same QA prompt.
- Same top-k passed to the reader (default 5; record it in the config).
- Same dense encoder wherever possible.

The only thing that changes between systems is retrieval.

## Data

- **MuSiQue** and **2WikiMultiHopQA**, in the versions HippoRAG used.
- **200 questions per dataset**, sampled with a fixed, recorded random seed.
- The retrieval corpus = all passages attached to those questions (supporting and
  distractor), deduplicated. The paper did the same with 1,000 questions.

## Metrics

**Quality**
- Retrieval: recall@2 and recall@5 against the gold supporting passages.
- QA: exact match and F1 (standard SQuAD-style answer normalization).

**Cost** (log for every run)
- Indexing: wall-clock time, LLM tokens in/out, peak VRAM, index size on disk.
- Per query: latency (mean, p50, p95), LLM tokens.

**Analysis**
- Differences vs the flat baseline, reported per dataset.
- Cost per extra correct answer = total extra cost ÷ extra correct answers.
- Hand-check about 30 extracted triples to see whether failures trace back to OpenIE errors.
- Report OpenIE failure rates (malformed output, retries).

## Milestones

1. Environment works; GPU visible; local LLM server answers a test prompt.
2. Data subsets built (200 + 200 questions, corpora saved).
3. Flat baseline end to end on a 10-question sample, then the full subsets.
4. HippoRAG `legacy` running with the local model on the 10-question sample.
5. Full HippoRAG indexing (resumable), then retrieval and QA.
6. Results tables and figures in `results/`.

## How to work with me

- **Explain every script you write in plain language** (what it does, and why). I must
  defend all of the code orally.
- Start every new step on a **10-question sample** before scaling up.
- **Cache LLM outputs to disk** (OpenIE, NER, reader answers) so long runs can resume
  after a crash and nothing is computed twice.
- Validate OpenIE output format. Retry on failure, and count failures. They are a finding.
- Keep every run's config (models, seed, top-k, thresholds) next to its results.
- **Never invent, estimate or "fill in" a result.** If a number wasn't measured, say so.
- Ask me before downloading anything over 5 GB, installing system packages, or deleting data.
- Use git. Commit after each milestone with a clear message.
- If something in the paper or the `legacy` code doesn't match this brief, stop and tell me
  rather than silently choosing.
