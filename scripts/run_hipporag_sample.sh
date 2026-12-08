#!/usr/bin/env bash
# HippoRAG on the first N questions: index, retrieve, read.
# Usage: bash scripts/run_hipporag_sample.sh sample10 10
set -euo pipefail
run=${1:-sample10}; limit=${2:-10}
~/venvs/baseline/bin/python -u scripts/hipporag_index.py --run_name "$run" --limit "$limit"
~/venvs/hipporag/bin/python -u scripts/hipporag_retrieve.py --run_name "$run" --limit "$limit"
~/venvs/baseline/bin/python -u scripts/read_and_score.py --run_name "$run" --limit "$limit"
