#!/usr/bin/env bash
# Full run: 2Wiki retrieve + read, then MuSiQue index, retrieve + read.
# (2Wiki was indexed separately with hipporag_index.py --datasets 2wikimultihopqa.)
# keep() copies each stage's config into the dataset folder.
set -euo pipefail
cd /mnt/d/HippoRAG
mkdir -p logs
R=results/hipporag/full
keep() { cp "$R/config_$1.json" "$R/$2/config_$1.json"; }
echo "[$(date '+%F %T')] 2wiki retrieve"
~/venvs/hipporag/bin/python -u scripts/hipporag_retrieve.py --run_name full --datasets 2wikimultihopqa --limit 0 > logs/full_2wiki_retrieve.log 2>&1; keep retrieve 2wikimultihopqa
echo "[$(date '+%F %T')] 2wiki read"
~/venvs/baseline/bin/python -u scripts/read_and_score.py --run_name full --datasets 2wikimultihopqa --limit 0 > logs/full_2wiki_read.log 2>&1; keep read 2wikimultihopqa
echo "[$(date '+%F %T')] musique index"
~/venvs/baseline/bin/python -u scripts/hipporag_index.py --run_name full --datasets musique --limit 0 > logs/full_musique_index.log 2>&1; keep index musique
echo "[$(date '+%F %T')] musique retrieve"
~/venvs/hipporag/bin/python -u scripts/hipporag_retrieve.py --run_name full --datasets musique --limit 0 > logs/full_musique_retrieve.log 2>&1; keep retrieve musique
echo "[$(date '+%F %T')] musique read"
~/venvs/baseline/bin/python -u scripts/read_and_score.py --run_name full --datasets musique --limit 0 > logs/full_musique_read.log 2>&1; keep read musique
echo "[$(date '+%F %T')] all done"
