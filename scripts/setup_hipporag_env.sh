#!/usr/bin/env bash
# HippoRAG legacy env (Python 3.9) in ~/venvs/hipporag, separate from the baseline's.
set -euo pipefail
ENV=~/venvs/hipporag
uv venv "$ENV" --python 3.9 --allow-existing
# nothing newer than the legacy commit date
uv pip install --python "$ENV/bin/python" --exclude-newer 2025-02-25 \
    -r configs/hipporag_legacy_requirements.txt
"$ENV/bin/python" - <<'EOF'
import torch, faiss, igraph, transformers, langchain_openai, colbert
print("torch", torch.__version__, "cuda available:", torch.cuda.is_available(),
      "device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
x = torch.randn(256, 256, device="cuda"); print("matmul on GPU ok:", float((x @ x).sum()) == float((x @ x).sum()))
print("faiss GPUs:", faiss.get_num_gpus(), "| transformers", transformers.__version__)
EOF
uv pip freeze --python "$ENV/bin/python" > configs/hipporag_env_freeze.txt
echo "frozen package list written to configs/hipporag_env_freeze.txt"
