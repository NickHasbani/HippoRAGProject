#!/usr/bin/env bash
# Baseline env in ~/venvs/baseline; versions frozen to configs/baseline_env_freeze.txt.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

uv venv "$HOME/venvs/baseline" --python 3.12
uv pip install --python "$HOME/venvs/baseline" \
    torch transformers sentence-transformers bm25s numpy openai tqdm nvidia-ml-py
# for the figures (added after the runs)
uv pip install --python "$HOME/venvs/baseline" matplotlib

"$HOME/venvs/baseline/bin/python" -c \
    "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"

mkdir -p configs
uv pip freeze --python "$HOME/venvs/baseline" > configs/baseline_env_freeze.txt
echo "versions saved to configs/baseline_env_freeze.txt"
