#!/usr/bin/env bash
# EXPERIMENTAL, not yet verified end to end.
# Run on the VM. Installs the repo, builds the patched llama.cpp, runs the tiny
# CPU smoke test, then a short GPU trial.
#   REPO_URL=https://github.com/kmanb44/littlebit-run.git bash setup-vm.sh
set -euo pipefail

REPO_URL=${REPO_URL:-https://github.com/kmanb44/littlebit-run.git}
DIR=${DIR:-$HOME/littlebit}

sudo apt-get update -y
sudo apt-get install -y git cmake ninja-build build-essential python3-venv

nvidia-smi || { echo "No GPU driver yet; wait a minute after first boot and retry." >&2; exit 1; }

[ -d "$DIR" ] || git clone --recurse-submodules "$REPO_URL" "$DIR"
cd "$DIR"
# Pinned deps (transformers 5.x, pyarrow 26) need Python >=3.11; Ubuntu 22.04 ships 3.10.
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
rm -rf .venv
uv venv --seed --python 3.12 .venv
. .venv/bin/activate
pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r train/requirements.txt pytest

bash scripts/build.sh

echo "== plan =="
python -m train.train_qat --plan
echo "== tiny CPU smoke =="
python -m train.train_qat --tiny --cpu --seq-len 16 --tokens 64 --output "$HOME/tiny-out"
echo "== setup OK. Short GPU trial: =="
echo "python -m train.train_qat --output \$HOME/trial --tokens 1000000 --c4-tokens 4000000"
