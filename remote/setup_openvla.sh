#!/bin/bash
# One-time setup of the original OpenVLA LIBERO evaluation env (official openvla repo, pinned commit).
# usage: bash remote/setup_openvla.sh   (run from repo root, after setup_oft.sh: reuses ext/openpi LIBERO and cache/libero_cfg)
set -e
ROOT=$(pwd); export PATH=$ROOT/tools:$PATH HF_HOME=$ROOT/cache/hf
[ -d ext/openvla ] || git clone https://github.com/openvla/openvla.git ext/openvla
(cd ext/openvla && git checkout -q c8f03f48af692657d3060c19588038c7220e9af9)
uv venv --python 3.10 venv_ovla
source venv_ovla/bin/activate
uv pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu118
uv pip install -e ext/openvla
uv pip install -e ext/openpi/third_party/libero
uv pip install -r ext/openvla/experiments/robot/libero/libero_requirements.txt
uv pip install mujoco==3.2.3 tensorflow-metadata==1.15.0 wandb==0.16.6
# GPU tensorflow broke torch CUDA on this machine before: keep TF on CPU (it is only used for the lanczos resize)
uv pip uninstall tensorflow || true; uv pip install tensorflow-cpu==2.15.0
# flash-attn 2.5.5 as in the OpenVLA README (prebuilt wheel for torch 2.2 / cu118 / py3.10)
uv pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.5/flash_attn-2.5.5+cu118torch2.2cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
python -c "import torch, flash_attn, transformers; print(torch.__version__, torch.cuda.is_available(), flash_attn.__version__, transformers.__version__)"
python -c "
from huggingface_hub import snapshot_download as s
for x in ['spatial','object','goal','10']: print(s(f'openvla/openvla-7b-finetuned-libero-{x}'))"
echo OVLA_SETUP_DONE
