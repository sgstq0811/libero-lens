#!/bin/bash
# One-time setup of the OpenVLA-OFT LIBERO evaluation env. usage: bash remote/setup_oft.sh   (run from repo root)
# Creates ext/ (openvla-oft, openpi+LIBERO at the commits we used), venv_oft/ (python 3.10), cache/ (HF, LIBERO config).
set -e
ROOT=$(pwd); mkdir -p ext cache/hf cache/libero_cfg runs logs
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$ROOT/tools UV_NO_MODIFY_PATH=1 sh; export PATH=$ROOT/tools:$PATH; }
[ -d ext/openvla-oft ] || git clone https://github.com/moojink/openvla-oft.git ext/openvla-oft
(cd ext/openvla-oft && git checkout -q e4287e9)
[ -d ext/openpi ] || git clone https://github.com/Physical-Intelligence/openpi.git ext/openpi
(cd ext/openpi && git checkout -q 215abfb && git submodule update --init third_party/libero)
uv venv --python 3.10 venv_oft
source venv_oft/bin/activate
uv pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0
uv pip install -e ext/openvla-oft
uv pip install -e ext/openpi/third_party/libero
uv pip install -r ext/openvla-oft/experiments/robot/libero/libero_requirements.txt
uv pip install -r requirements/oft_freeze.txt          # exact versions of our env
uv pip install tensorflow-metadata==1.15.0 wandb==0.16.6 mujoco==3.2.3   # the three pins that matter (see README)
LB=$ROOT/ext/openpi/third_party/libero/libero/libero
cat > cache/libero_cfg/config.yaml <<Y
benchmark_root: $LB
bddl_files: $LB/bddl_files
init_states: $LB/init_files
datasets: $LB/../datasets
assets: $LB/assets
Y
export HF_HOME=$ROOT/cache/hf
python -c "from huggingface_hub import snapshot_download as s; print(s('moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10'))"
echo SETUP_DONE
