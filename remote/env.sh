# source from repo root
export ROOT=$(pwd)
export PATH=$ROOT/tools:$PATH HF_HOME=$ROOT/cache/hf LIBERO_CONFIG_PATH=$ROOT/cache/libero_cfg
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OFT_ROOT=$ROOT/ext/openvla-oft
export PYTHONPATH=$ROOT/ext/openpi/third_party/libero:$PYTHONPATH TOKENIZERS_PARALLELISM=false
PY=$ROOT/venv_oft/bin/python
CKPT=moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10
