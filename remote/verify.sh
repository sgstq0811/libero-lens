#!/bin/bash
# Gate before production. usage: bash remote/verify.sh "GPU_IDS"   (4 GPUs recommended; ~20 min)
# 1) lens renders bit-identically; 2) OFT clean LIBERO-Spatial tasks 0-3 (200 episodes) matches our run.
source remote/env.sh; GPUS=($1)
(cd code && $PY check_lens.py) | tee logs/verify_lens.txt
i=0; for t in 0 1 2 3; do g=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i+1))
  (cd code && CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g $PY run_oft.py --pretrained_checkpoint $CKPT \
     --task_suite_name libero_spatial --conds clean --tasks $t --out $ROOT/runs/verify_t$t > $ROOT/logs/verify_t$t.log 2>&1 &)
done
wait; sleep 5; while pgrep -f "runs/verify_t" > /dev/null; do sleep 30; done
$PY - <<'P'
import json, glob
ref = {(r["task"], r["ep"]): r["success"] for r in map(json.loads, open("ref/oft_libero_spatial__clean.jsonl"))}
cur = {}
for f in glob.glob("runs/verify_t*/libero_spatial__clean.jsonl"):
    for r in map(json.loads, open(f)):
        cur[(r["task"], r["ep"])] = r["success"]
keys = sorted(cur)
a, b = sum(cur[k] for k in keys), sum(ref[k] for k in keys)
agree = sum(cur[k] == ref[k] for k in keys)
print(f"episodes {len(keys)}  success here {100*a/len(keys):.1f}%  ours {100*b/len(keys):.1f}%  per-episode agreement {agree}/{len(keys)}")
print("OFT_CHECK_PASS" if len(keys) >= 200 and abs(a - b) / len(keys) <= 0.03 else "OFT_CHECK_FAIL")
P
