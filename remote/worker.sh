#!/bin/bash
# usage: bash remote/worker.sh QUEUE GPU   (from repo root). Queue lines: "suite cond [histoformer|nafnet]".
# Takes the next untaken line (mkdir lock in runs/oft/locks), runs 500 episodes, marks DONE.
source remote/env.sh; Q=$1; G=$2
export CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G
mkdir -p runs/oft/locks logs
while read S CO RN; do
  tag=$CO; extra=""
  if [ -n "$RN" ]; then
    tag=${CO}__$RN
    [ "$RN" = nafnet ] && port=$((9100 + G)) || port=$((9000 + G))
    extra="--restore $RN --restore_url http://127.0.0.1:$port/"
  fi
  lk=runs/oft/locks/${S}__${tag}
  [ -f $lk/DONE ] && continue
  mkdir $lk 2>/dev/null || continue
  echo "$(date) $(hostname) gpu$G start $S $tag" >> logs/worker.log
  t0=$(date +%s)
  (cd code && $PY run_oft.py --pretrained_checkpoint $CKPT --task_suite_name $S --conds $CO --out $ROOT/runs/oft $extra) \
     >> logs/client_${S}_${tag}.log 2>&1
  n=$(wc -l < runs/oft/${S}__${tag}.jsonl 2>/dev/null || echo 0)
  echo "$(date) gpu$G end $S $tag n=$n" >> logs/worker.log
  [ "$n" -ge 500 ] && touch $lk/DONE || rmdir $lk
  if [ "$n" -lt 500 ] && [ $(( $(date +%s) - t0 )) -lt 300 ]; then echo "$(date) FASTFAIL $S $tag gpu$G" >> logs/worker.log; exit 1; fi
done < $Q
