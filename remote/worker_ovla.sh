#!/bin/bash
# usage: bash remote/worker_ovla.sh QUEUE GPU   (from repo root). Queue lines: "suite cond". Lock dir runs/openvla/locks.
source remote/env.sh; Q=$1; G=$2
export CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G OPENVLA_ROOT=$ROOT/ext/openvla
PYO=$ROOT/venv_ovla/bin/python
mkdir -p runs/openvla/locks logs
while read S CO; do
  lk=runs/openvla/locks/${S}__${CO}
  [ -f $lk/DONE ] && continue
  mkdir $lk 2>/dev/null || continue
  echo "$(date) $(hostname) gpu$G start $S $CO" >> logs/worker_ovla.log
  t0=$(date +%s)
  (cd ext/openvla && $PYO $ROOT/code/run_openvla.py --task_suite_name $S --conds $CO --out $ROOT/runs/openvla) \
     >> logs/ovla_${S}_${CO}.log 2>&1
  n=$(wc -l < runs/openvla/${S}__${CO}.jsonl 2>/dev/null || echo 0)
  echo "$(date) gpu$G end $S $CO n=$n" >> logs/worker_ovla.log
  [ "$n" -ge 500 ] && touch $lk/DONE || rmdir $lk
  if [ "$n" -lt 500 ] && [ $(( $(date +%s) - t0 )) -lt 300 ]; then echo "$(date) FASTFAIL $S $CO gpu$G" >> logs/worker_ovla.log; exit 1; fi
done < $Q
