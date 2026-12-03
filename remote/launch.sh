#!/bin/bash
# usage: bash remote/launch.sh QUEUE "GPU_IDS" SLOTS_PER_GPU   e.g.  bash remote/launch.sh queues/remote_oft.txt "0 1 2 3" 1
# Starts one Histoformer + one NAFNet restoration server per GPU (ports 9000+g / 9100+g, ~2 GB each),
# then SLOTS_PER_GPU OFT workers per GPU (~16 GB each). Everything runs under nohup; logs in logs/.
source remote/env.sh; Q=$1; GPUS=$2; K=${3:-1}
for g in $GPUS; do
  (cd code && CUDA_VISIBLE_DEVICES=$g nohup $PY restore_server.py --model histoformer --weights $ROOT/weights/histoformer_allweather.pth --port $((9000+g)) > $ROOT/logs/rs_hist_$g.log 2>&1 &)
  (cd code && CUDA_VISIBLE_DEVICES=$g nohup $PY restore_server.py --model nafnet --weights $ROOT/weights/nafnet_ll.pth --port $((9100+g)) > $ROOT/logs/rs_naf_$g.log 2>&1 &)
done
sleep 60
for g in $GPUS; do for k in $(seq $K); do nohup bash remote/worker.sh $Q $g > /dev/null 2>&1 & sleep 20; done; done
echo launched
