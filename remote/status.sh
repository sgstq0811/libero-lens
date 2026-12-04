#!/bin/bash
# usage: bash remote/status.sh [QUEUE] [MODEL_DIR=oft]  -> one line per job: lines written / DONE, and success rate so far
source remote/env.sh
$PY - "$@" <<'P'
import json, glob, os
import sys
M = sys.argv[2] if len(sys.argv) > 2 else "oft"
for q in open(sys.argv[1] if len(sys.argv) > 1 else "queues/remote_oft.txt"):
    s, c, *rn = q.split(); tag = c + (f"__{rn[0]}" if rn else "")
    f = f"runs/{M}/{s}__{tag}.jsonl"
    rows = {}
    if os.path.exists(f):
        for r in map(json.loads, open(f)):
            rows[(r["task"], r["ep"])] = r["success"]
    done = os.path.exists(f"runs/{M}/locks/{s}__{tag}/DONE")
    sr = f"{100*sum(rows.values())/len(rows):5.1f}" if rows else "  -  "
    print(f"{s:15s} {tag:36s} {len(rows):4d}/500 SR {sr} {'DONE' if done else ''}")
P
