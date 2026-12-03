# LIBERO-Lens

Lens-contamination benchmark for vision-language-action policies on LIBERO. The LIBERO tasks, BDDL goals,
official initial states, step budgets and success predicate are untouched. Both 256x256 camera frames pass
through a seeded contamination layer after the 180-degree flip every LIBERO policy applies and before the
policy's own resizing.

## Contamination (`code/lens.py`)
* Families: `raindrop`, `condensation`, `dust`; severities S1-S3 (calibrated on pi0.5, see `SEV` in lens.py);
  probe `blackout`.
* Condition name: `<family>_s<k>_<cams>[_dyn]`, cams in `both | ext | wrist`; `clean`.
* Per-episode seed `crc32("<suite>/<task_id>/<trial>") & 0x7fffffff`; each camera gets its own layer.
* `persistent` (fixed for the episode) or `_dyn` (builds up over the suite's step budget).
* `python code/check_lens.py` must print `LENS_CHECK_PASS` (42 layers vs `ref/lens_ref.json`).

## Policies and harnesses
| policy | client | official clean (ours) |
|---|---|---|
| pi0.5 (openpi `pi05_libero`) | `code/run_pi.py` (openpi examples/libero/main.py protocol: 50 trials, seed 7, replan 5, 224 resize-with-pad) | 96.85 (96.8) |
| OpenVLA-OFT `moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10` | `code/run_oft.py` (wraps official `run_libero_eval.py`) | 96.8 (96.8) |
| SmolVLA `HuggingFaceVLA/smolvla_libero` | `code/lerobot_lens.py` (LeRobot 0.7.1 `lerobot-eval`) | 87.3 (64.1) |

Protocol: Spatial/Object/Goal/Long, 10 tasks each, 50 official initial states per task, step budgets
220/280/300/520, 2,000 episodes per condition. One JSON line per episode:
`runs/<model>/<suite>__<cond>[__<restorer>].jsonl` with success, steps, and PSNR/SSIM of observed / restored
frames vs the clean render.

## Restoration front ends
`code/restore_server.py` (HTTP, one per GPU): Histoformer with official all-weather weights
(`weights/histoformer_allweather.pth`), NAFNet-w32 trained by `code/train_restorer.py` on LIBERO-Lens
contamination of the openpi LIBERO demos (`weights/nafnet_ll.pth`, 40k it). Always on, both cameras.

## OpenVLA-OFT on another machine (`remote/`)
```
bash remote/setup_oft.sh                 # env: python 3.10, torch 2.2.0, mujoco 3.2.3 (needed by robosuite 1.4.1)
bash remote/verify.sh "0 1 2 3"          # must print LENS_CHECK_PASS and OFT_CHECK_PASS
bash remote/launch.sh queues/remote_oft.txt "0 1 2 3" 1
bash remote/status.sh
```
Known env pitfalls: mujoco >= 3.3 breaks robosuite 1.4.1 (`get_joint_qpos_addr` assertion) -> mujoco==3.2.3;
protobuf clash -> tensorflow-metadata==1.15.0; wandb import error -> wandb==0.16.6.
torch 2.2.0 has no kernels for Blackwell GPUs (sm_120).
