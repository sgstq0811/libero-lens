<div align="center">

# 🔍 LIBERO-Lens

### Benchmarking Vision-Language-Action Models under Lens Contamination

**Shangquan Sun, Ting Gong, Zhirui Liu, Jiangang Wang, Xinran Qin, Aiping Zhang, Wenqi Ren, Xiaochun Cao**

Sun Yat-sen University &nbsp;·&nbsp; Tsinghua University

[![arXiv](https://img.shields.io/badge/arXiv-coming%20soon-b31b1b.svg)](#citation)
[![Logs](https://img.shields.io/badge/logs-674k%20episodes-2ea44f.svg)](https://github.com/sgstq0811/libero-lens/releases/tag/v1.0)
[![LIBERO](https://img.shields.io/badge/built%20on-LIBERO-blue.svg)](https://github.com/Lifelong-Robot-Learning/LIBERO)
![Python](https://img.shields.io/badge/python-3.10-3776ab.svg)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

<img src="assets/teaser.jpg" width="100%" alt="LIBERO-Lens contamination at three severities on the external and wrist camera">

<sub>Raindrops, condensation, and dust at severities S1–S3 on the external (left) and wrist (right) camera of one LIBERO scene.</sub>

</div>

---

Robot cameras look through lenses and covers that collect water drops, condensation, and dust. The contamination stays on the lens for a whole episode and can differ between the external and the wrist camera. **LIBERO-Lens** adds seeded, lens-attached contamination to [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and keeps its tasks, initial states, dynamics, and official success predicate, so every number stays comparable to the clean LIBERO leaderboard.

## 📰 News

- **2026-12** Paper submitted to arXiv. Code, contamination seeds, and the logs of all 674,000 evaluation episodes are released.

## ✨ Highlights

- **A dirty lens costs every policy most of its success.** π0.5 drops from 96.8% (clean) to 20–32% at S3; OpenVLA and UniVLA, which see only the external camera, keep at most 2.8% at S3.
- **Clean success does not predict robustness.** OpenVLA-OFT and π0.5 both reach 96.8% clean, yet keep 29.6% and 86.7% at the mildest raindrop level.
- **The wrist camera carries π0.5 and π0.** S3 contamination on the external camera alone leaves π0.5 at 84.9–91.8%; on the wrist camera alone it costs 30–53 points.
- **Restoration recovers only what it was trained on.** A NAFNet trained on LIBERO-Lens layers returns π0.5 to 93.9–96.8% at S3 and recovers nothing on a family held out of its training.
- **Fine-tuning on contaminated demonstrations works with one network.** Fine-tuned π0.5 keeps 92.7–97.4% and fine-tuned π0 89.5–93.8% in all nine conditions.

## 🏆 Leaderboard

Average success rate (%) over the four LIBERO suites, both cameras contaminated, persistent layers, 2,000 episodes per cell. *Mean*: average over the nine contaminated conditions.

| Policy | Official | Clean | Rain S1 | Rain S2 | Rain S3 | Cond. S1 | Cond. S2 | Cond. S3 | Dust S1 | Dust S2 | Dust S3 | **Mean** |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| π0.5 | 96.85 | **96.8** | **86.7** | **65.5** | **29.0** | **84.9** | 53.1 | 20.0 | **90.2** | **70.2** | 32.1 | **59.0** |
| π0 | 94.15 | 92.5 | 58.8 | 37.9 | 17.6 | 74.7 | 53.7 | **38.1** | 80.0 | 66.1 | **38.9** | 51.8 |
| π0-FAST | 85.5 | 84.0 | 59.6 | 42.0 | 21.4 | 70.4 | **54.1** | 26.8 | 67.4 | 39.3 | 4.4 | 42.8 |
| OpenVLA-OFT | 96.8 | **96.8** | 29.6 | 10.0 | 1.5 | 62.6 | 35.2 | 18.2 | 66.8 | 37.1 | 9.0 | 30.0 |
| UniVLA | 95.2 | 94.5 | – | – | 0.7 | – | – | 0.2 | – | – | 2.8 | – |
| OpenVLA | 76.5 | 75.0 | 9.0 | 2.4 | 0.2 | 13.1 | 1.5 | 0.1 | 15.5 | 2.2 | 0.1 | 4.9 |

<details>
<summary><b>Robust variants of π0.5 and π0 (restoration front end and fine-tuning)</b></summary>

| Model | Clean | Rain S1 | Rain S2 | Rain S3 | Cond. S1 | Cond. S2 | Cond. S3 | Dust S1 | Dust S2 | Dust S3 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| π0.5 (released) | 96.8 | 86.7 | 65.5 | 29.0 | 84.9 | 53.1 | 20.0 | 90.2 | 70.2 | 32.1 |
| π0.5 + NAFNet-LL front end | 96.8 | – | – | 93.9 | – | – | 96.8 | – | – | 96.8 |
| π0.5 fine-tuned, all families | 95.6 | 95.4 | 94.8 | 92.7 | 96.6 | 96.2 | 96.2 | 97.0 | 97.4 | 97.0 |
| π0 (released) | 92.5 | 58.8 | 37.9 | 17.6 | 74.7 | 53.7 | 38.1 | 80.0 | 66.1 | 38.9 |
| π0 fine-tuned, all families | 93.0 | 92.5 | 91.6 | 89.5 | 92.6 | 93.8 | 93.0 | 93.3 | 92.6 | 92.3 |

Held-out families, the second renderer, and the per-camera factorial are in the paper.
</details>

## 🌧️ Contamination conditions

| Axis | Options | Condition string |
|---|---|---|
| Family | raindrop, condensation, dust | `raindrop_s2_both` |
| Severity | S1, S2, S3 (calibrated on π0.5), photo-matched raindrop level P | `dust_s3_both`, `raindrop_sp_both` |
| Camera | both, external only, wrist only | `condensation_s3_ext`, `condensation_s3_wrist` |
| Per-camera factorial | external severity *i*, wrist severity *j* (0–3) | `dust_e1w3` |
| Time | persistent, or building up over the step budget (full / half) | `raindrop_s3_both_dyn`, `raindrop_s3_both_dynh` |
| Renderer | A (`lens.py`), B (`lens6.py`, separately implemented) | `raindropR_s2_both` |
| Probe | blacked-out view | `blackout_s3_ext` |

Each episode draws its layers from the seed `crc32("<suite>/<task_id>/<trial>") & 0x7fffffff`, and the two cameras get independent layers. The same episode therefore sees the same contamination for every policy.

## 🚀 Quick start

The contamination layer needs only `numpy` and `opencv-python`:

```python
import zlib
import lens  # code/lens.py

def episode_seed(suite, task_id, trial):
    return zlib.crc32(f"{suite}/{task_id}/{trial}".encode()) & 0x7FFFFFFF

cond = lens.parse_cond("raindrop_s2_both")
ext_fn, wrist_fn = lens.make_pair(cond, episode_seed("libero_spatial", 0, 0), H=256, W=256, horizon=220)

# inside the LIBERO control loop, after the 180-degree flip and before the policy's own resizing:
ext_img = ext_fn(obs["agentview_image"][::-1, ::-1])
wrist_img = wrist_fn(obs["robot0_eye_in_hand_image"][::-1, ::-1])
```

Check that your installation renders the reference layers bit-exactly:

```bash
python code/check_lens.py   # prints LENS_CHECK_PASS
```

## 🤖 Evaluating a policy

Every client runs the policy's official LIBERO evaluation protocol (4 suites × 10 tasks × 50 official initial states, step budgets 220/280/300/520) and writes one JSON line per episode to `<out>/<suite>__<cond>.jsonl`.

| Policy | Checkpoint | Client |
|---|---|---|
| π0.5 / π0 / π0-FAST | openpi `pi05_libero` / `pi0_libero` / `pi0_fast_libero` | `code/run_pi.py` (talks to an openpi policy server) |
| OpenVLA-OFT | `moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10` | `code/run_oft.py` |
| OpenVLA | official per-suite LIBERO checkpoints | `code/run_openvla.py` |
| UniVLA | official LIBERO checkpoints | `code/run_univla.py` |

Example with π0.5:

```bash
# terminal 1: openpi policy server
uv run scripts/serve_policy.py --port 8000 policy:checkpoint \
    --policy.config=pi05_libero --policy.dir=gs://openpi-assets/checkpoints/pi05_libero
# terminal 2: LIBERO-Lens client
python code/run_pi.py --port 8000 --task-suite-name libero_spatial \
    --conds clean,raindrop_s1_both,raindrop_s2_both,raindrop_s3_both --out runs/pi05
python code/analyze.py runs/pi05   # per-suite and average success rate
```

To place a restoration front end before the policy, start `python code/restore_server.py --model nafnet --weights weights/nafnet_ll.pth --port 9000` (or `--model histoformer --weights weights/histoformer_allweather.pth`) and add `--restore nafnet --restore-url http://127.0.0.1:9000` to the client. The weights in `weights/` are Histoformer with its official all-weather weights and NAFNet-LL trained on LIBERO-Lens layers.

## 📊 Evaluation logs

The [v1.0 release](https://github.com/sgstq0811/libero-lens/releases/tag/v1.0) holds every episode behind the paper (674,000 episodes, 13 models). Each line records the suite, task, trial, condition, success, steps, and the PSNR/SSIM of the observed and restored frames against the clean render:

```json
{"suite": "libero_10", "task": 0, "ep": 0, "cond": "clean", "restore": "", "success": true, "steps": 280, "ext_psnr": 100.0, "ext_ssim": 1.0, "wri_psnr": 100.0, "wri_ssim": 1.0}
```

## 📁 Repository layout

```
code/
  lens.py, lens6.py      renderer A and renderer B (lens5.py holds the shared layer model of B)
  check_lens.py          bit-exact check against ref/lens_ref.json
  run_pi.py, run_oft.py, run_openvla.py, run_univla.py, vla_proc.py   evaluation clients
  restore_server.py, train_restorer.py, archs/                        restoration front ends
  analyze.py, iqa.py, make_*.py                                       metrics, tables, figures
weights/                 Histoformer (all-weather) and NAFNet-LL weights
remote/, requirements/   environment setup for OpenVLA-OFT on another machine
```

## Citation

```bibtex
@article{sun2026liberolens,
  title   = {{LIBERO-Lens}: Benchmarking Vision-Language-Action Models under Lens Contamination},
  author  = {Sun, Shangquan and Gong, Ting and Liu, Zhirui and Wang, Jiangang and Qin, Xinran and Zhang, Aiping and Ren, Wenqi and Cao, Xiaochun},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Acknowledgements

LIBERO-Lens builds on [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [openpi](https://github.com/Physical-Intelligence/openpi), [OpenVLA](https://github.com/openvla/openvla), [OpenVLA-OFT](https://github.com/moojink/openvla-oft), [UniVLA](https://github.com/OpenDriveLab/UniVLA), [NAFNet](https://github.com/megvii-research/NAFNet), and [Histoformer](https://github.com/sunshangquan/Histoformer). We thank their authors for releasing code and checkpoints.

## License

LIBERO-Lens is released under the [MIT License](LICENSE). Third-party code in `code/archs/` and the restoration weights keep the licenses of their original projects.
