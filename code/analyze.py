"""Aggregate LIBERO-Lens jsonl results: SR per suite / average, IQA means. Usage: analyze.py DIR [DIR...]"""
import json, glob, os, sys
from collections import defaultdict

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def load(d):
    R = defaultdict(list)
    for f in glob.glob(os.path.join(d, "*.jsonl")):
        seen = set()
        for l in open(f):
            r = json.loads(l)
            k = (r["task"], r["ep"])
            if k in seen:
                continue
            seen.add(k)
            R[(r["cond"] + (f"__{r['restore']}" if r.get("restore") else ""), r["suite"])].append(r)
    return R


def table(d):
    R = load(d)
    conds = sorted({c for c, _ in R})
    out = {}
    for c in conds:
        row, n_all, ok = {}, 0, True
        for s in SUITES:
            v = R.get((c, s), [])
            n_all += len(v)
            row[s] = (100.0 * sum(x["success"] for x in v) / len(v) if v else None, len(v))
            ok &= len(v) == 500
        allr = [x for s in SUITES for x in R.get((c, s), [])]
        iq = {}
        for k in ("ext_psnr", "ext_ssim", "wri_psnr", "wri_ssim", "ext_psnr_r", "ext_ssim_r", "wri_psnr_r", "wri_ssim_r"):
            vals = [x[k] for x in allr if k in x]
            if vals:
                iq[k] = sum(vals) / len(vals)
        avg = sum(row[s][0] for s in SUITES) / 4 if ok else None
        out[c] = dict(row=row, avg=avg, n=n_all, iqa=iq)
    return out


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print("==", d)
        for c, v in table(d).items():
            cells = " ".join(f"{(v['row'][s][0] or 0):5.1f}({v['row'][s][1]:3d})" for s in SUITES)
            avg = f"{v['avg']:.1f}" if v["avg"] is not None else "  -  "
            iq = " ".join(f"{k}={x:.3f}" for k, x in v["iqa"].items() if "ssim" in k)
            print(f"{c:34s} {cells} avg={avg} {iq}")
