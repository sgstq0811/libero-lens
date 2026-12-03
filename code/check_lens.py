"""Check that lens.py renders exactly the benchmark's contamination on this machine.
Applies every condition (fixed seed) to a fixed synthetic 256x256 frame for 40 steps and compares
the per-condition mean / std / md5 of the final frame with ref/lens_ref.json.
Usage: python check_lens.py [--write]   (--write regenerates the reference; do NOT use on remote machines)"""
import hashlib, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lens  # noqa: E402

CONDS = ["clean"] + [f"{t}_s{k}_both" for t in lens.TYPES for k in (1, 2, 3)] + \
        [f"{t}_s3_{m}" for t in lens.TYPES for m in ("ext", "wrist", "both_dyn")] + ["blackout_s3_ext", "blackout_s3_wrist"]
REF = os.path.join(HERE, "..", "ref", "lens_ref.json")


def frame():
    y, x = np.mgrid[0:256, 0:256].astype(np.float32)
    img = np.stack([x, y, (x + y) / 2], -1) + 40 * np.sin(x / 9.0)[..., None] * np.cos(y / 13.0)[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def run():
    out, img = {}, frame()
    for c in CONDS:
        ext, wri = lens.make_pair(lens.parse_cond(c), 12345, 256, 256, horizon=300)
        for _ in range(40):
            a, b = ext(img), wri(img)
        for cam, z in (("ext", a), ("wri", b)):
            z = np.asarray(z)
            out[f"{c}/{cam}"] = dict(mean=float(z.mean()), std=float(z.std()), md5=hashlib.md5(z.tobytes()).hexdigest())
    return out


if __name__ == "__main__":
    cur = run()
    if "--write" in sys.argv:
        json.dump(cur, open(REF, "w"), indent=1)
        print("wrote", REF, len(cur))
        sys.exit(0)
    ref = json.load(open(REF))
    bad, exact = [], 0
    for k, v in ref.items():
        c = cur[k]
        exact += c["md5"] == v["md5"]
        if abs(c["mean"] - v["mean"]) > 0.05 or abs(c["std"] - v["std"]) > 0.05:
            bad.append((k, round(c["mean"] - v["mean"], 4), round(c["std"] - v["std"], 4)))
    print(f"{len(ref)} layers, {exact} bit-identical, {len(bad)} off by >0.05")
    for b in bad:
        print("  MISMATCH", *b)
    print("LENS_CHECK_PASS" if not bad else "LENS_CHECK_FAIL")
