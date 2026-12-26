"""Compare rendered raindrops with real lens-adherent raindrops (RainDrop dataset, Qian et al. CVPR 2018,
test_a + test_b: photographs through a water-sprayed glass and a clean glass, same scene).
The same measurements are taken on both: drop mask from the contaminated/clean difference, coverage, equivalent drop
radius relative to image height, and SSIM / PSNR of the contaminated image against its clean pair (iqa.py, as in the
paper). Rendered layers are applied to clean LIBERO demo frames (external and wrist) at S1-S3.
Usage: compare_raindrop.py RAINDROP_DIR LIBERO_PARQUET_DIR OUT_JSON"""
import glob, io, json, os, sys
import numpy as np
import cv2
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iqa, lens, lens5

RD, PQ, OUT = sys.argv[1:4]
H = 256  # all images are measured at a short side of 256 px (the policy's resolution)
LEVELS5 = {1: 2, 2: 4, 3: 6}  # provisional v5 S1-S3, as in Fig. 1


def measure(c, x):
    """c: clean, x: contaminated, uint8 HxWx3 of equal size."""
    a = cv2.GaussianBlur(c.astype(np.float32), (0, 0), 1.2)
    b = cv2.GaussianBlur(x.astype(np.float32), (0, 0), 1.2)
    a = a * (b.mean() / max(a.mean(), 1e-3))  # remove a global exposure difference between the two shots
    d = np.abs(b - a).max(-1)
    m = (d > 18).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA]
    areas = areas[areas >= 6]
    r = np.sqrt(areas / np.pi) / c.shape[0]
    return dict(cov=float(m.mean()), n=int(len(areas)), r=r.tolist(), ssim=float(iqa.ssim(c, x)), psnr=float(iqa.psnr(c, x)))


def short256(im):
    w, h = im.size
    return np.asarray(im.convert("RGB").resize((round(w * H / h), H), Image.BICUBIC))


res = {"real": []}
for split, ext in (("test_a", "png"), ("test_b", "jpg")):
    for f in sorted(glob.glob(f"{RD}/{split}/data/*_rain.{ext}")):
        g = os.path.join(RD, split, "gt", os.path.basename(f).replace("_rain.", "_clean."))
        if os.path.exists(g):
            res["real"].append(measure(short256(Image.open(g)), short256(Image.open(f))))

import pyarrow.parquet as pq
rng = np.random.default_rng(0)
files = sorted(glob.glob(f"{PQ}/data/*/*.parquet"))
frames = []
for f in rng.choice(files, 100, replace=False):
    t = pq.read_table(f, columns=["image", "wrist_image"])
    i = int(rng.integers(0, t.num_rows))
    row = t.slice(i, 1).to_pylist()[0]
    for k in ("image", "wrist_image"):
        frames.append(np.asarray(Image.open(io.BytesIO(row[k]["bytes"])).convert("RGB")))
for ver in ("v5", "v4"):
    for s in (1, 2, 3):
        key = f"{ver}_S{s}"; res[key] = []
        for j, im in enumerate(frames):
            if ver == "v5":
                x = lens5.LensV5("raindrop", LEVELS5[s], 1000 + j)(im)
            else:
                x = lens.Contamination("raindrop", s, 1000 + j, im.shape[0], im.shape[1])(im)
            res[key].append(measure(im, x))
json.dump(res, open(OUT, "w"))


def summ(L):
    r = [y for x in L for y in x["r"]]
    q = lambda v: np.percentile(v, [25, 50, 75]) if len(v) else np.full(3, np.nan)
    return dict(N=len(L), cov=q([x["cov"] for x in L]), drops=q([x["n"] for x in L]), r=q(r),
                ssim=q([x["ssim"] for x in L]), psnr=q([x["psnr"] for x in L]))


for k, L in res.items():
    s = summ(L)
    print(f"{k:7s} N={s['N']:3d} " + " ".join(f"{m}={np.round(s[m], 3).tolist()}" for m in ("cov", "drops", "r", "ssim", "psnr")))
