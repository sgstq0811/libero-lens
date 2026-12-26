"""v5 lens layers, recalibrated (families '<family>6', persistent only). Same image formation as lens5.py except:
* raindrop: v5 defocused the difference M*(R-I0), which adds I0-blur(I0) back inside every drop, so the clean scene's
  edges leaked through the drops. Here the mask is defocused and the drop replaces the scene. Drops may touch and merge (v5 forbade it, which capped coverage near 54% and left every level alike);
  coverage is the true union area, and the drop image is less blurred.
* dust: overlapping particles multiply their transmissions. v5 overwrote them, so heavy dust became a uniform
  grey filter that the policy could see through (success rose again with more dust).
* condensation: unchanged model, finer ladder between v5 candidates 2 and 3."""
import cv2
import numpy as np
from lens5 import LensV5, _noise

SEV6 = {
    "raindrop": {k: dict(cover=c, rmed=r) for k, (c, r) in enumerate(
        [(0.22, 8.0), (0.30, 8.5), (0.38, 9.0), (0.46, 9.5), (0.54, 10.0), (0.62, 10.5), (0.25, 8.2), (0.42, 9.2)], 1)},
    "condensation": {k: dict(dens=d, t=t) for k, (d, t) in enumerate(
        [(0.82, 0.27), (0.85, 0.225), (0.865, 0.20), (0.90, 0.16), (0.92, 0.13)], 1)},
    "dust": {k: dict(n=n, a=0.95, rs=4.5) for k, n in enumerate([160, 230, 310, 400, 500, 620, 760, 920, 1100], 1)},
}

# released S1-S3 (fixed 2026-12-08), as candidate indices; conditions are named e.g. raindropR_s1_both
LEVELS = {"raindrop": {1: 7, 2: 8, 3: 5}, "condensation": {1: 1, 2: 3, 3: 4}, "dust": {1: 3, 2: 6, 3: 7}}


class LensV6(LensV5):
    def __init__(self, ctype, sev, seed, H=256, W=256):
        self.ctype, self.H, self.W = ctype, H, W
        self.rng = np.random.default_rng(seed)
        self.p = SEV6[ctype][sev]
        getattr(self, "_init_" + ctype)()

    def _init_raindrop(self):
        rng, H, W, p = self.rng, self.H, self.W, self.p
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        mapx, mapy = xx.copy(), yy.copy()
        M, spec = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        gain, occ = np.ones((H, W), np.float32), np.zeros((H, W), bool)
        for _ in range(5000):
            if occ.mean() >= p["cover"]:
                break
            r = float(np.clip(rng.lognormal(np.log(p["rmed"]), 0.45), 2.0, 30))
            cx, cy = rng.uniform(0, W), rng.uniform(0, H)
            ax, ay = r * rng.uniform(0.85, 1.1), r * rng.uniform(0.95, 1.25)
            x0, x1 = int(max(cx - 1.2 * ax - 2, 0)), int(min(cx + 1.2 * ax + 3, W))
            y0, y1 = int(max(cy - 1.2 * ay - 2, 0)), int(min(cy + 1.2 * ay + 3, H))
            if x1 <= x0 or y1 <= y0:
                continue
            sl = (slice(y0, y1), slice(x0, x1))
            u, v = (xx[sl] - cx) / ax, (yy[sl] - cy) / ay
            ang = np.arctan2(v, u)
            k1, k2, ph = rng.uniform(0, 0.08), rng.uniform(0, 0.05), rng.uniform(0, 6.3)
            rad = 1 + k1 * np.cos(2 * ang + ph) + k2 * np.cos(3 * ang + 2 * ph)
            rr = (u * u + v * v) / (rad * rad)
            # a drop centred inside another one would vanish into it; touching drops merge at their boundary
            if occ[min(int(cy), H - 1), min(int(cx), W - 1)]:
                continue
            new = (rr < 1) & ~occ[sl]
            if not new.any():
                continue
            zoom = rng.uniform(0.12, 0.25)
            mapx[sl][new] = (cx - u * ax / zoom * 0.35)[new]
            mapy[sl][new] = (cy - v * ay / zoom * 0.35 - ay * 2.0)[new]
            np.maximum(M[sl], np.where(rr < 1, np.clip((1 - rr) / 0.25, 0, 1), 0), out=M[sl])
            rim = np.exp(-((1 - np.sqrt(np.clip(rr, 0, 1))) / 0.15) ** 2)
            gain[sl][new] = (1.08 - 0.45 * rim)[new]
            gx, gy = cx - 0.35 * ax, cy - 0.4 * ay
            np.maximum(spec[sl], np.exp(-((xx[sl] - gx) ** 2 + (yy[sl] - gy) ** 2) / (0.09 * r * r + 0.3)) * new, out=spec[sl])
            occ[sl] |= new
        self.cover = float(occ.mean())
        self.mapx, self.mapy = mapx, np.clip(mapy, 0, H - 1)
        self.M, self.gain, self.spec = M[..., None], gain[..., None], spec[..., None]
        self.defocus, self.rblur = 1.0, 0.6 + 0.1 * p["rmed"]

    def _apply_raindrop(self, img):
        f = img.astype(np.float32)
        R = cv2.remap(img, self.mapx, self.mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        R = cv2.GaussianBlur(R, (0, 0), self.rblur) * self.gain + 45 * self.spec
        R = cv2.GaussianBlur(R, (0, 0), self.defocus)
        M = cv2.GaussianBlur(self.M, (0, 0), self.defocus)[..., None]
        return (1 - M) * f + M * R

    def _apply_dust(self, img):  # v5 with brighter scattered light (0.3 rendered the dust almost black)
        return img.astype(np.float32) * (1 - self.occ) + 0.6 * self.occ * self.tint

    def _init_dust(self):
        rng, H, W, p = self.rng, self.H, self.W, self.p
        T = np.ones((H, W), np.float32)  # transmission
        for _ in range(p["n"]):
            r = float(np.clip(rng.lognormal(np.log(p["rs"]), 0.6), 1.0, 20))
            c = (int(rng.uniform(0, W)), int(rng.uniform(0, H)))
            m = np.zeros((H, W), np.float32)
            cv2.ellipse(m, c, (max(1, int(r)), max(1, int(r * rng.uniform(0.6, 1.3)))), rng.uniform(0, 180), 0, 360, 1.0, -1)
            T *= 1 - m * p["a"] * float(rng.uniform(0.75, 1.0))
        for _ in range(p["n"] // 60):
            pts = np.cumsum(rng.normal(0, 3, (12, 2)), 0) + rng.uniform(0, [W, H])
            m = np.zeros((H, W), np.float32)
            cv2.polylines(m, [pts.astype(np.int32)], False, float(rng.uniform(0.4, 0.9)), 1)
            T *= 1 - m
        T *= 1 - 0.12 * p["a"] * _noise(rng, H, W, 64)
        self.occ = cv2.GaussianBlur(np.clip(1 - T, 0, 0.99), (0, 0), 2.8)[..., None]
        self.tint = np.array([150, 140, 125], np.float32)


def make_pair(cond, episode_seed, H=256, W=256, horizon=300):
    fam, sev, cams = cond["type"][:-1], cond["sev"], cond["cams"]
    if cond["type"].endswith("R"):
        sev = LEVELS[fam][sev]
    ident = lambda im: im
    ext = LensV6(fam, sev, episode_seed * 2 + 1, H, W) if cams in ("both", "ext") else ident
    wri = LensV6(fam, sev, episode_seed * 2 + 2, H, W) if cams in ("both", "wrist") else ident
    return ext, wri
