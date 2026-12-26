"""Prototype v5 lens layers (gallery only; the benchmark uses lens.py v4).
Changes against v4, all motivated by real lens photographs:
* raindrop: many small drops with a log-normal radius distribution, slightly irregular outlines, strong
  minification (a drop images a wide field), brighter interior, thin dark rim from total internal
  reflection, a specular glint, and defocus of the whole drop layer because a robot camera focuses on
  the scene, not on its own lens.
* condensation: a micro-droplet veil whose airlight is the scene's own blurred light (fog is not pure
  white), fine droplet texture, denser towards the lens rim, soft clear patches.
* dust: many small, semi-transparent, defocused particles plus a few fibres; dirty-lens model
  I = I0 * a + b with low-frequency attenuation a and additive scattering b (Gu et al. 2009)."""
import numpy as np
import cv2

SEV5 = {  # candidate ladder for calibration on pi0.5; index 1 (mild) .. 6 (heavy)
    "raindrop": {k: dict(cover=c, rmed=r) for k, (c, r) in enumerate(
        [(0.45, 12.0), (0.50, 15.0), (0.54, 18.0), (0.57, 22.0), (0.60, 26.0), (0.62, 30.0)], 1)},
    "condensation": {k: dict(dens=d, t=t) for k, (d, t) in enumerate(
        [(0.80, 0.30), (0.88, 0.18), (0.94, 0.10), (0.97, 0.06), (1.00, 0.03), (1.00, 0.015)], 1)},
    "dust": {k: dict(n=n, a=a, rs=r) for k, (n, a, r) in enumerate(
        [(120, 0.95, 7.0), (180, 0.95, 8.0), (250, 0.95, 9.0), (330, 0.95, 10.0), (420, 0.95, 11.0), (520, 0.95, 12.0)], 1)},
}


def _noise(rng, H, W, scale):
    g = rng.standard_normal((max(2, H // scale), max(2, W // scale))).astype(np.float32)
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)
    g = (g - g.min()) / (g.max() - g.min() + 1e-6)
    return g


class LensV5:
    def __init__(self, ctype, sev, seed, H=256, W=256):
        self.ctype, self.H, self.W = ctype, H, W
        self.rng = np.random.default_rng(seed)
        self.p = SEV5[ctype][sev]
        getattr(self, "_init_" + ctype)()

    # ---------------- raindrops ----------------
    def _init_raindrop(self):
        rng, H, W, p = self.rng, self.H, self.W, self.p
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        mapx, mapy = xx.copy(), yy.copy()
        M = np.zeros((H, W), np.float32)
        gain = np.ones((H, W), np.float32)
        spec = np.zeros((H, W), np.float32)
        area, fails = 0.0, 0
        occ = np.zeros((H, W), bool)
        while area < p["cover"] * H * W and fails < 4000:
            r = float(np.clip(rng.lognormal(np.log(p["rmed"]), 0.45), 1.5, 30))
            if fails > 1500:
                r = min(r, p["rmed"] * 0.6)  # fill remaining gaps with small drops
            cx, cy = rng.uniform(0, W), rng.uniform(0, H)
            ax, ay = r * rng.uniform(0.85, 1.1), r * rng.uniform(0.95, 1.25)
            x0, x1 = int(max(cx - ax - 2, 0)), int(min(cx + ax + 3, W))
            y0, y1 = int(max(cy - ay - 2, 0)), int(min(cy + ay + 3, H))
            if x1 <= x0 or y1 <= y0:
                continue
            sx, sy = xx[y0:y1, x0:x1], yy[y0:y1, x0:x1]
            u, v = (sx - cx) / ax, (sy - cy) / ay
            ang = np.arctan2(v, u)
            k1, k2, ph = rng.uniform(0, 0.08), rng.uniform(0, 0.05), rng.uniform(0, 6.3)
            rad = 1 + k1 * np.cos(2 * ang + ph) + k2 * np.cos(3 * ang + 2 * ph)  # irregular outline
            rr = (u * u + v * v) / (rad * rad)
            inside = rr < 1
            if not inside.any():
                continue
            if (occ[y0:y1, x0:x1] & (rr < 1.25)).any():  # drops never overlap (a merged drop would be one bigger drop)
                fails += 1
                continue
            occ[y0:y1, x0:x1] |= inside
            zoom = rng.uniform(0.12, 0.25)  # a drop images a wide field, strongly minified and inverted
            srcx = cx - u * ax / zoom * 0.35
            srcy = cy - v * ay / zoom * 0.35 - ay * 2.0
            sub_mx, sub_my = mapx[y0:y1, x0:x1], mapy[y0:y1, x0:x1]
            sub_mx[inside], sub_my[inside] = srcx[inside], srcy[inside]
            edge = np.clip((1 - rr) / 0.25, 0, 1)
            m = M[y0:y1, x0:x1]
            np.maximum(m, np.where(inside, edge, 0), out=m)
            g = gain[y0:y1, x0:x1]
            rim = np.exp(-((1 - np.sqrt(np.clip(rr, 0, 1))) / 0.15) ** 2)  # thin dark rim (total internal reflection)
            g[inside] = np.minimum(g, 1.08 - 0.45 * rim)[inside]
            gx, gy = cx - 0.35 * ax, cy - 0.4 * ay  # specular glint
            sp = spec[y0:y1, x0:x1]
            np.maximum(sp, np.exp(-(((sx - gx) ** 2 + (sy - gy) ** 2) / (0.09 * r * r + 0.3))) * inside, out=sp)
            area += np.pi * ax * ay
        self.mapx, self.mapy = mapx, np.clip(mapy, 0, H - 1)
        self.M, self.gain, self.spec = M[..., None], gain[..., None], spec[..., None]
        self.defocus = 1.0
        self.rblur = 0.6 + 0.25 * p["rmed"]  # a large drop images the scene strongly out of focus

    def _apply_raindrop(self, img):
        f = img.astype(np.float32)
        R = cv2.remap(img, self.mapx, self.mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        R = cv2.GaussianBlur(R, (0, 0), self.rblur) * self.gain + 45 * self.spec
        layer = self.M * (R - f)  # drop contribution
        layer = cv2.GaussianBlur(layer, (0, 0), self.defocus)  # the camera focuses on the scene: drops are defocused
        return f + layer

    # ---------------- condensation ----------------
    def _init_condensation(self):
        rng, H, W, p = self.rng, self.H, self.W, self.p
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        rim = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 1.414
        low = _noise(rng, H, W, 48)
        clear = np.clip((low - 0.72) / 0.2, 0, 1)  # soft clear patches
        dens = p["dens"] * (0.75 + 0.35 * rim) * (1 - 0.7 * clear)
        fine = _noise(rng, H, W, 2)  # micro-droplet texture
        self.dens = np.clip(dens * (0.85 + 0.3 * fine), 0, 1)[..., None]
        self.tmin = p["t"]

    def _apply_condensation(self, img):
        f = img.astype(np.float32)
        glow = cv2.GaussianBlur(f, (0, 0), 6.0)
        air = 0.5 * (cv2.GaussianBlur(f, (0, 0), 40.0) * 1.15 + 25) + 0.5 * (f.mean((0, 1)) * 0.6 + 110)  # airlight from the scene's own light
        t = 1 - self.dens * (1 - self.tmin)
        scat = (1 - self.dens) * f + self.dens * glow
        return scat * t + np.clip(air, 0, 255) * (1 - t)

    # ---------------- dust ----------------
    def _init_dust(self):
        rng, H, W, p = self.rng, self.H, self.W, self.p
        occ = np.zeros((H, W), np.float32)
        for _ in range(p["n"]):
            r = float(np.clip(rng.lognormal(np.log(p.get("rs", 3.5)), 0.6), 1.0, 20))
            c = (int(rng.uniform(0, W)), int(rng.uniform(0, H)))
            cv2.ellipse(occ, c, (max(1, int(r)), max(1, int(r * rng.uniform(0.6, 1.3)))), rng.uniform(0, 180), 0, 360,
                        float(rng.uniform(0.75, 1.0)), -1)
        for _ in range(int(p["n"] / 60)):  # fibres
            pts = np.cumsum(rng.normal(0, 3, (12, 2)), 0) + rng.uniform(0, [W, H])
            cv2.polylines(occ, [pts.astype(np.int32)], False, float(rng.uniform(0.4, 0.9)), 1)
        smear = _noise(rng, H, W, 64)
        occ = np.clip(occ * p["a"] + 0.12 * p["a"] * smear, 0, 0.97)
        self.occ = cv2.GaussianBlur(occ, (0, 0), 2.8)[..., None]  # particles far outside the focal plane
        self.tint = np.array([150, 140, 125], np.float32)  # greyish-brown scattered light

    def _apply_dust(self, img):
        f = img.astype(np.float32)
        a = 1 - self.occ
        b = 0.3 * self.occ * self.tint  # light scattered by the particles
        return f * a + b

    def __call__(self, img):
        return np.clip(getattr(self, "_apply_" + self.ctype)(img), 0, 255).astype(np.uint8)


def make_pair(cond, episode_seed, H=256, W=256, horizon=300):
    """v5 families are named '<family>5', e.g. raindrop5_s3_both (persistent only)."""
    fam, sev, cams = cond["type"][:-1], cond["sev"], cond["cams"]
    ident = lambda im: im
    ext = LensV5(fam, sev, episode_seed * 2 + 1, H, W) if cams in ("both", "ext") else ident
    wri = LensV5(fam, sev, episode_seed * 2 + 2, H, W) if cams in ("both", "wrist") else ident
    return ext, wri
