"""LIBERO-Lens: physically inspired, temporally consistent lens contamination.

Image formation (applied to every rendered camera frame, in the policy's image orientation):
  Dirty-lens model (Gu et al., SIGGRAPH Asia 2009):  I = I0 * a(x) + b(x)
     a = attenuation map of the contaminant layer, b = low-frequency scattered light.
  Adherent raindrops (Roser & Geiger 2009; Qian et al. CVPR 2018):  I = (1-M) * I0 + M * R
     each drop is a small convex lens: R samples a minified, point-inverted view of the
     scene around the drop and is defocused because the drop sits on the lens.
  Condensation: spatially varying transmission t(x) with a scattering veil A and glow blur.
  Smudge (grease): spatially varying scattering blur plus a weak veil.

All maps live in lens (image) coordinates and are drawn once per episode from a seed, so the
contamination stays fixed in the image while the scene / wrist camera moves (persistent mode).
Dynamic mode evolves the maps over the episode (drops accumulate and slide, condensation forms).
"""
import numpy as np
import cv2

TYPES = ["raindrop", "condensation", "dust"]  # smudge merged into condensation (visually alike); _smudge code kept for the pilot
# severity -> parameters; level 0 = clean
SEV = {
    # v4 (released): levels calibrated on pi0.5 with a 400-episode pilot per candidate (official init states 0-9)
    # to span roughly 85-90% / 55-65% / 30% success. Smudge is merged into condensation (pilot levels kept below).
    "raindrop": {1: dict(n=30, r=(8, 20)), 2: dict(n=40, r=(8, 22)), 3: dict(n=58, r=(9, 23)),
                 # "p": photo-matched level (arXiv extension): median coverage / drop count / radius of the RainDrop
                 # photographs (13.8% / 68 / 1.34% of height) -> rendered 13.7% / 58 / 1.68% (search_photo_level.py)
                 "p": dict(n=100, r=(6, 14))},
    "condensation": {1: dict(t=0.2, cov=0.95, floor=0.45), 2: dict(t=0.15, cov=0.95, floor=0.65),
                     3: dict(t=0.12, cov=1.0, floor=0.70)},
    "dust": {1: dict(n=170, r=(3, 12), a=0.8), 2: dict(n=240, r=(4, 13), a=0.85), 3: dict(n=340, r=(4, 14), a=0.89)},
    "smudge": {1: dict(n=7, sig=11.0, veil=0.28, floor=0.5), 2: dict(n=10, sig=16.0, veil=0.35, floor=0.85),
               3: dict(n=12, sig=22.0, veil=0.42, floor=0.95)},
}


def _lowfreq(rng, H, W, scale=8):
    z = rng.random((scale, scale)).astype(np.float32)
    z = cv2.resize(z, (W, H), interpolation=cv2.INTER_CUBIC)
    return (z - z.min()) / (z.max() - z.min() + 1e-6)


class Contamination:
    """One camera's contaminant layer for one episode."""

    def __init__(self, ctype, severity, seed, H=256, W=256, dynamic=False, horizon=300, redraw=False):
        self.ctype, self.sev, self.H, self.W = ctype, severity, H, W
        self.redraw = redraw  # control: draw a fresh layer of the same severity on every frame (not lens-attached)
        self.dynamic, self.horizon = dynamic, max(horizon, 1)
        self.rng = np.random.default_rng(seed)
        self.t = 0
        if severity == 0 or ctype == "clean":
            self.ctype = "clean"
            return
        if ctype == "blackout":  # camera-reliance probe: the view carries no information
            return
        p = SEV[ctype][severity]
        self.p = p
        getattr(self, "_init_" + ctype)(p)
        if self.redraw and ctype == "raindrop":  # bank of independent layers; one is drawn at random for every frame
            self.bank = [(self.mapx, self.mapy, self.M, self.shade)]
            for _ in range(15):
                self._init_raindrop(p)
                self.bank.append((self.mapx, self.mapy, self.M, self.shade))

    # ---------------- raindrops ----------------
    def _init_raindrop(self, p):
        rng, H, W = self.rng, self.H, self.W
        n = p["n"]
        self.drops = []
        for _ in range(n):
            r = rng.uniform(*p["r"])
            self.drops.append(dict(
                cx=rng.uniform(0, W), cy=rng.uniform(0, H), rx=r * rng.uniform(0.8, 1.2), ry=r * rng.uniform(0.8, 1.3),
                birth=rng.uniform(0, 0.8),  # dynamic: fraction of the horizon when the drop lands
                v=rng.uniform(0.0, 0.25) if rng.random() < 0.3 else 0.0,  # sliding speed (px / step)
                zoom=rng.uniform(0.25, 0.45)))
        self.blur_k = 5
        self._build_raindrop(1.0)

    def _build_raindrop(self, frac):
        H, W = self.H, self.W
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        mapx, mapy = xx.copy(), yy.copy()
        M = np.zeros((H, W), np.float32)
        shade = np.ones((H, W), np.float32)
        for d in self.drops:
            if self.dynamic and d["birth"] > frac:
                continue
            cy = d["cy"] + (d["v"] * self.t if self.dynamic else 0.0)
            cy = cy % H
            dx, dy = (xx - d["cx"]) / d["rx"], (yy - cy) / d["ry"]
            rr = dx * dx + dy * dy
            inside = rr < 1.0
            if not inside.any():
                continue
            # convex drop = thick lens: point-inverted, minified view of a wider neighbourhood
            k = 1.0 / d["zoom"]
            sx = d["cx"] - dx * d["rx"] * k * 0.5
            sy = cy - dy * d["ry"] * k * 0.5 - d["ry"] * 1.5  # drop images the region above it
            mapx[inside], mapy[inside] = sx[inside], sy[inside]
            edge = np.clip((1.0 - rr) / 0.35, 0, 1)
            M = np.maximum(M, np.where(inside, edge ** 0.5, 0))
            shade = np.where(inside, np.minimum(shade, 0.6 + 0.4 * edge), shade)
        self.mapx, self.mapy = mapx, np.clip(mapy, 0, H - 1)
        self.M = cv2.GaussianBlur(M, (0, 0), 1.0)[..., None]
        self.shade = shade[..., None]

    def _apply_raindrop(self, img):
        R = cv2.remap(img, self.mapx, self.mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        R = cv2.GaussianBlur(R, (0, 0), 2.0).astype(np.float32) * self.shade  # drop is defocused
        out = (1 - self.M) * img.astype(np.float32) + self.M * R
        return out

    # ---------------- condensation ----------------
    def _init_condensation(self, p):
        rng, H, W = self.rng, self.H, self.W
        cov = _lowfreq(rng, H, W, 5)
        thr = np.quantile(cov, 1 - p["cov"])
        dens = np.clip((cov - thr) / (1 - thr + 1e-6), 0, 1) ** 0.7  # 0 = clear patch, 1 = full fog
        self.dens = cv2.GaussianBlur(dens.astype(np.float32), (0, 0), 6)
        fl = p.get("floor", 0.0)  # S4-S5: fog covers the whole lens at least to this density
        if fl > 0:
            self.dens = fl + (1 - fl) * self.dens
        self.tmin = p["t"]
        self.A = rng.uniform(0.75, 0.9) * 255.0

    def _apply_condensation(self, img):
        g = min(1.0, 0.15 + self.t / (0.6 * self.horizon)) if self.dynamic else 1.0  # fog forms over time
        trans = 1.0 - g * self.dens * (1.0 - self.tmin)
        f = img.astype(np.float32)
        glow = cv2.GaussianBlur(f, (0, 0), 4.0)  # forward scattering by micro-droplets
        mix = g * self.dens[..., None]
        f = (1 - mix) * f + mix * glow
        return f * trans[..., None] + self.A * (1 - trans[..., None])

    # ---------------- dust / dirt ----------------
    def _init_dust(self, p):
        rng, H, W = self.rng, self.H, self.W
        a = np.zeros((H, W), np.float32)
        self.dust_birth = []
        self.layers = []
        for _ in range(p["n"]):
            r = rng.uniform(*p["r"])
            m = np.zeros((H, W), np.float32)
            cv2.ellipse(m, (int(rng.uniform(0, W)), int(rng.uniform(0, H))), (int(r), int(r * rng.uniform(0.6, 1.4))),
                        rng.uniform(0, 180), 0, 360, 1.0, -1)
            self.layers.append(m * rng.uniform(0.6, 1.0) * p["a"])
            self.dust_birth.append(rng.uniform(0, 0.8))
        self.layers = np.stack(self.layers)
        self.dust_birth = np.array(self.dust_birth)
        self.tint = np.array([rng.uniform(60, 90), rng.uniform(70, 100), rng.uniform(80, 110)], np.float32)  # brownish
        self._build_dust(1.0)

    def _build_dust(self, frac):
        sel = self.layers[self.dust_birth <= frac] if self.dynamic else self.layers
        occ = np.clip(sel.sum(0), 0, 0.95) if len(sel) else np.zeros((self.H, self.W), np.float32)
        occ = cv2.GaussianBlur(occ, (0, 0), 2.5)  # out-of-focus on the lens
        self.att = (1 - occ)[..., None]  # a(x)
        self.scat = (occ * 0.25)[..., None] * self.tint  # b(x): light scattered by the particles

    def _apply_dust(self, img):
        return img.astype(np.float32) * self.att + self.scat

    # ---------------- smudge / grease ----------------
    def _init_smudge(self, p):
        rng, H, W = self.rng, self.H, self.W
        m = np.zeros((H, W), np.float32)
        for _ in range(p["n"]):
            cx, cy = rng.uniform(0.15, 0.85) * W, rng.uniform(0.15, 0.85) * H
            sx, sy = rng.uniform(0.15, 0.35) * W, rng.uniform(0.1, 0.3) * H
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            m = np.maximum(m, np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2)))
        streak = _lowfreq(rng, H, W, 16)
        self.sm = np.clip(m * (0.6 + 0.4 * streak), 0, 1)[..., None]
        fl = p.get("floor", 0.0)  # S4-S5: grease film over the whole lens
        if fl > 0:
            self.sm = fl + (1 - fl) * self.sm
        self.sig, self.veil = p["sig"], p["veil"]

    def _apply_smudge(self, img):
        g = min(1.0, 0.2 + self.t / (0.6 * self.horizon)) if self.dynamic else 1.0
        f = img.astype(np.float32)
        b = cv2.GaussianBlur(f, (0, 0), self.sig)
        s = g * self.sm
        return (1 - s) * f + s * b + s * self.veil * 255.0

    # ---------------- API ----------------
    def __call__(self, img):
        """img: HxWx3 uint8 in policy orientation. Returns contaminated uint8; advances time by one frame."""
        if self.ctype == "clean":
            self.t += 1
            return img
        if self.dynamic and self.ctype in ("raindrop", "dust"):
            frac = self.t / self.horizon
            if self.ctype == "raindrop" and (self.t % 5 == 0):
                self._build_raindrop(frac)
            if self.ctype == "dust" and (self.t % 10 == 0):
                self._build_dust(frac)
        if self.ctype == "blackout":
            self.t += 1
            return np.zeros_like(img)
        if self.redraw and self.t > 0 and self.ctype == "raindrop":
            self.mapx, self.mapy, self.M, self.shade = self.bank[int(self.rng.integers(len(self.bank)))]
        out = getattr(self, "_apply_" + self.ctype)(img)
        self.t += 1
        return np.clip(out, 0, 255).astype(np.uint8)


def make_pair(cond, episode_seed, H=256, W=256, horizon=300):
    """cond: dict(type, sev, cams in {'both','ext','wrist'}, dynamic). Returns (ext_fn, wrist_fn)."""
    if cond["type"].endswith("5"):  # v5 prototype layers (lens5.py); v4 below is unchanged
        import lens5
        return lens5.make_pair(cond, episode_seed, H, W, horizon)
    if cond["type"][-1] in "6R":  # recalibrated v5 layers (lens6.py): 6 = calibration candidate, R = released S1-S3
        import lens6
        return lens6.make_pair(cond, episode_seed, H, W, horizon)
    c = cond
    dyn, rd = c.get("dynamic", False), c.get("redraw", False)
    horizon = max(1, int(round(horizon * c.get("hfrac", 1.0))))  # dynh: the layer completes within half the step budget
    se = c["sev_ext"] if "sev_ext" in c else (c["sev"] if c["cams"] in ("both", "ext") else 0)
    sw = c["sev_wri"] if "sev_wri" in c else (c["sev"] if c["cams"] in ("both", "wrist") else 0)
    ext = Contamination(c["type"], se, episode_seed * 2 + 1, H, W, dyn, horizon, rd)
    wri = Contamination(c["type"], sw, episode_seed * 2 + 2, H, W, dyn, horizon, rd)
    return ext, wri


def parse_cond(name):
    """'clean' or '<type>_s<k>_<cams>[_dyn|_dynh|_rf]' e.g. raindrop_s2_both, dust_s3_wrist_dyn, raindrop_sp_both
    (photo-matched level), or '<type>_e<i>w<j>' (independent severities i, j in 0-3 on the external and wrist camera)."""
    if name == "clean":
        return dict(type="clean", sev=0, cams="both", dynamic=False)
    parts = name.split("_")
    if parts[1][0] == "e" and "w" in parts[1]:
        i, j = parts[1][1:].split("w")
        return dict(type=parts[0], sev=max(int(i), int(j)), sev_ext=int(i), sev_wri=int(j), cams="both", dynamic=False, redraw=False)
    k = parts[1][1:]
    sfx = parts[3] if len(parts) > 3 else ""
    d = dict(type=parts[0], sev=int(k) if k.isdigit() else k, cams=parts[2], dynamic=sfx in ("dyn", "dynh"), redraw=sfx == "rf")
    if sfx == "dynh":
        d["hfrac"] = 0.5
    return d
