"""Image-quality bookkeeping (PSNR / SSIM against the clean render of the same frame) and the
client side of the restoration server."""
import io
import urllib.request

import cv2
import numpy as np


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 100.0 if mse < 1e-10 else 10 * np.log10(255.0 ** 2 / mse)


def ssim(a, b):
    """Wang et al. 2004 SSIM on the luma channel, 11x11 Gaussian window, sigma 1.5."""
    def y(x):
        return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float64)
    x, z = y(a), y(b)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda m: cv2.GaussianBlur(m, (11, 11), 1.5)
    mx, mz = g(x), g(z)
    sx, sz, sxz = g(x * x) - mx ** 2, g(z * z) - mz ** 2, g(x * z) - mx * mz
    m = ((2 * mx * mz + C1) * (2 * sxz + C2)) / ((mx ** 2 + mz ** 2 + C1) * (sx + sz + C2))
    return float(m[5:-5, 5:-5].mean())


class Meter:
    def __init__(self):
        self.v = {k: [] for k in ("ext_psnr", "ext_ssim", "ext_psnr_r", "ext_ssim_r",
                                  "wri_psnr", "wri_ssim", "wri_psnr_r", "wri_ssim_r")}
        self.n = 0

    def add(self, e0, e, er, w0, w, wr):
        self.n += 1
        if self.n % 4 != 1:  # every 4th policy query is enough for a per-episode mean
            return
        self.v["ext_psnr"].append(psnr(e, e0)); self.v["ext_ssim"].append(ssim(e, e0))
        self.v["wri_psnr"].append(psnr(w, w0)); self.v["wri_ssim"].append(ssim(w, w0))
        if er is not e:
            self.v["ext_psnr_r"].append(psnr(er, e0)); self.v["ext_ssim_r"].append(ssim(er, e0))
        if wr is not w:
            self.v["wri_psnr_r"].append(psnr(wr, w0)); self.v["wri_ssim_r"].append(ssim(wr, w0))

    def summary(self):
        return {k: round(float(np.mean(v)), 4) for k, v in self.v.items() if v}


class Restorer:
    """POSTs the two uint8 frames to restore_server.py; contaminated cameras only."""

    def __init__(self, url):
        self.url = url

    def __call__(self, ext, wri, do_ext, do_wri):
        imgs = [x for x, d in ((ext, do_ext), (wri, do_wri)) if d]
        if not imgs:
            return ext, wri
        buf = io.BytesIO()
        np.save(buf, np.stack(imgs))
        req = urllib.request.Request(self.url, data=buf.getvalue(), headers={"Content-Type": "application/octet-stream"})
        out = np.load(io.BytesIO(urllib.request.urlopen(req, timeout=120).read()))
        i = 0
        if do_ext:
            ext = out[i]; i += 1
        if do_wri:
            wri = out[i]
        return ext, wri
