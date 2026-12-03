"""Restoration server: POST a .npy uint8 batch (N,H,W,3) -> restored .npy uint8 batch.
Models: histoformer (official all-weather weights net_g_best.pth, Sun et al. ECCV 2024; arch from the
official repo), nafnet (NAFNet-width32 trained on LIBERO-Lens pairs by train_restorer.py)."""
import argparse, io, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "archs"))

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="histoformer")
ap.add_argument("--weights", required=True)
ap.add_argument("--port", type=int, default=9000)
args = ap.parse_args()

if args.model == "histoformer":
    from histoformer_arch import Histoformer
    net = Histoformer(inp_channels=3, out_channels=3, dim=36, num_blocks=[4, 4, 6, 8], num_refinement_blocks=4,
                      heads=[1, 2, 4, 8], ffn_expansion_factor=2.667, bias=False, LayerNorm_type="WithBias",
                      dual_pixel_task=False)
    sd = torch.load(args.weights, map_location="cpu")
    net.load_state_dict(sd["params"])
    factor = 8
elif args.model == "nafnet":
    from NAFNet_arch import NAFNet
    net = NAFNet(img_channel=3, width=32, middle_blk_num=1, enc_blk_nums=[1, 1, 1, 28], dec_blk_nums=[1, 1, 1, 1])
    sd = torch.load(args.weights, map_location="cpu")
    net.load_state_dict(sd["params"] if "params" in sd else sd)
    factor = 16
net = net.cuda().eval()
lock = threading.Lock()


@torch.no_grad()
def restore(x):
    t = torch.from_numpy(x).cuda().permute(0, 3, 1, 2).float() / 255.0
    h, w = t.shape[2:]
    H, W = (h + factor - 1) // factor * factor, (w + factor - 1) // factor * factor
    t = F.pad(t, (0, W - w, 0, H - h), "reflect")
    with lock:
        y = net(t)
    y = torch.clamp(y[:, :, :h, :w], 0, 1)
    return (y * 255.0).round().byte().permute(0, 2, 3, 1).cpu().numpy()


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers["Content-Length"])
        x = np.load(io.BytesIO(self.rfile.read(n)))
        buf = io.BytesIO()
        np.save(buf, restore(x))
        b = buf.getvalue()
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


print(f"restore server {args.model} on {args.port}", flush=True)
ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()
