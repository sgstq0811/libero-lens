"""Train NAFNet-width32 (official arch) to remove LIBERO-Lens contamination.
Clean frames: the LIBERO demonstrations the policies were fine-tuned on (openpi LeRobot export
physical-intelligence/libero, agent + wrist views, already in policy orientation). Contamination:
lens.py with random type / severity / seed / dynamic time, drawn on the fly. Loss: PSNR loss
(NAFNet official), AdamW 1e-3 cosine, batch 16, 256x256 full frames."""
import argparse, glob, io, os, random, sys, time

import numpy as np
import pandas as pd
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "archs"))
import lens  # noqa: E402
from NAFNet_arch import NAFNet  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--iters", type=int, default=40000)
ap.add_argument("--stride", type=int, default=10)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--types", default="")  # comma list of families to train on (default: all); used for the held-out-family test
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)


def load_frames():
    cache = os.path.join(args.out, f"frames_s{args.stride}.npy")
    if os.path.exists(cache):
        return np.load(cache, mmap_mode="r")
    files = sorted(glob.glob(os.path.join(args.data, "data", "chunk-*", "*.parquet")))
    out = []
    for i, f in enumerate(files):
        df = pd.read_parquet(f, columns=["image", "wrist_image"])
        for j in range(0, len(df), args.stride):
            for col in ("image", "wrist_image"):
                v = df[col].iloc[j]
                b = v["bytes"] if isinstance(v, dict) else v
                out.append(np.asarray(Image.open(io.BytesIO(b)).convert("RGB")))
        if i % 100 == 0:
            print(f"read {i}/{len(files)} episodes, {len(out)} frames", flush=True)
    arr = np.stack(out)
    np.save(cache, arr)
    return arr


TYPES = args.types.split(",") if args.types else lens.TYPES
frames = load_frames()
print("frames", frames.shape, flush=True)
H, W = frames.shape[1:3]


def sample_pair(rng):
    x = np.array(frames[rng.integers(len(frames))])
    ctype = TYPES[rng.integers(len(TYPES))]
    sev = int(rng.integers(1, 4))
    dyn = bool(rng.random() < 0.5)
    c = lens.Contamination(ctype, sev, int(rng.integers(1 << 31)) | (1 << 31), H, W, dynamic=dyn, horizon=300)
    if dyn:
        c.t = int(rng.integers(0, 300))
        if ctype == "raindrop":
            c._build_raindrop(c.t / 300)
        if ctype == "dust":
            c._build_dust(c.t / 300)
    y = c(x)
    if rng.random() < 0.5:
        x, y = x[:, ::-1], y[:, ::-1]
    return y, x


class DS(torch.utils.data.IterableDataset):
    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng((wi.id if wi else 0) + 1000 * int(time.time()))
        while True:
            y, x = sample_pair(rng)
            yield torch.from_numpy(np.ascontiguousarray(y)).permute(2, 0, 1).float() / 255, \
                torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float() / 255


dl = torch.utils.data.DataLoader(DS(), batch_size=args.bs, num_workers=12)
net = NAFNet(img_channel=3, width=32, middle_blk_num=1, enc_blk_nums=[1, 1, 1, 28], dec_blk_nums=[1, 1, 1, 1]).cuda()
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.0, betas=(0.9, 0.9))
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters, eta_min=1e-7)
it, t0 = 0, time.time()
for y, x in dl:
    y, x = y.cuda(non_blocking=True), x.cuda(non_blocking=True)
    pred = net(y)
    loss = 10 * torch.log10(((pred - x) ** 2).mean((1, 2, 3)) + 1e-8).mean()  # PSNR loss (NAFNet)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.01 * 100)
    opt.step()
    sched.step()
    it += 1
    if it % 200 == 0:
        print(f"it {it} psnr {-loss.item():.2f} {time.time() - t0:.0f}s", flush=True)
    if it % 5000 == 0 or it == args.iters:
        torch.save({"params": net.state_dict(), "iter": it}, os.path.join(args.out, "nafnet_ll.pth"))
    if it >= args.iters:
        break
print("TRAIN_DONE", flush=True)
