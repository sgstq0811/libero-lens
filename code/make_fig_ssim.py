"""Fig (Q3): success rate vs SSIM of the external view the policy receives.
Colour = contamination family, marker = camera assignment / mode, filled = pi0.5, hollow = OpenVLA-OFT."""
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import table

W = sys.argv[1]
COL = {"raindrop": "#1f77b4", "condensation": "#9467bd", "dust": "#8c564b", "blackout": "#444444", "clean": "#000000"}
SHAPE = {"both": "o", "ext": "^", "wrist": "v", "both_dyn": "s", "blackout": "X", "clean": "*"}
POL = [("pi05", True, r"$\pi_{0.5}$"), ("oft", False, "OpenVLA-OFT")]


def kind(c):
    if c == "clean":
        return "clean", "clean"
    fam = c.split("_")[0]
    if fam == "blackout":
        return "blackout", "blackout"
    return fam, c.split("_", 2)[2]  # both / ext / wrist / both_dyn


fig, ax = plt.subplots(figsize=(3.5, 2.7), dpi=300)
for m, filled, _ in POL:
    d = os.path.join(W, "results", m)
    if not os.path.isdir(d):
        continue
    for c, v in table(d).items():
        if v["avg"] is None or "__" in c:
            continue
        fam, mode = kind(c)
        s = v["iqa"].get("ext_ssim", 1.0)
        col = COL[fam]
        ax.scatter(s, v["avg"], marker=SHAPE[mode], s=34 if mode == "clean" else 20,
                   facecolors=col if filled else "white", edgecolors=col, linewidths=0.9, zorder=3)
h = [Line2D([], [], ls="", marker="o", color=COL[f], ms=4, label=f.capitalize()) for f in ("raindrop", "condensation", "dust")]
h += [Line2D([], [], ls="", marker=SHAPE[k], color="k", mfc="none", ms=4, label=l) for k, l in
      [("both", "both cams"), ("ext", "ext. only"), ("wrist", "wrist only"), ("both_dyn", "dynamic"), ("blackout", "blackout"), ("clean", "clean")]]
h += [Line2D([], [], ls="", marker="o", color="k", ms=4, label=r"$\pi_{0.5}$ (filled)"),
      Line2D([], [], ls="", marker="o", color="k", mfc="white", ms=4, label="OFT (hollow)")]
ax.legend(handles=h, fontsize=4.6, ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0), handletextpad=0.3, columnspacing=0.8)
ax.set_xlabel("SSIM of the external view fed to the policy", fontsize=7)
ax.set_ylabel("Success rate (%)", fontsize=7)
ax.set_xlim(-0.03, 1.05); ax.set_ylim(-3, 100)
ax.tick_params(labelsize=6); ax.grid(alpha=0.3, lw=0.4)
plt.tight_layout()
plt.savefig(os.path.join(W, "paper", "fig", "ssim_sr.pdf"))
plt.savefig(os.path.join(W, "paper", "fig", "ssim_sr_preview.png"), dpi=200)
