"""results/<model>/*.jsonl -> paper/tab/*.tex. Missing / incomplete cells print as red '--'."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import table, SUITES

W = os.environ.get("LL_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = [("pi05", r"\pifive{}"), ("oft", "OpenVLA-OFT"), ("smolvla", "SmolVLA")]
FAM = [("raindrop", "Raindrop"), ("condensation", "Condensation"), ("dust", "Dust")]
MISS = r"\todo{--}"
# officially reported clean LIBERO averages: openpi README; OpenVLA-OFT combined-suite checkpoint (LIBERO.md); SmolVLA-0.45B paper Table 2 (10 trials/task)
OFFICIAL = {"pi05": 96.85, "oft": 96.8, "smolvla": 87.3}
T = {m: (table(os.path.join(W, "results", m)) if os.path.isdir(os.path.join(W, "results", m)) else {}) for m, _ in MODELS}


def sr(m, c):
    v = T[m].get(c)
    return v["avg"] if v and v["avg"] is not None else None


def cell(x, best=False):
    if x is None:
        return MISS
    s = f"{x:.1f}"
    return r"\textbf{" + s + "}" if best else s


def iq(m, c, k):
    v = T[m].get(c)
    return v["iqa"].get(k) if v else None


os.makedirs(os.path.join(W, "paper", "tab"), exist_ok=True)

# Table 1: severity sweep, both cameras, persistent (rows = family x severity, columns = policies)
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Average success rate (\%) over the four LIBERO suites (2{,}000 episodes per cell) with both cameras contaminated (persistent). Clean lists the officially reported number and our reproduction in the same harness. SSIM: contaminated external view against the clean render (\pifive{} episodes).}",
     r"\label{tab:severity}", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{ll ccc c}", r"\toprule",
     r"Family & Sev. & \pifive{} & OFT & SmolVLA & SSIM \\", r"\midrule"]
L.append(" & ".join(["Clean", "off.", *[(f"{OFFICIAL[m]:g}" if OFFICIAL[m] is not None else "--") for m, _ in MODELS[:3]], ""]) + r" \\")
L.append(" & ".join(["", "ours", *[cell(sr(m, "clean")) for m, _ in MODELS[:3]], "1.00"]) + r" \\")
for f, fname in FAM:
    L.append(r"\midrule")
    for k in (1, 2, 3):
        c = f"{f}_s{k}_both"
        x = iq("pi05", c, "ext_ssim")
        L.append(" & ".join([fname if k == 1 else "", f"S{k}", *[cell(sr(m, c)) for m, _ in MODELS[:3]],
                             f"{x:.2f}" if x is not None else MISS]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(W, "paper", "tab", "severity.tex"), "w").write("\n".join(L) + "\n")

# Table 2: which camera, dynamics, blackout (S3)
L = [r"\begin{table}[t]", r"\centering", r"\caption{Success rate (\%) at S3 by contaminated camera and temporal mode, and with one camera blacked out.}",
     r"\label{tab:camera}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{ll ccc}", r"\toprule",
     r"Policy & Condition & Rain & Cond. & Dust \\", r"\midrule"]
for m, name in MODELS[:2]:
    for j, (suf, lab) in enumerate([("both", "both"), ("ext", "ext.\\ only"), ("wrist", "wrist only"), ("both_dyn", "both, dynamic")]):
        row = [name if j == 0 else "", lab] + [cell(sr(m, f"{f}_s3_{suf}")) for f, _ in FAM]
        L.append(" & ".join(row) + r" \\")
    b1, b2 = sr(m, "blackout_s3_ext"), sr(m, "blackout_s3_wrist")
    L.append(" & ".join(["", "blackout ext.\\,/\\,wrist", r"\multicolumn{3}{c}{" + cell(b1) + " / " + cell(b2) + "}"]) + r" \\")
    if m != "oft":
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(W, "paper", "tab", "camera.tex"), "w").write("\n".join(L) + "\n")

# Table 3: restoration front ends (both cameras, S3 persistent)
L = [r"\begin{table}[t]", r"\centering", r"\caption{Restoration front ends with the policy frozen (S3, both cameras). SR in \%; PSNR (dB) of the external view the policy receives, against the clean render.}",
     r"\label{tab:restore}", r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{ll cccc}", r"\toprule",
     r"Policy & Front end & Clean & Rain & Cond. & Dust \\", r"\midrule"]
for m, name in MODELS[:2]:
    for j, (rn, lab) in enumerate([("", "none"), ("histoformer", "Histoformer"), ("nafnet", "NAFNet-LL")]):
        suf = f"__{rn}" if rn else ""
        conds = ["clean"] + [f"{f}_s3_both" for f, _ in FAM]
        row = [name if j == 0 else "", lab]
        for c in conds:
            s_ = sr(m, c + suf)
            p = iq(m, c + suf, "ext_psnr_r" if rn else "ext_psnr")
            if c == "clean" and not rn:
                p = None
            row.append(cell(s_) + (f"\\,/\\,{p:.1f}" if (p is not None and s_ is not None and p < 99) else ""))
        L.append(" & ".join(row) + r" \\")
    if m == "pi05":
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(W, "paper", "tab", "restore.tex"), "w").write("\n".join(L) + "\n")

# dump numbers for text
for m, _ in MODELS:
    for c, v in sorted(T[m].items()):
        if v["avg"] is not None:
            print(m, c, f"{v['avg']:.1f}", {s: v["row"][s][0] for s in SUITES})
