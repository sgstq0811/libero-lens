import numpy as np, sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lens import Contamination, TYPES
V = sys.argv[1]
d = np.load(V + "frames_libero_spatial_0_clean_70.npz")
ext, wri = d["img0"], d["wri0"]
names = {"raindrop": "Raindrop", "condensation": "Condensation", "dust": "Dust"}
fig, ax = plt.subplots(len(TYPES), 8, figsize=(16, 2.1 * len(TYPES)), dpi=150)
for i, t in enumerate(TYPES):
    for j, (cam, im, sd) in enumerate([("External", ext, 11), ("Wrist", wri, 12)]):
        ax[i, 4 * j].imshow(im)
        for s in (1, 2, 3):
            ax[i, 4 * j + s].imshow(Contamination(t, s, seed=sd + 100 * i)(im))
            if i == 0:
                ax[i, 4 * j + s].set_title(f"{cam} S{s}", fontsize=14)
        if i == 0:
            ax[i, 4 * j].set_title(f"{cam} clean", fontsize=14)
    ax[i, 0].set_ylabel(names[t], fontsize=15)
for a in ax.flat:
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(False)
plt.subplots_adjust(wspace=0.03, hspace=0.03, left=0.03, right=0.995, top=0.95, bottom=0.005)
out = sys.argv[2]
plt.savefig(out + ".pdf"); plt.savefig(out + ".png", dpi=150)
