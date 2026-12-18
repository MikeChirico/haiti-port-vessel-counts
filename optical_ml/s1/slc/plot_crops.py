"""Plot one crop per orbit group with the dock zone outlined (position check). Usage: plot_crops.py out.png"""
import glob, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from pathlib import Path
gs = sorted((Path(__file__).parent / "crops").iterdir())
fig, ax = plt.subplots(2, 3, figsize=(17, 10))
for a, g in zip(ax.ravel(), gs):
    fs = sorted(g.glob("*.npz")); z = np.load(fs[-1]); db = 20 * np.log10(np.maximum(z["amp"], 1))
    a.imshow(db, cmap="gray", vmin=np.percentile(db, 5), vmax=np.percentile(db, 99.7), aspect=14 / 3.7)
    a.contour(z["dock"], [.5], colors="orange", linewidths=1); a.set_title(f"{g.name} {fs[-1].stem}")
plt.tight_layout(); plt.savefig(sys.argv[1], dpi=65)
