"""Figure: thin-vessel definition at two resolutions (schematic) and sensitivity of the
fusion differences to the radius threshold r (FKO_ince differences.csv).

usage: python thin_radius_fig.py OUT_STEM [RETA.csv] [FIVES.csv] [FIVES1024.csv]
Missing files are skipped (preview).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
BLUE, RED, PURPLE = "#257de0", "#ec4647", "#6a4ce2"
THICK, THIN = "#c9ced6", "#008a17"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def thin_mask(vessel, radius):
    """Same rule as the notebooks: thick = inside the inscribed disc of a pixel with distance > radius."""
    distance = ndi.distance_transform_edt(vessel)
    core = distance > radius
    thick = np.zeros_like(vessel)
    for y, x in zip(*np.nonzero(core)):
        d = distance[y, x]
        r = int(np.ceil(d))
        y0, y1, x0, x1 = max(0, y - r), min(vessel.shape[0], y + r + 1), max(0, x - r), min(vessel.shape[1], x + r + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        thick[y0:y1, x0:x1] |= (yy - y) ** 2 + (xx - x) ** 2 < d ** 2
    return vessel & ~thick


def tapered_vessel(scale, length=128, height=12, r0=5.5, r1=0.6):
    """Vessel whose radius falls from r0 to r1 (in 1024-pixel units), sampled at `scale` pixels per unit."""
    w, h = length * scale, height * scale
    x = (np.arange(w) + .5) / scale
    y = (np.arange(h) + .5) / scale - height / 2
    radius = r0 + (r1 - r0) * x / length
    return np.abs(y)[:, None] <= radius[None, :]


def draw_strip(ax, vessel, thin, scale, y0, label):
    rgb = np.ones(vessel.shape + (3,))
    rgb[vessel] = matplotlib.colors.to_rgb(THICK)
    rgb[thin] = matplotlib.colors.to_rgb(THIN)
    h, w = vessel.shape
    ax.imshow(rgb, extent=(0, w / scale, y0, y0 + h / scale), interpolation="nearest", origin="lower")
    ax.text(-2.5, y0 + h / scale / 2, label, ha="right", va="center", color=INK, fontsize=8.5)


def schematic(ax):
    rows = [(1, 2, "$1024^2$, $r = 2$"), (2, 2, "$2048^2$, $r = 2$"), (2, 4, "$2048^2$, $r = 4$")]
    for i, (scale, r, label) in enumerate(rows):
        vessel = tapered_vessel(scale)
        draw_strip(ax, vessel, thin_mask(vessel, r), scale, 28 - 14 * i, label)
    ax.set_xlim(-0.5, 128.5)
    ax.set_ylim(-1, 41)
    ax.set_xticks([0, 32, 64, 96, 128])
    ax.set_xlabel("position along the vessel (pixels at $1024^2$)")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    handles = [matplotlib.patches.Patch(color=THIN, label="thin"), matplotlib.patches.Patch(color=THICK, label="thick")]
    ax.legend(handles=handles, loc="lower right", frameon=False, ncol=2, bbox_to_anchor=(1.0, 0.98))
    ax.set_title("(a) Which pixels count as thin", loc="left", fontsize=9, color=INK)


SERIES = [("RETA", "RETA ($1024^2$)", BLUE, "o", "-", 1.0, -0.06),
          ("FIVES", "FIVES ($2048^2$)", RED, "s", "--", 0.5, 0.0),
          ("FIVES1024", "FIVES ($1024^2$)", PURPLE, "^", ":", 1.0, 0.06)]


def sensitivity(ax, tables, code, title, backbone="unet"):
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(2, color=GRID, lw=6, zorder=0)
    ax.text(2.12, 0.02, "$r_t=2$ at $1024^2$\n$= r_t=4$ at $2048^2$", transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", fontsize=7, color=MUTED)
    for key, label, color, marker, style, unit, dx in SERIES:
        if key not in tables:
            continue
        t = tables[key]
        t = t[(t.backbone == backbone) & (t.code == code)].sort_values("radius")
        x = t.radius.to_numpy() * unit + dx
        y = t.mean_delta.to_numpy()
        err = np.vstack([y - t.ci_low.to_numpy(), t.ci_high.to_numpy() - y])
        sig = t.p_holm.to_numpy() < .05
        ax.plot(x, y, color=color, lw=1.8, ls=style, zorder=3)
        ax.errorbar(x, y, yerr=err, fmt="none", ecolor=color, capsize=2.5, elinewidth=1, zorder=3)
        ax.scatter(x[sig], y[sig], s=70, marker=marker, color=color, edgecolor="white", linewidth=1.2, zorder=4)
        ax.scatter(x[~sig], y[~sig], s=70, marker=marker, facecolor="white", edgecolor=color, linewidth=1.6, zorder=4)
    ax.set_xticks([0.5, 1, 1.5, 2, 3, 4])
    ax.set_xticklabels(["0.5", "1", "1.5", "2", "3", "4"])
    ax.set_xlabel("radius threshold in $1024^2$ pixels")
    ax.set_ylabel("thin-skeleton recall difference (points)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=9, color=INK)


def main():
    stem = Path(sys.argv[1])
    tables = {}
    for key, path in zip(("RETA", "FIVES", "FIVES1024"), sys.argv[2:]):
        if path and Path(path).exists():
            tables[key] = pd.read_csv(path)
    fig = plt.figure(figsize=(7.2, 5.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[0.75, 1.25], hspace=0.6, wspace=0.32)
    schematic(fig.add_subplot(grid[0, :]))
    a = fig.add_subplot(grid[1, 0])
    b = fig.add_subplot(grid[1, 1], sharey=a)
    sensitivity(a, tables, "P1", "(b) Fusion ($w=0$) minus average")
    sensitivity(b, tables, "P3", "(c) Fusion ($w=0$) minus full")
    b.set_ylabel("")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, ls=st, lw=1.8, marker=m, markersize=8, markeredgecolor="white", label=l)
               for k, l, c, m, st, _, _ in SERIES if k in tables]
    handles.append(Line2D([], [], ls="none", marker="o", markersize=8, markerfacecolor="white",
                          markeredgecolor=MUTED, label="not significant (Holm)"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, -0.01),
               handlelength=2.6, columnspacing=1.4)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.95, bottom=0.14)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), dpi=600)
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    print("yazıldı:", stem)


if __name__ == "__main__":
    main()
