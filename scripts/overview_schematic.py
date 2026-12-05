"""Schematic (illustrative) overview of the method: synthetic retina, two passes, fusion head, outcome.

The vessel tree is synthetic and only illustrates the qualitative behaviour reported in the paper.
Usage: python schematic.py OUT_STEM
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Patch
from matplotlib.lines import Line2D

plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
                     "font.family": "DejaVu Sans"})
INK, MUTED, RED, BLUE, GREEN = "#1f1f1f", "#6b6b6b", "#d93a3a", "#257de0", "#2f9e5b"
VESSEL = "#7a1616"
FUNDUS_IN, FUNDUS_OUT = "#e9824f", "#a8381c"


# ---------------------------------------------------------------- synthetic vessel tree
def grow(rng, x, y, angle, length, width, depth, out):
    if depth == 0 or width < .35:
        return
    n = 12
    pts = [(x, y)]
    a = angle
    for _ in range(n):
        a += rng.normal(0, .07)
        x += np.cos(a) * length / n
        y += np.sin(a) * length / n
        pts.append((x, y))
    out.append(dict(pts=np.array(pts), width=width, depth=depth))
    for sign in (-1, 1):
        if rng.random() < .93:
            grow(rng, x, y, a + sign * rng.uniform(.35, .7), length * rng.uniform(.62, .78),
                 width * rng.uniform(.62, .72), depth - 1, out)


def tree(seed=4):
    rng = np.random.default_rng(seed)
    segs = []
    disc = (.22, 0.)
    for a, w in ((1.15, 2.6), (-1.15, 2.6), (.55, 1.9), (-.55, 1.9), (2.6, 1.6), (-2.6, 1.6)):
        grow(rng, disc[0] + .06 * np.cos(a), disc[1] + .06 * np.sin(a), a, .42, w, 6, segs)
    return disc, segs


DISC, SEGS = tree()
RNG = np.random.default_rng(11)
BREAKS = {k: RNG.uniform(.25, .75) for k, s in enumerate(SEGS) if s["width"] < 1.4 and RNG.random() < .22}


def clip(pts):
    keep = (pts ** 2).sum(1) < .97 ** 2
    return pts[keep]


def draw_fundus(ax, mode="image"):
    """mode: image | low | full | fused (binary-like maps on black)."""
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_aspect("equal")
    ax.axis("off")
    if mode == "image":
        for r, c in zip(np.linspace(1, .05, 30), np.linspace(0, 1, 30)):
            col = np.array(matplotlib.colors.to_rgb(FUNDUS_OUT)) * (1 - c) + np.array(
                matplotlib.colors.to_rgb(FUNDUS_IN)) * c
            ax.add_patch(Circle((0, 0), r, color=col, lw=0))
        ax.add_patch(Circle(DISC, .13, color="#f7d9a0", lw=0))
        ax.add_patch(Circle((-.35, -.05), .09, color="#8f2a12", alpha=.5, lw=0))
    else:
        ax.add_patch(Circle((0, 0), 1, color="#111111", lw=0))
    for k, s in enumerate(SEGS):
        pts = clip(s["pts"])
        if len(pts) < 2:
            continue
        w = s["width"]
        if mode == "image":
            ax.plot(*pts.T, color=VESSEL, lw=w * 1.1, solid_capstyle="round", alpha=.9)
            continue
        if mode == "low":
            if w < .55:                          # thinnest twigs vanish at half resolution
                continue
            ax.plot(*pts.T, color="white", lw=w * 1.45 + .4, solid_capstyle="round")
        elif mode == "full":
            lw = w * .8
            if k in BREAKS:                      # gaps along thin and medium vessels
                cut = int(BREAKS[k] * len(pts))
                ax.plot(*pts[:cut].T, color="white", lw=lw, solid_capstyle="butt")
                ax.plot(*pts[cut + 2:].T, color="white", lw=lw, solid_capstyle="butt")
                gx, gy = pts[min(cut + 1, len(pts) - 1)]
                ax.add_patch(Circle((gx, gy), .045, fill=False, edgecolor=RED, lw=1.2))
            else:
                ax.plot(*pts.T, color="white", lw=lw, solid_capstyle="round")
        elif mode == "fused":
            if w < .45:
                continue
            ax.plot(*pts.T, color="white", lw=w * 1.05 + .2, solid_capstyle="round")
    ax.add_patch(Circle((0, 0), 1, fill=False, edgecolor=MUTED, lw=.6))


def draw_alpha(ax):
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_aspect("equal")
    ax.axis("off")
    cmap = matplotlib.colormaps["viridis"]
    ax.add_patch(Circle((0, 0), 1, color=cmap(.4), lw=0))
    for s in SEGS:
        pts = clip(s["pts"])
        if len(pts) < 2:
            continue
        w = s["width"]
        ax.plot(*pts.T, color=cmap(.95), lw=w * 1.9 + 1.2, solid_capstyle="round")    # border band: full
        ax.plot(*pts.T, color=cmap(.15 if w > 1.2 else .6), lw=w * .9, solid_capstyle="round")
    ax.add_patch(Circle((0, 0), 1, fill=False, edgecolor=MUTED, lw=.6))


def box(fig, x, y, w, h, text, face="#f3f5f8", edge="#9aa5b1", size=9, weight="normal"):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                      transform=fig.transFigure, facecolor=face, edgecolor=edge, lw=1))
    fig.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, weight=weight,
             linespacing=1.25)


def arrow(fig, a, b, color=MUTED, style="-|>", lw=1.4, rad=0.):
    fig.patches.append(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle=style, mutation_scale=13,
                                       color=color, lw=lw, connectionstyle=f"arc3,rad={rad}"))


def main(stem, paper=False):
    fig = plt.figure(figsize=(10.9 if paper else 13.3, 5.0))
    if not paper:
        fig.text(.01, .955, "Learned per-pixel fusion of two resolutions of one network", fontsize=12.5,
                 weight="bold", color=INK)
    # input
    ax = fig.add_axes([.01, .2, .17, .6])
    draw_fundus(ax, "image")
    fig.text(.095, .79, "Colour fundus image", ha="center", fontsize=9.5, color=INK)
    # network boxes
    box(fig, .215, .63, .11, .13, "Segmentation\nnetwork\nat ½ resolution")
    box(fig, .215, .24, .11, .13, "Same network\nat full\nresolution")
    fig.text(.27, .5, "shared weights", ha="center", fontsize=8, color=MUTED, style="italic")
    arrow(fig, (.175, .58), (.213, .69))
    arrow(fig, (.175, .42), (.213, .31))
    # pass outputs
    ax = fig.add_axes([.345, .58, .13, .32])
    draw_fundus(ax, "low")
    fig.text(.41, .915, "Half-resolution map", ha="center", fontsize=9, color=INK)
    fig.text(.41, .565, "continuous and wide;\nthinnest twigs lost", ha="center", va="top", fontsize=7.5,
             color=MUTED, linespacing=1.15)
    ax = fig.add_axes([.345, .09, .13, .33])
    draw_fundus(ax, "full")
    fig.text(.41, .44, "Full-resolution map", ha="center", fontsize=9, color=INK)
    fig.text(.41, .085, "thin twigs kept;\nvessel tree breaks (○)", ha="center", va="top", fontsize=7.5,
             color=MUTED)
    arrow(fig, (.327, .69), (.345, .72))
    arrow(fig, (.327, .31), (.345, .28))
    # fusion head
    box(fig, .51, .4, .13, .2, "Fusion head\n5k parameters\ninput: $p_{low}$, $p_{full}$, $|\\Delta|$",
        face="#eaf3ec", edge=GREEN)
    arrow(fig, (.478, .72), (.51, .56), rad=-.15)
    arrow(fig, (.478, .28), (.51, .44), rad=.15)
    ax = fig.add_axes([.535, .64, .085, .24])
    draw_alpha(ax)
    fig.text(.578, .9, "weight $\\alpha$ per pixel", ha="center", fontsize=8.5, color=INK)
    arrow(fig, (.578, .6), (.578, .64), style="-|>")
    fig.text(.575, .31, "$p = \\alpha\\, p_{full} + (1-\\alpha)\\, p_{low}$", ha="center", fontsize=9.5,
             color=INK)
    fig.text(.575, .245, "trained after the fact\non a frozen network", ha="center", va="top", fontsize=7.5,
             color=MUTED)
    # fused output
    arrow(fig, (.642, .5), (.67, .5))
    ax = fig.add_axes([.67, .27, .15, .46])
    draw_fundus(ax, "fused")
    fig.text(.745, .75, "Fused map", ha="center", fontsize=9.5, color=INK)
    fig.text(.745, .25, "connected tree,\nfew breaks", ha="center", va="top",
             fontsize=7.5, color=MUTED)
    # claims
    if paper:
        for ext in ("pdf", "png"):
            fig.savefig(f"{stem}.{ext}", bbox_inches="tight", pad_inches=.05)
        return
    claims = [("Overlap and topology", "Dice and clDice above both\nsingle scales on RETA and FIVES"),
              ("Fewer breaks", "28–59% fewer vessel-tree breaks\nthan the full-resolution pass"),
              ("Thin vessels", "kept at 1024², lost at 2048²;\nthe effect follows resolution")]
    for k, (head, body) in enumerate(claims):
        y = .8 - k * .26
        fig.text(.845, y, head, fontsize=10, weight="bold", color=INK, va="top")
        fig.text(.845, y - .055, body, fontsize=8.5, color=INK, va="top", linespacing=1.3)
    fig.text(.01, .015, "Schematic illustration with a synthetic vessel tree; quantitative results in the paper.",
             fontsize=7, color=MUTED)
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", bbox_inches="tight", pad_inches=.05)


def main_paper(stem):
    """Paper Fig. 1: a plain left-to-right pipeline."""
    fig = plt.figure(figsize=(9.6, 5.4))
    # step strip
    steps = [(.2, "1  Two passes"), (.375, "2  Two maps"),
             (.565, "3  Weight $\\alpha$\nper pixel"), (.82, "4  Weighted\nsum")]
    for x, t in steps:
        fig.text(x, .965, t, ha="center", va="top", fontsize=12.3, color=INK, weight="bold", linespacing=1.2)
    # input image
    ax = fig.add_axes([.0, .2, .135, .56])
    draw_fundus(ax, "image")
    fig.text(.067, .8, "fundus image", ha="center", fontsize=11.7, color=INK)
    # the two passes
    box(fig, .165, .62, .1, .15, "U-Net\nat ½ res.", size=10.4)
    box(fig, .165, .20, .1, .15, "same\nU-Net\nat full res.", size=11.1)
    fig.text(.215, .49, "same weights,\nfrozen", ha="center", va="center", fontsize=10.4, color=MUTED, style="italic")
    arrow(fig, (.125, .58), (.163, .69))
    arrow(fig, (.125, .42), (.163, .29))
    ax = fig.add_axes([.30, .50, .12, .34])
    draw_fundus(ax, "low")
    fig.text(.36, .855, "$p_{low}$ (half res.)", ha="center", fontsize=11.1, color=INK)
    ax = fig.add_axes([.30, .05, .12, .34])
    draw_fundus(ax, "full")
    fig.text(.36, .405, "$p_{full}$ (full res.)", ha="center", fontsize=11.1, color=INK)
    arrow(fig, (.267, .69), (.30, .69))
    arrow(fig, (.267, .28), (.30, .24))
    # fusion head
    box(fig, .465, .40, .1, .2, "fusion\nhead\n(5k param.)\n\nsees $p_{low}$,\n$p_{full}$, $|\\Delta|$",
        face="#eaf3ec", edge=GREEN, size=10.4)
    arrow(fig, (.422, .67), (.463, .56), rad=-.15)
    arrow(fig, (.422, .26), (.463, .44), rad=.15)
    fig.text(.515, .37, "trained after\nthe fact", ha="center", va="top", fontsize=9.5, color=MUTED)
    # alpha map
    ax = fig.add_axes([.61, .33, .1, .34])
    draw_alpha(ax)
    fig.text(.66, .69, "weight $\\alpha$", ha="center", fontsize=11.1, color=INK)
    fig.text(.66, .315, "bright: $p_{full}$\ndark: $p_{low}$", ha="center", va="top", fontsize=9.5,
             color=MUTED)
    arrow(fig, (.567, .5), (.608, .5))
    # weighted sum
    box(fig, .725, .41, .105, .18, "$\\alpha\\, p_{full}$\n$+\\;(1-\\alpha)\\, p_{low}$", size=11.1)
    arrow(fig, (.712, .5), (.723, .5))
    for y0, y1, rad in ((.80, .59, -.25), (.12, .41, .25)):
        fig.patches.append(FancyArrowPatch((.422, y0), (.777, y1), transform=fig.transFigure, arrowstyle="-|>",
                                           mutation_scale=11, color="#b8c0ca", lw=1.0, ls=(0, (4, 3)),
                                           connectionstyle=f"arc3,rad={rad}"))
    # fused output
    arrow(fig, (.832, .5), (.852, .5))
    ax = fig.add_axes([.85, .22, .15, .56])
    draw_fundus(ax, "fused")
    fig.text(.925, .80, "fused map $p$", ha="center", fontsize=11.7, color=INK)
    fig.text(.925, .2, "connected,\nfew breaks", ha="center", va="top", fontsize=9.8, color=MUTED)
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", bbox_inches="tight", pad_inches=.05)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "paper":
        main_paper(sys.argv[1])
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "schematic")
