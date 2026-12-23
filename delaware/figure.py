"""Export a print-ready conductance figure using measured, unrounded results."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from .report import MODELS, REMOVALS
from .sources import OUT

INK = "#122F42"
MUTED = "#486171"
GRID = "#D6E0E6"
RIVER = "#00756B"
DAYS = "#4357B2"
PAPER = "#A64A16"


def legend(ax, items):
    handles = [Line2D([], [], color=c, marker=m, linestyle="none", markersize=8, label=name)
               for name, c, m in items]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.015, 1.02),
              ncol=len(items), borderaxespad=0, handletextpad=0.2, columnspacing=1.05,
              frameon=False, fontsize=10, labelcolor=INK)


def poster_results(out, metrics):
    """Show the fixed paper holdout and the nested input removals as distinct experiments."""
    ablated = pd.read_csv(out / "ablation_metrics.csv").set_index(["target", "removed"])
    targets = ["temperature", "oxygen", "sc", "ph"]
    labels = ["Temp.", "DO", "SC", "pH"]
    scores = pd.DataFrame({
        t: {**{m: metrics.loc[("poster_" + t, m), "reach_r2"] for m in MODELS},
            "expanded": metrics.loc[("expanded_" + t, "graph"), "reach_r2"]} for t in targets})
    best = scores.drop(index="expanded").max()
    removals = ["full", "graph", "annual", "temperature", "sc", "elevation_m", "log_area", "slope"]
    changes = ablated.delta_r2.unstack("target").loc[removals, targets]
    worst = changes.loc[removals[1:]].min()
    changes.loc["full"] = ablated.reach_r2.unstack("target").loc["full"]
    fig = plt.figure(figsize=(15.6, 8.4), facecolor="white")
    fig.text(.04, .922, "Four Analytics Day outcomes in the Delaware River Basin",
             size=23, weight="bold", color=INK)
    fig.text(.04, .875, "Daily reconstruction with companion sensors   ·   Each reach has equal weight",
             size=13, color=MUTED)
    for y in (.845, .083):
        fig.add_artist(Line2D([.04, .96], [y, y], transform=fig.transFigure, color=GRID))
    for i, (title, frame) in enumerate([("A    Model comparison", scores),
                                         ("B    Removing one input at a time", changes)]):
        left = .04 + .48 * i
        fig.text(left, .795, title, size=16, weight="bold", color=INK)
        fig.text(left, .755, ("Paper holdout   /   R² on eligible reach-days" if not i else
                              "Training reaches only   /   Nested leave-one-reach-out"),
                 size=11.5, color=MUTED)
        ax = fig.add_axes([left, .26, .44, .46])
        ax.set(xlim=(-2.1, 4), ylim=(7.55, -1.6))
        ax.axis("off")
        ax.text(-2.07, -1., "Input removed" if i else "Model", color=MUTED, va="center", size=11)
        for j, (t, label) in enumerate(zip(targets, labels)):
            n = int(ablated.loc[(t, "full"), "nodes"] if i else
                    metrics.loc[("poster_" + t, "graph"), "nodes"])
            ax.text(j + .5, -1.23, label, ha="center", va="center", weight="bold")
            ax.text(j + .5, -.815, f"n = {n}", ha="center", va="center", size=9, color=MUTED)
        names = REMOVALS if i else {**MODELS, "expanded": "RiverNets + sites"}
        for r, key in enumerate(frame.index):
            ax.text(-2.07, r, names[key], size=11.3, va="center",
                    weight="bold" if r == 0 else "normal", color=RIVER if not i and r == 0 else INK)
            ax.axhline(r-.5, color=MUTED if r == (1 if i else 7) else GRID, linewidth=.7)
            for j, t in enumerate(targets):
                value = frame.loc[key, t]
                if pd.isna(value):
                    ax.text(j+.5, r, "—", color=MUTED, ha="center", va="center")
                    continue
                change = i and r > 0
                bold = (change and value == worst[t]) or (not i and r < 7 and value == best[t])
                color = PAPER if change and value < 0 else RIVER
                shade = min(.38, abs(value)*1.25) if change else (.16 if bold else 0)
                ax.add_patch(Rectangle((j+.015, r-.485), .97, .97, linewidth=0, color=color, alpha=shade))
                label = f"{value:+.3f}" if change else f"{value:.3f}"
                ax.text(j+.5, r, label.replace("-", "−"), ha="center", va="center",
                        weight="bold" if bold else "normal", size=11.5, color=INK)
        ax.axhline(7.5, color=GRID, linewidth=.7)
    fig.text(.04, .21, "Higher R² is better", weight="bold", size=13, color=RIVER)
    fig.text(.04, .174, "Bold marks the highest score using the original training reaches.\n"
             "The last row adds tributary sites. Test records stay fixed for each\n"
             "outcome. Five inner folds select model settings.", color=MUTED, size=10.7,
             va="top", linespacing=1.4)
    fig.text(.52, .21, "Negative changes mean accuracy fell", weight="bold", size=13, color=PAPER)
    fig.text(.52, .174, "The first row gives R² with all available inputs. Other rows show\n"
             "the change in R² after removal. Bold marks the largest drop.\n"
             "A dash means the model did not use that input.", color=MUTED, size=10.7,
             va="top", linespacing=1.4)
    fig.text(.04, .04, "Temp. = water temperature        DO = dissolved oxygen        "
             "SC = specific conductance        n = number of reaches evaluated        "
             "Spatial split from Smith et al. (2024)", size=10, color=MUTED)
    fig.savefig(out / "poster_models.svg", metadata={"Date": None})
    fig.savefig(out / "poster_models.png", dpi=210)
    plt.close(fig)


def draw(out):
    spatial = pd.read_csv(out / "spatial_metrics.csv")
    s = spatial[spatial.target.eq("sc")].pivot(index="split", columns="model", values="reach_r2")
    s = s.loc[["single", "three", "huc8"]]
    reach = pd.read_csv(out / "metrics.csv").set_index(["case", "model"])
    day = pd.read_csv(out / "days" / "metrics.csv").set_index(["case", "model"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "svg.fonttype": "path", "svg.hashsalt": "delaware-transfer"})
    fig = plt.figure(figsize=(14.8, 8.4), facecolor="white")
    a = fig.add_axes([0.082, 0.305, 0.343, 0.386])
    b = fig.add_axes([0.629, 0.305, 0.322, 0.386])
    fig.text(.045, .925, "Specific conductance at unseen Delaware River Basin reaches",
             size=23, weight="bold", color=INK)
    fig.text(.046, .877, "Daily observations from September 1984 through December 2021", size=13, color=MUTED)
    fig.add_artist(Line2D([.045, .955], [.845, .845], transform=fig.transFigure, color=GRID))
    fig.text(.045, .796, "A    Holding out more of the river network", size=15, weight="bold")
    fig.text(.505, .796, "B    Adding monitoring sites and sensor variables", size=15, weight="bold")
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
    a.set_xlim(-.32, 2.32)
    a.set_ylim(0, .45)
    a.set_yticks(np.arange(0, .41, .1))
    a.set_xticks([0, 1, 2], ["One reach", "Three reaches", "Whole subbasin"])
    a.set_ylabel("Equal-reach R²   ·   higher is better", labelpad=8)
    a.grid(axis="y", color=GRID, linewidth=.85)
    for model, color, style, shift in [("graph", RIVER, "o", 13), ("ridge", MUTED, "s", -19)]:
        a.plot([0, 1, 2], s[model], marker=style, markersize=9, linewidth=2.5, color=color, zorder=2)
        for j, y in enumerate(s[model]):
            a.annotate(f"{y:.3f}", (j, y), (0, shift), textcoords="offset points",
                       ha="center", color=color, weight="bold")
    legend(a, [("RiverNets", RIVER, "o"), ("Ridge", MUTED, "s")])
    profiles = [("original", "Original reaches"), ("locations", "+ Locations"),
                ("sensors", "+ Same-site sensors"), ("both", "+ Both"),
                ("regional_locations", "+ Sites & off-site gauges"), ("all_sources", "+ All sources")]
    b.set_xlim(103, 165)
    b.set_ylim(-.7, 8.1)
    b.set_xticks(range(110, 161, 10))
    b.set_xlabel("Pooled RMSE in µS/cm   ·   lower is better", labelpad=11)
    b.grid(axis="x", color=GRID, linewidth=.85)
    b.set_yticks([*range(7, 1, -1), .75, -.25],
                 [*(name for _, name in profiles), "Paper RF", "Paper RGCN"], fontsize=10.5)
    for i, (key, _) in enumerate(profiles):
        y = 7-i
        xd, xr = day.loc[(key, "graph"), "rmse"], reach.loc[(key, "graph"), "rmse"]
        b.plot([xd, xr], [y, y], color=GRID, linewidth=3, zorder=1)
        for x, color, sign in [(xd, DAYS, -1), (xr, RIVER, 1)]:
            b.plot(x, y, "o", ms=8, color=color)
            b.annotate(f"{x:.1f}", (x, y), (9*sign, 0), textcoords="offset points",
                       ha="left" if sign == 1 else "right", va="center", color=color, weight="bold")
    b.axhline(1.35, lw=.9, color=GRID)
    for y, model in [(.75, "RFminstatdynS"), (-.25, "RGCNstatdynS")]:
        x = reach.loc[("paper", model), "rmse"]
        b.plot(x, y, marker="D", color=PAPER, markersize=7)
        b.annotate(f"{x:.1f}", (x, y), (10, 0), textcoords="offset points",
                   ha="left", va="center", color=PAPER, weight="bold")
    legend(b, [("Equal days", DAYS, "o"), ("Equal reaches", RIVER, "o"),
               ("Smith et al.", PAPER, "D")])
    delta = s.graph - s.ridge
    fig.text(.045, .185, f"Graph advantage    +{delta.single:.3f}  →  +{delta.huc8:.3f} R²",
             weight="bold", size=13, color=RIVER)
    fig.text(.045, .147, "Nested validation uses 196 training reaches with paired temperature data.\n"
                         "The middle result pools 20 draws of three reaches.", va="top",
             color=MUTED, size=10.4, linespacing=1.45)
    fig.text(.505, .185, "Same 53 test reaches and 18,608 reach-days", weight="bold", size=13, color=RIVER)
    fig.text(.505, .147, "Five-fold tuning with two training weights. Same-site inputs need local\n"
                         "readings. The paper’s Table 1 models use different predictors.", va="top",
             color=MUTED, size=10.4, linespacing=1.45)
    fig.add_artist(Line2D([.045, .955], [.077, .077], transform=fig.transFigure, color=GRID))
    fig.text(.045, .036, "RiverNets   /   Delaware transfer                     Smith et al. (2024)   ·   "
                       "10.1021/acs.est.4c05004                     USGS spatial predictions   ·   10.5066/P9GPQDDW",
             fontsize=9.5, color=MUTED)
    fig.savefig(out / "conductance.svg", metadata={"Date": None})
    fig.savefig(out / "conductance.png", dpi=210)
    plt.close(fig)
    poster_results(out, reach)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    draw(p.parse_args().out)
