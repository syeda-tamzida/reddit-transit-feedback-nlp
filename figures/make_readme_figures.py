"""Draw the result charts shown in README.md.   Run:  python figures/make_readme_figures.py"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
BLUE, GRAY, CRIM = "#1C6DB5", "#838D99", "#AC1830"
INK, MUTED, GRID = "#252A30", "#5B636D", "#E3E6EA"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def finish(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=24, color=INK)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=10, color=MUTED, va="bottom")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def label_bars(ax, bars, fmt="{:.2f}"):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.012 * ax.get_ylim()[1], fmt.format(h),
                ha="center", va="bottom", fontsize=9.5, color=INK, fontweight="bold")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight")
    plt.close(fig)


# 1. relevance filter -------------------------------------------------------------------------
names = ["Keyword\nrule", "TF-IDF\n+ LR", "Distil-\nRoBERTa", "RoBERTa-\nbase", "Qwen2.5-0.5B\n+ LoRA", "GPT\nfilter", "GPT\ndetailed"]
f1 = [0.69, 0.81, 0.77, 0.82, 0.78, 0.81, 0.87]
cols = [GRAY, CRIM, CRIM, CRIM, CRIM, BLUE, BLUE]
fig, ax = plt.subplots(figsize=(9, 4.2))
bars = ax.bar(names, f1, color=cols, width=0.62)
ax.set_ylim(0, 1)
label_bars(ax, bars)
finish(ax, "Our fine-tuned models match GPT’s relevance filter",
       "F1 for “is this rider feedback?” on 60 hand-coded Reddit comments")
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=GRAY, label="Baseline"), Patch(color=CRIM, label="Our trained models"),
                   Patch(color=BLUE, label="GPT")], loc="upper left", bbox_to_anchor=(0, -0.2), ncol=3,
          frameon=False, fontsize=10)
save(fig, "results_relevance.png")

# 2. domain shift ----------------------------------------------------------------------------
models = ["TF-IDF + LR", "DistilRoBERTa", "RoBERTa-base", "Qwen2.5-0.5B + LoRA"]
home = [0.77, 0.80, 0.81, 0.77]
reddit = [0.42, 0.34, 0.38, 0.30]
adapt = [0.48, 0.42, 0.53, 0.38]
x = range(len(models)); w = 0.26
fig, ax = plt.subplots(figsize=(9, 4.2))
b1 = ax.bar([i - w - 0.02 for i in x], home, w, color=BLUE, label="Pittsburgh-trained → Pittsburgh test")
b2 = ax.bar(list(x), reddit, w, color=GRAY, label="Pittsburgh-trained → Reddit test")
b3 = ax.bar([i + w + 0.02 for i in x], adapt, w, color=CRIM, label="+112 Reddit comments → Reddit test")
ax.set_xticks(list(x)); ax.set_xticklabels(models)
ax.set_ylim(0, 1)
for b in (b1, b2, b3):
    label_bars(ax, b)
finish(ax, "Better at home, worse on Reddit", "Category micro F1 before and after adding 112 Reddit training comments")
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=3, frameon=False, fontsize=9.5)
save(fig, "results_domain_shift.png")

# 3. calibration -----------------------------------------------------------------------------
dets = ["Confidence", "Centroid\ndistance", "10-NN\ndistance", "Confidence", "Centroid\ndistance", "10-NN\ndistance"]
pitt = [0.19, 0.00, 0.05, 0.21, 0.11, 0.33]
red = [0.08, 0.10, 0.04, 0.04, 0.03, 0.06]
x = [0, 1, 2, 3.6, 4.6, 5.6]; w = 0.36
fig, ax = plt.subplots(figsize=(9, 4.2))
b1 = ax.bar([i - w / 2 - 0.02 for i in x], pitt, w, color=GRAY, label="Pittsburgh threshold")
b2 = ax.bar([i + w / 2 + 0.02 for i in x], red, w, color=CRIM, label="Reddit-calibrated threshold")
ax.set_xticks(x); ax.set_xticklabels(dets)
ax.set_ylim(0, 0.4)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
for b in (b1, b2):
    label_bars(ax, b, "{:.0%}")
for cx, name in [(1, "TF-IDF"), (4.6, "RoBERTa-base")]:
    ax.text(cx, -0.2, name, ha="center", va="top", fontsize=10.5, fontweight="bold", color=INK,
            transform=ax.get_xaxis_transform())
finish(ax, "Calibrating per platform stops domain shift looking like novelty",
       "False alarms: in-taxonomy Reddit requests flagged as “new”")
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.3), ncol=2, frameon=False, fontsize=10)
save(fig, "results_calibration.png")

# 4. category discovery ------------------------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
steps = ["Clusters from 202\nconcerns", "Pass taxonomy\nreview", "After merging\nduplicates", "With ≥ 5 concerns"]
vals = [38, 27, 17, 6]
yb = a1.barh(range(4)[::-1], vals, color=[BLUE, BLUE, BLUE, CRIM], height=0.6)
a1.set_yticks(range(4)[::-1]); a1.set_yticklabels(steps)
for b, v in zip(yb, vals):
    a1.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=10, fontweight="bold")
a1.set_xlim(0, 44); a1.set_xticks([])
a1.spines["bottom"].set_visible(False); a1.tick_params(length=0)
a1.set_title("From candidate groups…", loc="left", fontsize=12, fontweight="bold")
cats = ["Fares, payment, affordability", "Safety and security", "Infrastructure upkeep", "Operational safety",
        "Travel time", "Passenger conduct"]
n = [53, 28, 13, 11, 7, 7]
yb = a2.barh(range(6)[::-1], n, color=[CRIM, CRIM, BLUE, BLUE, BLUE, BLUE], height=0.6)
a2.set_yticks(range(6)[::-1]); a2.set_yticklabels(cats)
for b, v in zip(yb, n):
    a2.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=10, fontweight="bold")
a2.set_xlim(0, 62); a2.set_xticks([])
a2.spines["bottom"].set_visible(False); a2.tick_params(length=0)
a2.set_title("…to 6 new-category candidates (concerns each)", loc="left", fontsize=12, fontweight="bold")
save(fig, "results_discovery.png")
print("saved 4 figures to", OUT)
