"""Animation of the category-discovery step (and an optional full pipeline explainer), built from this repository's data files.
Usage:  ONLY=discover python video/make_video.py . figures/category_discovery.mp4      (full explainer: omit ONLY)"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import FancyBboxPatch

REPO, OUT = sys.argv[1], sys.argv[2]
FPS = 30
d = pd.read_csv(f"{REPO}/reddit_transit_all.csv", usecols=["subreddit", "month"])
cats = pd.read_csv(f"{REPO}/discovered_categories.csv")
labels = pd.read_json(f"{REPO}/reddit_labels_v3.jsonl", lines=True)
status = labels["feedback_status"].value_counts() if "feedback_status" in labels else None
N_IN, N_OUT, N_NR = 19, 12, 29          # README, 60-comment evaluation set (checked against reddit_labels_v3.jsonl)
ACC, TEAL, GRAY, INK, ORANGE = "#a3302c", "#2a9d8f", "#adb5bd", "#222222", "#f4a261"
months = sorted(d.month.unique())
order = d.subreddit.value_counts().index.tolist()
cum = {m: d[d.month <= m].subreddit.value_counts().reindex(order).fillna(0).values for m in months}
NAME = {s: "r/" + s for s in order}
import os
SCENES = [("discover", 14)] if os.environ.get("ONLY") == "discover" else [("collect", 9), ("screen", 8), ("label", 11), ("discover", 11), ("end", 4)]
starts = np.cumsum([0] + [s for _, s in SCENES])
ease = lambda x: 0 if x <= 0 else 1 if x >= 1 else 0.5 - 0.5 * np.cos(np.pi * x)

plt.rcParams.update({"font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="white")

def header(step, title, sub):
    fig.text(0.04, 0.93, "Open-world transit feedback from Reddit", fontsize=15, color="#777")
    solo = os.environ.get("ONLY")
    fig.text(0.04, 0.865, title if solo else f"{step}  {title}", fontsize=30, weight="bold", color=INK)
    fig.text(0.04, 0.825, sub, fontsize=14, color="#555")
    if solo: return
    for i, n in enumerate(["collect", "screen", "label", "discover"]):
        fig.text(0.70 + i * 0.07, 0.94, n.capitalize(), fontsize=11, color=ACC if n == cur_scene else "#bbb", weight="bold")

def scene_collect(u):
    header("1", "Collect", "Pushshift Reddit comments, 14 subreddits, keyword-matched to transit, month by month")
    ax = fig.add_axes([0.16, 0.08, 0.62, 0.68])
    k = ease(u / 0.85) * (len(months) - 1)
    i0 = int(np.floor(k)); f = k - i0
    vals = cum[months[i0]] * (1 - f) + cum[months[min(i0 + 1, len(months) - 1)]] * f
    y = np.arange(len(order))[::-1]
    ax.barh(y, vals, color=[ACC if s == "pittsburgh" else "#4a6fa5" for s in order], height=0.7)
    for yy, v, s in zip(y, vals, order):
        ax.text(-150, yy, NAME[s], ha="right", va="center", fontsize=12)
        ax.text(v + 120, yy, f"{int(v):,}", va="center", fontsize=11, color="#444")
    ax.set_xlim(0, 10500); ax.set_ylim(-0.7, len(order) - 0.3); ax.axis("off")
    tot = int(vals.sum())
    fig.text(0.80, 0.55, f"{tot:,}", fontsize=46, weight="bold", color=ACC)
    fig.text(0.80, 0.51, "comments collected", fontsize=14, color="#555")
    fig.text(0.80, 0.44, f"up to {months[min(i0 + (f > .5), len(months) - 1)]}", fontsize=14, color="#777")
    fig.text(0.80, 0.30, "Pittsburgh is highlighted:\nthe city of the official\ncomment dataset", fontsize=12, color=ACC, linespacing=1.5)

def scene_screen(u):
    header("2", "Screen", "Keyword rules over-collect; a short, low-cost GPT screen keeps comments with a transit request or concern")
    fig.text(0.04, 0.68, "Keyword rules alone", fontsize=17, weight="bold")
    fig.text(0.04, 0.60, "In a hand-read sample, only about one third of\nkeyword-flagged comments were real rider feedback.", fontsize=13, color="#555", linespacing=1.4)
    fig.text(0.04, 0.47, "GPT relevance screen, tested on 200 comments", fontsize=17, weight="bold")
    fig.text(0.04, 0.42, "20 comments per call · keeps a comment when unsure", fontsize=13, color="#555")
    ax = fig.add_axes([0.50, 0.12, 0.44, 0.62]); ax.axis("off"); ax.set_xlim(-0.5, 19.5); ax.set_ylim(-0.5, 9.5); ax.set_aspect("equal")
    rng = np.random.default_rng(3); keep = np.zeros(200, bool); keep[rng.choice(200, 92, replace=False)] = True
    shown = ease((u - 0.15) / 0.6)
    for i in range(200):
        r, c = divmod(i, 20)
        col = (TEAL if keep[i] else "#dee2e6") if i < shown * 200 else "#f1f3f5"
        ax.add_patch(plt.Circle((c, 9 - r), 0.38, color=col))
    n = int(min(shown * 200, 200)); kept = int(keep[:n].sum())
    fig.text(0.04, 0.27, f"{kept} of {n} kept", fontsize=40, weight="bold", color=TEAL)
    if u > 0.8:
        fig.text(0.04, 0.18, "46% kept. Where the screen and the detailed labels disagreed,\nthe detailed labels were usually the ones that were too generous.", fontsize=12.5, color="#555", linespacing=1.4)

EX = "the 61c is always packed by the time it gets to oakland. we really need more buses on that route at rush hour."
SPANS = [("the 61c is always packed", ORANGE), ("we really need more buses on that route", TEAL)]
def scene_label(u):
    header("3", "Label", "GPT extracts each request with a verbatim evidence quote, its location and the location's role")
    fig.text(0.04, 0.74, "Example written for this video (not a real comment)", fontsize=12, color="#888", style="italic")
    ax = fig.add_axes([0.04, 0.46, 0.92, 0.26]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.add_patch(FancyBboxPatch((0, 0.05), 1, 0.9, boxstyle="round,pad=0.01,rounding_size=0.03", fc="#f8f9fa", ec="#dee2e6"))
    L1, L2 = "the 61c is always packed by the time it gets to oakland.", "we really need more buses on that route at rush hour."
    ntype = int((len(L1) + len(L2)) * ease(u / 0.3))
    t1, t2 = L1[:ntype], L2[:max(0, ntype - len(L1))]
    ax.text(0.02, 0.80, "r/pittsburgh", fontsize=12, color="#ff4500", weight="bold")
    probe = ax.text(0, 0, "M" * 10, fontsize=18, family="DejaVu Sans Mono", alpha=0)
    fig.canvas.draw_without_rendering() if hasattr(fig.canvas, "draw_without_rendering") else None
    bb = probe.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(ax.transData.inverted())
    cw = (bb.x1 - bb.x0) / 10
    for y, line, full, span in [(0.55, t1, L1, "the 61c is always packed"), (0.25, t2, L2, "we really need more buses on that route")]:
        hl = {0: ORANGE, 1: TEAL}[0 if y > 0.4 else 1]
        if u > (0.35 if y > 0.4 else 0.43):
            i0 = full.index(span)
            ax.add_patch(plt.Rectangle((0.02 + i0 * cw, y - 0.11), len(span) * cw, 0.22, color=hl, alpha=.3, lw=0))
        ax.text(0.02, y, line, fontsize=18, va="center", family="DejaVu Sans Mono")
    if u > 0.5:
        a = ease((u - 0.5) / 0.15)
        bx = fig.add_axes([0.04, 0.08, 0.55, 0.34]); bx.axis("off"); bx.set_xlim(0, 1); bx.set_ylim(0, 1)
        bx.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01,rounding_size=0.03", fc="white", ec=TEAL, lw=2, alpha=a))
        rows = [("status", "IN_TAXONOMY"), ("request", "service_level_change / reduce_crowding"),
                ("evidence", "\"we really need more buses on that route\"  ✓ found in comment"),
                ("route", "61c"), ("location", "oakland   (role: problem_location)")]
        for i, (k, v) in enumerate(rows):
            if u > 0.53 + i * 0.04:
                bx.text(0.04, 0.84 - i * 0.18, k, fontsize=13, color="#888", family="DejaVu Sans Mono")
                bx.text(0.22, 0.84 - i * 0.18, v, fontsize=13, color=INK, family="DejaVu Sans Mono", weight="bold" if k == "status" else "normal")
    if u > 0.72:
        cx = fig.add_axes([0.63, 0.10, 0.33, 0.30]); cx.axis("off"); cx.set_xlim(0, 60); cx.set_ylim(0, 1)
        g = ease((u - 0.72) / 0.18)
        x = 0
        for n, col, lab in [(N_IN, TEAL, "in taxonomy"), (N_OUT, ACC, "outside taxonomy"), (N_NR, GRAY, "not relevant")]:
            cx.barh(0.55, n * g, left=x * g, height=0.25, color=col)
            if g > 0.95: cx.text(x + n / 2, 0.2, f"{n}\n{lab}", ha="center", fontsize=11, va="center", color=col if col != GRAY else "#666", weight="bold")
            x += n
        cx.text(0, 0.88, "60-comment evaluation set", fontsize=13, weight="bold")
        if u > 0.9: fig.text(0.63, 0.06, "45 of 45 evidence quotes found in the comment text", fontsize=12.5, color=TEAL, weight="bold")

def scene_discover(u):
    header("4", "Discovering new categories" if os.environ.get("ONLY") else "Discover", "Concerns outside the category list are embedded, clustered, and reviewed against the existing taxonomy")
    ax = fig.add_axes([0.04, 0.06, 0.92, 0.70]); ax.axis("off"); ax.set_xlim(0, 16); ax.set_ylim(0, 8.8)
    rng = np.random.default_rng(7)
    sizes = cats["size"].tolist()
    pts0 = np.c_[rng.uniform(0.5, 15.5, 23), rng.uniform(1.5, 7.2, 23)]
    centers = [(1.2 + (i % 7) * 2.25, 4.6 if i < 7 else 2.0) for i in range(14)]
    tgt, gid = [], []
    for g, (s, (cx, cy)) in enumerate(zip(sizes, centers)):
        for j in range(s):
            ang = 2 * np.pi * j / max(s, 1); rr = 0 if s == 1 else 0.28
            tgt.append((cx + rr * np.cos(ang), cy + 0.55 + rr * np.sin(ang))); gid.append(g)
    tgt = np.array(tgt)
    m = ease((u - 0.12) / 0.3)
    P = pts0 * (1 - m) + tgt * m
    reveal = (u - 0.48) / 0.35
    cols = []
    for g in gid:
        dec = cats.loc[g, "E4_decision"]
        cols.append(ACC if reveal < g / 14 else (TEAL if dec == "NEW_CATEGORY_CANDIDATE" else GRAY))
    ax.scatter(P[:, 0], P[:, 1], s=150, c=cols, edgecolors="white", linewidths=1.2, zorder=3)
    if u < 0.12:
        ax.text(8, 7.9, "23 concerns outside the category list", ha="center", fontsize=16, color=ACC, weight="bold")
    else:
        ax.text(8, 8.3, "23 concerns  →  14 groups  →  taxonomy-aware review", ha="center", fontsize=16, color=INK, weight="bold")
    for g, (cx, cy) in enumerate(centers):
        if reveal < g / 14 or u < 0.45: continue
        dec, nm, mi = cats.loc[g, "E4_decision"], cats.loc[g, "E4_name"], cats.loc[g, "merge_into"]
        nm = "" if pd.isna(nm) or nm == "none" else str(nm)
        if dec == "NEW_CATEGORY_CANDIDATE":
            lab, col = nm.replace("_", " "), TEAL
            if isinstance(mi, str): lab, col = f"{lab}\n(merged into onboard\noperations and conduct)", "#6c9a92"
        elif dec == "NOT_A_TRANSIT_CONCERN":
            lab, col = "not a transit concern" + (f"\n({nm.replace('_', ' ')})" if nm else ""), "#888"
        else:
            lab, col = "too vague", "#888"
        words = lab.split(" "); lines, cur = [], ""
        for w_ in words:
            if "\n" in w_: lines.append((cur + " " + w_.split("\n")[0]).strip()); cur = w_.split("\n", 1)[1]; continue
            if len(cur) + len(w_) > 17: lines.append(cur); cur = w_
            else: cur = (cur + " " + w_).strip()
        lines.append(cur)
        ax.text(cx, cy - 0.05, "\n".join(l for l in lines if l), ha="center", va="top", fontsize=9.6, color=col, linespacing=1.15)
    if u > 0.5:
        ax.scatter([0.6, 5.6], [0.35, 0.35], s=120, c=[TEAL, GRAY]); ax.text(0.85, 0.35, "proposed new category", va="center", fontsize=12); ax.text(5.85, 0.35, "rejected: not a transit concern / too vague", va="center", fontsize=12)
    if u > 0.88:
        fig.text(0.55, 0.03, "Most groups have 1–3 examples, so a larger sample is the next step.", fontsize=12, color="#666")

def scene_end(u):
    fig.text(0.5, 0.62, "Open-world transit feedback from Reddit", ha="center", fontsize=32, weight="bold", color=INK)
    fig.text(0.5, 0.53, "41,907 comments · 14 subreddits · evidence-grounded LLM labels · new-category discovery", ha="center", fontsize=16, color="#555")
    fig.text(0.5, 0.42, "Work in progress: human coding of the evaluation set and the full relevance run are ongoing.", ha="center", fontsize=13, color="#777")
    fig.text(0.5, 0.30, "Syeda Tamzida Akter · CS 554 Natural Language Processing, WPI · Fall 2026", ha="center", fontsize=14, color=ACC)
    fig.text(0.5, 0.25, "github.com/syeda-tamzida/reddit-transit-feedback-nlp", ha="center", fontsize=13, color="#4a6fa5")

FUN = dict(collect=scene_collect, screen=scene_screen, label=scene_label, discover=scene_discover, end=scene_end)
cur_scene = None
def draw(fi):
    global cur_scene
    fig.clf()
    t = fi / FPS
    k = max(i for i in range(len(SCENES)) if t >= starts[i])
    cur_scene, dur = SCENES[k]
    FUN[cur_scene]((t - starts[k]) / dur)
    return []
total = int(starts[-1] * FPS)
if len(sys.argv) > 3:   # preview frames
    for tt in map(float, sys.argv[3:]):
        draw(int(tt * FPS)); fig.savefig(f"/tmp/rv_{tt}.png")
    sys.exit()
ani = animation.FuncAnimation(fig, draw, frames=range(total))
ani.save(OUT, writer=animation.FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "24", "-movflags", "+faststart"]))
print("saved", OUT)
