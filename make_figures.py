"""
Make the dissertation figures as PNG files for the two-column QMPlus template.

- 5 in wide (spanning both columns of the template), so insert them at 100% size in Word.
- 10 pt Times New Roman labels, so they stay readable at that size.
- No title inside the figure: the Word caption ("Fig. 1. ...") does that job.

Every number is read from the two data files, except the classifier
figures, which use the printout of compare_models.py (typed in below,
with the printout line each one comes from).

Run from the folder that holds the two CSV files:
    python make_figures.py
The PNGs are saved in a new "figures" folder.
"""

import csv
import os
import statistics as st
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Rectangle

# ---- files: change these two names if yours are different ----
RESULTS = "results_sessions.csv"
SURVEY = "PacMan_Gameplay_Feedback_Survey.csv"
OUT = "figures"

# ---- look ----
installed = {f.name for f in font_manager.fontManager.ttflist}
FONT = "Times New Roman" if "Times New Roman" in installed else "Liberation Serif"  # same letter widths
PT = 10
plt.rcParams.update({
    "font.family": FONT, "font.size": PT, "axes.labelsize": PT, "xtick.labelsize": PT,
    "ytick.labelsize": PT, "legend.fontsize": PT, "axes.edgecolor": "#1a1a1a",
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "savefig.dpi": 300,
    "savefig.facecolor": "white", "figure.constrained_layout.use": True,
    "figure.constrained_layout.w_pad": 0.02, "figure.constrained_layout.h_pad": 0.02,
})
BLUE, FUCHSIA, ORANGE = "#1E6FD9", "#E0218A", "#FF7A00"      # Game A, B, C
EASY, NORMAL, HARD = "#4FB3F6", "#7B3FE4", "#FF7A00"           # ghost speeds
GREY, INK, SOFT = "#8a8a8a", "#1a1a1a", "#444444"
GAME_COL = {"A": BLUE, "B": FUCHSIA, "C": ORANGE}
SPEED_COL = {"easy": EASY, "normal": NORMAL, "hard": HARD}
COL = 5.0
K = COL / 3.45


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("saved", name)


def grid(ax, axis="x"):
    ax.grid(axis=axis, color="#e3e3e3", linewidth=0.5)
    ax.set_axisbelow(True)


def no_box(ax, sides=("top", "right")):
    for s in sides:
        ax.spines[s].set_visible(False)


def pct(x):
    """Round a percentage the way you would by hand (12.5 -> 13)."""
    return f"{x + 1e-9:.0f}%"


# ---------------- read the data ----------------
results = list(csv.DictReader(open(RESULTS)))
games = {}
for r in results:
    games.setdefault(r["participant"], {})[r["game"]] = r

rows = list(csv.reader(open(SURVEY, encoding="utf-8-sig")))
head, survey = rows[0], rows[1:]
def find(text):
    return next(i for i, name in enumerate(head) if text.lower() in name.lower())
FUN = {g: [int(r[find(f"How fun was Game {g}")]) for r in survey] for g in "ABC"}
HARDEST = Counter(r[find("hardest")].strip() for r in survey)
PREFER = Counter(r[find("prefer")].strip() for r in survey)


def lives(game, skip_first=False):
    """(speed, seconds) for every life in one game across all players."""
    out = []
    for r in results:
        if r["game"] == game:
            pairs = list(zip(r["speeds_by_life"].split(), map(int, r["seconds_by_life"].split())))
            out += pairs[1:] if skip_first else pairs
    return out


# ================= PAPER FIGURES =================
# Paper order: Fig. 1 system (Methodology), Fig. 2 model comparison (Methodology, testing),
# Fig. 3 Game B lives (Results B), Fig. 4 fun ratings (Results C).
# Appendix A = classifier tests (A1 lives averaged, A2 three-group confusion, A3 feature importance).
# Appendix B = extra study figures (B1 what came next, B2 life length, B3 Game A score vs hard in B,
# B4 hardest/favourite). Appendix C = Table C1, all open survey answers.

def fig1_system():
    """Fig. 1: the adaptation loop, as a 2 x 3 grid that reads clockwise."""
    fig, ax = plt.subplots(figsize=(COL, K*3.05))
    ax.set_xlim(0, COL); ax.set_ylim(3.05, 0); ax.axis("off")
    W, H, LINE = 1.58, 0.80, 0.135
    xL, xR = 0.06, COL - 0.06 - W
    y1, y2, y3 = 0.05, 1.12, 2.19
    boxes = [
        (xL, y1, "1. Player plays a life", ["Life 1 is always normal", "speed (1.0x)"]),
        (xR, y1, "2. Game logs 6 numbers", ["life length, reaction time,", "blue ghosts eaten (count,",
                                            "yes/no), time near ghosts,", "points per second"]),
        (xR, y2, "3. Average last 3 lives", ["so one lucky or unlucky", "life cannot flip the", "speed on its own"]),
        (xR, y3, "4. Random Forest", ["200 trees, trained on bot", "games at normal speed;", "answers: casual or skilled?"]),
        (xL, y3, "5. Next life's speed", ["   casual = easy (0.75x)", "   skilled = hard (1.25x)",
                                         "blue ghosts and eyes keep", "their usual speed"]),
    ]
    for x, y, name, body in boxes:
        ax.add_patch(Rectangle((x, y), W, H, facecolor="#fdecf5", edgecolor=FUCHSIA, linewidth=1))
        ax.text(x + 0.07, y + 0.17, name, fontweight="bold", va="baseline")
        for i, line in enumerate(body):
            ax.text(x + 0.07, y + 0.17 + LINE * (i + 1.1), line, color=SOFT, va="baseline")
    ax.add_patch(Rectangle((xL + 0.08, y3 + 0.17 + LINE * 1.1 - 0.075), 0.075, 0.075, color=EASY))
    ax.add_patch(Rectangle((xL + 0.08, y3 + 0.17 + LINE * 2.1 - 0.075), 0.075, 0.075, color=HARD))

    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=SOFT, lw=0.8))
    arrow((xL + W, y1 + H / 2), (xR, y1 + H / 2))
    arrow((xR + W / 2, y1 + H), (xR + W / 2, y2))
    arrow((xR + W / 2, y2 + H), (xR + W / 2, y3))
    arrow((xR, y3 + H / 2), (xL + W, y3 + H / 2))
    arrow((xL + W / 2, y3), (xL + W / 2, y1 + H))
    ax.text(xR + W / 2 - 0.06, y1 + H + 0.17, "end of each life", ha="right", color=SOFT)
    ax.text(xL + W / 2 + 0.06, (y1 + H + y3) / 2 + 0.03, "next life starts", color=SOFT)
    save(fig, "Fig1_system.png")


def fig2_fun():
    """Fig. 2: every player's fun rating for each game, with the mean."""
    fig, ax = plt.subplots(figsize=(COL, K*2.35))
    labels = {"A": "Game A\n(original)", "B": "Game B\n(adaptive)", "C": "Game C\n(fixed hard)"}
    for row, g in enumerate("ABC"):
        base = 2 - row          # A at the top
        seen = Counter()
        for v in FUN[g]:
            ax.scatter(v, base - 0.38 + seen[v] * 0.15, s=13*K*K, color=GAME_COL[g],
                       edgecolor="white", linewidth=0.3, zorder=3)
            seen[v] += 1
        m = st.mean(FUN[g])
        ax.plot([m, m], [base - 0.45, base + 0.42], color=INK, lw=0.9, ls="--", zorder=2)
        ax.text(m + 0.12, base + 0.27, f"mean {m + 1e-9:.2f}", fontweight="bold")
    for y in (0.5, 1.5):
        ax.axhline(y, color="#bbbbbb", lw=0.5)
    ax.set_yticks([2, 1, 0], [labels[g] for g in "ABC"])
    for t, g in zip(ax.get_yticklabels(), "ABC"):
        t.set_color(GAME_COL[g]); t.set_fontweight("bold")
    ax.set_xticks(range(1, 11)); ax.set_xlim(0.5, 10.5); ax.set_ylim(-0.5, 2.5)
    ax.set_xlabel("Fun rating (1 = not fun at all, 10 = very fun)")
    grid(ax)
    save(fig, "Fig4_fun.png")


def fig3_game_b_lives():
    """Fig. 3: the speed and length of every life in Game B."""
    order = sorted(p for p in games if p != "PILOT") + (["PILOT"] if "PILOT" in games else [])
    fig, ax = plt.subplots(figsize=(COL, K*3.3))
    for row, p in enumerate(order):
        r = games[p]["B"]
        for life, (s, t) in enumerate(zip(r["speeds_by_life"].split(), r["seconds_by_life"].split())):
            ax.add_patch(Rectangle((life + 0.05, row + 0.07), 0.9, 0.86, color=SPEED_COL[s]))
            ax.text(life + 0.5, row + 0.53, t, ha="center", va="center", fontweight="bold",
                    color=INK if s == "easy" else "white")
        cleared = r["result"] == "board cleared"
        ax.text(4.12, row + 0.53, "cleared" if cleared else "out of lives", va="center",
                color=FUCHSIA if cleared else SOFT, fontweight="bold" if cleared else "normal")
    ax.set_xlim(0, 5.05); ax.set_ylim(len(order), 0)
    ax.set_yticks([i + 0.5 for i in range(len(order))], order)
    ax.set_xticks([0.5, 1.5, 2.5, 3.5, 4.5], ["Life 1", "Life 2", "Life 3", "Life 4", "Board"])
    ax.xaxis.tick_top(); ax.tick_params(length=0, pad=2)
    for t in ax.get_xticklabels():
        t.set_fontweight("bold")
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in (EASY, NORMAL, HARD)]
    ax.legend(handles, ["easy (0.75x)", "normal (1.0x)", "hard (1.25x)"], ncol=3, loc="upper center",
              bbox_to_anchor=(0.45, 0.0), frameon=False, handlelength=1, columnspacing=1)
    save(fig, "Fig3_gameB_lives.png")


def fig4_life_length():
    """Fig. 4: how long every life lasted, by game and ghost speed."""
    first_b = [lv[0] for lv in (list(zip(r["speeds_by_life"].split(), map(int, r["seconds_by_life"].split())))
                                for r in results if r["game"] == "B")]
    later_b = lives("B", skip_first=True)
    groups = [
        ("A", "normal", [t for s, t in lives("A")]),
        ("B (life 1)", "normal", [t for s, t in first_b]),
        ("B", "easy", [t for s, t in later_b if s == "easy"]),
        ("B", "hard", [t for s, t in later_b if s == "hard"]),
        ("C", "hard", [t for s, t in lives("C")]),
    ]
    fig, ax = plt.subplots(figsize=(COL, K*2.45))
    ticks = []
    for i, (game, speed, vals) in enumerate(groups):
        xs = [i + ((j * 7) % 15 - 7) * 0.035 for j in range(len(vals))]
        ax.scatter(xs, vals, s=7*K*K, color=SPEED_COL[speed], alpha=0.8, edgecolor="white", linewidth=0.2, zorder=3)
        med = st.median(vals)
        ax.plot([i - 0.36, i + 0.36], [med, med], color=INK, lw=1.4, zorder=4)
        ticks.append(f"{game}\n{speed}\nn = {len(vals)}\nmed. {med:g} s")
    ax.set_xticks(range(len(groups)), ticks)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Length of life (seconds)"); ax.set_ylim(0, 130)
    grid(ax, "y"); no_box(ax)
    save(fig, "FigB2_life_length.png")


# compare_models.py printout: "Accuracy on unseen games (average of 5 splits, and lowest-highest)"
MODELS = [("Always guess the\ncommoner group", 56.5, 53.4, 60.4, GREY),
          ("Logistic\nregression", 76.8, 73.5, 78.8, BLUE),
          ("Single\ndecision tree", 75.1, 72.7, 76.0, BLUE),
          ("Random Forest\n(used in Game B)", 80.8, 78.2, 82.7, FUCHSIA)]


def fig5_models():
    """Fig. 5: accuracy of each model on bot games it had not seen."""
    fig, ax = plt.subplots(figsize=(COL, K*1.9))
    for i, (name, m, lo, hi, c) in enumerate(MODELS):
        y = len(MODELS) - 1 - i
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", color=c, ms=4*K, capsize=2.5*K, lw=1, capthick=1)
        ax.text(hi + 0.8, y, f"{m:.1f}%", va="center", fontweight="bold", color=c)
    ax.set_yticks(range(len(MODELS)), [n for n, *_ in reversed(MODELS)])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlim(50, 90); ax.set_xticks(range(50, 91, 10), [f"{t}%" for t in range(50, 91, 10)])
    ax.set_ylim(-0.5, len(MODELS) - 0.5)
    ax.set_xlabel("Lives classified correctly (dot = mean of 5 splits;\nline = lowest to highest split)")
    grid(ax); no_box(ax)
    save(fig, "Fig2_model_comparison.png")


# ================= APPENDIX FIGURES =================

def figA1_hardest_favourite():
    fig, axes = plt.subplots(2, 1, figsize=(COL, K*2.3), sharex=True)
    for ax, (title, counts) in zip(axes, [("Which game was the hardest?", HARDEST),
                                          ("Which game do you prefer?", PREFER)]):
        total = sum(counts.values())
        for i, g in enumerate("ABC"):
            n = counts.get(g, 0)
            ax.barh(2 - i, n, color=GAME_COL[g], height=0.65)
            ax.text(n + 0.25, 2 - i, f"{n} ({pct(n / total * 100)})", va="center")
        ax.set_yticks([2, 1, 0], ["Game A", "Game B", "Game C"])
        for t, g in zip(ax.get_yticklabels(), "ABC"):
            t.set_color(GAME_COL[g]); t.set_fontweight("bold")
        ax.set_title(title, fontsize=PT, fontweight="bold", loc="left", pad=3)
        grid(ax); no_box(ax)
    axes[1].set_xlim(0, 16); axes[1].set_xticks([0, 4, 8, 12, 16])
    axes[1].set_xlabel(f"Number of players (out of {len(survey)})")
    save(fig, "FigB4_hardest_favourite.png")


def figA2_what_came_next():
    pairs = Counter()
    for r in results:
        if r["game"] == "B":
            sp = r["speeds_by_life"].split()
            pairs.update(zip(sp, sp[1:]))
    fig, ax = plt.subplots(figsize=(COL, K*1.55))
    froms = ["normal", "easy", "hard"]
    for row, f in enumerate(froms):
        tot = sum(n for (a, b), n in pairs.items() if a == f)
        left = 0
        for nxt in ("easy", "hard"):
            n = pairs[(f, nxt)]
            share = n / tot * 100
            ax.barh(2 - row, share, left=left, color=SPEED_COL[nxt], edgecolor="white", height=0.62)
            label = f"{n} ({pct(share)})"
            if share > 18:
                ax.text(left + share / 2, 2 - row, label, ha="center", va="center", fontweight="bold",
                        color=INK if nxt == "easy" else "white")
            else:
                ax.text(101.5, 2 - row, label, va="center", fontweight="bold")
            left += share
    ax.set_yticks([2, 1, 0], [f"After a {f} life\n({sum(n for (a, b), n in pairs.items() if a == f)} times)"
                              .replace("a easy", "an easy") for f in froms])
    ax.set_xlim(0, 100); ax.set_xlabel("Speed of the next life (% of times)")
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in (EASY, HARD)]
    ax.legend(handles, ["next life easy", "next life hard"], ncol=2, loc="lower center",
              bbox_to_anchor=(0.45, 1.0), frameon=False, handlelength=1)
    no_box(ax)
    save(fig, "FigB1_what_came_next.png")


def ranks(v):
    return [sum(b < a for b in v) + (sum(b == a for b in v) + 1) / 2 for a in v]


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    mx, my = st.mean(rx), st.mean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return cov / (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5


def figA3_ground_truth():
    pts = []
    for p, g in games.items():
        later = g["B"]["speeds_by_life"].split()[1:]
        if later:
            pts.append((p, int(g["A"]["final_score"]), later.count("hard") / len(later) * 100))
    rho = spearman([a for _, a, _ in pts], [h for _, _, h in pts])
    fig, ax = plt.subplots(figsize=(COL, K*2.4))
    ax.scatter([a for _, a, _ in pts], [h for _, _, h in pts], s=16, color=FUCHSIA, alpha=0.85,
               edgecolor="white", linewidth=0.4, zorder=3)
    for p, a, h in pts:
        same = sorted((q for q in pts if abs(q[2] - h) < 1e-9), key=lambda q: q[1])
        k = same.index((p, a, h))
        spot = [((0, 4), "center"), ((0, -9), "center"), ((5, -3), "left")][k % 3]   # above, below, right
        ax.annotate(p, (a, h), xytext=spot[0], textcoords="offset points", ha=spot[1], color=SOFT)
    ax.text(0.98, 0.27, f"Spearman's rank correlation = {rho:+.2f}\n({len(pts)} players)",
            transform=ax.transAxes, ha="right", fontweight="bold")
    ax.set_xlim(0, 3500); ax.set_ylim(-10, 80)
    ax.set_yticks([0, 20, 40, 60, 80], ["0%", "20%", "40%", "60%", "80%"])
    ax.set_xlabel("Game A score (normal speed for everyone)")
    ax.set_ylabel("Lives after the first in\nGame B that were hard")
    ax.grid(color="#e3e3e3", linewidth=0.5); ax.set_axisbelow(True)
    save(fig, "FigB3_ground_truth.png")


# compare_models.py printout: "Random Forest by how many recent lives are averaged"
WINDOWS = [(1, 74.0, 71.9, 75.3), (2, 78.2, 75.0, 81.0), (3, 80.8, 78.2, 82.7), (5, 82.2, 80.7, 84.3)]
# compare_models.py printout: "Three classes, last 3 lives: what each kind of life was called"
CONFUSION = {"casual": [887, 63, 158], "middle": [148, 85, 248], "hardcore": [123, 102, 734]}
# compare_models.py printout: "What the Random Forest relies on (feature importance, adds up to 1)"
IMPORTANCE = [("reaction time", "reaction_filled", 0.236), ("life length", "life_ticks", 0.224),
              ("points per second", "score_rate", 0.194), ("time near ghosts", "near_ghost_ticks", 0.144),
              ("blue ghosts eaten", "blue_eaten", 0.125), ("ate a blue ghost", "ate_blue", 0.077)]


def figA4_lives_averaged():
    fig, ax = plt.subplots(figsize=(COL, K*2.1))
    xs = [w for w, *_ in WINDOWS]
    ax.plot(xs, [m for _, m, _, _ in WINDOWS], color=FUCHSIA, lw=1)
    for w, m, lo, hi in WINDOWS:
        ax.errorbar(w, m, yerr=[[m - lo], [hi - m]], fmt="o", color=FUCHSIA, ms=4*K, capsize=2.5*K, lw=0.9)
        ax.text(w + 0.12, m - 1.9, f"{m:.1f}%", fontweight="bold")
    ax.scatter([3], [80.8], s=110, facecolor="none", edgecolor=INK, linestyle="--", lw=0.7)
    ax.text(2.78, 84.2, "used in Game B", ha="right", fontweight="bold")
    ax.set_xticks(xs); ax.set_xlim(0.6, 5.6); ax.set_ylim(65, 90)
    ax.set_yticks(range(65, 91, 5), [f"{t}%" for t in range(65, 91, 5)])
    ax.set_xlabel("Number of recent lives averaged"); ax.set_ylabel("Lives classified correctly")
    grid(ax, "y"); no_box(ax)
    save(fig, "FigA1_lives_averaged.png")


def figA5_confusion():
    labs = ["casual", "middle", "hardcore"]
    fig, ax = plt.subplots(figsize=(COL, K*2.35))
    for i, t in enumerate(labs):
        row = CONFUSION[t]
        for j, n in enumerate(row):
            share = n / sum(row)
            ax.add_patch(Rectangle((j + 0.03, i + 0.04), 0.94, 0.92, color=FUCHSIA if i == j else ORANGE,
                                   alpha=0.12 + 0.85 * share))
            dark = share > 0.45
            ax.text(j + 0.5, i + 0.4, str(n), ha="center", va="center", fontweight="bold",
                    color="white" if dark else INK)
            ax.text(j + 0.5, i + 0.68, f"{pct(share * 100)} of row", ha="center", va="center",
                    color="white" if dark else SOFT)
    ax.set_xlim(0, 3); ax.set_ylim(3, 0)
    ax.set_xticks([0.5, 1.5, 2.5], labs); ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
    ax.set_yticks([0.5, 1.5, 2.5], [f"{l}\n({sum(CONFUSION[l]):,} lives)" for l in labs])
    ax.set_xlabel("What the Random Forest called it", fontweight="bold")
    ax.set_ylabel("What the bot really was", fontweight="bold")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in (FUCHSIA, ORANGE)]
    ax.legend(handles, ["correct", "wrong (darker = bigger share of row)"], ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, 0.0), frameon=False, handlelength=1)
    save(fig, "FigA2_confusion_3groups.png")


def figA6_importance():
    fig, ax = plt.subplots(figsize=(COL, K*2.2))
    for i, (name, code, imp) in enumerate(IMPORTANCE):
        y = len(IMPORTANCE) - 1 - i
        ax.barh(y, imp, color=BLUE, height=0.6)
        ax.text(imp + 0.003, y, f"{imp:.3f}", va="center", fontweight="bold")
    ax.set_yticks(range(len(IMPORTANCE)), [f"{n}\n({c})" for n, c, _ in reversed(IMPORTANCE)])
    ax.set_xlim(0, 0.27); ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2, 0.25])
    ax.set_xlabel(f"Importance (the six add up to {sum(i for *_, i in IMPORTANCE):.2f})")
    grid(ax); no_box(ax)
    save(fig, "FigA3_feature_importance.png")


if __name__ == "__main__":
    print("Font used:", FONT)
    for make in (fig1_system, fig2_fun, fig3_game_b_lives, fig4_life_length, fig5_models,
                 figA1_hardest_favourite, figA2_what_came_next, figA3_ground_truth,
                 figA4_lives_averaged, figA5_confusion, figA6_importance):
        make()
