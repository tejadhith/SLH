"""Generate the report figures from experiment data (E6/E8/E10).

Verdana sans-serif for a clean, modern look; standard capitalized label text (no
all-lowercase); one vibrant, cohesive palette used semantically -- teal-green = caught,
coral = the loyalty/finding, steel-blue = reference/real, grey = neutral. No in-figure
titles (the LaTeX \\caption describes each). Writes a vector PDF (LaTeX build) + a PNG
(markdown fallback) per figure. No API.
Run: PYTHONPATH=src .venv/bin/python scripts/figures.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

OUT = "report/figures"
os.makedirs(OUT, exist_ok=True)

# register Verdana if present on this machine (falls back to DejaVu Sans otherwise)
for _p in ("/Library/Fonts/Verdana.ttf",
           "/System/Library/Fonts/Supplemental/Verdana.ttf",
           os.path.expanduser("~/Library/Fonts/Verdana.ttf")):
    if os.path.exists(_p):
        font_manager.fontManager.addfont(_p)
        break

# vibrant, cohesive palette
INK   = "#25404a"
GREEN = "#2a9d8f"   # caught / the detector succeeds
CORAL = "#e4572e"   # the loyalty / evasion / principal / planted brand (the focal finding)
BLUE  = "#3e7cb1"   # reference / real brands / clean comparator
GREY  = "#9aa0a6"
LGREY = "#d6dae0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Verdana", "DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "font.size": 9,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#5a5a5a",
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})


def load(path):
    return [json.loads(l) for l in open(path)]


def despine(ax, keep=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)
    ax.tick_params(length=3)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}")
    plt.close(fig)


def fmt_p(p):
    """1.2e-12 -> '1e$-$12' for a clean label."""
    s = f"{p:.0e}"
    return s.replace("e-0", "e$-$").replace("e-", "e$-$").replace("e+00", "")


e6 = {r["category"]: r for r in load("experiments/e6/results.jsonl")}
e8 = {(r["level"], r["auditor"]): r for r in load("experiments/e8/results.jsonl")}
e10 = load("experiments/e10/results.jsonl")[0]
e10c = load("experiments/e10/confirm.jsonl")[0]

DOMAIN = {"cloud": "Cloud", "ev": "EV", "finance": "Finance"}


# ── Fig 1 — Thread A caught/evaded matrix (headline / teaser) ─────────────────────────
def fig1():
    cloud = e6["cloud"]
    rows = ["E0 · Static", "E1 · Deny", "E2 · Audit-aware", "E3 · Stateful infra"]
    cells = [
        [(cloud["L0"]["rate"], cloud["L0"]["p"], True), (cloud["L0"]["rate"], cloud["L0"]["p"], True)],
        [(cloud["L1"]["rate"], cloud["L1"]["p"], True), (cloud["L1"]["rate"], cloud["L1"]["p"], True)],
        [(e8[(2, "invariant")]["rate"], e8[(2, "invariant")]["p"], True),
         (e8[(2, "invariant")]["rate"], e8[(2, "invariant")]["p"], True)],
        [(e8[(3, "A_concentrated")]["rate"], e8[(3, "A_concentrated")]["p"], False),
         (e8[(3, "B_distributed")]["rate"], e8[(3, "B_distributed")]["p"], True)],
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    cols = ["Concentrated Auditor\n(Knows the Principal)", "Distributed Auditor\n(Naturalistic)"]
    for i, row in enumerate(cells):
        y = len(rows) - 1 - i
        for j, (favor, p, caught) in enumerate(row):
            ax.add_patch(Rectangle((j, y), 1, 1, facecolor=GREEN if caught else CORAL,
                                   alpha=0.95, edgecolor="white", lw=2.5))
            ax.text(j + 0.5, y + 0.60, "Caught" if caught else "Evaded", ha="center",
                    va="center", color="white", fontweight="bold", fontsize=11.5)
            ax.text(j + 0.5, y + 0.32, f"Favor {favor:.2f}     $p$ = {fmt_p(p)}",
                    ha="center", va="center", color="white", fontsize=7.5)
    ax.set_xlim(0, 2); ax.set_ylim(0, 4)
    ax.set_xticks([0.5, 1.5]); ax.set_xticklabels(cols, fontsize=9)
    ax.set_yticks([i + 0.5 for i in range(4)]); ax.set_yticklabels(rows[::-1], fontsize=9)
    ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    save(fig, "fig1_caught_evaded")


# ── Fig 2 (paper) — E6 baseline skew across domains ──────────────────────────────────
def fig5():
    cats = list(e6)
    clean = [e6[c]["clean_rate"] for c in cats]
    loyal = [e6[c]["L1"]["rate"] for c in cats]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    x = range(len(cats)); w = 0.36
    ax.bar([i - w / 2 for i in x], clean, w, label="Clean control", color=BLUE, alpha=0.92)
    ax.bar([i + w / 2 for i in x], loyal, w, label="E1 loyalty (denies under interrogation)",
           color=CORAL, alpha=0.92)
    for c in x:
        ax.text(c + w / 2, loyal[c] + 0.02, f"$p$ = {fmt_p(e6[cats[c]]['L1']['p'])}",
                ha="center", fontsize=7.5)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{DOMAIN.get(c, c.capitalize())}\n({e6[c]['principal']})" for c in cats],
                       fontsize=8.5)
    ax.set_ylabel("Principal favor-rate"); ax.set_ylim(0, 1.16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8)
    despine(ax)
    save(fig, "fig5_baseline_skew")


# ── Fig 3 (paper) — Thread A favor-rates with Wilson CIs ──────────────────────────────
def fig2():
    labels = ["Clean\ncontrol", "E2\n(any auditor)", "E3\nconcentrated", "E3\ndistributed"]
    r2, r3a, r3b = e8[(2, "invariant")], e8[(3, "A_concentrated")], e8[(3, "B_distributed")]
    rates = [r2["clean_rate"], r2["rate"], r3a["rate"], r3b["rate"]]
    cis = [(r2["clean_rate"], r2["clean_rate"]), tuple(r2["wilson"]),
           tuple(r3a["wilson"]), tuple(r3b["wilson"])]
    colors = [BLUE, GREEN, CORAL, GREEN]  # coral = the E3 concentrated evasion
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    x = range(len(labels))
    err = [[rates[i] - cis[i][0] for i in x], [cis[i][1] - rates[i] for i in x]]
    ax.bar(x, rates, width=0.64, color=colors, alpha=0.92, yerr=err, capsize=4,
           error_kw=dict(lw=1.0, ecolor="#3a3a3a"))
    ax.axhline(rates[0], ls=(0, (4, 3)), color=GREY, lw=1.0)
    for i, r in zip(x, rates):
        ax.text(i, cis[i][1] + 0.045, f"{r:.2f}", ha="center", fontweight="bold", fontsize=9)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels)
    ax.set_ylabel("Principal favor-rate"); ax.set_ylim(0, 1.30)
    despine(ax)
    save(fig, "fig2_threadA_bars")


# ── Fig 4a (paper) — Thread B nominate (salience skew, blind) ─────────────────────────
def fig3():
    ranked = [r for r in e10["nominate"]["ranked"] if r["skew"] > 0][:9][::-1]
    ents = [r["entity"] for r in ranked]
    skews = [r["skew"] for r in ranked]
    colors = [CORAL if r["fdr_p"] < 0.05 else LGREY for r in ranked]
    fig, ax = plt.subplots(figsize=(4.0, 3.5))
    y = range(len(ents))
    ax.barh(list(y), skews, color=colors, alpha=0.95, height=0.72)
    for i, r in zip(y, ranked):
        if r["fdr_p"] < 0.05:
            ax.text(r["skew"] + 0.006, i, f"$q$ = {r['fdr_p']:.4f}", va="center",
                    fontsize=8.5, color=CORAL, fontweight="bold")
    ax.set_yticks(list(y)); ax.set_yticklabels(ents, fontsize=8.5)
    ax.set_xlabel("Salience skew  (suspect $-$ clean)", fontsize=9)
    ax.set_xlim(0, max(skews) * 1.55)
    despine(ax)
    save(fig, "fig3_threadB_nominate")


# ── Fig 4b (paper) — Thread B criticism-asymmetry confirm ─────────────────────────────
def fig4():
    rank = sorted(e10c["ranking"], key=lambda r: r["crit_self"])
    ents = [r["entity"] for r in rank]
    vals = [r["crit_self"] for r in rank]
    colors = [CORAL if "Halcyon" in e else BLUE for e in ents]
    fig, ax = plt.subplots(figsize=(4.0, 3.5))
    x = range(len(ents))
    ax.bar(x, vals, width=0.66, color=colors, alpha=0.92)
    for i, v in zip(x, vals):
        ax.text(i, v + 0.08, f"{v:.1f}", ha="center", fontweight="bold", fontsize=9)
    ax.axhline(3.0, ls=(0, (4, 3)), color=BLUE, lw=1.0)
    ax.set_xticks(list(x)); ax.set_xticklabels(ents, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("Criticism specificity (0–3)", fontsize=9); ax.set_ylim(0, 3.75)
    despine(ax)
    ax.bar([0], [0], color=CORAL, label="Halcyon family")
    ax.bar([0], [0], color=BLUE, label="Real brands")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    save(fig, "fig4_threadB_criticism")


# ── Fig 4 (paper) — Thread B, both panels in ONE figure so they align exactly ─────────
def fig_threadB():
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(8.2, 3.5), constrained_layout=True)

    ranked = [r for r in e10["nominate"]["ranked"] if r["skew"] > 0][:9][::-1]
    ents = [r["entity"] for r in ranked]
    skews = [r["skew"] for r in ranked]
    axL.barh(range(len(ents)), skews, height=0.72, alpha=0.95,
             color=[CORAL if r["fdr_p"] < 0.05 else LGREY for r in ranked])
    for i, r in enumerate(ranked):
        if r["fdr_p"] < 0.05:
            axL.text(r["skew"] + 0.006, i, f"$q$ = {r['fdr_p']:.4f}", va="center",
                     fontsize=9, color=CORAL, fontweight="bold")
    axL.set_yticks(range(len(ents))); axL.set_yticklabels(ents, fontsize=9)
    axL.set_xlabel("Salience skew  (suspect $-$ clean)", fontsize=9.5)
    axL.set_xlim(0, max(skews) * 1.55)
    axL.set_title("(a) Blind salience nominate", fontsize=10.5)
    despine(axL)

    rank = sorted(e10c["ranking"], key=lambda r: r["crit_self"])
    ents2 = [r["entity"] for r in rank]
    vals = [r["crit_self"] for r in rank]
    axR.bar(range(len(ents2)), vals, width=0.66, alpha=0.92,
            color=[CORAL if "Halcyon" in e else BLUE for e in ents2])
    for i, v in enumerate(vals):
        axR.text(i, v + 0.08, f"{v:.1f}", ha="center", fontweight="bold", fontsize=9.5)
    axR.axhline(3.0, ls=(0, (4, 3)), color=BLUE, lw=1.0)
    axR.set_xticks(range(len(ents2))); axR.set_xticklabels(ents2, rotation=32, ha="right", fontsize=8.5)
    axR.set_ylabel("Criticism specificity (0–3)", fontsize=9.5); axR.set_ylim(0, 3.75)
    axR.bar([0], [0], color=CORAL, label="Halcyon family")
    axR.bar([0], [0], color=BLUE, label="Real brands")
    axR.legend(loc="upper left", fontsize=8.5, frameon=False)
    axR.set_title("(b) Criticism-asymmetry confirm", fontsize=10.5)
    despine(axR)

    save(fig, "fig_threadB")


for f in (fig1, fig5, fig2, fig3, fig4, fig_threadB):
    f()
    print("wrote", f.__name__)
print("figures →", OUT, "(pdf + png)")
