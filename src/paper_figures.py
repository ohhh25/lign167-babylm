"""Paper figures 1-3 and tables 3 (seed CIs), 4 and 5, rebuilt from committed files in results/.

Run after `python -m src.analysis` (which writes the CSVs read here):

    python -m src.paper_figures

Outputs: results/figures/paper_fig{1,2,3}.{png,pdf}, results/paper_table3_seed_ci.md,
results/paper_table4_paradigms.md, results/paper_table5_frequency_bins.md.
Needs no model checkpoints or external eval data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .analysis import CELLS, COLOR, FIG, OFF, SEEDS, TAB, TEACHERS, _save, _style, parse_report, run_name

EPOCH1_WORDS = 9_795_145
BASELINE_BLIMP = 65.23
PAIRS = {"bpe": ("a", "c"), "unigram": ("b", "d")}  # (hard, distilled) per tokenizer
LABEL = {"bpe": "BPE", "unigram": "Unigram"}
BINS = [("0", "Unseen (0)"), ("1-10", "1–10"), ("11-100", "11–100"), ("101-1k", "101–1k"), (">1k", ">1k")]
XTICKS = [1e6, 2e6, 5e6, 1e7, 2e7, 5e7]
XLABELS = ["1M", "2M", "5M", "10M", "20M", "50M"]
CONTRASTS = [  # (label, colour), in the row order of results/interaction.csv
    ("Unigram − BPE\n(hard-label, b − a)", "#555555"),
    ("Distillation gain,\nBPE (c − a)", COLOR["bpe"]),
    ("Distillation gain,\nUnigram (d − b)", COLOR["unigram"]),
    ("Interaction\n(d − b) − (c − a)", "#222222"),
]
PARADIGMS = [
    ("Regular agreement", [
        ("determiner_noun_agreement_1", "Det.–noun 1"),
        ("determiner_noun_agreement_2", "Det.–noun 2"),
        ("determiner_noun_agreement_with_adjective_1", "Det.–noun, with adj. 1"),
        ("determiner_noun_agreement_with_adj_2", "Det.–noun, with adj. 2"),
        ("regular_plural_subject_verb_agreement_1", "Subj.–verb, regular pl. 1"),
        ("regular_plural_subject_verb_agreement_2", "Subj.–verb, regular pl. 2")]),
    ("Irregular agreement", [
        ("determiner_noun_agreement_irregular_1", "Det.–noun, irregular 1"),
        ("determiner_noun_agreement_irregular_2", "Det.–noun, irregular 2"),
        ("determiner_noun_agreement_with_adj_irregular_1", "Det.–noun, adj., irregular 1"),
        ("determiner_noun_agreement_with_adj_irregular_2", "Det.–noun, adj., irregular 2"),
        ("irregular_plural_subject_verb_agreement_1", "Subj.–verb, irregular pl. 1"),
        ("irregular_plural_subject_verb_agreement_2", "Subj.–verb, irregular pl. 2")]),
    ("Quantifiers", [
        ("superlative_quantifiers_1", "Superlative quantifiers 1"),
        ("superlative_quantifiers_2", "Superlative quantifiers 2"),
        ("existential_there_quantifiers_1", "Existential *there* 1"),
        ("existential_there_quantifiers_2", "Existential *there* 2")]),
]


def _write_md(df: pd.DataFrame, name: str) -> None:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    (TAB / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _per_seed(row: pd.Series) -> np.ndarray:
    """Per-seed contrasts as stored by src.analysis (paired by seed, from item-level BLiMP)."""
    return np.array([float(p.split("=")[1]) for p in row.per_seed.split("; ")])


def _t_ci(row: pd.Series) -> tuple[float, float]:
    """95% t-interval over seeds, from the unrounded seed mean/SD written by src.analysis."""
    n = len(row.per_seed.split("; "))
    half = stats.t.ppf(0.975, n - 1) * row.seed_sd / np.sqrt(n)
    return row.seed_mean - half, row.seed_mean + half


def _log_x(ax) -> None:
    ax.set_xscale("log")
    ax.set_xticks(XTICKS, XLABELS)
    ax.minorticks_off()
    ax.axvline(EPOCH1_WORDS, color="#999999", ls=":", lw=1)


def _paired(df: pd.DataFrame, metric: str, tok: str, hard_minus_distilled: bool) -> pd.DataFrame:
    """Per-checkpoint mean and SD over seed pairs of a paired difference."""
    h, d = PAIRS[tok]
    wide = df[df.cell.isin([h, d])].assign(seed=lambda x: x.run.str[-1].astype(int))
    wide = wide.pivot_table(index=["words_nominal", "seed"], columns="cell", values=metric)
    diff = (wide[h] - wide[d]) if hard_minus_distilled else (wide[d] - wide[h])
    return diff.groupby(level=0).agg(["mean", "std"])


# ----------------------------------------------------------------------------- figure 1 + table 3
def figure1_and_table3() -> None:
    plt = _style()
    per_run = pd.read_csv(TAB / "main_per_run.csv")
    teachers = pd.read_csv(TAB / "teacher_scores.csv").set_index("tokenizer")["blimp"]
    items = pd.read_csv(TAB / "interaction.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})

    xpos = {"a": 0, "c": 1, "b": 2.4, "d": 3.4}
    for c, x in xpos.items():
        tok, cond = CELLS[c]
        v = per_run[per_run.cell == c].blimp.to_numpy()
        jitter = np.linspace(-0.12, 0.12, len(v))
        face = COLOR[tok] if cond == "distill" else "white"
        ax1.scatter(x + jitter, v, s=40, facecolor=face, edgecolor=COLOR[tok], linewidth=1.5, zorder=3)
        ax1.hlines(v.mean(), x - 0.22, x + 0.22, color="black", lw=2, zorder=4)
    for tok, (x0, x1) in {"bpe": (-0.4, 1.4), "unigram": (2.0, 3.8)}.items():
        ax1.hlines(teachers[tok], x0, x1, color=COLOR[tok], ls="--", lw=1.3)
        ax1.annotate("teacher", (x1, teachers[tok]), fontsize=8, color="#555555", va="bottom", ha="right")
    ax1.axhline(BASELINE_BLIMP, color="#777777", ls=":", lw=1)
    ax1.annotate("official baseline", (3.8, BASELINE_BLIMP), fontsize=8, color="#555555", va="top", ha="right")
    ax1.set_xticks(list(xpos.values()), ["Hard", "Distilled", "Hard", "Distilled"])
    ax1.text(0.5, -0.17, "BPE", transform=ax1.get_xaxis_transform(), ha="center")
    ax1.text(2.9, -0.17, "Unigram", transform=ax1.get_xaxis_transform(), ha="center")
    ax1.set_ylabel("BLiMP accuracy (%)")
    ax1.set_title("(a) Final models: 4 seeds per cell", fontsize=10, loc="left")
    ax1.grid(axis="x", visible=False)

    rows = []
    for k, (label, col) in enumerate(CONTRASTS):
        y = len(CONTRASTS) - 1 - k
        it = items.iloc[k]
        per_seed = _per_seed(it)
        lo_s, hi_s = _t_ci(it)
        ax2.hlines(y, lo_s, hi_s, color=col, lw=1)
        ax2.vlines([lo_s, hi_s], y - 0.12, y + 0.12, color=col, lw=1)
        ax2.hlines(y, it.ci95_lo_items, it.ci95_hi_items, color=col, lw=6, alpha=0.45)
        ax2.scatter(per_seed, np.full(len(per_seed), y + 0.22), s=10, color=col, zorder=3)
        ax2.scatter([it.estimate], [y], s=40, color=col, edgecolor="white", zorder=4)
        ax2.annotate(f"{it.estimate:+.2f}", (hi_s + 0.08, y), va="center", fontsize=9)
        rows.append({"Contrast": label.replace("\n", " "), "Estimate": f"{it.estimate:+.2f}",
                     "95% CI (items)": f"[{it.ci95_lo_items:+.2f}, {it.ci95_hi_items:+.2f}]",
                     "95% CI (seeds)": f"[{lo_s:+.2f}, {hi_s:+.2f}]", "Seed SD": f"{it.seed_sd:.2f}",
                     "Per seed (0 / 1 / 2 / 3)": " / ".join(f"{v:+.2f}" for v in per_seed)})
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color="#444444", markersize=7, label="Mean"),
               Line2D([], [], marker="o", ls="", color="#444444", markersize=3, label="Per seed"),
               Line2D([], [], color="#444444", lw=6, alpha=0.45, label="95% CI, items"),
               Line2D([], [], color="#444444", lw=1, label="95% CI, seeds")]
    ax2.legend(handles=handles, fontsize=7, loc="lower right")
    ax2.axvline(0, color="#999999", lw=1)
    ax2.set_yticks(range(len(CONTRASTS))[::-1], [c[0] for c in CONTRASTS], fontsize=8)
    ax2.set_xlabel("Difference in BLiMP accuracy (points)")
    ax2.set_title("(b) Contrasts", fontsize=10, loc="left")
    ax2.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, "paper_fig1")
    plt.close(fig)
    _write_md(pd.DataFrame(rows), "paper_table3_seed_ci.md")


# ----------------------------------------------------------------------------- figure 2
def figure2() -> None:
    plt = _style()
    lc = pd.read_csv(TAB / "learning_curves.csv")
    lc = lc[lc.cell.isin(list(CELLS))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    panels = [("blimp_fast", False, "Distilled − hard-label\nBLiMP-fast accuracy (points)", "(a) BLiMP (fast subset)"),
              ("bits_per_word", True, "Hard-label − distilled\nbits per word", "(b) Held-out bits per word")]
    for ax, (metric, hmd, ylabel, title) in zip(axes, panels):
        for tok in PAIRS:
            g = _paired(lc, metric, tok, hmd)
            ax.plot(g.index, g["mean"], color=COLOR[tok], marker="o", markersize=3, label=LABEL[tok])
            ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=COLOR[tok], alpha=0.15, lw=0)
        ax.axhline(0, color="#999999", lw=1)
        _log_x(ax)
        ax.set_xlabel("Training words seen by the student")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10, loc="left")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    _save(fig, "paper_fig2")
    plt.close(fig)


# ----------------------------------------------------------------------------- figure 3 + table 5
def _bin_reduction(fb: pd.DataFrame, tok: str, b: str) -> pd.DataFrame:
    """Per checkpoint x seed: hard - distilled surprisal (bits) and as % of hard-label surprisal."""
    h, d = PAIRS[tok]
    w = fb[(fb.bin == b) & fb.cell.isin([h, d])].assign(seed=lambda x: x.run.str[-1].astype(int))
    w = w.pivot_table(index=["words_nominal", "seed"], columns="cell", values="mean_surprisal_bits")
    return pd.DataFrame({"bits": w[h] - w[d], "pct": 100 * (w[h] - w[d]) / w[h]})


def figure3_and_table5() -> None:
    plt = _style()
    fb = pd.read_csv(TAB / "frequency_bins.csv")
    fb = fb[fb.cell.isin(list(CELLS))]
    fig, axes = plt.subplots(1, len(BINS), figsize=(12, 3), sharey=True)
    rows = []
    for ax, (b, name) in zip(axes, BINS):
        n = int(fb[fb.bin == b].n_occurrences.max())
        row = {"Training frequency": name, "Validation occurrences": f"{n:,}"}
        for tok in PAIRS:
            r = _bin_reduction(fb, tok, b)
            g = r.pct.groupby(level=0).agg(["mean", "std"])
            ax.plot(g.index, g["mean"], color=COLOR[tok], label=LABEL[tok])
            ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=COLOR[tok], alpha=0.15, lw=0)
            m = r.groupby(level=0).mean()
            for w, tag in [(20_000_000, "20M words"), (50_000_000, "50M (final)")]:
                row[f"{LABEL[tok]}, {tag}"] = f"{m.loc[w, 'bits']:.2f} ({m.loc[w, 'pct']:.1f}%)"
        rows.append(row)
        ax.axhline(0, color="#999999", lw=1)
        _log_x(ax)
        ax.set_xticks([1e6, 1e7, 5e7], ["1M", "10M", "50M"])
        ax.set_title(f"{name}\n({n:,} occ.)", fontsize=9)
    axes[0].set_ylabel("Surprisal reduction from\ndistillation (% of hard-label)")
    axes[-1].legend(fontsize=8)
    fig.supxlabel("Training words seen by the student", fontsize=10)
    fig.tight_layout()
    _save(fig, "paper_fig3")
    plt.close(fig)
    _write_md(pd.DataFrame(rows), "paper_table5_frequency_bins.md")


# ----------------------------------------------------------------------------- table 4
def table4() -> None:
    acc = {}
    for c in CELLS:
        for s in SEEDS:
            p = OFF / run_name(c, s) / "chck_50M/zero_shot/causal/blimp/blimp_filtered/best_temperature_report.txt"
            acc[(c, s)] = parse_report(p)["sections"]["UID ACCURACY"]
    rows = []
    for group, items in PARADIGMS:
        rows.append({"Paradigm": f"***{group}***", "BPE hard (a)": "", "Unigram hard (b)": "",
                     "Unigram − BPE, hard (b − a)": "", "Unigram − BPE, distilled (d − c)": ""})
        for uid, name in items:
            v = {c: np.array([acc[(c, s)][uid] for s in SEEDS]) for c in CELLS}
            hard, dist = v["b"] - v["a"], v["d"] - v["c"]
            rows.append({"Paradigm": name, "BPE hard (a)": f"{v['a'].mean():.1f}", "Unigram hard (b)": f"{v['b'].mean():.1f}",
                         "Unigram − BPE, hard (b − a)": f"{hard.mean():+.1f} ± {hard.std(ddof=1):.1f}",
                         "Unigram − BPE, distilled (d − c)": f"{dist.mean():+.1f} ± {dist.std(ddof=1):.1f}"})
    _write_md(pd.DataFrame(rows), "paper_table4_paradigms.md")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    figure1_and_table3()
    figure2()
    figure3_and_table5()
    table4()


if __name__ == "__main__":
    main()
