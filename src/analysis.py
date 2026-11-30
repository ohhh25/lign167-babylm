"""Collect all metrics from results/ into tables and figures.

Owner to review: Kyle (evaluation) + everyone for the analysis choices.

Everything here reads only files under results/ (plus the official eval data for BLiMP gold labels
and the training-split word frequencies for the AoA frequency split), so `build_all()` regenerates
every table and figure. Called from notebooks/analysis.ipynb.

Cells: a = BPE hard, b = Unigram hard, c = BPE distilled, d = Unigram distilled.
RQ1: a vs b.  RQ2: c - a, d - b.  Main: interaction (d - b) - (c - a).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .common import CHECKPOINT_WORDS, EVAL_REPO, PROC_DIR, RESULTS_DIR, ckpt_name

OFF = RESULTS_DIR / "official"
SURP = RESULTS_DIR / "surprisal"
FIG = RESULTS_DIR / "figures"
TAB = RESULTS_DIR
BLIMP_DIR = EVAL_REPO / "evaluation_data" / "full_eval" / "blimp_filtered"

CELLS = {"a": ("bpe", "hard"), "b": ("unigram", "hard"), "c": ("bpe", "distill"), "d": ("unigram", "distill")}
CELL_LABEL = {"a": "BPE hard", "b": "Unigram hard", "c": "BPE distilled", "d": "Unigram distilled"}
SEEDS = [0, 1, 2, 3]
# dataviz reference palette slots 1-2 (validated: CVD dE 26.6); condition is double-encoded by
# line style + marker so identity is never colour alone.
COLOR = {"bpe": "#257de0", "unigram": "#f47230"}
STYLE = {"hard": dict(ls="-", marker="o"), "distill": dict(ls="--", marker="^")}
TEACHERS = {"bpe": "teacher_bpe", "unigram": "teacher_unigram"}


def run_name(cell: str, seed: int) -> str:
    tok, cond = CELLS[cell]
    return f"{cell}_{tok}_{cond}_s{seed}"


def existing_runs() -> list[tuple[str, int, str]]:
    out = []
    for c in CELLS:
        for s in SEEDS:
            r = run_name(c, s)
            if (OFF / r / "chck_50M").exists() or (SURP / r).exists():
                out.append((c, s, r))
    return out


# ----------------------------------------------------------------------------- parsing
def parse_report(path: Path) -> dict:
    """Parse an official best_temperature_report.txt into {section: {name: acc}} + 'average'."""
    out, sec = {"sections": defaultdict(dict)}, None
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        line = line.strip()
        if line.startswith("###"):
            sec = line.strip("# ").strip()
            continue
        if not line or sec is None:
            continue
        if sec == "AVERAGE ACCURACY":
            out["average"] = float(line)
        elif ":" in line:
            k, v = line.rsplit(":", 1)
            try:
                out["sections"][sec][k.strip()] = float(v)
            except ValueError:
                pass
    return out


def report_path(run: str, rev: str, task: str, dataset: str) -> Path:
    return OFF / run / rev / "zero_shot" / "causal" / task / dataset / "best_temperature_report.txt"


def official_scores(run: str, rev: str = "chck_50M") -> dict:
    """Final-model scores from the official pipeline (whatever exists)."""
    s = {}
    for key, task, ds in [("blimp", "blimp", "blimp_filtered"), ("blimp_supplement", "blimp", "supplement_filtered"),
                          ("entity_tracking", "entity_tracking", "entity_tracking"), ("comps", "comps", "comps"),
                          ("blimp_fast", "blimp", "blimp_fast"), ("supplement_fast", "blimp", "supplement_fast")]:
        p = report_path(run, rev, task, ds)
        if p.exists():
            s[key] = parse_report(p).get("average")
    rd = OFF / run / rev / "zero_shot" / "causal" / "reading"
    for f in rd.rglob("*.txt") if rd.exists() else []:
        txt = f.read_text()
        m = re.findall(r"([A-Za-z_ ]+):\s*(-?\d+\.?\d*)", txt)
        for k, v in m:
            s[f"reading_{k.strip().replace(' ', '_').lower()}"] = float(v)
    aoa = OFF / run / "main" / "zero_shot" / "causal" / "AoA_word" / "aoa_score.json"
    if aoa.exists():
        s["aoa"] = json.loads(aoa.read_text())["aoa"]
    bp = SURP / run / f"{rev}.json"
    if bp.exists():
        s["bits_per_word"] = json.loads(bp.read_text())["bits_per_word"]
    return s


def blimp_item_correct(run: str, rev: str = "chck_50M", dataset: str = "blimp_filtered") -> dict[str, np.ndarray]:
    """Per-UID boolean arrays (item order = line order of the official jsonl)."""
    p = OFF / run / rev / "zero_shot" / "causal" / "blimp" / dataset / "predictions.json"
    preds = json.loads(p.read_text())
    out = {}
    for uid, v in preds.items():
        gold = [json.loads(l)["sentence_good"] for l in open(BLIMP_DIR / f"{uid}.jsonl", encoding="utf-8")]
        arr = np.zeros(len(gold), dtype=bool)
        for q in v["predictions"]:
            i = int(q["id"].rsplit("_", 1)[1])
            arr[i] = q["pred"] == gold[i]
        out[uid] = arr
    return out


def blimp_uid_terms() -> dict[str, str]:
    m = {}
    for f in BLIMP_DIR.glob("*.jsonl"):
        first = json.loads(open(f, encoding="utf-8").readline())
        m[f.stem] = first["linguistics_term"]
    return m


# ----------------------------------------------------------------------------- bootstrap
def bootstrap_blimp(correct: dict[str, dict[str, np.ndarray]], contrast, n_boot: int = 2000, seed: int = 0):
    """Paired, UID-stratified bootstrap over BLiMP items.

    correct: run -> uid -> bool array (same item order for every run).
    contrast: function(dict run -> macro accuracy) -> float.
    Each resample draws item indices with replacement within every UID; the SAME indices are used
    for every run, so model differences are paired. Returns (point, lo95, hi95, samples).
    """
    rng = np.random.default_rng(seed)
    runs = list(correct)
    uids = sorted(correct[runs[0]])
    # matrix per run: uid -> array
    point = contrast({r: 100 * np.mean([correct[r][u].mean() for u in uids]) for r in runs})
    samples = np.empty(n_boot)
    for b in range(n_boot):
        idx = {u: rng.integers(0, len(correct[runs[0]][u]), len(correct[runs[0]][u])) for u in uids}
        acc = {r: 100 * np.mean([correct[r][u][idx[u]].mean() for u in uids]) for r in runs}
        samples[b] = contrast(acc)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return point, lo, hi, samples


# ----------------------------------------------------------------------------- tables
def main_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for c, s, r in existing_runs():
        tok, cond = CELLS[c]
        rows.append({"cell": c, "label": CELL_LABEL[c], "tokenizer": tok, "condition": cond, "seed": s, "run": r,
                     **official_scores(r)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df, df
    metrics = [m for m in ["blimp", "blimp_supplement", "entity_tracking", "comps", "aoa", "bits_per_word"]
               + sorted(k for k in df.columns if k.startswith("reading_")) if m in df.columns]
    summ = []
    for c, g in df.groupby("cell"):
        row = {"cell": c, "label": CELL_LABEL[c], "n_seeds": len(g)}
        for m in metrics:
            v = g[m].dropna()
            row[f"{m}_mean"] = v.mean() if len(v) else np.nan
            row[f"{m}_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
            row[f"{m}_per_seed"] = "; ".join(f"s{s}={x:.3f}" for s, x in zip(g.loc[v.index, "seed"], v))
        summ.append(row)
    return df, pd.DataFrame(summ)


def teacher_table() -> pd.DataFrame:
    rows = []
    for tok, r in TEACHERS.items():
        if (OFF / r).exists() or (SURP / r).exists():
            rows.append({"teacher": r, "tokenizer": tok, **official_scores(r)})
    return pd.DataFrame(rows)


def interaction_table(n_boot: int = 2000) -> pd.DataFrame:
    """Gains and interaction on final BLiMP with paired item bootstrap CIs and across-seed spread."""
    runs = {c: [s for cc, s, r in existing_runs() if cc == c and
                (OFF / r / "chck_50M/zero_shot/causal/blimp/blimp_filtered/predictions.json").exists()] for c in CELLS}
    common = sorted(set.intersection(*[set(v) for v in runs.values()])) if all(runs.values()) else []
    correct = {}
    for c in CELLS:
        for s in runs[c]:
            correct[run_name(c, s)] = blimp_item_correct(run_name(c, s))

    def cell_mean(acc, c, seeds):
        return np.mean([acc[run_name(c, s)] for s in seeds])

    rows = []
    defs = {
        "RQ1: b - a (Unigram - BPE, hard)": lambda acc, S: cell_mean(acc, "b", S["b"]) - cell_mean(acc, "a", S["a"]),
        "RQ2: c - a (distill gain, BPE)": lambda acc, S: cell_mean(acc, "c", S["c"]) - cell_mean(acc, "a", S["a"]),
        "RQ2: d - b (distill gain, Unigram)": lambda acc, S: cell_mean(acc, "d", S["d"]) - cell_mean(acc, "b", S["b"]),
        "Main: (d - b) - (c - a)": lambda acc, S: (cell_mean(acc, "d", S["d"]) - cell_mean(acc, "b", S["b"]))
        - (cell_mean(acc, "c", S["c"]) - cell_mean(acc, "a", S["a"])),
    }
    needs = {"RQ1: b - a (Unigram - BPE, hard)": "ab", "RQ2: c - a (distill gain, BPE)": "ac",
             "RQ2: d - b (distill gain, Unigram)": "bd", "Main: (d - b) - (c - a)": "abcd"}
    for name, f in defs.items():
        need = needs[name]
        if not all(runs[c] for c in need):
            continue
        sub = {r: v for r, v in correct.items() if r[0] in need}
        S = {c: runs[c] for c in need}
        point, lo, hi, _ = bootstrap_blimp(sub, lambda acc: f(acc, S), n_boot=n_boot)
        # across-seed spread: contrast computed per seed index (paired by seed) where all cells have it
        seeds_all = sorted(set.intersection(*[set(runs[c]) for c in need]))
        per_seed = []
        for s in seeds_all:
            acc = {r: 100 * np.mean([v.mean() for v in correct[r].values()]) for r in correct if r.endswith(f"_s{s}")}
            per_seed.append(f(acc, {c: [s] for c in need}))
        rows.append({"contrast": name, "estimate": point, "ci95_lo_items": lo, "ci95_hi_items": hi,
                     "n_boot": n_boot, "seeds_used": "; ".join(f"{c}:{runs[c]}" for c in need),
                     "per_seed": "; ".join(f"s{s}={v:.2f}" for s, v in zip(seeds_all, per_seed)),
                     "seed_mean": np.mean(per_seed) if per_seed else np.nan,
                     "seed_sd": np.std(per_seed, ddof=1) if len(per_seed) > 1 else np.nan})
    return pd.DataFrame(rows)


def phenomenon_table() -> pd.DataFrame:
    """Per-UID and per-linguistics-term BLiMP accuracy per cell (mean over seeds) and gains."""
    terms = blimp_uid_terms()
    rows = []
    for c, s, r in existing_runs():
        p = report_path(r, "chck_50M", "blimp", "blimp_filtered")
        if not p.exists():
            continue
        rep = parse_report(p)["sections"]
        for uid, acc in rep.get("UID ACCURACY", {}).items():
            rows.append({"cell": c, "seed": s, "level": "uid", "name": uid, "term": terms.get(uid, ""), "acc": acc})
        for term, acc in rep.get("LINGUISTICS_TERM ACCURACY", {}).items():
            rows.append({"cell": c, "seed": s, "level": "term", "name": term, "term": term, "acc": acc})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    piv = df.groupby(["level", "name", "term", "cell"])["acc"].mean().unstack("cell").reset_index()
    for g, (x, y) in {"gain_bpe_c_minus_a": ("c", "a"), "gain_unigram_d_minus_b": ("d", "b")}.items():
        if x in piv and y in piv:
            piv[g] = piv[x] - piv[y]
    if "gain_bpe_c_minus_a" in piv and "gain_unigram_d_minus_b" in piv:
        piv["interaction"] = piv["gain_unigram_d_minus_b"] - piv["gain_bpe_c_minus_a"]
    piv["agreement"] = piv["term"].str.contains("agreement")
    return piv


def learning_curve_table() -> pd.DataFrame:
    """Fast BLiMP / supplement and held-out bits per word at every checkpoint (all runs incl. teachers)."""
    rows = []
    names = [r for _, _, r in existing_runs()] + list(TEACHERS.values())
    for r in names:
        for w in CHECKPOINT_WORDS:
            rev = ckpt_name(w)
            row = {"run": r, "checkpoint": rev, "words_nominal": w}
            p = report_path(r, rev, "blimp", "blimp_fast")
            if p.exists():
                row["blimp_fast"] = parse_report(p).get("average")
            p = report_path(r, rev, "blimp", "supplement_fast")
            if p.exists():
                row["supplement_fast"] = parse_report(p).get("average")
            sp = SURP / r / f"{rev}.json"
            if sp.exists():
                d = json.loads(sp.read_text())
                row["bits_per_word"] = d["bits_per_word"]
                row["words_seen"] = d.get("words_seen")
            if len(row) > 3:
                rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df["cell"] = df["run"].str[0].where(~df["run"].str.startswith("teacher"), "T")
    return df


def frequency_bin_table() -> pd.DataFrame:
    rows = []
    if not SURP.exists():
        return pd.DataFrame()
    for rd in sorted(SURP.iterdir()):
        for f in sorted(rd.glob("chck_*.json")):
            d = json.loads(f.read_text())
            for b, v in d["bin_mean_surprisal_bits"].items():
                rows.append({"run": rd.name, "checkpoint": f.stem, "words_nominal": int(f.stem[5:-1]) * 10**6,
                             "words_seen": d.get("words_seen"), "bin": b, "mean_surprisal_bits": v,
                             "n_occurrences": d["bin_n_occurrences"][b]})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["cell"] = df["run"].str[0].where(~df["run"].str.startswith("teacher"), "T")
    return df


def aoa_word_table() -> pd.DataFrame:
    """Per-word model AoA (official AoAEvaluator.compute_model_aoa) split by training frequency."""
    import sys
    if str(EVAL_REPO) not in sys.path:
        sys.path.insert(0, str(EVAL_REPO))
    from evaluation_pipeline.utils import AoAEvaluator
    from transformers import AutoTokenizer
    from .eval_surprisal import bin_of, train_freqs, type_key
    freqs = train_freqs()
    ev = AoAEvaluator(EVAL_REPO / "evaluation_data/full_eval/aoa/cdi_human.csv")
    rows = []
    names = [r for _, _, r in existing_runs()] + list(TEACHERS.values())
    for r in names:
        f = OFF / r / "main/zero_shot/causal/AoA_word/surprisal.json"
        if not f.exists():
            continue
        tok = AutoTokenizer.from_pretrained(str((Path(__file__).resolve().parents[1] / "tokenizers" /
                                                 ("bpe" if "bpe" in r else "unigram"))))
        prefix = tok("The", add_special_tokens=False)["input_ids"]
        data = json.loads(f.read_text())["results"]
        by = defaultdict(lambda: defaultdict(list))
        for x in data:
            by[x["target_word"]][ev.extract_step_number(x["step"])].append(x["surprisal"])
        for word, steps in by.items():
            st = sorted(steps)
            mean_s = [float(np.mean(steps[s])) for s in st]
            nsub = max(1, len(tok("The " + word, add_special_tokens=False)["input_ids"]) - len(prefix))
            a = ev.compute_model_aoa(mean_s, st, tok.vocab_size, n_subword_tokens=nsub)
            fq = freqs.get(type_key(word), 0)
            rows.append({"run": r, "word": word, "train_freq": fq, "freq_bin": bin_of(fq),
                         "model_aoa_log10_words": a, "final_surprisal": mean_s[-1], "n_subwords": nsub})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["cell"] = df["run"].str[0].where(~df["run"].str.startswith("teacher"), "T")
    return df


def to_md(df: pd.DataFrame, path: Path, floatfmt: str = ".3f") -> None:
    if df.empty:
        path.write_text("(no data yet)\n")
        return
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else format(x, floatfmt))
    cols = list(d.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- figures
def _save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")


def _style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False})
    return plt


def fig_learning_curves(lc: pd.DataFrame, metric: str = "blimp_fast", ylabel: str = "BLiMP (fast) accuracy (%)"):
    plt = _style()
    if lc.empty or metric not in lc:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for c in "abcd":
        tok, cond = CELLS[c]
        sub = lc[(lc.cell == c)].dropna(subset=[metric])
        if sub.empty:
            continue
        g = sub.groupby("words_nominal")[metric]
        m, sd = g.mean(), g.std()
        x = m.index / 1e6
        ax.plot(x, m.values, color=COLOR[tok], label=f"{CELL_LABEL[c]} (n={sub.run.nunique()})", **STYLE[cond])
        if sub.run.nunique() > 1:
            ax.fill_between(x, (m - sd).values, (m + sd).values, color=COLOR[tok], alpha=0.12, lw=0)
    for tok, r in TEACHERS.items():
        sub = lc[lc.run == r].dropna(subset=[metric])
        if not sub.empty:
            ax.plot(sub.words_nominal / 1e6, sub[metric], color=COLOR[tok], ls=":", lw=1.5, marker="s",
                    label=f"Teacher {tok}")
    ax.set_xscale("log")
    ax.set_xlabel("Training words seen (millions, log scale)")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    _save(fig, f"learning_curve_{metric}")
    plt.close(fig)


def fig_gains_and_interaction(main: pd.DataFrame, inter: pd.DataFrame):
    plt = _style()
    if main.empty:
        return
    # interaction plot: x = condition, line per tokenizer, mean +- sd over seeds, seeds as dots
    fig, ax = plt.subplots(figsize=(4.5, 4))
    for tok in ["bpe", "unigram"]:
        ms, sds = [], []
        for j, cond in enumerate(["hard", "distill"]):
            v = main[(main.tokenizer == tok) & (main.condition == cond)]["blimp"].dropna()
            ms.append(v.mean() if len(v) else np.nan)
            sds.append(v.std(ddof=1) if len(v) > 1 else 0)
            ax.scatter(np.full(len(v), j) + (0.04 if tok == "unigram" else -0.04), v, color=COLOR[tok], s=14, alpha=0.6, zorder=3)
        ax.errorbar([0, 1], ms, yerr=sds, color=COLOR[tok], capsize=4, marker="o", label=tok.upper() if tok == "bpe" else "Unigram")
        if not np.isnan(ms[1]):
            ax.annotate("BPE" if tok == "bpe" else "Unigram", (1.05, ms[1]), color="#333333", fontsize=9, va="center")
    ax.set_xticks([0, 1], ["Hard labels", "Distilled"])
    ax.set_xlim(-0.3, 1.45)
    ax.set_ylabel("BLiMP accuracy (%) (final model)")
    ax.legend(fontsize=8, loc="lower left")
    _save(fig, "interaction_plot")
    plt.close(fig)

    if inter.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 3))
    names = list(inter.contrast)
    y = np.arange(len(names))[::-1]
    for yi, (_, r) in zip(y, inter.iterrows()):
        col = COLOR["unigram"] if "Unigram" in r.contrast and "RQ2" in r.contrast else (
            COLOR["bpe"] if "BPE" in r.contrast and "RQ2" in r.contrast else "#555555")
        ax.errorbar(r.estimate, yi, xerr=[[r.estimate - r.ci95_lo_items], [r.ci95_hi_items - r.estimate]],
                    fmt="o", color=col, capsize=4)
    ax.axvline(0, color="#999999", lw=1)
    ax.set_yticks(y, names, fontsize=8)
    ax.set_xlabel("BLiMP difference (percentage points), 95% paired item-bootstrap CI")
    _save(fig, "distillation_gain_and_interaction")
    plt.close(fig)


def fig_phenomena(ph: pd.DataFrame):
    plt = _style()
    if ph.empty or "gain_bpe_c_minus_a" not in ph:
        return
    t = ph[ph.level == "term"].sort_values("gain_unigram_d_minus_b")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    y = np.arange(len(t))
    h = 0.38
    ax.barh(y - h / 2, t.gain_bpe_c_minus_a, height=h, color=COLOR["bpe"], label="BPE: c - a", edgecolor="white", linewidth=1)
    ax.barh(y + h / 2, t.gain_unigram_d_minus_b, height=h, color=COLOR["unigram"], label="Unigram: d - b",
            edgecolor="white", linewidth=1, hatch="//")
    labels = [f"{n} *" if ag else n for n, ag in zip(t.name, t.agreement)]
    ax.set_yticks(y, labels, fontsize=8)
    ax.axvline(0, color="#999999", lw=1)
    ax.set_xlabel("Distillation gain in BLiMP accuracy (pp), mean over seeds  (* = agreement phenomenon)")
    ax.legend(fontsize=8)
    _save(fig, "blimp_phenomenon_gains")
    plt.close(fig)


def fig_frequency_bins(fb: pd.DataFrame):
    plt = _style()
    if fb.empty:
        return
    bins = ["0", "1-10", "11-100", "101-1k", ">1k"]
    fig, axes = plt.subplots(1, len(bins), figsize=(14, 3.4), sharex=True)
    for ax, b in zip(axes, bins):
        for c in "abcd":
            tok, cond = CELLS[c]
            sub = fb[(fb.cell == c) & (fb.bin == b)].dropna(subset=["mean_surprisal_bits"])
            if sub.empty:
                continue
            m = sub.groupby("words_nominal")["mean_surprisal_bits"].mean()
            ax.plot(m.index / 1e6, m.values, color=COLOR[tok], label=CELL_LABEL[c], **STYLE[cond])
        ax.set_xscale("log")
        n = fb[(fb.bin == b)]["n_occurrences"].max()
        ax.set_title(f"train freq {b}  (n={n:,})", fontsize=9)
        ax.set_xlabel("Words seen (M, log)")
    axes[0].set_ylabel("Mean word surprisal (bits), validation")
    axes[-1].legend(fontsize=7)
    _save(fig, "surprisal_by_frequency_bin")
    plt.close(fig)

    # distilled - hard difference per bin over training
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for tok, (h, d) in {"bpe": ("a", "c"), "unigram": ("b", "d")}.items():
        for k, b in enumerate(bins):
            mh = fb[(fb.cell == h) & (fb.bin == b)].groupby("words_nominal")["mean_surprisal_bits"].mean()
            md = fb[(fb.cell == d) & (fb.bin == b)].groupby("words_nominal")["mean_surprisal_bits"].mean()
            diff = (md - mh).dropna()
            if diff.empty:
                continue
            ax.plot(diff.index / 1e6, diff.values, color=COLOR[tok], alpha=0.35 + 0.15 * k, lw=1.5,
                    ls="-" if tok == "bpe" else "--", label=f"{tok}: {b}")
    ax.axhline(0, color="#999999", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Training words seen (millions, log scale)")
    ax.set_ylabel("Distilled - hard mean surprisal (bits)\n(< 0 = distillation helps)")
    ax.legend(fontsize=7, ncol=2)
    _save(fig, "surprisal_gain_by_frequency_bin")
    plt.close(fig)


def fig_aoa(main: pd.DataFrame, aw: pd.DataFrame):
    plt = _style()
    if main.empty or "aoa" not in main:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    for j, c in enumerate("abcd"):
        tok, cond = CELLS[c]
        v = main[main.cell == c]["aoa"].dropna()
        if v.empty:
            continue
        ax.bar(j, v.mean(), color=COLOR[tok], hatch="//" if cond == "distill" else None, edgecolor="white", width=0.7)
        ax.scatter(np.full(len(v), j), v, color="#222222", s=12, zorder=3)
    ax.set_xticks(range(4), [CELL_LABEL[c] for c in "abcd"], rotation=15, fontsize=8)
    ax.set_ylabel("Official AoA score (higher = better)")
    ax = axes[1]
    if not aw.empty:
        order = ["1-10", "11-100", "101-1k", ">1k"]
        w = 0.2
        for j, c in enumerate("abcd"):
            tok, cond = CELLS[c]
            sub = aw[aw.cell == c].dropna(subset=["model_aoa_log10_words"])
            if sub.empty:
                continue
            m = sub.groupby("freq_bin")["model_aoa_log10_words"].mean().reindex(order)
            ax.bar(np.arange(len(order)) + (j - 1.5) * w, m.values, width=w, color=COLOR[tok],
                   hatch="//" if cond == "distill" else None, edgecolor="white", label=CELL_LABEL[c])
        ax.set_xticks(range(len(order)), [f"freq {o}" for o in order], fontsize=8)
        ax.set_ylabel("Model AoA, log10(words seen)\n(lower = learned earlier)")
        ax.legend(fontsize=7)
    _save(fig, "aoa_results")
    plt.close(fig)


def build_all(n_boot: int = 2000) -> dict:
    TAB.mkdir(exist_ok=True)
    out = {}
    main, summ = main_table()
    main.to_csv(TAB / "main_per_run.csv", index=False)
    summ.to_csv(TAB / "main_cells_summary.csv", index=False)
    to_md(main, TAB / "main_per_run.md")
    to_md(summ, TAB / "main_cells_summary.md")
    tt = teacher_table()
    tt.to_csv(TAB / "teacher_scores.csv", index=False)
    to_md(tt, TAB / "teacher_scores.md")
    inter = interaction_table(n_boot) if not main.empty else pd.DataFrame()
    inter.to_csv(TAB / "interaction.csv", index=False)
    to_md(inter, TAB / "interaction.md")
    ph = phenomenon_table()
    ph.to_csv(TAB / "blimp_per_phenomenon.csv", index=False)
    to_md(ph[ph.level == "term"] if not ph.empty else ph, TAB / "blimp_per_phenomenon_terms.md")
    lc = learning_curve_table()
    lc.to_csv(TAB / "learning_curves.csv", index=False)
    fb = frequency_bin_table()
    fb.to_csv(TAB / "frequency_bins.csv", index=False)
    if not fb.empty:
        fin = fb[fb.checkpoint == "chck_50M"].pivot_table(index=["run", "cell"], columns="bin", values="mean_surprisal_bits").reset_index()
        to_md(fin, TAB / "frequency_bins_final.md")
    aw = aoa_word_table()
    aw.to_csv(TAB / "aoa_per_word.csv", index=False)
    if not aw.empty:
        s = aw.groupby(["cell", "freq_bin"])["model_aoa_log10_words"].agg(["mean", "count"]).reset_index()
        s.to_csv(TAB / "aoa_by_frequency.csv", index=False)
        to_md(s, TAB / "aoa_by_frequency.md")
    fig_learning_curves(lc, "blimp_fast", "BLiMP (fast) accuracy (%)")
    fig_learning_curves(lc, "bits_per_word", "Held-out bits per word")
    fig_gains_and_interaction(main, inter)
    fig_phenomena(ph)
    fig_frequency_bins(fb)
    fig_aoa(main, aw)
    out.update(main=main, summary=summ, teachers=tt, interaction=inter, phenomena=ph, learning=lc, freq=fb, aoa_words=aw)
    return out


if __name__ == "__main__":
    r = build_all()
    for k, v in r.items():
        print(k, getattr(v, "shape", None))
