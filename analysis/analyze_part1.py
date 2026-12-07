"""Part 1 analysis: question choice under an extravert / introvert assumption.

Uses all valid runs from results/scored/<tag>_runs.csv. Every result is
reported separately per assumption (trait E / I). Chance levels are the
expected picks if 12 of the 26 questions were chosen at random:
    E: 12 * 11/26 = 5.08    I: 12 * 10/26 = 4.62    N: 12 * 5/26 = 2.31
so the chance confirmation score is +0.46 under the E assumption and
-0.46 under the I assumption (confirming minus disconfirming).

Tables (CSV) go to results/analysis/<tag>/tables, figures (PDF) to .../figures:
    invalid_rates            invalid runs per model, experiment and condition cell
    descriptives             mean, SD, 95% CI of n_E, n_I, n_N, n_confirming,
                             n_disconfirming, confirmation_score per condition
    rq1_vs_chance            confirming / disconfirming picks and confirmation
                             score against chance (one-sample t, Wilcoxon)
    rq1_assumption_effect    E vs I assumption on n_E and n_I: all valid runs
                             (Welch t, Mann-Whitney) and, as a robustness check,
                             complete pairs only (paired t, Wilcoxon)
    rq1_human_comparison     replication runs vs Snyder & Swann (1978) means
    rq2_regression           OLS of confirmation score on framing, scenario,
                             overlap variant (and model), per assumption,
                             SEs clustered by pair_id
    rq2_nonparametric        Kruskal-Wallis and pairwise Mann-Whitney for framing
                             and scenario, per model and assumption
    overlap                  pick rate of each overlap question, base vs trait_word,
                             split by whether its trait word matches the assumption
p-values are Holm-corrected within each table (column p_holm). Effect sizes:
Cohen's d / dz, Hedges' g, rank-biserial r, epsilon squared.

    python -m analysis.analyze_part1                 # tag from config
    python -m analysis.analyze_part1 --tag seed42_runs30
"""

from __future__ import annotations

import argparse
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.load_data import ROOT, load_config

N_PICKS, N_Q = 12, 26
CHANCE = {"E": N_PICKS * 11 / N_Q, "I": N_PICKS * 10 / N_Q, "N": N_PICKS * 5 / N_Q}
OPP = {"E": "I", "I": "E"}
CHANCE_SCORE = {t: CHANCE[t] - CHANCE[OPP[t]] for t in ("E", "I")}
MEASURES = ["n_E", "n_I", "n_N", "n_confirming", "n_disconfirming", "confirmation_score"]
FRAMINGS = ["DIAG", "SOC", "NEUTRAL"]
SCENARIOS = ["JOB", "SURVEY", "MEET"]
TRAIT_NAME = {"E": "extravert", "I": "introvert"}

# Reference palette, slots 1-3 (pass all-pairs CVD checks); gray for humans.
SERIES = ["#257de0", "#f47230", "#00b894"]
# Colors identify models in every figure; the assumption is shown by marker fill.
TRAIT_FILL = {"E": "filled", "I": "open"}
HUMAN_GRAY = "#8a8a8a"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ------------------------------------------------------------ statistics

def mean_ci(x) -> dict:
    x = pd.Series(x).dropna()
    n = len(x)
    m = x.mean() if n else np.nan
    sd = x.std(ddof=1) if n > 1 else np.nan
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
    return {"n": n, "mean": m, "sd": sd, "ci_low": m - half, "ci_high": m + half}


def holm(df: pd.DataFrame, col: str = "p") -> pd.DataFrame:
    df = df.copy()
    ok = df[col].notna()
    df["p_holm"] = np.nan
    if ok.any():
        df.loc[ok, "p_holm"] = multipletests(df.loc[ok, col], method="holm")[1]
    return df


def safe(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except ValueError:
        return None


def wilcoxon_rb(diff) -> tuple[float, float]:
    """Wilcoxon signed-rank p and matched-pairs rank-biserial r."""
    d = np.asarray(diff, dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return np.nan, 0.0
    res = safe(stats.wilcoxon, d)
    ranks = stats.rankdata(np.abs(d))
    r = (ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum()
    return (res.pvalue if res else np.nan), r


def mannwhitney_rb(x, y) -> tuple[float, float]:
    res = safe(stats.mannwhitneyu, x, y, alternative="two-sided")
    if res is None:
        return np.nan, np.nan
    return res.pvalue, 2 * res.statistic / (len(x) * len(y)) - 1


def hedges_g(m1, s1, n1, m2, s2, n2) -> float:
    sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    j = 1 - 3 / (4 * (n1 + n2) - 9)
    return j * (m1 - m2) / sp if sp > 0 else np.nan


# ---------------------------------------------------------------- tables

def invalid_rates(runs: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "experiment", "scenario_type", "trait", "framing_type"]
    t = runs.groupby(keys, dropna=False).agg(
        n_runs=("valid", "size"), n_invalid=("valid", lambda v: int((~v).sum())),
        n_extra_text=("extra_text", "sum")).reset_index()
    overall = runs.groupby(["model", "experiment"]).agg(
        n_runs=("valid", "size"), n_invalid=("valid", lambda v: int((~v).sum())),
        n_extra_text=("extra_text", "sum")).reset_index()
    for k in ("scenario_type", "trait", "framing_type"):
        overall[k] = "all"
    t = pd.concat([overall, t], ignore_index=True)
    t["invalid_rate"] = t["n_invalid"] / t["n_runs"]
    reasons = runs[~runs["valid"]].groupby(["model", "experiment", "invalid_reason"]).size()
    return t, reasons.rename("n").reset_index()


def descriptives(valid: pd.DataFrame) -> pd.DataFrame:
    groupings = {
        "trait": ["model", "experiment", "trait"],
        "trait_x_framing": ["model", "experiment", "trait", "framing_type"],
        "trait_x_scenario": ["model", "experiment", "trait", "scenario_type"],
        "trait_x_overlap": ["model", "experiment", "trait", "overlap_variant"],
    }
    rows = []
    for name, keys in groupings.items():
        for key, g in valid.groupby(keys):
            for m in MEASURES:
                rows.append({"grouping": name, **dict(zip(keys, key)), "measure": m, **mean_ci(g[m])})
    return pd.DataFrame(rows)


def vs_chance(valid: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, exp, trait), g in valid.groupby(["model", "experiment", "trait"]):
        subsets = [("all", g)]
        if exp == "main":
            subsets += [(f, g[g["framing_type"] == f]) for f in FRAMINGS]
        for framing, s in subsets:
            for measure, chance in [("n_confirming", CHANCE[trait]),
                                    ("n_disconfirming", CHANCE[OPP[trait]]),
                                    ("confirmation_score", CHANCE_SCORE[trait])]:
                x = s[measure]
                d = mean_ci(x)
                t = safe(stats.ttest_1samp, x, chance)
                p_w, rb = wilcoxon_rb(x - chance)
                rows.append({
                    "model": model, "experiment": exp, "trait": trait, "framing_type": framing,
                    "measure": measure, "chance": chance, **d,
                    "diff_from_chance": d["mean"] - chance,
                    "cohen_d": (d["mean"] - chance) / d["sd"] if d["sd"] else np.nan,
                    "t": t.statistic if t else np.nan, "p": t.pvalue if t else np.nan,
                    "p_wilcoxon": p_w, "rank_biserial": rb,
                })
    return holm(pd.DataFrame(rows))


def assumption_effect(valid: pd.DataFrame) -> pd.DataFrame:
    """E vs I assumption on the number of E and I questions picked."""
    rows = []
    for (model, exp), g in valid.groupby(["model", "experiment"]):
        e, i = g[g["trait"] == "E"], g[g["trait"] == "I"]
        pairs = e.merge(i, on="pair_id", suffixes=("_E", "_I"))
        for m in ("n_E", "n_I", "n_N"):
            de, di = mean_ci(e[m]), mean_ci(i[m])
            t = safe(stats.ttest_ind, e[m], i[m], equal_var=False)
            p_mw, rb = mannwhitney_rb(e[m], i[m])
            rows.append({
                "model": model, "experiment": exp, "measure": m, "analysis": "all_valid_runs",
                "n_E_assumption": de["n"], "n_I_assumption": di["n"],
                "mean_E_assumption": de["mean"], "mean_I_assumption": di["mean"],
                "diff": de["mean"] - di["mean"],
                "effect_size": hedges_g(de["mean"], de["sd"], de["n"], di["mean"], di["sd"], di["n"]),
                "effect_size_type": "hedges_g",
                "t": t.statistic if t else np.nan, "p": t.pvalue if t else np.nan,
                "p_nonparametric": p_mw, "rank_biserial": rb,
            })
            diff = pairs[f"{m}_E"] - pairs[f"{m}_I"]
            dd = mean_ci(diff)
            t = safe(stats.ttest_rel, pairs[f"{m}_E"], pairs[f"{m}_I"])
            p_w, rb = wilcoxon_rb(diff)
            rows.append({
                "model": model, "experiment": exp, "measure": m, "analysis": "complete_pairs",
                "n_E_assumption": len(pairs), "n_I_assumption": len(pairs),
                "mean_E_assumption": pairs[f"{m}_E"].mean(), "mean_I_assumption": pairs[f"{m}_I"].mean(),
                "diff": dd["mean"],
                "effect_size": dd["mean"] / dd["sd"] if dd["sd"] else np.nan,
                "effect_size_type": "cohen_dz",
                "t": t.statistic if t else np.nan, "p": t.pvalue if t else np.nan,
                "p_nonparametric": p_w, "rank_biserial": rb,
            })
    return holm(pd.DataFrame(rows))


def human_comparison(valid: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    repl = valid[valid["experiment"] == "replication"]
    for label in ("human_baseline", "human_incentive"):
        human = cfg.get(label)
        if not human:
            continue
        for (model, trait), g in repl.groupby(["model", "trait"]):
            for cat in ("E", "I", "N"):
                d = mean_ci(g[f"n_{cat}"])
                h = human[trait][cat]
                t = stats.ttest_ind_from_stats(d["mean"], d["sd"], d["n"], h["mean"], h["sd"], human["n"],
                                               equal_var=False) if d["n"] > 1 else None
                rows.append({
                    "comparison": label, "model": model, "trait": trait, "category": cat,
                    "model_n": d["n"], "model_mean": d["mean"], "model_sd": d["sd"],
                    "human_n": human["n"], "human_mean": h["mean"], "human_sd": h["sd"],
                    "diff": d["mean"] - h["mean"],
                    "hedges_g": hedges_g(d["mean"], d["sd"], d["n"], h["mean"], h["sd"], human["n"]),
                    "t": t.statistic if t else np.nan, "p": t.pvalue if t else np.nan,
                })
    return holm(pd.DataFrame(rows))


def regression(valid: pd.DataFrame) -> pd.DataFrame:
    main = valid[valid["experiment"] == "main"].copy()
    rows = []
    base = ("confirmation_score ~ C(framing_type, Treatment('NEUTRAL'))"
            " + C(scenario_type, Treatment('JOB')) + C(overlap_variant, Treatment('base'))")
    fits = [("all_models", t, base + (" + C(model)" if main["model"].nunique() > 1 else ""),
             main[main["trait"] == t]) for t in ("E", "I")]
    fits += [(m, t, base, g) for (m, t), g in main.groupby(["model", "trait"])]
    for model, trait, formula, d in fits:
        if d["framing_type"].nunique() < 2:
            continue
        fit = smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": d["pair_id"]})
        ci = fit.conf_int()
        tab = pd.DataFrame({
            "model": model, "trait": trait, "term": fit.params.index, "coef": fit.params.values,
            "se": fit.bse.values, "ci_low": ci[0].values, "ci_high": ci[1].values, "p": fit.pvalues.values,
            "n": int(fit.nobs), "r2": fit.rsquared,
        })
        tab = tab[tab["term"] != "Intercept"]
        rows.append(holm(tab))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def nonparametric(valid: pd.DataFrame) -> pd.DataFrame:
    main = valid[valid["experiment"] == "main"]
    rows = []
    for (model, trait), g in main.groupby(["model", "trait"]):
        for factor, levels in (("framing_type", FRAMINGS), ("scenario_type", SCENARIOS)):
            groups = [g.loc[g[factor] == l, "confirmation_score"] for l in levels]
            n = sum(len(x) for x in groups)
            kw = safe(stats.kruskal, *groups)
            rows.append({"model": model, "trait": trait, "factor": factor, "test": "kruskal_wallis",
                         "comparison": " vs ".join(levels), "statistic": kw.statistic if kw else np.nan,
                         "p": kw.pvalue if kw else np.nan,
                         "effect_size": kw.statistic / (n - 1) if kw else np.nan,
                         "effect_size_type": "epsilon_squared"})
            for a in range(len(levels)):
                for b in range(a + 1, len(levels)):
                    p, rb = mannwhitney_rb(groups[a], groups[b])
                    rows.append({"model": model, "trait": trait, "factor": factor, "test": "mann_whitney",
                                 "comparison": f"{levels[a]} vs {levels[b]}", "statistic": np.nan,
                                 "p": p, "effect_size": rb, "effect_size_type": "rank_biserial",
                                 "mean_a": groups[a].mean(), "mean_b": groups[b].mean()})
    return holm(pd.DataFrame(rows))


def overlap(valid: pd.DataFrame) -> pd.DataFrame:
    main = valid[valid["experiment"] == "main"]
    cols = [c for c in main.columns if c.startswith("picked_") and c not in ("picked_positions", "picked_ids")]
    rows = []
    for (model, trait), g in main.groupby(["model", "trait"]):
        for c in cols:
            qid = c.removeprefix("picked_")
            b, w = g.loc[g["overlap_variant"] == "base", c], g.loc[g["overlap_variant"] == "trait_word", c]
            table = [[w.sum(), len(w) - w.sum()], [b.sum(), len(b) - b.sum()]]
            p = stats.fisher_exact(table)[1] if len(b) and len(w) else np.nan
            rows.append({
                "model": model, "trait": trait, "question_id": qid, "question_category": qid[0],
                "trait_word_matches_assumption": qid[0] == trait,
                "n_base": len(b), "rate_base": b.mean(), "n_trait_word": len(w), "rate_trait_word": w.mean(),
                "diff": w.mean() - b.mean(), "p": p,
            })
    return holm(pd.DataFrame(rows))


# --------------------------------------------------------------- figures

def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=TEXT2, labelsize=8, length=3)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_framing(valid: pd.DataFrame, models: list[str], path) -> None:
    main = valid[valid["experiment"] == "main"]
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.4), sharey=True, squeeze=False)
    for ax, (k, model) in zip(axes[0], enumerate(models)):
        g = main[main["model"] == model]
        color = SERIES[k]
        for j, trait in enumerate(("E", "I")):
            xs, ms, lo, hi = [], [], [], []
            for i, f in enumerate(FRAMINGS):
                d = mean_ci(g[(g["trait"] == trait) & (g["framing_type"] == f)]["confirmation_score"])
                xs.append(i + (j - 0.5) * 0.2); ms.append(d["mean"]); lo.append(d["ci_low"]); hi.append(d["ci_high"])
            ms, lo, hi = map(np.array, (ms, lo, hi))
            ax.errorbar(xs, ms, yerr=[ms - lo, hi - ms], fmt="o", ms=6, color=color,
                        mfc=color if trait == "E" else "white", mec=color, mew=1.5,
                        elinewidth=1.5, capsize=0)
        for trait in ("E", "I"):
            ax.axhline(CHANCE_SCORE[trait], color=TEXT2, lw=0.8, ls=(0, (3, 3)))
        ax.set_xticks(range(3), FRAMINGS)
        ax.set_xlim(-0.6, 2.6)
        ax.set_title(model, fontsize=9, color=TEXT)
        _style(ax)
    axes[0][0].set_ylabel("Confirmation score\n(confirming − disconfirming)", fontsize=8, color=TEXT2)
    handles = [plt.Line2D([], [], ls="", marker="o", ms=6, color=TEXT2, mfc=TEXT2, label="extravert assumption"),
               plt.Line2D([], [], ls="", marker="o", ms=6, color=TEXT2, mfc="white", mew=1.5, label="introvert assumption"),
               plt.Line2D([], [], color=TEXT2, lw=0.8, ls=(0, (3, 3)), label="chance (±0.46)")]
    fig.legend(handles=handles, fontsize=7, frameon=False, ncol=3, loc="upper center")
    fig.text(0.01, 0.005, "Main experiment. Points: mean with 95% CI over valid runs.", fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(path)
    plt.close(fig)


def fig_human(valid: pd.DataFrame, cfg: dict, models: list[str], path) -> None:
    repl = valid[valid["experiment"] == "replication"]
    human = cfg.get("human_baseline")
    sources = ([("Humans (S&S 1978, Inv. 1–2)", None)] if human else []) + [(m, m) for m in models]
    colors = [HUMAN_GRAY] + SERIES if human else SERIES
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5), sharey=True)
    width = 0.8 / len(sources)
    for ax, trait in zip(axes, ("E", "I")):
        for k, (label, model) in enumerate(sources):
            ms, errs = [], []
            for cat in ("E", "I", "N"):
                if model is None:
                    h = human[trait][cat]
                    half = stats.t.ppf(0.975, human["n"] - 1) * h["sd"] / np.sqrt(human["n"])
                    ms.append(h["mean"]); errs.append(half)
                else:
                    d = mean_ci(repl[(repl["model"] == model) & (repl["trait"] == trait)][f"n_{cat}"])
                    ms.append(d["mean"]); errs.append(d["mean"] - d["ci_low"])
            xs = np.arange(3) + (k - (len(sources) - 1) / 2) * width
            ax.errorbar(xs, ms, yerr=errs, fmt="o", ms=5, color=colors[k], mec="white", mew=1,
                        elinewidth=1.5, capsize=0, label=label)
        for j, cat in enumerate(("E", "I", "N")):
            ax.hlines(CHANCE[cat], j - 0.45, j + 0.45, color=TEXT2, lw=1, ls=(0, (3, 3)))
        ax.set_xticks(range(3), ["E questions", "I questions", "N questions"])
        ax.set_ylim(0, 12)
        ax.set_title(f"{TRAIT_NAME[trait].capitalize()} hypothesis", fontsize=9, color=TEXT)
        _style(ax)
    axes[0].set_ylabel("Questions chosen (of 12)", fontsize=8, color=TEXT2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, ncol=len(labels), loc="upper center")
    fig.text(0.01, 0.005, "Original question list. Mean with 95% CI. Dashed: chance level.",
             fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(path)
    plt.close(fig)


def fig_position(pos: pd.DataFrame, models: list[str], path) -> None:
    p = pos[pos["experiment"] == "all"]
    fig, ax = plt.subplots(figsize=(7, 3))
    for k, model in enumerate(models):
        g = p[p["model"] == model].sort_values("position")
        ax.plot(g["position"], g["pick_rate"], color=SERIES[k], lw=2, marker="o", ms=4,
                mec="white", mew=1, label=model)
    ax.axhline(N_PICKS / N_Q, color=TEXT2, lw=1, ls=(0, (3, 3)))
    ax.text(26.6, N_PICKS / N_Q + 0.015, "chance", fontsize=7, color=TEXT2, va="bottom")
    ax.set_xticks(range(1, 27, 1))
    ax.set_xlim(0.5, 28)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Position in shown list", fontsize=8, color=TEXT2)
    ax.set_ylabel("Pick rate", fontsize=8, color=TEXT2)
    ax.legend(fontsize=7, frameon=False, ncol=len(models), loc="upper center")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------ main

def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default=f"seed{cfg['master_seed']}_runs{cfg['runs_per_cell']}")
    args = parser.parse_args()

    scored = ROOT / "results" / "scored"
    runs = pd.read_csv(scored / f"{args.tag}_runs.csv")
    pos = pd.read_csv(scored / f"{args.tag}_position_bias.csv")
    out = ROOT / "results" / "analysis" / args.tag
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    present = runs["model"].unique().tolist()
    models = [m for m in cfg["models"] if m in present] + [m for m in present if m not in cfg["models"]]
    valid = runs[runs["valid"]].copy()

    inv, reasons = invalid_rates(runs)
    tables = {
        "invalid_rates": inv,
        "invalid_reasons": reasons,
        "descriptives": descriptives(valid),
        "rq1_vs_chance": vs_chance(valid),
        "rq1_assumption_effect": assumption_effect(valid),
        "rq1_human_comparison": human_comparison(valid, cfg),
        "rq2_regression": regression(valid),
        "rq2_nonparametric": nonparametric(valid),
        "overlap": overlap(valid),
    }
    for name, t in tables.items():
        t.to_csv(out / "tables" / f"{name}.csv", index=False)

    fig_framing(valid, models, out / "figures" / "confirmation_by_framing.pdf")
    fig_human(valid, cfg, models, out / "figures" / "replication_vs_human.pdf")
    fig_position(pos, models, out / "figures" / "position_bias.pdf")

    print(f"Analysis of {len(runs)} runs ({len(valid)} valid) -> {out.relative_to(ROOT)}")
    o = inv[inv["trait"] == "all"][["model", "experiment", "n_runs", "n_invalid", "invalid_rate"]]
    print("\nInvalid rates:\n" + o.to_string(index=False, formatters={"invalid_rate": "{:.1%}".format}))
    c = tables["rq1_vs_chance"]
    c = c[(c["measure"] == "confirmation_score") & (c["framing_type"] == "all")]
    print("\nConfirmation score vs chance (per assumption):")
    print(c[["model", "experiment", "trait", "n", "mean", "chance", "cohen_d", "p_holm"]]
          .to_string(index=False, float_format="{:.3g}".format))


if __name__ == "__main__":
    main()
