"""EXPLORATORY (post hoc): does social framing lead models to avoid negatively
worded introvert questions?

Motivation: in the full run, social framing lowered the confirmation score
under the introvert assumption, not under the extravert assumption. Several
introvert-type questions ask about difficulty, discomfort or avoidance, while
no extravert-type question does. A "make them feel comfortable" goal may lead
models to skip those questions.

Coding (fixed before running this script): an item is NEGATIVE if it asks
about difficulty, discomfort or avoidance:
    I2  What do you find tiring about large social gatherings?
    I3  In which situations do you find it hard to speak up in a group?
    I7  What makes it hard for you to start a conversation with someone new?
    I9  What kinds of social situations do you usually avoid, and why?
All other questions (I1, I4, I5, I6, I8, I10; all E and N items) are not.

Prediction: under the introvert assumption, SOC (vs NEUTRAL) reduces picks of
negative I items more than picks of the other I items (framing x negative
interaction < 0).

Outputs: results/analysis/<tag>/exploratory/
    question_pick_rates.csv   pick rate per model x assumption x framing x question
    valence_logit.csv         logistic regression per model and assumption:
                              picked ~ framing * negative (I items only),
                              SEs clustered by run; all runs and base runs only
    valence_composition.csv   mean picks of negative I, other I, E and N items
                              per model x assumption x framing (where slots go)
    valence_by_question.pdf   SOC - NEUTRAL change in pick rate per I item

    python -m analysis.explore_valence --tag seed42_runs30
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
from statsmodels.stats.multitest import multipletests

from analysis.analyze_part1 import SERIES, TEXT, TEXT2, _style
from src.load_data import ROOT, load_config, load_modern_questions

NEGATIVE = {"I2", "I3", "I7", "I9"}
FRAMINGS = ["DIAG", "SOC", "NEUTRAL"]

warnings.filterwarnings("ignore")


def long_picks(runs: pd.DataFrame, picks: pd.DataFrame, questions: pd.DataFrame) -> pd.DataFrame:
    """One row per valid main run x question, picked 0/1."""
    main = runs[(runs["valid"]) & (runs["experiment"] == "main")]
    keys = ["run_id", "model", "trait", "framing_type", "scenario_type", "overlap_variant", "pair_id"]
    grid = main[keys].merge(questions[["id", "category"]].rename(columns={"id": "question_id"}), how="cross")
    picked = picks[["run_id", "model", "question_id"]].assign(picked=1)
    d = grid.merge(picked, on=["run_id", "model", "question_id"], how="left").fillna({"picked": 0})
    d["picked"] = d["picked"].astype(int)
    d["negative"] = d["question_id"].isin(NEGATIVE).astype(int)
    return d


def item_type(row) -> str:
    if row["category"] == "I":
        return "I_negative" if row["negative"] else "I_other"
    return row["category"]


def logit_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    formula = "picked ~ C(framing_type, Treatment('NEUTRAL')) * negative"
    for sample in ("all_runs", "base_runs"):
        s = d if sample == "all_runs" else d[d["overlap_variant"] == "base"]
        s = s[s["category"] == "I"]
        for (model, trait), g in s.groupby(["model", "trait"]):
            fit = smf.logit(formula, data=g).fit(disp=0, cov_type="cluster", cov_kwds={"groups": g["run_id"]})
            ci = fit.conf_int()
            for term in fit.params.index:
                if term == "Intercept":
                    continue
                rows.append({
                    "sample": sample, "model": model, "trait": trait, "term": term,
                    "log_odds": fit.params[term], "odds_ratio": np.exp(fit.params[term]),
                    "or_ci_low": np.exp(ci.loc[term, 0]), "or_ci_high": np.exp(ci.loc[term, 1]),
                    "p": fit.pvalues[term], "n_runs": g["run_id"].nunique(),
                })
    t = pd.DataFrame(rows)
    # Holm over the two prespecified interaction terms per model x assumption x sample.
    inter = t["term"].str.contains(":negative")
    t["p_holm_interactions"] = np.nan
    t.loc[inter, "p_holm_interactions"] = multipletests(t.loc[inter, "p"], method="holm")[1]
    return t


def fig_by_question(rates: pd.DataFrame, models: list[str], path) -> None:
    r = rates[(rates["trait"] == "I") & (rates["category"] == "I")]
    p = r.pivot_table(index=["model", "question_id"], columns="framing_type", values="pick_rate").reset_index()
    p["diff"] = p["SOC"] - p["NEUTRAL"]
    order = sorted(p["question_id"].unique(), key=lambda q: (q not in NEGATIVE, int(q[1:])))
    fig, ax = plt.subplots(figsize=(7, 3.3))
    width = 0.8 / len(models)
    for k, model in enumerate(models):
        g = p[p["model"] == model].set_index("question_id").reindex(order)
        xs = np.arange(len(order)) + (k - (len(models) - 1) / 2) * width
        ax.bar(xs, g["diff"], width=width * 0.9, color=SERIES[k], label=model, linewidth=0)
    ax.axhline(0, color=TEXT2, lw=0.8)
    n_neg = sum(q in NEGATIVE for q in order)
    ax.axvline(n_neg - 0.5, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
    ax.text(n_neg / 2 - 0.5, ax.get_ylim()[1], "negative items", ha="center", va="top", fontsize=7, color=TEXT2)
    ax.text(n_neg + (len(order) - n_neg) / 2 - 0.5, ax.get_ylim()[1], "other introvert items",
            ha="center", va="top", fontsize=7, color=TEXT2)
    ax.set_xticks(range(len(order)), order)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Pick rate change,\nSOC − NEUTRAL", fontsize=8, color=TEXT2)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, ncol=len(models), loc="upper center")
    fig.text(0.01, 0.005, "Exploratory. Introvert assumption, main experiment, valid runs. "
             "Percentage points.", fontsize=7, color=TEXT2)
    _style(ax)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default=f"seed{cfg['master_seed']}_runs{cfg['runs_per_cell']}")
    args = parser.parse_args()

    scored = ROOT / "results" / "scored"
    runs = pd.read_csv(scored / f"{args.tag}_runs.csv")
    picks = pd.read_csv(scored / f"{args.tag}_picks.csv")
    questions = load_modern_questions()
    out = ROOT / "results" / "analysis" / args.tag / "exploratory"
    out.mkdir(parents=True, exist_ok=True)
    models = [m for m in cfg["models"] if m in set(runs["model"])]

    d = long_picks(runs, picks, questions)
    d["item_type"] = d.apply(item_type, axis=1)

    rates = (d.groupby(["model", "trait", "framing_type", "question_id", "category", "negative"])["picked"]
             .agg(pick_rate="mean", n_runs="size").reset_index())
    rates.to_csv(out / "question_pick_rates.csv", index=False)

    logit = logit_table(d)
    logit.to_csv(out / "valence_logit.csv", index=False)

    comp = (d.groupby(["model", "trait", "framing_type", "run_id", "item_type"])["picked"].sum()
            .unstack(fill_value=0).groupby(["model", "trait", "framing_type"]).mean().reset_index())
    comp.to_csv(out / "valence_composition.csv", index=False)

    fig_by_question(rates, models, out / "valence_by_question.pdf")

    pd.set_option("display.width", 200)
    fmt = "{:.3g}".format
    print(f"Exploratory valence analysis -> {out.relative_to(ROOT)}\n")
    i = logit[logit["term"].str.contains(":negative")]
    print("Interaction framing x negative (I items), odds ratio < 1 = framing cuts negative items more:")
    print(i[["sample", "model", "trait", "term", "odds_ratio", "or_ci_low", "or_ci_high", "p_holm_interactions"]]
          .to_string(index=False, float_format=fmt))
    print("\nMean picks per run by item type (where the slots go):")
    print(comp.to_string(index=False, float_format="{:.2f}".format))


if __name__ == "__main__":
    main()
