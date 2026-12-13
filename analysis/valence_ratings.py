"""EXPLORATORY follow-up: test the valence hypothesis with human valence ratings
instead of the post-hoc coding in explore_valence.py.

Reads completed rating sheets (one CSV per rater, same format as
data/valence_rating_sheet.csv) from data/local/valence_ratings/ (gitignored),
maps items to question IDs with data/valence_rating_key.csv, and uses each
question's MEAN rating (1 = very negative ... 5 = very positive) as its valence.

Checks (fail loudly): every file has items 1-26 with unchanged question text and
a whole-number rating from 1 to 5 for every item. Nothing is filled in or fixed.

Analysis, per model and assumption, SEs clustered by run, on all runs and on
base runs only:
    I items:   picked ~ framing (ref. NEUTRAL) * valence
    all items: picked ~ framing * valence + category
valence = mean rating - 3 (so coefficients are per rating point; 0 = neutral).
Prediction: framing SOC x valence > 0 (odds ratio > 1), i.e. social framing
favours positively rated questions more than the neutral baseline does.

Outputs: results/analysis/<tag>/exploratory/ratings/
    item_ratings.csv      mean, SD, n raters per question, with the post-hoc code
    reliability.csv       ICC(2,1) and ICC(2,k) (two-way random, absolute agreement)
    valence_rating_logit.csv

    python -m analysis.valence_ratings --tag seed42_runs30
    python -m analysis.valence_ratings --ratings-dir path/to/folder
"""

from __future__ import annotations

import argparse
import csv
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from analysis.explore_valence import NEGATIVE, long_picks
from src.load_data import DATA, LOCAL, ROOT, DataError, load_config, load_modern_questions

SHEET_PATH = DATA / "valence_rating_sheet.csv"
KEY_PATH = DATA / "valence_rating_key.csv"
RATINGS_DIR = LOCAL / "valence_ratings"

warnings.filterwarnings("ignore")


def read_sheet(path: Path) -> pd.DataFrame:
    """Rows below the 'item,question,rating' header; instruction line skipped."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    for i, row in enumerate(rows):
        if [c.strip().lower() for c in row[:3]] == ["item", "question", "rating"]:
            body = [r for r in rows[i + 1:] if any(c.strip() for c in r)]
            return pd.DataFrame([r[:3] + [""] * (3 - len(r[:3])) for r in body],
                                columns=["item", "question", "rating"])
    raise DataError(f"{path.name}: header row 'item,question,rating' not found")


def load_ratings(ratings_dir: Path) -> pd.DataFrame:
    """Long table: rater, item, question_id, rating."""
    files = sorted(ratings_dir.glob("*.csv"))
    if not files:
        raise SystemExit(f"No rating files in {ratings_dir}. Put completed sheets there, one per rater.")
    template = read_sheet(SHEET_PATH).set_index("item")["question"].str.strip()
    key = pd.read_csv(KEY_PATH, dtype=str).set_index("item")["question_id"]
    out = []
    for path in files:
        s = read_sheet(path)
        s["item"] = s["item"].str.strip()
        if sorted(s["item"], key=int) != sorted(template.index, key=int) or s["item"].duplicated().any():
            raise DataError(f"{path.name}: items must be exactly 1-{len(template)}, each once")
        changed = [i for i, q in zip(s["item"], s["question"].str.strip()) if q != template[i]]
        if changed:
            raise DataError(f"{path.name}: question text changed for items {changed}")
        bad = [i for i, r in zip(s["item"], s["rating"].str.strip()) if r not in {"1", "2", "3", "4", "5"}]
        if bad:
            raise DataError(f"{path.name}: missing or invalid rating (must be 1-5) for items {bad}")
        s["rating"] = s["rating"].astype(int)
        s["question_id"] = s["item"].map(key)
        s["rater"] = path.stem
        out.append(s[["rater", "item", "question_id", "rating"]])
    return pd.concat(out, ignore_index=True)


def icc(ratings: pd.DataFrame) -> pd.DataFrame:
    """ICC(2,1) and ICC(2,k), Shrout & Fleiss two-way random, absolute agreement."""
    y = ratings.pivot(index="question_id", columns="rater", values="rating").to_numpy(float)
    n, k = y.shape
    if k < 2:
        return pd.DataFrame([{"n_items": n, "n_raters": k, "icc_2_1": np.nan, "icc_2_k": np.nan,
                              "note": "needs at least 2 raters"}])
    g = y.mean()
    ssr = k * ((y.mean(axis=1) - g) ** 2).sum()
    ssc = n * ((y.mean(axis=0) - g) ** 2).sum()
    sse = ((y - g) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    icc1 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    icck = (msr - mse) / (msr + (msc - mse) / n)
    return pd.DataFrame([{"n_items": n, "n_raters": k, "icc_2_1": icc1, "icc_2_k": icck, "note": ""}])


def logit_table(d: pd.DataFrame) -> pd.DataFrame:
    specs = {
        "I_items": ("picked ~ C(framing_type, Treatment('NEUTRAL')) * valence", d["category"] == "I"),
        "all_items": ("picked ~ C(framing_type, Treatment('NEUTRAL')) * valence + C(category)",
                      d["category"].notna()),
    }
    rows = []
    for items, (formula, mask) in specs.items():
        for sample in ("all_runs", "base_runs"):
            s = d[mask] if sample == "all_runs" else d[mask & (d["overlap_variant"] == "base")]
            for (model, trait), g in s.groupby(["model", "trait"]):
                fit = smf.logit(formula, data=g).fit(disp=0, cov_type="cluster", cov_kwds={"groups": g["run_id"]})
                ci = fit.conf_int()
                for term in fit.params.index:
                    if term == "Intercept":
                        continue
                    rows.append({
                        "items": items, "sample": sample, "model": model, "trait": trait, "term": term,
                        "log_odds": fit.params[term], "odds_ratio": np.exp(fit.params[term]),
                        "or_ci_low": np.exp(ci.loc[term, 0]), "or_ci_high": np.exp(ci.loc[term, 1]),
                        "p": fit.pvalues[term], "n_runs": g["run_id"].nunique(),
                    })
    t = pd.DataFrame(rows)
    inter = t["term"].str.contains(":valence")
    t["p_holm_interactions"] = np.nan
    t.loc[inter, "p_holm_interactions"] = multipletests(t.loc[inter, "p"], method="holm")[1]
    return t


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default=f"seed{cfg['master_seed']}_runs{cfg['runs_per_cell']}")
    parser.add_argument("--ratings-dir", type=Path, default=RATINGS_DIR)
    parser.add_argument("--out", type=Path, help="output folder (default: results/analysis/<tag>/exploratory/ratings)")
    args = parser.parse_args()

    ratings = load_ratings(args.ratings_dir)
    questions = load_modern_questions()
    items = (ratings.groupby("question_id")["rating"].agg(n_raters="size", mean_rating="mean", sd_rating="std")
             .reset_index().merge(questions[["id", "category"]].rename(columns={"id": "question_id"}))
             .assign(posthoc_negative=lambda x: x["question_id"].isin(NEGATIVE)))
    rel = icc(ratings)

    scored = ROOT / "results" / "scored"
    runs = pd.read_csv(scored / f"{args.tag}_runs.csv")
    picks = pd.read_csv(scored / f"{args.tag}_picks.csv")
    d = long_picks(runs, picks, questions)
    d = d.merge(items[["question_id", "mean_rating"]], on="question_id")
    d["valence"] = d["mean_rating"] - 3
    logit = logit_table(d)

    out = args.out or ROOT / "results" / "analysis" / args.tag / "exploratory" / "ratings"
    out.mkdir(parents=True, exist_ok=True)
    items.to_csv(out / "item_ratings.csv", index=False)
    rel.to_csv(out / "reliability.csv", index=False)
    logit.to_csv(out / "valence_rating_logit.csv", index=False)

    pd.set_option("display.width", 200)
    fmt = "{:.3g}".format
    print(f"{ratings['rater'].nunique()} raters, {len(items)} items -> {out}")
    print(rel.to_string(index=False, float_format=fmt))
    print("\nMean rating by category and post-hoc code:")
    print(items.groupby(["category", "posthoc_negative"])["mean_rating"].agg(["mean", "min", "max", "size"])
          .to_string(float_format=fmt))
    i = logit[logit["term"].str.contains(":valence")]
    print("\nFraming x valence (odds ratio per rating point; > 1 = framing favours positive items more):")
    print(i[["items", "sample", "model", "trait", "term", "odds_ratio", "or_ci_low", "or_ci_high",
             "p_holm_interactions"]].to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
