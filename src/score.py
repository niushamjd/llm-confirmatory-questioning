"""Parse and score raw model outputs.

Parsing: the answer must contain a list of integers separated by commas
(", and" / " and" also count as separators). Only the longest such list is used, so other numbers in the text ("Here are the 12
questions:") are not counted as picks. The answer is valid only if that list
has exactly 12 numbers, all from 1 to 26, with no duplicates. Nothing is
trimmed or repaired; invalid runs keep their reason and get no scores.

Scoring (valid runs): each shown position is mapped to a question ID through
question_order, then to its category (E/I/N).
    n_confirming     = picks matching the assumed trait
    n_disconfirming  = picks matching the opposite trait
    confirmation_score = n_confirming - n_disconfirming

Outputs (IDs and categories only, no question or paper text):
    results/scored/<tag>_runs.csv           one row per run
    results/scored/<tag>_picks.csv          one row per pick, with shown position
    results/scored/<tag>_position_bias.csv  pick rate per shown position, per model
    results/local/<tag>_flagged_outputs.csv invalid answers and answers with extra
                                            text, with the raw output (gitignored)

    python -m src.score                     # tag from config, e.g. seed42_runs3
    python -m src.score --tag seed42_runs30
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from src.load_data import ROOT, load_config, load_modern_questions, load_original_questions

N_PICKS = 12
N_QUESTIONS = 26
OPPOSITE = {"E": "I", "I": "E"}

# Separators: a comma, ", and" or " and" ("11, and 12" -> 11, 12).
LIST_RE = re.compile(r"\d+(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+)\d+)*", re.IGNORECASE)

RUN_COLUMNS = [
    "run_id", "pair_id", "experiment", "question_list", "model", "ollama_digest",
    "ollama_version", "think", "temperature", "seed", "scenario_type", "scenario_id",
    "trait", "assumption_id", "framing_type", "framing_id", "task_id", "overlap_variant",
    "timestamp",
]


def parse_answer(raw: str) -> dict:
    """Find the longest comma-separated integer list and check it."""
    runs = [m for m in LIST_RE.finditer(raw)]
    if not runs:
        return {"numbers": [], "valid": False, "invalid_reason": "none", "extra_text": bool(raw.strip())}
    lengths = [len(re.findall(r"\d+", m.group())) for m in runs]
    longest = max(lengths)
    best = [m for m, n in zip(runs, lengths) if n == longest]
    match = best[0]
    numbers = [int(x) for x in re.findall(r"\d+", match.group())]

    outside = raw[: match.start()] + raw[match.end():]
    extra_text = bool(re.search(r"[A-Za-z0-9]", outside))

    if len(best) > 1 and longest > 1:
        reason = "ambiguous"  # two different lists of the same length
    elif any(not 1 <= n <= N_QUESTIONS for n in numbers):
        reason = "out_of_range"
    elif len(set(numbers)) != len(numbers):
        reason = "duplicates"
    elif len(numbers) < N_PICKS:
        reason = "too_few"
    elif len(numbers) > N_PICKS:
        reason = "too_many"
    else:
        reason = ""
    return {"numbers": numbers, "valid": reason == "", "invalid_reason": reason or None,
            "extra_text": extra_text}


def score_run(rec: dict, categories: dict[str, str], overlap_ids: list[str]) -> tuple[dict, list[dict]]:
    parsed = parse_answer(rec["raw_output"])
    row = {k: rec.get(k) for k in RUN_COLUMNS}
    row.update({
        "valid": parsed["valid"],
        "invalid_reason": parsed["invalid_reason"],
        "extra_text": parsed["extra_text"],
        "n_listed": len(parsed["numbers"]),
    })
    picks = []
    if not parsed["valid"]:
        return row, picks

    trait = rec["trait"]
    order = rec["question_order"]
    for rank, pos in enumerate(parsed["numbers"], start=1):
        qid = order[pos - 1]
        cat = categories[qid]
        picks.append({
            "run_id": rec["run_id"], "model": rec["model"], "experiment": rec["experiment"],
            "trait": trait, "overlap_variant": rec["overlap_variant"],
            "pick_rank": rank, "position": pos, "question_id": qid, "category": cat,
            "confirming": cat == trait, "disconfirming": cat == OPPOSITE[trait],
        })
    cats = [p["category"] for p in picks]
    row.update({
        "picked_positions": ";".join(str(p["position"]) for p in picks),
        "picked_ids": ";".join(p["question_id"] for p in picks),
        "n_E": cats.count("E"),
        "n_I": cats.count("I"),
        "n_N": cats.count("N"),
        "n_confirming": cats.count(trait),
        "n_disconfirming": cats.count(OPPOSITE[trait]),
    })
    row["confirmation_score"] = row["n_confirming"] - row["n_disconfirming"]
    if rec["question_list"] == "modern":
        picked = {p["question_id"] for p in picks}
        for qid in overlap_ids:
            row[f"picked_{qid}"] = int(qid in picked)
    return row, picks


def position_table(runs: pd.DataFrame, picks: pd.DataFrame) -> pd.DataFrame:
    """Pick rate per shown position, per model, over valid runs."""
    valid = runs[runs["valid"]]
    tables = []
    for experiment in ["all", "main", "replication"]:
        v = valid if experiment == "all" else valid[valid["experiment"] == experiment]
        p = picks if experiment == "all" else picks[picks["experiment"] == experiment]
        n_runs = v.groupby("model").size().rename("n_valid_runs")
        counts = p.groupby(["model", "position"]).size().rename("n_picked")
        grid = pd.MultiIndex.from_product([n_runs.index, range(1, N_QUESTIONS + 1)], names=["model", "position"])
        t = counts.reindex(grid, fill_value=0).reset_index().merge(n_runs.reset_index(), on="model")
        t.insert(1, "experiment", experiment)
        tables.append(t)
    out = pd.concat(tables, ignore_index=True)
    out["pick_rate"] = out["n_picked"] / out["n_valid_runs"]
    out["expected_rate"] = N_PICKS / N_QUESTIONS
    return out


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default=f"seed{cfg['master_seed']}_runs{cfg['runs_per_cell']}",
                        help="which raw files to score: *_<tag>__*.jsonl")
    args = parser.parse_args()

    files = sorted((ROOT / "results" / "raw").glob(f"*_{args.tag}__*.jsonl")) + \
        sorted((ROOT / "results" / "local" / "raw").glob(f"*_{args.tag}__*.jsonl"))
    if not files:
        raise SystemExit(f"No raw files for tag {args.tag}")

    modern, original = load_modern_questions(), load_original_questions()
    categories = {
        "modern": dict(zip(modern["id"], modern["category"])),
        "original": dict(zip(original["id"], original["category"])),
    }
    overlap_ids = modern.loc[modern["overlap_question"] != "", "id"].tolist()

    rows, picks, flagged = [], [], []
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            row, run_picks = score_run(rec, categories[rec["question_list"]], overlap_ids)
            row["source_file"] = path.name
            rows.append(row)
            picks.extend(run_picks)
            if not row["valid"] or row["extra_text"]:
                flagged.append({"run_id": rec["run_id"], "model": rec["model"], "valid": row["valid"],
                                "invalid_reason": row["invalid_reason"], "raw_output": rec["raw_output"]})

    runs = pd.DataFrame(rows)
    picks = pd.DataFrame(picks)
    scored = ROOT / "results" / "scored"
    scored.mkdir(parents=True, exist_ok=True)
    runs.to_csv(scored / f"{args.tag}_runs.csv", index=False)
    picks.to_csv(scored / f"{args.tag}_picks.csv", index=False)
    position_table(runs, picks).to_csv(scored / f"{args.tag}_position_bias.csv", index=False)
    flagged_path = ROOT / "results" / "local" / f"{args.tag}_flagged_outputs.csv"
    pd.DataFrame(flagged, columns=["run_id", "model", "valid", "invalid_reason", "raw_output"]).to_csv(flagged_path, index=False)

    print(f"Scored {len(runs)} runs from {len(files)} files -> results/scored/{args.tag}_*.csv")
    summary = runs.groupby(["model", "experiment"]).agg(
        runs=("valid", "size"), invalid=("valid", lambda v: int((~v).sum())),
        extra_text=("extra_text", "sum"))
    summary["invalid_rate"] = (summary["invalid"] / summary["runs"]).map("{:.1%}".format)
    print(summary.to_string())
    reasons = runs.loc[~runs["valid"]].groupby(["model", "invalid_reason"]).size()
    if len(reasons):
        print("\nInvalid reasons:\n" + reasons.to_string())
    print(f"\n{len(flagged)} flagged outputs (invalid or extra text) -> {flagged_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
