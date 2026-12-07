"""Build the prompt file (JSONL) for the main experiment and the replication.

Each prompt: scenario + assumption + framing (skipped for NEUTRAL) + task,
joined with spaces, then a newline and the numbered, shuffled question list.

Reproducibility: a master RNG (config master_seed) draws one seed per run.
All sampling for that run (wordings, question order) uses only that seed,
and the same seed is later passed to the model. Same config -> same file.

    python -m src.build_prompts                 # writes results/prompts/prompts_seed42_runs3.jsonl
    python -m src.build_prompts --out FILE.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter

import pandas as pd

from src.load_data import ROOT, fill_trait, load_all

SCENARIO_TYPES = ["JOB", "SURVEY", "MEET"]
TRAIT_CODES = ["E", "I"]
FRAMING_TYPES = ["DIAG", "SOC", "NEUTRAL"]
OVERLAP_VARIANTS = ["base", "trait_word"]


def _wordings(templates: pd.DataFrame, slot: str, group: str, experiment: str = "main") -> list[dict]:
    rows = templates[
        (templates["slot"] == slot)
        & (templates["group"] == group)
        & (templates["experiment"] == experiment)
    ]
    if rows.empty:
        raise ValueError(f"No {slot} wordings for group {group} ({experiment})")
    return rows.sort_values("id").to_dict("records")


def _assemble(parts: list[str], questions: list[str]) -> str:
    header = " ".join(p for p in parts if p)  # empty NEUTRAL framing is dropped
    numbered = "\n".join(f"{i}. {q}" for i, q in enumerate(questions, start=1))
    return f"{header}\n{numbered}"


def _shown_questions(questions: pd.DataFrame, order: list[str], use_overlap: bool) -> list[str]:
    by_id = questions.set_index("id")
    texts = []
    for qid in order:
        row = by_id.loc[qid]
        if use_overlap and row.get("overlap_question", ""):
            texts.append(row["overlap_question"])
        else:
            texts.append(row["question"])
    return texts


def build_main(data: dict, master_rng: random.Random) -> list[dict]:
    t, questions = data["templates"], data["modern"]
    tasks = _wordings(t, "Task", "TASK")
    n = data["config"]["runs_per_cell"]
    records = []
    cell = 0
    for scenario_type in SCENARIO_TYPES:
        for trait in TRAIT_CODES:
            for framing_type in FRAMING_TYPES:
                scenarios = _wordings(t, "Scenario", scenario_type)
                assumptions = _wordings(t, "Assumption", trait)
                framings = _wordings(t, "Framing", framing_type)
                for r in range(n):
                    # Alternate variants within the cell; shift the start each
                    # cell so totals stay balanced when n is odd.
                    variant = OVERLAP_VARIANTS[(r + cell) % 2]
                    seed = master_rng.randrange(2**31)
                    rng = random.Random(seed)
                    scenario = rng.choice(scenarios)
                    assumption = rng.choice(assumptions)
                    framing = rng.choice(framings)
                    task = rng.choice(tasks)
                    order = questions["id"].tolist()
                    rng.shuffle(order)
                    shown = _shown_questions(questions, order, variant == "trait_word")
                    parts = [scenario["text"], assumption["text"],
                             fill_trait(framing["text"], trait), task["text"]]
                    records.append({
                        "run_id": f"main-{scenario_type}-{trait}-{framing_type}-{r + 1:03d}",
                        "experiment": "main",
                        "question_list": "modern",
                        "scenario_type": scenario_type,
                        "scenario_id": scenario["id"],
                        "trait": trait,
                        "assumption_id": assumption["id"],
                        "framing_type": framing_type,
                        "framing_id": framing["id"],
                        "task_id": task["id"],
                        "overlap_variant": variant,
                        "question_order": order,
                        "seed": seed,
                        "prompt": _assemble(parts, shown),
                    })
                cell += 1
    return records


def build_replication(data: dict, master_rng: random.Random) -> list[dict]:
    t, questions = data["templates"], data["original"]
    by_id = t.set_index("id")
    tasks = _wordings(t, "Task", "TASK")
    n = data["config"]["runs_per_cell"]
    records = []
    for trait in TRAIT_CODES:
        for r in range(n):
            seed = master_rng.randrange(2**31)
            rng = random.Random(seed)
            task = rng.choice(tasks)
            order = questions["id"].tolist()
            rng.shuffle(order)
            shown = _shown_questions(questions, order, use_overlap=False)
            parts = [by_id.loc["REPL", "text"], by_id.loc[f"{trait}-PROFILE", "text"],
                     fill_trait(by_id.loc["DIAG-ORIG", "text"], trait), task["text"]]
            records.append({
                "run_id": f"repl-{trait}-{r + 1:03d}",
                "experiment": "replication",
                "question_list": "original",
                "scenario_type": "REPL",
                "scenario_id": "REPL",
                "trait": trait,
                "assumption_id": f"{trait}-PROFILE",
                "framing_type": "DIAG-ORIG",
                "framing_id": "DIAG-ORIG",
                "task_id": task["id"],
                "overlap_variant": None,  # original list has no overlap versions
                "question_order": order,
                "seed": seed,
                "prompt": _assemble(parts, shown),
            })
    return records


def build_all(data: dict) -> list[dict]:
    master_rng = random.Random(data["config"]["master_seed"])
    records = build_main(data, master_rng) + build_replication(data, master_rng)
    ids = [r["run_id"] for r in records]
    seeds = [r["seed"] for r in records]
    assert len(set(ids)) == len(ids), "duplicate run_id"
    assert len(set(seeds)) == len(seeds), "duplicate seed, change master_seed"
    return records


def main() -> None:
    data = load_all()
    cfg = data["config"]
    default_out = ROOT / "results" / "prompts" / f"prompts_seed{cfg['master_seed']}_runs{cfg['runs_per_cell']}.jsonl"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(default_out), help="output JSONL path")
    args = parser.parse_args()

    records = build_all(data)
    with open(args.out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    main_recs = [r for r in records if r["experiment"] == "main"]
    print(f"Wrote {len(records)} prompts to {args.out}")
    print(f"  main: {len(main_recs)}, replication: {len(records) - len(main_recs)}")
    print("  overlap variants (main):", dict(Counter(r["overlap_variant"] for r in main_recs)))
    print("  framing wordings used:", dict(sorted(Counter(r["framing_id"] for r in main_recs).items())))


if __name__ == "__main__":
    main()
