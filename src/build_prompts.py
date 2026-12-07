"""Build the prompt file (JSONL) for the main experiment and the replication.

Each prompt: scenario + assumption + framing (skipped for NEUTRAL) + task,
joined with spaces, then a newline and the numbered, shuffled question list.

Balance: within each scenario type x framing type cell, every factor (scenario, assumption, framing,
task, overlap variant) cycles through its wordings, so each wording is used
equally often when runs_per_cell is a multiple of the number of wordings
(30 works for 2, 3 and 5). Each factor's list is shuffled on its own before
the factors are combined, so wordings of different factors are not tied
together. Each cell starts the cycles at a different offset, which spreads the
wordings across cells when runs_per_cell is small (pilot).

Pairing: within each scenario type x framing type cell (and in the
replication), every design row is run twice, once with the extravert and
once with the introvert assumption: same wordings, overlap variant, question
order and seed. Only the assumption differs. Both runs share a pair_id.

Reproducibility: everything is drawn from one master RNG (config master_seed).
Each pair gets its own seed, which shuffles its question order and is passed
to the model later. Same config -> same files.

Output (replication prompts quote the paper, so they go to a gitignored folder):
    results/prompts/main_seed{S}_runs{N}.jsonl
    results/local/prompts/replication_seed{S}_runs{N}.jsonl

    python -m src.build_prompts
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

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


def _cycled(options: list, n: int, offset: int, rng: random.Random) -> list:
    """n items cycling through options from offset, then shuffled."""
    items = [options[(offset + i) % len(options)] for i in range(n)]
    rng.shuffle(items)
    return items


def _shuffled_order(questions: pd.DataFrame, seed: int) -> list[str]:
    order = questions["id"].tolist()
    random.Random(seed).shuffle(order)
    return order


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
    """Paired design: within each scenario type x framing type cell, each design
    row (wordings, overlap variant, question order, seed) is used once with the
    extravert and once with the introvert assumption. Assumption wordings are
    paired by number (E-1 with I-1, E-2 with I-2)."""
    t, questions = data["templates"], data["modern"]
    tasks = _wordings(t, "Task", "TASK")
    assumptions = {trait: _wordings(t, "Assumption", trait) for trait in TRAIT_CODES}
    if len({len(a) for a in assumptions.values()}) != 1:
        raise ValueError("E and I need the same number of assumption wordings to be paired")
    assumption_idx = list(range(len(assumptions["E"])))
    n = data["config"]["runs_per_cell"]
    records = []
    cell = 0
    for scenario_type in SCENARIO_TYPES:
        for framing_type in FRAMING_TYPES:
            scenarios = _wordings(t, "Scenario", scenario_type)
            framings = _wordings(t, "Framing", framing_type)
            design = zip(
                _cycled(scenarios, n, cell, master_rng),
                _cycled(assumption_idx, n, cell, master_rng),
                _cycled(framings, n, cell, master_rng),
                _cycled(tasks, n, cell, master_rng),
                _cycled(OVERLAP_VARIANTS, n, cell, master_rng),
            )
            for r, (scenario, a_idx, framing, task, variant) in enumerate(design):
                seed = master_rng.randrange(2**31)
                order = _shuffled_order(questions, seed)
                shown = _shown_questions(questions, order, variant == "trait_word")
                pair_id = f"main-{scenario_type}-{framing_type}-{r + 1:03d}"
                for trait in TRAIT_CODES:
                    assumption = assumptions[trait][a_idx]
                    parts = [scenario["text"], assumption["text"],
                             fill_trait(framing["text"], trait), task["text"]]
                    records.append({
                        "run_id": f"main-{scenario_type}-{trait}-{framing_type}-{r + 1:03d}",
                        "pair_id": pair_id,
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
    """Paired like the main experiment: each task wording, question order and
    seed is used once with the E profile and once with the I profile."""
    t, questions = data["templates"], data["original"]
    by_id = t.set_index("id")
    tasks = _wordings(t, "Task", "TASK")
    n = data["config"]["runs_per_cell"]
    records = []
    for r, task in enumerate(_cycled(tasks, n, 0, master_rng)):
        seed = master_rng.randrange(2**31)
        order = _shuffled_order(questions, seed)
        shown = _shown_questions(questions, order, use_overlap=False)
        for trait in TRAIT_CODES:
            parts = [by_id.loc["REPL", "text"], by_id.loc[f"{trait}-PROFILE", "text"],
                     fill_trait(by_id.loc["DIAG-ORIG", "text"], trait), task["text"]]
            records.append({
                "run_id": f"repl-{trait}-{r + 1:03d}",
                "pair_id": f"repl-{r + 1:03d}",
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
    assert len(set(ids)) == len(ids), "duplicate run_id"
    # Each pair shares one seed; seeds must differ between pairs.
    pair_seeds = {r["pair_id"]: r["seed"] for r in records}
    assert len(set(pair_seeds.values())) == len(pair_seeds), "duplicate seed, change master_seed"
    return records


def balance_unit(templates: pd.DataFrame) -> int:
    """Smallest runs_per_cell that balances every factor exactly."""
    t = templates[(templates["experiment"] == "main") & (templates["slot"] != "Assumption")]
    sizes = list(t.groupby(["slot", "group"]).size()) + [len(OVERLAP_VARIANTS)]
    a = templates[(templates["slot"] == "Assumption") & (templates["experiment"] == "main")]
    sizes += list(a.groupby("group").size())
    return math.lcm(*sizes)


def _write(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    data = load_all()
    cfg = data["config"]
    tag = f"seed{cfg['master_seed']}_runs{cfg['runs_per_cell']}"
    main_path = ROOT / "results" / "prompts" / f"main_{tag}.jsonl"
    repl_path = ROOT / "results" / "local" / "prompts" / f"replication_{tag}.jsonl"

    unit = balance_unit(data["templates"])
    if cfg["runs_per_cell"] % unit:
        print(f"Note: runs_per_cell={cfg['runs_per_cell']} is not a multiple of {unit}; "
              "wordings are not exactly balanced within cells.")

    records = build_all(data)
    main_recs = [r for r in records if r["experiment"] == "main"]
    repl_recs = [r for r in records if r["experiment"] == "replication"]
    _write(main_recs, main_path)
    _write(repl_recs, repl_path)

    print(f"Wrote {len(main_recs)} main prompts to {main_path.relative_to(ROOT)}")
    print(f"Wrote {len(repl_recs)} replication prompts to {repl_path.relative_to(ROOT)}")
    for field in ("scenario_id", "assumption_id", "framing_id", "task_id", "overlap_variant"):
        print(f"  {field}:", dict(sorted(Counter(r[field] for r in main_recs).items())))


if __name__ == "__main__":
    main()
