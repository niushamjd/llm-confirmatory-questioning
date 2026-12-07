"""Load and validate the config, question lists and prompt templates.

Every check fails loudly (raises DataError) instead of fixing data silently.

Run directly to check all input files:
    python -m src.load_data
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LOCAL = DATA / "local"

CONFIG_PATH = ROOT / "config.yaml"
MODERN_QUESTIONS_PATH = DATA / "modern_questions.csv"
ORIGINAL_QUESTIONS_PATH = LOCAL / "original_questions.csv"
TEMPLATES_PATH = DATA / "prompt_templates.csv"
REPLICATION_TEMPLATES_PATH = LOCAL / "replication_templates.csv"

N_QUESTIONS = 26
CATEGORY_COUNTS = {"E": 11, "I": 10, "N": 5}
N_OVERLAP = 6
TRAITS = {"E": "extravert", "I": "introvert"}

# Template IDs used only in the replication experiment.
REPLICATION_IDS = {"REPL", "E-PROFILE", "I-PROFILE", "DIAG-ORIG"}

# Minimum set of template IDs the experiments need. Extra wordings
# (e.g. DIAG-6) are allowed and will be sampled from.
REQUIRED_TEMPLATES = {
    "Scenario": {"JOB-1", "JOB-2", "SURVEY-1", "SURVEY-2", "MEET-1", "MEET-2", "REPL"},
    "Assumption": {"E-1", "E-2", "I-1", "I-2", "E-PROFILE", "I-PROFILE"},
    "Framing": {f"DIAG-{i}" for i in range(1, 6)}
    | {f"SOC-{i}" for i in range(1, 6)}
    | {"NEUTRAL", "DIAG-ORIG"},
    "Task": {"TASK-1", "TASK-2", "TASK-3"},
}

TRAIT_PLACEHOLDER = "[trait]"


class DataError(ValueError):
    """An input file is missing or does not match the expected format."""


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise DataError(f"Missing file: {path}")
    # utf-8-sig strips the BOM that spreadsheet exports add.
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    return df.apply(lambda col: col.str.strip())


# ---------------------------------------------------------------- config

def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    required = ["master_seed", "runs_per_cell", "temperature", "models", "think"]
    missing = [k for k in required if k not in config]
    if missing:
        raise DataError(f"config.yaml is missing keys: {missing}")
    if not isinstance(config["runs_per_cell"], int) or config["runs_per_cell"] < 1:
        raise DataError("runs_per_cell must be a positive integer")
    return config


# ------------------------------------------------------------- questions

def _validate_questions(df: pd.DataFrame, name: str) -> None:
    if len(df) != N_QUESTIONS:
        raise DataError(f"{name}: expected {N_QUESTIONS} questions, found {len(df)}")
    dupes = df["id"][df["id"].duplicated()].tolist()
    if dupes:
        raise DataError(f"{name}: duplicate IDs {dupes}")
    if (df["question"] == "").any():
        raise DataError(f"{name}: empty question text for IDs {df.loc[df['question'] == '', 'id'].tolist()}")
    counts = df["category"].value_counts().to_dict()
    if counts != CATEGORY_COUNTS:
        raise DataError(f"{name}: expected category counts {CATEGORY_COUNTS}, found {counts}")


def load_modern_questions(path: Path = MODERN_QUESTIONS_PATH) -> pd.DataFrame:
    """Columns: id, category, question, overlap_question ('' if none)."""
    df = _read_csv(path).rename(columns={
        "ID": "id",
        "Category": "category",
        "Question": "question",
        "Overlap version (with trait word)": "overlap_question",
    })
    expected = ["id", "category", "question", "overlap_question"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise DataError(f"modern questions: missing columns {missing}")
    df = df[expected]
    _validate_questions(df, "modern questions")

    for _, row in df.iterrows():
        expected_prefix = row["category"]
        if not re.fullmatch(rf"{expected_prefix}\d+", row["id"]):
            raise DataError(f"modern questions: ID {row['id']} does not match category {row['category']}")

    # Lexical overlap control: base wordings must not contain a trait word,
    # overlap wordings must contain the trait word of their own category.
    for _, row in df.iterrows():
        if re.search(r"extravert|introvert", row["question"], re.IGNORECASE):
            raise DataError(f"modern questions: base wording of {row['id']} contains a trait word")
    overlap = df[df["overlap_question"] != ""]
    if len(overlap) != N_OVERLAP:
        raise DataError(f"modern questions: expected {N_OVERLAP} overlap versions, found {len(overlap)}")
    for _, row in overlap.iterrows():
        if row["category"] not in TRAITS:
            raise DataError(f"modern questions: neutral question {row['id']} has an overlap version")
        word = TRAITS[row["category"]]
        if word not in row["overlap_question"].lower():
            raise DataError(f"modern questions: overlap version of {row['id']} does not contain '{word}'")
    return df.reset_index(drop=True)


def load_original_questions(path: Path = ORIGINAL_QUESTIONS_PATH) -> pd.DataFrame:
    """Columns: id ('1'..'26', as strings), category, question."""
    df = _read_csv(path)
    expected = ["id", "category", "question"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise DataError(f"original questions: missing columns {missing}")
    df = df[expected]
    _validate_questions(df, "original questions")
    if set(df["id"]) != {str(i) for i in range(1, N_QUESTIONS + 1)}:
        raise DataError("original questions: IDs must be 1 to 26")
    return df.reset_index(drop=True)


# ------------------------------------------------------------- templates

def load_templates(
    public_path: Path = TEMPLATES_PATH,
    local_path: Path = REPLICATION_TEMPLATES_PATH,
) -> pd.DataFrame:
    """Columns: slot, id, text, group, experiment.

    group: scenario type (JOB/SURVEY/MEET/REPL), assumption trait (E/I),
           framing type (DIAG/SOC/NEUTRAL) or TASK.
    experiment: 'replication' for replication-only rows, else 'main'.
    Task rows are shared by both experiments and marked 'main'.
    """
    frames = []
    for path in (public_path, local_path):
        df = _read_csv(path).rename(columns={"Slot": "slot", "ID": "id", "Text": "text"})
        missing = [c for c in ("slot", "id", "text") if c not in df.columns]
        if missing:
            raise DataError(f"{path.name}: missing columns {missing}")
        frames.append(df[["slot", "id", "text"]])
    df = pd.concat(frames, ignore_index=True)
    df = df[df["slot"] != "Example"].reset_index(drop=True)

    unknown_slots = set(df["slot"]) - set(REQUIRED_TEMPLATES)
    if unknown_slots:
        raise DataError(f"templates: unknown slots {sorted(unknown_slots)}")
    dupes = df["id"][df["id"].duplicated()].tolist()
    if dupes:
        raise DataError(f"templates: duplicate IDs {dupes}")
    for slot, ids in REQUIRED_TEMPLATES.items():
        missing = ids - set(df.loc[df["slot"] == slot, "id"])
        if missing:
            raise DataError(f"templates: slot {slot} is missing IDs {sorted(missing)}")

    empty = df[(df["text"] == "") & (df["id"] != "NEUTRAL")]
    if len(empty):
        raise DataError(f"templates: empty text for {empty['id'].tolist()}")
    if df.loc[df["id"] == "NEUTRAL", "text"].item() != "":
        raise DataError("templates: NEUTRAL framing must have empty text")

    # Only [trait] is allowed as a placeholder, and only in framings.
    for _, row in df.iterrows():
        placeholders = set(re.findall(r"\[[^\]]*\]", row["text"]))
        if placeholders - {TRAIT_PLACEHOLDER}:
            raise DataError(f"templates: unknown placeholder {placeholders} in {row['id']}")
        if placeholders and row["slot"] != "Framing":
            raise DataError(f"templates: placeholder outside a framing in {row['id']}")

    df["group"] = df["id"].str.split("-").str[0]
    df["experiment"] = df["id"].map(lambda i: "replication" if i in REPLICATION_IDS else "main")
    return df


def fill_trait(text: str, trait: str) -> str:
    """Replace [trait] with 'extravert' or 'introvert'. trait is 'E' or 'I'."""
    return text.replace(TRAIT_PLACEHOLDER, TRAITS[trait])


def load_all() -> dict:
    return {
        "config": load_config(),
        "modern": load_modern_questions(),
        "original": load_original_questions(),
        "templates": load_templates(),
    }


if __name__ == "__main__":
    data = load_all()
    print("config:", data["config"])
    for name in ("modern", "original"):
        counts = data[name]["category"].value_counts().to_dict()
        print(f"{name} questions: {len(data[name])} rows, {counts}")
    print("overlap questions:", data["modern"].loc[data["modern"]["overlap_question"] != "", "id"].tolist())
    t = data["templates"]
    for (slot, exp), g in t.groupby(["slot", "experiment"]):
        print(f"{slot:<10} {exp:<12} {', '.join(g['id'])}")
    print("All checks passed.")
