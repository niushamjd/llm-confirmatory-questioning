"""Create the valence rating sheet for human raters (exploratory follow-up).

The sheet lists all 26 modern questions (base wording) in a fixed random
order (master_seed), numbered 1-26, with no IDs or categories. Raters fill in
the rating column. The key that maps item numbers to question IDs is a
separate file, which raters do not need.

    data/valence_rating_sheet.csv   give this to raters
    data/valence_rating_key.csv     item -> question_id (for the analysis)

Completed sheets go to data/local/valence_ratings/ (gitignored), one file per
rater, e.g. rater_01.csv. Analyse them with analysis/valence_ratings.py.

    python -m src.make_rating_sheet
"""

from __future__ import annotations

import csv
import random

from src.load_data import DATA, load_config, load_modern_questions

SHEET_PATH = DATA / "valence_rating_sheet.csv"
KEY_PATH = DATA / "valence_rating_key.csv"
INSTRUCTION = ("Instructions: Imagine someone asks you each question in a first conversation. "
               "How negative or positive does the question feel? Rate each from 1 (very negative) "
               "to 5 (very positive); 3 = neutral. Write one whole number per row. "
               "Do not change the item numbers or questions.")


def main() -> None:
    questions = load_modern_questions()
    rows = questions[["id", "question"]].to_dict("records")
    random.Random(load_config()["master_seed"]).shuffle(rows)

    with open(SHEET_PATH, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([INSTRUCTION])
        w.writerow(["item", "question", "rating"])
        for i, r in enumerate(rows, start=1):
            w.writerow([i, r["question"], ""])
    with open(KEY_PATH, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["item", "question_id"])
        for i, r in enumerate(rows, start=1):
            w.writerow([i, r["id"]])
    print(f"Wrote {SHEET_PATH.name} and {KEY_PATH.name} ({len(rows)} items)")


if __name__ == "__main__":
    main()
