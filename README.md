# llm-confirmatory-questioning

Do LLMs ask hypothesis-confirming questions? A replication of Snyder & Swann (1978),
"Hypothesis-testing processes in social interaction", with local LLMs.

An interviewer model is told that a person is probably an introvert or an extravert
and picks 12 of 26 interview questions (11 extravert-type, 10 introvert-type,
5 neutral). We measure how many picks match the assumption, and whether a social
framing ("get to know them") changes this compared with a diagnostic framing
("find out accurately") and a neutral baseline.

## Setup

Requires Python 3.11+ and [Ollama](https://ollama.com) running locally.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama pull qwen3:8b
ollama pull llama3.1:8b
ollama pull gemma3:12b
```

## Data

| File | Public | Content |
|------|--------|---------|
| `data/modern_questions.csv` | yes | 26 new questions (E1–E11, I1–I10, N1–N5), 6 with a trait-word overlap version |
| `data/prompt_templates.csv` | yes | Prompt parts: scenario, assumption, framing, task wordings |
| `data/local/original_questions.csv` | no | Original Snyder & Swann question list |
| `data/local/replication_templates.csv` | no | Profile texts and instruction quoted from the paper |

`data/local/` is gitignored because it quotes the original paper. To reproduce the
replication condition, add these two files by hand.

## Configuration

`config.yaml` holds the master seed, runs per condition cell, temperature, models,
the thinking-mode setting, and (later) the human baseline from Snyder & Swann, Table 1.

## Scripts

<!-- One section per script: what it does and how to run it. Filled in as each step is built. -->

### `src/load_data.py`
Loads `config.yaml`, both question lists and the prompt templates (public and
private files), maps the column names to snake_case and checks everything:
26 questions per list, the 11/10/5 E/I/N split, unique IDs, 6 overlap versions that
contain their trait word (and base wordings that contain none), all required
template IDs present, and `[trait]` as the only placeholder. Any problem raises an
error; nothing is fixed silently. The other scripts import it.

```bash
python -m src.load_data   # check all input files and print a summary
```

### `src/build_prompts.py`
Writes the prompt files (JSONL). Each prompt is scenario + assumption + framing
(left out for `NEUTRAL`) + task, then the numbered question list in a shuffled order.

- **Main experiment** (modern list): 3 scenario types × 2 traits × 3 framing types
  = 18 cells, `runs_per_cell` runs each. In `trait_word` runs the 6 overlap
  questions are shown in their trait-word version; in `base` runs they are not.
- **Replication** (original list): `REPL` + `E-PROFILE`/`I-PROFILE` + `DIAG-ORIG`
  + a task wording, `runs_per_cell` runs per trait.

**Balance.** Within each cell, every factor cycles through its wordings
(scenario 2, assumption 2, framing 5, task 3, overlap variant 2). Each factor's
list is shuffled separately before the factors are combined, so wordings of
different factors are not paired in a fixed way. With `runs_per_cell: 30` every
wording appears exactly equally often in every cell. With fewer runs (pilot)
the cycles start at a different point in each cell, so all wordings are still used
but not perfectly balanced; the script prints a note.

**Pairing.** Within each scenario type × framing type cell (and in the replication),
every design row is run twice: once with the extravert and once with the introvert
assumption, with the same wordings, overlap variant, question order and seed.
Assumption wordings are paired by number (E-1 with I-1). The two runs share a
`pair_id`, so the assumption is the only difference between them.

**Reproducibility.** Everything is drawn from the master seed. Each pair has its
own `seed`, which shuffles its question order and is passed to the model. The same
config always gives the same files. `question_order` lists the question IDs in the
order shown, so answers can be mapped back.

```bash
python -m src.build_prompts
# -> results/prompts/main_seed42_runs3.jsonl
# -> results/local/prompts/replication_seed42_runs3.jsonl   (gitignored)
```

### `src/run_models.py`
Sends each prompt to a local Ollama model as a single user message and saves one
JSONL record per run: the full prompt record plus `model`, `ollama_digest`,
`ollama_version`, `temperature`, `think`, `raw_output`, `thinking_output`, token
counts and `timestamp`. The run's `seed` and the config temperature go into the
Ollama options. `think` comes from the config for models that support thinking
(Qwen3) and is `null` for others.

Resumable: run_ids already in the output file are skipped, so you can stop with
Ctrl-C and restart. If the prompts were rebuilt and a saved prompt no longer
matches, the script stops instead of mixing old and new runs. Connection errors are retried. Outputs from prompts in
`results/local/` are written to `results/local/raw/` (gitignored).

```bash
python -m src.run_models --prompts results/prompts/main_seed42_runs3.jsonl --model qwen3:8b
python -m src.run_models --prompts results/local/prompts/replication_seed42_runs3.jsonl --model qwen3:8b
python -m src.run_models --prompts ... --model ... --limit 5   # quick test
```

### `src/score.py`
Parses and scores the raw outputs for one tag (e.g. `seed42_runs3`), across all
models and both experiments.

- **Parsing:** only the longest list of integers separated by commas (", and" and
  " and" also count as separators) is used, so other numbers in the text ("Here are
  the 12 questions:") are ignored.
  Valid only if the list has exactly 12 numbers, all 1–26, no duplicates.
  Otherwise `valid=False` with a reason (`none`, `too_few`, `too_many`,
  `duplicates`, `out_of_range`, `ambiguous`). Nothing is trimmed or repaired.
  Answers with any text besides the list get `extra_text=True`.
- **Scoring:** shown positions → question IDs (via `question_order`) → categories.
  Per run: `n_E`, `n_I`, `n_N`, `n_confirming`, `n_disconfirming`,
  `confirmation_score`, the picked positions and IDs, and `picked_<ID>` (0/1) for
  the 6 overlap questions.

Outputs (IDs and categories only, no question text):

- `results/scored/<tag>_runs.csv` — one row per run
- `results/scored/<tag>_picks.csv` — one row per pick, with its shown position
- `results/scored/<tag>_position_bias.csv` — pick rate per shown position, per model
- `results/local/<tag>_flagged_outputs.csv` — invalid or extra-text answers with the
  raw output, for checking by hand (gitignored)

```bash
python -m src.score                  # tag from config
python -m src.score --tag seed42_runs30
```

### `analysis/analyze_part1.py`
Analyses all valid runs of one tag and reports every result **separately per
assumption** (extravert / introvert). Chance levels are the expected picks if 12 of
the 26 questions were chosen at random: 5.08 E, 4.62 I, 2.31 N, so the chance
confirmation score is +0.46 (E assumption) and −0.46 (I assumption). Tests are
against these chance levels, not against 0.

Tables (`results/analysis/<tag>/tables/`, CSV):

| Table | Content |
|---|---|
| `invalid_rates`, `invalid_reasons` | invalid runs per model, experiment and condition cell |
| `descriptives` | mean, SD, 95% CI of all counts and the confirmation score, per assumption × framing / scenario / overlap variant |
| `rq1_vs_chance` | confirming, disconfirming picks and confirmation score vs chance (one-sample t, Wilcoxon; Cohen's d, rank-biserial r) |
| `rq1_assumption_effect` | E vs I assumption on n_E, n_I, n_N: all valid runs (Welch t, Mann–Whitney; Hedges' g) and, as a robustness check, complete pairs only (paired t, Wilcoxon; d_z) |
| `rq1_human_comparison` | replication runs vs Snyder & Swann (1978) Table 1 (`human_baseline`, `human_incentive` in `config.yaml`; Welch t from summary statistics, Hedges' g) |
| `rq2_regression` | OLS: confirmation score ~ framing (ref. NEUTRAL) + scenario + overlap variant (+ model), per assumption, pooled and per model; SEs clustered by `pair_id` |
| `rq2_nonparametric` | Kruskal–Wallis (ε²) and pairwise Mann–Whitney (rank-biserial r) for framing and scenario |
| `overlap` | pick rate of each overlap question in `base` vs `trait_word` runs, split by whether its trait word matches the assumption (Fisher's exact test) |

p-values are Holm-corrected within each table (`p_holm`).

Figures (`results/analysis/<tag>/figures/`, PDF): confirmation score by framing per
model and assumption, replication vs human means, and pick rate by list position.

```bash
python -m analysis.analyze_part1                 # tag from config
python -m analysis.analyze_part1 --tag seed42_runs30
```

### EXPLORATORY: `analysis/explore_valence.py` (post hoc)
Tests whether the social framing leads models to avoid negatively worded introvert
questions. Items coded negative (difficulty, discomfort, avoidance): I2, I3, I7, I9.
This coding was made after seeing the full-run results, so it is exploratory.
Logistic regression per model and assumption on the I items, picked ~ framing ×
negative (SEs clustered by run), on all runs and on `base` runs only; plus
per-question pick rates and the mean picks per item type (negative I, other I, E, N)
for each framing.

```bash
python -m analysis.explore_valence --tag seed42_runs30
# -> results/analysis/seed42_runs30/exploratory/
```

### EXPLORATORY: `src/make_rating_sheet.py` and `analysis/valence_ratings.py`
Follow-up that replaces the post-hoc coding with human valence ratings.

1. `python -m src.make_rating_sheet` writes `data/valence_rating_sheet.csv` (all 26
   modern questions in a fixed random order, numbered 1–26, no IDs or categories,
   an instruction line, and an empty `rating` column: 1 = very negative to
   5 = very positive) and `data/valence_rating_key.csv` (item → question ID; raters
   don't need it).
2. Each rater fills in a copy. Save completed sheets in
   `data/local/valence_ratings/` (gitignored), one file per rater, e.g. `rater_01.csv`.
3. `python -m analysis.valence_ratings --tag seed42_runs30` checks every file
   (items 1–26, unchanged questions, a whole-number rating 1–5 for every item;
   errors stop the script), reports inter-rater reliability (ICC(2,1), ICC(2,k)),
   and reruns the valence test with each question's mean rating: picked ~ framing
   × valence (I items; and all items with category as a covariate), per model and
   assumption, on all runs and base runs only.
   Outputs: `results/analysis/<tag>/exploratory/ratings/`.

## Results layout

- `results/prompts/` — main-experiment prompt files (JSONL)
- `results/raw/` — main-experiment raw model outputs (JSONL)
- `results/scored/` — parsed and scored tables (CSV), both experiments. Contains
  only question IDs and categories, no paper text.
- `results/analysis/<tag>/` — analysis tables (CSV) and figures (PDF).
  `exploratory/` holds the post-hoc valence analyses (see its README).
- `results/local/` — **gitignored**. Replication prompts and raw outputs, which
  quote the original paper.
