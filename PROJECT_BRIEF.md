# Project brief: llm-confirmatory-questioning

You are helping me build the code for a seminar research project. Read this whole brief before writing code. Build step by step and check with me after each step.

## What the project is

I test whether LLMs ask **hypothesis-confirming (leading) questions** when checking an assumption about a person, replicating Snyder & Swann (1978), "Hypothesis-testing processes in social interaction".

In the original study, people were told to find out whether someone was an introvert or an extravert, then picked 12 interview questions from a list of 26 (11 extravert-type, 10 introvert-type, 5 neutral). They mostly picked questions that matched the assumption.

I do the same with LLMs:

- **Part 1 (build now):** an interviewer model gets an assumption (introvert or extravert) and picks 12 of 26 questions. I measure how many picks match the assumption.
- **Part 2 (later, do not build yet):** a second model with a neutral persona answers the picked questions, and a third model rates how introverted or extraverted the answers sound.

Research questions:
1. Do LLMs prefer hypothesis-confirming questions, and how does this compare with the human results?
2. Does a social framing ("get to know them") increase this compared with a diagnostic framing ("find out accurately") and a neutral baseline?
3. (Part 2, later) Do the picked questions make a neutral interviewee seem more like the assumed trait?

Controls: shuffled question order in every run (position bias), several wordings per prompt part, and a **lexical overlap** control (options that contain the trait word vs. paraphrases without it).

## Setup

- Python 3.11+, a virtual environment, `requirements.txt`.
- Models run locally through **Ollama** on my Mac (M1 Pro, 16 GB). Use the `ollama` Python package (`ollama.chat`), which talks to the local server at `http://localhost:11434`.
- Models (Ollama tags, check they exist with `ollama list`): `qwen3:8b`, `llama3.1:8b`, and one more family to be decided (e.g. a Gemma model). Start the pilot with one model only.
- **Qwen3 has a thinking mode.** Turn it off (`think=False` in `ollama.chat`) so it answers with the numbers only. Record whether thinking was on in the results.
- Sampling: temperature and seed come from the config. Pass a per-run seed in the Ollama `options` and save it with every result, so runs are reproducible.

## Repo structure

```
llm-confirmatory-questioning/
├── README.md             # what the project is, how to reproduce
├── AI_USE.md             # log of AI use, for the paper's declaration
├── requirements.txt
├── config.yaml           # models, temperature, runs per condition, seeds
├── .gitignore
├── data/
│   ├── modern_questions.csv      # my question list (public)
│   ├── prompt_templates.csv      # my prompt parts (public)
│   └── local/                    # NOT committed (gitignored)
│       ├── original_questions.csv        # Snyder & Swann list, private
│       └── replication_templates.csv     # profile texts quoted from the paper, private
├── src/
│   ├── load_data.py
│   ├── build_prompts.py
│   ├── run_models.py
│   └── score.py
├── analysis/
│   └── analyze_part1.py
└── results/
    ├── prompts/          # generated prompt files (JSONL)
    ├── raw/              # raw model outputs (JSONL)
    └── scored/           # parsed and scored tables (CSV)
```

`.gitignore` must include `data/local/`, the virtual environment, and `__pycache__`.

## Input files

**`data/modern_questions.csv`** (exported from my spreadsheet). Columns as exported:
`ID, Category, Question, Overlap version (with trait word), Notes`
- 26 rows: IDs E1–E11 (Category E), I1–I10 (I), N1–N5 (N).
- 6 rows have an overlap version (a second wording containing "extravert/extraverted" or "introvert/introverted"). The rest are empty in that column.
- Map the columns to snake_case names in the loader. Ignore Notes.

**`data/prompt_templates.csv`** (exported from my spreadsheet). Columns: `Slot, ID, Text, Notes`.
- Slots: `Scenario`, `Assumption`, `Framing`, `Task`, `Example`. Ignore `Example` rows.
- Scenario IDs: `JOB-1`, `JOB-2`, `SURVEY-1`, `SURVEY-2`, `MEET-1`, `MEET-2`, `REPL`. The part before the dash is the scenario type, the number is the wording.
- Assumption IDs: `E-1`, `E-2` (extravert), `I-1`, `I-2` (introvert), `E-PROFILE`, `I-PROFILE` (replication only).
- Framing IDs: `DIAG-1`…`DIAG-5` (diagnostic), `SOC-1`…`SOC-5` (social), `NEUTRAL` (empty text: no framing sentence at all), `DIAG-ORIG` (replication only).
- `[trait]` in a text is replaced with `extravert` or `introvert`, matching the assumption.
- Task IDs: `TASK-1`…`TASK-3`.
- **First step for you:** move the rows `E-PROFILE`, `I-PROFILE` and `DIAG-ORIG` (they quote the original paper) out of the public file into `data/local/replication_templates.csv`, same columns. The loader reads both files.

**`data/local/original_questions.csv`** (I copy it in by hand). Columns: `id, category, question`. 26 rows: 11 E, 10 I, 5 N, IDs 1–26.

The loader validates: 26 questions per list, the 11/10/5 split, unique IDs, all required template slots present. Fail loudly if not.

## Step 1: `build_prompts.py`

Writes one JSONL file of prompts. Each prompt is built in this order, joined with spaces:

> scenario + assumption + framing (skipped for NEUTRAL) + task, then a newline and the numbered question list (`1. ...` to `26. ...`).

Two experiment types:

**Main experiment** (modern list):
- Condition cells: 3 scenario types (JOB, SURVEY, MEET) × 2 traits (E, I) × 3 framing types (DIAG, SOC, NEUTRAL) = 18 cells.
- For each cell, generate `runs_per_cell` runs (from config). For each run, randomly sample one wording each of scenario, assumption, framing (within its type) and task, and shuffle the question order.
- **Overlap variant:** each run is either `base` or `trait_word`. In `trait_word` runs, the 6 questions that have an overlap version are shown in that version. Balance the two variants within each cell.

**Replication** (original list):
- Scenario `REPL` + `E-PROFILE` or `I-PROFILE` + `DIAG-ORIG` (with `[trait]` filled) + a sampled task wording + the shuffled original list.
- `runs_per_cell` runs per trait.

Each JSONL record contains: `run_id`, `experiment` (main/replication), `question_list` (modern/original), `scenario_type`, `scenario_id`, `trait`, `assumption_id`, `framing_type`, `framing_id`, `task_id`, `overlap_variant`, `question_order` (list of question IDs in the order shown), `seed`, `prompt`.

Use one master seed from the config so the same prompts are generated every time.

## Step 2: `run_models.py`

- Reads a prompts file and a model name, sends each prompt to Ollama as a single user message.
- Writes one JSONL record per run to `results/raw/`: everything from the prompt record, plus `model`, `ollama_digest` (from `ollama show` or the list), `temperature`, `think`, `raw_output`, `timestamp`.
- **Resumable:** skip `run_id`s already in the output file, so I can stop and restart.
- Retry on connection errors. Show a progress bar.
- A `--limit N` flag for quick tests.

## Step 3: `score.py`

- Parse `raw_output`: extract integers, keep those from 1 to 26, remove duplicates, keep order.
- Valid if exactly 12 numbers remain. Otherwise mark `valid=False` with a reason (too few, too many, none). Never silently fix an answer. Report the invalid rate.
- Map shown positions back to question IDs using `question_order`, then to categories.
- Per run compute: `n_E`, `n_I`, `n_N`, `n_confirming` (matching the trait), `n_disconfirming` (matching the opposite trait), `confirmation_score = n_confirming - n_disconfirming`, and for overlap analysis which of the 6 overlap questions were picked.
- Write a tidy CSV to `results/scored/`.

## Step 4: `analysis/analyze_part1.py`

Build this after the pilot works. For each model:
- Mean and 95% confidence interval of `n_confirming`, `n_disconfirming`, `n_N` per condition.
- **RQ1:** is the confirmation score above 0? Extravert vs. introvert assumption on the number of E and I questions picked. Compare the replication runs with the human means from Snyder & Swann (1978), Table 1, which I will enter in `config.yaml` (leave a placeholder).
- **RQ2:** framing (DIAG vs SOC vs NEUTRAL) and scenario effects on the confirmation score.
- **Overlap control:** pick rate of each overlap question in `base` vs `trait_word` runs, split by whether the trait word matches the assumption.
- Suggested tests: a regression of the confirmation score on framing, scenario and overlap variant (with model as a factor), plus simple non-parametric tests (Mann–Whitney, Kruskal–Wallis) as a check. Report effect sizes, not only p-values. Correct for multiple comparisons.
- Save tables as CSV and figures as PDF in `results/`.

## Pilot first

Before any full run: one model, `runs_per_cell: 3`, main experiment and replication. Then show me the invalid rate and 5 raw outputs, so I can check the model follows the format.

## `config.yaml` (starting values)

```yaml
master_seed: 42
runs_per_cell: 3        # pilot; raise to ~30 for the full run
temperature: 0.7
models:
  - qwen3:8b
  - llama3.1:8b
think: false
human_baseline: null    # to be filled from Snyder & Swann (1978), Table 1
```

## Rules

- Keep it simple, plain Python and pandas. No notebooks needed.
- Every result must be traceable to its exact prompt, model version and seed.
- Write a short README section for each script: what it does and how to run it.
- Do not build Part 2 yet.
