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
Writes one JSONL file with all prompts. Each prompt is scenario + assumption +
framing (left out for `NEUTRAL`) + task, then the numbered question list in a
shuffled order.

- **Main experiment** (modern list): 3 scenario types × 2 traits × 3 framing types
  = 18 cells, `runs_per_cell` runs each. Every run samples one wording per prompt
  part and shuffles the questions. Runs alternate between `base` and `trait_word`
  (the 6 overlap questions shown in their trait-word version); with an odd
  `runs_per_cell` the extra run alternates between cells, so the totals stay equal.
- **Replication** (original list): `REPL` + `E-PROFILE`/`I-PROFILE` + `DIAG-ORIG`
  + a sampled task, `runs_per_cell` runs per trait.

The master seed draws one seed per run; that seed alone drives the run's sampling
and shuffling, and is passed to the model later. The same config always gives the
same file. `question_order` lists the question IDs in the order shown, so answers
can be mapped back.

```bash
python -m src.build_prompts                    # results/prompts/prompts_seed42_runs3.jsonl
python -m src.build_prompts --out my_file.jsonl
```

### `src/run_models.py`
_To do._

### `src/score.py`
_To do._

### `analysis/analyze_part1.py`
_To do._

## Results layout

- `results/prompts/` — generated prompt files (JSONL)
- `results/raw/` — raw model outputs (JSONL)
- `results/scored/` — parsed and scored tables (CSV)
