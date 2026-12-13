# AI use log

Log of AI assistance for the paper's AI-use declaration.

| Date | Tool / model | What it was used for | What I checked or changed |
|------|--------------|----------------------|---------------------------|
| 2026-12-07 | Claude Code (Claude Opus 5.5) | Set up repo structure (folders, `.gitignore`, `requirements.txt`, `config.yaml`, README skeleton); moved the replication-only template rows (`E-PROFILE`, `I-PROFILE`, `DIAG-ORIG`) from `data/prompt_templates.csv` to `data/local/replication_templates.csv`. | |
| 2026-12-07 | Claude Code (Claude Opus 5.5) | Installed Ollama (Homebrew); wrote `src/load_data.py` (loading and validation of config, question lists and templates). | |
| 2026-12-07 | Claude Code (Claude Opus 5.5) | Wrote `src/build_prompts.py` (prompt assembly, sampling, overlap balancing, seeding). | |
| 2026-12-07 | Claude Code (Claude Opus 5.5) | Changed `src/build_prompts.py` to balanced cycling of wordings within cells; moved replication prompts to gitignored `results/local/`. | |
| 2026-12-07 | Claude Code (Claude Opus 5.5) | Wrote `src/run_models.py`; ran the pilot (qwen3:8b, 60 runs) and a first format check. | |
| 2026-12-07 | Claude Code (Claude Opus 5.5) | Paired E/I design in `src/build_prompts.py`; stale-output check in `src/run_models.py`; wrote `src/score.py`; ran pilots on qwen3:8b and llama3.1:8b. | |
| 2026-12-07 | Claude Code (Claude Opus 5.5) | Entered human baselines from Snyder & Swann (1978) Table 1 into `config.yaml` (values given by me); parser accepts "and"; wrote `analysis/analyze_part1.py` (tests vs chance, assumption effect, human comparison, regression, non-parametric checks, overlap, figures); added gemma3:12b. | |
| 2026-12-13 | Claude Code (Claude Opus 5.5) | Ran full experiment; suggested the post-hoc valence hypothesis (social framing avoids negatively worded I items) and wrote `analysis/explore_valence.py`; the negative-item coding (I2, I3, I7, I9) was proposed by Claude after seeing results. | |
| 2026-12-13 | Claude Code (Claude Opus 5.5) | Wrote `src/make_rating_sheet.py` (valence rating sheet for human raters) and `analysis/valence_ratings.py` (exploratory: checks ratings, ICC, valence test with mean ratings); tested only with simulated ratings, which were not saved. | |
