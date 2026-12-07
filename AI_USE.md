# AI use log

Log of AI assistance for the paper's AI-use declaration.

| Date | Tool / model | What it was used for | What I checked or changed |
|------|--------------|----------------------|---------------------------|
| 2026-12-07 | Claude Code (Claude Opus 5.5) | Set up repo structure (folders, `.gitignore`, `requirements.txt`, `config.yaml`, README skeleton); moved the replication-only template rows (`E-PROFILE`, `I-PROFILE`, `DIAG-ORIG`) from `data/prompt_templates.csv` to `data/local/replication_templates.csv`. | |
| 2026-12-07 | Claude Code (Claude Opus 5.5) | Installed Ollama (Homebrew); wrote `src/load_data.py` (loading and validation of config, question lists and templates). | |
| 2026-12-07 | Claude Code (Claude Opus 5.5) | Wrote `src/build_prompts.py` (prompt assembly, sampling, overlap balancing, seeding). | |
