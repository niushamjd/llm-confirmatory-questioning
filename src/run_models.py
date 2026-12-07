"""Send each prompt to a local Ollama model and save the raw outputs (JSONL).

One user message per run, temperature from config, the run's own seed in the
Ollama options. Thinking is set from config (think: false) for models that
support it; for other models it is recorded as null.

Resumable: run_ids already in the output file are skipped, so the script can
be stopped and restarted. Connection errors are retried.

Output goes next to the prompts' privacy level:
    results/prompts/X.jsonl        -> results/raw/X__<model>.jsonl
    results/local/prompts/X.jsonl  -> results/local/raw/X__<model>.jsonl  (gitignored)

    python -m src.run_models --prompts results/prompts/main_seed42_runs3.jsonl --model qwen3:8b
    python -m src.run_models --prompts ... --model ... --limit 5
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import httpx
import ollama
from tqdm import tqdm

from src.load_data import ROOT, load_config

OLLAMA_URL = "http://localhost:11434"
MAX_RETRIES = 5


def default_out_path(prompts_path: Path, model: str) -> Path:
    prompts_path = prompts_path.resolve()
    local = (ROOT / "results" / "local") in prompts_path.parents
    base = ROOT / "results" / ("local/raw" if local else "raw")
    safe_model = model.replace(":", "-").replace("/", "-")
    return base / f"{prompts_path.stem}__{safe_model}.jsonl"


def load_done(out_path: Path) -> dict[str, str]:
    """{run_id: prompt} already saved. Drops a broken last line left by an interrupted write."""
    if not out_path.exists():
        return {}
    lines = out_path.read_text(encoding="utf-8").splitlines()
    good, done = [], {}
    for i, line in enumerate(lines):
        try:
            rec = json.loads(line)
            done[rec["run_id"]] = rec["prompt"]
            good.append(line)
        except (json.JSONDecodeError, KeyError):
            if i != len(lines) - 1:
                raise RuntimeError(f"{out_path}: corrupt line {i + 1} (not the last line); check by hand")
            print(f"Dropping incomplete last line in {out_path.name}")
    if len(good) != len(lines):
        out_path.write_text("".join(l + "\n" for l in good), encoding="utf-8")
    return done


def model_info(model: str) -> tuple[str, bool]:
    """(digest, supports_thinking). Fails if the model is not pulled."""
    digests = {m.model: m.digest for m in ollama.list().models}
    if model not in digests:
        raise SystemExit(f"Model {model} not found. Pulled models: {sorted(digests)}. Run: ollama pull {model}")
    caps = ollama.show(model).capabilities or []
    return digests[model], "thinking" in caps


def ollama_version() -> str:
    with urllib.request.urlopen(f"{OLLAMA_URL}/api/version", timeout=10) as r:
        return json.load(r)["version"]


def chat_with_retry(model: str, prompt: str, options: dict, think: bool | None):
    kwargs = {"think": think} if think is not None else {}
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return ollama.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                options=options,
                **kwargs,
            )
        except (ConnectionError, httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError) as e:
            if attempt == MAX_RETRIES:
                raise
            wait = 2 ** attempt
            tqdm.write(f"Connection error ({e}); retry {attempt}/{MAX_RETRIES - 1} in {wait}s")
            time.sleep(wait)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", required=True, type=Path, help="prompt JSONL from build_prompts")
    parser.add_argument("--model", required=True, help="Ollama tag, e.g. qwen3:8b")
    parser.add_argument("--limit", type=int, help="only run the first N not-yet-done prompts")
    parser.add_argument("--out", type=Path, help="output JSONL (default: derived from prompts and model)")
    args = parser.parse_args()

    cfg = load_config()
    out_path = args.out or default_out_path(args.prompts, args.model)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    digest, supports_thinking = model_info(args.model)
    think = bool(cfg["think"]) if supports_thinking else None
    server_version = ollama_version()

    prompts = [json.loads(l) for l in args.prompts.read_text(encoding="utf-8").splitlines() if l.strip()]
    done = load_done(out_path)
    changed = [p["run_id"] for p in prompts if p["run_id"] in done and done[p["run_id"]] != p["prompt"]]
    if changed:
        raise SystemExit(f"{out_path.name} has {len(changed)} runs whose saved prompt differs from "
                         f"{args.prompts.name} (e.g. {changed[0]}). The prompts were rebuilt; "
                         "move or delete the old output file before running again.")
    todo = [p for p in prompts if p["run_id"] not in done]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{args.model} ({digest[:12]}), think={think}, temperature={cfg['temperature']}")
    print(f"{len(prompts)} prompts, {len(done)} already done, running {len(todo)} -> {out_path.relative_to(ROOT)}")

    with open(out_path, "a", encoding="utf-8") as f:
        for rec in tqdm(todo, unit="run"):
            options = {"temperature": cfg["temperature"], "seed": rec["seed"]}
            resp = chat_with_retry(args.model, rec["prompt"], options, think)
            out = {
                **rec,
                "model": args.model,
                "ollama_digest": digest,
                "ollama_version": server_version,
                "temperature": cfg["temperature"],
                "think": think,
                "raw_output": resp.message.content,
                "thinking_output": getattr(resp.message, "thinking", None),
                "prompt_tokens": resp.prompt_eval_count,
                "output_tokens": resp.eval_count,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
