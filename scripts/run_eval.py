"""Run one evaluation method on the val/test subset and record the results.

Owner: A (Data + Evaluation).

Examples:
    python scripts/run_eval.py --method single_pass --split test
    python scripts/run_eval.py --method agent --heatmap gated --budget 3 --split val --limit 50
    FAKE=1 python scripts/run_eval.py --method agent --limit 5      # no GPU, no data

Writes:
    outputs/predictions/<run_name>.jsonl   one Prediction row per question (contract)
    results/results_A.csv                  one row per subtask + "all" (contract)

Interfaces used from other owners (as in the repo):
    C  src/vlm.py      ask(images, prompt) -> str, parse_letter(text, letters, options)
    C  src/prompts.py  baseline(item) -> single-pass MCQ prompt (one image)
    C  src/agent.py    run(item, cfg, use_ref, budget, heatmap) -> {pred, n_vlm_calls, chosen_box, steps}
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root

from src.data import get_subset, is_fake, load_config, load_image   # noqa: E402
from src.metrics import append_results, summarize                  # noqa: E402

SINGLE_PASS_METHODS = ("blind", "single_pass")


# --------------------------------------------------------------------------- helpers

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def run_name(args) -> str:
    """Unique output name, so ablation runs never overwrite each other."""
    if args.method != "agent":
        return args.method
    name = f"agent_{args.heatmap}_b{args.budget}" + ("_noref" if args.no_ref else "")
    return name + (f"_s{args.seed}" if args.seed != 42 else "")


def to_letter(raw, options: dict) -> str | None:
    """Safety check on top of C's parser: return a valid option letter or None."""
    if raw is None:
        return None
    text = str(raw).strip()
    if text[:1].upper() in options and (len(text) == 1 or not text[1].isalpha()):
        return text[0].upper()
    # Standalone capital letters that are valid options; the last one is usually the answer.
    found = [c for c in re.findall(r"\b([A-Z])\b", text) if c in options]
    return found[-1] if found else None


# --------------------------------------------------------------------------- predictors

def make_fake_predictor(args, cfg):
    """No GPU, no data: seeded random answers, a box near the centre for box methods."""
    rng = random.Random(args.seed)

    def predict(item):
        letters = sorted(item["options"])
        right = rng.random() < 0.6
        pred = item["answer"] if right else rng.choice(letters)
        box = [32, 32, 80, 80] if args.method == "agent" and args.heatmap != "never" else None
        calls = 1 if args.method in SINGLE_PASS_METHODS else rng.randint(1, args.budget)
        return {"pred": pred, "n_vlm_calls": calls, "chosen_box": box}
    return predict


def make_predictor(args, cfg):
    if is_fake():
        return make_fake_predictor(args, cfg)

    from src.vlm import parse_letter

    def letter(raw, item):
        opts = item["options"]
        return parse_letter(raw, tuple(opts), opts) if raw is not None else None

    if args.method == "agent":
        from src.agent import run as run_agent

        def predict(item):
            out = run_agent(item, cfg, use_ref=not args.no_ref, budget=args.budget,
                            heatmap=args.heatmap)
            return {"pred": out["pred"], "n_vlm_calls": out["n_vlm_calls"],
                    "chosen_box": out.get("chosen_box"), "score": out.get("score")}
        return predict

    from src.prompts import baseline
    from src.vlm import ask

    def predict(item):
        # blind: question text only. single_pass: the test image only (C's prompt is one-image).
        images = [] if args.method == "blind" else [load_image(item["image"])]
        raw = ask(images, baseline(item))
        return {"pred": letter(raw, item), "n_vlm_calls": 1, "chosen_box": None}
    return predict


# --------------------------------------------------------------------------- main loop

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--method", required=True)
    p.add_argument("--split", default="test", choices=["test", "val"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=None, help="default: config seed (42)")
    p.add_argument("--heatmap", default="gated", choices=["never", "always", "gated"])
    p.add_argument("--budget", type=int, default=None, help="agent max steps (default: config)")
    p.add_argument("--no-ref", action="store_true", help="agent without the normal reference")
    p.add_argument("--config", default="configs/config.yaml")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.method not in cfg["eval"]["methods"]:
        p.error(f"--method must be one of {cfg['eval']['methods']}")
    args.seed = cfg["seed"] if args.seed is None else args.seed
    args.budget = cfg["agent"]["budget"] if args.budget is None else args.budget
    set_seed(args.seed)

    items = get_subset(cfg, args.split)[: args.limit]
    by_id = {it["id"]: it for it in items}
    name = run_name(args) + ("" if args.split == "test" else f"_{args.split}")
    # FAKE runs go to outputs/fake/ so they never mix with real predictions or results.
    out_root = Path(cfg["paths"]["outputs"]) / ("fake" if is_fake() else "")
    res_root = out_root if is_fake() else Path(cfg["paths"]["results"])
    pred_path = out_root / "predictions" / f"{name}.jsonl"
    pred_path.parent.mkdir(parents=True, exist_ok=True)

    done = {r["id"] for r in read_jsonl(pred_path)}
    todo = [it for it in items if it["id"] not in done]
    print(f"[run_eval] {name}: {len(items)} items, {len(done)} already done, {len(todo)} to run")

    predict = make_predictor(args, cfg)
    save_every = cfg["eval"]["save_every"]
    buffer = []

    def flush():
        with open(pred_path, "a") as f:
            for row in buffer:
                f.write(json.dumps(row) + "\n")
        buffer.clear()

    for i, item in enumerate(todo, 1):
        out = predict(item)
        pred = to_letter(out["pred"], item["options"])
        row = {"id": item["id"], "method": name, "pred": pred,
               "correct": pred == item["answer"], "n_vlm_calls": int(out["n_vlm_calls"]),
               "chosen_box": out.get("chosen_box"), "seed": args.seed}
        if out.get("score") is not None:
            row["score"] = float(out["score"])
        buffer.append(row)
        if i % save_every == 0:
            flush()
            print(f"[run_eval] {i}/{len(todo)} saved")
    flush()

    rows = [r for r in read_jsonl(pred_path) if r["id"] in by_id]
    summary = summarize(rows, by_id, name, args.seed, cfg["eval"]["mask_hit_rule"])
    if args.split == "test":
        append_results(summary, res_root / "results_A.csv")
    for r in summary:
        print(f"  {r['subtask']:22s} n={r['n']:4d} acc={r['acc']:.3f} "
              f"f1={r['f1']:.3f} auroc={r['auroc']:.3f} mask_hit={r['mask_hit']:.3f} "
              f"calls={r['avg_vlm_calls']:.2f}")


if __name__ == "__main__":
    main()
