"""Owner: A · Week 2
  python scripts/run_eval.py --method single_pass --split test
  python scripts/run_eval.py --method agent --split val --limit 50
  FAKE=1 python scripts/run_eval.py --method agent        # no GPU / no data
Writes outputs/predictions/{method}.jsonl and appends to results/results_A.csv.
Prediction contract: {id, method, pred, correct, n_vlm_calls, chosen_box, seed}
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image

from src import prompts
from src.common import ROOT, load_config, set_seed
from src.data import get_split
from src.metrics import mask_hit, mcq_acc
from src.vlm import ask, parse_letter

CSV_COLS = ["method", "subtask", "n", "acc", "f1", "auroc", "mask_hit", "avg_vlm_calls", "seed"]


def m_single_pass(item, cfg):
    img = Image.open(item["image"]).convert("RGB")
    return {"pred": parse_letter(ask([img], prompts.baseline(item)), tuple(item["options"])),
            "n_vlm_calls": 1, "chosen_box": None}


def m_blind(item, cfg):  # text only, no image: measures language prior
    return {"pred": parse_letter(ask([], prompts.baseline(item)), tuple(item["options"])),
            "n_vlm_calls": 1, "chosen_box": None}


def m_heatmap_always(item, cfg):
    # TODO (A, week 2): overlay B's heatmap on the image and ask once (MMAD-style tool use)
    raise NotImplementedError


def m_agent(item, cfg):
    from src.agent import run
    return run(item, cfg)


METHODS = {"single_pass": m_single_pass, "blind": m_blind,
           "heatmap_always": m_heatmap_always, "agent": m_agent}
# "heatmap_never" == single_pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=list(METHODS), required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()

    cfg = load_config()
    seed = a.seed or cfg["seed"]
    set_seed(seed)
    items = get_split(a.split, cfg)[: a.limit]

    out = os.path.join(ROOT, "outputs", "predictions", f"{a.method}.jsonl")
    preds = []
    with open(out, "w") as f:
        for it in items:
            r = METHODS[a.method](it, cfg)
            p = {"id": it["id"], "method": a.method, "pred": r["pred"], "correct": r["pred"] == it["answer"],
                 "n_vlm_calls": r["n_vlm_calls"], "chosen_box": r["chosen_box"], "seed": seed,
                 "subtask": it["subtask"], "mask_hit": mask_hit(r["chosen_box"], it["mask_path"])}
            preds.append(p)
            f.write(json.dumps(p) + "\n")

    rows = []
    for st in sorted({p["subtask"] for p in preds}) + ["ALL"]:
        ps = preds if st == "ALL" else [p for p in preds if p["subtask"] == st]
        hits = [p["mask_hit"] for p in ps if p["mask_hit"] is not None]
        rows.append({"method": a.method, "subtask": st, "n": len(ps), "acc": round(mcq_acc(ps), 4),
                     "f1": "", "auroc": "",
                     "mask_hit": round(sum(hits) / len(hits), 4) if hits else "",
                     "avg_vlm_calls": round(sum(p["n_vlm_calls"] for p in ps) / len(ps), 2), "seed": seed})

    res = os.path.join(ROOT, "results", "results_A.csv")
    new = not os.path.exists(res)
    with open(res, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        if new:
            w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
