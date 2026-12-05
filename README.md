# AID401 · Trust-gated industrial inspector (VisA / MMAD)

A VLM decides whether a part is defective and where. It calls a PatchCore heatmap as a tool but only
accepts a heatmap region when a zoomed check against a normal reference confirms it.

> README owner: C (merges). Each owner adds one paragraph for their files in week 6.

## Where things live
| What | Where |
|---|---|
| Code | GitHub (this repo), branch + PR |
| Data (MMAD, VisA) | Drive `AID401/data/` — read-only |
| PatchCore weights, heatmap cache | Drive `AID401/weights/`, `outputs/heatmaps/` |

## Owners
| Owner | Files |
|---|---|
| A · Data + Evaluation | `configs/config.yaml`, `src/data.py`, `src/metrics.py`, `scripts/run_eval.py`, notebooks `*_A`, `results/results_all.csv` |
| B · CV tools + Demo | `src/tools/*`, `demo/app.py`, notebooks `*_B`, `report/main.tex` |
| C · VLM + Agent | `src/vlm.py`, `src/prompts.py`, `src/agent.py`, notebooks `*_C`, `README.md` |

Only the owner edits a file. To try a change in someone else's file, copy it into your own notebook.
`src/common.py` changes need agreement from all three.

## Shared contract
```
Item:       {id, cls, image, question, options, answer, subtask, ref_path, mask_path}
Box:        pixel [x1, y1, x2, y2], original image coordinates
VLM:        ask(images: list[PIL], prompt: str) -> str
Prediction: {id, method, pred, correct, n_vlm_calls, chosen_box, seed}
CSV:        method | subtask | n | acc | f1 | auroc | mask_hit | avg_vlm_calls | seed
Seed:       42 (ablations 42, 43, 44)
```

## Run
```bash
python scripts/run_eval.py --method single_pass --split test
python scripts/run_eval.py --method agent --split val --limit 50
FAKE=1 python scripts/run_eval.py --method agent --limit 5   # no GPU, no data
```

## Rules
- PatchCore is fitted only on VisA train/normal images.
- temperature=0, prompts in `src/prompts.py`, heatmaps cached.
- Main baseline uses an open model (Qwen); MMAD questions were generated with GPT-4V.
- Licence: VisA CC BY 4.0. MVTec (if added) non-commercial.
- Every evening, 3 lines in the group: today / tomorrow / where I'm stuck.
