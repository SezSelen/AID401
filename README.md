# AID401 · Trust-gated industrial inspector (VisA / MMAD)

A VLM (Qwen3-VL-4B) answers MMAD multiple-choice questions about industrial parts from VisA:
*is the part defective, and where?* It can call a PatchCore anomaly heatmap as a tool, but it never
trusts the heatmap blindly: each suspicious region is zoomed, compared with the same region of a
defect-free reference part, and used only if this re-check confirms a defect.

```
Perceive  heatmap H, score s ──(s < τ_h)──► stop: nothing to check
Act       next top-k region r → zoom(image, r) + zoom(reference, r)
Check     gate: peak(r) ≥ τ_g  OR  VLM says YES (real defect, not in the reference)
Stop      2 consecutive accepted regions  |  budget of 3 regions  |  S1 above
Answer    one VLM call on the full image + note "defect verified in <area>" / "none verified"
```

Scope: 3 VisA categories (pcb1, capsules, cashew), 300 test questions + 50 validation questions
(image-disjoint), subtasks *Anomaly Detection* and *Defect Localization*.

**Main result (test, 300 questions, Qwen3-VL-4B, T4 fp16, seed 42):**

| Method | All | Anomaly detection | Localization | VLM calls / question |
|---|---|---|---|---|
| Blind (no image) | 0.353 | 0.393 | 0.313 | 1.00 |
| Single-pass VLM | 0.617 | 0.567 | 0.667 | 1.00 |
| **Trust-gated agent** (τ_h 0.6, τ_g 0.7, B = 3) | **0.767** | **0.753** | **0.780** | **1.34** |
| Oracle tool (ground-truth mask), upper bound | 0.953 | 1.000 | 0.907 | 1.00 |

Ablations (heatmap never / always, budget 1, no reference) are in `results/results_all.csv` and the
Evaluation section of the report.

> README owner: C (merges). Each owner keeps one paragraph for their files below.

## Where things live
| What | Where |
|---|---|
| Code | GitHub (this repo), branch + PR |
| Data (MMAD, VisA) | Drive `AID401/data/` (read-only) |
| PatchCore memory banks | Drive `AID401/weights/visa/<cls>.pt` |
| Heatmap cache | Drive `AID401/heatmaps/<cls>/` |
| VLM response cache | Drive `AID401/vlm_cache/` (override with `$VLM_CACHE_DIR`) |
| Subsets | `outputs/subset_{val,test}.json` (rebuilt deterministically, seed 42) |
| Predictions | `outputs/predictions/<method>.jsonl` (C's notebooks: Drive `AID401/outputs_C/`) |
| Agent traces | `outputs/traces/<run_tag>/<item id>.json`, e.g. `gated_b3/` |
| Results | `results/results_{A,B,C}.csv` → `results/results_all.csv`, figures in `results/figures/` |
| Report | `report/main.tex`, sections in `report/sections/` |

## Owners
| Owner | Files |
|---|---|
| A · Data + Evaluation | `configs/config.yaml`, `src/data.py`, `src/metrics.py`, `scripts/run_eval.py`, notebooks `*_A`, `results/results_A.csv`, `results/results_all.csv`, `data.tex`, `evaluation.tex` |
| B · CV tools + Demo | `src/tools/*`, `demo/app.py`, notebooks `*_B`, `results/results_B.csv`, `tools.tex`, `demo.tex`, `report/main.tex` |
| C · VLM + Agent | `src/vlm.py`, `src/prompts.py`, `src/agent.py`, notebooks `*_C`, `results/results_C.csv`, `intro.tex`, `method.tex`, `README.md` |

Only the owner edits a file. To try a change in someone else's file, copy it into your own notebook.
`src/common.py` changes need agreement from all three.

## Shared contract
```
Item:       {id, cls, image, question, options, answer, subtask, ref_path, mask_path}
Box:        pixel [x1, y1, x2, y2], original image coordinates
VLM:        ask(images: list[PIL], prompt: str) -> str
Prediction: {id, method, pred, correct, n_vlm_calls, chosen_box, seed}
CSV:        method | subtask | n | acc | f1 | auroc | mask_hit | avg_vlm_calls | seed
Seed:       42 (ablations 42, 43, 44); greedy decoding = temperature 0
```

## Run (Colab, GPU; every notebook starts with the same setup cell)
| Step | Notebook / command | Owner |
|---|---|---|
| 0 | `00_setup_ALL` – Drive, repo, requirements, FAKE smoke test | all |
| 1 | `01_data_check_A` – build val/test subsets, overlap check | A |
| 2 | `02_patchcore_B` – fit PatchCore on train/good, cache heatmaps | B |
| 3 | `03_vlm_smoke_C` – Qwen loads, 20 answers, cache works | C |
| 4 | `04_baselines_A` – single-pass, blind, heatmap always | A |
| 5 | `05_agent_dev_C` – agent on val (20 → 50), then the full test run (resumable) | C |
| 6 | `06_gate_calibration_B` – heatmap + gate thresholds on val → `config.yaml` | B |
| 7 | `07_ablations_A` – never / always / gated, budget 1 vs 3, reference on/off | A |
| 8 | `08_oracle_C` – ground-truth mask as the tool (upper bound, optional) | C |
| 9 | `09_error_analysis_{A,B,C}` – numbers / heatmap failures / trace gallery | all |
| – | `python demo/app.py` – Gradio demo | B |

```bash
python scripts/run_eval.py --method single_pass --split test
python scripts/run_eval.py --method agent --split val --limit 50
FAKE=1 python scripts/run_eval.py --method agent --limit 5   # no GPU, no data
```

Agent from Python:
```python
from src import agent
r = agent.run(item, heatmap="gated", budget=3, use_ref=True)   # heatmap: gated | always | never
r["pred"], r["n_vlm_calls"], r["chosen_box"], r["steps"]
```

## Components
**Data + evaluation (A).** `src/data.py` loads MMAD (VisA part) into the shared Item format and
builds a stratified, image-disjoint split of 300 test and 50 validation questions (3 categories ×
2 subtasks, seed 42), so validation (used only for threshold calibration) never shares an image with
test; leakage between PatchCore's training images and the evaluation images is checked by content
hash. `src/metrics.py` scores every method with the same code: MCQ accuracy, image-level F1/AUROC for
anomaly discrimination, mask hit-rate for boxes, bootstrap confidence intervals. `scripts/run_eval.py`
is the single resumable entry point for all baselines and ablations (`--method`, `--heatmap`,
`--budget`, `--no-ref`), and `scripts/merge_results.py` merges `results_{A,B,C}.csv` into
`results/results_all.csv` and the report tables; ablations are compared with paired McNemar tests.
_(Draft by C from `contribution_A.md`; A to check.)_

**CV tools + demo (B).** `src/tools/anomaly.py` is a compact PatchCore (WideResNet-50 layers 2+3,
greedy coreset of 10k patches, nearest-neighbour distance) fitted per category on `train/good` only;
heatmaps are normalised with held-out normal images so 0.5 marks the edge of normal variation, and
all test heatmaps are cached on Drive (`AID401/heatmaps/`, memory banks in `AID401/weights/visa/`),
so `get_heatmap(image_path, cls)` never runs PatchCore during evaluation. `src/tools/regions.py`
turns a heatmap into the top-k boxes (connected components above `heatmap_threshold`, ranked by
peak) and provides `crop_zoom` and `overlay`; `src/tools/reference.py` returns the MMAD
similar-normal template and crops the same box from it. Both thresholds were calibrated on the
50-question validation split in `notebooks/06_gate_calibration_B.ipynb`: `heatmap_threshold = 0.6`
(best localisation F1, a box counts as a hit only if it covers at most 15% of the image) and
`gate_threshold = 0.7` (accuracy tied at 0.80 for 0.7–1.01, fewest VLM calls).
`notebooks/02_patchcore_B.ipynb` fits the tool and reports its stand-alone quality,
`notebooks/09_error_analysis_B.ipynb` shows when the heatmap is wrong (mostly missed small capsule
defects). The Gradio demo (`python demo/app.py`, prints a public link; GPU needed only for the
agent button) shows the question, the heatmap with candidate regions, the zoomed part next to the
normal reference, and every agent step with its gate decision.

**VLM + agent (C).** `src/vlm.py` wraps Qwen3-VL-4B-Instruct behind `ask(images, prompt) -> str`
with greedy decoding (temperature 0), seed 42, images capped at 768×768 px and a disk cache keyed
by model, prompt and image pixels, so reruns and shared ablation calls are free; `parse_letter`
extracts the option letter case-sensitively and `parse_yes_no` reads the gate answer.
`src/prompts.py` holds every prompt: `baseline(item)` (single-pass), `zoom_check(item, has_ref)`
(YES/NO gate on full image + zoomed crop + reference crop) and `final_answer(item, box, size)`
(baseline plus a tool note that describes the verified region in words and image percentages).
`src/agent.py` implements the loop above, the gate (`peak ≥ gate_threshold` or VLM YES; an unclear
answer counts as NO) and the three stopping rules, plus the ablation modes `always` (no gate) and
`never` (zoom-check the 4 image quadrants instead of heatmap regions); every question writes one
trace file with each step's action, box, peak, VLM answer and gate decision. `FAKE=1` runs the
whole agent without a GPU.

## Rules
- PatchCore is fitted only on VisA train/normal images; thresholds are chosen on the validation split only.
- Greedy decoding (temperature 0), prompts in `src/prompts.py`, heatmaps and VLM answers cached on Drive.
- Predictions are written after every question, so an interrupted Colab run resumes where it stopped.
- Main baseline uses an open model (Qwen); MMAD questions were generated with GPT-4V.
- Licence: VisA CC BY 4.0. MVTec (if added) non-commercial.
