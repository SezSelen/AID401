# Contribution · B (Selen Sezgin) — CV tools, calibration, demo

## Files I own

| File | What it is |
|---|---|
| `src/tools/anomaly.py` | PatchCore heatmap tool: fit on `train/good` only, normalised heatmaps, disk cache, `precompute` |
| `src/tools/regions.py` | `top_k_regions` (connected components ranked by peak), `crop_zoom`, `overlay` |
| `src/tools/reference.py` | `get_normal_ref` (MMAD similar template) and `ref_crop` (same box on the reference) |
| `notebooks/02_patchcore_B.ipynb` | Fitting, heatmap cache, stand-alone tool quality (image/pixel AUROC, mask hit) |
| `notebooks/06_gate_calibration_B.ipynb` | Heatmap-threshold sweep (Part 1) and gate-threshold sweep (Part 2) on the validation split |
| `notebooks/09_error_analysis_B.ipynb` | When the heatmap is wrong: failure types, defect size, example gallery |
| `demo/app.py` | Gradio demo: question, heatmap + regions, zoomed part vs. normal reference, agent hook |
| `results/results_B.csv` | Tool quality in the shared CSV format |
| `report/sections/tools.tex`, `report/sections/demo.tex`, `report/main.tex`, `report/references.bib` | Report sections and LaTeX merge |

Shared setup I did: Drive folder and data download (MMAD VisA part, VisA), GitHub repository and
initial project skeleton.

## What I did

- **Data setup.** Created the shared Drive folder, downloaded MMAD and VisA, and restricted the
  extraction to the VisA part after finding that the full MMAD archive (26 GB) would not fit.
  Found that MMAD's VisA folder already contains `train/good`, so PatchCore is fitted on exactly
  the split MMAD's test images come from.
- **PatchCore tool.** Implemented a compact PatchCore (WideResNet-50 layers 2+3, greedy coreset,
  nearest-neighbour distance) instead of anomalib to avoid install/API problems in a two-day
  window. Fitted only on normal training images; normalised maps with held-out normal images so
  0.5 marks the edge of normal variation. Cached all test heatmaps on Drive so A and C reuse them.
- **Tool quality.** Image AUROC 0.967 (pcb1), 0.980 (cashew), 0.738 (capsules); top-region mask
  hit 0.96 / 0.91 / 0.47. Identified capsules as the category where the tool is unreliable.
- **Threshold calibration (validation only).** Selected the heatmap threshold by localisation F1
  and showed why two simpler criteria fail: image F1 picks the lowest threshold because most
  validation images are defective, and at low thresholds giant merged boxes inflate every hit
  metric, so a box must cover at most 15% of the image to count. Result: threshold 0.60
  (localisation F1 0.79, box precision 0.94, no box on normal validation images).
- **Error analysis.** At the calibrated threshold the tool rarely raises false alarms but misses
  small defects: 73% of defective capsules get no region; capsule defects below ~0.15% of the
  image are never found. Derived the design consequence for the agent: "no region" must not be
  read as "normal".
- **Demo.** Built the Gradio demo (tool part working; agent part wired to `src.agent.run`).
- **Report.** Wrote `tools.tex`; set up `main.tex` packages and the shared bibliography.

## Still to do

- Gate threshold (`06_gate_calibration_B` Part 2) once the agent runs end to end.
- Agent steps in the demo, `demo.tex`, final `results_B.csv` and figures in the repo, LaTeX merge.
