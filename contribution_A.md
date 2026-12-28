# Contribution statement: A (Data + Evaluation)

## Files I own
| File | What it does |
|---|---|
| `configs/config.yaml` | Shared configuration: paths, seed, subset size, VLM name, agent/tool thresholds, evaluation settings. Merged with the team's first version. |
| `src/data.py` | Loads MMAD (VisA) into the shared Item format; builds the stratified, image-disjoint 300-question test / 50-question validation split (seed 42); image/mask loading; `FAKE=1` synthetic items. |
| `src/metrics.py` | MCQ accuracy, image-level F1/AUROC, mask hit-rate, bootstrap confidence intervals, results CSV writer. |
| `scripts/run_eval.py` | One entry point for every baseline and ablation run; resumable, saves every 50 questions, writes `outputs/predictions/*.jsonl` and `results/results_A.csv`. |
| `scripts/merge_results.py` | Merges `results_{A,B,C}.csv` into `results/results_all.csv` and generates the report tables. |
| `notebooks/01_data_check_A.ipynb` | Data distribution, subset construction, leakage checks (val/test disjoint, PatchCore train vs. evaluation images by MD5), defect-size bins. |
| `notebooks/04_baselines_A.ipynb` | Blind and single-pass baselines, chance levels, letter-bias diagnostics, baseline figure. |
| `notebooks/07_ablations_A.ipynb` | Agent ablations (heatmap never/always/gated, budget 1 vs. 3, reference on/off), McNemar tests, ablation and cost figures. |
| `notebooks/09_error_analysis_A.ipynb` | Quantitative error analysis by category, defect size and error type; fixed/broken case list for C's qualitative gallery. |
| `results/results_A.csv`, `results/results_all.csv` | My results and the merged team results. |
| `report/sections/data.tex`, `report/sections/evaluation.tex` | Data and Evaluation sections of the report. |

## What I did
- Designed the evaluation subset: 3 VisA categories, 2 subtasks, stratified quotas, image-level split to prevent leakage between validation (threshold calibration) and test.
- Checked for leakage between the anomaly tool's training images and our evaluation images by content hash, not only by file name.
- Implemented the metrics so every method is scored by the same code; chose a paired test (McNemar) and bootstrap intervals because all runs share the same 300 questions.
- Integrated B's tools and C's agent into a single resumable evaluation script and ran all baselines and ablations.
- Found and fixed a configuration issue: with `gate_threshold` equal to `heatmap_threshold`, the gated agent accepted every region unchecked and was identical to the "always" ablation; the gate threshold was raised above the heatmap threshold (B then calibrated it to 0.70 on the validation split), so uncertain regions are checked by the VLM.
- Wrote the Data and Evaluation sections and generated all result tables.

## Decisions worth noting
- Single-pass baseline is zero-shot (test image only), matching C's baseline prompt; the reference's effect is measured by a separate ablation.
- The separate "heatmap always" single-pass baseline was dropped in favour of the agent's `heatmap=always` mode, to avoid spending GPU time twice on the same question.
- AUROC is computed from hard predictions (the VLM returns letters), which equals balanced accuracy; this is stated in the report.
