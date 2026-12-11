# Contribution · C (VLM + Agent)

## Files I own
- `src/vlm.py` – Qwen3-VL-4B wrapper `ask(images, prompt) -> str`, answer parsing, disk cache
- `src/prompts.py` – single-pass, zoomed re-check (gate) and final-answer prompts
- `src/agent.py` – Perceive → Act → Check → Stop loop, trust gate, stopping rule, traces
- `notebooks/03_vlm_smoke_C.ipynb` – VLM smoke test (20 questions, cache check)
- `notebooks/05_agent_dev_C.ipynb` – agent development on val, resumable full test run
- `notebooks/08_oracle_C.ipynb` – oracle upper bound: ground-truth mask as the tool
- `notebooks/09_error_analysis_C.ipynb` – gate outcome analysis and trace gallery
- `results/results_C.csv` – main gated run and the two oracle runs
- `results/figures/gallery_C.png` – trace gallery used in the report
- `report/sections/intro.tex`, `report/sections/method.tex` (+ my entries in `report/references.bib`)
- `README.md` (merge), `contribution_C.md`

## What I did
- **VLM wrapper.** Deterministic Qwen3-VL-4B inference (greedy decoding = temperature 0, seed 42,
  fp16 on T4 / bf16 where supported), images capped at 768×768 px for speed, and a disk cache keyed
  by model, prompt and image pixels, stored on Drive so a Colab disconnect loses nothing and
  ablations reuse shared calls. A `FAKE=1` mode lets the whole pipeline run without a GPU.
- **Answer parsing.** Case-sensitive option-letter parser (the article "a" is never read as option A),
  fallback from option text ("Yes, ...") to its letter, and a YES/NO parser for the gate; tested on
  hand-written edge cases.
- **Prompts.** Single-pass baseline prompt; a YES/NO re-check prompt that compares the zoomed region
  with the same region of a normal reference and names typical false alarms (normal structure,
  alignment, reflections); a final-answer prompt that reports the verified region in words and
  image percentages, because the VLM sees a downscaled image.
- **Agent.** The trust-gated loop: heatmap → top-k regions → zoom + reference → gate
  (tool peak ≥ τ_g or VLM YES) → stop after two consecutive confirmations, a budget of three regions,
  or when the heatmap score is below τ_h. Ablation modes (heatmap never / always / gated, budget,
  reference on/off) behind one function signature, and one trace file per question.
- **Experiments.** Agent development notebook (FAKE check, val runs with stop-reason and gate
  statistics, resumable test run writing `results_C.csv`); trace-based error analysis that classifies
  every checked region as true/false accept/reject against the ground-truth mask and draws a gallery.
- **Report and integration.** Introduction and Method sections (loop diagram, gate formula,
  pseudo-code, baselines and ablations); README merge; reviewed the interfaces between my code and
  A's / B's files and reported the mismatches to the owners.
- **Main run and results.** Ran the gated agent on the 300 test questions (accuracy 0.767 vs. 0.617
  for single-pass, 1.34 VLM calls per question; anomaly discrimination F1 0.75 / AUROC 0.79 vs.
  0.44 / 0.64), with every question resumable and traced.
- **Oracle upper bound.** Replaced the heatmap by the ground-truth mask inside the notebook only
  (agent code unchanged): 0.953 with the calibrated gate, 0.927 when the VLM must confirm every true
  region, which measures the gate's false-reject rate (8% of real defect regions).
- **Gate analysis.** Labelled all 180 gate decisions with the ground truth (precision of accepted
  regions 0.87, 4 of 25 false alarms removed, 9 true regions rejected, 87 defective questions with
  no region at all) and wrote the qualitative error types from the gallery into the Method section.
- **Debugging on real hardware.** Found that the T4 reports bf16 support through slow emulation
  (26 s per VLM call) and switched to fp16 on pre-Ampere GPUs (1.5 s per call); made the response
  cache robust to Google Drive's delayed file visibility (in-memory copy) and added the dtype to the
  cache key so answers from different precisions never mix.

