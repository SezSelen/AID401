"""Owner: C · Trust-gated agent: Perceive -> Act -> Check (gate) -> Stop.

    run(item, cfg=None, use_ref=True, budget=None, heatmap="gated")
        -> {pred, n_vlm_calls, chosen_box, steps}

Loop (heatmap="gated", the main system):
  Perceive  PatchCore heatmap of the image (B's tool, cached on disk).
  Stop #1   max heatmap score < heatmap_threshold -> part is "normal", no region is checked.
  Act       top-k heatmap regions; per region: zoom crop + same crop of a normal reference.
  Check     gate: region peak >= gate_threshold -> trusted without asking the VLM (B's rule);
            otherwise accepted only if the VLM answers YES to the zoomed re-check.
  Stop #2   `agree_needed` (=2) consecutive accepted regions.
  Stop #3   step budget (max 3 checked regions).
  Answer    one final MCQ call; the prompt says whether/where a region was verified.
The first accepted region is `chosen_box` (pixel [x1, y1, x2, y2], original image coordinates).

Ablation modes:
  heatmap="always"  top heatmap region accepted without any check (no gate).
  heatmap="never"   no heatmap: the 4 image quadrants are zoom-checked (budget raised to 4).
  use_ref=False     re-check without the normal reference crop.

Every item writes one trace file: outputs/traces/<run_tag>/<item id>.json (overwritten on rerun).
"""
import json
import os
import warnings

import numpy as np
from PIL import Image

from src import prompts
from src.common import ROOT, load_config
from src.tools.anomaly import get_heatmap
from src.tools.reference import get_normal_ref, ref_crop
from src.tools.regions import crop_zoom, top_k_regions
from src.vlm import ask, parse_letter, parse_yes_no

HEATMAP_MODES = ("gated", "always", "never")
_warned = False


def run_tag(heatmap="gated", budget=3, use_ref=True):
    """Name of a configuration, e.g. 'gated_b3' or 'gated_b3_noref' (used for trace folders)."""
    return f"{heatmap}_b{budget}" + ("" if use_ref else "_noref")


def quadrants(size):
    w, h = size
    return [[0, 0, w // 2, h // 2], [w // 2, 0, w, h // 2],
            [0, h // 2, w // 2, h], [w // 2, h // 2, w, h]]


def _peak(hm, box):
    x1, y1, x2, y2 = box
    return float(hm[y1:y2, x1:x2].max())


def _safe_name(item_id):
    return "".join(c if c.isalnum() or c in "-_." else "__" for c in str(item_id))


def _write_trace(rec, tag, trace_root=None):
    d = os.path.join(trace_root or os.path.join(ROOT, "outputs", "traces"), tag)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, _safe_name(rec["id"]) + ".json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(tmp, path)


def run(item, cfg=None, use_ref=True, budget=None, heatmap="gated", trace_root=None):
    global _warned
    assert heatmap in HEATMAP_MODES, f"heatmap must be one of {HEATMAP_MODES}"
    cfg = cfg or load_config()
    tcfg, acfg = cfg["tools"], cfg["agent"]
    budget = int(budget or acfg["budget"])
    agree_needed = int(acfg.get("agree_needed", 2))
    hm_thr, gate_thr = float(tcfg["heatmap_threshold"]), float(tcfg.get("gate_threshold", 1.01))
    zoom = float(tcfg.get("zoom_scale", 2.0))
    if heatmap == "gated" and gate_thr <= hm_thr and not _warned:
        warnings.warn(f"gate_threshold ({gate_thr}) <= heatmap_threshold ({hm_thr}): every region is "
                      "trusted without a VLM check, so 'gated' == 'always'. Use 1.01 to always ask.")
        _warned = True

    tag = run_tag(heatmap, budget, use_ref)               # before 'never' raises the budget
    img = Image.open(item["image"]).convert("RGB")
    ref = get_normal_ref(item["cls"], item) if use_ref else None
    has_ref = ref is not None
    steps, calls, chosen, streak, stop_reason = [], 0, None, 0, "budget"

    # ---- Perceive + Act: candidate regions
    score = None
    if heatmap == "never":
        candidates = [(b, None) for b in quadrants(img.size)]
        budget = max(budget, len(candidates))
        steps.append({"step": 0, "action": "quadrants", "boxes": [b for b, _ in candidates]})
    else:
        hm, score = get_heatmap(item["image"], item["cls"])
        boxes = top_k_regions(hm, int(tcfg["top_k_regions"]), hm_thr)
        candidates = [(b, _peak(hm, b)) for b in boxes]
        steps.append({"step": 0, "action": "heatmap", "score": round(float(score), 4),
                      "boxes": boxes, "peaks": [round(p, 4) for _, p in candidates]})
        if score < hm_thr or not candidates:          # Stop #1: tool sees nothing -> normal
            candidates, stop_reason = [], "heatmap_below_threshold"

    # ---- Check (gate) per region
    for i, (box, peak) in enumerate(candidates[:budget], start=1):
        st = {"step": i, "box": box, "peak": None if peak is None else round(peak, 4)}
        if heatmap == "always":
            st.update(action="accept_without_check", vlm_answer=None, gate="accept")
        elif heatmap == "gated" and peak is not None and peak >= gate_thr:
            st.update(action="trust_tool", vlm_answer=None, gate="accept")
        else:
            imgs = [img, crop_zoom(img, box, zoom)]
            if has_ref:
                imgs.append(ref_crop(ref, box, img.size, zoom))
            ans = ask(imgs, prompts.zoom_check(item, has_ref=has_ref))
            calls += 1
            ok = parse_yes_no(ans) is True                # unclear answer counts as NO
            st.update(action="zoom_check" + ("" if has_ref else "_noref"), vlm_answer=ans,
                      gate="accept" if ok else "reject")
        steps.append(st)

        if st["gate"] == "accept":
            chosen = chosen or box
            streak += 1
        else:
            streak = 0
        if heatmap == "always":                           # no gate: trust the top region, stop
            stop_reason = "no_gate"
            break
        if streak >= agree_needed:                        # Stop #2: consecutive confirmations
            stop_reason = "consecutive_agree"
            break

    # ---- Answer
    final = ask([img], prompts.final_answer(item, chosen, img.size))
    calls += 1
    pred = parse_letter(final, tuple(item["options"]), item["options"])
    steps.append({"step": len(steps), "action": "final_answer", "vlm_answer": final, "pred": pred})

    _write_trace({
        "id": item["id"], "cls": item["cls"], "subtask": item.get("subtask"),
        "answer": item.get("answer"), "pred": pred, "correct": pred == item.get("answer"),
        "heatmap_mode": heatmap, "budget": budget, "use_ref": use_ref, "has_ref": has_ref,
        "heatmap_score": None if score is None else round(float(score), 4),
        "thresholds": {"heatmap": hm_thr, "gate": gate_thr},
        "stop_reason": stop_reason, "chosen_box": chosen, "n_vlm_calls": calls, "steps": steps,
    }, tag, trace_root)
    return {"pred": pred, "n_vlm_calls": calls, "chosen_box": chosen, "steps": steps}
