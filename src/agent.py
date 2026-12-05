"""Owner: C · Weeks 3-4. Perceive → Act → Check → Stop, with trust gate and stopping rule.
Writes one trace per item to outputs/traces/.
"""
import json
import os

from PIL import Image

from src import prompts
from src.common import ROOT, load_config
from src.tools.anomaly import get_heatmap
from src.tools.reference import get_normal_ref, ref_crop
from src.tools.regions import crop_zoom, top_k_regions
from src.vlm import ask, parse_letter


def run(item, cfg=None, use_ref=True, budget=None):
    cfg = cfg or load_config()
    budget = budget or cfg["agent"]["budget"]
    img = Image.open(item["image"]).convert("RGB")
    ref = get_normal_ref(item["cls"], item) if use_ref else None
    trace, calls, chosen, verdicts = [], 0, None, []

    # Perceive: heatmap tool proposes regions
    hm, score = get_heatmap(item["image"], item["cls"])
    regions = top_k_regions(hm, cfg["tools"]["top_k_regions"], cfg["tools"]["heatmap_threshold"])

    for step, box in enumerate(regions[:budget]):
        # Act: zoom into region (+ same region of normal reference)
        imgs = [crop_zoom(img, box, cfg["tools"]["zoom_scale"])]
        rc = ref_crop(ref, box, img.size, cfg["tools"]["zoom_scale"])
        if rc is not None:
            imgs.append(rc)
        # Check: VLM verifies (trust gate)
        ans = ask(imgs, prompts.zoom_check(item)); calls += 1
        ok = "yes" in ans.lower()
        verdicts.append(ok)
        trace.append({"step": step, "box": box, "vlm": ans, "accepted": ok})
        if ok and chosen is None:
            chosen = box
        # Stop: two consecutive agreeing checks
        n = cfg["agent"]["agree_needed"]
        if len(verdicts) >= n and len(set(verdicts[-n:])) == 1:
            break

    # Final answer to the MCQ, with gate decision as context
    hint = f"A verified suspicious region is at {chosen}." if chosen else "No region was verified as defective."
    final = ask([img], prompts.baseline(item) + "\nTool note: " + hint); calls += 1
    pred = parse_letter(final, tuple(item["options"]))

    rec = {"id": item["id"], "heatmap_score": score, "steps": trace, "final": final}
    tdir = os.path.join(ROOT, "outputs", "traces")
    with open(os.path.join(tdir, "agent.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    return {"pred": pred, "n_vlm_calls": calls, "chosen_box": chosen}
