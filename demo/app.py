"""Owner: B · Gradio demo of the trust-gated inspector.

What it shows (tool part, works now):
  1. pick a test question (image + MMAD question)
  2. PatchCore heatmap over the image, candidate regions as numbered boxes
  3. per region: zoomed crop of the part next to the same crop of a normal reference
     (exactly what the agent's gate shows the VLM)
Agent part (filled in once C's src/agent.py is ready):
  4. step-by-step gate decisions, final answer, number of VLM calls

Run in Colab (GPU not needed for the tool part, heatmaps are cached on Drive):
    !python demo/app.py          # prints a public *.gradio.live link
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)                      # A's data.load_config uses a repo-relative path

import gradio as gr
from PIL import Image, ImageDraw

from src.data import get_subset, load_config
from src.tools.anomaly import get_heatmap
from src.tools.reference import get_normal_ref, ref_crop
from src.tools.regions import crop_zoom, overlay, top_k_regions

CFG = load_config()
TOOLS = CFG["tools"]
ITEMS = get_subset(CFG, "test")
LABELS = [f"{it['cls']} | {it['id'].split('/', 2)[-1].rsplit('#', 1)[0]} | {it['subtask']}"
          for it in ITEMS]
BY_LABEL = dict(zip(LABELS, ITEMS))
COLORS = ["#ffffff", "#ffd400", "#00e5ff"]


def _draw_boxes(img, boxes):
    img = img.copy()
    d = ImageDraw.Draw(img)
    w = max(2, img.width // 250)
    for i, b in enumerate(boxes):
        d.rectangle(b, outline=COLORS[i % len(COLORS)], width=w)
        d.text((b[0] + w + 2, b[1] + w), str(i + 1), fill=COLORS[i % len(COLORS)])
    return img


def _question_md(it):
    opts = "\n".join(f"- **{k}.** {v}" for k, v in it["options"].items())
    truth = "defective" if "/test/bad/" in it["image"] else "normal"
    return (f"**Category:** {it['cls']} · **Subtask:** {it['subtask']} · **Ground truth part:** {truth}\n\n"
            f"**Question:** {it['question']}\n\n{opts}\n\n**Correct answer:** {it['answer']}")


def inspect(label, threshold):
    it = BY_LABEL[label]
    img = Image.open(it["image"]).convert("RGB")
    hm, score = get_heatmap(it["image"], it["cls"])
    boxes = top_k_regions(hm, TOOLS["top_k_regions"], threshold)
    over = _draw_boxes(overlay(img, hm), boxes)

    ref = get_normal_ref(it["cls"], it)
    gallery = []
    for i, b in enumerate(boxes):
        gallery.append((crop_zoom(img, b, TOOLS["zoom_scale"]), f"Region {i + 1}: part (peak {hm[b[1]:b[3], b[0]:b[2]].max():.2f})"))
        rc = ref_crop(ref, b, img.size, TOOLS["zoom_scale"])
        if rc is not None:
            gallery.append((rc, f"Region {i + 1}: normal reference"))

    if boxes:
        tool = (f"Heatmap score **{score:.2f}** · {len(boxes)} region(s) above threshold {threshold:.2f}. "
                "The agent would now ask the VLM to re-check each zoomed region against the reference.")
    else:
        tool = (f"Heatmap score **{score:.2f}** · no region above threshold {threshold:.2f} "
                "→ the agent would answer *normal* without asking the VLM.")
    return img, over, gallery, _question_md(it), tool


def run_agent(label):
    """Placeholder until C's agent is ready: shows a clear message instead of crashing."""
    it = BY_LABEL[label]
    try:
        from src.agent import run
        r = run(it, CFG)
    except Exception as e:  # noqa: BLE001 - demo must not crash on stage
        return f"Agent not available yet ({type(e).__name__}: {e})."
    verdict = "✅ correct" if r["pred"] == it["answer"] else "❌ wrong"
    return (f"**Agent answer:** {r['pred']} ({verdict}) · VLM calls: {r['n_vlm_calls']} · "
            f"accepted box: {r['chosen_box']}")


with gr.Blocks(title="AID401 · Trust-gated industrial inspector") as demo:
    gr.Markdown("# Trust-gated industrial inspector\nPatchCore proposes regions, the VLM re-checks them before they are trusted.")
    with gr.Row():
        pick = gr.Dropdown(LABELS, value=LABELS[0], label="Test question", scale=3)
        thr = gr.Slider(0.3, 1.0, value=float(TOOLS["heatmap_threshold"]), step=0.05,
                        label="Heatmap threshold", scale=1)
    question = gr.Markdown()
    with gr.Row():
        orig = gr.Image(label="Input image", type="pil")
        heat = gr.Image(label="PatchCore heatmap + candidate regions", type="pil")
    tool_md = gr.Markdown()
    regions = gr.Gallery(label="What the gate shows the VLM: zoomed part vs. normal reference",
                         columns=4, height="auto")
    gr.Markdown("## Agent")
    agent_btn = gr.Button("Run agent on this question")
    agent_md = gr.Markdown()

    outs = [orig, heat, regions, question, tool_md]
    pick.change(inspect, [pick, thr], outs)
    thr.change(inspect, [pick, thr], outs)
    demo.load(inspect, [pick, thr], outs)
    agent_btn.click(run_agent, pick, agent_md)

if __name__ == "__main__":
    demo.launch(share=True)
