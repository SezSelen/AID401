"""Prompt templates for the trust-gated industrial inspector (Role C)."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence


def format_options(options: Sequence[str] | dict[str, str] | None) -> str:
    """Format MCQ options cleanly into lines for prompts."""
    if not options:
        return ""
    if isinstance(options, dict):
        lines = [f"{str(k).strip()}: {str(v).strip()}" for k, v in options.items()]
    else:
        lines = [str(opt).strip() for opt in options]
    return "\n".join(lines)


def build_single_pass_prompt(
    question: str,
    options: Sequence[str] | dict[str, str] | None = None,
    cls: Optional[str] = None,
    subtask: Optional[str] = None,
) -> str:
    """Build prompt for the single-pass VLM baseline on an MCQ item."""
    meta_parts = []
    if cls:
        meta_parts.append(f"Part category: {cls}")
    if subtask:
        meta_parts.append(f"Task: {subtask}")
    meta_block = ("\n".join(meta_parts) + "\n") if meta_parts else ""

    formatted_opts = format_options(options)
    options_block = f"Options:\n{formatted_opts}\n" if formatted_opts else ""

    return (
        "You are an industrial visual quality inspector examining a product image.\n"
        f"{meta_block}"
        f"Question: {question.strip()}\n"
        f"{options_block}"
        "Answer with a single option letter (e.g., A, B, C, D) first."
    )


def build_region_proposal_prompt(
    question: str,
    options: Sequence[str] | dict[str, str] | None = None,
    cls: Optional[str] = None,
    candidate_boxes: Optional[Sequence[Sequence[int]]] = None,
    heatmap_score: Optional[float] = None,
    step: int = 1,
) -> str:
    """Build prompt for perceiving/proposing a suspicious region and MCQ answer."""
    header = (
        f"Step {step} inspection: analyze the part image to detect any surface or structural defect "
        "and answer the multiple-choice question."
    )
    if cls:
        header += f" Category: {cls}."

    tool_lines = []
    if heatmap_score is not None:
        tool_lines.append(f"Max anomaly heatmap score: {heatmap_score:.4f}")
    if candidate_boxes:
        boxes_str = ", ".join(
            f"[{int(b[0])}, {int(b[1])}, {int(b[2])}, {int(b[3])}]" for b in candidate_boxes
        )
        tool_lines.append(f"Candidate boxes (pixel [x1, y1, x2, y2]): {boxes_str}")
    tool_block = ("\nTool hints:\n- " + "\n- ".join(tool_lines) + "\n") if tool_lines else "\n"

    formatted_opts = format_options(options)
    options_block = f"Options:\n{formatted_opts}\n" if formatted_opts else ""

    return (
        f"{header}\n"
        f"{tool_block}"
        f"Question: {question.strip()}\n"
        f"{options_block}"
        "Respond concisely with:\n"
        "1. Answer letter (e.g., A, B, C, D)\n"
        "2. Most suspicious pixel box [x1, y1, x2, y2] or NONE if normal."
    )


def build_zoom_recheck_prompt(
    question: str,
    options: Sequence[str] | dict[str, str] | None = None,
    box: Optional[Sequence[int]] = None,
    cls: Optional[str] = None,
    has_reference: bool = True,
    valid_letters: Iterable[str] = ("A", "B", "C", "D"),
) -> str:
    """Build prompt for zoomed re-check (comparing zoomed suspect crop vs. normal reference crop)."""
    box_str = (
        f"[{int(box[0])}, {int(box[1])}, {int(box[2])}, {int(box[3])}]"
        if box is not None and len(box) == 4
        else "the highlighted region"
    )
    cls_str = f" ({cls})" if cls else ""

    if has_reference:
        img_guide = (
            "Images provided in order:\n"
            "1. Full part image\n"
            f"2. Zoomed crop of candidate region {box_str}\n"
            f"3. Matching normal reference crop for category{cls_str}\n"
            "Compare the zoomed candidate crop against the normal reference crop to verify whether "
            "a real defect is present rather than a normal structure, lighting reflection, or false-positive heatmap."
        )
    else:
        img_guide = (
            "Images provided in order:\n"
            "1. Full part image\n"
            f"2. Zoomed crop of candidate region {box_str}\n"
            "Inspect the zoomed crop closely to verify whether a real defect is present or if it is normal."
        )

    formatted_opts = format_options(options)
    options_block = f"Options:\n{formatted_opts}\n" if formatted_opts else ""
    letters_hint = "/".join(letter.upper() for letter in valid_letters)

    return (
        f"{img_guide}\n"
        f"Question: {question.strip()}\n"
        f"{options_block}"
        "State whether the zoomed region confirms a defect (AGREE or DISAGREE with heatmap) "
        f"and give your best option letter ({letters_hint})."
    )


def parse_box_from_text(
    text: str,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Optional[list[int]]:
    """Parse `[x1, y1, x2, y2]` pixel box from text and optionally clamp to image dimensions."""
    import re

    if not text:
        return None
    match = re.search(
        r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
        text,
    )
    if not match:
        return None

    coords = [int(round(float(g))) for g in match.groups()]
    x1, y1, x2, y2 = coords

    if width is not None and width > 0:
        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width))
    if height is not None and height > 0:
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]