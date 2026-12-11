#!/usr/bin/env python3
"""Build the poster's intro/overview figure (3 panels: Idis within-image distractors,
UniDoc-Bench across-page distractors, Methods), matching the actual pipeline in the
report -- not a generic template. Uses two real sample images from the exact dataset
cited in the report (Vail-2000/Idis on Hugging Face); the clean/no-distractor panel
is intentionally omitted (not available from that release without extra sourcing).

Sized for a single Google Slides panel printed large as part of a 3x3 poster grid:
font sizes and spacing use a SCALE factor so increasing it grows everything together.
"""
import os
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "final_poster" / "overview_figure.png"

SCALE = 1.3        # geometry: canvas, images, icons, padding
FONT_BOOST = 1.4   # extra multiplier on top of SCALE, for font size and text-height spacing
W = int(2400 * SCALE)
H = int(1000 * SCALE)  # placeholder; main() recomputes this from actual content height
PANEL_W = W // 3
MARGIN = int(24 * SCALE)
HEADER_H = int(70 * SCALE * FONT_BOOST)
PAD = int(28 * SCALE)
BG = (255, 255, 255)
INK = (30, 34, 40)
MUTED = (120, 128, 138)
PANEL_BORDER = (60, 66, 75)
GREEN = (40, 120, 80)
RED = (175, 60, 60)
ORANGE = (190, 120, 40)


def S(v):
    """Pure geometry: image sizes, icons, borders, margins. Does not grow with font size."""
    return int(v * SCALE)


def ST(v):
    """Text-driven spacing: line heights, label gaps, anything sized to hold rendered text."""
    return int(v * SCALE * FONT_BOOST)


def font(size, bold=False):
    path = ("/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else
            "/System/Library/Fonts/Supplemental/Arial.ttf")
    if os.path.exists(path):
        return ImageFont.truetype(path, ST(size))
    return ImageFont.load_default()


F_BODY = font(23)
F_BODY_B = font(23, bold=True)
F_SMALL = font(19)
F_SMALL_I = font(19)
F_LABEL = font(21, bold=True)

HEADER_TEXTS = ["Within-image distractors (Idis)", "Across-page distractors (UniDoc-Bench)", "Methods"]


def fit_header_font(draw, texts, max_width, start_size=30):
    size = start_size
    while size > 10:
        f = font(size, bold=True)
        if max(draw.textlength(t, font=f) for t in texts) <= max_width:
            return f
        size -= 1
    return font(10, bold=True)


def fit_text_font(draw, text, max_width, base_size, bold=False, min_size=10):
    size = base_size
    while size > min_size:
        f = font(size, bold=bold)
        if draw.textlength(text, font=f) <= max_width:
            return f
        size -= 1
    return font(min_size, bold=bold)


def rounded_panel(draw, box, header_text, header_font):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=S(14), outline=PANEL_BORDER, width=S(2))
    header_box = [x0 + S(14), y0 + S(14), x1 - S(14), y0 + S(14) + HEADER_H]
    draw.rounded_rectangle(header_box, radius=S(8), outline=INK, width=S(2))
    tw = draw.textlength(header_text, font=header_font)
    draw.text(((header_box[0] + header_box[2]) / 2 - tw / 2,
               (header_box[1] + header_box[3]) / 2 - header_font.size / 2 - S(2)),
              header_text, font=header_font, fill=INK)
    return header_box[3] + ST(24)


def wrapped(draw, xy, text, font_obj, fill, width_chars, line_gap=None):
    line_gap = ST(6) if line_gap is None else line_gap
    x, y = xy
    for line in textwrap.wrap(text, width=width_chars):
        draw.text((x, y), line, font=font_obj, fill=fill)
        y += font_obj.size + line_gap
    return y


def panel1(img, draw, box, header_font):
    content_y = rounded_panel(draw, box, HEADER_TEXTS[0], header_font)
    x0, y0, x1, y1 = box
    cx = x0 + PAD
    y = content_y

    sample_dir = ROOT / "final_poster" / "assets"
    typographic = sample_dir / "idis_typographic_sample.png"
    visual = sample_dir / "idis_visual_sample.png"
    img_w = (x1 - x0 - 2 * PAD - S(24)) // 2
    captions = [(typographic, "+ Typographic distractor", RED),
               (visual, "+ Visual distractor (aligned)", ORANGE)]
    label_font = min((fit_text_font(draw, label, img_w, 21, bold=True) for _, label, _ in captions),
                     key=lambda f: f.size)
    for path, label, color in captions:
        if path.exists():
            photo = Image.open(path).convert("RGB").resize((img_w, img_w))
            img.paste(photo, (cx, y))
            draw.rectangle([cx, y, cx + img_w, y + img_w], outline=color, width=S(4))
        draw.text((cx, y + img_w + ST(8)), label, font=label_font, fill=color)
        cx += img_w + S(24)
    y += img_w + ST(30)

    y = wrapped(draw, (x0 + PAD, y),
               "Q: Which category best describes the main object? (9 ImageNet-9 classes)",
               F_BODY, INK, 22) + ST(10)
    draw.text((x0 + PAD, y), "Answer: Bird", font=F_BODY_B, fill=GREEN)
    y += F_BODY_B.size + ST(16)
    y = wrapped(draw, (x0 + PAD, y),
               "Phase 1: replicate base vs. attribute-guiding prompt from Bae et al. (2026).",
               F_BODY_B, INK, 22) + ST(20)
    draw.text((x0 + PAD, y), "Images: Idis-Perception (Bae et al., 2026),",
             font=F_SMALL_I, fill=MUTED)
    y += ST(24)
    draw.text((x0 + PAD, y), "huggingface.co/datasets/Vail-2000/Idis", font=F_SMALL_I, fill=MUTED)
    return y + F_SMALL_I.size


def doc_icon(draw, xy, color, label, highlight=False):
    x, y = xy
    w, h = S(70), S(90)
    draw.polygon([(x, y), (x + w - S(18), y), (x + w, y + S(18)), (x + w, y + h), (x, y + h)],
                 outline=color, width=S(3), fill=(246, 246, 246) if not highlight else (225, 240, 230))
    for i in range(3):
        ly = y + S(28) + i * S(14)
        draw.line([(x + S(10), ly), (x + w - S(10), ly)], fill=color, width=S(2))
    tw = draw.textlength(label, font=F_SMALL)
    draw.text((x + w / 2 - tw / 2, y + h + ST(6)), label, font=F_SMALL, fill=INK)
    return h + ST(6) + F_SMALL.size  # total visual height including caption


def panel2(img, draw, box, header_font):
    content_y = rounded_panel(draw, box, HEADER_TEXTS[1], header_font)
    x0, y0, x1, y1 = box
    y = content_y
    y = wrapped(draw, (x0 + PAD, y), "Q: What does the quarterly filing report as total segment revenue?",
               F_BODY, INK, 22) + ST(14)

    rows = [("Clean", GREEN, [("[P1]", True)]),
            ("+ Random", RED, [("[P1]", False), ("[P2]", True), ("[P3]", False)]),
            ("+ Nearby", ORANGE, [("[P1]", False), ("[P2]", True), ("[P3]", False)]),
            ("+ Contradicting", (140, 60, 150), [("[P1]", False), ("[P2]", True), ("[P3]", False)])]
    row_pitch = S(90) + ST(6) + F_SMALL.size + ST(26)
    label_col_w = max(draw.textlength(label, font=F_LABEL) for label, _, _ in rows) + S(30)
    for label, color, docs in rows:
        draw.text((x0 + PAD, y), label, font=F_LABEL, fill=color)
        dx = x0 + PAD + int(label_col_w)
        for doc_label, gold in docs:
            doc_icon(draw, (dx, y - S(6)), GREEN if gold else color, doc_label, highlight=gold)
            dx += S(95)
        draw.text((dx + S(10), y + S(30)), ". . .", font=F_BODY, fill=MUTED)
        y += row_pitch

    y += ST(2)
    y = wrapped(draw, (x0 + PAD, y),
               "k = 0, 1, 2, or 4 added pages; gold page moved to beginning / middle / end.",
               F_SMALL_I, MUTED, 27) + ST(10)
    target_box = [x0 + PAD, y, x1 - PAD, y + ST(56)]
    draw.rounded_rectangle(target_box, radius=S(8), outline=GREEN, width=S(2))
    draw.text((target_box[0] + S(14), target_box[1] + ST(13)),
             "Target:  Answer: $8.4M   Evidence: [P2]", font=F_BODY_B, fill=GREEN)
    return target_box[3]


def method_box_height(subtitle, wrap_width):
    lines = textwrap.wrap(subtitle, width=wrap_width)
    return ST(30) + F_BODY_B.size + len(lines) * (F_SMALL_I.size + ST(6)) + ST(16), lines


def method_box(draw, xy, w, h, title, lines, color, dashed=False):
    x, y = xy
    if dashed:
        dash, gap = S(10), S(7)
        cx = x
        while cx < x + w:
            draw.line([(cx, y), (min(cx + dash, x + w), y)], fill=color, width=S(2))
            draw.line([(cx, y + h), (min(cx + dash, x + w), y + h)], fill=color, width=S(2))
            cx += dash + gap
        cy = y
        while cy < y + h:
            draw.line([(x, cy), (x, min(cy + dash, y + h))], fill=color, width=S(2))
            draw.line([(x + w, cy), (x + w, min(cy + dash, y + h))], fill=color, width=S(2))
            cy += dash + gap
    else:
        draw.rounded_rectangle([x, y, x + w, y + h], radius=S(10), outline=color, width=S(2))
    draw.text((x + S(16), y + ST(12)), title, font=F_BODY_B, fill=INK)
    text_top = y + ST(12) + F_BODY_B.size + ST(10)
    for i, line in enumerate(lines):
        draw.text((x + S(16), text_top + i * (F_SMALL_I.size + ST(6))), line, font=F_SMALL_I, fill=MUTED)


def panel3(img, draw, box, header_font):
    content_y = rounded_panel(draw, box, HEADER_TEXTS[2], header_font)
    x0, y0, x1, y1 = box
    y = content_y
    tw = draw.textlength("Qwen3-VL-8B-Thinking", font=F_BODY_B)
    draw.text(((x0 + x1) / 2 - tw / 2, y), "Qwen3-VL-8B-Thinking", font=F_BODY_B, fill=INK)
    y += F_BODY_B.size + ST(26)
    box_w = x1 - x0 - 2 * PAD
    wrap_width = 17
    boxes = [
        ("Base prompt", "frozen model", (90, 96, 104), False),
        ("Guided prompt", "frozen; attribute-guiding, Idis replication only", (190, 120, 40), False),
        ("Clean-SFT", "LoRA on STaR-filtered reasoning, clean contexts only", (120, 90, 170), False),
        ("Distractor-aware SFT", "LoRA on STaR-filtered reasoning, clean + noisy contexts", (120, 90, 170), False),
        ("+ DPO", "LoRA preference tuning from distractor-aware SFT: correct answer+citation vs. a distractor-driven mistake", (40, 104, 155), False),
    ]
    for title, subtitle, color, dashed in boxes:
        h, lines = method_box_height(subtitle, wrap_width)
        method_box(draw, (x0 + PAD, y), box_w, h, title, lines, color, dashed)
        y += h + ST(14)
    y += ST(6)
    y = wrapped(draw, (x0 + PAD, y),
               "Metrics: answer correctness, completeness, evidence F1 / exact match, reasoning length.",
               F_SMALL_I, MUTED, 22)
    return y


def render(H_value):
    img = Image.new("RGB", (W, H_value), BG)
    draw = ImageDraw.Draw(img)
    inner_width = PANEL_W - 2 * (MARGIN + S(14))
    header_font = fit_header_font(draw, HEADER_TEXTS, inner_width)
    bottoms = []
    for i, panel_fn in enumerate([panel1, panel2, panel3]):
        box = [i * PANEL_W + MARGIN, MARGIN, (i + 1) * PANEL_W - MARGIN, H_value - MARGIN]
        bottoms.append(panel_fn(img, draw, box, header_font))
    return img, bottoms


def main():
    # Measure pass on an oversized scratch canvas (content position doesn't depend on
    # box height), then redraw at the exact height the content needs.
    _, bottoms = render(4000)
    final_H = int(max(bottoms) + MARGIN + S(20))
    img, _ = render(final_H)
    img.save(OUT)
    print(f"wrote {OUT} ({W}x{final_H})")


if __name__ == "__main__":
    main()
