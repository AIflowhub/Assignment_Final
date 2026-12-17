"""Insert the Option A (LLM comparison) slide into the deck at position 7 (after
slide 6, before the classifier slide), renumber the page markers on the following
slides, and update slide 11's AI-component sentence.

    python code/insert_llm_slide.py <llm_price_mae> <llm_renew_mae> <lgbm_mae> <naive168_mae>
"""
import copy
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
PPTX = ROOT.parent / "German Electricity Forecasting — Forecasts & Dashboard.pptx"

DARK = "1B2A41"
BODY = "2C3E50"
GREY = "7F8C8D"
ACCENT = "C0392B"


def set_text(tf, text, size_pt, color, bold=False):
    tf.text = text
    for para in tf.paragraphs:
        for r in para.runs:
            r.font.size = Pt(size_pt)
            r.font.bold = bold
            r.font.color.rgb = __import__("pptx.dml.color", fromlist=["RGBColor"]).RGBColor.from_string(color)


def style_cell(cell, text, size_pt, color, bold, fill):
    from pptx.dml.color import RGBColor
    cell.text = text
    for para in cell.text_frame.paragraphs:
        for r in para.runs:
            r.font.size = Pt(size_pt)
            r.font.bold = bold
            r.font.color.rgb = RGBColor.from_string(color)
    cell.fill.solid()
    cell.fill.fore_color.rgb = RGBColor.from_string(fill)


def add_box(slide, l, t, w, h, text, size_pt, color, bold=False, wrap=True):
    from pptx.dml.color import RGBColor
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = wrap
    tf.text = text
    for para in tf.paragraphs:
        for r in para.runs:
            r.font.size = Pt(size_pt)
            r.font.bold = bold
            r.font.color.rgb = RGBColor.from_string(color)
    return tb


def main(argv):
    mae_price, mae_renew, mae_lgbm, mae_naive168 = (float(a) for a in argv[:4])

    prs = Presentation(str(PPTX))
    slides = prs.slides

    # ---- build a new slide from the Blank layout, then move it to position 7
    blank_layout = prs.slide_layouts[5]
    new_slide = slides.add_slide(blank_layout)
    xml_slides = prs.slides._sldIdLst
    ids = list(xml_slides)
    el = ids[-1]                          # the just-added slide
    xml_slides.remove(el)
    xml_slides.insert(6, el)              # becomes slide 7 (1-based)

    # ---- populate the new slide
    from pptx.util import Emu
    tb = new_slide.shapes.add_textbox(Emu(552450), Emu(409575), Emu(11087100), Emu(590550))
    set_text(tb.text_frame,
             "Can an LLM forecast the price curve? (Option A)", 30, DARK, bold=True)

    # comparison table (left)
    rows_data = [
        ["Model", "MAE", "vs LightGBM"],
        ["LLM, price context only", f"{mae_price:.2f}", f"+{100 * (mae_price / mae_lgbm - 1):.0f}%"],
        ["LLM, + renewables", f"{mae_renew:.2f}", f"+{100 * (mae_renew / mae_lgbm - 1):.0f}%"],
        ["LightGBM (best conventional)", f"{mae_lgbm:.2f}", "—"],
        ["Seasonal naive 168h", f"{mae_naive168:.2f}",
         f"+{100 * (mae_naive168 / mae_lgbm - 1):.0f}%"],
    ]
    gt = new_slide.shapes.add_table(5, 3, Inches(0.60), Inches(1.70), Inches(7.6), Inches(2.9))
    tbl = gt.table
    for ri, row in enumerate(rows_data):
        for ci, val in enumerate(row):
            if ri == 0:
                style_cell(tbl.cell(ri, ci), val, 18, "FFFFFF", True, DARK)
            else:
                style_cell(tbl.cell(ri, ci), val, 18, BODY, False, "FFFFFF")

    # right-hand callout stats
    add_box(new_slide, 8.55, 1.79, 3.4, 0.92, "72/72", 40, ACCENT, bold=True)
    add_box(new_slide, 8.55, 2.62, 3.4, 0.6,
            "origins completed, zero malformed responses", 16, BODY)
    add_box(new_slide, 8.55, 3.42, 3.4, 0.85, "−22%", 40, DARK, bold=True)
    add_box(new_slide, 8.55, 4.12, 3.4, 0.6,
            "LLM error on negative-price hours with renewables (42.7 → 33.3)", 15, BODY)

    # takeaway lines
    add_box(new_slide, 0.60, 4.95, 12.1, 0.55,
            "Protocol fixed before results: same 71 origins as every other model; 14 days of "
            "hourly prices as text + calendar; temp 0; JSON contract of 24 numbers; all "
            "responses cached.", 17, BODY)
    add_box(new_slide, 0.60, 5.55, 12.1, 0.55,
            "Diagnosis: no training, yet better than the weekly naive; the renewable context "
            "cuts its negative-hour error 22%, echoing the LightGBM ablation — but the level "
            "stays anchored to a generic prior. Shape usable, numbers not actionable.",
            17, BODY, bold=False)

    # footnote
    add_box(new_slide, 0.60, 6.80, 12.1, 0.30,
            "Source: GLM responses cached verbatim; prompts in output/llm_prompts_*.jsonl",
            11, GREY)
    # page number
    add_box(new_slide, 12.45, 7.07, 0.4, 0.26, "7", 11, GREY)

    # ---- renumber page markers on the following slides (8..11)
    for idx, num in [(7, "8"), (8, "9"), (9, "10"), (10, "11")]:
        s = slides[idx]
        for sh in s.shapes:
            if sh.has_text_frame and sh.text_frame.text.strip() == str(idx):
                for para in sh.text_frame.paragraphs:
                    for r in para.runs:
                        r.text = num

    # ---- update slide 11 (now index 10) closing statement
    s11 = slides[10]
    for sh in s11.shapes:
        if sh.has_text_frame and "Option B" in sh.text_frame.text:
            tf = sh.text_frame
            tf.text = ("For the course’s AI components, this project implements both: Option B, "
                       "this dashboard, built with AI-assisted coding; and Option A, the LLM "
                       "comparison — an LLM produced real forecasts under a fixed, auditable "
                       "protocol, and its outputs were validated rather than accepted "
                       "uncritically.")
            for para in tf.paragraphs:
                for r in para.runs:
                    r.font.size = Pt(20)
                    r.font.color.rgb = __import__("pptx.dml.color", fromlist=["RGBColor"]).RGBColor.from_string(BODY)

    out = PPTX
    prs.save(str(out))
    print(f"saved {out} — now {len(prs.slides._sldIdLst)} slides")


if __name__ == "__main__":
    main(sys.argv[1:])
