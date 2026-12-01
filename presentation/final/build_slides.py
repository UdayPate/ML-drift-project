#!/usr/bin/env python3
"""Build the final DATA 245 presentation (native, editable PowerPoint shapes).

Run from anywhere:
    ~/venvs/pptx-qa/bin/python presentation/final/build_slides.py

Reads only the report figures in Report/figures/ (no data, no new plots).
Writes presentation/final/DATA245_Final_Presentation.pptx.
Every number on a slide comes from Report/main.tex (see NUMBER_SOURCES.md).
Theme: "a monitored data stream" -- ink navy + warm off-white, one colour per
strategy (static blue, periodic orange, drift-triggered teal), alert red only
for drift alarms and the 0.25 threshold.
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from lxml import etree

HERE = Path(__file__).resolve().parent
FIG = HERE.parents[1] / "Report" / "figures"
OUT = HERE / "DATA245_Final_Presentation.pptx"

# ---------------------------------------------------------------- palette
BG = "F7F5F0"      # warm off-white (content slides)
NAVY = "14213D"    # ink navy (text, title/divider/conclusion background)
GREY = "5B6270"    # muted grey for captions
SLATE = "8D99AE"   # neutral mid tone (diagrams)
MIST = "E4E1D8"    # neutral light tone (diagrams)
WHITE = "FFFFFF"
STATIC = "2563EB"
PERIODIC = "F28E2B"
DRIFT = "14B8A6"
RED = "E63946"     # drift alarms and the 0.25 threshold ONLY
STRAT = {"Static": STATIC, "Periodic": PERIODIC, "Drift-triggered": DRIFT}
STRAT_TEXT = {"Static": WHITE, "Periodic": NAVY, "Drift-triggered": NAVY}

HEAD = "Georgia"
BODY = "Arial"

SW, SH = 13.333, 7.5
LM = 0.7
CW = SW - 2 * LM   # content width
Y0 = 1.65          # top of content area
STRIP_Y = 6.9

SECTIONS = ["Problem", "Data & Models", "Drift Detection", "Strategies", "Results & Lessons"]
SECTION_BOXES = [1, 2, 1, 1, 3]   # 8 boxes in total
PRESENTER = {1: "Uday", 2: "Tanya", 3: "Rutuja", 4: "Himja", 5: "Uday"}


def rgb(h):
    return RGBColor.from_string(h)


def I(v):
    return Emu(int(round(v * 914400)))


# ---------------------------------------------------------------- helpers
def _strip_style(shape):
    st = shape._element.find(qn("p:style"))
    if st is not None:
        shape._element.remove(st)


def set_bg(slide, hexcolor):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(hexcolor)


def _fill_runs(par, runs, size, color, font, bold, italic):
    if isinstance(runs, str):
        runs = [(runs, {})]
    for text, o in runs:
        r = par.add_run()
        r.text = text
        f = r.font
        f.name = o.get("font", font)
        f.size = Pt(o.get("size", size))
        f.bold = o.get("bold", bold)
        f.italic = o.get("italic", italic)
        f.color.rgb = rgb(o.get("color", color))


def fill_frame(tf, paras, size, color, font, bold=False, italic=False, align="l",
               space_after=0, line_spacing=None):
    """paras: list of str | list[(text, opts)] | dict(runs=..., size=..., align=..., space_after=...)."""
    first = True
    for p in paras:
        opts = {}
        if isinstance(p, dict):
            opts, p = p, p["runs"]
        par = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        a = opts.get("align", align)
        par.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[a]
        par.space_after = Pt(opts.get("space_after", space_after))
        par.space_before = Pt(opts.get("space_before", 0))
        ls = opts.get("line_spacing", line_spacing)
        if ls:
            par.line_spacing = ls
        _fill_runs(par, p, opts.get("size", size), opts.get("color", color),
                   opts.get("font", font), opts.get("bold", bold), opts.get("italic", italic))


def text(slide, x, y, w, h, paras, size=20, color=NAVY, font=BODY, bold=False, italic=False,
         align="l", anchor="t", name=None, space_after=0, line_spacing=None, margin=0.0):
    tb = slide.shapes.add_textbox(I(x), I(y), I(w), I(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = I(margin)
    tf.margin_top = tf.margin_bottom = I(margin)
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    if isinstance(paras, str):
        paras = [paras]
    fill_frame(tf, paras, size, color, font, bold, italic, align, space_after, line_spacing)
    return tb


def box(slide, x, y, w, h, fill=None, line=None, line_w=1.25, shape="round", radius=0.18,
        paras=None, size=16, color=NAVY, bold=False, align="c", anchor="m", name=None,
        margin=0.08, dash=False, font=BODY, italic=False, space_after=0):
    kind = {"round": MSO_SHAPE.ROUNDED_RECTANGLE, "rect": MSO_SHAPE.RECTANGLE,
            "oval": MSO_SHAPE.OVAL, "diamond": MSO_SHAPE.DIAMOND,
            "tri": MSO_SHAPE.ISOSCELES_TRIANGLE}[shape]
    s = slide.shapes.add_shape(kind, I(x), I(y), I(w), I(h))
    _strip_style(s)
    if name:
        s.name = name
    if shape == "round":
        s.adjustments[0] = radius
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(line_w)
        if dash:
            ln = s.line._get_or_add_ln()
            d = etree.SubElement(ln, qn("a:prstDash"))
            d.set("val", "dash")
    else:
        s.line.fill.background()
    tf = s.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = I(margin)
    tf.margin_top = tf.margin_bottom = I(0.03)
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    if paras:
        if isinstance(paras, str):
            paras = [paras]
        fill_frame(tf, paras, size, color, font, bold, italic, align, space_after)
    return s


def arrow(slide, x1, y1, x2, y2, color=NAVY, w=1.75, head=True, dash=False, name=None):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, I(x1), I(y1), I(x2), I(y2))
    _strip_style(c)
    if name:
        c.name = name
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(w)
    ln = c.line._get_or_add_ln()
    if dash:
        d = etree.SubElement(ln, qn("a:prstDash"))
        d.set("val", "dash")
    if head:
        t = etree.SubElement(ln, qn("a:tailEnd"))
        t.set("type", "triangle")
        t.set("w", "med")
        t.set("len", "med")
    return c


def picture(slide, filename, x, y, w=None, h=None, crop=None, alt=""):
    """Add a report figure. crop = (left, top, right, bottom) pixels to KEEP (x0, y0, x1, y1)."""
    from PIL import Image
    path = FIG / filename
    with Image.open(path) as im:
        W, H = im.size
    x0, y0, x1, y1 = crop if crop else (0, 0, W, H)
    aspect = (x1 - x0) / (y1 - y0)
    if w is None:
        w = h * aspect
    if h is None:
        h = w / aspect
    pic = slide.shapes.add_picture(str(path), I(x), I(y), I(w), I(h))
    pic.crop_left = x0 / W
    pic.crop_right = (W - x1) / W
    pic.crop_top = y0 / H
    pic.crop_bottom = (H - y1) / H
    pic.left, pic.top, pic.width, pic.height = I(x), I(y), I(w), I(h)
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    pic.name = "Figure " + filename
    return pic, w, h


def headline(slide, txt, color=NAVY, size=30, w=CW):
    return text(slide, LM, 0.42, w, 1.1, [txt], size=size, color=color, font=HEAD, name="Headline")


def chip(slide, x, y, w, h, strategy, label=None, size=14, bold=True):
    return box(slide, x, y, w, h, fill=STRAT[strategy], paras=[label or strategy], size=size,
               color=STRAT_TEXT[strategy], bold=bold, name="Chip " + strategy, radius=0.3)


def notes(slide, txt):
    slide.notes_slide.notes_text_frame.text = txt


def strip(slide, section, number):
    """Signature motif: 8 small rounded boxes; current section filled navy, earlier ones light, later outlined."""
    first = sum(SECTION_BOXES[: section - 1])
    last = first + SECTION_BOXES[section - 1]
    text(slide, LM, STRIP_Y, 3.3, 0.34, [[(f"{section}  ", {"bold": True}), (SECTIONS[section - 1], {})]],
         size=14, color=NAVY, anchor="m", name="strip label")
    bw, gap, x0 = 0.62, 0.1, 3.95
    arrow(slide, x0 - 0.1, STRIP_Y + 0.17, x0 + 8 * bw + 7 * gap + 0.1, STRIP_Y + 0.17, color=MIST, w=1.5,
          head=False, name="strip line")
    for i in range(8):
        if first <= i < last:
            fill, line = NAVY, NAVY
        elif i < first:
            fill, line = SLATE, SLATE
        else:
            fill, line = BG, SLATE
        box(slide, x0 + i * (bw + gap), STRIP_Y + 0.03, bw, 0.28, fill=fill, line=line, radius=0.35,
            line_w=1.25, name=f"strip box {i + 1}")
    text(slide, SW - LM - 2.4, STRIP_Y, 2.4, 0.34, [[(PRESENTER[section], {"bold": True}), (f"  ·  {number}", {})]],
         size=14, color=GREY, align="r", anchor="m", name="strip presenter")


def new_slide(prs, dark=False):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(s, NAVY if dark else BG)
    return s


def content_slide(prs, section, number, title):
    s = new_slide(prs)
    headline(s, title)
    strip(s, section, number)
    return s


def mini_strip(slide, y, filled_from=None, filled_to=None, fill=WHITE, line=SLATE, x0=LM, bw=0.62, gap=0.1):
    """Decorative 8-box stream on navy slides; boxes filled_from..filled_to (0-based, inclusive) are solid."""
    for i in range(8):
        solid = filled_from is not None and filled_from <= i <= filled_to
        box(slide, x0 + i * (bw + gap), y, bw, 0.3, fill=fill if solid else None, line=fill if solid else line,
            radius=0.35, name=f"stream box {i + 1}")


def table(slide, x, y, col_w, row_h, rows, size=16, header=True, col_align=None, fills=None, colors=None,
          bolds=None, name="Table"):
    """Native table. rows: list of list of str. fills/colors/bolds: dict[(r,c)] overrides."""
    nrows, ncols = len(rows), len(col_w)
    gf = slide.shapes.add_table(nrows, ncols, I(x), I(y), I(sum(col_w)), I(sum(row_h)))
    gf.name = name
    tbl = gf.table
    tblPr = tbl._tbl.tblPr
    for a in ("firstRow", "bandRow"):
        tblPr.set(a, "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"   # "No Style, No Grid"
    for c, w in enumerate(col_w):
        tbl.columns[c].width = I(w)
    for r, h in enumerate(row_h):
        tbl.rows[r].height = I(h)
    fills, colors, bolds = fills or {}, colors or {}, bolds or {}
    for r in range(nrows):
        for c in range(ncols):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = I(0.1)
            cell.margin_top = cell.margin_bottom = I(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            fill = fills.get((r, c), None)
            if fill:
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb(fill)
            else:
                cell.fill.background()
            is_head = header and r == 0
            col = colors.get((r, c), GREY if is_head else NAVY)
            bold = bolds.get((r, c), is_head)
            al = (col_align[c] if col_align else "l")
            tf = cell.text_frame
            tf.word_wrap = True
            fill_frame(tf, [rows[r][c]], 14 if is_head else size, col, BODY, bold=bold, align=al)
            # thin bottom rule
            tcPr = cell._tc.get_or_add_tcPr()
            ln = etree.Element(qn("a:lnB"), w="9525")
            sf = etree.SubElement(ln, qn("a:solidFill"))
            clr = etree.SubElement(sf, qn("a:srgbClr"))
            clr.set("val", NAVY if is_head else "D8D4C8")
            tcPr.insert(0, ln)
    return gf


# ---------------------------------------------------------------- notes (spoken scripts)
N = {}
N["title"] = (
    "Hi everyone. We are Uday Patel, Tanya Shah, Rutuja Saste and Himja Patel, presenting our DATA 245 final project. "
    "We asked: when the data a model sees changes over time, should you retrain on a schedule, only when you detect "
    "drift, or never? We will show what we measured, including one flaw in our own design that we found and fixed."
)
N[1] = (
    "A model trained on past data can become less useful as its data changes: customers, campaigns and the economy all "
    "move. Retraining helps but costs effort, so the question is when. Our research question is on the slide: can "
    "drift-triggered retraining maintain better predictive performance than static or periodically retrained classical "
    "models? Our hypothesis was that it would match a fixed schedule with fewer retrains. The diagram is our pipeline: "
    "raw data, leakage review, chronological split, model, stream windows, drift monitor, and the retrain decision, "
    "which is the only step where the three strategies differ. The results did not support our hypothesis, and "
    "understanding why became the most valuable part of the project. Tanya will start with the data."
)
N["d2"] = "Thanks, Uday. I'm Tanya, and I'll cover the data and the models."
N[2] = (
    "We used the UCI Bank Marketing data: 41,188 bank telemarketing calls, documented as ordered by date from May 2008 "
    "to November 2010. There is no date column, so we describe time by row position. Only 11.3 percent of calls were a "
    "yes, so we use PR-AUC as our main metric. We predict just before a call, so duration is excluded: it is only "
    "known afterwards. Of the other nineteen inputs, the customer and history features, ten in total, are "
    "provisionally available and are the ones we use. For the current-contact and economic features, the "
    "documentation does not say what was known before the call, so they stay out of the main experiment; the economic "
    "ones appear only in a sensitivity test."
)
N[3] = (
    "We split by time and never shuffled. The first sixty percent, 24,712 rows, is training, with 4.81 percent yes. "
    "The next twenty percent, 8,238 rows, is development, for comparing models and tuning thresholds, with 11.07 "
    "percent yes. The last twenty percent, another 8,238 rows, is the reserved stream, never used for preprocessing, "
    "fitting, tuning or model selection. In the experiment its rows enter training only after their labels arrive. We "
    "cut it into eight windows of about 1,030 rows. Notice that the share of yes already rose from 4.81 to 11.07 "
    "percent between training and development, so the data was changing before the stream began."
)
N[4] = (
    "We compared four classical models on the development rows. All are weak. The best, Logistic Regression, reaches a "
    "PR-AUC of 0.179 against 0.111 for random guessing, barely above our midterm baseline of 0.173. Adding the five "
    "economic indicators made every model worse, and for three models PR-AUC fell below random. A plausible "
    "explanation, which we did not test directly, is that these indicators take values far outside their training "
    "range later on. With their unresolved availability, that led us to exclude them. We shortlisted Logistic "
    "Regression and Linear SVM, both with balanced class weights, on the ten baseline features."
)
N[5] = (
    "Our teaching assistant noted that at the midterm a fixed 0.5 threshold produced zero yes predictions. Now "
    "thresholds are tuned for best F1, on development rows for model selection and on the most recent labelled rows at "
    "every fit in the stream, and we report confusion counts. For Logistic Regression on the development rows: of 912 "
    "subscribers it finds 352 and misses 560, and it flags 1,626 customers who did not subscribe, so 1,978 flagged in "
    "total. Precision is 0.178 and recall 0.386. These numbers are optimistic, because the threshold was tuned on the "
    "same rows. Rutuja will now explain how we measure drift."
)
N["d3"] = "Thanks, Tanya. I'm Rutuja, and I'll explain how we detect drift and the scenarios we test."
N[6] = (
    "We measure drift with the Population Stability Index, PSI. Bin a feature, compare the share of rows per bin in a "
    "reference sample and in the current window, and sum the differences weighted by a log ratio. The sketch is an "
    "illustration, not data. Conventionally 0.1 is a moderate shift and 0.25 a major one, so our rule is: retrain when "
    "any of the ten model inputs has a PSI above 0.25. We also compute the Kolmogorov-Smirnov statistic, but only as "
    "an effect size, not its p-value, because with thousands of rows even tiny differences get tiny p-values. As a "
    "check, 200 random samples of 1,030 training rows compared with all training rows gave a largest PSI of 0.026, so "
    "the rule never fired."
)
N[7] = (
    "We run every strategy on four streams of eight windows. The real replay is the reserved stream in original "
    "order: real change, but no known change point. The other three are synthetic. In the stationary stream every "
    "window comes from one fixed pool, so any alarm is a false alarm. In the sudden scenario the shift starts at "
    "window 5; in the gradual one it starts at window 3 and reaches full strength at window 7. Rows are drawn with "
    "probability proportional to the exponential of standardized age, so older customers appear more often. Whole "
    "rows are resampled, so each customer's outcome given their features is unchanged. Himja will now explain the "
    "strategies."
)
N["d4"] = "Thanks, Rutuja. I'm Himja, and I'll explain the three retraining strategies."
N[8] = (
    "All three strategies run through one shared loop, with the same stream, model, features, seeds, label delay and "
    "threshold rule, starting from one shared model. They differ only in when they retrain. Static never retrains. "
    "Periodic retrains before every second window: 3, 5 and 7. Drift-triggered retrains when any model input has a PSI "
    "above 0.25. Labels arrive one window late: the labels of window i minus one arrive after window i is scored, so "
    "a retrain uses only the original rows plus earlier windows, never the current or future ones. In the real replay "
    "the alarm fired in every window, so drift-triggered retrained six times, before windows 3 to 8. Retraining uses "
    "an expanding history."
)
N[9] = (
    "These settings were fixed before the run and not tuned on the stream: eight windows of about 1,030 rows, a "
    "one-window label delay, an expanding history, periodic retraining every two windows, and the trigger at PSI "
    "above 0.25. The five economic indicators are logged but never trigger retraining. At every fit the threshold is "
    "re-tuned for best F1 on the most recent 1,030 labelled rows; hyperparameters stay fixed. The models are Logistic "
    "Regression and Linear SVM with balanced class weights on the ten baseline features, with seeds 42, 43 and 44. "
    "Four scenarios, three strategies, two models, three seeds and eight windows give 576 window evaluations. Uday "
    "will present the results."
)
N["d5"] = "Thanks, Himja. Now the results, and what we learned from them."
N[10] = (
    "Main result, on the real replay. PR-AUC is our metric, and the random baseline is 0.308. For Logistic Regression "
    "the three strategies are practically indistinguishable: 0.399 static, 0.400 periodic, 0.400 drift-triggered, and "
    "the bootstrap intervals for the differences include zero. Linear SVM is the exception: retraining raised it from "
    "0.361 to 0.400 for periodic and 0.398 for drift-triggered. But the static SVM started weaker, and retraining only "
    "brought it to about the Logistic Regression level. This is one deterministic stream, so we do not claim a "
    "general retraining advantage. And drift-triggered retrained six times against three for periodic, at about twice "
    "the retraining time, for the same PR-AUC."
)
N[11] = (
    "The alarm fired in all eight real windows, starting with window 1. The inputs that moved most were previous and "
    "poutcome, consistent with later rows containing many more repeat customers. After a retrain the reference is the "
    "expanding history, still dominated by old rows, so the alarm keeps firing, and drift-triggered retraining "
    "becomes: retrain whenever new labels arrive. In the synthetic scenarios the alarm worked as designed: no false "
    "alarms, a delay of zero windows for the sudden shift and two for the gradual one. But look at the bottom row: the "
    "static model's lift did not measurably drop after the detected shifts. The alarm told us the inputs changed, not "
    "that performance suffered."
)
N[12] = (
    "Why did the strategies perform alike? Two descriptive findings. First, a moving baseline: in the real replay the "
    "share of yes rises from 7.3 percent in window 1 to 54.2 percent in window 7, and static PR-AUC from 0.120 to "
    "0.671. About 85 percent of that rise, 0.469 of 0.551, corresponds numerically to the rise in the random "
    "baseline, which is why we report lift. Lift moved from 0.047 to 0.130. That is a descriptive comparison, not a "
    "causal decomposition. Second, the error analysis: static Logistic Regression caught 99.5 percent of subscribers "
    "after a previous success, 827 of 831, but only 22.3 percent after a previous failure. Previous success is "
    "strongly associated with recall; this is not a measure of feature importance."
)
N[13] = (
    "This is the part we learned most from. Our first synthetic design drew every window from one pool of about 4,900 "
    "training rows. Retraining uses earlier windows, so the same rows could be in a model's history and in a window "
    "it was scored on. For seed 42, 18 percent of the rows scored in window 3 were already in the history, and 71 to "
    "80 percent by window 8. In the corrected design the rows are split into three disjoint parts, 60 percent to fit, "
    "20 for scoring and 20 for history, and a unit test checks that no scored row is in any training set. The "
    "apparent gain from periodic retraining for Logistic Regression fell from plus 0.0054 to plus 0.0003 in the "
    "sudden scenario, and from 0.0040 to 0.0017 in the gradual one. The designs differ in more than one factor, so "
    "this does not isolate row reuse, but it is consistent with reuse inflating the early result."
)
N[14] = (
    "How could a bank use this? Run it as a batch before each campaign: score the call list, record outcomes, add "
    "labelled outcomes after the label delay, retrain on a fixed schedule, which was as effective here as "
    "drift-triggered retraining, and log PSI for human review rather than retraining on every alert. Our limitations "
    "are real. The real replay is one deterministic stream, so the SVM gain is one result. The synthetic models sit "
    "close to random, so there was little to lose. We did not test concept drift, the availability of the contact "
    "and economic features is unresolved, and our bootstrap intervals reflect within-window sampling only."
)
N[15] = (
    "To conclude: detecting data drift does not automatically mean that model performance has deteriorated, or that "
    "retraining will help. In our experiments the three strategies performed alike for Logistic Regression, "
    "retraining helped only the weaker Linear SVM in one stream, and the drift alarm fired in every real window, so "
    "drift-triggered retraining simply retrained twice as often as periodic. We also learned to check for leakage "
    "between retraining data and evaluation data. Our code, results and report are on GitHub. Thank you, and we are "
    "happy to take questions."
)


# ---------------------------------------------------------------- slides
def slide_title(prs):
    s = new_slide(prs, dark=True)
    text(s, LM, 0.75, 6.0, 0.4, [[("DATA 245  ·  Fall 2026", {})]], size=18, color=SLATE, name="Course")
    text(s, LM, 1.45, 11.2, 2.4,
         ["Evaluating Classical Machine Learning Robustness Under Data Drift: "
          "A Comparative Study of Retraining Strategies"],
         size=34, color=WHITE, font=HEAD, name="Title")
    text(s, LM, 4.2, 8.0, 1.0,
         [{"runs": "Uday Patel  ·  Tanya Shah  ·  Rutuja Saste  ·  Himja Patel", "size": 22, "color": WHITE,
           "space_after": 4},
          {"runs": "Prof. Shih Yu Chang  ·  San José State University", "size": 18, "color": SLATE}],
         name="Authors")
    # stream motif: 8 windows, three strategy lanes' colours as a legend
    for i in range(8):
        box(s, LM + i * 0.72, 5.75, 0.62, 0.3, fill=WHITE if i < 8 else None, line=WHITE, radius=0.35,
            name=f"stream box {i + 1}")
    xl = 7.0
    for name in ("Static", "Periodic", "Drift-triggered"):
        w = 1.2 if name != "Drift-triggered" else 1.9
        chip(s, xl, 5.75, w, 0.3, name, size=14)
        xl += w + 0.15
    notes(s, N["title"])
    return s


def slide_divider(prs, section, number):
    s = new_slide(prs, dark=True)
    text(s, LM, 1.6, 2.0, 1.6, [str(section)], size=96, color=SLATE, font=HEAD, name="Section number")
    text(s, LM, 3.35, 11.0, 1.0, [SECTIONS[section - 1]], size=40, color=WHITE, font=HEAD, name="Section title")
    text(s, LM, 4.5, 8.0, 0.5, [[(PRESENTER[section], {"bold": True, "color": WHITE}), ("  presents", {})]],
         size=22, color=SLATE, name="Presenter")
    first = sum(SECTION_BOXES[: section - 1])
    last = first + SECTION_BOXES[section - 1] - 1
    mini_strip(s, 5.75, first, last)
    notes(s, N[f"d{section}"])
    return s


def slide_1(prs, num):
    s = content_slide(prs, 1, num, "Models go stale, but when should we retrain?")
    names = ["Raw data", "Leakage review", "Chronological split", "Model", "Stream windows",
             "Drift monitor", "Retrain decision"]
    bw = 1.45
    gap = (CW - 7 * bw) / 6
    y = 1.75
    for i, n in enumerate(names):
        x = LM + i * (bw + gap)
        last = i == 6
        box(s, x, y, bw, 1.0, fill=NAVY if last else WHITE, line=NAVY, paras=[n], size=14,
            color=WHITE if last else NAVY, name=f"D1 step {i + 1}", margin=0.05)
        if i < 6:
            arrow(s, x + bw + 0.03, y + 0.5, x + bw + gap - 0.03, y + 0.5, name=f"D1 arrow {i + 1}")
    # alarm threshold under the drift monitor
    xm = LM + 5 * (bw + gap)
    text(s, xm - 0.1, y + 1.08, bw + 0.2, 0.34, [[("PSI > 0.25", {"bold": True})]], size=14, color=RED, align="c",
         name="D1 threshold")
    # three strategies under the retrain decision
    xr = LM + 6 * (bw + gap)
    for k, n in enumerate(("Static", "Periodic", "Drift-triggered")):
        chip(s, xr + bw - 1.75, y + 1.12 + k * 0.4, 1.75, 0.34, n)
    text(s, LM, y + 1.12, 7.0, 0.4, ["The three strategies differ only in this last step."], size=14, color=GREY,
         name="D1 caption")
    # words
    text(s, LM, 4.15, CW, 2.5, [
        {"runs": "Research question", "size": 14, "color": GREY, "bold": True, "space_after": 2},
        {"runs": "When data changes over time, can drift-triggered retraining maintain better predictive "
                 "performance than static or periodically retrained classical machine learning models?",
         "size": 20, "space_after": 14},
        {"runs": "Starting hypothesis", "size": 14, "color": GREY, "bold": True, "space_after": 2},
        {"runs": "By retraining only when the data changed meaningfully, drift-triggered retraining would match "
                 "a fixed schedule with fewer retraining events.", "size": 20},
    ], name="Question and hypothesis")
    notes(s, N[1])
    return s


def slide_2(prs, num):
    s = content_slide(prs, 2, num, "Before a call, only 10 of the 20 inputs are provisionally usable")
    rows = [
        ("Customer (7)", "age, job, marital, education, default, housing, loan", "Used (provisionally available)", "used"),
        ("History (3)", "pdays, previous, poutcome", "Used (provisionally available)", "used"),
        ("Current contact (4)", "campaign, contact, month, day_of_week", "Unresolved, not used", "unres"),
        ("Economic (5)", "emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed",
         "Unresolved, sensitivity test only", "unres"),
        ("Duration (1)", "duration", "Excluded (post-call)", "excl"),
    ]
    style = {"used": (NAVY, WHITE), "unres": (SLATE, NAVY), "excl": (MIST, GREY)}
    xg, xc, xs = LM, LM + 2.6, LM + 2.6 + 6.0
    for x, t in ((xg, "Feature group"), (xc, "Columns"), (xs, "Status before the call")):
        text(s, x + 0.15, 1.65, 3.0, 0.3, [[(t, {"bold": True})]], size=14, color=GREY, name="D3 header")
    y = 2.05
    for g, cols, status, kind in rows:
        fill, fg = style[kind]
        box(s, LM, y, CW, 0.58, fill=fill, radius=0.12, name=f"D3 row {g}")
        text(s, xg + 0.15, y, 2.4, 0.58, [[(g, {"bold": True})]], size=16, color=fg, anchor="m", name="D3 group")
        text(s, xc + 0.15, y, 5.8, 0.58, [cols], size=14, color=fg, anchor="m", name="D3 columns")
        text(s, xs + 0.15, y, 3.2, 0.58, [status], size=14, color=fg, anchor="m", name="D3 status")
        y += 0.65
    text(s, LM, 5.5, CW, 1.3, [
        {"runs": [("41,188 calls", {"bold": True}), (", 11.3% yes (4,640), documented as ordered by date from "
                  "May 2008 to November 2010. There is no date column, so time is the row position.", {})],
         "size": 18, "space_after": 6},
        {"runs": "We predict just before a call: duration is excluded and unresolved groups stay out.", "size": 18},
    ], name="Dataset facts")
    notes(s, N[2])
    return s


def slide_3(prs, num):
    s = content_slide(prs, 2, num, "We split by time: train on the first 60%, tune on the next 20%, hold back the last 20%")
    y, h = 1.85, 1.65
    gap = 0.05
    total = CW - 2 * gap
    wt, wd, ws = total * 0.6, total * 0.2, total * 0.2
    box(s, LM, y, wt, h, fill=NAVY, radius=0.06, name="D2 train", paras=[
        {"runs": "Training", "size": 20, "bold": True, "color": WHITE, "space_after": 3},
        {"runs": "rows 0 to 24,711  ·  24,712 rows", "size": 16, "color": WHITE, "space_after": 3},
        {"runs": "4.81% yes", "size": 16, "color": WHITE}])
    box(s, LM + wt + gap, y, wd, h, fill=SLATE, radius=0.06, name="D2 development", paras=[
        {"runs": "Development", "size": 18, "bold": True, "space_after": 3},
        {"runs": "rows 24,712 to 32,949", "size": 14, "space_after": 3},
        {"runs": "8,238 rows", "size": 14, "space_after": 3},
        {"runs": "11.07% yes", "size": 14}])
    box(s, LM + wt + wd + 2 * gap, y, ws, h, fill=BG, line=NAVY, radius=0.06, dash=True, line_w=1.75,
        name="D2 reserved stream", paras=[
            {"runs": "Reserved stream", "size": 18, "bold": True, "space_after": 3},
            {"runs": "rows 32,950 to 41,187", "size": 14, "space_after": 3},
            {"runs": "8,238 rows", "size": 14}])
    # use labels under the bar
    ys = y + h + 0.12
    text(s, LM, ys, wt, 0.6, ["Fit preprocessing and the initial model (40 model columns)"], size=14, color=GREY,
         name="D2 use train")
    text(s, LM + wt + gap, ys, wd, 0.9, ["Compare models, tune thresholds"], size=14, color=GREY, name="D2 use dev")
    text(s, LM + wt + wd + 2 * gap, ys, ws, 0.9, ["Never used for fitting, tuning or selection"], size=14, color=GREY,
         name="D2 use stream")
    # 8 windows inside the stream segment
    xw = LM + wt + wd + 2 * gap
    ww = (ws - 7 * 0.04) / 8
    for i in range(8):
        box(s, xw + i * (ww + 0.04), y + h + 1.0, ww, 0.34, fill=NAVY, radius=0.25, name=f"D2 window {i + 1}")
    text(s, xw - 0.5, y + h + 1.4, ws + 0.5, 0.34, ["8 windows of about 1,030 rows"], size=14, color=GREY, align="r",
         name="D2 windows label")
    text(s, LM, 4.9, 8.0, 1.8, [
        {"runs": "Rows stay in their original order; nothing is shuffled.", "size": 18, "space_after": 8},
        {"runs": "The share of yes already rises from 4.81% to 11.07% between training and development.",
         "size": 18, "space_after": 8},
        {"runs": "Stream rows enter training only after their labels arrive, one window late.", "size": 18},
    ], name="Split facts")
    notes(s, N[3])
    return s


def slide_4(prs, num):
    s = content_slide(prs, 2, num, "Every model is weak, and adding economic features made every one worse")
    rows = [["Model", "PR-AUC, 10 baseline features", "PR-AUC, + 5 economic"],
            ["Logistic Regression", "0.179", "0.094"],
            ["Linear SVM", "0.162", "0.095"],
            ["Random Forest", "0.134", "0.116"],
            ["Decision Tree", "0.127", "0.104"]]
    fills = {(1, 0): None}
    below = {(1, 2), (2, 2), (4, 2)}   # below the random PR-AUC of 0.111
    for rc in below:
        fills[rc] = MIST
    bolds = {(1, 0): True, (2, 0): True, (1, 1): True}
    table(s, LM, 1.8, [3.0, 2.5, 2.1], [0.65, 0.6, 0.6, 0.6, 0.6], rows, size=18, col_align=["l", "c", "c"],
          fills=fills, bolds=bolds, name="Table II compact")
    box(s, LM, 5.0, 0.28, 0.28, fill=MIST, radius=0.2, name="legend swatch")
    text(s, LM + 0.4, 4.97, 7.0, 0.34, ["Below random guessing (PR-AUC 0.111)"], size=14, color=GREY, anchor="m",
         name="legend text")
    text(s, 8.7, 1.8, 3.93, 4.9, [
        {"runs": "Best: Logistic Regression, 0.179 vs. 0.111 for random. Our untuned midterm baseline "
                 "scored 0.173.", "size": 18, "space_after": 12},
        {"runs": "Economic indicators pushed three models below random. Their values fall far outside the "
                 "training range later on (not tested directly).", "size": 18, "space_after": 12},
        {"runs": [("Shortlisted: ", {"bold": True}), ("Logistic Regression and Linear SVM, both with balanced "
                  "class weights, on the 10 baseline features.", {})], "size": 18},
    ], name="Model facts")
    text(s, LM, 5.55, 7.6, 0.9, ["Development rows, 8,238 calls. Best of two configurations per model; "
                                 "bold = shortlisted."], size=14, color=GREY, name="Table note")
    notes(s, N[4])
    return s


def slide_5(prs, num):
    s = content_slide(prs, 2, num, "At a tuned threshold, Logistic Regression finds 352 of 912 subscribers")
    x0, y0 = LM + 1.45, 2.35
    cw, ch, g = 2.55, 1.55, 0.08
    for j, t in enumerate(("Predicted yes", "Predicted no")):
        text(s, x0 + j * (cw + g), y0 - 0.45, cw, 0.36, [[(t, {"bold": True})]], size=14, color=GREY, align="c",
             name="D3b col header")
    for i, t in enumerate(("Actual yes", "Actual no")):
        text(s, LM, y0 + i * (ch + g), 1.5, ch, [[(t, {"bold": True})]], size=14, color=GREY, anchor="m",
             name="D3b row header")
    cells = [
        (352, "found subscribers", NAVY, WHITE),
        (560, "missed subscribers", SLATE, NAVY),
        (1626, "wrong yes predictions", MIST, NAVY),
        (5700, "correct no predictions", WHITE, NAVY),
    ]
    for k, (n, lab, fill, fg) in enumerate(cells):
        i, j = divmod(k, 2)
        order = [(0, 0), (0, 1), (1, 0), (1, 1)][k]
        box(s, x0 + order[1] * (cw + g), y0 + order[0] * (ch + g), cw, ch, fill=fill, line=NAVY if fill == WHITE else None,
            radius=0.06, name=f"confusion {lab}", paras=[
                {"runs": f"{n:,}", "size": 32, "bold": True, "color": fg, "font": BODY, "space_after": 2},
                {"runs": lab, "size": 14, "color": fg}])
    text(s, 8.0, 1.85, 4.63, 4.8, [
        {"runs": "Midterm: a fixed 0.5 threshold predicted zero yes.", "size": 18, "space_after": 12},
        {"runs": "Now: the threshold is tuned for best F1, on development rows for model selection and on "
                 "the most recent labelled rows at every fit in the stream.", "size": 18, "space_after": 12},
        {"runs": "Precision 0.178, recall 0.386; 1,978 customers flagged in total.", "size": 18,
         "space_after": 12},
        {"runs": "These threshold-based numbers are optimistic: the threshold was tuned on the same rows.",
         "size": 18, "color": GREY},
    ], name="TA feedback text")
    text(s, LM, 5.75, 6.5, 0.5, ["Development rows, F1-tuned threshold; 912 subscribers in 8,238 rows."],
         size=14, color=GREY, name="Confusion caption")
    notes(s, N[5])
    return s


def slide_6(prs, num):
    s = content_slide(prs, 3, num, "PSI measures how far a window has moved from its reference; above 0.25 we retrain")
    # histogram sketch
    px, py, pw, ph = LM + 0.3, 2.2, 5.5, 2.4
    arrow(s, px, py + ph, px + pw, py + ph, color=NAVY, w=1.5, head=False, name="sketch axis")
    ref = [0.9, 0.75, 0.55, 0.35, 0.2]
    cur = [0.25, 0.4, 0.55, 0.8, 0.95]
    gw = pw / 5
    bw = 0.36
    for i in range(5):
        gx = px + i * gw + (gw - 2 * bw - 0.04) / 2
        hr, hc = ref[i] * (ph - 0.1), cur[i] * (ph - 0.1)
        box(s, gx, py + ph - hr, bw, hr, fill=SLATE, shape="rect", name=f"sketch ref {i + 1}")
        box(s, gx + bw + 0.04, py + ph - hc, bw, hc, fill=None, line=NAVY, line_w=2.25, shape="rect",
            name=f"sketch cur {i + 1}")
    text(s, px, py + ph + 0.05, pw, 0.34, ["Bins of one feature (illustration, not data)"], size=14, color=GREY,
         align="c", name="sketch axis label")
    box(s, px + 0.1, py - 0.3, 0.26, 0.26, fill=SLATE, shape="rect", name="legend ref")
    text(s, px + 0.45, py - 0.33, 2.2, 0.32, ["Reference share r"], size=14, color=NAVY, anchor="m", name="legend ref text")
    box(s, px + 2.7, py - 0.3, 0.26, 0.26, fill=None, line=NAVY, line_w=2.25, shape="rect", name="legend cur")
    text(s, px + 3.05, py - 0.33, 2.4, 0.32, ["Current share c"], size=14, color=NAVY, anchor="m", name="legend cur text")
    text(s, LM, 5.4, 6.4, 1.3, [
        {"runs": [("PSI = Σ (c − r) × ln(c / r)", {})], "size": 24, "font": HEAD, "space_after": 4},
        {"runs": "summed over bins; 10 reference quantile bins, empty bins floored at 1e-4", "size": 14,
         "color": GREY}], name="PSI formula")
    # right column: scale + lines
    sx, sy, sw = 7.35, 2.0, 5.28
    box(s, sx, sy, sw * 0.28, 0.5, fill=MIST, shape="rect", paras=["little shift"], size=14, name="scale low")
    box(s, sx + sw * 0.28, sy, sw * 0.32, 0.5, fill=SLATE, shape="rect", paras=["moderate"], size=14,
        name="scale mid")
    box(s, sx + sw * 0.6, sy, sw * 0.4, 0.5, fill=RED, shape="rect", paras=["major: retrain"], size=14,
        color=WHITE, bold=True, name="scale high")
    text(s, sx + sw * 0.28 - 0.3, sy + 0.55, 0.6, 0.3, ["0.1"], size=14, color=GREY, align="c", name="tick 0.1")
    text(s, sx + sw * 0.6 - 0.35, sy + 0.55, 0.7, 0.3, [[("0.25", {"bold": True})]], size=14, color=RED, align="c",
         name="tick 0.25")
    text(s, sx, 3.15, sw, 3.6, [
        {"runs": [("Trigger: ", {"bold": True}), ("retrain when any of the 10 model inputs has PSI > 0.25 "
                  "against the rows the current model was trained on.", {})], "size": 18, "space_after": 10},
        {"runs": [("KS statistic: ", {"bold": True}), ("largest gap between two cumulative distributions. "
                  "Used as an effect size only, never its p-value.", {})], "size": 18, "space_after": 10},
        {"runs": [("Null check: ", {"bold": True}), ("200 random samples of 1,030 training rows. Largest PSI "
                  "0.026, so the rule never fired.", {})], "size": 18},
    ], name="Drift text")
    notes(s, N[6])
    return s


def slide_7(prs, num):
    s = content_slide(prs, 3, num, "Four streams: one real, three controlled, each of 8 windows")
    scen = [
        ("Real replay", "last 20% of rows in original order; real change, no known change point", "real"),
        ("Stationary", "one fixed pool; any alarm is a false alarm", "none"),
        ("Sudden", "age-weighted sampling from window 5", "sudden"),
        ("Gradual", "same shift, growing from window 3 to full strength at window 7", "gradual"),
    ]
    y = 1.8
    bw, gap, x0 = 0.62, 0.1, 2.75
    levels = [0, 0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.0]

    def tint(f):
        a = [int(NAVY[i:i + 2], 16) for i in (0, 2, 4)]
        b = [int(BG[i:i + 2], 16) for i in (0, 2, 4)]
        return "".join(f"{int(round(b[k] + (a[k] - b[k]) * f)):02X}" for k in range(3))

    for name, desc, kind in scen:
        text(s, LM, y, 2.0, 0.55, [[(name, {"bold": True})]], size=18, anchor="m", name=f"D4b label {name}")
        for i in range(8):
            if kind == "real":
                fill, fg, line = SLATE, NAVY, None
            elif kind == "none":
                fill, fg, line = BG, NAVY, NAVY
            elif kind == "sudden":
                shifted = i >= 4
                fill, fg, line = (NAVY, WHITE, None) if shifted else (BG, NAVY, NAVY)
            else:
                f = levels[i]
                fill, fg, line = (tint(f), WHITE if f >= 0.5 else NAVY, NAVY if f == 0 else None)
            box(s, x0 + i * (bw + gap), y, bw, 0.55, fill=fill, line=line, radius=0.2, paras=[str(i + 1)], size=14,
                color=fg, name=f"D4b {name} window {i + 1}")
        text(s, 8.6, y - 0.02, 4.03, 0.62, [desc], size=14, color=NAVY, anchor="m", name=f"D4b desc {name}")
        y += 0.95
    text(s, LM, 5.65, CW, 1.1, [
        {"runs": "Synthetic shift: rows are drawn with weight exp(z) of standardized age, so older customers "
                 "appear more often. Whole rows are resampled, so each customer's outcome given their "
                 "features is unchanged.", "size": 18, "space_after": 4},
        {"runs": "Shading = shift strength (schematic).", "size": 14, "color": GREY},
    ], name="Scenario facts")
    notes(s, N[7])
    return s


def slide_8(prs, num):
    s = content_slide(prs, 4, num, "One shared loop; the strategies differ only in when they retrain")
    x0, colw = 2.9, 1.21
    # window header
    for i in range(8):
        box(s, x0 + i * colw + 0.06, 1.7, colw - 0.12, 0.42, fill=WHITE, line=NAVY, radius=0.2,
            paras=[f"Window {i + 1}" if False else str(i + 1)], size=14, name=f"D4 window {i + 1}")
    text(s, LM, 1.7, 2.0, 0.42, [[("Stream window", {"bold": True})]], size=14, color=GREY, anchor="m",
         name="D4 header label")
    # label delay arrow: labels of window 4 arrive after window 5 is scored
    xa, xb = x0 + 3 * colw + colw / 2, x0 + 5 * colw
    arrow(s, xa, 2.2, xa, 2.5, color=NAVY, w=1.5, head=False, name="D4 delay stem")
    arrow(s, xa, 2.5, xb, 2.5, color=NAVY, w=1.75, head=True, name="D4 delay arrow")
    text(s, x0, 2.58, 9.7, 0.34, ["Label delay: labels of window i − 1 arrive after window i is scored "
                                  "(drawn for i = 5)"], size=14, color=GREY, name="D4 delay caption")
    lanes = [("Drift alarm", 3.25), ("Static", 3.9), ("Periodic", 4.55), ("Drift-triggered", 5.2)]
    for name, y in lanes:
        arrow(s, x0, y + 0.21, x0 + 8 * colw, y + 0.21, color=MIST, w=1.5, head=False, name=f"D4 lane {name}")
        if name == "Drift alarm":
            text(s, LM, y, 2.1, 0.42, [[("Alarm: PSI > 0.25", {"bold": True})]], size=14, color=RED, anchor="m",
                 name="D4 label alarm")
            for i in range(8):
                box(s, x0 + i * colw + colw / 2 - 0.15, y + 0.06, 0.3, 0.3, fill=RED, shape="tri",
                    name=f"D4 alarm {i + 1}")
        else:
            chip(s, LM, y, 2.0, 0.42, name)
    box(s, x0 + 4 * colw - 0.75, 3.9 + 0.06, 1.5, 0.3, fill=BG, paras=["never retrains"], size=14, color=GREY,
        name="D4 static note", shape="rect")
    for i in (3, 5, 7):
        bx = x0 + (i - 1) * colw
        box(s, bx - 0.14, 4.55 + 0.07, 0.28, 0.28, fill=PERIODIC, line=NAVY, line_w=1.25, shape="oval",
            name=f"D4 periodic retrain before {i}")
    for i in range(3, 9):
        bx = x0 + (i - 1) * colw
        box(s, bx - 0.14, 5.2 + 0.07, 0.28, 0.28, fill=DRIFT, line=NAVY, line_w=1.25, shape="oval",
            name=f"D4 drift retrain before {i}")
    box(s, LM + 0.05, 5.82, 0.24, 0.24, fill=WHITE, line=NAVY, shape="oval", name="D4 legend dot")
    text(s, LM + 0.4, 5.78, 5.5, 0.32, ["= retrain before this window"], size=14, color=GREY, anchor="m",
         name="D4 legend")
    text(s, 6.4, 5.78, 6.2, 0.32, ["No stream labels exist before window 3: no earlier retrain."],
         size=14, color=GREY, anchor="m", name="D4 note labels")
    text(s, LM, 6.2, CW, 0.65, [
        {"runs": "Real replay: periodic retrains 3 times, drift-triggered 6 times, static never. All three use "
                 "the same stream, model, features, seeds and threshold rule.", "size": 16}], name="Strategy facts")
    notes(s, N[8])
    return s


def slide_9(prs, num):
    s = content_slide(prs, 4, num, "The settings were fixed before the run and not tuned on the stream")
    rows = [["", "Setting", "Value"],
            ["", "Stream windows", "8 windows of about 1,030 rows"],
            ["", "Label delay", "1 window: labels of window i − 1 arrive after window i is scored"],
            ["", "Retraining data", "Expanding: all labelled rows so far"],
            ["", "Periodic interval", "Every 2 windows (retrains before windows 3, 5, 7)"],
            ["", "Drift trigger", "Any model input with PSI > 0.25 vs. the current training rows"],
            ["", "Monitored only", "Five economic indicators (logged, never trigger)"],
            ["", "Threshold rule", "Best F1 on the most recent 1,030 labelled rows, re-tuned at every fit"],
            ["", "Models, features", "Logistic Regression, Linear SVM (balanced); 10 baseline features"],
            ["", "Seeds", "42, 43, 44"]]
    fills = {(4, 0): PERIODIC, (5, 0): DRIFT}
    table(s, LM, 1.7, [0.22, 2.7, 9.0], [0.4] + [0.43] * 9, rows, size=16, fills=fills, bolds={
        (r, 1): True for r in range(1, 10)}, name="Table V")
    text(s, LM, 6.15, CW, 0.7, [
        {"runs": "4 scenarios × 3 strategies × 2 models × 3 seeds × 8 windows = 576 window evaluations.",
         "size": 16}], name="Settings fact")
    notes(s, N[9])
    return s


def slide_10(prs, num):
    s = content_slide(prs, 5, num, "Logistic Regression performed alike under all three strategies; retraining helped only the weaker SVM")
    pic, w, h = picture(s, "16_real_replay_lift.png", LM, 1.7, w=9.6, crop=(0, 0, 2139, 635),
                        alt="Lift per window for static, periodic and drift-triggered retraining, Logistic Regression "
                            "and Linear SVM, real replay")
    # native legend in the free column to the right of the figure
    lx = 10.95
    arrow(s, lx, 2.02, lx + 0.4, 2.02, color=SLATE, w=1.75, dash=True, head=False, name="legend random")
    text(s, lx + 0.5, 1.85, 1.2, 0.34, ["Random"], size=14, anchor="m", name="legend random text")
    for k, n in enumerate(("Static", "Periodic", "Drift-triggered")):
        chip(s, lx, 2.3 + k * 0.42, 1.68, 0.34, n)
    text(s, lx, 3.62, 1.7, 0.7, ["Star in figure = retrained"], size=14, color=GREY, name="legend star")
    # big numbers: Arial bold so that "0" is not read as "o"
    by = 4.72
    text(s, LM, by, 4.0, 0.3, [[("Logistic Regression", {"bold": True})]], size=14, color=GREY, name="callout LR label")
    x = LM
    for n, val in (("Static", "0.399"), ("Periodic", "0.400"), ("Drift-triggered", "0.400")):
        box(s, x, by + 0.38, 0.12, 0.6, fill=STRAT[n], shape="rect", name=f"callout bar {n}")
        text(s, x + 0.2, by + 0.34, 1.35, 0.68, [val], size=32, bold=True, anchor="m", name=f"callout LR {n}")
        x += 1.6
    text(s, LM + 4.85, by + 0.38, 1.7, 0.6, ["random 0.308"], size=18, color=GREY, anchor="m", name="callout random")
    sx = 7.55
    text(s, sx, by, 4.0, 0.3, [[("Linear SVM", {"bold": True})]], size=14, color=GREY, name="callout SVM label")
    box(s, sx, by + 0.38, 0.12, 0.6, fill=STATIC, shape="rect", name="callout bar svm static")
    text(s, sx + 0.2, by + 0.34, 1.2, 0.68, ["0.361"], size=32, bold=True, anchor="m", name="callout SVM static")
    box(s, sx + 1.6, by + 0.38, 0.12, 0.6, fill=PERIODIC, shape="rect", name="callout bar svm periodic")
    text(s, sx + 1.8, by + 0.34, 1.2, 0.68, ["0.400"], size=32, bold=True, anchor="m", name="callout SVM periodic")
    box(s, sx + 3.2, by + 0.38, 0.12, 0.6, fill=DRIFT, shape="rect", name="callout bar svm drift")
    text(s, sx + 3.4, by + 0.34, 1.2, 0.68, ["0.398"], size=32, bold=True, anchor="m", name="callout SVM drift")
    text(s, LM, 5.85, CW, 0.95, [
        {"runs": "Mean PR-AUC over 8 real windows. SVM gain +0.039 (95% bootstrap interval +0.027 to +0.052): "
                 "one deterministic stream, and the static SVM started weaker. Drift-triggered retrained 6 times, "
                 "periodic 3. The stream's random baseline (0.308) is higher than on development rows (0.111) "
                 "because the share of yes rises over time.", "size": 16}], name="Result facts")
    notes(s, N[10])
    return s


def slide_11(prs, num):
    s = content_slide(prs, 5, num, "The drift alarm fired in every real window, yet worked in the synthetic scenarios")
    pic, w, h = picture(s, "18_alerts_vs_static_performance.png", LM, 1.7, w=9.0, crop=(0, 0, 2147, 965),
                        alt="Largest PSI per window (top) and static model lift (bottom) for the real replay and "
                            "three synthetic scenarios")
    text(s, LM, 1.7 + h + 0.08, 9.0, 0.7, [
        "Red dashed line = PSI 0.25 alert threshold; dotted line = first shifted window. "
        "Top row: largest PSI of the model inputs (log scale). Bottom row: static model lift."],
        size=14, color=GREY, name="Fig. 6 caption")
    cx = 10.05
    items = [("8 of 8", "real windows raised the alarm, starting with window 1", RED),
             ("0", "false alarms in the synthetic scenarios", NAVY),
             ("0 and 2", "windows of delay for the sudden and gradual shifts", NAVY)]
    y = 1.7
    for big, small, col in items:
        text(s, cx, y, 2.6, 0.62, [big], size=32, bold=True, color=col, name="alarm callout")
        text(s, cx, y + 0.62, 2.6, 0.85, [small], size=14, color=NAVY, name="alarm callout text")
        y += 1.55
    notes(s, N[11])
    return s


def slide_12(prs, num):
    s = content_slide(prs, 5, num, "PR-AUC rose with the share of yes, and recall was highest after a successful earlier campaign")
    pic1, w1, h1 = picture(s, "19_real_replay_yes_share_vs_pr_auc.png", LM, 1.75, h=3.15, crop=(0, 0, 735, 625),
                           alt="Share of yes per window as bars and static PR-AUC as a line, real replay")
    pic2, w2, h2 = picture(s, "22_error_analysis_recall_by_group.png", 6.85, 1.7, h=3.3, crop=(1125, 0, 1585, 725),
                           alt="Recall of static Logistic Regression by previous outcome (success, nonexistent, failure)")
    text(s, 6.85 + w2 + 0.3, 2.2, 12.63 - (6.85 + w2 + 0.3), 2.2, [
        {"runs": "Dashed line = overall recall (0.588): 1,493 of 2,540 subscribers caught.", "size": 14,
         "color": GREY, "space_after": 8},
        {"runs": "n = subscribers in each group. 'Nonexistent' means no previous contact.", "size": 14,
         "color": GREY}], name="Fig. 9 caption")
    text(s, LM, 5.1, 5.8, 1.7, [
        {"runs": [("A moving baseline. ", {"bold": True}), ("Share of yes: 7.3% to 54.2% (window 1 to 7). Static "
                  "PR-AUC: 0.120 to 0.671. About 85% of that rise (0.469 of 0.551) corresponds numerically "
                  "to the baseline's rise; lift moved only 0.047 to 0.130.", {})], "size": 16}],
         name="Moving baseline text")
    text(s, 6.85, 5.1, 5.78, 1.7, [
        {"runs": [("Error analysis. ", {"bold": True}), ("Static Logistic Regression caught 99.5% of subscribers "
                  "after a previous success (827 of 831), 22.3% after a failure, 45.5% with no previous contact. "
                  "Associated with, not feature importance.", {})], "size": 16}], name="Error analysis text")
    notes(s, N[12])
    return s


def slide_13(prs, num):
    s = content_slide(prs, 5, num, "We found and fixed our own flaw: rows used to retrain were also being scored")
    # v1 (left): one pool feeds both; overlap = same rows in both bars
    lx, rx = LM, 6.95
    text(s, lx, 1.6, 5.9, 0.34, [[("Before (v1): one shared pool", {"bold": True})]], size=16, name="D5 v1 title")
    box(s, lx, 2.0, 5.9, 0.45, fill=MIST, line=NAVY, radius=0.1, paras=["one pool of about 4,900 training rows"],
        size=14, name="D5 v1 pool")
    arrow(s, lx + 1.7, 2.47, lx + 1.7, 2.72, name="D5 v1 arrow a")
    arrow(s, lx + 4.6, 2.47, lx + 4.6, 2.72, name="D5 v1 arrow b")
    box(s, lx, 2.75, 3.5, 0.5, fill=WHITE, line=NAVY, shape="rect", paras=["Scored window"], size=14,
        name="D5 v1 scored")
    box(s, lx + 3.5, 2.75, 2.4, 0.5, fill=NAVY, line=NAVY, shape="rect", paras=["shared rows"], size=14,
        color=WHITE, name="D5 v1 shared scored")
    box(s, lx, 3.3, 3.5, 0.5, fill=WHITE, line=NAVY, shape="rect", paras=["Retraining history"], size=14,
        name="D5 v1 history")
    box(s, lx + 3.5, 3.3, 2.4, 0.5, fill=NAVY, line=NAVY, shape="rect", paras=["shared rows"], size=14,
        color=WHITE, name="D5 v1 shared history")
    text(s, lx, 3.88, 5.9, 0.6, ["Seed 42: 18% of rows scored in window 3 were already in the history; "
                                 "71 to 80% by window 8."], size=14, color=NAVY, name="D5 v1 numbers")
    # v2 (right)
    text(s, rx, 1.6, 5.7, 0.34, [[("After (v2): three disjoint pools", {"bold": True})]], size=16, name="D5 v2 title")
    t = 5.68 - 0.1
    xs0 = rx
    box(s, xs0, 2.0, t * 0.6, 0.62, fill=NAVY, radius=0.1, paras=["Fit 60%"], size=14, color=WHITE, name="D5 v2 fit")
    xs1 = rx + t * 0.6 + 0.05
    box(s, xs1, 2.0, t * 0.2, 0.62, fill=SLATE, radius=0.1, paras=["Score", "20%"], size=14, margin=0.02,
        name="D5 v2 score")
    xs2 = rx + t * 0.8 + 0.1
    box(s, xs2, 2.0, t * 0.2, 0.62, fill=MIST, line=NAVY, radius=0.1, paras=["History", "20%"], size=14,
        margin=0.02, name="D5 v2 history")
    bx1, bx2 = rx + 1.6, rx + 3.75
    arrow(s, xs1 + t * 0.1, 2.64, bx1 + 0.95, 2.82, name="D5 v2 arrow a")
    arrow(s, xs2 + t * 0.1, 2.64, bx2 + 0.95, 2.82, name="D5 v2 arrow b")
    box(s, bx1, 2.85, 1.9, 0.5, fill=WHITE, line=NAVY, radius=0.1, paras=["Scored window"], size=14,
        name="D5 v2 scored")
    box(s, bx2, 2.85, 1.9, 0.5, fill=WHITE, line=NAVY, radius=0.1, paras=["Retraining history"], size=14,
        name="D5 v2 hist box", margin=0.03)
    text(s, rx, 3.88, 5.7, 0.6, ["No overlap; a unit test checks that no scored row is ever in a training set."],
         size=14, color=NAVY, name="D5 v2 numbers")
    # table VIII compact
    rows = [["Periodic − static, Logistic Regression", "v1", "v2"],
            ["Stationary", "+0.0020", "+0.0010"],
            ["Sudden", "+0.0054", "+0.0003"],
            ["Gradual", "+0.0040", "+0.0017"]]
    table(s, LM, 4.65, [3.9, 1.1, 1.1], [0.45, 0.42, 0.42, 0.42], rows, size=16, col_align=["l", "c", "c"],
          bolds={(2, 1): True, (2, 2): True, (3, 1): True, (3, 2): True}, name="Table VIII compact")
    text(s, 6.95, 4.65, 5.68, 2.1, [
        {"runs": [("Caveat: ", {"bold": True}), ("v1 and v2 differ in more than one factor (v2 also fits the initial "
                  "model on 60% instead of 80% of the training rows, with different draws). The change is "
                  "consistent with row reuse inflating the early result, but does not isolate it.", {})],
         "size": 16}], name="Caveat")
    text(s, LM, 6.45, 6.9, 0.35, ["Real-replay results are identical in both versions."], size=14, color=GREY,
         name="v1 v2 note")
    notes(s, N[13])
    return s


def slide_14(prs, num):
    s = content_slide(prs, 5, num, "In deployment: retrain on a schedule and log PSI for human review")
    steps = ["Score the call list", "Record outcomes", "Add labels after the delay", "Retrain on a schedule",
             "Log PSI for human review"]
    bw = 2.15
    gap = (CW - 5 * bw) / 4
    y = 1.85
    for i, t in enumerate(steps):
        x = LM + i * (bw + gap)
        if i == 3:
            fill, line, fg = PERIODIC, NAVY, NAVY
        elif i == 4:
            fill, line, fg = WHITE, RED, NAVY
        else:
            fill, line, fg = WHITE, NAVY, NAVY
        box(s, x, y, bw, 1.0, fill=fill, line=line, line_w=2.0 if i == 4 else 1.25, paras=[t], size=14, color=fg,
            name=f"D6 step {i + 1}")
        if i < 4:
            arrow(s, x + bw + 0.03, y + 0.5, x + bw + gap - 0.03, y + 0.5, name=f"D6 arrow {i + 1}")
    # loop back
    xl, xr = LM + bw / 2, LM + 3 * (bw + gap) + bw / 2
    arrow(s, xr, y + 1.0, xr, y + 1.35, head=False, name="D6 loop down")
    arrow(s, xr, y + 1.35, xl, y + 1.35, head=False, name="D6 loop back")
    arrow(s, xl, y + 1.35, xl, y + 1.03, name="D6 loop up")
    text(s, xl + 0.3, y + 1.4, 7.0, 0.34, ["Repeat before each campaign"], size=14, color=GREY, name="D6 loop caption")
    x4 = LM + 4 * (bw + gap)
    text(s, x4 - 0.6, y + 1.08, bw + 0.6, 0.62, ["alerts are logged, not acted on automatically"], size=14,
         color=GREY, align="r", name="D6 note")
    # limitations
    text(s, LM, 4.25, CW, 0.4, [[("Limitations", {"bold": True})]], size=14, color=GREY, name="Limitations label")
    text(s, LM, 4.7, 5.8, 2.0, [
        {"runs": "One real stream: the three seeds give identical real-replay results, so the SVM gain is one result.",
         "size": 16, "space_after": 8},
        {"runs": "Synthetic models sit close to random, so there was little performance to lose.", "size": 16},
    ], name="Limitations left")
    text(s, 6.85, 4.7, 5.78, 2.0, [
        {"runs": "We did not test concept drift; the availability of the contact and economic features is "
                 "unresolved.", "size": 16, "space_after": 8},
        {"runs": "Bootstrap intervals reflect within-window sampling only; the cross-validation check is a "
                 "small-sample diagnostic.", "size": 16},
    ], name="Limitations right")
    notes(s, N[14])
    return s


def slide_15(prs, num):
    s = new_slide(prs, dark=True)
    text(s, LM, 0.75, 11.9, 2.4,
         ["Detecting data drift does not automatically mean model performance has deteriorated, or that "
          "retraining will help."], size=32, color=WHITE, font=HEAD, name="Conclusion")
    # visual: retrains vs PR-AUC (logistic regression, real replay)
    text(s, LM, 3.3, 7.9, 0.32, [[("Real replay, Logistic Regression: retrains and mean PR-AUC", {})]], size=14,
         color=SLATE, name="Conclusion visual title")
    rows = [("Static", 0, "0.399"), ("Periodic", 3, "0.400"), ("Drift-triggered", 6, "0.400")]
    y = 3.8
    for n, k, v in rows:
        chip(s, LM, y, 2.0, 0.42, n)
        bw = max(0.42, k * 0.45)
        box(s, LM + 2.2, y, bw, 0.42, fill=STRAT[n], radius=0.2, paras=[str(k)], size=14, color=STRAT_TEXT[n],
            bold=True, name=f"conclusion bar {n}")
        text(s, LM + 2.2 + bw + 0.25, y, 2.1, 0.42, [[(f"PR-AUC {v}", {})]], size=16, color=WHITE, anchor="m",
             name=f"conclusion pr-auc {n}")
        y += 0.58
    text(s, 8.7, 3.8, 3.93, 1.9, [
        {"runs": "Drift-triggered matched periodic PR-AUC with twice the retrains.", "size": 18, "color": WHITE, "space_after": 8},
        {"runs": "Retraining helped only the weaker Linear SVM, in one stream.", "size": 18, "color": WHITE},
    ], name="Conclusion takeaways")
    text(s, LM, 6.05, 11.9, 0.5, [[("Code, results and report:  ", {"color": SLATE}),
                                   ("https://github.com/UdayPate/ML-drift-project", {"color": WHITE, "bold": True})]],
         size=20, name="Repo link")
    notes(s, N[15])
    return s


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = I(SW), I(SH)
    n = 0
    order = [("t", None)]
    seq = [
        slide_title, lambda p, k: slide_1(p, k),
        lambda p, k: slide_divider(p, 2, k), slide_2, slide_3, slide_4, slide_5,
        lambda p, k: slide_divider(p, 3, k), slide_6, slide_7,
        lambda p, k: slide_divider(p, 4, k), slide_8, slide_9,
        lambda p, k: slide_divider(p, 5, k), slide_10, slide_11, slide_12, slide_13, slide_14, slide_15,
    ]
    for i, fn in enumerate(seq, start=1):
        if fn is slide_title:
            fn(prs)
        else:
            fn(prs, i)
    prs.core_properties.title = "Evaluating Classical Machine Learning Robustness Under Data Drift"
    prs.core_properties.author = "Uday Patel, Tanya Shah, Rutuja Saste, Himja Patel"
    prs.save(OUT)
    print("saved", OUT, "slides:", len(prs.slides))


if __name__ == "__main__":
    main()
