#!/usr/bin/env python3
"""Approximate PNG preview + layout checks for DATA245_Final_Presentation.pptx.

Why this exists: no PowerPoint/LibreOffice is installed in the build environment. This script
re-draws the SAVED .pptx (shapes, text, tables, cropped pictures) with PIL using the real Georgia
and Arial font files, wraps text the way PowerPoint would, and reports:
  * text that does not fit its box (or table row), words wider than their box
  * any text run smaller than 14 pt
  * content shapes that reach into the stream-strip zone
It is a close approximation, not a pixel-exact PowerPoint render: open the .pptx in PowerPoint or
Google Slides for a final look.

Usage: python render_preview.py [pptx] [outdir]      (needs python-pptx and Pillow)
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
PPTX = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "DATA245_Final_Presentation.pptx"
OUTDIR = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "preview"
DPI = 150
EMU = 914400
FONT_DIR = Path("/mnt/c/Windows/Fonts")
FILES = {("Arial", 0, 0): "arial.ttf", ("Arial", 1, 0): "arialbd.ttf", ("Arial", 0, 1): "ariali.ttf",
         ("Arial", 1, 1): "arialbi.ttf", ("Georgia", 0, 0): "georgia.ttf", ("Georgia", 1, 0): "georgiab.ttf",
         ("Georgia", 0, 1): "georgiai.ttf", ("Georgia", 1, 1): "georgiaz.ttf"}
LINE_FACTOR = 1.2          # conservative line height (PowerPoint uses ~1.15-1.2 x font size)
STRIP_TOP = 6.86           # inches; content must stay above this on content slides
_cache = {}


def font(name, size_pt, bold, italic):
    key = (name if name in ("Arial", "Georgia") else "Arial", int(bool(bold)), int(bool(italic)), round(size_pt, 2))
    if key not in _cache:
        f = FILES[key[:3]]
        _cache[key] = ImageFont.truetype(str(FONT_DIR / f), int(round(size_pt * DPI / 72)))
    return _cache[key]


def px(v_emu):
    return v_emu / EMU * DPI


def hexrgb(h, default=(0, 0, 0)):
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) if h else default


def run_style(run, default_size=18):
    f = run.font
    size = f.size.pt if f.size else default_size
    color = None
    try:
        color = str(f.color.rgb)
    except Exception:
        pass
    return dict(name=f.name or "Arial", size=size, bold=bool(f.bold), italic=bool(f.italic), color=color)


def layout_paragraphs(tf, width_px):
    """Return list of lines [(words[(text, style)], line_h_px, align)] and total height px, plus issues."""
    lines, issues = [], []
    total = 0.0
    for par in tf.paragraphs:
        runs = [(r.text, run_style(r)) for r in par.runs if r.text != ""]
        align = {1: "l", 2: "c", 3: "r"}.get(par.alignment, "l") if par.alignment is not None else "l"
        sa = (par.space_after.pt if par.space_after is not None else 0) * DPI / 72
        sb = (par.space_before.pt if par.space_before is not None else 0) * DPI / 72
        if not runs:
            lines.append(([], 14 * LINE_FACTOR * DPI / 72, align))
            total += 14 * LINE_FACTOR * DPI / 72 + sa
            continue
        # tokens: split on spaces, keep style
        tokens = []
        for text, st in runs:
            parts = text.split(" ")
            for k, w in enumerate(parts):
                tokens.append((w + (" " if k < len(parts) - 1 else ""), st))
        cur, cur_w, max_pt = [], 0.0, 0
        out = []

        def flush():
            nonlocal cur, cur_w, max_pt
            h = max_pt * LINE_FACTOR * DPI / 72 if cur else 14 * LINE_FACTOR * DPI / 72
            out.append((cur, h, align))
            cur, cur_w, max_pt = [], 0.0, 0

        for w, st in tokens:
            f = font(st["name"], st["size"], st["bold"], st["italic"])
            ww = f.getlength(w)
            if ww > width_px + 1 and w.strip():
                issues.append(f"word '{w.strip()}' ({st['size']}pt) wider than its box")
            if cur and cur_w + f.getlength(w.rstrip()) > width_px + 0.5:
                flush()
            cur.append((w, st))
            cur_w += ww
            max_pt = max(max_pt, st["size"])
        flush()
        lines.extend(out)
        total += sb + sum(l[1] for l in out) + sa
    return lines, total, issues


def draw_text(draw, tf, x, y, w, h, margins, anchor, issues, label):
    ml, mt, mr, mb = margins
    inner_w = w - ml - mr
    lines, total, iss = layout_paragraphs(tf, inner_w)
    for i in iss:
        issues.append(f"{label}: {i}")
    inner_h = h - mt - mb
    if total > inner_h + 0.02 * DPI:
        issues.append(f"{label}: text needs {total / DPI:.2f} in but box is {inner_h / DPI:.2f} in")
    if anchor == "m":
        cy = y + mt + (inner_h - total) / 2
    elif anchor == "b":
        cy = y + mt + inner_h - total
    else:
        cy = y + mt
    # replay paragraphs to draw (recompute spacing the same way)
    idx = 0
    for par in tf.paragraphs:
        sa = (par.space_after.pt if par.space_after is not None else 0) * DPI / 72
        sb = (par.space_before.pt if par.space_before is not None else 0) * DPI / 72
        cy += sb
        # count lines belonging to this paragraph: re-layout this paragraph alone
        class _TF:  # minimal wrapper to layout a single paragraph
            paragraphs = [par]
        plines, ptotal, _ = layout_paragraphs(_TF, inner_w)
        for words, lh, align in plines:
            lw = sum(font(st["name"], st["size"], st["bold"], st["italic"]).getlength(t) for t, st in words)
            tw = sum(font(st["name"], st["size"], st["bold"], st["italic"]).getlength(t.rstrip()) for t, st in words)
            if align == "c":
                cx = x + ml + (inner_w - tw) / 2
            elif align == "r":
                cx = x + ml + inner_w - tw
            else:
                cx = x + ml
            maxsz = max((st["size"] for _, st in words), default=14)
            base = cy + lh - (lh - maxsz * DPI / 72) * 0.35
            for t, st in words:
                f = font(st["name"], st["size"], st["bold"], st["italic"])
                draw.text((cx, base), t.rstrip(), font=f, fill=hexrgb(st["color"], (0, 0, 0)), anchor="ls")
                cx += f.getlength(t)
            cy += lh
        cy += sa
    return total


def shape_fill_line(shape):
    fill = line = None
    lw = 1
    try:
        if shape.fill.type == 1:
            fill = str(shape.fill.fore_color.rgb)
    except Exception:
        pass
    try:
        if shape.line.fill.type == 1:
            line = str(shape.line.color.rgb)
            lw = shape.line.width.pt if shape.line.width else 1
    except Exception:
        pass
    dashed = shape._element.find(".//" + qn("a:prstDash")) is not None
    return fill, line, lw, dashed


def draw_dashed_rect(draw, box, color, width, radius=0):
    x0, y0, x1, y1 = box
    dash, gap = 12, 8
    for (a, b, c, d) in ((x0, y0, x1, y0), (x0, y1, x1, y1), (x0, y0, x0, y1), (x1, y0, x1, y1)):
        L = max(abs(c - a), abs(d - b))
        n = int(L // (dash + gap)) + 1
        for k in range(n):
            s0 = k * (dash + gap)
            s1 = min(s0 + dash, L)
            if L == 0:
                continue
            p0 = (a + (c - a) * s0 / L, b + (d - b) * s0 / L)
            p1 = (a + (c - a) * s1 / L, b + (d - b) * s1 / L)
            draw.line([p0, p1], fill=color, width=width)


def render_slide(slide, idx, issues):
    W, H = int(13.333 * DPI), int(7.5 * DPI)
    bg = "F7F5F0"
    try:
        bg = str(slide.background.fill.fore_color.rgb)
    except Exception:
        pass
    img = Image.new("RGB", (W, H), hexrgb(bg))
    draw = ImageDraw.Draw(img)
    dark = bg.upper() == "14213D"
    for shape in slide.shapes:
        x, y, w, h = px(shape.left), px(shape.top), px(shape.width), px(shape.height)
        label = f"slide {idx} '{shape.name}'"
        is_strip = shape.name.startswith("strip")
        if not dark and not is_strip and (shape.top + shape.height) / EMU > STRIP_TOP and shape.shape_type != MSO_SHAPE_TYPE.LINE:
            issues.append(f"{label}: bottom edge {(shape.top + shape.height) / EMU:.2f} in reaches the stream strip")
        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
            with Image.open(__import__("io").BytesIO(shape.image.blob)) as im:
                im = im.convert("RGB")
                Wi, Hi = im.size
                box = (int(Wi * shape.crop_left), int(Hi * shape.crop_top), int(Wi * (1 - shape.crop_right)),
                       int(Hi * (1 - shape.crop_bottom)))
                crop = im.crop(box).resize((max(1, int(w)), max(1, int(h))), Image.LANCZOS)
            img.paste(crop, (int(x), int(y)))
            continue
        if shape.shape_type == MSO_SHAPE_TYPE.LINE or shape._element.tag.endswith("cxnSp"):
            ln = shape._element.find(".//" + qn("a:ln"))
            col = "000000"
            wd = 2
            if ln is not None:
                c = ln.find(".//" + qn("a:srgbClr"))
                col = c.get("val") if c is not None else col
                wd = int(int(ln.get("w", "19050")) / 12700 * DPI / 72) or 1
            bx, by = (shape.begin_x, shape.begin_y)
            ex, ey = (shape.end_x, shape.end_y)
            p0, p1 = (px(bx), px(by)), (px(ex), px(ey))
            if ln is not None and ln.find(qn("a:prstDash")) is not None:
                L = ((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2) ** 0.5
                n = int(L // 20) + 1
                for k in range(n):
                    a = k * 20 / L
                    b = min((k * 20 + 12) / L, 1)
                    draw.line([(p0[0] + (p1[0] - p0[0]) * a, p0[1] + (p1[1] - p0[1]) * a),
                               (p0[0] + (p1[0] - p0[0]) * b, p0[1] + (p1[1] - p0[1]) * b)], fill=hexrgb(col), width=max(wd, 1))
            else:
                draw.line([p0, p1], fill=hexrgb(col), width=max(wd, 1))
            if ln is not None and ln.find(qn("a:tailEnd")) is not None:
                import math
                ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
                L = 13
                pts = [p1, (p1[0] - L * math.cos(ang - 0.4), p1[1] - L * math.sin(ang - 0.4)),
                       (p1[0] - L * math.cos(ang + 0.4), p1[1] - L * math.sin(ang + 0.4))]
                draw.polygon(pts, fill=hexrgb(col))
            continue
        if shape.has_table if hasattr(shape, "has_table") else False:
            draw_table(draw, shape, idx, issues)
            continue
        # autoshape / textbox
        fill, line, lw, dashed = shape_fill_line(shape)
        ast = None
        try:
            ast = str(shape.auto_shape_type)
        except Exception:
            ast = None
        bbox = [x, y, x + w, y + h]
        lwp = max(1, int(lw * DPI / 72))
        if ast and "ROUNDED" in ast:
            adj = shape.adjustments[0] if len(shape.adjustments) else 0.16667
            r = adj * min(w, h)
            if fill:
                draw.rounded_rectangle(bbox, radius=r, fill=hexrgb(fill))
            if line and not dashed:
                draw.rounded_rectangle(bbox, radius=r, outline=hexrgb(line), width=lwp)
            elif line:
                draw_dashed_rect(draw, bbox, hexrgb(line), lwp)
        elif ast and "OVAL" in ast:
            if fill:
                draw.ellipse(bbox, fill=hexrgb(fill))
            if line:
                draw.ellipse(bbox, outline=hexrgb(line), width=lwp)
        elif ast and "TRIANGLE" in ast:
            pts = [(x + w / 2, y), (x + w, y + h), (x, y + h)]
            if fill:
                draw.polygon(pts, fill=hexrgb(fill))
            if line:
                draw.polygon(pts, outline=hexrgb(line))
        elif ast and "DIAMOND" in ast:
            pts = [(x + w / 2, y), (x + w, y + h / 2), (x + w / 2, y + h), (x, y + h / 2)]
            if fill:
                draw.polygon(pts, fill=hexrgb(fill))
            if line:
                draw.polygon(pts, outline=hexrgb(line))
        else:
            if fill:
                draw.rectangle(bbox, fill=hexrgb(fill))
            if line and not dashed:
                draw.rectangle(bbox, outline=hexrgb(line), width=lwp)
            elif line:
                draw_dashed_rect(draw, bbox, hexrgb(line), lwp)
        if shape.has_text_frame and shape.text_frame.text.strip():
            tf = shape.text_frame
            m = (px(tf.margin_left), px(tf.margin_top), px(tf.margin_right), px(tf.margin_bottom))
            anchor = {1: "t", 3: "m", 4: "b"}.get(int(tf.vertical_anchor), "t") if tf.vertical_anchor is not None else "t"
            draw_text(draw, tf, x, y, w, h, m, anchor, issues, label)
    return img


def draw_table(draw, shape, idx, issues):
    tbl = shape.table
    x0, y0 = px(shape.left), px(shape.top)
    ys = y0
    for r, row in enumerate(tbl.rows):
        rh = px(row.height)
        need_h = rh
        xs = x0
        for c, col in enumerate(tbl.columns):
            cw = px(col.width)
            cell = tbl.cell(r, c)
            tcPr = cell._tc.tcPr
            fill = None
            if cell.fill.type == 1:
                fill = str(cell.fill.fore_color.rgb)
            if fill:
                draw.rectangle([xs, ys, xs + cw, ys + rh], fill=hexrgb(fill))
            lnB = tcPr.find(qn("a:lnB")) if tcPr is not None else None
            if lnB is not None:
                clr = lnB.find(".//" + qn("a:srgbClr")).get("val")
                draw.line([(xs, ys + rh), (xs + cw, ys + rh)], fill=hexrgb(clr), width=2)
            m = (px(cell.margin_left), px(cell.margin_top), px(cell.margin_right), px(cell.margin_bottom))
            label = f"slide {idx} table cell ({r},{c})"
            tf = cell.text_frame
            if tf.text.strip():
                lines, total, iss = layout_paragraphs(tf, cw - m[0] - m[2])
                issues.extend(f"{label}: {i}" for i in iss)
                if total + m[1] + m[3] > rh + 0.02 * DPI:
                    issues.append(f"{label}: needs {(total + m[1] + m[3]) / DPI:.2f} in, row is {rh / DPI:.2f} in")
                draw_text(draw, tf, xs, ys, cw, rh, m, "m", [], label)
            xs += cw
        ys += rh


def min_font_check(prs, issues):
    for i, slide in enumerate(prs.slides, 1):
        for shape in slide.shapes:
            frames = []
            if shape.has_text_frame:
                frames.append(shape.text_frame)
            if getattr(shape, "has_table", False) and shape.has_table:
                frames += [c.text_frame for row in shape.table.rows for c in row.cells]
            for tf in frames:
                for p in tf.paragraphs:
                    for r in p.runs:
                        if r.text.strip() and (r.font.size is None or r.font.size.pt < 14):
                            issues.append(f"slide {i} '{shape.name}': font {r.font.size and r.font.size.pt} pt < 14")


def main():
    prs = Presentation(str(PPTX))
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for old in OUTDIR.glob("slide_*.png"):
        old.unlink()
    issues = []
    min_font_check(prs, issues)
    for i, slide in enumerate(prs.slides, 1):
        img = render_slide(slide, i, issues)
        img.save(OUTDIR / f"slide_{i:02d}.png")
    print(f"rendered {len(prs.slides)} slides to {OUTDIR}")
    if issues:
        print(f"\n{len(issues)} layout issue(s):")
        for s in sorted(set(issues)):
            print(" -", s)
    else:
        print("no layout issues found")


if __name__ == "__main__":
    main()
