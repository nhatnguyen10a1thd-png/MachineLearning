"""Sinh bộ slide thuyết trình PetLens 15 phút (15 slide chính + 3 phụ lục Q&A).

Phong cách: Vintage Academic / Archive & Clean (nền ngà cổ điển, kẻ mảnh tinh tế,
navy học thuật & nâu trầm). Mọi thành phần chữ, bảng, thẻ, mũi tên đều chỉnh sửa
trực tiếp trong PowerPoint (.pptx).

Chạy từ thư mục gốc:
    python -X utf8 -B tools/build_slides.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT_PPTX = ROOT / "docs" / "PetLens_Presentation_15m.pptx"

# Bảng màu Vintage Academic / Archive & Clean
BG = RGBColor(0xF6, 0xF2, 0xE9)          # Giấy ngà cổ điển
CARD = RGBColor(0xFD, 0xFB, 0xF6)        # Thẻ giấy sáng nhẹ
WHITE = RGBColor(0xFF, 0xFF, 0xFF)       # Nền đặt biểu đồ
SAND = RGBColor(0xED, 0xE6, 0xD8)        # Dải cát ấm / callout
SAND_DARK = RGBColor(0xE2, 0xD8, 0xC6)   # Dải xen kẽ bảng
BORDER = RGBColor(0xD8, 0xCE, 0xBC)      # Viền thẻ mảnh
RULE = RGBColor(0xC8, 0xBF, 0xA8)        # Đường kẻ phân cách

NAVY = RGBColor(0x1B, 0x36, 0x5D)        # Navy học thuật (chủ đạo)
NAVY_SOFT = RGBColor(0xE9, 0xEE, 0xF4)   # Nền tint navy rất nhẹ
UMBER = RGBColor(0x6B, 0x44, 0x23)       # Nâu trầm / gỗ óc chó
UMBER_SOFT = RGBColor(0xF2, 0xE9, 0xDE)  # Nền tint nâu rất nhẹ
FOREST = RGBColor(0x2D, 0x5A, 0x4C)      # Xanh rêu lưu trữ (đạt mục tiêu)
FOREST_SOFT = RGBColor(0xE6, 0xEE, 0xEB) # Nền tint rêu nhẹ
TERRA = RGBColor(0xA6, 0x4B, 0x2A)       # Đất nung trầm (cảnh báo/lỗi/hạn chế)
TERRA_SOFT = RGBColor(0xF6, 0xE8, 0xE2)  # Nền tint đất nung nhẹ

INK = RGBColor(0x23, 0x26, 0x2B)         # Chữ nội dung than đậm
MUTED = RGBColor(0x5C, 0x58, 0x50)       # Chữ chú thích / phụ

FONT_SERIF = "Cambria"
FONT_SANS = "Segoe UI"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.500)
MARGIN_X = 0.55
CONTENT_W = 13.333 - 2 * MARGIN_X


# ---------------------------------------------------------------------------
# Helpers XML & shape primitives
# ---------------------------------------------------------------------------

def set_bg(slide, color=BG):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def set_cell_borders(cell, left=None, right=None, top=None, bottom=None):
    """Đặt viền mảnh tùy chỉnh từng cạnh cho ô bảng PowerPoint."""
    tcPr = cell._tc.get_or_add_tcPr()
    for side, spec in (("lnL", left), ("lnR", right), ("lnT", top), ("lnB", bottom)):
        old = tcPr.find(qn(f"a:{side}"))
        if old is not None:
            tcPr.remove(old)
        ln = OxmlElement(f"a:{side}")
        if spec is None:
            ln.set("w", "0")
            ln.append(OxmlElement("a:noFill"))
        else:
            color_hex, width_pt = spec
            ln.set("w", str(int(width_pt * 12700)))
            ln.set("cap", "flat")
            ln.set("cmpd", "sng")
            ln.set("algn", "ctr")
            sf = OxmlElement("a:solidFill")
            clr = OxmlElement("a:srgbClr")
            clr.set("val", color_hex)
            sf.append(clr)
            ln.append(sf)
        tcPr.append(ln)


def add_rect(slide, left, top, w, h, fill=CARD, border=BORDER, border_pt=0.75, rounded=False):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(kind, Inches(left), Inches(top), Inches(w), Inches(h))
    if rounded:
        try:
            shp.adjustments[0] = 0.06
        except Exception:
            pass
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if border is None or border_pt <= 0:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = border
        shp.line.width = Pt(border_pt)
    shp.shadow.inherit = False
    return shp


def add_rule(slide, left, top, w, color=RULE, thickness_pt=0.75):
    """Đường kẻ ngang mảnh (dùng rectangle rất mỏng để render sắc nét)."""
    h_in = max(thickness_pt / 72.0, 0.01)
    return add_rect(slide, left, top, w, h_in, fill=color, border=None)


def add_vrule(slide, left, top, h, color=RULE, thickness_pt=0.75):
    w_in = max(thickness_pt / 72.0, 0.01)
    return add_rect(slide, left, top, w_in, h, fill=color, border=None)


def add_text(slide, left, top, w, h, text, font=FONT_SANS, size=12, color=INK,
             bold=False, italic=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             line_spacing=1.18, margin=(0.04, 0.02, 0.04, 0.02)):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(margin[0])
    tf.margin_top = Inches(margin[1])
    tf.margin_right = Inches(margin[2])
    tf.margin_bottom = Inches(margin[3])
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.italic = italic
    return tb


def add_rich_bullets(slide, left, top, w, h, items, font=FONT_SANS, size=11.0,
                     color=INK, bullet_char="▪  ", bullet_color=UMBER,
                     space_after=4.5, line_spacing=1.18, margin=(0.08, 0.04, 0.08, 0.04)):
    """items: list của string hoặc list của tuple (bold_lead, rest_text)."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(margin[0])
    tf.margin_top = Inches(margin[1])
    tf.margin_right = Inches(margin[2])
    tf.margin_bottom = Inches(margin[3])
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        if bullet_char:
            rb = p.add_run()
            rb.text = bullet_char
            rb.font.name = font
            rb.font.size = Pt(max(size - 1.5, 8))
            rb.font.color.rgb = bullet_color
            rb.font.bold = True
        if isinstance(item, tuple):
            lead, rest = item
            rl = p.add_run()
            rl.text = lead
            rl.font.name = font
            rl.font.size = Pt(size)
            rl.font.color.rgb = NAVY
            rl.font.bold = True
            rr = p.add_run()
            rr.text = rest
            rr.font.name = font
            rr.font.size = Pt(size)
            rr.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = item
            r.font.name = font
            r.font.size = Pt(size)
            r.font.color.rgb = color
    return tb


def add_pill(slide, left, top, w, h, text, fill=NAVY_SOFT, border=NAVY, color=NAVY,
             size=9.5, bold=True, font=FONT_SANS):
    shp = add_rect(slide, left, top, w, h, fill=fill, border=border, border_pt=0.65, rounded=True)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return shp


def add_card(slide, left, top, w, h, title=None, kicker=None, accent=NAVY,
             fill=CARD, border=BORDER, title_size=12.5):
    card = add_rect(slide, left, top, w, h, fill=fill, border=border, border_pt=0.75)
    # Thanh nhấn mảnh phía trên thẻ
    add_rect(slide, left, top, w, 0.045, fill=accent, border=None)
    cur_y = top + 0.12
    if kicker:
        add_text(slide, left + 0.12, cur_y, w - 0.24, 0.20, kicker.upper(),
                 font=FONT_SANS, size=8.0, color=accent, bold=True, margin=(0, 0, 0, 0))
        cur_y += 0.20
    if title:
        add_text(slide, left + 0.12, cur_y, w - 0.24, 0.28, title,
                 font=FONT_SERIF, size=title_size, color=NAVY, bold=True,
                 line_spacing=1.08, margin=(0, 0, 0, 0))
        cur_y += 0.30
    return card, cur_y


def add_kpi_card(slide, left, top, w, h, value, label, sub=None, accent=NAVY, fill=CARD, value_size=24):
    add_rect(slide, left, top, w, h, fill=fill, border=BORDER, border_pt=0.75)
    add_rect(slide, left, top, 0.055, h, fill=accent, border=None)
    add_text(slide, left + 0.15, top + 0.10, w - 0.22, 0.42, value,
             font=FONT_SERIF, size=value_size, color=accent, bold=True,
             line_spacing=1.0, margin=(0, 0, 0, 0))
    add_text(slide, left + 0.15, top + 0.50, w - 0.22, 0.24, label,
             font=FONT_SANS, size=9.8, color=INK, bold=True,
             line_spacing=1.08, margin=(0, 0, 0, 0))
    if sub:
        add_text(slide, left + 0.15, top + 0.72, w - 0.22, h - 0.78, sub,
                 font=FONT_SANS, size=8.5, color=MUTED,
                 line_spacing=1.10, margin=(0, 0, 0, 0))


def add_picture_fit(slide, rel_path, left, top, max_w, max_h,
                    frame=True, pad=0.07, caption=None, caption_h=0.26,
                    bg_fill=WHITE, border=BORDER):
    """Đặt ảnh giữ nguyên tuyệt đối tỷ lệ gốc, căn giữa trong khung archival."""
    img_path = ROOT / rel_path
    with Image.open(img_path) as im:
        nat_w, nat_h = im.size
    ratio = nat_w / nat_h

    avail_h = max_h - (caption_h if caption else 0.0)
    if frame:
        add_rect(slide, left, top, max_w, avail_h, fill=bg_fill, border=border, border_pt=0.75)
    inner_w = max_w - (2 * pad if frame else 0.0)
    inner_h = avail_h - (2 * pad if frame else 0.0)
    if inner_w / inner_h > ratio:
        draw_h = inner_h
        draw_w = draw_h * ratio
    else:
        draw_w = inner_w
        draw_h = draw_w / ratio
    px = left + (max_w - draw_w) / 2
    py = top + (avail_h - draw_h) / 2
    slide.shapes.add_picture(str(img_path), Inches(px), Inches(py),
                             width=Inches(draw_w), height=Inches(draw_h))
    if caption:
        add_text(slide, left + 0.02, top + avail_h + 0.03, max_w - 0.04, caption_h - 0.02,
                 caption, font=FONT_SANS, size=8.6, color=MUTED, italic=True,
                 align=PP_ALIGN.CENTER, line_spacing=1.08, margin=(0.02, 0.0, 0.02, 0.0))


def add_table(slide, left, top, col_widths, row_heights, headers, rows,
              header_fill=NAVY, font_size=9.8, header_size=9.6,
              alignments=None, highlight_rows=None, row_colors=None, bold_cols=None):
    """Tạo bảng PowerPoint gốc kiểu học thuật (chỉ có kẻ ngang mảnh)."""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    total_w = sum(col_widths)
    total_h = sum(row_heights)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top),
                                   Inches(total_w), Inches(total_h))
    tbl = shape.table
    # Tắt band style mặc định để giữ màu tùy chỉnh sạch
    tblPr = tbl._tbl.tblPr
    for attr in ("bandRow", "firstRow", "bandCol", "lastCol", "lastRow", "firstCol"):
        tblPr.set(attr, "0")

    for c_idx, cw in enumerate(col_widths):
        tbl.columns[c_idx].width = Inches(cw)
    for r_idx, rh in enumerate(row_heights):
        tbl.rows[r_idx].height = Inches(rh)

    # Header
    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_fill
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        set_cell_borders(cell, top=("1B365D", 1.0), bottom=("1B365D", 1.2))
        p = cell.text_frame.paragraphs[0]
        p.alignment = alignments[c_idx] if alignments else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT_SANS
        r.font.size = Pt(header_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    # Body
    highlight_rows = highlight_rows or {}
    row_colors = row_colors or {}
    bold_cols = bold_cols or set()
    for r_i, row_vals in enumerate(rows):
        r_idx = r_i + 1
        is_last = r_i == len(rows) - 1
        bg_c = highlight_rows.get(r_i, WHITE if r_i % 2 == 0 else RGBColor(0xF9, 0xF6, 0xEF))
        b_bottom = ("1B365D", 1.0) if is_last else ("D8CEBC", 0.6)
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_c
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            set_cell_borders(cell, bottom=b_bottom)
            p = cell.text_frame.paragraphs[0]
            p.alignment = alignments[c_idx] if alignments else PP_ALIGN.LEFT
            p.line_spacing = 1.08
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_SANS
            r.font.size = Pt(font_size)
            is_bold = (r_i in highlight_rows) or (c_idx in bold_cols)
            r.font.bold = is_bold
            r.font.color.rgb = row_colors.get((r_i, c_idx), NAVY if r_i in highlight_rows else INK)
    return shape


def add_arrow_right(slide, left, top, w, h, fill=UMBER):
    shp = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left), Inches(top), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_arrow_down(slide, left, top, w, h, fill=UMBER):
    shp = slide.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(left), Inches(top), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_notes(slide, text):
    notes = slide.notes_slide
    notes.notes_text_frame.text = text.strip()


def apply_chrome(slide, kicker, title, page_label, time_badge=None):
    """Khung đầu/chân trang nhất quán theo phong cách Vintage Academic / Archive."""
    set_bg(slide, BG)
    # Thanh kẻ kép rất mảnh sát mép trên
    add_rule(slide, 0, 0, 13.333, color=NAVY, thickness_pt=3.0)
    add_rule(slide, MARGIN_X, 0.24, CONTENT_W, color=RULE, thickness_pt=0.6)

    # Kicker
    add_text(slide, MARGIN_X, 0.31, 8.8, 0.22, kicker.upper(),
             font=FONT_SANS, size=8.8, color=UMBER, bold=True, margin=(0, 0, 0, 0))
    # Nhãn thời lượng nhỏ bên phải header
    if time_badge:
        add_pill(slide, 13.333 - MARGIN_X - 1.55, 0.29, 1.55, 0.24, time_badge,
                 fill=SAND, border=RULE, color=UMBER, size=8.2, bold=True)
    # Tiêu đề chính Cambria
    add_text(slide, MARGIN_X, 0.51, CONTENT_W, 0.48, title,
             font=FONT_SERIF, size=22.0, color=NAVY, bold=True,
             line_spacing=1.05, margin=(0, 0, 0, 0))
    # Đường kẻ phân cách header
    add_rule(slide, MARGIN_X, 1.03, CONTENT_W, color=NAVY, thickness_pt=1.0)
    add_rule(slide, MARGIN_X, 1.06, CONTENT_W, color=RULE, thickness_pt=0.5)

    # Chân trang
    add_rule(slide, MARGIN_X, 7.06, CONTENT_W, color=RULE, thickness_pt=0.65)
    add_text(slide, MARGIN_X, 7.11, 7.8, 0.25,
             "PetLens  ·  Đồ án Học máy  ·  V3 (CSV & bản GPU gốc), V3.1 & PetLens 37",
             font=FONT_SANS, size=8.3, color=MUTED, margin=(0, 0, 0, 0))
    add_text(slide, 13.333 - MARGIN_X - 2.0, 7.11, 2.0, 0.25, page_label,
             font=FONT_SERIF, size=9.2, color=NAVY, bold=True,
             align=PP_ALIGN.RIGHT, margin=(0, 0, 0, 0))


# ---------------------------------------------------------------------------
# Builders cho từng slide (15 chính + 3 phụ lục Q&A)
# ---------------------------------------------------------------------------

def build_slide_01_cover(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, BG)

    # Khung kép viền cổ điển bao quanh trang bìa
    add_rect(slide, 0.26, 0.26, 12.813, 6.98, fill=None, border=NAVY, border_pt=1.2)
    add_rect(slide, 0.34, 0.34, 12.653, 6.82, fill=None, border=RULE, border_pt=0.65)

    # Cột trái: tiêu đề & metadata chỉnh sửa trực tiếp
    lx, lw = 0.72, 6.35
    add_text(slide, lx, 0.78, lw, 0.26,
             "ĐỒ ÁN MÔN HỌC  ·  HỌC MÁY (MACHINE LEARNING)",
             font=FONT_SANS, size=9.5, color=UMBER, bold=True, margin=(0, 0, 0, 0))
    add_rule(slide, lx, 1.09, 2.40, color=UMBER, thickness_pt=1.4)

    add_text(slide, lx, 1.28, lw, 1.00, "PETLENS",
             font=FONT_SERIF, size=48, color=NAVY, bold=True,
             line_spacing=0.95, margin=(0, 0, 0, 0))
    add_text(slide, lx, 2.28, lw, 0.90,
             "Nhận diện 37 giống chó mèo,\nđặc điểm ngoại hình & kiểm tra phạm vi OOD",
             font=FONT_SERIF, size=20, color=INK, italic=False,
             line_spacing=1.22, margin=(0, 0, 0, 0))
    add_text(slide, lx, 3.22, lw, 0.56,
             "Bản nộp V3 đọc CSV (PetLens_Training.ipynb · 14 bước), kiến trúc 3 bài toán con có cổng OOD (lượt GPU gốc), kiểm chứng mù 407 nhãn (V3.1) & bản CPU gọn nhẹ (PetLens 37).",
             font=FONT_SANS, size=11.0, color=MUTED, line_spacing=1.25, margin=(0, 0, 0, 0))

    # 3 huy hiệu chỉ số cốt lõi
    add_pill(slide, lx, 4.02, 1.85, 0.36, "37 giống · Oxford",
             fill=NAVY_SOFT, border=NAVY, color=NAVY, size=9.5)
    add_pill(slide, lx + 2.00, 4.02, 1.95, 0.36, "95,36% Top-1",
             fill=FOREST_SOFT, border=FOREST, color=FOREST, size=9.5)
    add_pill(slide, lx + 4.10, 4.02, 1.80, 0.36, "58/58 Unit Tests",
             fill=UMBER_SOFT, border=UMBER, color=UMBER, size=9.5)

    # Khung thông tin nhóm thực hiện (đồng bộ theo báo cáo cuối kỳ V3)
    add_rect(slide, lx, 4.68, 5.95, 1.92, fill=CARD, border=BORDER, border_pt=0.75)
    add_rect(slide, lx, 4.68, 0.06, 1.92, fill=NAVY, border=None)
    add_text(slide, lx + 0.18, 4.78, 5.6, 0.22,
             "THÔNG TIN BÁO CÁO",
             font=FONT_SANS, size=8.0, color=UMBER, bold=True, margin=(0, 0, 0, 0))
    meta_items = [
        ("Nhóm thực hiện:  ", "Hà Nguyễn Nhật Nguyên (24110288) · Võ Lê Vương (24110391) · Nông Văn Cường (24110176)"),
        ("Giảng viên hướng dẫn:  ", "TS. Phan Thị Huyền Trang"),
        ("Đơn vị · Thời gian:  ", "Trường ĐH Công nghệ Kỹ thuật TP.HCM · Khoa CNTT · 01/2027"),
        ("GitHub:  ", "github.com/nhatnguyen10a1thd-png/MachineLearning"),
    ]
    add_rich_bullets(slide, lx + 0.18, 5.04, 5.62, 1.50, meta_items,
                     size=9.4, bullet_char="", space_after=5.0, line_spacing=1.18,
                     margin=(0, 0, 0, 0))

    # Cột phải: Bảng mẫu ảnh archival 2×2
    px, py = 7.42, 0.78
    pw, ph = 5.20, 5.82
    add_rect(slide, px, py, pw, ph, fill=CARD, border=BORDER, border_pt=0.8)
    add_text(slide, px + 0.16, py + 0.12, pw - 0.32, 0.22,
             "PLATE I  ·  MẪU THỰC NGHIỆM TRÊN TẬP KIỂM TRA",
             font=FONT_SANS, size=8.0, color=UMBER, bold=True,
             align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))
    add_rule(slide, px + 0.20, py + 0.38, pw - 0.40, color=RULE, thickness_pt=0.6)

    specimens = [
        ("results/examples/Abyssinian_133.jpg", "Abyssinian  ·  98,15%", "Accepted · nhánh mèo V3"),
        ("results/examples/american_bulldog_104.jpg", "American Bulldog  ·  75,23%", "Accepted · đủ 3 đặc điểm"),
        ("results/examples/Bengal_149.jpg", "Bengal  ·  97,94%", "white_patch: Chưa đủ chắc"),
        ("results/examples/commons_116576661.jpg", "Lykoi (ngoài 37 giống)", "OOD Rejected · ẩn nhãn"),
    ]
    cw, ch = 2.30, 2.38
    positions = [
        (px + 0.20, py + 0.56),
        (px + 2.70, py + 0.56),
        (px + 0.20, py + 3.12),
        (px + 2.70, py + 3.12),
    ]
    for (img, cap_title, cap_sub), (sx, sy) in zip(specimens, positions):
        add_picture_fit(slide, img, sx, sy, cw, 1.88, frame=True, pad=0.04,
                        bg_fill=WHITE, border=RULE)
        add_text(slide, sx, sy + 1.92, cw, 0.22, cap_title,
                 font=FONT_SERIF, size=9.2, color=NAVY, bold=True,
                 align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))
        sub_color = TERRA if "Rejected" in cap_sub else MUTED
        add_text(slide, sx, sy + 2.13, cw, 0.20, cap_sub,
                 font=FONT_SANS, size=7.8, color=sub_color, italic=True,
                 align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))

    add_text(slide, px + 0.16, py + 5.54, pw - 0.32, 0.20,
             "Thời lượng thuyết trình: 15 phút (10–11 phút trình bày + 4–5 phút demo trực tiếp)",
             font=FONT_SANS, size=7.8, color=MUTED, italic=True,
             align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))

    add_notes(slide, """[0:00 – 0:40 | 40 giây]
- Xin chào Thầy/Cô và Hội đồng. Hôm nay em/nhóm xin trình bày đồ án Học máy: PetLens — hệ thống nhận diện 37 giống chó mèo, trích xuất 3 đặc điểm ngoại hình và kiểm tra phạm vi ngoài phân phối (OOD).
- Điểm nhấn của đồ án là kết hợp cân bằng giữa quy trình chuẩn 14 bước (PetLens 37 chạy thuần CPU) và bản mở rộng đầy đủ 3 bài toán con (PetLens V3/V3.1 kèm cổng OOD và duyệt mù 407 nhãn).
- Bố cục buổi bảo vệ: khoảng 10 phút trình bày slide chính, 4–5 phút demo trực tiếp trên ứng dụng Flask và 3 slide phụ lục sẵn sàng cho phần hỏi đáp.
- [Chuyển ý]: Trước tiên, chúng ta xác định bài toán thực tế mà PetLens cần giải quyết.""")


def build_slide_02_problem(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_chrome(slide, "Chương 1  ·  Xác định bài toán",
                 "Bài toán thực tế & ba chế độ triển khai thống nhất",
                 "02 / 15", "0:40 – 1:30")

    # Trái: Vấn đề thực tế
    _, y = add_card(slide, MARGIN_X, 1.28, 4.95, 2.68,
                    title="Vì sao bộ phân loại đóng bị rủi ro?",
                    kicker="Đặt vấn đề", accent=TERRA)
    add_rich_bullets(slide, MARGIN_X + 0.08, y + 0.05, 4.78, 1.82, [
        ("Thế giới đóng: ", "Mô hình chỉ học 37 giống luôn ép chọn một nhãn quen."),
        ("Đầu vào ngoài phạm vi: ", "Giống lạ, chó lai hoặc đồ vật vẫn bị gán điểm cao sai."),
        ("Thiếu tín hiệu bất định: ", "Người dùng khó biết khi nào đặc điểm ngoại hình bị che mờ."),
        ("Mục tiêu kép: ", "Phân loại đúng ≥95% ảnh quen và từ chối ≥90% ảnh OOD."),
    ], size=10.3, bullet_color=TERRA, space_after=4.5, line_spacing=1.15)

    # Phải: 3 bài toán con
    cards_info = [
        ("Bài toán con 1", "Nhận diện 37 giống", NAVY,
         [("Loại: ", "Phân loại đa lớp (K = 37)."),
          ("Đầu ra: ", "Top-3 giống + xác suất Softmax."),
          ("Chỉ số: ", "Top-1, Top-3, Macro-F1, ECE.")]),
        ("Bài toán con 2", "3 đặc điểm ngoại hình", FOREST,
         [("Loại: ", "3 bài toán nhị phân độc lập."),
          ("Đầu ra: ", "Tai, lông, mảng trắng hoặc “Chưa đủ chắc”."),
          ("Chỉ số: ", "Macro-F1, độ phủ, so với tra theo giống.")]),
        ("Bài toán con 3", "Cổng từ chối OOD", UMBER,
         [("Loại: ", "Phân loại nhị phân ngoài phân phối."),
          ("Đầu ra: ", "accepted / rejected (ẩn nhãn khi từ chối)."),
          ("Mục tiêu: ", "Nhận quen ≥90% & loại giống lạ >90%.")]),
    ]
    cx0 = MARGIN_X + 5.18
    cw = 2.24
    gap = 0.16
    for i, (kk, tt, acc, blts) in enumerate(cards_info):
        cx = cx0 + i * (cw + gap)
        _, cy = add_card(slide, cx, 1.28, cw, 2.68, title=tt, kicker=kk, accent=acc, title_size=12.0)
        add_rich_bullets(slide, cx + 0.06, cy + 0.08, cw - 0.12, 1.72, blts,
                         size=10.2, bullet_color=acc, space_after=7.0, line_spacing=1.18)

    # Bảng so sánh 2 cấu hình triển khai thống nhất
    add_text(slide, MARGIN_X, 4.18, CONTENT_W, 0.24,
             "MỘT ĐỒ ÁN THỐNG NHẤT  ·  BA CHẾ ĐỘ TRIỂN KHAI (DÙNG CHUNG RESNET-50 TINH CHỈNH)",
             font=FONT_SANS, size=8.6, color=UMBER, bold=True, margin=(0, 0, 0, 0))
    headers = ["Chế độ chạy", "Lệnh khởi động", "Phạm vi bài toán", "Tài nguyên & Mô hình", "Notebook / Nguồn tái lập"]
    rows = [
        ["PetLens V3\n(bản nộp chính)",
         "$env:PETLENS_MODELS='models'\npython -X utf8 -B app.py",
         "Đủ 3 bài toán con + cổng OOD (bản GPU gốc);\nkhớp 100% bản nộp CSV trên T4",
         "ResNet-50 + CLIP + SigLIP2\n(chấm bài chỉ cần CSV trên CPU)",
         "notebooks/PetLens_Training.ipynb\n+ petlens_features.csv (14 bước)"],
        ["PetLens V3.1\n(bản vá mảng trắng)",
         "$env:PETLENS_MODELS='v3.1'\npython -X utf8 -B app.py",
         "Nền V3 + nhánh white_patch học từ\n407 nhãn duyệt mù (so song song V3)",
         "Cùng bộ trọng số V3 + bản vá\nruns/v3_1/white_patch.npz",
         "tools/train_v31.py &\ndocs/BAO_CAO.md (GitHub)"],
        ["PetLens 37\n(mặc định CPU gọn)",
         "python -X utf8 -B app.py",
         "37 giống hiệu chỉnh (T = 0,8871)\n+ 3 đặc điểm V3.1 (không cổng OOD)",
         "Thuần CPU · không tải 2,15 GB VLM;\nchỉ cần clean.pt & softmax.npz",
         "notebooks/archive/\nPetLens_Training_37.ipynb"],
    ]
    add_table(slide, MARGIN_X, 4.46,
              col_widths=[1.95, 2.55, 2.82, 2.40, 2.51],
              row_heights=[0.40, 0.62, 0.62, 0.56],
              headers=headers, rows=rows,
              font_size=9.1, header_size=9.3,
              bold_cols={0},
              highlight_rows={0: FOREST_SOFT})

    add_text(slide, MARGIN_X, 6.72, CONTENT_W, 0.24,
             "Lưu ý phạm vi: đầu vào là ảnh RGB chứa một chó/mèo chính (JPG/PNG/WebP, ≤ 12 MB, ≤ 25 megapixel). Bản PetLens 37 luôn trả một giống trong 37 lớp.",
             font=FONT_SANS, size=9.0, color=MUTED, italic=True, margin=(0, 0, 0, 0))

    add_notes(slide, """[0:40 – 1:30 | 50 giây]
- Vấn đề thực tế rất rõ: một bộ phân loại đóng chỉ học 37 giống vẫn buộc phải chọn một trong 37 nhãn khi nhận ảnh giống lạ, chó lai hay đồ vật.
- Vì vậy PetLens chia thành 3 bài toán con: (1) nhận diện 37 giống, (2) dự đoán 3 đặc điểm ngoại hình có ngưỡng "Chưa đủ chắc" và (3) cổng từ chối OOD với mục tiêu kép ≥90% nhận quen và >90% loại giống lạ.
- Điểm quan trọng về tính thống nhất: toàn bộ đồ án dùng chung backbone ResNet-50 đã tinh chỉnh ở lượt GPU gốc. Bản nộp chính là PetLens V3 đọc CSV (notebooks/PetLens_Training.ipynb + petlens_features.csv) chạy được trên CPU. Khi demo Flask từ ảnh gốc có 3 chế độ: V3 (PETLENS_MODELS=models), V3.1 (vá mảng trắng nhãn người) và PetLens 37 mặc định gọn nhẹ thuần CPU.
- [Chuyển ý]: Tiếp theo là quy trình 5 giai đoạn, 14 bước và nền tảng lý thuyết em đã áp dụng.""")


def build_slide_03_pipeline(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_chrome(slide, "Chương 2  ·  Quy trình & cơ sở lý thuyết",
                 "Quy trình 5 giai đoạn (14 bước) và tổng hợp nghiên cứu",
                 "03 / 15", "1:30 – 2:15")

    stages = [
        ("GIAI ĐOẠN 1", "Xác định bài toán", "Bước 1 – 2",
         "Phát biểu 3 bài toán con, tiêu chí thành công & tổng hợp [1]–[10].", NAVY),
        ("GIAI ĐOẠN 2", "Dữ liệu & EDA", "Bước 3 – 7",
         "7.328 Oxford + 350 Wiki, gộp 18 cặp gần trùng, EDA train & tiền xử lý.", UMBER),
        ("GIAI ĐOẠN 3", "Xây dựng mô hình", "Bước 8 – 10",
         "ResNet-50 fine-tune, GD+L2 tự viết, tối ưu C, T và ngưỡng trên val.", NAVY),
        ("GIAI ĐOẠN 4", "Đánh giá & lỗi", "Bước 11 – 12",
         "Chấm test khóa, ma trận nhầm lẫn, Leave-Breeds-Out, ablation, đa seed.", FOREST),
        ("GIAI ĐOẠN 5", "Triển khai & BC", "Bước 13 – 14",
         "Flask CPU (3 chế độ), 14 ca demo, duyệt mù 407 nhãn & 58 unit test.", TERRA),
    ]
    sw, sh = 2.21, 1.88
    arrow_w = 0.20
    gap = 0.045
    y0 = 1.32
    for i, (k, tt, st, desc, acc) in enumerate(stages):
        sx = MARGIN_X + i * (sw + 2 * gap + arrow_w)
        add_rect(slide, sx, y0, sw, sh, fill=CARD, border=BORDER, border_pt=0.75)
        add_rect(slide, sx, y0, sw, 0.34, fill=acc, border=None)
        add_text(slide, sx + 0.08, y0 + 0.05, sw - 0.16, 0.24, k,
                 font=FONT_SANS, size=8.6, color=WHITE, bold=True,
                 align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))
        add_text(slide, sx + 0.10, y0 + 0.44, sw - 0.20, 0.30, tt,
                 font=FONT_SERIF, size=12.0, color=NAVY, bold=True,
                 align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))
        add_pill(slide, sx + 0.56, y0 + 0.78, 1.09, 0.23, st,
                 fill=SAND, border=RULE, color=UMBER, size=8.2)
        add_text(slide, sx + 0.12, y0 + 1.09, sw - 0.24, 0.70, desc,
                 font=FONT_SANS, size=9.2, color=INK, align=PP_ALIGN.CENTER,
                 line_spacing=1.18, margin=(0, 0, 0, 0))
        if i < 4:
            add_arrow_right(slide, sx + sw + gap, y0 + sh / 2 - 0.11, arrow_w, 0.22, fill=RULE)

    # Nhấn mạch tái lập song song
    add_rect(slide, MARGIN_X, 3.34, CONTENT_W, 0.34, fill=SAND, border=RULE, border_pt=0.6)
    add_text(slide, MARGIN_X + 0.14, 3.38, CONTENT_W - 0.28, 0.26,
             "Tái lập trọn vẹn:   Bản nộp CPU đọc CSV (PetLens_Training.ipynb + petlens_features.csv, 14 bước)   |   Tái lập gốc Colab T4 (PetLens_Features.ipynb & khóa SHA-256)",
             font=FONT_SANS, size=8.9, color=NAVY, bold=True,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))

    # Bảng tổng hợp nghiên cứu liên quan
    add_text(slide, MARGIN_X, 3.88, CONTENT_W, 0.24,
             "TỔNG HỢP CÁC CÔNG TRÌNH NỀN TẢNG & ỨNG DỤNG TRONG PETLENS",
             font=FONT_SANS, size=8.6, color=UMBER, bold=True, margin=(0, 0, 0, 0))
    headers = ["Công trình", "Bài toán / Bộ dữ liệu", "Phương pháp cốt lõi", "Áp dụng trong PetLens", "Lưu ý / Hạn chế"]
    rows = [
        ["Parkhi et al., 2012 [1]", "Oxford-IIIT Pet (37 giống)", "Hình dáng + mô hình bộ lông", "7.328 ảnh gốc, nhãn & trimap EDA", "Một số giống rất gần nhau"],
        ["He et al., 2016 [2]", "ImageNet 1.000 lớp", "Mạng dư ResNet-50 (skip)", "Backbone 2.048d, tinh chỉnh layer3–4", "Dễ quá khớp nếu train quá sâu"],
        ["Hendrycks & Gimpel, 2016 [3]", "Phát hiện lỗi & OOD", "Max-Softmax (max p)", "Mốc cơ sở A0 của cổng từ chối", "Quá tự tin với OOD gần giống"],
        ["Guo et al., 2017 [4]", "Hiệu chỉnh xác suất", "Temperature Scaling & ECE", "Hiệu chỉnh PetLens 37 & kiểm tra V3", "Không đổi thứ hạng Top-1"],
        ["CLIP [5–6] & SigLIP2 [7–8]", "Image–Text (LAION/WebLI)", "Học tương phản ảnh–chữ", "Text-margin & vector ảnh lọc OOD", "Thiên lệch nếu text có tên lớp test"],
        ["Cohen, 1960 [9]", "Đồng thuận người gán nhãn", "Hệ số Cohen’s κ", "Duyệt mù 399/407 nhãn AI vs người", "Cần ≥2 người duyệt độc lập"],
    ]
    add_table(slide, MARGIN_X, 4.16,
              col_widths=[2.40, 2.25, 2.35, 2.85, 2.38],
              row_heights=[0.36, 0.39, 0.39, 0.39, 0.39, 0.39, 0.39],
              headers=headers, rows=rows,
              font_size=9.1, header_size=9.2, bold_cols={0})

    add_notes(slide, """[1:30 – 2:15 | 45 giây]
- Bám sát quy trình chuẩn 5 giai đoạn, 14 bước của môn học (theo hướng CRISP-DM). Mỗi quyết định mô hình đều dựa trên validation, giữ test độc lập đến cuối.
- Bảng dưới tóm tắt 6 nhóm công trình nền tảng mà đồ án kế thừa: từ bộ dữ liệu Oxford-IIIT Pet (2012), mạng dư ResNet-50 (2016), baseline OOD Max-Softmax, Temperature Scaling để hiệu chỉnh xác suất, cho tới cặp CLIP/SigLIP2 cho cổng OOD và hệ số Cohen's kappa khi kiểm chứng nhãn.
- [Chuyển ý]: Bây giờ ta đi vào Giai đoạn 2 — dữ liệu, cách chống rò rỉ bắc cầu và khám phá dữ liệu.""")


def build_slide_04_data_split(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_chrome(slide, "Chương 4  ·  Mục 4.1 · Thu thập & phân chia dữ liệu",
                 "Phòng rò rỉ bắc cầu & phân chia nhóm 70 / 15 / 15",
                 "04 / 15", "2:15 – 3:05")

    # Cột trái: Bảng chia tập + 3 lớp bảo vệ
    lx, lw = MARGIN_X, 6.20
    add_text(slide, lx, 1.24, lw, 0.24,
             "PHÂN CHIA DỮ LIỆU ĐỘC LẬP THEO NHÓM (SEED 42)",
             font=FONT_SANS, size=8.5, color=UMBER, bold=True, margin=(0, 0, 0, 0))
    headers = ["Nguồn", "train_model", "gate_fit", "val_model", "gate_cal", "Test", "Tổng"]
    rows = [
        ["Oxford-IIIT Pet", "4.945", "185", "886", "213", "1.099", "7.328"],
        ["Wikimedia", "0", "100", "0", "100", "150", "350"],
        ["Tổng gốc", "4.945", "285", "886", "313", "1.249", "7.678"],
    ]
    aligns = [PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * 6
    add_table(slide, lx, 1.50,
              col_widths=[1.75, 0.85, 0.72, 0.78, 0.72, 0.68, 0.70],
              row_heights=[0.36, 0.38, 0.38, 0.38],
              headers=headers, rows=rows, alignments=aligns,
              font_size=9.3, header_size=8.8, bold_cols={0, 6},
              highlight_rows={2: NAVY_SOFT})

    add_text(slide, lx, 3.08, lw, 0.44,
             "•  Oxford chia gần đúng 70/15/15 (5.130 / 1.099 / 1.099), đủ 37 giống ở mọi tập.\n"
             "•  Wikimedia tách riêng theo giống lạ; test gồm 33 quen, 95 giống lạ, 9 lai, 13 không thú cưng.",
             font=FONT_SANS, size=9.2, color=MUTED, line_spacing=1.22, margin=(0, 0, 0, 0))

    # Thẻ nguồn bổ sung ngoài Oxford
    _, cy = add_card(slide, lx, 3.56, lw, 1.40,
                     title="Dữ liệu mèo ngoài Oxford (giảm lệch nguồn V2/V3)",
                     kicker="Mở rộng cổng mèo", accent=UMBER, title_size=11.5)
    add_rich_bullets(slide, lx + 0.08, cy + 0.02, lw - 0.16, 0.80, [
        ("646 ảnh lọc tay (mus4towa + Wikimedia): ", "Vòng 1 (+208 học / 188 kiểm), Vòng 2 (+114 học / 136 kiểm)."),
        ("Rà trùng đa lớp: ", "SHA-256 + mã băm cảm nhận + tương đồng CLIP; giữ riêng 23 ảnh cũ & 150 ảnh thử bổ sung."),
    ], size=9.1, bullet_color=UMBER, space_after=2.5, line_spacing=1.13)

    # Thẻ 3 lớp chống rò rỉ
    _, cy2 = add_card(slide, lx, 5.10, lw, 1.76,
                      title="3 chốt kiểm tra chống rò rỉ dữ liệu",
                      kicker="Data Leakage Guardrails", accent=FOREST, title_size=11.5)
    add_rich_bullets(slide, lx + 0.08, cy2 + 0.02, lw - 0.16, 1.18, [
        ("Gộp bắc cầu trước khi chốt: ", "Kiểm tra cả SHA-256 tệp, SHA-256 RGB và lưới màu 16×16 (RMSE < 5)."),
        ("Khóa selection.json & SHA-256: ", "Cấu hình và trọng số phải tồn tại, khớp băm mới được phép đọc tập test."),
        ("Unit test âm tính: ", "Giả lập thiếu tệp khóa hoặc cố tình sửa 1 trọng số → hệ thống chặn ngay."),
    ], size=9.2, bullet_color=FOREST, space_after=3.2, line_spacing=1.13)

    # Cột phải: Hình 3.1 + 3 KPI ngắn
    rx, rw = MARGIN_X + lw + 0.30, CONTENT_W - lw - 0.30
    add_picture_fit(slide, "docs/figures/01_groups.png", rx, 1.24, rw, 3.05,
                    frame=True, pad=0.08,
                    caption="Số cặp ảnh gần trùng khác vai trò trước (8) và sau điều chỉnh (0)")

    # 3 KPI ngang bên dưới ảnh
    kw = (rw - 0.24) / 3
    add_kpi_card(slide, rx, 4.46, kw, 1.12, "18", "Cặp nghi gần trùng", "Toàn bộ thuộc Oxford\n(RMSE lưới 16×16 < 5)", accent=UMBER, value_size=24)
    add_kpi_card(slide, rx + kw + 0.12, 4.46, kw, 1.12, "7", "Lượt hoán đổi", "Cùng nguồn, giống & nhãn\ntheo thành phần liên thông", accent=NAVY, value_size=24)
    add_kpi_card(slide, rx + 2 * (kw + 0.12), 4.46, kw, 1.12, "0", "Cặp xuyên tập", "Đã kiểm chứng lặp\nvới seed 42", accent=FOREST, value_size=24)

    add_rect(slide, rx, 5.74, rw, 1.10, fill=SAND, border=RULE, border_pt=0.65)
    add_text(slide, rx + 0.14, 5.82, rw - 0.28, 0.22, "GIỚI HẠN CẦN LƯU Ý",
             font=FONT_SANS, size=8.0, color=UMBER, bold=True, margin=(0, 0, 0, 0))
    add_text(slide, rx + 0.14, 6.06, rw - 0.28, 0.68,
             "So sánh ảnh thu nhỏ 16×16 phát hiện tốt ảnh gần trùng bố cục nhưng vẫn có thể bỏ sót cùng một thú cưng chụp ở góc khác. Do đó các báo cáo đều nêu rõ giả định độc lập ảnh.",
             font=FONT_SANS, size=9.2, color=INK, line_spacing=1.22, margin=(0, 0, 0, 0))

    add_notes(slide, """[2:15 – 3:05 | 50 giây]
- Trước khi EDA chuyên sâu, ta khóa phép chia 70/15/15 trên Oxford (5.130 train, 1.099 val, 1.099 test) và tách riêng 350 ảnh Wikimedia theo vai trò.
- Một phát hiện quan trọng: không có bản sao trùng hệt theo SHA-256, nhưng quét lưới màu 16×16 (RMSE < 5) thấy 18 cặp ảnh gần trùng — trong đó 8 cặp nằm hai phía của phép chia ban đầu (6 train–test, 2 train–val).
- Gộp bắc cầu theo thành phần liên thông và thực hiện 7 lượt hoán đổi ảnh đơn cùng giống, ta đưa số cặp xuyên tập về đúng 0.
- Ngoài ra, ở PetLens V3 có bổ sung 646 ảnh mèo ngoài Oxford để giảm lệch nguồn (vì ban đầu mọi ảnh mèo lạ đều từ Wikimedia). Mọi phép đánh giá đều có khóa SHA-256 trước khi đọc test.
- [Chuyển ý]: Sau khi khóa phép chia, mọi EDA dưới đây chỉ thực hiện trên 5.130 ảnh train.""")


def build_slide_05_eda(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_chrome(slide, "Chương 3 & 4  ·  Mục 3.2 & 4.1 · EDA (5.130 ảnh train) & tiền xử lý",
                 "Khám phá dữ liệu và quy trình tiền xử lý đồng bộ Flask",
                 "05 / 15", "3:05 – 3:55")

    # Hàng trên: Hình 04_breeds + Card nhận xét định lượng
    add_picture_fit(slide, "docs/figures/04_breeds.png", MARGIN_X, 1.22, 7.65, 3.00,
                    frame=True, pad=0.06,
                    caption="Phân bố theo loài (chó 67,7%, mèo 32,3%) và theo từng giống (128–141 ảnh train)")

    _, cy = add_card(slide, MARGIN_X + 7.88, 1.22, 4.35, 3.00,
                     title="Quyết định từ EDA trên tập Train",
                     kicker="Phân tích định lượng", accent=NAVY, title_size=12.0)
    add_rich_bullets(slide, MARGIN_X + 7.96, cy + 0.04, 4.18, 2.20, [
        ("Không giảm mẫu chó: ", "Chó gấp 2,09× mèo, nhưng nhãn đích là 37 giống khá cân bằng (trung vị 140 ảnh/giống)."),
        ("Ngoại lệ IQR: ", "1.283/5.130 ảnh vượt hàng rào ở ≥1 biến. Xem ảnh cực trị Bombay_70 (0,014 MP) & Egyptian_Mau_162 (7,99 MP) đều rõ thú cưng → giữ đủ 5.130 ảnh."),
        ("Đa cộng tuyến mô tả: ", "Kênh G tương quan độ sáng r = +0,985 (VIF giảm 7,26 → 1,02 khi tóm tắt bằng độ sáng), vẫn giữ đủ 3 kênh RGB cho CNN."),
        ("Mặt nạ trimap: ", "11/5.130 trimap rỗng → chỉ gán thiếu diện tích (EDA); không đưa mặt nạ vào suy luận."),
    ], size=9.3, bullet_color=NAVY, space_after=5.0, line_spacing=1.16)

    # Hàng dưới: Hình 05_labels + Pipeline tiền xử lý đồng bộ Flask
    add_picture_fit(slide, "docs/figures/05_labels.png", MARGIN_X, 4.40, 6.75, 2.40,
                    frame=True, pad=0.06,
                    caption="Phân bố 285 ảnh train có nhãn đặc điểm (mảng trắng có 16,1% nhãn unclear cao nhất)")

    # Quy trình tiền xử lý 4 bước bên phải dưới
    px, pw = MARGIN_X + 7.00, CONTENT_W - 7.00
    _, py = add_card(slide, px, 4.40, pw, 2.40,
                     title="Tiền xử lý đồng bộ Train / Test / Flask",
                     kicker="Chuẩn hóa ảnh · Bước 6", accent=FOREST, title_size=11.5)
    steps = [
        ("1. Xoay EXIF\n& đổi RGB", "Sửa ảnh dọc\n1 ảnh RGBA → RGB"),
        ("2. Giữ tỷ lệ\n& đệm viền", "256×256 bilinear\nmàu (124,116,104)"),
        ("3. Chuẩn hóa\nImageNet", "Sai số pixel < 10⁻⁶\n(128,128) khớp tay"),
        ("4. Augment\nchỉ khi train", "Crop 78–100%,\nlật ngang, sáng ±10%"),
    ]
    sw = (pw - 0.56) / 4
    sy = py + 0.14
    for i, (st, sd) in enumerate(steps):
        bx = px + 0.12 + i * (sw + 0.105)
        add_rect(slide, bx, sy, sw, 0.98, fill=SAND, border=RULE, border_pt=0.6, rounded=True)
        add_text(slide, bx + 0.04, sy + 0.09, sw - 0.08, 0.42, st,
                 font=FONT_SANS, size=8.6, color=NAVY, bold=True,
                 align=PP_ALIGN.CENTER, line_spacing=1.10, margin=(0, 0, 0, 0))
        add_text(slide, bx + 0.04, sy + 0.52, sw - 0.08, 0.42, sd,
                 font=FONT_SANS, size=7.6, color=MUTED,
                 align=PP_ALIGN.CENTER, line_spacing=1.10, margin=(0, 0, 0, 0))
        if i < 3:
            add_arrow_right(slide, bx + sw + 0.015, sy + 0.41, 0.075, 0.15, fill=FOREST)

    add_text(slide, px + 0.12, sy + 1.12, pw - 0.24, 0.48,
             "Tỷ lệ khung hình gốc trải từ 0,42 đến 2,17 — đệm viền giúp giữ nguyên dáng tai & khuôn mặt so với ép vuông trực tiếp. ID, tên tệp và trimap tuyệt đối không đi vào đầu vào mô hình.",
             font=FONT_SANS, size=8.6, color=INK, line_spacing=1.20, margin=(0, 0, 0, 0))

    add_notes(slide, """[3:05 – 3:55 | 50 giây]
- Mọi phân tích EDA chỉ chạy trên 5.130 ảnh train để không khai thác thông tin tập test.
- Ba phát hiện chính: (1) Ảnh chó gấp đôi ảnh mèo nhưng xét theo 37 lớp thì rất đều (128–141 ảnh/giống) → giữ nguyên ảnh và đánh giá thêm Macro-F1; (2) 1.283 ảnh bị gắn cờ IQR nhưng khi xem ảnh cực trị thì vẫn rõ chủ thể → giữ đủ để không mất dữ liệu; (3) Với 285 ảnh train có nhãn ngoại hình, mảng lông trắng có tỷ lệ unclear cao nhất (16,1%).
- Về tiền xử lý: do tỷ lệ rộng/cao biến động từ 0,42 đến 2,17, chúng em xoay theo EXIF, chuyển RGB, co giãn giữ tỷ lệ và đệm màu (124,116,104) về 256×256 — dùng chung đúng một hàm giữa huấn luyện và Flask, kiểm tra tay pixel (128,128) khớp với sai số < 10⁻⁶.
- [Chuyển ý]: Chuyển sang Giai đoạn 3 — kiến trúc mô hình và phần tự cài đặt thuật toán.""")


def build_slide_06_architecture(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_chrome(slide, "Chương 3  ·  Mục 3.1–3.2 · Kiến trúc mô hình & GD+L2 tự viết",
                 "Backbone ResNet-50 tinh chỉnh, 3 nhánh đầu ra & GD+L2 tự viết",
                 "06 / 15", "3:55 – 4:45")

    # Cột trái: Sơ đồ kiến trúc native (100% editable)
    lx, lw = MARGIN_X, 6.20
    add_rect(slide, lx, 1.24, lw, 5.58, fill=CARD, border=BORDER, border_pt=0.75)
    add_rect(slide, lx, 1.24, lw, 0.045, fill=NAVY, border=None)
    add_text(slide, lx + 0.16, 1.35, lw - 0.32, 0.22,
             "SƠ ĐỒ KIẾN TRÚC TỔNG THỂ  ·  DÙNG CHUNG CHO PETLENS 37 & V3/V3.1",
             font=FONT_SANS, size=8.2, color=UMBER, bold=True, align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))

    def arch_box(x, y, w, h, title, sub, fill=NAVY_SOFT, border=NAVY, tcolor=NAVY, tsize=10.5):
        add_rect(slide, x, y, w, h, fill=fill, border=border, border_pt=0.85, rounded=True)
        add_text(slide, x + 0.08, y + 0.07, w - 0.16, 0.26, title,
                 font=FONT_SERIF, size=tsize, color=tcolor, bold=True,
                 align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))
        add_text(slide, x + 0.08, y + 0.33, w - 0.16, h - 0.38, sub,
                 font=FONT_SANS, size=8.3, color=INK, align=PP_ALIGN.CENTER,
                 line_spacing=1.12, margin=(0, 0, 0, 0))

    cx = lx + 0.70
    bw = lw - 1.40
    arch_box(cx, 1.66, bw, 0.62, "Ảnh RGB đầu vào (256 × 256 × 3)",
             "Đã xoay EXIF, co giãn giữ tỷ lệ & đệm viền (124, 116, 104)", fill=SAND, border=UMBER, tcolor=UMBER)
    add_arrow_down(slide, lx + lw / 2 - 0.10, 2.32, 0.20, 0.20, fill=NAVY)

    arch_box(cx - 0.25, 2.56, bw + 0.50, 0.88, "ResNet-50 (ImageNet V2 · lượt GPU gốc)",
             "Đóng băng conv1..layer2 (BatchNorm eval) · Tinh chỉnh layer3 & layer4\nAdamW (wd = 0,01) · OneCycleLR · Batch 48 · 8 epoch · Tesla T4 (151–156s)",
             fill=NAVY_SOFT, border=NAVY, tcolor=NAVY)
    add_arrow_down(slide, lx + lw / 2 - 0.10, 3.48, 0.20, 0.20, fill=NAVY)

    arch_box(cx, 3.72, bw, 0.58, "Vector đặc trưng GAP 2.048 chiều + Chuẩn hóa L2",
             "x = f / max(‖f‖₂, 10⁻¹²)   ·   Dùng chung cho cả 3 nhánh tuyến tính",
             fill=UMBER_SOFT, border=UMBER, tcolor=UMBER)
    add_arrow_down(slide, lx + lw / 2 - 0.10, 4.34, 0.20, 0.20, fill=UMBER)

    # 3 nhánh đầu ra song song
    nw = (lw - 0.64) / 3
    ny = 4.60
    arch_box(lx + 0.16, ny, nw, 1.48, "Nhánh 1 · Giống",
             "Softmax L2 (37 lớp)\nPetLens 37: hiệu chỉnh\nnhiệt độ T = 0,8871\n(thuần CPU)",
             fill=NAVY_SOFT, border=NAVY, tcolor=NAVY, tsize=10.0)
    arch_box(lx + 0.32 + nw, ny, nw, 1.48, "Nhánh 2 · Ngoại hình",
             "3 Logistic L2 độc lập\n(tai, lông, mảng trắng)\nV3.1: white_patch học\nnhãn người, ngưỡng 0,70",
             fill=FOREST_SOFT, border=FOREST, tcolor=FOREST, tsize=10.0)
    arch_box(lx + 0.48 + 2 * nw, ny, nw, 1.48, "Nhánh 3 · Cổng OOD",
             "Chỉ bật ở V3 / V3.1:\nResNet + CLIP text-margin\nNhánh mèo gọi thêm\nSigLIP2 + vector ảnh",
             fill=TERRA_SOFT, border=TERRA, tcolor=TERRA, tsize=10.0)

    add_text(slide, lx + 0.16, 6.24, lw - 0.32, 0.44,
             "Chú ý: Nhánh 1 & 2 chạy được thuần CPU (PetLens 37). Nhánh 3 chỉ kích hoạt ở chế độ PETLENS_MODELS=v3.1 (hoặc models), trả status: 'rejected' và ẩn toàn bộ nhãn khi ngoài phạm vi.",
             font=FONT_SANS, size=8.4, color=MUTED, italic=True, align=PP_ALIGN.CENTER,
             line_spacing=1.18, margin=(0, 0, 0, 0))

    # Cột phải: Hình 19_resnet + Thẻ kiểm chứng GD+L2 tự viết
    rx, rw = MARGIN_X + lw + 0.28, CONTENT_W - lw - 0.28
    add_picture_fit(slide, "docs/figures/19_resnet.png", rx, 1.24, rw, 2.55,
                    frame=True, pad=0.06,
                    caption="Đường học ResNet-50 (8 epoch): chọn Epoch 4 có val cross-entropy thấp nhất (0,2199)")

    _, cy = add_card(slide, rx, 3.92, rw, 1.20,
                     title="Vì sao chọn Epoch 4 thay vì Epoch 8?",
                     kicker="Chống quá khớp", accent=TERRA, title_size=11.3)
    add_text(slide, rx + 0.12, cy + 0.01, rw - 0.24, 0.56,
             "Từ epoch 4 → 8, val acc tăng +1,13 đ% (93,68% → 94,81%) nhưng val loss tăng 0,2199 → 0,2394 trong khi train đạt 99,96%. Cross-entropy phạt nặng lỗi sai quá tự tin — rất quan trọng cho cổng OOD.",
             font=FONT_SANS, size=8.9, color=INK, line_spacing=1.15, margin=(0, 0, 0, 0))

    _, cy2 = add_card(slide, rx, 5.24, rw, 1.58,
                      title="Kiểm chứng thuật toán tự cài đặt (From Scratch)",
                      kicker="petlens/manual.py · GD + L2", accent=FOREST, title_size=11.3)
    add_rich_bullets(slide, rx + 0.08, cy2 + 0.02, rw - 0.16, 1.00, [
        ("Tính tay 1 bước (2 mẫu): ", "Khớp nghiệm giải tích Logistic & Softmax sai số < 10⁻¹²."),
        ("Kiểm tra đạo hàm số: ", "Sai phân hữu hạn (có phạt L2 & trọng số mẫu) sai số < 10⁻⁶."),
        ("Đối chiếu scikit-learn: ", "Dùng chung trọng số → xác suất lệch tối đa 2,2 × 10⁻¹⁶."),
        ("Xuất trọng số chính: ", "Dùng L-BFGS (ổn định hội tụ); GD kiểm tra ở Phụ lục A1."),
    ], size=9.0, bullet_color=FOREST, space_after=2.6, line_spacing=1.12)

    add_notes(slide, """[3:55 – 4:45 | 50 giây]
- Cốt lõi của hệ thống là ResNet-50 khởi tạo từ IMAGENET1K_V2. Ta đóng băng conv1..layer2 và chỉ tinh chỉnh layer3, layer4 cùng lớp phân loại trong 8 epoch trên Colab T4 (~2,5 phút).
- Vector GAP 2.048 chiều được chuẩn hóa L2 để nuôi 3 nhánh tuyến tính song song: Softmax 37 giống, 3 Logistic ngoại hình, và cổng OOD (chỉ bật ở V3/V3.1).
- Ở biểu đồ đường học, ta chủ động chọn checkpoint Epoch 4 thay vì Epoch 8 vì sau epoch 4 validation loss tăng trở lại (0,2199 → 0,2394) dù accuracy tăng nhẹ — biểu hiện sớm của overfitting và dự đoán quá tự tin.
- Về phần thuật toán môn học, nhóm đã tự cài đặt Gradient Descent + L2 trong petlens/manual.py: kiểm tra 1 bước tính tay sai số <10⁻¹², đạo hàm số <10⁻⁶, và khi cùng trọng số thì xác suất khớp L-BFGS đến 2,2×10⁻¹⁶.
- [Chuyển ý]: Bây giờ ta đi lần lượt vào kết quả từng nhánh, bắt đầu từ PetLens 37.""")


def build_slide_07_breed37(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_chrome(slide, "Chương 4  ·  Mục 4.4 & 4.6.8 · Phân loại 37 giống & PetLens 37 (T-scaling)",
                 "Phân loại 37 giống, so sánh ứng viên & hiệu chỉnh nhiệt độ",
                 "07 / 15", "4:45 – 5:40")

    # Dải 4 KPI trên cùng
    kw = (CONTENT_W - 0.42) / 4
    kpis = [
        ("95,36%", "Top-1 trên Oxford test", "1.048 / 1.099 ảnh đúng trước lọc", NAVY),
        ("99,09%", "Top-3 trên Oxford test", "41 / 51 lỗi vẫn nằm trong Top-3", FOREST),
        ("95,37%", "Macro-F1 (37 giống)", "P: 95,59% · R: 95,31%", UMBER),
        ("0,19035", "Log loss sau hiệu chỉnh", "Giảm từ 0,19212 (T = 0,8871)", NAVY),
    ]
    for i, (val, lbl, sub, acc) in enumerate(kpis):
        add_kpi_card(slide, MARGIN_X + i * (kw + 0.14), 1.24, kw, 1.02, val, lbl, sub, accent=acc, value_size=22)

    # Trái giữa: Thiết kế thí nghiệm + Bảng 4 dòng test
    lx, lw = MARGIN_X, 6.85
    add_text(slide, lx, 2.44, lw, 0.22,
             "SO SÁNH TRÊN CÙNG 1.099 ẢNH OXFORD TEST (CỐ ĐỊNH ENCODER GPU GỐC)",
             font=FONT_SANS, size=8.5, color=UMBER, bold=True, margin=(0, 0, 0, 0))
    headers = ["Cấu hình", "Đúng", "Top-1", "Top-3", "Macro-F1", "Log loss", "ECE"]
    rows = [
        ["V3 gốc (T = 1,0)", "1.048", "95,36%", "99,09%", "95,37%", "0,19212", "1,52%"],
        ["Demo PetLens 37\n(V3, 1 hướng, T = 0,8871)", "1.048", "95,36%", "99,09%", "95,37%", "0,19035", "1,62%"],
        ["Ứng viên (C=1000, 2 hướng)\ntrước hiệu chỉnh (T = 1,0)", "1.045", "95,09%", "98,73%", "95,09%", "0,24345", "2,89%"],
        ["Ứng viên (C=1000, 2 hướng)\nsau hiệu chỉnh (T = 1,1273)", "1.045", "95,09%", "98,73%", "95,09%", "0,22407", "2,45%"],
    ]
    aligns = [PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * 6
    add_table(slide, lx, 2.70,
              col_widths=[2.45, 0.65, 0.74, 0.74, 0.79, 0.78, 0.70],
              row_heights=[0.38, 0.44, 0.56, 0.56, 0.56],
              headers=headers, rows=rows, alignments=aligns,
              font_size=8.9, header_size=8.8, bold_cols={0},
              highlight_rows={1: FOREST_SOFT})

    # Phân tích cặp lỗi & bootstrap
    _, cy = add_card(slide, lx, 5.26, lw, 1.58,
                     title="Quyết định triển khai trung thực (sau khi xem test)",
                     kicker="Paired comparison & Bootstrap 95% CI", accent=UMBER, title_size=11.2)
    add_rich_bullets(slide, lx + 0.08, cy + 0.01, lw - 0.16, 0.96, [
        ("Trên 886 ảnh val: ", "C=1.000 + lật ngang thắng (842/886, +1 so với C=100 flip, +7 so với V3 gốc)."),
        ("Trên 1.099 ảnh test: ", "Ứng viên sửa 5 lỗi nhưng thêm 8 lỗi mới (−3 ảnh, CI 95% [−0,91, +0,36] đ%, chứa 0)."),
        ("Quyết định: ", "Giữ V3 một hướng + T = 0,8871 cho demo CPU (giảm 2× chi phí suy luận). Công bố rõ đây là quyết định sau test."),
    ], size=8.85, bullet_color=UMBER, space_after=2.6, line_spacing=1.13)

    # Phải giữa: Biểu đồ độ tin cậy 33_reliability.png
    rx, rw = MARGIN_X + lw + 0.28, CONTENT_W - lw - 0.28
    add_picture_fit(slide, "docs/figures/33_reliability.png", rx, 2.44, rw, 3.85,
                    frame=True, pad=0.06,
                    caption="Biểu đồ độ tin cậy (1.099 ảnh Oxford trước lọc): log loss giảm, ECE tăng nhẹ")

    add_rect(slide, rx, 6.38, rw, 0.46, fill=SAND, border=RULE, border_pt=0.6)
    add_text(slide, rx + 0.10, 6.42, rw - 0.20, 0.38,
             "T > 0 giữ nguyên thứ hạng Top-1; các khoảng điểm thấp có rất ít ảnh nên ECE dao động.",
             font=FONT_SANS, size=8.4, color=INK, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.12, margin=(0, 0, 0, 0))

    add_notes(slide, """[4:45 – 5:40 | 55 giây]
- Ở nhánh PetLens 37, ta cố định bộ trích đặc trưng ResNet-50 từ lượt GPU gốc để chạy thuần CPU và thử học lại Softmax trên đủ 5.130 ảnh train với 4 mức C và tùy chọn lật ngang (TTA 2 hướng).
- Trên 886 ảnh validation, C=1.000 hai hướng đứng đầu (842/886). Sau đó khớp nhiệt độ toàn cục T=1,1273 trên 213 ảnh riêng.
- Tuy nhiên khi mở test (1.099 ảnh Oxford), ứng viên sửa được 5 lỗi nhưng lại làm sai thêm 8 ảnh mới — chênh lệch −3 ảnh, khoảng bootstrap 95% từ −0,91 đến +0,36 điểm %, chưa có ý nghĩa thống kê.
- Vì vậy nhóm quyết định giữ nguyên bộ phân loại V3 một hướng kết hợp T=0,8871 cho bản demo CPU mặc định: đạt 95,36% Top-1, 99,09% Top-3, 95,37% Macro-F1 và giảm log loss từ 0,1921 xuống 0,1904 (dù ECE tăng nhẹ 0,10 điểm %). Ta ghi rõ đây là quyết định sau khi xem test.
- [Chuyển ý]: Mô hình vẫn sai 51 ảnh — ta xem nó nhầm những giống nào ở slide sau.""")


def build_slide_08_errors37(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_chrome(slide, "Chương 4  ·  Mục 4.6.1 · Phân tích sai số 37 giống",
                 "Ma trận nhầm lẫn 37×37 và các ca sai tự tin cao",
                 "08 / 15", "5:40 – 6:30")

    # Cột trái: Ma trận nhầm lẫn 37×37 (tỷ lệ gần vuông 1.104)
    add_picture_fit(slide, "docs/figures/21_confusion.png", MARGIN_X, 1.24, 5.95, 5.62,
                    frame=True, pad=0.06,
                    caption="Ma trận nhầm lẫn 37 lớp trên 1.099 ảnh Oxford test (đường chéo: 1.048 ảnh đúng)")

    # Cột phải: 2 KPI + 3 cặp nhầm + bảng lỗi tự tin cao + bài học
    rx, rw = MARGIN_X + 6.22, CONTENT_W - 6.22
    kw = (rw - 0.16) / 2
    add_kpi_card(slide, rx, 1.24, kw, 0.96, "41 / 51", "Lỗi Top-1 đúng trong Top-3",
                 "80,4% ca sai vẫn gợi ý đúng ở hạng 2–3", accent=FOREST, value_size=22)
    add_kpi_card(slide, rx + kw + 0.16, 1.24, kw, 0.96, "17 / 51", "Sai dù điểm ≥ 90%",
                 "Cảnh báo: Softmax cao ≠ chắc chắn đúng", accent=TERRA, value_size=22)

    # 3 cặp nhầm nhiều nhất
    _, cy = add_card(slide, rx, 2.34, rw, 1.58,
                     title="Các cặp giống dễ nhầm nhất (thật → dự đoán)",
                     kicker="Mẫu sai có hệ thống", accent=UMBER, title_size=11.3)
    add_rich_bullets(slide, rx + 0.08, cy + 0.02, rw - 0.16, 0.96, [
        ("Ragdoll → Birman (4 ảnh): ", "Mèo lông dài màu point, mặt & mắt xanh rất gần nhau."),
        ("Pit Bull → Staffordshire (3 ảnh): ", "Cấu trúc đầu và cơ bắp gần như chồng lấn."),
        ("Egyptian Mau → Bengal (3 ảnh): ", "Cùng hoa văn đốm tương phản mạnh trên lông ngắn."),
    ], size=9.2, bullet_color=UMBER, space_after=3.2, line_spacing=1.14)

    # Bảng 4 lỗi tự tin cao nhất (runs/breed37/demo/errors.csv)
    add_text(slide, rx, 4.06, rw, 0.22,
             "4 CA DỰ ĐOÁN SAI CÓ ĐIỂM CAO NHẤT (DEMO PETLENS 37, T = 0,8871)",
             font=FONT_SANS, size=8.2, color=TERRA, bold=True, margin=(0, 0, 0, 0))
    headers = ["Mã ảnh", "Nhãn thật", "Dự đoán Top-1", "p1", "Hạng thật"]
    rows = [
        ["english_setter_37", "English Setter", "English Cocker Spaniel", "99,88%", "Top-2"],
        ["chihuahua_146", "Chihuahua", "Miniature Pinscher", "99,64%", "Top-3"],
        ["boxer_59  (mẫu demo)", "Boxer", "American Bulldog", "99,54%", "Top-2"],
        ["staffordshire_..._27", "Staffordshire Bull", "American Pit Bull", "99,46%", "Top-2"],
    ]
    aligns = [PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.CENTER]
    add_table(slide, rx, 4.32,
              col_widths=[1.62, 1.32, 1.65, 0.68, 0.74],
              row_heights=[0.34, 0.34, 0.34, 0.34, 0.34],
              headers=headers, rows=rows, alignments=aligns,
              font_size=8.6, header_size=8.6,
              row_colors={(0, 3): TERRA, (1, 3): TERRA, (2, 3): TERRA, (3, 3): TERRA},
              highlight_rows={2: TERRA_SOFT})

    # Hộp rút ra
    add_rect(slide, rx, 6.18, rw, 0.68, fill=SAND, border=RULE, border_pt=0.65)
    add_text(slide, rx + 0.14, 6.23, rw - 0.28, 0.58,
             "Ý nghĩa sản phẩm: Ảnh boxer_59 được đưa thẳng vào thư viện mẫu demo để minh họa cho người dùng rằng xác suất Softmax 99,54% chỉ là độ ưu tiên tương đối trong 37 lớp, vẫn có thể sai.",
             font=FONT_SANS, size=9.0, color=INK, anchor=MSO_ANCHOR.MIDDLE,
             line_spacing=1.18, margin=(0, 0, 0, 0))

    add_notes(slide, """[5:40 – 6:30 | 50 giây]
- Ma trận nhầm lẫn 37×37 rất sạch trên đường chéo (1.048/1.099 ảnh đúng). Những ô lệch rõ nhất đều là các cặp giống thực sự gần nhau về hình thái: Ragdoll nhầm Birman (4 ảnh), Pit Bull nhầm Staffordshire (3 ảnh), và Egyptian Mau nhầm Bengal (3 ảnh).
- Đáng chú ý có tới 41/51 lỗi Top-1 vẫn giữ nhãn thật ở Top-2 hoặc Top-3 — lý do giao diện luôn hiển thị Top-3 thay vì 1 nhãn duy nhất.
- Đồng thời có 17 ca sai dù điểm ≥90%, điển hình là english_setter_37 (99,88%) và boxer_59 (99,54%) — ca được đưa trực tiếp vào bộ ảnh mẫu để giải thích minh bạch khi demo.
- [Chuyển ý]: Bây giờ chuyển sang nhánh 2 — dự đoán 3 đặc điểm ngoại hình và quy trình kiểm chứng 407 nhãn bằng người duyệt mù.""")


def build_slide_09_attributes(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_chrome(slide, "Chương 4  ·  Mục 4.6.8 · Kiểm chứng mù 407 nhãn & bản vá V3.1",
                 "Kiểm chứng mù 407 nhãn ngoại hình và bản vá mảng trắng V3.1",
                 "09 / 15", "6:30 – 7:25")

    # Hàng trên: 3 thẻ Cohen's κ trên 399 ảnh mù
    add_text(slide, MARGIN_X, 1.22, CONTENT_W, 0.22,
             "KẾT QUẢ DUYỆT MÙ AI VS NGƯỜI (399 / 407 ẢNH ẨN GỢI Ý HOÀN TOÀN · 8 ẢNH CÓ XEM GỢI Ý TÁCH RIÊNG)",
             font=FONT_SANS, size=8.4, color=UMBER, bold=True, margin=(0, 0, 0, 0))
    kw = (CONTENT_W - 0.36) / 3
    kappa_cards = [
        ("κ = 0,769", "Dáng tai (ear_shape)", "Đồng thuận 3 lớp: 87,22%  ·  CI [0,715; 0,822]\nKhi cùng rõ (n=352): 98,01% (κ = 0,960)", FOREST),
        ("κ = 0,733", "Độ dài lông (coat_length)", "Đồng thuận 3 lớp: 85,21%  ·  CI [0,673; 0,788]\nKhi cùng rõ (n=356): 95,51% (κ = 0,910)", NAVY),
        ("κ = 0,381", "Mảng lông trắng (white_patch)", "Đồng thuận 3 lớp: 63,66%  ·  CI [0,309; 0,449]\nKhi cùng rõ (n=334): 75,45% (69 AI=Không/Người=Có)", TERRA),
    ]
    for i, (val, lbl, sub, acc) in enumerate(kappa_cards):
        add_kpi_card(slide, MARGIN_X + i * (kw + 0.18), 1.48, kw, 1.18, val, lbl, sub,
                     accent=acc, fill=TERRA_SOFT if i == 2 else CARD, value_size=24)

    # Trái dưới: Bảng so sánh V3 vs V3.1 trên 57 ảnh test mù rõ
    lx, lw = MARGIN_X, 6.75
    add_text(slide, lx, 2.88, lw, 0.22,
             "ĐỐI CHIẾU MẢNG TRẮNG TRÊN CÙNG 57 ẢNH TEST MÙ CÓ NHÃN RÕ (38 CÓ · 19 KHÔNG)",
             font=FONT_SANS, size=8.4, color=UMBER, bold=True, margin=(0, 0, 0, 0))
    headers = ["Chỉ số mảng trắng (white_patch)", "V3 (nhãn AI)", "V3.1 (nhãn người)", "Chênh lệch"]
    rows = [
        ["Đúng khi buộc trả lời nhị phân (n=57)", "42 / 57", "49 / 57", "+7 ảnh"],
        ["Macro-F1 nhị phân trước lọc (n=57)", "73,16%", "84,21%", "+11,05 đ%"],
        ["Số ảnh trả lời rõ sau lọc cổng", "46 (80,70%)", "48 (84,21%)", "+2 ảnh"],
        ["Đúng / sai / chưa chắc / từ chối", "36 / 10 / 9 / 2", "44 / 4 / 7 / 2", "+8 đúng, −6 sai"],
        ["Đúng sau lọc trên đủ 57 ảnh", "63,16%", "77,19%", "+14,03 đ%"],
        ["Macro-F1 trên câu trả lời rõ sau lọc*", "77,88% (n=46)", "90,30% (n=48)", "+12,42 đ%"],
        ["Theo nhóm thật (Có 38 / Không 19)", "21/38 · 15/19", "31/38 · 13/19", "+10 Có, −2 Không"],
    ]
    aligns = [PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.RIGHT]
    add_table(slide, lx, 3.14,
              col_widths=[2.95, 1.25, 1.35, 1.20],
              row_heights=[0.38, 0.41, 0.41, 0.41, 0.41, 0.41, 0.41, 0.41],
              headers=headers, rows=rows, alignments=aligns,
              font_size=9.1, header_size=9.0, bold_cols={0},
              highlight_rows={4: FOREST_SOFT},
              row_colors={(r, 3): FOREST for r in range(6)})

    add_text(slide, lx, 6.46, lw, 0.38,
             "*Trên 42 ảnh cả hai phiên bản cùng trả lời rõ: V3 đúng 33/42, V3.1 đúng 40/42. Hai giá trị Macro-F1 hiển thị dùng tập con hơi khác nhau.",
             font=FONT_SANS, size=8.3, color=MUTED, italic=True, line_spacing=1.15, margin=(0, 0, 0, 0))

    # Phải dưới: Tại sao chỉ vá white_patch + giới hạn
    rx, rw = MARGIN_X + lw + 0.28, CONTENT_W - lw - 0.28
    _, cy = add_card(slide, rx, 2.88, rw, 2.06,
                     title="Vì sao V3.1 chỉ thay nhánh mảng trắng?",
                     kicker="Quyết định thực nghiệm", accent=FOREST, title_size=11.3)
    add_rich_bullets(slide, rx + 0.08, cy + 0.02, rw - 0.16, 1.36, [
        ("Dáng tai (n=58 test mù): ", "AI 92,97% → người 91,17% (4 → 5 lỗi) ⇒ giữ V3."),
        ("Độ dài lông (n=60 test mù): ", "AI 95,00% → người 91,66% (3 → 5 lỗi) ⇒ giữ V3."),
        ("Mảng trắng (n=57 test mù): ", "AI 73,16% → người 84,21% (15 → 8 lỗi; sửa 11, thêm 4)."),
        ("Ngưỡng tin cậy V3.1: ", "Chọn 0,70 trên 59 val mù (F1 90,99%, phủ 83,05%)."),
    ], size=9.0, bullet_color=FOREST, space_after=3.2, line_spacing=1.13)

    _, cy2 = add_card(slide, rx, 5.08, rw, 1.76,
                      title="Giới hạn & minh bạch kiểm chứng",
                      kicker="Cần làm tiếp", accent=TERRA, title_size=11.2)
    add_rich_bullets(slide, rx + 0.08, cy2 + 0.02, rw - 0.16, 1.08, [
        ("Bất định lấy mẫu: ", "CI bootstrap 95% của chênh lệch Macro-F1 test là [−1,61, +24,04] đ% (còn chứa 0)."),
        ("Cần người duyệt thứ 2: ", "Đo đồng thuận inter-annotator cho ca lông kem / phản chiếu sáng."),
        ("Hiển thị so sánh: ", "Giao diện V3.1 in song song white_patch V3 để đối chiếu trực tiếp."),
    ], size=9.0, bullet_color=TERRA, space_after=3.0, line_spacing=1.13)

    add_notes(slide, """[6:30 – 7:25 | 55 giây]
- Vì 407 nhãn ngoại hình ban đầu do AI gán, nhóm xây dựng hẳn một ứng dụng web duyệt mù (tools/review_attributes.py) ẩn mặc định nhãn AI để tránh thiên lệch neo giữ.
- Đã duyệt đủ 407/407 ảnh (399 ảnh mù hoàn toàn). Dáng tai và độ dài lông đồng thuận rất cao (κ = 0,769 và 0,733), riêng mảng lông trắng thấp nhất (κ = 0,381; 69 ảnh AI ghi Không nhưng người ghi Có).
- Khi huấn luyện lại bằng nhãn người trên đặc trưng của lượt GPU gốc cố định, chỉ nhánh mảng trắng tăng rõ rệt (73,16% → 84,21%), còn tai và lông giảm nhẹ. Do đó V3.1 chỉ thay đúng 3 tham số của nhánh mảng trắng.
- Trên giao diện V3.1, số câu trả lời mảng trắng đúng sau lọc tăng từ 36 lên 44 trên 57 ảnh test mù rõ. Ta vẫn ghi rõ CI 95% còn chứa 0 và cần người duyệt thứ hai.
- [Chuyển ý]: Bây giờ đến nhánh 3 — hành trình phát triển cổng từ chối OOD.""")


def build_slide_10_ood(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_chrome(slide, "Chương 4  ·  Mục 4.5.3–4.5.4 · Tiến hóa cổng từ chối OOD",
                 "Tiến hóa cổng từ chối: Max-Softmax → CLIP → Mốc trước V3 → V3",
                 "10 / 15", "7:25 – 8:20")

    # Trái trên: Bảng tiến hóa
    lx, lw = MARGIN_X, 8.25
    add_text(slide, lx, 1.22, lw, 0.22,
             "SO SÁNH TỶ LỆ NHẬN ẢNH QUEN & TỪ CHỐI GIỐNG LẠ QUA CÁC THẾ HỆ (MỤC TIÊU ≥ 90%)",
             font=FONT_SANS, size=8.4, color=UMBER, bold=True, margin=(0, 0, 0, 0))
    headers = ["Phiên bản cổng OOD", "Test 1.249\nNhận quen", "Test 1.249\nLoại lạ", "324 ngoài Oxford\nNhận quen", "324 ngoài Oxford\nLoại lạ"]
    rows = [
        ["A0 · Max-Softmax (Hendrycks)", "69,61%", "97,89%", "48,80%", "81,01%"],
        ["A1 · ResNet 2-tín hiệu Logistic", "77,56%", "95,79%", "60,84%", "74,05%"],
        ["A2 · ResNet + CLIP text-margin", "88,34%", "88,42%", "78,92%", "78,48%"],
        ["Mốc trước V3 (+SigLIP2 mèo)", "92,05%", "96,84%", "81,93%", "77,85%"],
        ["A5 · Full V3 (xuất xưởng)", "93,64%", "93,68%", "86,75%", "93,04%"],
    ]
    aligns = [PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * 4
    add_table(slide, lx, 1.48,
              col_widths=[3.25, 1.20, 1.15, 1.35, 1.30],
              row_heights=[0.44, 0.37, 0.37, 0.37, 0.37, 0.40],
              headers=headers, rows=rows, alignments=aligns,
              font_size=9.3, header_size=8.8, bold_cols={0},
              highlight_rows={4: FOREST_SOFT})

    # Phải trên: 3 thẻ tác động dọc
    rx, rw = MARGIN_X + lw + 0.25, CONTENT_W - lw - 0.25
    add_kpi_card(slide, rx, 1.22, rw, 0.80, "93,64% / 93,68%",
                 "Đạt cả 2 mục tiêu ≥90% (Test 1.249)", accent=FOREST, value_size=18.5)
    add_kpi_card(slide, rx, 2.11, rw, 0.80, "0 / 836",
                 "Ảnh chó đổi quyết định so với T4+CLIP", accent=NAVY, value_size=19.5)
    add_kpi_card(slide, rx, 3.00, rw, 0.80, "77,25% → 90,72%",
                 "Oxford trả đúng toàn hệ thống (997/1.099)", accent=UMBER, value_size=18.0)

    # Hàng dưới: Hình 28b_v3_external.png (tỷ lệ 2.597 → rộng 12.23 cao ~2.80)
    add_picture_fit(slide, "docs/figures/28b_v3_external.png", MARGIN_X, 3.96, 8.95, 2.90,
                    frame=True, pad=0.06,
                    caption='Đối chiếu V3 với mốc trước V3 (nhãn "Mốc 5.9" trên biểu đồ) — đợt 2 riêng: 88,57% nhận quen / 98,48% loại lạ')

    # Thẻ lưu ý nhỏ bên phải hình 28b
    nx, nw = MARGIN_X + 9.20, CONTENT_W - 9.20
    _, ny = add_card(slide, nx, 3.96, nw, 2.90,
                     title="Phân biệt 2 con số dễ nhầm",
                     kicker="Đánh giá trung thực", accent=TERRA, title_size=11.0)
    add_rich_bullets(slide, nx + 0.08, ny + 0.06, nw - 0.16, 2.05, [
        ("Mở cổng ≠ đoán đúng: ", "Trên 166 ảnh mèo quen ngoài Oxford, V3 nhận 144 (86,75%) và đoán đúng giống 132/166 (79,52%)."),
        ("Định tuyến động: ", "Chỉ gọi SigLIP2 khi ResNet-50 và CLIP cùng đoán mèo → bảo vệ nguyên vẹn nhánh chó."),
        ("Chú ý đợt 2 (98,48%): ", "Cả 5 giống lạ đợt 2 đã có mẫu âm khi học V3 → cần kiểm tra giống chưa gặp (slide sau)."),
    ], size=9.1, bullet_color=TERRA, space_after=5.5, line_spacing=1.16)

    add_notes(slide, """[7:25 – 8:20 | 55 giây]
- Bảng trên cho thấy từng bước nâng cấp cổng từ chối OOD: từ Max-Softmax (chỉ nhận 48,80% mèo quen ngoài Oxford), thêm ResNet 2 tín hiệu, rồi CLIP text-margin, rồi SigLIP2 cho nhánh mèo (mốc trước V3), và cuối cùng là V3 kết hợp margin + vector ảnh.
- Trên test 1.249 ảnh, V3 đạt đồng thời 93,64% nhận quen và 93,68% loại lạ, nâng tỷ lệ ảnh Oxford hiển thị đúng từ 77,25% (mốc T4 ban đầu) lên 90,72% (997/1.099), chỉ còn ẩn 51 dự đoán đúng. Đặc biệt 0/836 ảnh chó bị thay đổi quyết định.
- Ta cũng tách bạch rõ: trên 166 mèo quen ngoài Oxford, nhận qua cổng là 144 ảnh (86,75%) nhưng trả đúng giống là 132 ảnh (79,52%).
- [Chuyển ý]: Một câu hỏi phản biện quan trọng: 98,48% loại lạ ở đợt 2 có giữ được trên giống mèo hoàn toàn chưa từng thấy không? Ta xem slide 11.""")


def build_slide_11_unseen(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_chrome(slide, "Chương 4  ·  Mục 4.6.7–4.6.8 · Giống mèo chưa gặp & Leave-Breeds-Out CV",
                 "Giống mèo hoàn toàn chưa gặp & Leave-Breeds-Out CV",
                 "11 / 15", "8:20 – 9:10")

    # Hero visual: Hình 29_unseen_cat_breeds.png (rộng 12.23, tỷ lệ 2.687 → ~4.05 cao)
    add_picture_fit(slide, "docs/figures/29_unseen_cat_breeds.png", MARGIN_X, 1.24, CONTENT_W, 3.86,
                    frame=True, pad=0.07,
                    caption="Khả năng từ chối theo 3 tầng độ lạ held-out (trái) và đối chiếu Leave-Breeds-Out CV vs StratifiedGroupKFold (phải)")

    # 3 thẻ phân tích cân đối bên dưới
    cw = (CONTENT_W - 0.36) / 3
    cy0, ch = 5.26, 1.60

    _, y1 = add_card(slide, MARGIN_X, cy0, cw, ch,
                     title="Tách 3 tầng độ lạ (n = 201 mèo lạ)",
                     kicker="Chống thiên lệch từ vựng CLIP", accent=NAVY, title_size=11.0)
    add_rich_bullets(slide, MARGIN_X + 0.08, y1 + 0.02, cw - 0.16, 0.96, [
        ("T1 · Đã có mẫu âm (n=160): ", "93,75% (150/160)."),
        ("T2 · Chưa học, có tên CLIP (n=25): ", "80,00% (20/25)."),
        ("T3 · Zero-shot ngoài CLIP (n=16): ", "81,25% (13/16) — Lykoi 3/3, German Rex 2/2, European Shorthair 4/4."),
    ], size=8.9, bullet_color=NAVY, space_after=3.5, line_spacing=1.14)

    _, y2 = add_card(slide, MARGIN_X + cw + 0.18, cy0, cw, ch,
                     title="Phát hiện Leave-Breeds-Out CV",
                     kicker="So sánh trên 772 ảnh phát triển", accent=TERRA, title_size=11.0)
    add_rich_bullets(slide, MARGIN_X + cw + 0.26, y2 + 0.02, cw - 0.16, 0.96, [
        ("V3 (margin + visual): ", "Tụt từ 90,67% (SGK) xuống 68,39% (LBO, AUC 0,738)."),
        ("Chỉ vector ảnh: ", "Tụt mạnh xuống 45,60% (AUC 0,411)."),
        ("V2 (margin thuần ngữ nghĩa): ", "Bền nhất trên giống mới: 79,27% (AUC 0,867)."),
    ], size=8.9, bullet_color=TERRA, space_after=3.5, line_spacing=1.14)

    _, y3 = add_card(slide, MARGIN_X + 2 * (cw + 0.18), cy0, cw, ch,
                     title="Kết luận khoa học trung thực",
                     kicker="Giới hạn tổng quát hóa", accent=UMBER, title_size=11.0)
    add_rich_bullets(slide, MARGIN_X + 2 * (cw + 0.18) + 0.08, y3 + 0.02, cw - 0.16, 0.96, [
        ("Gộp T2 + T3 (n=41, 10 giống): ", "Đạt 80,49% (33/41)."),
        ("Cluster-bootstrap 95% CI: ", "[68,57%, 90,63%] theo 10 cụm giống."),
        ("Ý nghĩa: ", "Vector ảnh học tốt giống quen âm nhưng chưa giải quyết triệt để giống lạ hoàn toàn mới."),
    ], size=8.9, bullet_color=UMBER, space_after=3.5, line_spacing=1.14)

    add_notes(slide, """[8:20 – 9:10 | 50 giây]
- Đây là thí nghiệm phản biện quan trọng nhất của đồ án. Cả 5 giống lạ trong đợt 2 đều đã xuất hiện ở tập học V3, nên 98,48% chưa chứng minh khả năng tổng quát hóa sang giống hoàn toàn mới.
- Ta tách 201 ảnh mèo lạ held-out thành 3 tầng: T1 đã học mẫu âm (93,75%), T2 chưa học nhưng có trong clip_labels.txt (80,00%), và T3 zero-shot không có trong clip_labels.txt (81,25%, gồm Lykoi, Don Sphynx, German Rex...).
- Ở biểu đồ phải, kiểm tra chéo Leave-Breeds-Out phát hiện điểm yếu then chốt: vector ảnh khiến V3 giảm từ 90,67% xuống 68,39% trên giống hoàn toàn mới, trong khi điểm margin thuần ngữ nghĩa (V2) bền vững hơn ở 79,27% (AUC 0,867).
- Vì vậy nhóm báo cáo trung thực: V3 đạt 80,49% (CI 95% [68,57%, 90,63%]) trên 41 ảnh chưa gặp — chưa tuyên bố giải quyết triệt để OOD mới hoàn toàn.
- [Chuyển ý]: Để biết chính xác mỗi thành phần đóng góp bao nhiêu và kết quả có ổn định không, ta xem Ablation & đa seed.""")


def build_slide_12_ablation_stability(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_chrome(slide, "Chương 4  ·  Mục 4.6.6 & 4.6.8 · Ablation từng thành phần & độ ổn định đa seed",
                 "Ablation từng thành phần, đa seed và Bootstrap 95% CI",
                 "12 / 15", "9:10 – 9:55")

    # Hàng trên: Hình 30_ablation_gate.png (đã sửa trục & legend) + Thẻ tóm tắt
    add_picture_fit(slide, "docs/figures/30_ablation_gate.png", MARGIN_X, 1.22, 8.20, 2.74,
                    frame=True, pad=0.05,
                    caption="Ablation lũy tiến A0→A5 (trái) và loại bỏ đúng 1 yếu tố trên cùng 772 ảnh & 5 fold (phải)")

    rx, rw = MARGIN_X + 8.42, CONTENT_W - 8.42
    _, cy = add_card(slide, rx, 1.22, rw, 2.74,
                     title="Đóng góp định lượng",
                     kicker="Ablation Study", accent=NAVY, title_size=11.5)
    add_rich_bullets(slide, rx + 0.08, cy + 0.04, rw - 0.16, 1.98, [
        ("− SigLIP2 (mèo): ", "Loại 41 giống chưa gặp tụt 17,08 đ% (80,49% → 63,41%)."),
        ("− Điểm margin: ", "Loại lạ 324 ảnh tụt 10,76 đ%; 41 chưa gặp tụt 12,20 đ%."),
        ("− Trọng số nguồn: ", "Mất đồng thời nhận quen & loại lạ ngoài Oxford."),
        ("So thuật toán (cùng X): ", "Logistic > Cây QĐ (d=5) & Bernoulli NB; nhỉnh hơn PCA-64."),
        ("ResNet & chuẩn hóa L2: ", "Fine-tune +1,46 đ% Top-1; L2 giảm NLL −0,1232."),
    ], size=8.9, bullet_color=NAVY, space_after=4.5, line_spacing=1.14)

    # Hàng dưới: Hình 32_stability_multiseed.png + Bảng tổng hợp đa seed
    add_picture_fit(slide, "docs/figures/32_stability_multiseed.png", MARGIN_X, 4.14, 8.20, 2.72,
                    frame=True, pad=0.05,
                    caption="Độ ổn định qua 10 seed chia fold (trái) và khoảng tin cậy Bootstrap 95% (5.000 lượt, phải)")

    _, cy2 = add_card(slide, rx, 4.14, rw, 2.72,
                      title="Độ ổn định đa seed",
                      kicker="Reproducibility", accent=FOREST, title_size=11.5)
    headers = ["Thử nghiệm", "Mean ± Std"]
    rows = [
        ["3-seed GPU ResNet\nOxford Top-1", "94,78% ± 0,71%"],
        ["3-seed GPU ResNet\nMacro-F1", "94,76% ± 0,73%"],
        ["10-seed Cat Gate\nTest 1.249 quen/lạ", "93,56 ± 0,35%\n93,47 ± 0,66%"],
        ["10-seed Cat Gate\nĐợt 2 loại lạ", "98,48% ± 0,00%"],
        ["5-seed GD+L2\nTest Accuracy", "94,45%–94,54%"],
    ]
    add_table(slide, rx + 0.10, cy2 - 0.01,
              col_widths=[rw - 1.56, 1.36],
              row_heights=[0.27, 0.34, 0.33, 0.38, 0.31, 0.31],
              headers=headers, rows=rows,
              alignments=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT],
              font_size=8.0, header_size=8.1, bold_cols={1})

    add_notes(slide, """[9:10 – 9:55 | 45 giây]
- Biểu đồ trên (30_ablation_gate.png) chứng minh từng thành phần đều có đóng góp thực sự: bỏ SigLIP2 làm khả năng loại 41 giống mèo chưa gặp giảm 17,08 điểm %; bỏ margin làm giảm 12,20 điểm %; và trên cùng ma trận đặc trưng, Logistic Regression vượt trội so với Cây quyết định (d=5) và Bernoulli Naive Bayes.
- Biểu đồ dưới kiểm tra độ ổn định: 3 seed ResNet-50 trên Colab T4 (42, 123, 2025) cho Top-1 94,78% ± 0,71%. Với 10 seed chia fold cho V3 Cat Gate, độ lệch chuẩn trên test chính và tập loại lạ chỉ 0,00% đến 0,86%. Riêng nhận quen đợt 2 (n=70) dao động 2,25% do cỡ mẫu nhỏ.
- [Chuyển ý]: Bây giờ ta sang Giai đoạn 5 — triển khai ứng dụng web Flask và chuyển sang phần Demo trực tiếp 4–5 phút.""")


def build_slide_13_demo(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_chrome(slide, "Giai đoạn 5  ·  Bước 13 · Triển khai sản phẩm & chuyển tiếp Demo",
                 "Ứng dụng web Flask trên CPU và kịch bản demo trực tiếp",
                 "13 / 15", "9:55 – 10:30  (+4′ Demo)")

    # Banner chuyển tiếp demo trực tiếp
    add_rect(slide, MARGIN_X, 1.24, CONTENT_W, 0.42, fill=NAVY, border=None, rounded=True)
    add_text(slide, MARGIN_X + 0.16, 1.29, CONTENT_W - 0.32, 0.32,
             "DEMO TRỰC TIẾP TRÊN TRÌNH DUYỆT  ·  http://127.0.0.1:5000  ·  XỬ LÝ HOÀN TOÀN CỤC BỘ (KHÔNG CẦN KẾT NỐI COLAB)",
             font=FONT_SANS, size=9.6, color=WHITE, bold=True,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))

    # 2 cột kịch bản demo: Phần A & Phần B
    cw = (CONTENT_W - 0.30) / 2
    _, cy1 = add_card(slide, MARGIN_X, 1.84, cw, 3.88,
                      title="Phần A · PetLens 37 (gọn nhẹ CPU · ~1 phút)",
                      kicker="Mặc định · python -X utf8 -B app.py", accent=NAVY, title_size=12.5)
    add_rich_bullets(slide, MARGIN_X + 0.10, cy1 + 0.10, cw - 0.20, 2.55, [
        ("1. American Bulldog: ", "Đọc Top-3 xác suất đã hiệu chỉnh (T = 0,8871) — tổng 3 lựa chọn có thể <100% vì còn 34 lớp."),
        ("2. Abyssinian & Bengal: ", "Phân biệt nhãn giống thật và 3 thuộc tính ngoại hình V3.1 độc lập."),
        ("3. Boxer (ca phản ví dụ): ", "Ảnh mẫu bị đoán nhầm American Bulldog dù điểm 99,54% → minh họa giới hạn Softmax."),
        ("4. Kiểm tra tự động: ", "Chạy tools.verify_37 đối chiếu 4 JPEG gốc, PNG/WebP và 4 ca lỗi (400 / 413)."),
    ], size=10.3, bullet_color=NAVY, space_after=8.0, line_spacing=1.22)
    add_rect(slide, MARGIN_X + 0.16, 5.10, cw - 0.32, 0.44, fill=NAVY_SOFT, border=NAVY, border_pt=0.6, rounded=True)
    add_text(slide, MARGIN_X + 0.24, 5.14, cw - 0.48, 0.36,
             "Ưu điểm: không cần tải CLIP / SigLIP2 (2,15 GB) · sẵn sàng chạy mọi máy Windows CPU.",
             font=FONT_SANS, size=8.9, color=NAVY, bold=True, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))

    rx = MARGIN_X + cw + 0.30
    _, cy2 = add_card(slide, rx, 1.84, cw, 3.88,
                      title="Phần B · PetLens V3 / V3.1 (đầy đủ OOD · ~3,5 phút)",
                      kicker="PETLENS_MODELS='models' (V3) hoặc 'v3.1' (so sánh)", accent=FOREST, title_size=12.0)
    add_rich_bullets(slide, rx + 0.10, cy2 + 0.10, cw - 0.20, 2.55, [
        ("1. V3 chuẩn báo cáo / V3.1: ", "Đặt 'models' khớp tuyệt đối bản nộp CSV; đặt 'v3.1' để so sánh song song mảng trắng V3.1 vs V3."),
        ("2. Cổng từ chối OOD: ", "Thử Lykoi (zero-shot ngoài clip_labels.txt), non_pet, chó lạ và chó lai → ẩn hoàn toàn nhãn."),
        ("3. Phản ví dụ thực tế: ", "Kéo giống lạ lọt cổng (commons_102987755) & ảnh quen bị từ chối nhầm (pit_bull_184)."),
        ("4. Độ bền đầu vào: ", "Ảnh xoay EXIF 90° tự sửa đúng hướng; dữ liệu rác trả HTTP 400."),
    ], size=10.0, bullet_color=FOREST, space_after=8.0, line_spacing=1.20)
    add_rect(slide, rx + 0.16, 5.10, cw - 0.32, 0.44, fill=FOREST_SOFT, border=FOREST, border_pt=0.6, rounded=True)
    add_text(slide, rx + 0.24, 5.14, cw - 0.48, 0.36,
             "Lưu ý: giữ nguyên định tuyến động — chỉ gọi SigLIP2 khi ResNet & CLIP cùng đoán mèo.",
             font=FONT_SANS, size=8.9, color=FOREST, bold=True, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))

    # Dải 4 KPI kiểm thử vận hành
    kw = (CONTENT_W - 0.42) / 4
    verif = [
        ("58 / 58", "Unit tests đạt 100%", "unittest discover -s tests", NAVY),
        ("34 / 34", "Ca khớp T4 ↔ Windows", "0 lệch quyết định & nhãn", FOREST),
        ("131 tệp", "Đối chiếu V3 ↔ V3.1", "104 nhận · 27 từ chối khớp", UMBER),
        ("0,5s / 1,5s", "Độ trễ CPU (chó / mèo)", "Mèo gọi thêm SigLIP2", NAVY),
    ]
    for i, (val, lbl, sub, acc) in enumerate(verif):
        add_kpi_card(slide, MARGIN_X + i * (kw + 0.14), 5.90, kw, 0.96, val, lbl, sub, accent=acc, value_size=19)

    add_notes(slide, """[9:55 – 10:30 giới thiệu + 10:30 – 14:00 DEMO TRỰC TIẾP | ~4 phút tổng]
- Bây giờ em xin chuyển sang trình diễn trực tiếp trên trình duyệt tại http://127.0.0.1:5000.
- Nếu máy phòng thi gọn nhẹ, bắt đầu với Phần A (PetLens 37, 1 phút): bấm American Bulldog, Abyssinian, Bengal và ca Boxer sai tự tin cao 99,54%.
- Trọng tâm demo là Phần B (PETLENS_MODELS=v3.1, ~3 phút): đối chiếu trực tiếp kết quả white_patch giữa V3.1 và V3 trên Abyssinian / Birman / pomeranian_173 & 6; thử Lykoi (từ chối zero-shot), non_pet, chó lai; kéo ảnh phản ví dụ và ảnh xoay EXIF.
- Lưu ý: nếu máy chậm, mở bảng kiểm chứng sẵn có tại runs/v3_1/flask_check.csv và runs/demo_pack/verified_cases.json.
- [Sau khi demo xong quay lại Slide 14 để tổng kết đánh giá sau demo.]""")


def build_slide_14_post_demo(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_chrome(slide, "Giai đoạn 5  ·  Đánh giá sau demo",
                 "Tổng hợp 14 ca kiểm thử Flask thực tế & phản ví dụ minh bạch",
                 "14 / 15", "14:00 – 14:35")

    # 4 thẻ tóm tắt 14 ca demo
    cw = (CONTENT_W - 0.36) / 4
    groups = [
        ("3 / 3", "Ca chuẩn (Accepted)", "american_bulldog_104 (494 ms)\nAbyssinian_133 (1.318 ms)\npit_bull_143 (576 ms)", FOREST),
        ("2 / 2", "Chưa đủ chắc (Unclear)", "Bengal_149 · white_patch unclear\nBirman_176 · V3 unclear / V3.1 Có", NAVY),
        ("4 / 4", "Từ chối đúng (OOD)", "Chó lạ · Lykoi (zero-shot)\nChó lai mixed · ảnh non_pet", UMBER),
        ("5 / 5", "Phản ví dụ & Biên", "1 False Accept · 1 False Reject\nBoxer 99% sai · EXIF · HTTP 400", TERRA),
    ]
    for i, (val, lbl, sub, acc) in enumerate(groups):
        add_kpi_card(slide, MARGIN_X + i * (cw + 0.12), 1.22, cw, 1.26, val, lbl, sub,
                     accent=acc, fill=TERRA_SOFT if i == 3 else CARD, value_size=21.5)

    # Hình 22b_v3_errors.png (của lượt V3 GPU gốc — khớp tuyệt đối báo cáo cuối kỳ)
    add_picture_fit(slide, "docs/figures/22b_v3_errors.png", MARGIN_X, 2.60, 8.85, 4.22,
                    frame=True, pad=0.06,
                    caption="Bốn nhóm sai số của V3 (bản GPU gốc): sai giống sau lọc (n=39), từ chối nhầm (n=72), giống lạ lọt cổng (n=6) và chó lai (n=3)")

    # Cột phải: Đánh giá tính ổn định & ứng dụng
    rx, rw = MARGIN_X + 9.10, CONTENT_W - 9.10
    _, cy = add_card(slide, rx, 2.60, rw, 4.22,
                     title="Nhận xét vận hành thực tế",
                     kicker="Ổn định · Ứng dụng · Hạn chế", accent=NAVY, title_size=11.5)
    add_rich_bullets(slide, rx + 0.08, cy + 0.08, rw - 0.16, 3.25, [
        ("Tính ổn định: ", "Xử lý tốt ảnh xoay EXIF (274=6), từ chối tệp rác (HTTP 400), quá 12 MiB (HTTP 413) & quá 25 MP (HTTP 400)."),
        ("Ảnh gốc vs ảnh nén: ", "Bản thu nhỏ JPEG trong thư viện có thể lệch nhẹ điểm số so với ảnh gốc (ví dụ Boxer 99,03% vs 99,54%)."),
        ("Độ trễ chấp nhận được: ", "Trên CPU Windows: chó ~0,5–0,7s; mèo ~1,2–2,7s (chỉ gọi SigLIP2 khi cần)."),
        ("Ứng dụng phù hợp: ", "Hỗ trợ tra cứu giống sơ bộ, giáo dục & kiểm thử nghiên cứu; chưa dùng cho định danh pháp lý/y tế."),
    ], size=9.4, bullet_color=NAVY, space_after=8.0, line_spacing=1.20)

    add_notes(slide, """[14:00 – 14:35 | 35 giây]
- Bảng trên tổng hợp đầy đủ 14 ca kiểm thử thật qua POST /predict của Flask CPU: 3 ca chuẩn, 2 ca kích hoạt trạng thái "Chưa đủ chắc", 4 ca từ chối đúng (bao gồm mèo Lykoi zero-shot và chó lai), cùng 5 ca phản ví dụ & kiểm thử biên.
- Biểu đồ bên dưới minh họa đúng 4 nhóm sai số của bản V3 GPU gốc: sai giống sau lọc (n=39, ví dụ Abyssinian→Ragdoll, Bengal→Egyptian Mau), từ chối nhầm ảnh quen (n=72), giống lạ lọt cổng (n=6, ví dụ hai ảnh Great Dane→Boxer) và chó lai lọt cổng (n=3).
- Hệ thống chặn tốt các tệp lỗi, ảnh quá dung lượng và tự xoay đúng ảnh EXIF. Thời gian suy luận ổn định trên CPU thông thường.
- [Chuyển ý]: Cuối cùng, em xin tổng kết kết quả, hạn chế và hướng phát triển.""")


def build_slide_15_conclusion(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_chrome(slide, "Chương 5  ·  Kết luận & hướng phát triển",
                 "Tổng kết đóng góp, hạn chế còn tồn tại & lộ trình cải tiến",
                 "15 / 15", "14:35 – 15:00")

    cw = (CONTENT_W - 0.36) / 3
    y0, ch = 1.32, 4.44

    # Cột 1: Kết quả đạt được
    _, y1 = add_card(slide, MARGIN_X, y0, cw, ch,
                     title="Kết quả đạt được",
                     kicker="I · Đóng góp chính", accent=FOREST, title_size=13.5)
    add_rich_bullets(slide, MARGIN_X + 0.10, y1 + 0.08, cw - 0.20, 3.40, [
        ("Phân loại 37 giống: ", "Top-1 95,36%, Top-3 99,09%, Macro-F1 95,37% (3-seed GPU: 94,78% ± 0,71%)."),
        ("Cổng OOD V3 (xuất xưởng): ", "Test 1.249 đạt 93,64% / 93,68%; nâng Oxford hiển thị đúng 77,25% → 90,72%; 0/836 chó đổi."),
        ("Kiểm chứng mù & V3.1: ", "Duyệt đủ 407 nhãn (399 mù), sửa mảng trắng đúng sau lọc 36 → 44/57."),
        ("Kỷ luật tái lập cao: ", "0 rò rỉ bắc cầu, bản nộp CSV khớp 100% bản GPU gốc, 3 chế độ Flask & 58/58 unit test."),
    ], size=10.2, bullet_color=FOREST, space_after=10.0, line_spacing=1.22)

    # Cột 2: Hạn chế còn tồn tại
    cx2 = MARGIN_X + cw + 0.18
    _, y2 = add_card(slide, cx2, y0, cw, ch,
                     title="Hạn chế còn tồn tại",
                     kicker="II · Phân tích thẳng thắn", accent=TERRA, title_size=13.5)
    add_rich_bullets(slide, cx2 + 0.10, y2 + 0.08, cw - 0.20, 3.40, [
        ("Giống mèo chưa gặp: ", "41 ảnh/10 giống mới đạt 80,49% (CI 95% [68,57%, 90,63%]); LBO tụt xuống 68,39%."),
        ("Nhãn ngoại hình: ", "Mảng trắng có đồng thuận AI–người thấp nhất (κ = 0,381); chưa có người duyệt thứ 2."),
        ("Cỡ mẫu & tái sử dụng test: ", "Nhóm mixed (n=9), non_pet (n=13) còn nhỏ; test 1.099/1.249 được dùng qua nhiều vòng."),
        ("Độ trễ & miền thực tế: ", "Ảnh Wikimedia mới (23 ảnh) giảm mạnh (55,56% / 71,43%); nhánh mèo CPU mất 1,2–2,7s."),
    ], size=10.2, bullet_color=TERRA, space_after=10.0, line_spacing=1.22)

    # Cột 3: Hướng cải tiến ưu tiên
    cx3 = MARGIN_X + 2 * (cw + 0.18)
    _, y3 = add_card(slide, cx3, y0, cw, ch,
                     title="Hướng phát triển ưu tiên",
                     kicker="III · Lộ trình tiếp theo", accent=NAVY, title_size=13.5)
    add_rich_bullets(slide, cx3 + 0.10, y3 + 0.08, cw - 0.20, 3.40, [
        ("1. Tập test mù độc lập: ", "Thu ảnh điện thoại ngoài đời (mục tiêu 100 ảnh/nhóm: quen, lạ, lai, non_pet), khóa SHA-256 trước suy luận."),
        ("2. Cải thiện OOD zero-shot: ", "Thử nghiệm kết hợp khoảng cách/ngữ nghĩa thuần (giảm phụ thuộc vector ảnh) và thêm đa dạng giống mèo âm."),
        ("3. Chuẩn hóa nhãn ngoại hình: ", "Bổ sung quy tắc phân biệt lông kem/phản chiếu sáng và mời người duyệt thứ 2 chấm độc lập."),
        ("4. Tối ưu suy luận CPU: ", "Xuất ONNX/FP16 và chỉ gọi SigLIP2 khi điểm CLIP rơi vào vùng biên."),
    ], size=10.2, bullet_color=NAVY, space_after=10.0, line_spacing=1.22)

    # Dải kết thúc trang trọng
    add_rect(slide, MARGIN_X, 5.98, CONTENT_W, 0.88, fill=NAVY, border=None)
    add_rect(slide, MARGIN_X, 5.98, CONTENT_W, 0.045, fill=UMBER, border=None)
    add_text(slide, MARGIN_X + 0.30, 6.08, CONTENT_W - 0.60, 0.40,
             "Trân trọng cảm ơn Thầy/Cô và Hội đồng đã lắng nghe",
             font=FONT_SERIF, size=20.0, color=WHITE, bold=True,
             align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))
    add_text(slide, MARGIN_X + 0.30, 6.48, CONTENT_W - 0.60, 0.26,
             "Q&A (3 slide phụ lục phía sau)  ·  GitHub: github.com/nhatnguyen10a1thd-png/MachineLearning",
             font=FONT_SANS, size=10.2, color=RGBColor(0xE8, 0xDF, 0xCC), italic=True,
             align=PP_ALIGN.CENTER, margin=(0, 0, 0, 0))

    add_notes(slide, """[14:35 – 15:00 | 25 giây]
- Tóm lại, PetLens đạt độ chính xác cao trên Oxford (95,36% Top-1), đạt cả hai mục tiêu OOD ≥90% trên test 1.249 (93,64% / 93,68%), cải thiện rõ rệt nhánh mảng trắng thông qua kiểm chứng mù V3.1, và đảm bảo tính tái lập cao với bản nộp CSV khớp 100% lượt GPU gốc cùng 58/58 unit test.
- Quan trọng hơn, đồ án trung thực chỉ rõ 3 hạn chế: giống mèo hoàn toàn chưa gặp (80,49%), đồng thuận mảng trắng (κ=0,381), và nhu cầu một tập test mù mới bằng ảnh điện thoại.
- Em/nhóm xin trân trọng cảm ơn Thầy/Cô và Hội đồng đã lắng nghe, xin mời các câu hỏi phản biện ạ!""")


# ---------------------------------------------------------------------------
# 3 Slide Phụ lục Q&A
# ---------------------------------------------------------------------------

def build_slide_a1_solvers_ablation(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_chrome(slide, "Phụ lục Q&A  ·  A1 · So sánh bộ giải & Ablation backbone",
                 "Đối chiếu GD vs L-BFGS và Ablation ResNet / L2 / đặc điểm",
                 "Phụ lục A1", "Dự phòng Q&A")

    add_picture_fit(slide, "docs/figures/20_solvers.png", MARGIN_X, 1.24, 6.02, 4.30,
                    frame=True, pad=0.06,
                    caption="Đường hội tụ hàm mất mát GD tự viết (L2) vs nghiệm tham chiếu L-BFGS (scikit-learn)")
    add_picture_fit(slide, "docs/figures/31_ablation_breed_traits.png", MARGIN_X + 6.22, 1.24, 6.01, 4.30,
                    frame=True, pad=0.06,
                    caption="Ablation encoder (fine-tuned vs frozen), chuẩn hóa L2, lưới C (0,1–1.000) & 3 đặc điểm")

    # Dải tổng hợp thuật toán môn học
    add_rect(slide, MARGIN_X, 5.74, CONTENT_W, 1.12, fill=CARD, border=BORDER, border_pt=0.75)
    add_rect(slide, MARGIN_X, 5.74, 0.06, 1.12, fill=UMBER, border=None)
    add_text(slide, MARGIN_X + 0.18, 5.84, CONTENT_W - 0.36, 0.22,
             "ÁNH XẠ THUẬT TOÁN TRONG GIÁO TRÌNH HỌC MÁY",
             font=FONT_SANS, size=8.3, color=UMBER, bold=True, margin=(0, 0, 0, 0))
    add_text(slide, MARGIN_X + 0.18, 6.08, CONTENT_W - 0.36, 0.68,
             "•  Softmax Regression (Buổi 8): Phân loại 37 giống (lưới mở rộng C ∈ {0,1; 1; 10; 100; 1.000} xác nhận C = 10 là cực tiểu: val loss 0,1822, test 95,36%).\n"
             "•  Logistic Regression + L2 (Buổi 7): Dự đoán 3 đặc điểm ngoại hình và học cổng từ chối OOD.\n"
             "•  Đối chứng bắt buộc: PCA (Buổi 3), Bernoulli Naive Bayes (Buổi 9), Cây quyết định Gini (Buổi 12). ResNet-50/CLIP/SigLIP2 đóng vai trò bộ trích đặc trưng.",
             font=FONT_SANS, size=9.3, color=INK, line_spacing=1.24, margin=(0, 0, 0, 0))

    add_notes(slide, """[Phụ lục A1 — dùng khi hội đồng hỏi về thuật toán môn học, GD vs L-BFGS hoặc ablation ResNet]
- Với cùng trọng số, sai khác xác suất giữa code tay và scikit-learn chỉ 2,2×10⁻¹⁶.
- Tinh chỉnh ResNet-50 giảm val log-loss từ 0,2317 xuống 0,1822 (+1,46 đ% Top-1 so với đóng băng ImageNet V2).
- Chuẩn hóa L2 giảm val log-loss từ 0,3055 xuống 0,1822 (+0,64 đ% Top-1).""")


def build_slide_a2_math_integrity(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_chrome(slide, "Phụ lục Q&A  ·  A2 · Cơ sở toán học & bảo đảm tái lập",
                 "Công thức cốt lõi và cơ chế khóa toàn vẹn SHA-256",
                 "Phụ lục A2", "Dự phòng Q&A")

    # Cột trái: 6 thẻ công thức gọn sạch (Unicode math chuẩn, không cần render LaTeX)
    lx, lw = MARGIN_X, 6.55
    formulas = [
        ("1. Chuẩn hóa L2 & tâm giống [2]", "x = f / max(‖f‖₂, 10⁻¹²)     ·     μc = x̄c / ‖x̄c‖₂"),
        ("2. Logistic Regression + L2 + trọng số mẫu [10]", "L(w,b) = −(1/S) Σ sᵢ[yᵢ log pᵢ + (1−yᵢ) log(1−pᵢ)]  +  ‖w‖₂² / (2CS)"),
        ("3. Softmax Regression đa lớp + L2 [10]", "L(W,b) = −(1/m) Σ Σ Yᵢₖ log Pᵢₖ  +  ‖W‖F² / (2Cm)"),
        ("4. Rejection Gate 2 tín hiệu [3]", "Input = ( log_odds(max p) ,  maxc xᵀ μc )  →  StandardScaler (fit) → Logistic balanced"),
        ("5. Temperature Scaling & ECE [4]", "pₖ(T) = exp(zₖ/T) / Σ exp(zⱼ/T)     ·     ECE = Σ (n_b / N) · |acc(b) − conf(b)|"),
        ("6. Hệ số đồng thuận Cohen’s κ [9]", "κ = (pₒ − pₑ) / (1 − pₑ)     (pₒ: đồng thuận quan sát, pₑ: ngẫu nhiên)"),
    ]
    fy = 1.26
    fh = 0.84
    for title, expr in formulas:
        add_rect(slide, lx, fy, lw, fh, fill=CARD, border=BORDER, border_pt=0.7)
        add_rect(slide, lx, fy, 0.055, fh, fill=NAVY, border=None)
        add_text(slide, lx + 0.16, fy + 0.09, lw - 0.28, 0.22, title,
                 font=FONT_SANS, size=9.2, color=UMBER, bold=True, margin=(0, 0, 0, 0))
        add_text(slide, lx + 0.16, fy + 0.34, lw - 0.28, 0.40, expr,
                 font=FONT_SERIF, size=11.0, color=NAVY, bold=True,
                 anchor=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))
        fy += fh + 0.11

    # Cột phải: Cơ chế khóa SHA-256 & gói tái lập
    rx, rw = MARGIN_X + lw + 0.30, CONTENT_W - lw - 0.30
    _, cy = add_card(slide, rx, 1.26, rw, 5.56,
                     title="Kiến trúc toàn vẹn & tái lập",
                     kicker="SHA-256 Locking & Tests", accent=FOREST, title_size=12.5)
    add_rich_bullets(slide, rx + 0.10, cy + 0.10, rw - 0.20, 3.30, [
        ("petlens_features.csv (bản nộp): ", "186,3 MiB (8.430 ảnh × 3.608 cột) · tự kiểm tra toàn vẹn SHA-256 khi nạp · chạy CPU không cần ảnh/GPU."),
        ("lock.json (lượt GPU gốc & bản CSV): ", "Khóa trọng số, selection.json và mã băm tệp CSV trước khi mở tập test."),
        ("Gói dữ liệu Colab V3 gốc: ", "87,14 MiB (91.370.023 B) · khóa toàn vẹn trong colab-input.json."),
        ("Nhánh CPU PetLens 37 (colab-37.json): ", "Khóa toàn vẹn mã nguồn, trọng số & cấu hình hiệu chỉnh T = 0,8871."),
        ("CI GitHub Actions & 58/58 unit test: ", "Tự kiểm tra đồng bộ mã nguồn, mã băm, chống rò rỉ và seed công bố khi push."),
    ], size=9.6, bullet_color=FOREST, space_after=9.0, line_spacing=1.22)

    add_rect(slide, rx + 0.16, 5.82, rw - 0.32, 0.78, fill=SAND, border=RULE, border_pt=0.65)
    add_text(slide, rx + 0.26, 5.90, rw - 0.52, 0.62,
             "Kiểm tra âm tính: Mọi phép thử sửa 1 byte trọng số, đổi thứ tự nhãn, hoặc xóa selection.json trước khi đọc test đều bị chặn với ValueError / FileNotFoundError.",
             font=FONT_SANS, size=9.0, color=INK, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.20, margin=(0, 0, 0, 0))

    add_notes(slide, """[Phụ lục A2 — dùng khi hội đồng hỏi về công thức toán hoặc tính tái lập/chống gian lận]
- Bên trái là 6 công thức cốt lõi dùng xuyên suốt đồ án (tất cả đều có trích dẫn học thuật [1]–[10]).
- Bên phải là kiến trúc khóa SHA-256 đảm bảo kết quả trong báo cáo, trọng số phục vụ Flask và gói Colab khớp nhau tuyệt đối đến từng byte.""")


def build_slide_a3_qa_cards(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_chrome(slide, "Phụ lục Q&A  ·  A3 · Phản biện nhanh",
                 "6 câu hỏi phản biện trọng tâm từ Hội đồng & dẫn chứng",
                 "Phụ lục A3", "Dự phòng Q&A")

    qas = [
        ("Q1 · Vì sao Top-1 95,36% nhưng web V3 chỉ hiển thị đúng 90,72%?",
         "Trước lọc có 1.048/1.099 ảnh đúng. Cổng V3 chặn 51 ca đúng gần biên, hiển thị 997/1.099 đúng (tăng mạnh từ 849 ở T4 ban đầu).", NAVY),
        ("Q2 · Vì sao ảnh mèo chậm hơn ảnh chó trên CPU?",
         "Hệ thống định tuyến động: ảnh chó chỉ qua ResNet-50 + CLIP (~0,5–0,7s). Chỉ khi cả hai cùng đoán mèo mới gọi thêm SigLIP2 (~1,2–2,7s).", FOREST),
        ("Q3 · Website có dùng nhãn thật hoặc trimap không?",
         "Không. POST /predict chỉ nhận ảnh RGB tải lên. Trimap chỉ dùng để thống kê EDA (Mục 4.1); nhãn thật chỉ dùng khi đánh giá sau suy luận.", UMBER),
        ("Q4 · Vì sao đợt 2 đạt 98,48% nhưng giống chưa gặp chỉ 80,49%?",
         "5 giống lạ đợt 2 đã có mẫu âm khi học V3. Thử Leave-Breeds-Out và 41 ảnh/10 giống hoàn toàn mới (Mục 4.6.7–4.6.8) cho thấy vector ảnh kém bền trên giống mới.", TERRA),
        ("Q5 · Vì sao chọn Epoch 4 thay vì Epoch 8 dù acc thấp hơn?",
         "Từ epoch 4 → 8, val acc tăng +1,13 đ% nhưng val loss tăng 0,2199 → 0,2394 (dấu hiệu quá khớp). Cross-entropy phạt lỗi sai quá tự tin — thiết yếu cho OOD.", NAVY),
        ("Q6 · Nên dùng PetLens 37 hay PetLens V3.1 khi triển khai?",
         "Nếu cần kiểm tra ảnh lạ/chó lai ngoài đời và có sẵn trọng số VLM (2,15 GB): dùng V3.1. Nếu cần demo CPU nhẹ, tức thì: dùng PetLens 37 mặc định.", FOREST),
    ]
    cw = (CONTENT_W - 0.36) / 3
    ch = 2.66
    for i, (q, a, acc) in enumerate(qas):
        col = i % 3
        row = i // 3
        x = MARGIN_X + col * (cw + 0.18)
        y = 1.28 + row * (ch + 0.24)
        _, cy = add_card(slide, x, y, cw, ch, title=None, kicker=f"CÂU HỎI {i+1}", accent=acc)
        add_text(slide, x + 0.14, cy + 0.02, cw - 0.28, 0.72, q,
                 font=FONT_SERIF, size=11.5, color=NAVY, bold=True,
                 line_spacing=1.18, margin=(0, 0, 0, 0))
        add_rule(slide, x + 0.14, cy + 0.80, cw - 0.28, color=RULE, thickness_pt=0.6)
        add_text(slide, x + 0.14, cy + 0.90, cw - 0.28, 1.26, a,
                 font=FONT_SANS, size=9.8, color=INK,
                 line_spacing=1.25, margin=(0, 0, 0, 0))

    add_notes(slide, """[Phụ lục A3 — dùng trả lời trực tiếp 6 câu hỏi phản biện xác suất cao nhất từ Hội đồng]
- Tất cả câu trả lời đều bám sát số liệu trong docs/BAO_CAO.md và docs/KICH_BAN_DEMO.md.
- Có thể mở trực tiếp docs/KICH_BAN_DEMO.md nếu hội đồng hỏi thêm 4 câu còn lại (từ điển clip_labels.txt, ablation, độ tin cậy nhãn AI, cải tiến tiếp theo).""")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def build_presentation(output_path: Path = OUT_PPTX):
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    builders = [
        build_slide_01_cover,
        build_slide_02_problem,
        build_slide_03_pipeline,
        build_slide_04_data_split,
        build_slide_05_eda,
        build_slide_06_architecture,
        build_slide_07_breed37,
        build_slide_08_errors37,
        build_slide_09_attributes,
        build_slide_10_ood,
        build_slide_11_unseen,
        build_slide_12_ablation_stability,
        build_slide_13_demo,
        build_slide_14_post_demo,
        build_slide_15_conclusion,
        build_slide_a1_solvers_ablation,
        build_slide_a2_math_integrity,
        build_slide_a3_qa_cards,
    ]
    for fn in builders:
        fn(prs)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    print(f"Saved {len(prs.slides)} slides -> {output_path} ({output_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_presentation()
