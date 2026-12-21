"""
Fill the course report template with this project's content.

    python scripts/make_report_pptx.py --template <Final_Project_Report_Template.pptx> --out <report.pptx>

Figures are read from results/figures/ (made by make_report_figures.py).
The template's header (small "Final Project · Report" line + title + slide number)
is copied onto every content slide so the deck keeps the course look.
"""
import argparse
import copy
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"

BLUE = RGBColor(0x00, 0x6C, 0xB8)
DARK_BLUE = RGBColor(0x00, 0x56, 0x94)
TEAL = RGBColor(0x2E, 0x8B, 0x84)
CARD = RGBColor(0xEA, 0xF2, 0xFA)
CARD2 = RGBColor(0xF3, 0xF5, 0xF7)
INK = RGBColor(0x26, 0x26, 0x26)
INK2 = RGBColor(0x5F, 0x66, 0x6D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xC0, 0x39, 0x2B)
GREEN = RGBColor(0x1E, 0x84, 0x49)
FONT = "맑은 고딕"

X0, XW = 0.55, 12.23          # content left edge / width (inches)
Y0 = 1.40                     # first content row, below the template header


# --------------------------------------------------------------------------- helpers
def _font(run, size, bold=False, color=INK, italic=False):
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.name = FONT
    f.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    rpr.set("lang", "ko-KR")
    rpr.set("altLang", "en-US")
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rpr, qn(tag))
        el.set("typeface", FONT)


def _bullet(paragraph, on, level=0):
    pPr = paragraph._p.get_or_add_pPr()
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buFont"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    if on:
        indent = 0.17 + 0.2 * level
        pPr.set("marL", str(int(Inches(indent))))
        pPr.set("indent", str(int(-Inches(0.15))))
        bf = etree.SubElement(pPr, qn("a:buFont"))
        bf.set("typeface", "Arial")
        bc = etree.SubElement(pPr, qn("a:buChar"))
        bc.set("char", "•" if level == 0 else "–")
    else:
        pPr.set("marL", "0")
        pPr.set("indent", "0")
        etree.SubElement(pPr, qn("a:buNone"))


def text(slide, x, y, w, h, paras, size=13, anchor="top", margin=0.05, align=None):
    """paras: list of str | (str, opts) | list-of-runs.
    opts keys: b (bold), c (color), s (size), bullet (0/1/2 level+1), i (italic), after (pt)"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE,
                          "bottom": MSO_ANCHOR.BOTTOM}[anchor]
    first = True
    for item in paras:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        if isinstance(item, str):
            item = (item, {})
        if isinstance(item, tuple):
            runs, opts = [(item[0], {})], item[1]
        else:                                   # list of runs; first run's opts = paragraph opts
            runs, opts = item, item[0][1]
        lvl = opts.get("bullet", 0)
        _bullet(p, lvl > 0, max(lvl - 1, 0))
        p.space_after = Pt(opts.get("after", 4))
        p.line_spacing = 1.0
        p._p.get_or_add_pPr().set("latinLnBrk", "0")
        if align:
            p.alignment = align
        for t, o in runs:
            r = p.add_run()
            r.text = t
            _font(r, o.get("s", opts.get("s", size)), o.get("b", False),
                  o.get("c", opts.get("c", INK)), o.get("i", False))
    return tb


def box(slide, x, y, w, h, fill=CARD, radius=0.08, line=None, dash=False):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = radius
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1.25)
        if dash:
            shp.line.dash_style = 4          # dash
    shp.shadow.inherit = False
    shp.text_frame.text = ""
    return shp


def banner(slide, msg, y=Y0, h=0.55):
    box(slide, X0, y, XW, h, fill=BLUE, radius=0.18)
    text(slide, X0 + 0.25, y, XW - 0.5, h, [(msg, {"b": True, "c": WHITE, "s": 15})], anchor="middle")
    return y + h + 0.22


def circle_num(slide, x, y, n, d=0.38, fill=BLUE):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.solid()
    c.fill.fore_color.rgb = fill
    c.line.fill.background()
    c.shadow.inherit = False
    tf = c.text_frame
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(n)
    _font(r, 13, True, WHITE)


def card(slide, x, y, w, h, title, body, size=13, fill=CARD, title_color=BLUE, num=None, sub=None):
    box(slide, x, y, w, h, fill=fill)
    tx = x + 0.2
    if num is not None:
        circle_num(slide, x + 0.18, y + 0.17, num)
        tx = x + 0.66
    head = [[(title, {"b": True, "c": title_color, "s": size + 2})]]
    if sub:
        head[0].append(("  " + sub, {"c": INK2, "s": size - 2}))
    text(slide, tx, y + 0.12, w - (tx - x) - 0.15, 0.45, head, anchor="middle")
    text(slide, x + 0.2, y + 0.62, w - 0.35, h - 0.7, body, size=size)


def course_tag(slide, x, y, w, msg, h=0.5):
    """Small note that links the slide to a course topic."""
    box(slide, x, y, w, h, fill=CARD2, radius=0.2)
    pill = box(slide, x + 0.12, y + (h - 0.3) / 2, 0.95, 0.3, fill=TEAL, radius=0.5)
    text(slide, x + 0.12, y + (h - 0.3) / 2, 0.95, 0.3, [("수업 연결", {"b": True, "c": WHITE, "s": 10.5})],
         anchor="middle", margin=0, align=PP_ALIGN.CENTER)
    text(slide, x + 1.17, y, w - 1.3, h, [(msg, {"s": 11.5, "c": INK2})], anchor="middle")


FIG_NO = [0]


def picture(slide, path, x, y, w=None, h=None, caption=None):
    iw, ih = Image.open(path).size
    if w is not None and h is not None:                 # fit inside box
        scale = min(w / iw, h / ih)
        pw, ph = iw * scale, ih * scale
        x, y = x + (w - pw) / 2, y
    elif w is not None:
        pw, ph = w, w * ih / iw
    else:
        ph, pw = h, h * iw / ih
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(pw), Inches(ph))
    if caption:
        if caption.startswith("그림 "):
            FIG_NO[0] += 1
            caption = f"그림 {FIG_NO[0]}." + caption.split(".", 1)[1]
        text(slide, x, y + ph + 0.03, pw, 0.3, [(caption, {"s": 10.5, "c": INK2})])
    return pic, pw, ph


def table(slide, rows, x, y, w, col_w, size=12, row_h=0.34, header=True, bold_first_col=True,
          highlight_rows=()):
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = gt.table
    tblPr = tbl._tbl.tblPr
    style = tblPr.find(qn("a:tableStyleId"))
    if style is not None:
        style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"     # "No Style, Table Grid"
    total = sum(col_w)
    for i, cw in enumerate(col_w):
        tbl.columns[i].width = Inches(w * cw / total)
    for r in range(nr):
        tbl.rows[r].height = Inches(row_h)
        for c in range(nc):
            cell = tbl.cell(r, c)
            val = rows[r][c]
            opts = {}
            if isinstance(val, tuple):
                val, opts = val
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            lines = val.split("\n")
            for li, line in enumerate(lines):
                p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
                p.space_after = Pt(0)
                p._p.get_or_add_pPr().set("latinLnBrk", "0")
                r_ = p.add_run()
                r_.text = line
                is_head = header and r == 0
                _font(r_, opts.get("s", size), bold=is_head or opts.get("b", False) or
                      (bold_first_col and c == 0 and not is_head),
                      color=WHITE if is_head else opts.get("c", INK))
            cell.fill.solid()
            if header and r == 0:
                cell.fill.fore_color.rgb = BLUE
            elif r in highlight_rows:
                cell.fill.fore_color.rgb = RGBColor(0xD6, 0xE8, 0xF7)
            else:
                cell.fill.fore_color.rgb = CARD if r % 2 == 1 else WHITE
            # thin white borders
            tcPr = cell._tc.get_or_add_tcPr()
            for k, edge in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):   # borders must precede the fill
                ln = etree.Element(qn(edge))
                tcPr.insert(k, ln)
                ln.set("w", "9525")
                sf = etree.SubElement(ln, qn("a:solidFill"))
                clr = etree.SubElement(sf, qn("a:srgbClr"))
                clr.set("val", "FFFFFF")
    return gt


def stat(slide, x, y, w, h, value, label, color=BLUE):
    box(slide, x, y, w, h, fill=CARD2)
    text(slide, x, y + 0.08, w, h * 0.58, [(value, {"b": True, "c": color, "s": 28})], anchor="middle", align=PP_ALIGN.CENTER)
    text(slide, x, y + h * 0.6, w, h * 0.35, [(label, {"s": 11.5, "c": INK2})], anchor="middle", align=PP_ALIGN.CENTER)


def steps4(slide, x, y, w, h, items, size=12):
    """Experiment story: 진단 / 바꾼 것 / 결과 / 해석·다음, stacked vertically."""
    names = ["진단", "바꾼 것", "결과", "해석 · 다음"]
    gap = 0.12
    bh = (h - gap * 3) / 4
    for i, (name, body) in enumerate(zip(names, items)):
        by = y + i * (bh + gap)
        box(slide, x, by, w, bh, fill=CARD)
        circle_num(slide, x + 0.15, by + (bh - 0.34) / 2, i + 1, d=0.34)
        text(slide, x + 0.55, by + (bh - 0.42) / 2, 1.1, 0.42, [(name, {"b": True, "c": BLUE, "s": 13})], anchor="middle")
        text(slide, x + 1.6, by + 0.06, w - 1.72, bh - 0.1, body, size=size, anchor="middle")


# --------------------------------------------------------------------------- template plumbing
def header_parts(prs):
    """The three header shapes of the template's first section slide (index 2)."""
    src = prs.slides[2]
    parts = [copy.deepcopy(sh._element) for sh in src.shapes
             if sh.name in ("슬라이드 번호 개체 틀 1", "TextBox 5", "TextBox 6")]
    return src.slide_layout, parts


def new_slide(prs, layout, parts, title):
    s = prs.slides.add_slide(layout)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    for el in parts:
        s.shapes._spTree.append(copy.deepcopy(el))
    for sh in s.shapes:
        if sh.name == "TextBox 6":
            r = sh.text_frame.paragraphs[0].runs[0]
            r.text = title
    return s


def set_runs(shape, new_text):
    p = shape.text_frame.paragraphs[0]
    p.runs[0].text = new_text
    for r in p.runs[1:]:
        r.text = ""


# --------------------------------------------------------------------------- content
def build(prs, layout, parts):
    S = lambda t: new_slide(prs, layout, parts, t)
    B = lambda t, **o: (t, o)

    # ---------------- 01 dataset ---------------------------------------------------
    s = S("01  데이터셋 · 문제 정의")
    y = banner(s, "태권도 기본동작 6종을 1초 단위로 알아봅니다. 관절 좌표로는 헷갈리는 동작 묶음을 일부러 넣었습니다.")
    card(s, X0, y, 5.55, 2.55, "왜 이 문제인가", [
        B("혼자 수련할 때는 동작이 맞는지 봐 줄 사람이 없습니다. 영상만 보고 어떤 동작인지 알아보는 것이 자세 피드백의 첫 단계입니다.", bullet=1, after=6),
        B("기본동작은 모든 품새에 반복해서 나옵니다. 6개만 구분해도 품새 영상의 대부분을 읽을 수 있습니다.", bullet=1, after=6),
        B("사람 눈에는 쉬운데 좌표로는 비슷한 동작이 있다는 점이 이 문제의 재미입니다.", bullet=1),
    ])
    card(s, X0, y + 2.75, 5.55, 2.05, "왜 이 6개인가", [
        B("팔 동작 3개, 다리 동작 2개, 그리고 움직임이 없는 준비서기 1개로 구성했습니다.", bullet=1, after=6),
        B("준비서기는 동작 사이에 서 있는 장면을 다른 동작으로 착각하지 않게 하려고 넣은 \"동작 없음\" 클래스입니다.", bullet=1),
    ])
    # class grid
    gx, gw = X0 + 5.85, XW - 5.85
    groups = [("팔 동작", [("몸통지르기", "punch", "주먹을 어깨 높이에서 앞으로 곧게 뻗음"),
                         ("아래막기", "low_block", "팔을 위에서 아래로 쓸어내려 허리 아래를 막음"),
                         ("올려막기", "high_block", "팔뚝을 머리 위로 들어 올려 막음")]),
              ("다리 동작", [("앞차기", "front_kick", "무릎을 접어 올린 뒤 발을 정면으로 뻗음"),
                          ("옆차기", "side_kick", "몸을 틀고 발날로 옆을 향해 뻗음")]),
              ("정지", [("준비서기", "ready", "주먹을 아랫배 앞에 두고 가만히 선 자세")])]
    rows = [["묶음", "클래스", "정답 기준"]]
    for g, items in groups:
        for i, (ko, en, rule) in enumerate(items):
            rows.append([g if i == 0 else "", f"{ko}\n{en}", rule])
    table(s, rows, gx, y, gw, [1.0, 1.35, 3.9], size=12, row_h=0.62)
    text(s, gx, y + 0.62 * 7 + 0.1, gw, 0.5, [
        [("헷갈리는 쌍  ", {"b": True, "c": RED, "s": 12}),
         ("앞차기 ↔ 옆차기,  아래막기 ↔ 올려막기 ↔ 몸통지르기", {"s": 12})]])

    s = S("01  데이터셋 · 라벨 기준과 애매한 경우")
    y = banner(s, "라벨은 \"클립이 들어 있는 폴더 이름\"입니다. 그래서 클립을 자르는 규칙이 곧 라벨 기준입니다.")
    card(s, X0, y, 5.9, 4.85, "클립을 자르는 규칙", [
        B("한 클립에는 한 동작만 반복되게 잘랐습니다. 클립 이름은 \"원본 영상 ID_번호\"로 붙였습니다.", bullet=1, after=8),
        B("동작과 동작 사이에 잠깐 멈춘 구간은 잘라내지 않고 그 동작의 라벨로 남겼습니다.", bullet=1, after=8),
        B("이 선택에는 실험 근거가 있습니다. 멈춘 구간을 준비서기로 바꾼 E2에서 정확도가 58.6% → 54.9%로 떨어졌습니다. 멈춘 자세(겨루기 자세, 주춤서기)도 동작마다 달라서 그 자체가 단서였습니다.", bullet=1, after=8),
        B("같은 사람이 여러 클래스에 나오도록 모았습니다(예: 한 사람의 앞차기와 옆차기). 모델이 사람·배경이 아니라 동작을 보고 구분하게 하려는 의도입니다.", bullet=1),
    ])
    rows = [["애매한 경우", "처리", "이유"],
            ["클립 끝에 다음 동작이\n섞임 (자막으로 확인)", "잘라냄", "학습에 쓰지 않은 모델의\n예측 영상으로 발견 (E5)"],
            ["무릎만 올리는 연습\n(동작의 일부)", "뺌", "완성된 동작이 아님"],
            ["교정 영상의\n\"틀린 예시\" 장면", "뺌", "정답 동작이 아님"],
            ["슬로모션", "뺌", "1초 윈도우에 동작이\n다 들어가지 않음"],
            ["품새처럼 여러 동작이\n이어지는 장면", "뺌", "한 클립 = 한 라벨\n규칙이 깨짐"],
            ["여러 사람이 함께 나옴", "영상 전체 제외", "MediaPipe는 한 사람만 추적"],
            ["애니메이션 캐릭터", "영상 전체 제외", "실제 사람의 관절이 아님"]]
    table(s, rows, X0 + 6.15, y, XW - 6.15, [2.2, 1.35, 2.3], size=12, row_h=0.6)

    s = S("01  데이터셋 · 데이터 획득 과정")
    y = banner(s, "제목만 보고 고른 1차 수집은 37%만 쓸 수 있었습니다. 썸네일로 먼저 거르자 71%로 올랐습니다.")
    picture(s, FIG / "fig2_collection_funnel.png", X0, y, w=6.9,
            caption="그림 1. 수집 단계별로 남은 영상 수 (1차·2차)")
    stat(s, X0, y + 3.65, 3.3, 1.2, "37%", "1차 사용률 (14 / 38), 제목만 보고 고름", color=RED)
    stat(s, X0 + 3.6, y + 3.65, 3.3, 1.2, "71%", "2차 사용률 (17 / 24), 썸네일로 먼저 거름", color=GREEN)
    card(s, X0 + 7.15, y, XW - 7.15, 4.85, "시도한 것과 해결한 방법", [
        B("1차: YouTube 검색 결과의 제목만 보고 후보 38개", b=True, c=BLUE, after=2),
        B("받아 보니 애니메이션, 여러 명, 다리가 잘린 영상이 많아 14개만 남음", bullet=1, after=8),
        B("2차: 내려받기 전에 썸네일 3장으로 먼저 확인", b=True, c=BLUE, after=2),
        B("한 사람인지, 전신이 나오는지, 실사인지 확인 → 24개 중 17개 사용", bullet=1, after=8),
        B("다운로드 도구 문제", b=True, c=BLUE, after=2),
        B("pytubefix의 기본 방식이 YouTube 변경으로 막혀 'ANDROID_VR' 방식으로 바꿈", bullet=1, after=8),
        B("기록", b=True, c=BLUE, after=2),
        B("클립마다 출처 URL·채널·시작/끝 시각을 segments.csv에, 뺀 영상과 이유를 excluded.csv에 남김", bullet=1),
    ], size=12)

    s = S("01  데이터셋 · 제외한 영상과 그 이유")
    y = banner(s, "가장 큰 어려움은 \"한 사람만 나오는 전신 실사 영상\"을 찾는 것이었습니다.")
    picture(s, FIG / "fig3_exclusion_reasons.png", X0, y, w=6.3,
            caption="그림 2. 제외한 영상 21개의 이유")
    stat(s, X0, y + 3.65, 3.0, 1.2, "52 → 31", "내려받은 영상 → 사용한 영상")
    stat(s, X0 + 3.3, y + 3.65, 3.0, 1.2, "21", "제외 (excluded.csv에 이유 기록)", color=RED)
    card(s, X0 + 6.55, y, XW - 6.55, 2.3, "여러 명이 나오는 영상 (7개)", [
        B("사범과 수련생, 단체 수업 영상이 많았습니다.", bullet=1, after=4),
        B("MediaPipe Pose는 한 사람만 추적합니다. 두 사람이 나오면 프레임마다 다른 사람의 관절이 잡혀 좌표가 섞입니다.", bullet=1),
    ], size=12)
    card(s, X0 + 6.55, y + 2.5, XW - 6.55, 2.35, "놓쳤다면 위험했던 것: 재업로드 (1개)", [
        B("두 채널이 같은 아래막기 영상을 올려 두었습니다.", bullet=1, after=4),
        B("둘 다 썼다면 같은 영상이 학습과 검증 양쪽에 들어가 점수가 부풀려졌을 것입니다. 영상 단위로 나누는 것만큼 중복 확인도 중요했습니다.", bullet=1),
    ], size=12)

    s = S("01  데이터셋 · 데이터 구성과 테스트 데이터")
    y = banner(s, "출처 영상 31개 → 클립 48개 → 1초 윈도우 891개. 모든 클래스가 서로 다른 영상 5개 이상을 가집니다.")
    fw = 10.6
    picture(s, FIG / "fig1_dataset.png", X0 + (XW - fw) / 2, y - 0.05, w=fw,
            caption="그림 3. 클래스별 출처 영상 수 · 클립 길이 · 학습 윈도우 수")
    yy = y - 0.05 + fw * 718 / 2386 + 0.4
    hw = (XW - 0.3) / 2
    card(s, X0, yy, hw, 1.45, "준비서기가 가장 적습니다", [
        B("윈도우 46개로 가장 많은 클래스(211개)의 1/5입니다. 대부분 다른 동작 영상의 대기 구간에서 잘라 왔기 때문입니다.", s=12),
    ], size=12, title_color=RED)
    card(s, X0 + hw + 0.3, yy, hw, 1.45, "테스트 영상의 독립성", [
        B("테스트 영상은 본인이 직접 촬영합니다. 학습 데이터(YouTube)와 사람·장소·촬영 세션이 모두 다르고, 학습·검증 어디에도 쓰지 않습니다.", s=12),
    ], size=12)

    s = S("01  데이터셋 · 전처리 파이프라인")
    y = banner(s, "전처리는 단계마다 해결하려는 문제가 하나씩 있습니다.")
    steps = [("구간 잘라내기", "ffmpeg, 30fps, 소리 제거",
              "설명 장면·다른 동작이 섞이는 문제. fps가 영상마다 달라 1초의 길이가 달라지는 문제"),
             ("관절 좌표 추출", "MediaPipe Pose world landmarks\n관절 33개 × (x, y, z)",
              "화면 속 위치·크기가 영상마다 다른 문제. world 좌표는 골반 중심, 미터 단위"),
             ("1초 윈도우", "30프레임씩, 15프레임 간격으로 겹쳐 자름",
              "클립 길이가 제각각인 문제. 모델 입력 크기를 (30, 99)로 고정"),
             ("영상 단위 분할", "원본 영상 ID로 묶어서 학습/검증을 나눔",
              "같은 영상의 비슷한 윈도우가 양쪽에 들어가 점수가 부풀려지는 문제")]
    sw, gap = (XW - 0.3 * 3) / 4, 0.3
    for i, (t, how, why) in enumerate(steps):
        sx = X0 + i * (sw + gap)
        box(s, sx, y, sw, 3.3, fill=CARD)
        circle_num(s, sx + 0.18, y + 0.18, i + 1)
        text(s, sx + 0.65, y + 0.14, sw - 0.75, 0.46, [(t, {"b": True, "c": BLUE, "s": 15})], anchor="middle")
        text(s, sx + 0.2, y + 0.72, sw - 0.35, 0.95, [(how, {"s": 12, "b": True})])
        text(s, sx + 0.2, y + 1.65, sw - 0.35, 1.6, [("해결하는 문제", {"s": 11, "c": TEAL, "b": True, "after": 2}),
                                                    (why, {"s": 12})])
        if i < 3:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(sx + sw + 0.04), Inches(y + 1.45),
                                   Inches(0.22), Inches(0.36))
            a.fill.solid(); a.fill.fore_color.rgb = TEAL; a.line.fill.background(); a.shadow.inherit = False
    card(s, X0, y + 3.5, XW, 1.35, "확인한 것과 하지 않은 것", [
        B("포즈 검출률은 대부분 99~100%였고, 가장 낮은 클립도 89%(옆차기, 차올리는 순간)였습니다.", bullet=1, s=12, after=3),
        B("키포인트 후처리(좌우 보정·스무딩, p1_2)는 시간 관계로 적용하지 않았습니다. 좌우 뒤바뀜 비율을 따로 재 보니 0.1%로 작았습니다(E3에서 확인).", bullet=1, s=12),
    ], size=12)

    # ---------------- 02 model & experiments ---------------------------------------
    s = S("02  모델과 실험 · 입력 텐서와 모델 구조")
    y = banner(s, "같은 (30, 99) 입력을 MLP는 한 줄로 펴서 보고, 1D-CNN은 시간 순서대로 훑어봅니다.")
    card(s, X0, y, 3.55, 4.85, "입력 텐서", [
        B("(N, 30, 99)", b=True, s=22, c=BLUE, after=6),
        B("N: 윈도우 개수 (배치)", bullet=1, after=3),
        B("30: 시간 (프레임 30개 = 1초)", bullet=1, after=3),
        B("99: 관절 33개 × x, y, z", bullet=1, after=10),
        B("출력: 6개 클래스의 점수(logit) → Softmax로 확률 → 가장 큰 클래스가 예측", after=6),
        B("손실: CrossEntropyLoss", b=True, after=2),
    ], size=12.5)
    course_tag(s, X0 + 0.15, y + 3.85, 3.25, "4주차 MLP·Flatten·Softmax, 5주차 CNN·Adam", h=0.85)
    mx = X0 + 3.8
    mw = (XW - 3.8 - 0.3) / 2
    card(s, mx, y, mw, 3.05, "베이스라인: MLP (제공 코드)", [
        B("Flatten  (30, 99) → 2,970", bullet=1, after=3),
        B("Linear 2,970 → 128, ReLU", bullet=1, after=3),
        B("Linear 128 → 64, ReLU", bullet=1, after=3),
        B("Linear 64 → 6", bullet=1, after=8),
        B("파라미터 388,934개", b=True, after=3),
        B("펴는 순간 \"몇 번째 프레임의 손목\"이 그냥 2,970개 숫자 중 하나가 됩니다.", c=INK2, s=11.5),
    ], size=12.5)
    card(s, mx + mw + 0.3, y, mw, 3.05, "최종: 1D-CNN + 속도 (E9 → E14)", [
        B("위치 99 + 속도(프레임 간 이동량) 99 = 198채널, 시간 30", bullet=1, after=3),
        B("Conv1d(커널 5) + BatchNorm + ReLU, 64채널 × 3층", bullet=1, after=3),
        B("시간축 평균·최대 풀링 → Dropout 0.3 → Linear 128 → 6", bullet=1, after=6),
        B("파라미터 105,670개 (MLP의 약 1/4)", b=True, after=3),
        B("5프레임(0.17초) 길이의 움직임 패턴을 윈도우 어디에 있든 같은 필터로 찾습니다.", c=INK2, s=11.5),
    ], size=12.5)
    rows = [["하이퍼파라미터", "값", "비고"],
            ["Optimizer / 학습률", "Adam / 0.001", "두 모델 동일"],
            ["배치 / 에폭", "16 / 30 (고정)", "최고 에폭을 고르지 않음 (E1)"],
            ["학습 증강 / 불균형 (CNN)", "반전·회전·크기·속도·잡음·\n가짜 걸음·떨림 / 클래스 가중치", "학습 배치에만 (E6, E13·E14)\n/ 준비서기 촘촘히 (E12)"],
            ["평가", "영상 단위 5-fold × 시드 3개", "평균 ± 표준편차로 비교"]]
    table(s, rows, mx, y + 3.25, XW - 3.8, [1.6, 2.0, 2.4], size=11, row_h=0.32)

    s = S("02  모델과 실험 · 실험 한눈에 보기")
    y = banner(s, "실험 17개 중 8개를 채택했습니다. 실패한 실험에서 찾은 단서가 다음 실험의 진단이 되었습니다.")
    _, pw, ph = picture(s, FIG / "fig4_experiments.png", X0, y, w=6.6,
                        caption="그림 4. 실험별 정확도 (점 = fold 15개, 막대 = 평균 ± 표준편차, 파랑 = 채택)")
    course_tag(s, X0, y + ph + 0.45, 6.6,
               "13주차 예시처럼 시드 3개의 평균과 표준편차로 비교했습니다. 같은 fold끼리 짝지어 몇 번 이겼는지도 셌습니다.", h=0.75)
    G, R_ = {"b": True, "c": GREEN}, {"b": True, "c": RED}
    rows = [["실험", "바꾼 것 (한 가지)", "정확도", "결론"],
            ["E0", "제공 MLP, 검증 영상 6개", "61.3", "불안정"],
            ["E1", "평가: 영상 단위 5-fold × 3시드", "58.6", ("기준선", G)],
            ["E2", "라벨: 멈춘 구간 → 준비서기", "54.9", ("실패", R_)],
            ["E3", "입력: 몸 방향 회전 정규화", "57.1", ("미채택", R_)],
            ["E4", "모델: 1D-CNN", "65.3", ("채택", G)],
            ["E5", "데이터: 라벨 오류 클립 수정", "65.5", ("채택", G)],
            ["E6", "학습: 데이터 증강", "69.0", ("채택", G)],
            ["E7", "학습: weight decay + dropout", "68.2", ("미채택", R_)],
            ["E8", "입력: 표준 골격 크기", "68.2", ("미채택", R_)],
            ["E9", "입력: 속도 채널 추가", "70.1", ("채택", G)],
            ["E10·11", "학습: 클래스 가중치 / 준비서기 촘촘히", "68.9·69.9", ("E12로", {"c": INK2})],
            ["E12", "E10 + E11", "70.3", ("채택", G)],
            ["E13", "증강: 가짜 걸음 (품새 영상 대응)", "71.8", ("채택", G)],
            ["E14", "증강: + 키포인트 떨림", ("72.0", {"b": True}), ("최종", G)],
            ["E15·16", "입력 정리 / 큰 걸음", "71.1·69.9", ("미채택", R_)],
            ["E17", "예측: 발 높이 규칙", "66.0", ("데모용", {"c": INK2})]]
    table(s, rows, X0 + 6.85, y, XW - 6.85, [0.7, 2.75, 0.95, 0.8], size=9.5, row_h=0.285, highlight_rows=(14,))

    s = S("02  모델과 실험 · E1  평가 기준 바꾸기")
    y = banner(s, "E0의 61.3%는 운 좋은 숫자였습니다. 검증 데이터로 에폭을 고르면 점수가 8~11%p 부풀려집니다.")
    picture(s, FIG / "fig7_selection_bias.png", X0, y, w=6.2,
            caption="그림 5. 최고 에폭을 골랐을 때(진한 색)와 30에폭 고정(연한 색)의 차이")
    course_tag(s, X0, y + 6.2 * 726 / 1542 + 0.5, 6.2,
               "과적합: 학습 정확도는 99%인데 검증 손실은 1.42 → 4.63으로 계속 올랐습니다.")
    steps4(s, X0 + 6.45, y, XW - 6.45, 4.85, [
        [B("검증 영상이 6개뿐이라, 어떤 영상이 뽑히느냐에 따라 검증 정확도가 에폭마다 31~61%로 흔들렸습니다.")],
        [B("영상 31개를 5묶음으로 나눠 번갈아 검증(5-fold), 시드 3개로 15번 학습. 30에폭에 고정하고 최고 에폭은 고르지 않음.")],
        [B("58.6 ± 8.8%. 같은 모델인데 fold에 따라 40~73%까지 달랐습니다.", b=True)],
        [B("이제 실험끼리 공정하게 비교할 수 있습니다. 숨어 있던 아래막기 ↔ 몸통지르기 혼동(31%, 27%)이 드러났습니다.")],
    ], size=12)

    s = S("02  모델과 실험 · E2 · E3  라벨과 입력 바꾸기 (실패)")
    y = banner(s, "둘 다 기준선보다 낮았습니다. 대신 \"멈춘 자세\"와 \"몸 방향\"이 이미 동작의 단서라는 것을 알았습니다.")
    hw = (XW - 0.3) / 2
    R_ = {"b": True, "c": RED}
    _, pw, ph = picture(s, FIG / "fig8_E2_relabel.png", X0, y, w=hw,
                        caption="그림 6. E2 왼쪽: 윈도우별 움직임 크기와 기준 0.15 m   오른쪽: 묶음별 정확도")
    rows = [["", ("E2  멈춘 구간을 준비서기로", {"b": True, "c": WHITE})],
            ["진단", "준비서기 클립 3개가 0%. 동작 클립 속 서 있는 구간이 다른 동작으로 학습됐다고 봤습니다."],
            ["바꾼 것", "1초 동안 손목·발목이 0.15 m 미만 움직인 윈도우 88개를 준비서기로 다시 라벨링"],
            ["결과", ("54.9% (−3.7%p). 준비서기 41 → 61%, 멈춘 구간 정확도 53 → 36%", {"b": True})],
            ["해석", "E1은 멈춘 구간을 이미 53% 맞혔습니다. 동작마다 멈춘 자세가 달라 그 자체가 단서였습니다."]]
    table(s, rows, X0, y + ph + 0.4, hw, [0.9, 5.05], size=10.5, row_h=(4.85 - ph - 0.4) / 5)
    fx = X0 + hw + 0.3
    _, pw3, ph3 = picture(s, FIG / "fig9_E3_by_facing.png", fx, y, h=ph,
                          caption="그림 7. E3 촬영 각도별 정확도")
    text(s, fx + pw3 + 0.15, y + 0.1, hw - pw3 - 0.15, ph - 0.1, [
        ("측면·뒷면", {"b": True, "s": 12, "after": 0}), ("56 → 62%", {"b": True, "c": GREEN, "s": 18, "after": 8}),
        ("정면", {"b": True, "s": 12, "after": 0}), ("55 → 48%", {"b": True, "c": RED, "s": 18, "after": 8}),
        ("같은 fold 비교 5/15만 나음", {"s": 11, "c": INK2})])
    rows = [["", ("E3  몸 방향 맞추기", {"b": True, "c": WHITE})],
            ["진단", "측면에서 찍은 옆차기를 앞차기로 예측. 카메라 각도 때문에 같은 동작의 좌표가 달라 보인다고 봤습니다."],
            ["바꾼 것", "윈도우마다 양쪽 골반을 잇는 선이 같은 방향을 보도록 세로축 기준으로 회전"],
            ["결과", ("57.1% (−1.5%p). 측면은 좋아졌지만 정면이 더 나빠짐", {"b": True})],
            ["해석", "지르기·막기는 정면, 앞차기는 몸을 틀고 서므로 방향 자체가 단서였습니다(가설). 입력 대신 모델을 바꿉니다(E4)."]]
    table(s, rows, fx, y + ph + 0.4, hw, [0.9, 5.05], size=10.5, row_h=(4.85 - ph - 0.4) / 5)

    s = S("02  모델과 실험 · E4  시간 순서를 보는 1D-CNN (채택)")
    y = banner(s, "팔의 궤적으로 구분해야 하는 아래막기가 41% → 60%로 가장 크게 좋아졌습니다.")
    picture(s, ROOT / "results" / "E4_cnn" / "curves.png", X0, y, w=6.2,
            caption="그림 8. E4 학습 곡선 (15회 평균 ± 표준편차). 학습 97% vs 검증 65% → E6의 진단")
    course_tag(s, X0, y + 6.2 * 600 / 1650 + 0.5, 6.2,
               "5주차 CNN: 필터가 이미지 위를 미끄러지듯, 여기서는 필터가 시간축을 따라 미끄러지며 움직임 패턴을 찾습니다.")
    steps4(s, X0 + 6.45, y, XW - 6.45, 4.85, [
        [B("아래막기와 몸통지르기는 둘 다 팔이 앞으로 나옵니다. 차이는 궤적(아래로 쓸어내림 vs 앞으로 뻗음)인데, MLP는 입력을 펴서 시간 순서를 따로 보지 못합니다.")],
        [B("모델만 1D-CNN으로 교체. 데이터·라벨·평가 방식은 E1과 같습니다.")],
        [B("65.3 ± 11.5% (+6.7%p), macro-F1 0.524 → 0.579. 같은 fold끼리 15번 중 10번 정확도, 12번 F1이 나음.", b=True)],
        [B("아래막기 → 몸통지르기 혼동은 31 → 22%로 줄었지만, 반대 방향은 27%로 그대로입니다. 학습·검증 차이 32%p의 과적합이 남아 E6에서 다룹니다.")],
    ], size=11.5)

    s = S("02  모델과 실험 · E5 라벨 오류 수정 · E6 데이터 증강 (채택)")
    y = banner(s, "영상 31개를 외우는 과적합을, 데이터를 늘리지 않고 증강으로 줄였습니다. 정확도 65.5 → 69.0%.")
    _, pw, ph = picture(s, FIG / "fig10_E5_E9_path.png", X0, y, w=7.3,
                        caption="그림 9. 왼쪽: E4 이후 실험별 정확도   오른쪽: 클래스별 재현율 E4 → E6 → E9")
    card(s, X0, y + ph + 0.45, 7.3, 4.85 - ph - 0.45, "E5  라벨 오류 수정 (데이터 쪽)", [
        B("클립별 예측 영상에서 아래막기 클립 하나가 0%. 원본을 0.1초 단위로 보니 끝 0.5초에 몸통막기가 섞여 있어 잘라냈습니다.", bullet=1, after=4),
        B("결과 65.5%로 거의 그대로. 라벨보다 동작 자체가 어려운 클립이었습니다. 클립 수정으로 fold가 바뀌지 않게 분할을 folds.json에 고정했습니다.", bullet=1),
    ], size=11)
    steps4(s, X0 + 7.55, y, XW - 7.55, 4.85, [
        [B("학습 정확도 97%, 검증 65%. 원본 영상이 31개뿐이라 동작보다 사람과 카메라 각도를 외웁니다.")],
        [B("학습 배치마다 무작위로: 좌우 반전(관절 좌우 교환), 세로축 회전 ±45°, 크기 ±10%, 속도 ±20%, 잡음 1cm")],
        [B("69.0 ± 8.1% (+3.5%p), F1 0.578 → 0.616. 흔들림 ±10.3 → ±8.1, 학습·검증 차이 32 → 23%p", b=True)],
        [B("아래막기 58 → 83%. 대신 준비서기 40 → 12%: 속도·잡음 변형이 정지 자세를 흐린 것으로 봅니다(가설).")],
    ], size=10.5)

    s = S("02  모델과 실험 · E7~E12  약한 클래스 두 개 고치기")
    y = banner(s, "몸통지르기는 움직이는 방향(속도, E9)으로, 준비서기는 불균형 처리(E12)로 고쳤습니다. E12에서 70.3%.")
    _, pw1, ph1 = picture(s, FIG / "fig11_punch_clips.png", X0, y, w=5.0,
                          caption="그림 10. 몸통지르기 클립별 재현율 (E6 · E8 · E9)")
    _, pw2, ph2 = picture(s, FIG / "fig12_ready_E10_E12.png", X0 + 5.25, y, w=XW - 5.25,
                          caption="그림 11. 준비서기 재현율·정밀도 (E9~E12)와 클립별 재현율")
    G, R_ = {"b": True, "c": GREEN}, {"b": True, "c": RED}
    rows = [["실험", "진단 → 바꾼 것", "결과", "결론"],
            ["E7", "증강 후에도 학습·검증 차이 23%p → weight decay 0.01 + 합성곱 dropout 0.2", "68.2%, E6보다 나은 fold 7/15", ("미채택", R_)],
            ["E8", "같은 사람의 아래막기를 외우나? → 모든 몸을 표준 골격 길이로", "68.2%, 최악 클립 0 → 4%", ("미채택", R_)],
            ["E9", "지르기·아래막기는 끝 자세가 겹치고 방향이 다름 → 속도 99채널 추가", "70.1%, 몸통지르기 46 → 54%", ("채택", G)],
            ["E10", "준비서기는 학습 구간의 5%라 거의 예측 안 함 → 손실에 클래스 가중치", "68.9%, 준비서기 28 → 56%", ("E12로", {"c": INK2})],
            ["E11", "같은 진단 → 준비서기 학습 구간을 3프레임 간격으로 촘촘히 (약 5배)", "69.9%, 준비서기 28 → 51%", ("E12로", {"c": INK2})],
            ["E12", "E10 + E11", ("70.3%, 준비서기 28 → 54%", {"b": True}), ("채택", G)]]
    table(s, rows, X0, y + max(ph1, ph2) + 0.42, XW, [0.6, 6.6, 3.85, 1.18], size=10.5, row_h=0.31,
          highlight_rows=(6,))

    s = S("02  모델과 실험 · E13~E17  처음 보는 품새 영상에서 걸음을 차기로 읽는 문제")
    y = banner(s, "제자리 동작만 배운 모델은 걸음을 앞차기로 읽었습니다. 걸음 증강(E14)을 최종으로, 발 높이 규칙(E17)은 데모용으로 둡니다.")
    fw = 7.7
    _, pw, ph = picture(s, FIG / "fig13_taegeuk1.png", X0, y, w=fw,
                        caption="그림 13. 태극 1장(학습에 쓰지 않은 YouTube 품새 영상): 왼쪽 원인, 오른쪽 결과 (시드 3개)")
    card(s, X0 + fw + 0.25, y, XW - fw - 0.25, ph + 0.3, "어떻게 발견했나", [
        B("학습에 쓰지 않은 YouTube 영상 3개로 E12를 시험. 한 동작씩 하는 영상은 대부분 맞혔지만, 쉬지 않고 이어지는 태극 1장은 19%.", bullet=1, after=4),
        B("걸으며 하는 막기의 발 이동(0.42~0.45 m)이 학습 데이터의 앞차기(0.50 m)만큼 큼. 키포인트 떨림도 약 3배.", bullet=1, after=4),
        B("정답은 구간별로 직접 단 대략적인 라벨. 영상 하나라 시드마다 10~20%p 흔들려, 모델 선택은 교차검증으로 했습니다.", bullet=1),
    ], size=10.5)
    G, R_ = {"b": True, "c": GREEN}, {"b": True, "c": RED}
    rows = [["실험", "진단 → 바꾼 것", "교차검증", "태극 1장 (규칙 적용)", "결론"],
            ["E13", "학습 클립은 모두 제자리 → 지르기·막기에 가짜 걸음 합성 (한 발 15~50 cm)", "71.8%", "24% (43%)", ("E14로", {"c": INK2})],
            ["E14", "태극 1장 키포인트 떨림이 학습 영상의 약 3배 → 0~3 cm 떨림 증강 추가", ("72.0%, E12보다 9/15", {"b": True}), "26% (38%)", ("최종", G)],
            ["E15", "같은 떨림 → 키포인트 정리 필터를 입력에 적용", "71.1%", "—", ("미채택", R_)],
            ["E16", "걸음이 실제보다 짧음 → 두 발이 움직이는 큰 걸음 (20~80 cm)", "69.9%", "29% (50%)", ("미채택", R_)],
            ["E17", "E14도 걸음을 앞차기로 → 두 발 높이 차이 0.2 m 미만이면 차기 제외 (예측 후처리)", "66.0%", "E14 26 → 38%", ("데모용", {"c": INK2})]]
    table(s, rows, X0, y + ph + 0.42, XW, [0.6, 6.3, 1.9, 1.85, 0.95], size=10.5, row_h=(4.85 - ph - 0.42) / 6,
          highlight_rows=(2,))

    s = S("02  모델과 실험 · 베이스라인 MLP vs 최종 모델")
    y = banner(s, "정확도 +13.4%p, 6개 클래스 모두 개선. 구조, 증강, 속도, 불균형 처리, 걸음 증강이 차례로 더해졌습니다.")
    G = {"b": True, "c": GREEN}
    rows = [["", "베이스라인 MLP (E1)", "최종 1D-CNN (E14)", "차이"],
            ["입력을 다루는 방식", "(30, 99)를 2,970개로 펼침", "위치+속도 198채널 × 30시점,\n시간축 합성곱", ""],
            ["파라미터 수", "388,934", "105,670", "약 1/4"],
            ["교차검증 정확도 (15회 평균)", "58.6 ± 8.8%", "72.0 ± 7.6%", ("+13.4%p", G)],
            ["macro-F1", "0.524", "0.643", ("+0.119", G)],
            ["아래막기 재현율", "41%", "82%", ("+41%p", G)],
            ["몸통지르기 재현율", "42%", "58%", ("+16%p", G)],
            ["준비서기 재현율", "41%", "57%", ("+16%p", G)],
            ["테스트 정확도 (직접 촬영)\n※ 평가 이후 변경 사항", "54.4% (49/90)", "72.2% (65/90)", ("+17.8%p", G)]]
    table(s, rows, X0, y, 7.9, [2.6, 2.2, 2.6, 1.2], size=12, row_h=0.52)
    card(s, X0 + 8.15, y, XW - 8.15, 4.68, "무엇이 차이를 만들었나", [
        B("구조 (E4, +6.7%p): 같은 필터를 시간축 전체에 공유해 움직임 패턴을 배움", bullet=1, after=4),
        B("증강 (E6, +3.5%p): 반전·회전·속도 변형으로 사람·각도 다양성을 늘림", bullet=1, after=4),
        B("속도 (E9, +1.1%p): 움직이는 방향을 보여 줘 몸통지르기 개선", bullet=1, after=4),
        B("불균형 처리 (E12, +0.2%p): 준비서기 재현율 28 → 54%", bullet=1, after=4),
        B("걸음 증강 (E14, +1.7%p): 처음 보는 품새 영상 19 → 26%", bullet=1),
    ], size=11.5)
    course_tag(s, X0 + 8.3, y + 3.85, XW - 8.45, "10주차 RNN/LSTM도 시간 순서를 다룹니다. 다음에 비교할 후보입니다.", h=0.7)

    # ---------------- 03 analysis & visualization ---------------------------------
    s = S("03  분석과 시각화 · 혼동 행렬")
    y = banner(s, "아래막기 → 몸통지르기는 31 → 8%로 줄었지만, 몸통지르기 → 아래막기(20%)는 남았습니다.")
    picture(s, FIG / "fig6_confusion_E1_vs_final.png", X0, y, w=8.75,
            caption="그림 11. 혼동 행렬 (행 = 정답, 열 = 예측, 행마다 비율). 왼쪽 MLP(E1), 오른쪽 최종(E14)")
    card(s, X0 + 8.95, y, XW - 8.95, 4.85, "읽는 법과 지표", [
        B("대각선 = 맞힌 비율, 나머지 = 무엇을 무엇으로 착각했는지", bullet=1, after=6),
        B("정밀도: \"아래막기\"라고 예측한 것 중 맞은 비율", bullet=1, after=3),
        B("재현율: 실제 아래막기 중 찾아낸 비율", bullet=1, after=3),
        B("F1: 둘의 조화평균. 적은 클래스가 있어 macro-F1도 봤습니다 (14주차).", bullet=1, after=8),
        B("아래막기 → 몸통지르기", b=True, after=1),
        B("31% → 8% (줄어듦)", c=GREEN, after=5),
        B("몸통지르기 → 아래막기", b=True, after=1),
        B("27% → 20% (덜 줄어듦)", c=RED, after=5),
        B("새로 늘어난 오류", b=True, after=1),
        B("옆차기 → 앞차기 13% → 22%", c=RED),
    ], size=12)

    s = S("03  분석과 시각화 · 실패 원인 분석")
    y = banner(s, "남은 실패를 데이터 쪽과 모델 쪽으로 나눴습니다. 발 높이 규칙은 라벨 정의의 한계를 숫자로 보여 줬습니다.")
    lw = 6.2
    _, pw, ph = picture(s, FIG / "fig14_kick_gate.png", X0, y, w=lw,
                        caption="그림 15. 발 높이 규칙(E17): 왼쪽 두 발 높이 차이, 오른쪽 교차검증 재현율")
    card(s, X0, y + ph + 0.4, lw, 4.85 - ph - 0.4, "라벨 정의가 정답을 바꾼다 (E2 · E17)", [
        B("규칙을 켜면 태극 1장 26 → 38%, 교차검증은 72.0 → 66.0%", bullet=1, after=4),
        B("차기 라벨 구간의 25%는 차기 사이 겨루기 자세라 발이 뜨지 않음. 폴더 라벨로는 이것도 \"차기\"라 오답 처리", bullet=1, after=4),
        B("E2와 같은 질문: 동작 영상 속 대기 자세는 무엇인가? 그래서 규칙은 데모용 옵션으로만 씀", bullet=1),
    ], size=11)
    rx, rw = X0 + lw + 0.3, XW - lw - 0.3
    card(s, rx, y, rw, 2.15, "데이터 쪽 원인", [
        [("제자리 동작만 있음  ", {"b": True}), ("걸으며 이어지는 품새는 처음 보는 입력 (태극 1장 26%)", {})],
        [("클래스 불균형  ", {"b": True}), ("준비서기는 학습 구간의 5%. E12로 28 → 54%, 짧은 클립 3개는 0%", {})],
        [("각도와 깊이  ", {"b": True}), ("측면 클립이 더 많이 틀림(E3). 카메라 쪽으로 지르는 클립은 깊이 추정이 약해 18%", {})],
    ], size=10.5)
    card(s, rx, y + 2.3, rw, 1.45, "모델 쪽 원인", [
        [("과적합  ", {"b": True}), ("학습 97% vs 검증 65% → 증강으로 차이 32 → 23%p (E6)", {})],
        [("1초 윈도우의 경계  ", {"b": True}), ("품새에서는 1초 안에 두 동작이 섞임 (태극 1장에서 확인)", {})],
    ], size=10.5)
    card(s, rx, y + 3.9, rw, 0.95, "시간이 더 있다면", [
        B("① 품새 영상 추가  ② 대기 자세 라벨 분리  ③ RNN/LSTM 비교", s=10.5),
    ], size=11, fill=CARD2)

    s = S("03  분석과 시각화 · 시각화와 테스트 결과")
    y = banner(s, "직접 찍은 영상에서 72.2% (교차검증 추정 72.0%). 아래막기를 준비서기로 읽는 새 실패를 찾았습니다.")
    TEST = ROOT / "results" / "test"
    lw = 5.7
    _, pw, ph = picture(s, TEST / "failures" / "low_block__low_block_1.png", X0, y, w=lw,
                        caption="그림 12. 데모 화면: 가장 확신하며 틀린 장면 (아래막기 → 준비서기 97%)")
    text(s, X0, y + ph + 0.38, lw, 4.85 - ph - 0.38, [
        [("화면 구성  ", {"b": True, "c": BLUE, "s": 10.5, "bullet": 1, "after": 3}),
         ("오른쪽 위에 예측 라벨과 6개 클래스의 확신도, 아래에 정답. 틀리면 빨간 테두리", {"s": 10.5, "c": INK})],
        ("아래 띠: 정답/예측을 색으로 나란히 → 언제 틀렸는지 한눈에", {"s": 10.5, "bullet": 1, "after": 3}),
        ("1초 윈도우를 5프레임 간격으로 겹쳐 예측하고 평균해 프레임마다 표시", {"s": 10.5, "bullet": 1}),
    ])
    rx, rw = X0 + lw + 0.25, XW - lw - 0.25
    box(s, rx, y, rw, 4.85, fill=CARD)
    text(s, rx + 0.2, y + 0.1, rw - 0.35, 0.42, [[
        ("테스트 결과", {"b": True, "c": BLUE, "s": 14}),
        ("   ※ 평가 이후 변경 사항", {"b": True, "c": RED, "s": 11})]], anchor="middle")
    _, cw_, ch_ = picture(s, TEST / "test_confusion_cnn.png", rx + 0.15, y + 0.55, h=2.3,
                          caption="그림 13. 테스트 혼동 행렬 (최종 CNN)")
    tx = rx + 0.15 + cw_ + 0.15
    text(s, tx, y + 0.6, rx + rw - tx - 0.15, 2.5, [
        ("직접 찍은 57초 영상 → 클립 11개, 1초 구간 90개", {"s": 10.5, "c": INK2, "after": 5}),
        [("CNN 72.2%", {"b": True, "c": GREEN, "s": 15, "after": 1}), ("  (65/90)", {"s": 10.5, "c": INK2})],
        ("MLP 54.4% (49/90)", {"s": 11, "after": 1}),
        ("macro-F1  0.715 vs 0.537", {"s": 11, "after": 6}),
        ("100%  몸통지르기 · 올려막기 · 준비서기", {"s": 10.5, "c": GREEN, "after": 1}),
        ("89%  옆차기", {"s": 10.5, "after": 1}),
        ("36%  앞차기      25%  아래막기", {"s": 10.5, "b": True, "c": RED}),
    ])
    text(s, rx + 0.2, y + 3.22, rw - 0.35, 1.6, [
        [("아래막기  ", {"b": True, "s": 10, "bullet": 1, "after": 3}),
         ("12구간 중 6개를 준비서기로. 막은 뒤 주먹이 아래에 머무는 자세가 준비서기와 비슷하고, 준비서기 가중치(E12)의 부작용으로 봅니다(가설). 교차검증 82%와 차이가 큽니다.", {"s": 10})],
        [("앞차기  ", {"b": True, "s": 10, "bullet": 1, "after": 3}),
         ("차기 사이 겨루기 자세 2~3초를 옆차기(41%)·준비서기(23%)로. E17과 같은 라벨 정의 문제. 발 높이 규칙을 켜면 67.8%로 하락.", {"s": 10})],
        [("무엇을 왜 바꿨나  ", {"b": True, "c": RED, "s": 10, "bullet": 1}),
         ("평가 때는 촬영 전이라 이 칸과 17쪽 표 마지막 줄이 비어 있었습니다. 촬영 후 결과만 채웠고 모델과 다른 숫자는 그대로입니다. 구간이 90개라 1~2개에 몇 %p 움직입니다.", {"s": 10, "c": INK})],
    ])

    # ---------------- 04 reproducibility -------------------------------------------
    s = S("04  재현성 · GitHub 레포와 실행 순서")
    y = banner(s, "영상은 올리지 않고 키포인트와 출처 표를 올립니다. README의 명령만 따라 하면 같은 표와 그래프가 나옵니다.")
    card(s, X0, y, 4.6, 4.85, "레포 구성", [
        B("README.md · requirements.txt", b=True, after=3),
        B("scripts/  p1 ~ p5, 그래프·보고서 생성", after=3),
        B("data/raw_keypoints/  클립 48개의 키포인트(.npz)", after=3),
        B("data/raw_videos/segments.csv  출처 URL·구간", after=3),
        B("checkpoints/  final_cnn.pth, final_mlp.pth", after=3),
        B("results/  실험별 결과, 혼동 행렬, 그래프", after=10),
        B("올리지 않는 것", b=True, c=RED, after=3),
        B("원본·잘라낸 영상, 데모 영상 (.gitignore)", bullet=1, after=3),
        B("GitHub", b=True, c=BLUE, after=1),
        B("https://github.com/sungjae127/AIML", s=11.5, after=2),
    ], size=12)
    rows = [["순서", "명령", "만드는 것"],
            ["0. 설치", "Python 3.10\npip install -r requirements.txt", ""],
            ["1. 데이터셋", "python scripts/p2_create_dataset.py", "1초 윈도우 (N, 30, 99)"],
            ["2. 실험 E1~E17", "python scripts/p3_kfold_eval.py --name E14_step_jitter\n  --model cnn --augment --velocity --class-weight\n  --ready-stride 3 --step-aug --jitter-aug", "results/<실험>/ 표·혼동 행렬"],
            ["3. 최종 학습", "python scripts/p3_train_final.py\n(+ --model mlp: 베이스라인)", "checkpoints/final_cnn.pth"],
            ["4. 테스트·데모", "python scripts/p5_test_and_demo.py\n(+ --kick-gate 0.2: 발 높이 규칙)", "테스트 혼동 행렬, demo.mp4"],
            ["5. 그래프", "python scripts/make_report_figures.py", "results/figures/"]]
    table(s, rows, X0 + 4.85, y, XW - 4.85, [1.25, 4.1, 2.0], size=11, row_h=0.62)
    text(s, X0 + 4.85, y + 0.62 * 7 + 0.15, XW - 4.85, 0.5, [
        ("영상이 있으면 p1(키포인트 추출)부터, 없으면 올려 둔 키포인트로 1번부터 실행합니다. 시드(0, 1, 2)와 5-fold 분할(results/folds.json)을 고정해 같은 결과가 나옵니다.",
         {"s": 11, "c": INK2})])

    s = S("정리 · 무엇을 배웠나")
    y = banner(s, "정확도 숫자보다 \"왜 그 숫자가 나왔는지\"를 실험으로 확인하는 과정이 더 중요했습니다.")
    cw = (XW - 0.3 * 2) / 3
    cards = [("데이터", [
                 B("좋은 영상의 조건(한 사람·전신·실사)을 검색 단계에서 먼저 거르는 것이 가장 효과가 컸습니다.", bullet=1, after=6),
                 B("영상 단위 분할과 재업로드 확인으로 점수가 부풀려지는 것을 막았습니다.", bullet=1)]),
             ("실험", [
                 B("평가 기준부터 고쳐야 이후 실험을 믿을 수 있었습니다 (E1).", bullet=1, after=6),
                 B("실패한 E2·E3·E7·E8도 가설을 하나씩 배제했고, 처음 보는 영상 시험이 걸음 문제(E13~E17)를 찾아 줬습니다.", bullet=1)]),
             ("한계와 다음", [
                 B("몸통지르기 → 아래막기 혼동(20%)과 걸으며 이어지는 품새(26%)는 해결하지 못했습니다.", bullet=1, after=6),
                 B("품새·비스듬한 각도 데이터 추가와 RNN/LSTM 비교가 다음 단계입니다.", bullet=1)])]
    for i, (t, b) in enumerate(cards):
        card(s, X0 + i * (cw + 0.3), y, cw, 2.45, t, b, size=12.5)
    course_tag(s, X0, y + 2.6, XW, "4주차 MLP · 5주차 CNN·Adam · 10주차 시퀀스 데이터 · 13주차 시드 평균±표준편차 · 14주차 혼동 행렬·F1·실패 분석", h=0.55)
    sy = y + 3.4
    stats = [("31 → 48", "출처 영상 → 클립"), ("58.6%", "베이스라인 MLP"), ("72.0%", "최종 1D-CNN (E14)"), ("+41%p", "아래막기 재현율")]
    sw = (XW - 0.3 * 3) / 4
    for i, (v, l) in enumerate(stats):
        sx = X0 + i * (sw + 0.3)
        box(s, sx, sy, sw, 1.45, fill=CARD2)
        text(s, sx, sy + 0.1, sw, 0.8, [(v, {"b": True, "c": BLUE, "s": 30})], anchor="middle", align=PP_ALIGN.CENTER)
        text(s, sx, sy + 0.9, sw, 0.4, [(l, {"s": 12, "c": INK2})], anchor="middle", align=PP_ALIGN.CENTER)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    prs = Presentation(args.template)
    layout, parts = header_parts(prs)
    n_template = len(prs.slides)

    # cover
    cover = prs.slides[0]
    text(cover, 0.62, 4.35, 8.0, 1.6, [
        ("MediaPipe 3D 키포인트로 태권도 기본동작 6종 인식하기", {"b": True, "c": WHITE, "s": 22, "after": 6}),
        ("베이스라인 MLP 58.6% → 최종 1D-CNN 72.0% (영상 단위 5-fold 교차검증)", {"c": RGBColor(0xCF, 0xE4, 0xF5), "s": 15, "after": 14}),
        ("20224447  박성재", {"b": True, "c": WHITE, "s": 16}),
    ])

    # contents: replace the template's instruction lines with a one-line summary
    contents = prs.slides[1]
    for sh in contents.shapes:
        if sh.has_text_frame and sh.text_frame.text.startswith("3쪽부터"):
            tf = sh.text_frame
            paras = tf.paragraphs
            for p in paras[1:]:
                p._p.getparent().remove(p._p)
            p = paras[0]
            for r in p.runs:
                r.text = ""
            p.runs[0].text = "한 줄 요약  YouTube 영상 31개에서 클립 48개를 만들고, 실험 17번을 거쳐 속도 입력·불균형 처리·걸음 증강을 더한 1D-CNN을 최종 모델로 정했습니다."

    build(prs, layout, parts)

    # order: cover, contents, new slides..., closing; drop the empty template section slides
    sldIdLst = prs.slides._sldIdLst
    ids = list(sldIdLst)
    template_ids, new_ids = ids[:n_template], ids[n_template:]
    closing = template_ids[-1]
    for sid in template_ids[2:-1]:
        prs.part.drop_rel(sid.get(qn("r:id")))
        sldIdLst.remove(sid)
    sldIdLst.remove(closing)
    sldIdLst.append(closing)

    # keep PowerPoint sections consistent with the new slide list
    ns14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
    for sec in prs.part._element.iter(f"{{{ns14}}}sectionLst"):
        secs = sec.findall(f"{{{ns14}}}section")
        all_ids = [s.get("id") for s in sldIdLst]
        for i, section in enumerate(secs):
            lst = section.find(f"{{{ns14}}}sldIdLst")
            for c in list(lst):
                lst.remove(c)
            chosen = all_ids[:-1] if i == 0 else all_ids[-1:]
            for sid in chosen:
                e = etree.SubElement(lst, f"{{{ns14}}}sldId")
                e.set("id", sid)

    # make the repository address clickable
    for sl in prs.slides:
        for sh in sl.shapes:
            if sh.has_text_frame:
                for para in sh.text_frame.paragraphs:
                    for r in para.runs:
                        if r.text.startswith("https://github.com/"):
                            r.hyperlink.address = r.text

    prs.save(args.out)
    print("saved", args.out, "slides:", len(prs.slides))


if __name__ == "__main__":
    main()
