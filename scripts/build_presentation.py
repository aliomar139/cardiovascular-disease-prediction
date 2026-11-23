"""Build the editable PowerPoint from the HTML presentation and saved results."""
from pathlib import Path
import csv
import re

import pandas as pd
from bs4 import BeautifulSoup
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "deliverables/Cardiovascular_Disease_Prediction_Slides.html"
OUTPUT = ROOT / "deliverables/Cardiovascular_Disease_Prediction_Presentation.pptx"
TEMP = ROOT / ".build/presentation-from-html.pptx"
WIDTH, HEIGHT = 13.333333, 7.5


def color(value):
    value = value.removeprefix("#")
    return RGBColor(*(int(value[i:i + 2], 16) for i in (0, 2, 4)))


def box(slide, x, y, w, h, fill, line=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
    return shape


def text(slide, value, x, y, w, h, size=15, fill=None, font=None, bold=False,
         align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(0)
    frame.margin_top = frame.margin_bottom = Inches(0)
    frame.vertical_anchor = valign
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.space_after = Pt(0)
    paragraph.line_spacing = 1.08
    run = paragraph.add_run()
    run.text = value
    run.font.name = font or BODY
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = fill or INK
    return shape


def rule(slide, x, y, w, fill=None, h=.012):
    return box(slide, x, y, w, h, fill or RULE)


def line(slide, x1, y1, x2, y2, fill):
    shape = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    shape.line.color.rgb = fill
    shape.line.width = Pt(1.3)
    return shape


def new_slide(prs, blank, paper=None):
    slide = prs.slides.add_slide(blank)
    paper = paper or PAPER
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = paper
    return slide


def add_header(slide, section, title, index):
    text(slide, section.select_one(".kicker").get_text(" ", strip=True).upper(), .72, .34, 5, .24, 9.5, ACCENT, BODY, True)
    text(slide, f"{index:02} / 15", 11.75, .34, .85, .24, 9.5, MUTED, BODY, False, PP_ALIGN.RIGHT)
    rule(slide, .72, .72, 11.9)
    if title:
        text(slide, title, .72, .91, 11.7, .75, 27, INK, DISPLAY, True)


def add_footer(slide, section):
    source = section.select_one(".source")
    if source:
        rule(slide, .72, 7.0, 11.9)
        text(slide, source.get_text(" ", strip=True), .72, 7.08, 11.75, .22, 7.7, MUTED)


def validate_source(sections, test_rows, cv_rows):
    assert len(sections) == 15, f"Expected 15 HTML slides, found {len(sections)}"
    assert [s.select_one(".folio").get_text(strip=True) for s in sections[1:]] == [f"{i:02} / 15" for i in range(2, 16)]
    html_rows = [[cell.get_text(" ", strip=True) for cell in tr.find_all(["th", "td"], recursive=False)]
                 for tr in sections[10].select("table tr")]
    assert len(html_rows) == len(test_rows) + 1
    for row in html_rows[1:]:
        source = test_rows[row[0]]
        expected = [row[0], f'{float(source["roc_auc"]):.5f}', f'{float(source["accuracy"]):.2%}',
                    f'{float(source["class_0_recall"]):.2%}', f'{float(source["class_1_precision"]):.2%}',
                    f'{float(source["class_1_recall"]):.2%}', f'{float(source["class_1_f1"]):.2%}']
        assert row == expected, f"HTML test-metric row differs from saved results: {row[0]}"
    for row in sections[9].select(".chart-row"):
        name = row.find("span").get_text(" ", strip=True)
        value = row.strong.get_text(strip=True)
        assert value == f'{float(cv_rows[name]["mean_roc_auc"]):.5f}', f"HTML CV score differs for {name}"


def build():
    global PAPER, PAPER2, INK, MUTED, RULE, ACCENT, DARK, WHITE, DISPLAY, BODY
    soup = BeautifulSoup(HTML.read_text(encoding="utf-8"), "html.parser")
    tokens = dict(re.findall(r"(--[\w-]+):\s*([^;]+);", soup.style.get_text()))
    PAPER = color(tokens["--color-paper"])
    PAPER2 = color(tokens["--color-paper-2"])
    INK = color(tokens["--color-ink"])
    MUTED = color(tokens["--color-muted"])
    RULE = color(tokens["--color-rule"])
    ACCENT = color(tokens["--color-accent"])
    DARK = color(tokens["--color-dark"])
    WHITE = color(tokens["--color-white"])
    DISPLAY = tokens["--font-display"].split(",")[0].strip().strip('"')
    BODY = tokens["--font-body"].split(",")[0].strip().strip('"')
    sections = soup.select("main.deck > section.slide")
    with (ROOT / "results/comparison_test.csv").open(encoding="utf-8-sig", newline="") as handle:
        test_rows = {row["model"]: row for row in csv.DictReader(handle)}
    with (ROOT / "results/comparison_cv.csv").open(encoding="utf-8-sig", newline="") as handle:
        cv_rows = {row["model"]: row for row in csv.DictReader(handle)}
    validate_source(sections, test_rows, cv_rows)

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(WIDTH), Inches(HEIGHT)
    blank = prs.slide_layouts[6]

    # 1. Title
    s = new_slide(prs, blank, DARK)
    cover = sections[0]
    copy = cover.select_one(".cover-copy")
    text(s, copy.select_one(".eyebrow").get_text(" ", strip=True).upper(), .85, .82, 5.8, .3, 10, ACCENT, BODY, True)
    text(s, copy.h1.get_text(" ", strip=True), .85, 1.5, 6.1, 1.8, 34, PAPER, DISPLAY, True)
    text(s, copy.select_one(".subtitle").get_text(" ", strip=True), .85, 3.45, 5.8, .8, 16, color("#d3ddd3"), BODY)
    for i, item in enumerate(copy.select(".author-block > div")):
        x = .85 + (i % 2) * 2.9
        y = 4.65 + (i // 2) * .68
        text(s, item.span.get_text(" ", strip=True).upper(), x, y, 2.6, .2, 8.5, color("#c7d1c8"), BODY, True)
        text(s, item.strong.get_text(" ", strip=True), x, y + .22, 2.65, .28, 11, PAPER, BODY, True)
    for diameter in [3.8, 2.8, 1.8]:
        ring = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(8.0 + (3.8 - diameter) / 2), Inches(1.35 + (3.8 - diameter) / 2), Inches(diameter), Inches(diameter))
        ring.fill.background(); ring.line.color.rgb = color("#49665f"); ring.line.width = Pt(1)
    coords = [(7.95, 3.25), (8.85, 3.25), (9.25, 2.3), (9.7, 4.05), (10.28, 1.9), (10.75, 3.4), (11.25, 2.7), (11.9, 3.25), (12.05, 3.25)]
    for a, b in zip(coords, coords[1:]):
        line(s, *a, *b, color("#d57a58"))

    # 2. Problem pitch
    s = new_slide(prs, blank); sec = sections[1]
    add_header(s, sec, sec.h2.get_text(" ", strip=True), 2)
    ps = sec.select(".pitch-copy p")
    text(s, ps[0].get_text(" ", strip=True), .85, 2.0, 4.55, 1.4, 16, INK)
    text(s, ps[1].get_text(" ", strip=True), .85, 3.52, 4.55, .8, 14, MUTED)
    text(s, sec.select_one(".scope-note").get_text(" ", strip=True), .85, 5.05, 4.65, .86, 12, INK)
    nodes = sec.select(".diagram-node")
    for i, node in enumerate(nodes):
        x = 5.75 + i * 2.2
        box(s, x, 2.7, 1.85, 1.45, WHITE, RULE)
        text(s, node.strong.get_text(" ", strip=True), x + .1, 3.02, 1.65, .35, 17, ACCENT, DISPLAY, True, PP_ALIGN.CENTER)
        text(s, node.span.get_text(" ", strip=True), x + .12, 3.48, 1.6, .5, 10, MUTED, BODY, False, PP_ALIGN.CENTER)
        if i < 2:
            text(s, "→", x + 1.87, 3.2, .3, .3, 17, ACCENT, BODY, True, PP_ALIGN.CENTER)
    add_footer(s, sec)

    # 3. Dataset
    s = new_slide(prs, blank); sec = sections[2]
    add_header(s, sec, "The two labels are almost evenly represented", 3)
    text(s, "70,000", .9, 2.25, 3.2, .8, 43, ACCENT, DISPLAY)
    text(s, "records in the source CSV", .92, 3.08, 3.3, .3, 12, MUTED)
    text(s, "13", .9, 4.0, 3.0, .8, 43, ACCENT, DISPLAY)
    text(s, "columns, including ID and target", .92, 4.84, 3.5, .3, 12, MUTED)
    text(s, "12 prepared fields go into the models", .92, 5.55, 3.8, .5, 13, INK, BODY, True)
    bar_y = 3.0
    box(s, 5.0, bar_y, 3.45, .42, DARK)
    box(s, 8.45, bar_y, 3.45, .42, ACCENT)
    text(s, "Class 0 · 35,021", 5.0, 3.58, 3.45, .3, 12, INK, BODY, True)
    text(s, "Class 1 · 34,979", 8.45, 3.58, 3.45, .3, 12, INK, BODY, True)
    text(s, "The classes are close in size, so accuracy is readable. Class-specific recall still matters.", 5.0, 4.42, 6.9, .8, 15, INK)
    text(s, "Age · pressure · body measurements · cholesterol · glucose · gender · lifestyle", 5.0, 5.6, 6.9, .65, 12, MUTED)
    add_footer(s, sec)

    # 4. Preparation
    s = new_slide(prs, blank); sec = sections[3]
    add_header(s, sec, sec.h2.get_text(" ", strip=True), 4)
    items = sec.select(".clean-steps li")
    for i, item in enumerate(items):
        x = .85 + (i % 3) * 3.95
        y = 2.05 + (i // 3) * 1.2
        box(s, x, y, 3.55, .88, WHITE, RULE)
        text(s, item.b.get_text(" ", strip=True), x + .14, y + .12, 3.25, .22, 11, ACCENT, BODY, True)
        detail = item.get_text(" ", strip=True)[len(item.b.get_text(" ", strip=True)):].strip()
        text(s, detail, x + .14, y + .4, 3.25, .38, 9.5, INK)
    text(s, "1,348", 9.25, 4.72, 2.5, .8, 42, ACCENT, DISPLAY)
    text(s, "records had changed predictors", 9.28, 5.52, 2.9, .44, 12, INK)
    add_footer(s, sec)

    # 5. Profile grouping and leakage
    s = new_slide(prs, blank); sec = sections[4]
    add_header(s, sec, sec.select_one(".slide-body h2").get_text(" ", strip=True), 5)
    paragraphs = sec.select(".slide-body.split > div:first-child p")
    text(s, paragraphs[0].get_text(" ", strip=True), .9, 2.0, 3.25, 1.35, 15, INK)
    text(s, paragraphs[1].get_text(" ", strip=True), .9, 3.65, 3.25, .85, 12, MUTED)
    box(s, 4.45, 1.82, 7.95, 3.65, WHITE, RULE)
    nodes = sec.select(".diagram-node")
    for i, node in enumerate(nodes):
        x = 4.75 + i * 2.55
        box(s, x, 2.65, 2.0, 1.35, PAPER, RULE)
        text(s, node.strong.get_text(" ", strip=True), x + .1, 2.92, 1.8, .33, 14, ACCENT, DISPLAY, True, PP_ALIGN.CENTER)
        text(s, node.span.get_text(" ", strip=True), x + .12, 3.38, 1.76, .48, 10, MUTED, BODY, False, PP_ALIGN.CENTER)
        if i < 2:
            text(s, "?", x + 2.08, 3.12, .3, .35, 17, ACCENT, BODY, True, PP_ALIGN.CENTER)
    text(s, sec.select_one(".source").get_text(" ", strip=True), .9, 5.8, 11.4, .6, 12, INK)
    add_footer(s, sec)

    # 6. Evaluation design
    s = new_slide(prs, blank); sec = sections[5]
    add_header(s, sec, "One saved split; five folds inside training", 6)
    text(s, "55,999", .9, 2.0, 3.2, .7, 38, ACCENT, DISPLAY)
    text(s, "training records", .92, 2.72, 3.1, .3, 12, MUTED)
    text(s, "14,001", 4.0, 2.0, 3.1, .7, 38, ACCENT, DISPLAY)
    text(s, "test records", 4.02, 2.72, 3.1, .3, 12, MUTED)
    box(s, .9, 3.48, 8.35, .38, DARK)
    box(s, 9.25, 3.48, 2.1, .38, color("#e6ad91"))
    text(s, "80% training", .9, 3.95, 8.35, .28, 11, INK, BODY, True, PP_ALIGN.CENTER)
    text(s, "20% test", 9.25, 3.95, 2.1, .28, 11, INK, BODY, True, PP_ALIGN.CENTER)
    text(s, "Five group-aware folds", .9, 4.6, 3.2, .34, 15, INK, DISPLAY, True)
    for i in range(5):
        box(s, 4.0 + i * .7, 4.62, .54, .24, ACCENT if i == 0 else PAPER2, RULE)
    text(s, "The validation fold rotates; matching profiles stay together.", .9, 5.16, 7.4, .38, 12, MUTED)
    text(s, "The test set was consulted earlier, so these results are follow-up comparisons.", .9, 5.8, 11.2, .45, 12, INK)
    add_footer(s, sec)

    # 7. Model families
    s = new_slide(prs, blank); sec = sections[6]
    add_header(s, sec, sec.h2.get_text(" ", strip=True), 7)
    for i, card in enumerate(sec.select(".model-card")):
        x = .82 + (i % 3) * 4.0
        y = 1.95 + (i // 3) * 2.12
        box(s, x, y, 3.6, 1.78, WHITE, RULE)
        text(s, card.h3.get_text(" ", strip=True), x + .18, y + .16, 3.25, .34, 15, ACCENT, DISPLAY, True)
        text(s, card.p.get_text(" ", strip=True), x + .18, y + .68, 3.24, .86, 11, INK)
    text(s, "Random Forest averages trees. Boosting adds trees in sequence.", .85, 6.15, 11.5, .35, 12, MUTED)
    add_footer(s, sec)

    # 8. Hyperparameters and selected setting
    s = new_slide(prs, blank); sec = sections[7]
    add_header(s, sec, sec.h2.get_text(" ", strip=True), 8)
    positions = [(.85, 1.9), (4.85, 1.9), (8.85, 1.9), (2.85, 3.85), (6.85, 3.85)]
    for card, (x, y) in zip(sec.select(".parameter-card"), positions):
        selected = "selected" in card.get("class", [])
        box(s, x, y, 3.6, 1.62, color("#eee5d8") if selected else WHITE,
            ACCENT if selected else RULE)
        label = card.select_one(".selected-label")
        heading_y = y + (.13 if label else .2)
        if label:
            text(s, label.get_text(" ", strip=True).upper(), x + .16, y + .12, 3.25, .2, 8.5, ACCENT, BODY, True)
        text(s, card.h3.get_text(" ", strip=True), x + .16, heading_y + .22, 3.25, .32, 14, ACCENT, DISPLAY, True)
        text(s, card.p.get_text(" ", strip=True), x + .16, heading_y + .68, 3.25, .72, 10, INK)
    text(s, sec.select_one(".parameter-note").get_text(" ", strip=True), .9, 5.78, 11.45, .83, 11, INK)
    add_footer(s, sec)

    # 9. Feature handling
    s = new_slide(prs, blank); sec = sections[8]
    add_header(s, sec, sec.select_one(".search-panel h2").get_text(" ", strip=True), 9)
    box(s, .85, 1.75, 7.35, 4.95, WHITE, RULE)
    for i, step in enumerate(sec.select(".search-step")):
        y = 2.05 + i * 1.37
        box(s, 1.1, y, .45, .45, DARK)
        text(s, step.b.get_text(" ", strip=True), 1.1, y + .01, .45, .42, 17, PAPER, DISPLAY, True,
             PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        detail = step.p.get_text(" ", strip=True)
        text(s, detail, 1.8, y, 5.95, .85, 12, INK)
        if i < 2:
            rule(s, 1.8, y + .99, 5.9, RULE)
    box(s, 8.55, 1.75, 3.85, 4.95, DARK)
    note = sec.select_one(".drop-note")
    text(s, note.h3.get_text(" ", strip=True), 8.85, 2.1, 3.25, .9, 18, color("#e39573"), DISPLAY, True)
    paragraphs = note.select("p")
    text(s, paragraphs[0].get_text(" ", strip=True), 8.85, 3.25, 3.25, 1.0, 12, PAPER)
    text(s, paragraphs[1].get_text(" ", strip=True), 8.85, 4.45, 3.25, .75, 11, color("#c7d1c8"))
    text(s, note.select_one(".metric-line").get_text(" ", strip=True), 8.85, 5.55, 3.25, .8, 10, color("#c7d1c8"))
    add_footer(s, sec)

    # 10. Cross-validation results
    s = new_slide(prs, blank); sec = sections[9]
    add_header(s, sec, "CatBoost ranked first, by a small margin", 10)
    text(s, "Mean ROC-AUC across the same five training folds.", .9, 1.9, 5.0, .45, 14, MUTED)
    chart_rows = sec.select(".chart-row")
    for i, row in enumerate(chart_rows):
        y = 2.35 + i * .68
        name = row.find("span").get_text(" ", strip=True)
        value = float(row.strong.get_text(strip=True))
        pct = max(0, min(1, (value - .77) / .035))
        text(s, name, .9, y, 2.2, .28, 12, INK, BODY, name == "CatBoost")
        box(s, 3.2, y + .03, 6.6, .18, PAPER2)
        box(s, 3.2, y + .03, 6.6 * pct, .18, ACCENT if name == "CatBoost" else MUTED)
        text(s, f"{value:.5f}", 10.0, y - .02, 1.05, .3, 12, INK, BODY, True, PP_ALIGN.RIGHT)
    text(s, "The difference from XGBoost was 0.00473.", .9, 6.15, 6.3, .32, 12, ACCENT, BODY, True)
    add_footer(s, sec)

    # 11. Test metrics
    s = new_slide(prs, blank); sec = sections[10]
    add_header(s, sec, sec.h2.get_text(" ", strip=True), 11)
    rows = [[cell.get_text(" ", strip=True) for cell in tr.find_all(["th", "td"], recursive=False)]
            for tr in sec.select("table tr")]
    table_shape = s.shapes.add_table(len(rows), 7, Inches(.72), Inches(2.0), Inches(11.9), Inches(3.95))
    table = table_shape.table
    for j, w in enumerate([2.25, 1.37, 1.35, 1.65, 1.78, 1.62, 1.62]):
        table.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        table.rows[i].height = Inches(.56 if i == 0 else .66)
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.text = value
            cell.margin_left = cell.margin_right = Inches(.05)
            cell.margin_top = cell.margin_bottom = Inches(.04)
            cell.fill.solid()
            cell.fill.fore_color.rgb = DARK if i == 0 else (color("#eee5d8") if i == len(rows) - 1 else PAPER)
            for paragraph in cell.text_frame.paragraphs:
                paragraph.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                for run in paragraph.runs:
                    run.font.name = BODY
                    run.font.size = Pt(8.5)
                    run.font.bold = i == 0 or i == len(rows) - 1
                    run.font.color.rgb = PAPER if i == 0 else INK
    text(s, sec.select_one(".small.muted").get_text(" ", strip=True), .85, 6.15, 11.5, .52, 10, MUTED)
    add_footer(s, sec)

    # 12. Threshold comparison
    s = new_slide(prs, blank); sec = sections[11]
    add_header(s, sec, sec.h2.get_text(" ", strip=True), 12)
    text(s, sec.select_one(".small.muted").get_text(" ", strip=True), .9, 1.78, 11.4, .45, 12, MUTED)
    threshold_rows = [[cell.get_text(" ", strip=True) for cell in tr.find_all(["th", "td"], recursive=False)]
                      for tr in sec.select("table tr")]
    threshold_shape = s.shapes.add_table(len(threshold_rows), 3, Inches(.9), Inches(2.38), Inches(11.4), Inches(3.05))
    threshold_table = threshold_shape.table
    for j, width in enumerate([5.4, 3.0, 3.0]):
        threshold_table.columns[j].width = Inches(width)
    for i, row in enumerate(threshold_rows):
        threshold_table.rows[i].height = Inches(.5 if i == 0 else .51)
        for j, value in enumerate(row):
            cell = threshold_table.cell(i, j)
            cell.text = value
            cell.margin_left = cell.margin_right = Inches(.12)
            cell.margin_top = cell.margin_bottom = Inches(.04)
            cell.fill.solid()
            cell.fill.fore_color.rgb = DARK if i == 0 else (color("#eee5d8") if i == len(threshold_rows) - 1 else PAPER)
            for paragraph in cell.text_frame.paragraphs:
                paragraph.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                for run in paragraph.runs:
                    run.font.name = BODY
                    run.font.size = Pt(13)
                    run.font.bold = i == 0 or i == len(threshold_rows) - 1
                    run.font.color.rgb = PAPER if i == 0 else INK
    text(s, sec.select_one(".threshold-note").get_text(" ", strip=True), .9, 5.72, 11.4, .78, 11, INK)
    add_footer(s, sec)

    # 13. Confusion matrix
    s = new_slide(prs, blank); sec = sections[12]
    add_header(s, sec, "CatBoost predictions at the 0.5 cutoff", 13)
    names = ["Actual positive", "Actual negative"]
    text(s, "Predicted", .92, 2.0, 1.5, .3, 11, MUTED, BODY, True)
    text(s, names[0], 3.0, 2.0, 2.15, .32, 11, MUTED, BODY, True, PP_ALIGN.CENTER)
    text(s, names[1], 5.3, 2.0, 2.15, .32, 11, MUTED, BODY, True, PP_ALIGN.CENTER)
    values = [[("4,906", "TP · correct positive", DARK, PAPER), ("1,566", "FP · false positive", color("#e7b59c"), INK)],
              [("2,090", "FN · false negative", color("#e7b59c"), INK), ("5,439", "TN · correct negative", DARK, PAPER)]]
    row_labels = ["Positive", "Negative"]
    for i in range(2):
        text(s, row_labels[i], .9, 2.82 + i * 1.22, 1.65, .32, 11, MUTED, BODY, True)
        for j in range(2):
            count, label, fill, ink = values[i][j]
            x, y = 2.7 + j * 2.28, 2.5 + i * 1.22
            box(s, x, y, 2.12, 1.08, fill)
            text(s, count, x + .12, y + .12, 1.88, .42, 22, ink, DISPLAY, True, PP_ALIGN.CENTER)
            text(s, label, x + .08, y + .64, 1.96, .22, 8.5, ink, BODY, False, PP_ALIGN.CENTER)
    notes = ["TP: correct positive predictions", "FP: negative records predicted positive",
             "FN: positive records predicted negative", "TN: correct negative predictions"]
    for i, note in enumerate(notes):
        text(s, note, 7.5, 2.45 + i * .7, 4.55, .44, 12, INK)
    text(s, "Recall = TP ÷ (TP + FN). Specificity = TN ÷ (TN + FP).", 7.5, 5.45, 4.6, .62, 12, ACCENT, BODY, True)
    add_footer(s, sec)

    # 14. Lower-threshold confusion matrix
    s = new_slide(prs, blank); sec = sections[13]
    add_header(s, sec, "CatBoost predictions at the 0.37 cutoff", 14)
    text(s, sec.select_one(".matrix-layout > div > p").get_text(" ", strip=True), .92, 1.78, 6.4, .42, 11, MUTED)
    text(s, "Predicted", .92, 2.0, 1.5, .3, 11, MUTED, BODY, True)
    text(s, "Actual positive", 3.0, 2.0, 2.15, .32, 11, MUTED, BODY, True, PP_ALIGN.CENTER)
    text(s, "Actual negative", 5.3, 2.0, 2.15, .32, 11, MUTED, BODY, True, PP_ALIGN.CENTER)
    cells = sec.select(".matrix .cell")
    row_labels = ["Positive", "Negative"]
    for i in range(2):
        text(s, row_labels[i], .9, 2.82 + i * 1.22, 1.65, .32, 11, MUTED, BODY, True)
        for j in range(2):
            index = i * 2 + j
            cell = cells[index]
            count = cell.b.get_text(" ", strip=True)
            label = cell.span.get_text(" ", strip=True)
            fill = DARK if index in (0, 3) else color("#e7b59c")
            ink = PAPER if index in (0, 3) else INK
            x, y = 2.7 + j * 2.28, 2.5 + i * 1.22
            box(s, x, y, 2.12, 1.08, fill)
            text(s, count, x + .12, y + .12, 1.88, .42, 22, ink, DISPLAY, True, PP_ALIGN.CENTER)
            text(s, label, x + .08, y + .64, 1.96, .22, 8.5, ink, BODY, False, PP_ALIGN.CENTER)
    notes = sec.select(".matrix-notes p")
    for i, note in enumerate(notes[:4]):
        text(s, note.get_text(" ", strip=True), 7.5, 2.45 + i * .7, 4.55, .44, 12, INK)
    text(s, notes[4].get_text(" ", strip=True), 7.5, 5.45, 4.6, .68, 11, ACCENT, BODY, True)
    add_footer(s, sec)

    # 15. Feature importance
    s = new_slide(prs, blank); sec = sections[14]
    add_header(s, sec, "Pressure and age lead this model’s importance scores", 15)
    text(s, "PredictionValuesChange summarizes how each feature affects changes in fitted predictions.", .9, 1.82, 5.2, .62, 14, INK)
    text(s, "These scores describe this model; they do not show that a feature causes the label.", .9, 2.72, 5.0, .62, 12, MUTED)
    features = pd.read_csv(ROOT / "results/feature_importance.csv").head(6)
    friendly = {"ap_hi": "Systolic pressure", "ap_lo": "Diastolic pressure", "age_years": "Age", "bmi": "BMI", "cholesterol": "Cholesterol", "weight": "Weight"}
    maximum = float(features.prediction_values_change.max())
    for i, row in enumerate(features.itertuples(index=False)):
        y = 2.0 + i * .62
        name = friendly.get(row.feature, row.feature)
        value = float(row.prediction_values_change)
        text(s, name, 6.0, y, 1.7, .27, 10.5, INK)
        box(s, 7.85, y + .03, 3.35, .15, PAPER2)
        box(s, 7.85, y + .03, 3.35 * value / maximum, .15, ACCENT if i == 0 else MUTED)
        text(s, f"{value:.1f}%", 11.38, y - .01, .75, .28, 10.5, INK, BODY, True, PP_ALIGN.RIGHT)
    add_footer(s, sec)

    prs.core_properties.title = "Cardiovascular disease prediction"
    prs.core_properties.author = "Ali Omar"
    prs.core_properties.subject = "Lebanese University machine learning project"
    TEMP.parent.mkdir(exist_ok=True)
    prs.save(TEMP)
    TEMP.replace(OUTPUT)
    print(f"Built {len(prs.slides)} editable slides from {HTML}")
    return OUTPUT


PAPER = PAPER2 = INK = MUTED = RULE = ACCENT = DARK = WHITE = None
DISPLAY = "Cambria"
BODY = "Segoe UI"

if __name__ == "__main__":
    build()
