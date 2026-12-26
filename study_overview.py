# Author: Abhijit Pelia, Elton Liu, Thai Phan
# Purpose:    Draw Figure 1 of the report: an overview of the study from repository selection to
#             the results of each research question. The numbers in the boxes are typed in by
#             hand from analysis_codage/dataset_stats.md, summary.md and rq3_summary.md.
# How-to-run: python study_overview.py
# Command line parameters:
#     none
# Output files:
#     analysis_codage/study_overview.png - the figure at 300 dpi
#     analysis_codage/study_overview.pdf - the same figure as a PDF
# Dependencies (pip install -r requirements.txt):
#     matplotlib - draws the boxes, arrows and text

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Font (the first one installed is used) and colours
plt.rcParams["font.family"] = ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"]
NAVY, INK, GREY = "#1F4E8C", "#222222", "#4A5A70"
FILL, EDGE = "#EEF3FA", "#9DB3D1"
RFILL, REDGE = "#E1F5EE", "#5DCAA5"
BAND = "#F7F9FC"

# Figure size in inches, with one inch per axis unit
W, H = 10.0, 8.6
fig = plt.figure(figsize=(W, H), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

LABEL_X, X0, X1 = 0.25, 2.05, 9.8   # stage label column and content area
# Box height, row height and top of the first row
BOX_H, ROW_H, TOP = 0.95, 1.6, H - 0.3

# One row per stage: (stage label, [(box title, box text), ...], True for the results row)
rows = [
    ("1. Data\ncollection", [
        ("CodAGE", "160,398 repositories\nwith CodeRabbit activity"),
        ("Sustained use and groups", "1,033 stopped\n2,195 active"),
        ("1:1 matching", "on adoption month and size\n972 pairs"),
    ], False),
    ("2. Download and\npreprocessing", [
        ("Download pull requests", "GitHub API, 1,756 repositories\nabout 1.6 million PRs"),
        ("Eligibility filter", "no drafts, bots or side branches\n1,036,426 eligible PRs"),
        ("Keep complete pairs", "both repositories usable\n780 pairs"),
    ], False),
    ("3. Study\ndesign", [
        ("Rolling windows", "90-day observation + 90-day outcome,\nmoved forward every 30 days"),
        ("Labels", "Continued, Transitional, Discontinued\n10,283 windows, 1,056 repositories"),
    ], False),
    ("4. Methodology\nand evaluation", [
        ("RQ1", "weighted stop rate,\nKaplan–Meier, switching"),
        ("RQ2", "one value per repository,\nstopped vs. never stopped"),
        ("RQ3", "Logistic Regression, Random Forest,\n10-fold CV grouped by pair"),
    ], False),
    ("5. Results", [
        ("RQ1", "11% stopped; 89% still\nusing after 12 months"),
        ("RQ2", "same coverage (96%);\nlittle difference before a stop"),
        ("RQ3", "AUC 0.70, vs. 0.50 and\n0.67 for baselines"),
    ], True),
]

# Function: box
# Purpose:  Draw one rounded box with a bold title and its text. Result boxes are green.
#
# Parameters:
#     @param x      - left edge
#     @param y      - bottom edge
#     @param w      - width
#     @param h      - height
#     @param title  - bold title at the top of the box
#     @param body   - text below the title
#     @param result - True for a result box
def box(x, y, w, h, title, body, result):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                fc=RFILL if result else FILL, ec=REDGE if result else EDGE, lw=1))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="center", fontsize=10.5,
            fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=9,
            color=INK, linespacing=1.3)

# Function: arrow
# Purpose:  Draw an arrow from one point to another.
#
# Parameters:
#     @param p - start point (x, y)
#     @param q - end point (x, y), where the arrow head is
def arrow(p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.1, color=GREY,
                                 shrinkA=0, shrinkB=0))

# Draw each stage: a background band, the stage label and its boxes
centers = []
for i, (label, items, result) in enumerate(rows):
    top = TOP - i * ROW_H
    band_y = top - ROW_H + 0.12
    ax.add_patch(FancyBboxPatch((0.12, band_y), W - 0.24, ROW_H - 0.24,
                                boxstyle="round,pad=0,rounding_size=0.12", fc=BAND, ec="#DCE4EF", lw=0.8))
    ax.text(LABEL_X, band_y + (ROW_H - 0.24) / 2, label, ha="left", va="center", fontsize=11,
            fontweight="bold", color=NAVY, linespacing=1.25)
    n, gap = len(items), 0.38
    bw = (X1 - X0 - gap * (n - 1)) / n
    y = band_y + (ROW_H - 0.24 - BOX_H) / 2
    row_boxes = []
    for j, (t, b) in enumerate(items):
        x = X0 + j * (bw + gap)
        box(x, y, bw, BOX_H, t, b, result)
        row_boxes.append((x, y, bw))
        if j and not (i >= 3):   # left-to-right flow inside the pipeline rows
            px, py, pw = row_boxes[j - 1]
            arrow((px + pw + 0.03, y + BOX_H / 2), (x - 0.03, y + BOX_H / 2))
    centers.append(row_boxes)

# Arrows between stages


# Function: bottom
# Purpose:  Find the middle of a box's bottom edge, just below it.
#
# Parameters:
#     @param b - the box as (x, y, width)
#
# @return the point (x, y)
def bottom(b): x, y, w = b; return (x + w / 2, y - 0.02)


# Function: topc
# Purpose:  Find the middle of a box's top edge, just above it.
#
# Parameters:
#     @param b - the box as (x, y, width)
#
# @return the point (x, y)
def topc(b):   x, y, w = b; return (x + w / 2, y + BOX_H + 0.02)


# Row 1 last box -> row 2 first box: go down from the last box, then left along the band gap, then down
r1, r2 = centers[0], centers[1]
x_from, y_from = bottom(r1[-1]); x_to, y_to = topc(r2[0])
ymid = (y_from + y_to) / 2
ax.plot([x_from, x_from, x_to], [y_from, ymid, ymid], color=GREY, lw=1.1)
arrow((x_to, ymid), (x_to, y_to))
# Row 2 last box -> row 3 first box
r3 = centers[2]
x_from, y_from = bottom(r2[-1]); x_to, y_to = topc(r3[0])
ymid = (y_from + y_to) / 2
ax.plot([x_from, x_from, x_to], [y_from, ymid, ymid], color=GREY, lw=1.1)
arrow((x_to, ymid), (x_to, y_to))
# Labels box -> each RQ box
r4 = centers[3]
x_from, y_from = bottom(r3[-1])
ymid = (y_from + topc(r4[0])[1]) / 2
ax.plot([x_from, x_from], [y_from, ymid], color=GREY, lw=1.1)
xs = [topc(b)[0] for b in r4]
ax.plot([min(xs), max(xs)], [ymid, ymid], color=GREY, lw=1.1)
for b in r4:
    arrow((topc(b)[0], ymid), topc(b))
# Each RQ box -> its result box
for a, b in zip(r4, centers[4]):
    arrow(bottom(a), topc(b))

# Save the figure
fig.savefig("analysis_codage/study_overview.png", dpi=300, facecolor="white")
fig.savefig("analysis_codage/study_overview.pdf", facecolor="white")
print("ok")
