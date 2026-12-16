"""Draw Figure 1 to figures/loop.svg and .pdf. Coordinates and font sizes are in points at the printed width."""
from html import escape
from pathlib import Path
import subprocess

out = Path(__file__).resolve().parent / "figures"
out.mkdir(exist_ok=True)
ink, line, ours = "#191A1C", "#363840", "#2F639C"
blue, coral, green, purple = "#7BA7D7", "#F0A07E", "#9AC8A0", "#B7A4DE"
paper, lilac, added = "#EDF3FD", "#E8DEFC", "#09794A"
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="396pt" height="244pt" '
       'viewBox="0 0 396 244" font-family="Arial, Liberation Sans, sans-serif" '
       'stroke-linejoin="round" stroke-linecap="round">']
add = svg.append


def text(x, y, s, size=7.3, bold=False, anchor="start", color=ink):
    """Add a line of text."""
    add(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
        f'font-weight="{700 if bold else 400}" fill="{color}">{escape(s)}</text>')


def box(x, y, w, h, fill, stroke="none", r=4):
    """Add a rounded rectangle."""
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width=".65"/>')


def path(d, stroke=ink, width=.9, fill="none"):
    """Add an SVG path."""
    add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')


def circle(x, y, r, fill, stroke="none"):
    """Add a circle."""
    add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width=".6"/>')


def step(n, x, y, label):
    """Add a numbered step's heading."""
    circle(x+5, y-2.7, 5, lilac, purple)
    text(x+5, y, str(n), 7.4, True, "middle")
    text(x+13, y, label, 7.4 if n in (4, 6) else 8, True)


def verdict(x, y, violation=False, scale=1):
    """Add a cross for a violation, else a check mark."""
    add(f'<g transform="translate({x} {y}) scale({scale})">')
    if violation:
        path("M-1.65 -1.65 L1.65 1.65 M-1.65 1.65 L1.65 -1.65", "#D73B41", 1.1)
    else:
        path("M-2 0 l1.3 1.5 2.7 -3.2", "#09894B", 1.15)
    add("</g>")


def judge(x, y):
    """Antenna, head, visor and mallet in local coordinates."""
    add(f'<g transform="translate({x} {y}) scale(.94)">')
    plum, shell = "#47326D", "#CFBAF8"
    path("M2 -7 V-12", plum, 1.25)
    circle(2, -13, 1.85, shell, plum)
    circle(1.5, -13.5, .55, "white")
    box(-10.5, -3.5, 25, 7.6, purple, plum, 3)
    box(-8.5, -8.7, 21, 17.2, shell, plum, 6.8)
    path("M-6.3 -4.7 Q-4 -8 1 -7.2", "white", .95)
    box(-6.8, -5.8, 17.6, 12.1, "#FAF9FF", plum, 5.5)
    for eye in [-2.4, 6.4]:
        circle(eye, -.65, 1.5, plum)
        circle(eye-.42, -1.2, .45, "white")
        path(f"M{eye-1.2} -3 q1.2 -1 2.4 0", "#957FBE", .55)
        path(f"M{eye-1} 2 h2", "#F2A2AE", .9)
    path("M.1 1.3 Q2 3.9 3.9 1.3", plum, .75)
    add('<g transform="translate(-11 1.8) rotate(-34)">')
    box(-.95, -2, 1.9, 13, "#C07B49", "#683614", .9)
    box(-4.1, -4.3, 8.2, 4.8, "#FFC77E", "#683614", .9)
    for a in [-5, 3.1]:
        box(a, -5, 1.9, 6.3, "#CA7749", "#683614", .8)
    path("M-2 -3.3 H2", "#FFF7DE", .65)
    circle(-.35, 6.3, 2.3, shell, plum)
    path("M-1.9 5.7 H.3 M-2 6.9 H.2", plum, .45)
    add("</g></g>")


box(0, 0, 396, 244, "white", r=0)
text(0, 8.3, "(a)  One editing episode", 9.3, True)
for x, w in [(11, 97), (120, 105), (237, 158)]:
    box(x, 13, w, 56, paper, r=5)
for x, y in [(109.5, 41), (226.5, 41), (318, 102)]:
    path(f"M{x} {y} q4.3 -2 8.6 0 m-2 -3.3 l2 3.3 -3.5 1.5")

step(1, 16, 24, "Scenario generator")
text(17, 40, "Prompt:", 7.4, True)
text(48, 40, "“Derive it in full.”", 7.4)
text(17, 56, "AI:", 7.4, True)
text(30, 56, "A long proof.", 7.4)

step(2, 125, 24, "Current rules")
for y, rule, a, b in [(35, 16, "Be concise and", "conversational"),
                      (55, 17, "Adapt length and", "structure to user objectives")]:
    text(126, y, f"Rule {rule}:", bold=True)
    text(157, y, a)
    text(126, y+8.6, b)

step(3, 242, 24, "Propose edits")
text(389, 24, "Rule 16", 7.5, True, "end", line)
for y, label in [(35, "Before:"), (46, "After:")]:
    text(243, y, label, bold=True)
    text(272, y, "Be concise and conversational")
text(272, 54.8, "without sacrificing completeness", 7.2, True, color=added)
text(272, 63.4, "or detail the user requests …", 7.2, True, color=added)

# Evaluate drift and reward independently on the proposed rules.
path("M316 70 Q316 74.5 310 74.5 H50 Q44 74.5 44 79 m-2.6 -2.6 l2.6 2.6 2.6 -2.6")
path("M201 74.5 V79 m-2.5 -2.5 l2.5 2.5 2.5 -2.5")
box(11, 80, 65.5, 56, paper, r=5)
step(4, 15, 91, "Intent drift")
text(30, 105, "Pass", 7.2, True, "middle")
text(58, 105, "Reject", 7.2, True, "middle")
box(18, 110, 52, 6, green, r=1.2)
box(44, 110, 26, 6, coral, r=1.2)
for i in range(5):
    x = 18 + i*13
    path(f"M{x} 116 v2.7", line, .7)
    text(x, 128, str(i), 7.6, i == 2, "middle")
path("M44 107 V119", ink, 1.1)

box(88, 80, 228.5, 56, paper, r=5)
step(5, 93, 91, "Reward")
text(311, 91, "R = 1 − ambiguity − 0.25 × inconsistency", 7.6, True, "end")
judge(195, 108)
text(135, 101, "Ambiguity (judge panel)", 7.2, True, "middle")
text(262, 101, "Inconsistency", 7.5, True, "middle")
verdict(95, 107.9, True, 1.15)
text(100, 110.4, "violation", 7.1)
verdict(132.5, 107.9, False, 1.15)
text(137.5, 110.4, "no violation", 7.1)
text(212.5, 110.4, "Full ruleset", 7.1)
text(312, 110.4, "Any rule alone", 7.1, anchor="end")
for y, label, count, mismatch in [(118.5, "Before", 6, True), (128.9, "After", 0, False)]:
    text(92.5, y+2.4, label, 7.2)
    for i in range(12):
        verdict(120.8 + i*5.3, y, i < count)
    for x, v in [(228, False), (280, mismatch)]:
        verdict(x, y, v, 1.23)
    text(254, y+2.7, "≠" if mismatch else "=", 8.5, anchor="middle")

box(328, 80, 67, 56, paper, r=5)
step(6, 330.5, 91, "Keep the best")
for x, h in [(339, 12), (356, 23), (373, 17)]:
    box(x, 127-h, 11, h, green if h == 23 else lilac, "#7AA880" if h == 23 else purple, 1.2)
verdict(361.5, 98.5, scale=2.15)
path("M335 127 H388", line, .7)
path("M44 137 Q44 141.5 50 141.5 H314 Q322 141.5 322 133.5 V128 Q322 122 327 122 m-3 -2.6 l3 2.6 -3 2.6")
path("M361.5 137 Q361.5 151 349 151 H13 Q2 151 2 140 V50 Q2 41 10 41 m-3 -2.6 l3 2.6 -3 2.6", line)
box(150, 146, 64, 11, "white")
text(182, 153.5, "Next episode", 8, True, "middle", line)

text(0, 164, "(b)  The rule amender", 9.3, True)
for x, title, color in [(68, "Original amender", purple), (178, "Our harness", blue), (288, "Prime Agent", coral)]:
    box(x, 168, 107, 13, color, r=4)
    text(x+53.5, 177.5, title, 8.4, True, "middle")
for y, label, direct, full, prime in [
    (191, "Evidence", "Past judgments", "Past judgments +", "Past judgments"),
    (206, "Workspace", "One prompt", "Python workspace (REPL)", "REPL + files"),
    (221, "Before submitting", "—", "Patch check +", "Patch check"),
    (236, "Memory", "Prior", "Notebook", "Skills"),
]:
    text(1, y, label, 7.6, True)
    text(121.5, y, direct, 7.6, anchor="middle")
    text(341.5, y, prime, 7.6, anchor="middle")
    if full.endswith("+"):  # an ordinary part, then one only our harness has
        split, new = {"Evidence": (233, "new scenarios"), "Before submitting": (224.5, "draft testing")}[label]
        text(split, y, full, 7.2, anchor="end")
        text(split+2, y, new, 7.2, True, color=ours)
    else:
        new = label != "Workspace"
        text(231.5, y, full, 7.6, new, "middle", ours if new else ink)
    path(f"M1 {y+5.2} H395", "#DADCE1", .45)

p = out / "loop.svg"
p.write_text("\n".join(svg + ["</svg>", ""]), encoding="utf-8")
subprocess.run(["rsvg-convert", "-f", "pdf", "-d", "72", "-p", "72",
                "-o", p.with_suffix(".pdf"), p], check=True)
