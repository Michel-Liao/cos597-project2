"""Draw the report's figures from the offline archive to figures/, as SVG and PDF."""

from html import escape
import re
import subprocess
import sys
import check

out = check.here / "figures"
out.mkdir(exist_ok=True)
ink = "#363840"
grey = "#5E5F66"
grid = "#E4E5E8"
spine = "#BBBCC2"
# RuleForge fill, edge and print pattern.
palette = {
    "S": ("#CFD0D5", "#A5A7AF", ""),
    "F": ("#7BA7D7", "#5B87B7", ""),
    "P": ("#F0A07E", "#D0805E", "/"),
    "D": ("#B7A4DE", "#957FBE", ""),
    "R": ("#82C8C1", "#5FA39C", "/"),
    "N": ("#EBC56E", "#C9A254", "."),
    "J": ("#9AC8A0", "#7AA880", "back"),
    "B": ("#D68BA2", "#B66B82", "x"),
}
blue, rust = palette["F"][1], palette["P"][1]
parts = []


def txt(x, y, s, size=18, c=ink, anchor="middle", bold=False):
    """Add a line of text."""
    parts.append(
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Arial, Liberation Sans, sans-serif" '
        f'font-size="{size}" font-weight="{700 if bold else 400}" fill="{c}">{escape(str(s))}</text>'
    )


def line(x, y, X, Y, c=grey, w=1.6):
    """Add a straight line from (x, y) to (X, Y)."""
    parts.append(f'<path d="M{x} {y} L{X} {Y}" stroke="{c}" stroke-width="{w}" fill="none"/>')


def box(x, y, w, h, c):
    """Add a filled rectangle."""
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')


def save(name, h):
    """Write the collected parts as a chart 800 units wide and h high, then start a new one."""
    p = out / (name + ".svg")
    p.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="5.5in" height="{5.5*h/800}in" viewBox="0 0 800 {h}">'
        f'<rect width="800" height="{h}" fill="white"/>\n'
        + "\n".join(parts)
        + "\n</svg>\n"
    )
    subprocess.run(["rsvg-convert", "-d", "72", "-p", "72", "-f", "pdf", "-o", p.with_suffix(".pdf"), p], check=True)
    # Strip Cairo's creation timestamp without changing PDF byte offsets.
    pdf = p.with_suffix(".pdf")
    pdf.write_bytes(re.sub(rb"/CreationDate \([^)]*\)", lambda m: b" " * len(m[0]), pdf.read_bytes()))
    parts.clear()


amenders = {"D": "Original", "R": "Workspace", "N": "+Notebook", "J": "+Draft testing", "B": "Both agents"}


def ruleset(label):
    """The report's name for a file label."""
    if label == "Start":
        return "Initial"
    if label in amenders:
        return amenders[label]
    return ("Ours " if label[0] == "F" else "Prime ") + label[1]


def marker(x, y, arm, r=6):
    """Add an amender's marker: a square for Prime Agent, else a circle."""
    fill, edge, _ = palette[arm]
    style = f'fill="{fill}" stroke="{edge}" stroke-width="1.6"'
    if arm == "P":
        parts.append(f'<rect x="{x-r}" y="{y-r}" width="{2*r}" height="{2*r}" {style}/>')
    else:
        parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" {style}/>')


def interval(y, arm, x, low, high):
    """Add a marker with its confidence interval."""
    line(low, y, high, y, "black", 1.4)
    for t in (low, high):
        line(t, y-5, t, y+5, "black", 1.4)
    marker(x, y, arm)


def headings(columns):
    """Add the bold column headings of a chart with a table."""
    for x, label in columns:
        txt(x, 17, label, 16, bold=True)


res = check.tests()
headings([(51, "Ruleset"), (266, "Test gain (95% CI)"), (448, "Gain"),
          (552, "Fall in ambiguity"), (708, "−0.25 Δ Inconsistency")])
for i in range(3):
    x = 112 + 110*i
    line(x, 25, x, 202, grid if i else spine, 1.4)
    txt(x, 218, f"+{i*.05:.2f}" if i else "0", 16, grey)
for y in [24, 111, 199]:
    line(0, y, 800, y, grid)
for i, tag in enumerate(check.names[1:]):
    y = 40 + 28*i + 4*(i >= 3)
    txt(12, y+6, ruleset(tag), 17, ink, "start", True)
    # The increase in agreement equals the fall in ambiguity.
    g, low, high, a, b = res[tag]
    interval(y, tag[0], 112+2200*g, 112+2200*low, 112+2200*high)
    for x, v in [(448, g), (552, a), (708, b)]:
        txt(x, y+6, format(v, "+.3f").replace("-", "−"), 18, bold=x == 448)
save("gains", 222)


def dx(v):
    """Horizontal position of a development reward."""
    return 129 + (v - 0.49) * 4630


for t in [0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62]:
    line(dx(t), 0, dx(t), 132, grid, 1)
    txt(dx(t), 151, f"{t:.2f}", 17, grey)
for k, d in check.read("dev_cases").items():
    if k.startswith("Start"):
        x = dx(check.matrix(d, d)[0].mean())
        parts.append(f'<path d="M{x} 0v132" stroke="{grey}" stroke-width="2" stroke-dasharray="5 4"/>')
for j, (arm, c) in enumerate([("Our harness", blue), ("Prime Agent", rust)]):
    y = 33 + 66 * j
    txt(2, y + 6, arm, 17, ink, "start", True)
    rows = [x for x in check.read("development") if x["arm"] == "FP"[j]]
    finals = [x["reward"] for x in rows if "final" in x["which"]]
    used = []
    for x in sorted(rows, key=lambda x: -x["selected"]):
        final = "final" in x["which"]
        if not final and not x["selected"]:
            continue
        u = dx(x["reward"])
        r = 10 if x["selected"] else 5.5
        v = next(
            y + o
            for o in [0, -21, 21, -25, 25]
            if all((u - a) ** 2 + (y + o - b) ** 2 >= (r + bsize) ** 2 for a, b, bsize in used)
        )
        used.append((u, v, r))
        if final:
            marker(u, v, "FP"[j], 4.5)
        if x["selected"]:
            parts.append(f'<circle cx="{u}" cy="{v}" r="9" fill="none" stroke="{c}" stroke-width="2"/>')
    u = dx(sum(finals) / 10)
    line(u, y + 23, u, y + 30, c, 4)
    line(u, y - 30, u, y - 23, c, 4)
line(0, 66, 800, 66, grid, 1)
line(129, 132, 795, 132, spine, 1.3)
save("development", 156)



def ty(v):
    """Vertical position of a training reward."""
    return 153 - 1050 * (v - 0.48)


line(55, 12, 55, 151, spine, 1.4)
line(55, 151, 640, 151, spine, 1.4)
for v in [0.50, 0.54, 0.58]:
    line(51, ty(v), 640, ty(v), grid, 1.4)
    txt(24, ty(v) + 5, f"{v:.2f}", 16, grey)
for i in range(6):
    line(70+i*110, 151, 70+i*110, 155, spine, 1.4)
    txt(70 + i * 110, 171, str(i), 16, grey)
txt(710, 171, "Episode", 18, grey)
line(345, 12, 345, 151, grey)
txt(356, 18, "Exchange", 17, grey, "start")
for arm, series, label in zip("FP", check.training(), ["Our harness", "Prime Agent"]):
    points = [(70+110*i, ty(v)) for i, v in enumerate(series)]
    coords = " ".join(f"{x},{y}" for x, y in points)
    dash = 'stroke-dasharray="9 5"' if arm == "P" else ""
    parts.append(f'<polyline points="{coords}" fill="none" stroke="{palette[arm][1]}" stroke-width="2.6" {dash}/>')
    for i, (x, y) in enumerate(points):
        marker(x, y, arm, 3 if i == 1 else 5.5)
    txt(650, points[-1][1]+5, label, 17, ink, "start", True)
save("training", 178)

abl = check.ablations()
headings([(65, "Amender"), (166, "Rank"), (332, "Test gain (95% CI)"),
          (506, "Gain"), (586, "Mean p"), (672, "Yes / no"), (761, "Any yes")])
for j in range(5):
    x = 212 + 63*j
    line(x, 26, x, 420, grid if j else spine, 1.4)
    txt(x, 436, f"+{j*.04:.2f}" if j else "0", 16, grey)
for k, (arm, label) in enumerate(amenders.items()):
    y = 26 + k*78
    line(0, y, 800, y, grid)
    txt(5, y+45, label, 17, ink, "start", True)
    for rank in range(1, 4):
        v = y + 14 + (rank-1)*25
        gain, share, (yes, no, any_yes) = abl[arm + str(rank)]
        interval(v, arm, *(212 + 1575*gain))
        txt(166, v+6, rank, 17, grey)
        txt(506, v+6, f"{gain[0]:+.3f}", 17, bold=True)
        txt(586, v+6, f"{share:.3f}", 17)
        txt(672, v+6, f"{yes} / {no}", 17)
        txt(761, v+6, any_yes, 17)
line(0, 416, 800, 416, grid)
save("ablations", 440)


def bar(x, y, width, height, arm):
    """Add a bar in an amender's color and print pattern."""
    fill, edge, hatch = palette[arm]
    parts.append(f'<g transform="translate({x} {y})">')
    box(0, 0, width, height, fill)
    if hatch == ".":
        for i, row in enumerate(range(4, int(height)-1, 5)):
            for col in range(4+4*(i%2), int(width)-1, 8):
                parts.append(f'<circle cx="{col}" cy="{row}" r="1.4" fill="{edge}"/>')
    elif hatch:
        # Clip each diagonal to the bar, keeping hatches vector-only in the PDF.
        for v in range(0, int(height+width), 12 if hatch == "x" else 9):
            a, b = max(0, v-height), min(v, width)
            if hatch in ("/", "x"):
                line(a, v-a, b, v-b, edge, 1.2)
            if hatch in ("back", "x"):
                line(width-a, v-a, width-b, v-b, edge, 1.2)
    parts.append(f'<rect width="{width}" height="{height}" fill="none" stroke="{edge}" stroke-width="1.3"/></g>')


def bar_chart(name, qwen=False):
    """Shared scale for the first three metrics. Qwen4 bars average three runs."""
    data = check.bar_data(qwen)
    # 1 - mean(agreement) is mean(1 - agreement) before rounding.
    # For each bootstrap distribution the lower and upper quantiles swap.
    for mean, limits, _ in data.values():
        mean[1] = 1 - mean[1]
        limits[1] = 1 - limits[1, ::-1]
    base, top = 212, 34
    for j, title in enumerate(["Reward ↑", "Ambiguity ↓", "Inconsistency ↓", "Intent drift ↓"]):
        x, span = [30, 222, 414, 618][j], 180
        step = span / len(data)
        upper = 4 if j == 3 else 1

        def y(v):
            return base - v * (base - top) / upper

        txt(x + span/2, 19, title, 18, "#191A1C", bold=True)
        for tick in range(5):
            v = upper * tick / 4
            line(x-4, y(v), x+span, y(v), grid, 1.2)
            line(x-4, y(v), x, y(v), spine, 1.2)
            if j in (0, 3):
                txt(x-7, y(v)+5, f"{v:g}".lstrip("0") or "0", 14, grey, "end")
        line(x, top, x, base, spine, 1.3)
        line(x, base, x+span, base, spine, 1.3)
        if j == 3:
            parts.append(f'<path d="M{x} {y(2)}h{span}" stroke="{ink}" stroke-width="1.4" stroke-dasharray="6 4"/>')
        for k, (label, (mean, _, _)) in enumerate(data.items()):
            u = x + (k+.5)*step
            width = step * .76
            if mean[j]:
                bar(u-width/2, y(mean[j]), width, base-y(mean[j]), label[0])
            line(u, base, u, base+4, spine, 1.2)
            parts.append(f'<g transform="translate({u+3} {base+11}) rotate(-49)">')
            txt(0, 0, ruleset(label), 14, grey, "end")
            parts.append("</g>")
        ref = y(data["Start"][0][j])
        if ref < base:
            line(x, ref, x+span, ref, "white", 2.6)
        line(x, ref, x+span, ref, ink, 1.1)
        for k, (_, (mean, limits, _)) in enumerate(data.items()):
            u = x + (k+.5)*step
            above = y(mean[j])
            if j < 3:
                lo, hi = map(y, limits[j])
                line(u, hi, u, lo, "black", 1.4)
                for yy in (lo, hi):
                    line(u-4, yy, u+4, yy, "black", 1.4)
                above = hi
                if 0 < hi - ref < 16:
                    above = ref
            value = f"{mean[j]:.1f}" if j == 3 else f"{mean[j]:.{3 if qwen else 2}f}".lstrip("0")
            scale = .96 if qwen and j < 3 else 1
            parts.append(f'<g transform="translate({u} {above-(3 if j == 3 else 4)}) scale({scale} 1)">')
            box(-14 if qwen else -11, -11, 28 if qwen else 22, 13, "white")
            txt(0, 0, value, 14, bold=True)
            parts.append("</g>")
    save(name, 291 if qwen else 264)


bar_chart("main-bars")
bar_chart("qwen-bars", True)

# Figure 1 and the appendix's split of the reward gap have their own scripts.
for script in ("loop.py", "draw_why.py"):
    subprocess.run([sys.executable, check.here / script], check=True)
