"""Draw the reward gap by initial judgments (why.py computes it) to figures/why.svg and .pdf."""

import re
import subprocess

import check
import why

out = check.here / "figures/why.svg"
out.parent.mkdir(exist_ok=True)
parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="5.5in" height="1.155in" viewBox="0 0 800 168">',
         '<rect width="800" height="168" fill="white"/>']


def label(x, y, text, bold=False, anchor="middle"):
    """Add a line of text."""
    parts.append(f'<text x="{x}" y="{y}" fill="#363840" text-anchor="{anchor}" '
                 f'font-family="Arial, Liberation Sans, sans-serif" font-size="17" '
                 f'font-weight="{700 if bold else 400}">{text}</text>')


def line(x, y, end, bottom, color="#363840"):
    """Add a straight line from (x, y) to (end, bottom)."""
    parts.append(f'<path d="M{x} {y} L{end} {bottom}" stroke="{color}" stroke-width="1.6"/>')


rows = why.split_rewards()
for left, group in [(132, "inconsistent"), (469, "consistent")]:
    label(left + 155, 17, "Initially " + group, True)
    zero = left + 86
    for tick in [-.05, 0, .05, .10]:
        x = zero + 1160*tick
        line(x, 25, x, 139, "#999BA3" if not tick else "#E4E5E8")
        label(x, 158, f"{tick:+.2f}".replace("-", "−") if tick else "0")
    for i, (name, groups) in enumerate(rows.items()):
        y = 39 + 28*i
        if group == "inconsistent":
            label(1, y+6, name, anchor="start")
        entry = groups[group]
        value = entry["gap"]
        x = zero + 1160*value
        lo, hi = [zero + 1160*v for v in entry["interval"]]
        line(lo, y, hi, y)
        for edge in (lo, hi):
            line(edge, y-5, edge, y+5)
        if value > 0:
            parts.append(f'<circle cx="{x}" cy="{y}" r="6" fill="#7BA7D7" stroke="#5B87B7"/>')
        else:
            parts.append(f'<rect x="{x-5.5}" y="{y-5.5}" width="11" height="11" fill="#F0A07E" stroke="#D0805E"/>')
        label(left+320, y+6, f"{value:+.3f}".replace("-", "−"), anchor="end")
out.write_text("\n".join(parts) + "\n</svg>\n")
pdf = out.with_suffix(".pdf")
subprocess.run(["rsvg-convert", "-d", "72", "-p", "72", "-f", "pdf", "-o", pdf, out], check=True)
pdf.write_bytes(re.sub(rb"/CreationDate \([^)]*\)", lambda m: b" " * len(m[0]), pdf.read_bytes()))
