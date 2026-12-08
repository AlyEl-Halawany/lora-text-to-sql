"""Tiny dependency free SVG chart writer.

Plots are written as SVG so the repo needs no plotting library. Every chart is
built from the same few primitives: axes, bars and a polyline.
"""
from html import escape

W, H = 640, 400
PAD_L, PAD_R, PAD_T, PAD_B = 60, 24, 74, 60


def _axes(title, xlabel, ylabel, ymax):
    parts = [
        f'<text x="{W/2}" y="24" text-anchor="middle" font-family="sans-serif" font-size="15">{escape(title)}</text>',
        f'<line x1="{PAD_L}" y1="{H-PAD_B}" x2="{W-PAD_R}" y2="{H-PAD_B}" stroke="#333" stroke-width="1"/>',
        f'<line x1="{PAD_L}" y1="{PAD_T}" x2="{PAD_L}" y2="{H-PAD_B}" stroke="#333" stroke-width="1"/>',
        f'<text x="{W/2}" y="{H-18}" text-anchor="middle" font-family="sans-serif" font-size="12">{escape(xlabel)}</text>',
        f'<text x="16" y="{H/2}" text-anchor="middle" font-family="sans-serif" font-size="12" transform="rotate(-90 16 {H/2})">{escape(ylabel)}</text>',
    ]
    for i in range(5):
        y = H - PAD_B - i * (H - PAD_T - PAD_B) / 4
        val = ymax * i / 4
        parts.append(f'<line x1="{PAD_L}" y1="{y:.1f}" x2="{W-PAD_R}" y2="{y:.1f}" stroke="#e5e5e5" stroke-width="1"/>')
        parts.append(f'<text x="{PAD_L-8}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11" fill="#555">{val:.2f}</text>')
    return parts


def bar_chart(path, title, labels, series, ylabel="score", ymax=1.0):
    """series is a list of (name, values, color) drawn side by side per label."""
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
             '<rect width="100%" height="100%" fill="white"/>']
    parts += _axes(title, "", ylabel, ymax)
    plot_w = W - PAD_L - PAD_R
    plot_h = H - PAD_T - PAD_B
    n = len(labels)
    group_w = plot_w / max(n, 1)
    bar_w = group_w / (len(series) + 1)
    for gi, label in enumerate(labels):
        for si, (name, values, color) in enumerate(series):
            v = values[gi]
            h = plot_h * min(v, ymax) / ymax
            x = PAD_L + gi * group_w + bar_w * (si + 0.5)
            y = H - PAD_B - h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w*0.9:.1f}" height="{h:.1f}" fill="{color}"/>')
            parts.append(f'<text x="{x+bar_w*0.45:.1f}" y="{y-5:.1f}" text-anchor="middle" font-family="sans-serif" font-size="10">{v:.2f}</text>')
        parts.append(f'<text x="{PAD_L + gi*group_w + group_w/2:.1f}" y="{H-PAD_B+18}" text-anchor="middle" font-family="sans-serif" font-size="11">{escape(str(label))}</text>')
    lx = PAD_L + 8
    for name, values, color in series:
        parts.append(f'<rect x="{lx}" y="{PAD_T-40}" width="12" height="12" fill="{color}"/>')
        parts.append(f'<text x="{lx+16}" y="{PAD_T-29}" font-family="sans-serif" font-size="12">{escape(name)}</text>')
        lx += 28 + 7 * len(name)
    parts.append("</svg>")
    open(path, "w").write("\n".join(parts))


def line_chart(path, title, xs, ys, xlabel="step", ylabel="loss"):
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
             '<rect width="100%" height="100%" fill="white"/>']
    ymax = max(ys) * 1.05 if ys else 1.0
    parts += _axes(title, xlabel, ylabel, ymax)
    plot_w = W - PAD_L - PAD_R
    plot_h = H - PAD_T - PAD_B
    xmax = max(xs) if xs else 1
    pts = " ".join(f"{PAD_L + x/xmax*plot_w:.1f},{H-PAD_B - y/ymax*plot_h:.1f}" for x, y in zip(xs, ys))
    parts.append(f'<polyline points="{pts}" fill="none" stroke="#1f77b4" stroke-width="2"/>')
    for frac in (0.0, 0.5, 1.0):
        xv = xmax * frac
        px = PAD_L + frac * plot_w
        parts.append(f'<text x="{px:.1f}" y="{H-PAD_B+18}" text-anchor="middle" font-family="sans-serif" font-size="11">{xv:.0f}</text>')
    parts.append("</svg>")
    open(path, "w").write("\n".join(parts))
