# Minimal dependency-free SVG plotting (matplotlib is not installed in this environment). Vector output, so every
# figure is resolution-independent ("high resolution" at any zoom). Every data mark carries a <title> tooltip.

import math
from html import escape

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# sequential blue ramp (light -> dark) used for token position
BLUES = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
FONT = "font-family='Inter, Helvetica, Arial, sans-serif'"


def lerp_color(c1: str, c2: str, t: float) -> str:
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def ramp(t: float, colors=BLUES) -> str:
    t = min(max(t, 0.0), 1.0) * (len(colors) - 1)
    i = min(int(t), len(colors) - 2)
    return lerp_color(colors[i], colors[i + 1], t - i)


def diverging(t: float) -> str:
    """t in [-1, 1]: orange <- light gray -> blue."""
    return lerp_color("#efefef", "#257de0", t) if t >= 0 else lerp_color("#efefef", "#f47230", -t)


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1.0
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    start = math.ceil(lo / step) * step
    return [round(start + i * step, 12) for i in range(int((hi - start) / step + 1e-9) + 1)]


def fmt(v: float) -> str:
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1e4 or a < 1e-3:
        return f"{v:.0e}"
    if a >= 100:
        return f"{v:.0f}"
    return f"{v:.3g}"


class Doc:
    def __init__(self, w: int, h: int):
        self.w, self.h, self.parts = w, h, []

    def add(self, s: str):
        self.parts.append(s)

    def text(self, x, y, s, size=12, color=INK, anchor="start", weight="normal", rotate=None, title=None):
        rot = f" transform='rotate({rotate} {x:.1f} {y:.1f})'" if rotate is not None else ""
        t = f"<title>{escape(title)}</title>" if title else ""
        self.add(f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' fill='{color}' text-anchor='{anchor}' "
                 f"font-weight='{weight}' {FONT}{rot}>{t}{escape(s)}</text>")

    def save(self, path: str):
        with open(path, "w") as f:
            f.write(f"<svg xmlns='http://www.w3.org/2000/svg' width='{self.w}' height='{self.h}' "
                    f"viewBox='0 0 {self.w} {self.h}'><rect width='100%' height='100%' fill='{SURF}'/>")
            f.write("\n".join(self.parts))
            f.write("</svg>")


class Axes:
    """Data -> pixel mapping for one panel with recessive grid and axes."""

    def __init__(self, doc: Doc, x0, y0, w, h, xlim, ylim, logy=False, equal=False):
        self.d, self.x0, self.y0, self.w, self.h, self.logy = doc, x0, y0, w, h, logy
        (xa, xb), (ya, yb) = xlim, ylim
        if logy:
            ya, yb = math.log10(ya), math.log10(yb)
        if equal:   # same data units per pixel on both axes (PCA scatter: distances are meaningful)
            sx, sy = (xb - xa) / w, (yb - ya) / h
            s = max(sx, sy)
            cx, cy = (xa + xb) / 2, (ya + yb) / 2
            xa, xb, ya, yb = cx - s * w / 2, cx + s * w / 2, cy - s * h / 2, cy + s * h / 2
        self.xa, self.xb, self.ya, self.yb = xa, xb, ya, yb

    def px(self, x):
        return self.x0 + (x - self.xa) / (self.xb - self.xa) * self.w

    def py(self, y):
        if self.logy:
            y = math.log10(max(y, 1e-300))
        return self.y0 + self.h - (y - self.ya) / (self.yb - self.ya) * self.h

    def frame(self, xlabel="", ylabel="", title="", xticks=None, yticks=None, tick_size=10, xticklabels=None):
        d = self
        xt = xticks if xticks is not None else nice_ticks(self.xa, self.xb)
        if self.logy:
            yt = yticks or [10 ** e for e in range(math.ceil(self.ya), math.floor(self.yb) + 1)]
        else:
            yt = yticks if yticks is not None else nice_ticks(self.ya, self.yb)
        for i, x in enumerate(xt):
            if self.xa - 1e-9 <= x <= self.xb + 1e-9:
                X = d.px(x)
                self.d.add(f"<line x1='{X:.1f}' y1='{self.y0}' x2='{X:.1f}' y2='{self.y0 + self.h}' stroke='{GRID}' stroke-width='1'/>")
                lab = xticklabels[i] if xticklabels else fmt(x)
                self.d.text(X, self.y0 + self.h + 13, lab, tick_size, INK2, "middle")
        for y in yt:
            Y = d.py(y)
            if self.y0 - 1e-6 <= Y <= self.y0 + self.h + 1e-6:
                self.d.add(f"<line x1='{self.x0}' y1='{Y:.1f}' x2='{self.x0 + self.w}' y2='{Y:.1f}' stroke='{GRID}' stroke-width='1'/>")
                self.d.text(self.x0 - 4, Y + 3.5, fmt(y), tick_size, INK2, "end")
        self.d.add(f"<rect x='{self.x0}' y='{self.y0}' width='{self.w}' height='{self.h}' fill='none' stroke='#bdbdbd' stroke-width='1'/>")
        if xlabel:
            self.d.text(self.x0 + self.w / 2, self.y0 + self.h + 28, xlabel, tick_size + 1, INK2, "middle")
        if ylabel:
            self.d.text(self.x0 - 38, self.y0 + self.h / 2, ylabel, tick_size + 1, INK2, "middle", rotate=-90)
        if title:
            self.d.text(self.x0, self.y0 - 8, title, tick_size + 2, INK, weight="600")

    def line(self, xs, ys, color, width=2, dash=None, markers=True, labels=None, name=""):
        pts = [(self.px(x), self.py(y)) for x, y in zip(xs, ys) if y is not None and not (isinstance(y, float) and math.isnan(y))]
        da = f" stroke-dasharray='{dash}'" if dash else ""
        self.d.add("<polyline fill='none' stroke='{}' stroke-width='{}'{} stroke-linejoin='round' points='{}'/>".format(
            color, width, da, " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)))
        if markers:
            for i, ((X, Y), x, y) in enumerate(zip(pts, xs, ys)):
                lab = labels[i] if labels else fmt(x)
                self.d.add(f"<circle cx='{X:.1f}' cy='{Y:.1f}' r='3' fill='{color}' stroke='{SURF}' stroke-width='1'>"
                           f"<title>{escape(name)} | {escape(str(lab))}: {y:.4g}</title></circle>")


def legend(doc: Doc, x, y, items, size=11):
    """items: [(label, color, dash)]"""
    for i, (lab, col, dash) in enumerate(items):
        Y = y + i * 16
        da = f" stroke-dasharray='{dash}'" if dash else ""
        doc.add(f"<line x1='{x}' y1='{Y}' x2='{x + 22}' y2='{Y}' stroke='{col}' stroke-width='2'{da}/>")
        doc.text(x + 28, Y + 4, lab, size, INK2)


def pca_panel(doc: Doc, x0, y0, w, h, coords, tokens, positions, ev, title, label_size=9, point_r=4,
              show_ticks=True, label_every=1, n_pos_total=None):
    """Scatter of PCA coordinates; color = token position (sequential), label = 'pos:token'."""
    xs, ys = [c[0] for c in coords], [c[1] for c in coords]
    pad_x = (max(xs) - min(xs)) * 0.08 + 1e-9
    pad_y = (max(ys) - min(ys)) * 0.08 + 1e-9
    ax = Axes(doc, x0, y0, w, h, (min(xs) - pad_x, max(xs) + pad_x), (min(ys) - pad_y, max(ys) + pad_y))
    ax.frame(f"PC1 ({100 * ev[0]:.1f}% var)", f"PC2 ({100 * ev[1]:.1f}% var)", title,
             tick_size=9 if show_ticks else 8)
    n = n_pos_total or (max(positions) + 1)
    order = sorted(range(len(coords)), key=lambda i: positions[i])
    for i in order:
        X, Y = ax.px(xs[i]), ax.py(ys[i])
        col = ramp(positions[i] / max(n - 1, 1))
        doc.add(f"<circle cx='{X:.1f}' cy='{Y:.1f}' r='{point_r}' fill='{col}' stroke='{SURF}' stroke-width='1.5'>"
                f"<title>pos {positions[i]} {tokens[i]!r}: PC1={xs[i]:.4g}, PC2={ys[i]:.4g}</title></circle>")
        if label_every and positions[i] % label_every == 0:
            doc.text(X + point_r + 1.5, Y - point_r + 1, f"{positions[i]}:{tokens[i].strip() or repr(tokens[i])}",
                     label_size, INK2)
    return ax


def heatmap(doc: Doc, x0, y0, cw, ch, M, rows, cols, title, vmin, vmax, cmap=ramp, fmt_cell=None, col_every=1,
            label_size=9):
    doc.text(x0, y0 - 8, title, 13, INK, weight="600")
    for i, r in enumerate(rows):
        doc.text(x0 - 4, y0 + i * ch + ch / 2 + 3, r, label_size, INK2, "end")
        for j, c in enumerate(cols):
            v = M[i][j]
            t = 0.0 if v is None or (isinstance(v, float) and math.isnan(v)) else (v - vmin) / (vmax - vmin)
            col = cmap(t) if cmap is ramp else cmap(2 * t - 1)
            doc.add(f"<rect x='{x0 + j * cw:.1f}' y='{y0 + i * ch:.1f}' width='{cw:.1f}' height='{ch:.1f}' fill='{col}'>"
                    f"<title>{escape(r)} x {escape(c)}: {v:.4g}</title></rect>")
            if fmt_cell:
                doc.text(x0 + j * cw + cw / 2, y0 + i * ch + ch / 2 + 3, fmt_cell(v), 7, INK, "middle")
    for j, c in enumerate(cols):
        if j % col_every == 0:
            doc.text(x0 + j * cw + cw / 2, y0 + len(rows) * ch + 10, c, label_size, INK2, "end", rotate=-60)
