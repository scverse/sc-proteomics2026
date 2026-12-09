"""Architecture sketches (editable SVG, no icons): one per model version plus the project map.

Visual language shared by every figure (Okabe-Ito colours):
  grey   = data / input        blue  = layer that was already there
  orange = new in this version green = output / prediction      pink = pseudo-time head
"""
from html import escape
from pathlib import Path

OUT = Path("figures")
FONT = 'font-family="Arial, Helvetica, sans-serif"'
STYLE = {
    "data": ("#EEEEEE", "#7A7A7A", "#222222"),
    "layer": ("#DCEBF7", "#0072B2", "#0B3954"),
    "new": ("#FDEBC8", "#D58A00", "#5A3A00"),
    "out": ("#D3F0E6", "#009E73", "#00452F"),
    "time": ("#F6DDEB", "#CC79A7", "#5B2242"),
    "note": ("#FFFFFF", "#BBBBBB", "#444444"),
    "branch": ("#FFFFFF", "#7A7A7A", "#222222"),
}


class Svg:
    def __init__(self, w, h, title):
        self.w, self.h, self.parts = w, h, []
        self.title = title

    def box(self, id_, label, x, y, w, h, kind="layer", lines=(), size=11, sub=9.5, dashed=False, bold=True):
        fill, stroke, ink = STYLE[kind]
        dash = ' stroke-dasharray="5 3"' if dashed else ""
        n = 1 + len(lines)
        line_h = size * 1.25
        top = y + h / 2 - (n - 1) * line_h / 2 + size * 0.35
        text = [f'<text x="{x + w / 2:.1f}" y="{top:.1f}" text-anchor="middle" font-size="{size}" '
                f'font-weight="{"bold" if bold else "normal"}" fill="{ink}" {FONT}>{escape(label)}</text>']
        for i, ln in enumerate(lines, 1):
            text.append(f'<text x="{x + w / 2:.1f}" y="{top + i * line_h:.1f}" text-anchor="middle" '
                        f'font-size="{sub}" fill="{ink}" {FONT}>{escape(ln)}</text>')
        self.parts.append(
            f'<g id="{id_}" data-label="{escape(label)}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.4"{dash}/>' + "".join(text) + "</g>")
        return (x, y, w, h)

    def arrow(self, id_, x1, y1, x2, y2, color="#555555", dashed=False, label=None, curve=0):
        dash = ' stroke-dasharray="5 3"' if dashed else ""
        if curve:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2 + curve
            d = f"M{x1},{y1} Q{mx},{my} {x2},{y2}"
        else:
            d = f"M{x1},{y1} L{x2},{y2}"
        lab = ""
        if label:
            lab = (f'<text x="{(x1 + x2) / 2:.1f}" y="{(y1 + y2) / 2 - 4 + curve / 2:.1f}" text-anchor="middle" '
                   f'font-size="9" fill="#555555" {FONT}>{escape(label)}</text>')
        self.parts.append(f'<g id="{id_}" data-label="{escape(label or id_)}"><path d="{d}" fill="none" '
                          f'stroke="{color}" stroke-width="1.6"{dash} marker-end="url(#arrow)"/>{lab}</g>')

    def text(self, id_, s, x, y, size=11, anchor="start", weight="normal", color="#222222", italic=False):
        style = ' font-style="italic"' if italic else ""
        self.parts.append(f'<text id="{id_}" data-label="{escape(s)}" x="{x}" y="{y}" text-anchor="{anchor}" '
                          f'font-size="{size}" font-weight="{weight}" fill="{color}"{style} {FONT}>{escape(s)}</text>')

    def raw(self, s):
        self.parts.append(s)

    def save(self, name, width_mm=175):
        h_mm = width_mm * self.h / self.w
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{width_mm}mm" '
               f'height="{h_mm:.1f}mm"><title>{escape(self.title)}</title><defs><marker id="arrow" viewBox="0 0 10 10" '
               'refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
               '<path d="M0,0 L10,5 L0,10 z" fill="#555555"/></marker></defs>'
               f'<rect id="background" data-label="Background" width="{self.w}" height="{self.h}" fill="#FFFFFF"/>' + "".join(self.parts) + "</svg>")
        (OUT / f"{name}.svg").write_text(svg)


def chain(s, boxes, y_mid, prefix):
    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2]
        x2 = boxes[i + 1][0]
        s.arrow(f"{prefix}-a{i + 1}", x1 + 2, y_mid, x2 - 2, y_mid)


def header(s, version, name, params, change):
    s.text("title", f"{version} · {name}", 12, 22, size=15, weight="bold")
    s.text("params", params, s.w - 12, 22, size=10.5, anchor="end", color="#555555")
    s.box("change", "What changed", 12, s.h - 46, s.w - 24, 36, kind="new", lines=(change,), size=10, sub=10)


def legend(s, x, y, kinds):
    names = {"data": "input", "layer": "kept from before", "new": "new in this version", "out": "output",
             "time": "pseudo-time head"}
    g = [f'<g id="legend" data-label="Legend">']
    for k in kinds:
        fill, stroke, _ = STYLE[k]
        g.append(f'<rect x="{x}" y="{y - 8}" width="11" height="9" rx="2" fill="{fill}" stroke="{stroke}"/>'
                 f'<text x="{x + 15}" y="{y}" font-size="9" fill="#444444" {FONT}>{names[k]}</text>')
        x += 25 + 5.2 * len(names[k])
    g.append("</g>")
    s.raw("".join(g))


# ----------------------------------------------------------------------------- V1
s = Svg(760, 250, "V1 dense MLP")
header(s, "V1", "Dense MLP: dataset-specific reference", "≈1.0 M parameters",
       "Reference point: one fixed input column per scSIS protein, so it measures what this dataset allows but cannot read another panel.")
y, h = 62, 96
b = [s.box("input", "One cell", 12, y, 128, h, "data", ("3,767 protein values", "ComBat-corrected,", "imputed, scaled")),
     s.box("ln", "LayerNorm", 162, y + 18, 84, 60, "new"),
     s.box("fc1", "Linear 256", 268, y + 8, 104, 80, "new", ("GELU", "Dropout 0.35")),
     s.box("fc2", "Linear 128", 394, y + 8, 104, 80, "new", ("GELU", "Dropout 0.25")),
     s.box("fc3", "Linear 3", 520, y + 18, 84, 60, "new"),
     s.box("out", "G1 / S / G2", 626, y + 18, 122, 60, "out", ("softmax",))]
chain(s, b, y + h / 2, "v1")
s.text("train", "Training: class-weighted cross-entropy, label smoothing 0.05, AdamW 1e-3; 15 % of inputs masked + noise.",
       12, 182, size=9.5, color="#555555", italic=True)
legend(s, 430, 44, ["data", "new", "out"])
s.save("arch_v1")

# ----------------------------------------------------------------------------- V2
s = Svg(760, 270, "V2 protein-set encoder")
header(s, "V2", "Protein-set encoder", "91 k parameters",
       "A cell becomes a set of (protein ID, value) tokens with learned protein embeddings, pooled by a masked mean; cell size (FSC-W) is added.")
y = 60
b = [s.box("input", "One cell", 12, y, 120, 104, "data", ("top 512 proteins", "by |value|;", "vocabulary 1,024", "+ [UNK]")),
     s.box("emb", "Protein embedding", 152, y + 12, 118, 80, "new", ("64-d vector e", "per protein ID")),
     s.box("mod", "[ e , e·value ]", 290, y + 12, 104, 80, "new", ("identity +", "abundance")),
     s.box("pool", "Masked mean", 414, y + 12, 96, 80, "new", ("over the", "protein set")),
     s.box("mlp", "MLP", 552, y + 12, 86, 80, "layer", ("128 → 64", "GELU, drop 0.35")),
     s.box("out", "G1 / S / G2", 658, y + 22, 90, 60, "out")]
chain(s, b, y + 52, "v2")
s.box("fsc", "+ cell size", 520, y + 112, 74, 34, "new", ("FSC-W",), size=9.5, sub=9)
s.arrow("fsc-arrow", 557, y + 112, 557, y + 94)
s.text("note", "The notebook was named 'set transformer', but the final model pools without attention.",
       12, 222 - 12, size=9.5, color="#555555", italic=True)
legend(s, 400, 44, ["data", "layer", "new", "out"])
s.save("arch_v2")

# ----------------------------------------------------------------------------- V3
s = Svg(760, 280, "V3 polarity pooling")
header(s, "V3", "Polarity pooling", "116 k parameters",
       "The single mean is replaced by five pools that keep up- and down-regulated proteins apart (mean and max of the positive and negative parts).")
y = 58
b = [s.box("input", "One cell", 12, y + 20, 110, 90, "data", ("top 512 proteins", "(as V2)")),
     s.box("emb", "Protein embedding", 140, y + 32, 110, 66, "layer", ("64-d e",))]
s.box("split", "Split value", 268, y + 32, 82, 66, "new", ("v⁺ = max(v,0)", "v⁻ = max(−v,0)"))
pools = [("p1", "mean e"), ("p2", "mean e·v⁺"), ("p3", "mean e·v⁻"), ("p4", "max e·v⁺"), ("p5", "max e·v⁻")]
for i, (pid, lab) in enumerate(pools):
    s.box(pid, lab, 382, y - 2 + i * 28, 96, 24, "new", size=9.5)
    s.arrow(f"{pid}-in", 352, y + 65, 380, y + 10 + i * 28)
    s.arrow(f"{pid}-out", 480, y + 10 + i * 28, 518, y + 65)
s.box("concat", "concat", 520, y + 45, 52, 40, "new", ("5 × 64",), size=9.5, sub=8.5)
s.box("mlp", "MLP", 590, y + 32, 74, 66, "layer", ("128 → 64",))
s.box("out", "G1/S/G2", 680, y + 40, 70, 50, "out")
s.arrow("a1", 124, y + 65, 138, y + 65)
s.arrow("a2", 252, y + 65, 266, y + 65)
s.arrow("a3", 574, y + 65, 588, y + 65)
s.arrow("a4", 666, y + 65, 678, y + 65)
s.box("fsc", "+ FSC-W", 592, y + 112, 70, 28, "layer", size=9.5)
s.arrow("fsc-arrow", 627, y + 112, 627, y + 100)
legend(s, 400, 44, ["data", "layer", "new", "out"])
s.save("arch_v3")

# ----------------------------------------------------------------------------- V4
s = Svg(760, 290, "V4 S-aware hierarchy")
header(s, "V4", "S-aware hierarchy", "99 k parameters",
       "Two decisions instead of one: first 'is it S?', then 'G1 or G2?'. Back to mean pooling, now with a per-protein count channel.")
y = 62
b = [s.box("input", "One cell", 12, y + 20, 108, 84, "data", ("top 512 proteins", "+ count per token")),
     s.box("emb", "Protein embedding", 138, y + 30, 108, 64, "layer", ("64-d e",)),
     s.box("mod", "[ e, e·value, e·count ]", 262, y + 30, 132, 64, "new", ("mean-pooled",)),
     s.box("enc", "Shared encoder", 412, y + 30, 100, 64, "layer", ("MLP 128 → 64", "+ FSC-W"))]
chain(s, b, y + 62, "v4")
s.box("headA", "Head A: G vs S", 540, y - 4, 120, 50, "new", ("all cells",))
s.box("headB", "Head B: G1 vs G2", 540, y + 78, 120, 50, "new", ("trained on G cells only",))
s.arrow("toA", 514, y + 55, 538, y + 22)
s.arrow("toB", 514, y + 70, 538, y + 102)
s.box("rule", "S if p(S) > 0.5", 676, y + 30, 74, 64, "new", ("else G1 or", "G2 from B"), size=9.5, sub=9)
s.arrow("A-rule", 662, y + 22, 690, y + 28)
s.arrow("B-rule", 662, y + 102, 690, y + 96)
s.text("sel", "Model selection on 0.5 × S recall + 0.5 × macro-F1 (S was the hardest class in V1–V3).",
       12, 210, size=9.5, color="#555555", italic=True)
legend(s, 400, 44, ["data", "layer", "new"])
s.save("arch_v4")

# ----------------------------------------------------------------------------- V5
s = Svg(760, 290, "V5 multitask")
header(s, "V5", "Multitask: state + pseudo-time", "101 k parameters",
       "A third head regresses the continuous FUCCI score (0–1) from the same representation; loss = state loss + 2 × MSE.")
y = 62
b = [s.box("input", "One cell", 12, y + 20, 108, 84, "data", ("top 512 proteins", "+ counts")),
     s.box("emb", "Protein embedding", 138, y + 30, 108, 64, "layer", ("64-d e",)),
     s.box("mod", "[ e, e·value, e·count ]", 262, y + 30, 132, 64, "layer", ("mean-pooled",)),
     s.box("enc", "Shared encoder", 412, y + 30, 100, 64, "layer", ("MLP 128 → 64", "+ FSC-W"))]
chain(s, b, y + 62, "v5")
s.box("headA", "Head A: G vs S", 548, y - 10, 112, 40, "layer")
s.box("headB", "Head B: G1 vs G2", 548, y + 42, 112, 40, "layer")
s.box("timeh", "Time head", 548, y + 94, 112, 48, "time", ("LN → 32 → 1, sigmoid",), sub=8.5)
s.arrow("toA", 514, y + 52, 546, y + 10)
s.arrow("toB", 514, y + 62, 546, y + 62)
s.arrow("toT", 514, y + 72, 546, y + 114)
s.box("state", "G1 / S / G2", 676, y + 10, 74, 52, "out")
s.box("time", "FUCCI score", 676, y + 94, 74, 48, "time", ("0 … 1",), sub=9)
s.arrow("A-out", 662, y + 10, 674, y + 28)
s.arrow("B-out", 662, y + 62, 674, y + 46)
s.arrow("T-out", 662, y + 118, 674, y + 118)
s.text("sel", "Same V4 encoder and decision rule; selection adds 2 × validation MSE to the objective.",
       12, 222 - 12, size=9.5, color="#555555", italic=True)
s.raw(f'<g id="new-mark" data-label="New in V5"><rect x="542" y="{y + 88}" width="214" height="60" rx="8" fill="none" '
      f'stroke="#D58A00" stroke-width="2" stroke-dasharray="6 3"/><text x="752" y="{y + 160}" text-anchor="end" '
      f'font-size="9.5" fill="#D58A00" font-weight="bold" {FONT}>new in V5</text></g>')
legend(s, 400, 44, ["data", "layer", "time", "out"])
s.save("arch_v5")

# ----------------------------------------------------------------------------- project map
s = Svg(900, 360, "Project map")
s.text("title", "Project map: from data to the five numbered versions and the side experiments", 12, 22, size=14, weight="bold")
s.box("scsis", "scSIS", 12, 48, 150, 70, "data", ("365 FUCCI-sorted cells", "2 instruments"))
s.box("brunner", "Brunner 2022", 12, 258, 150, 70, "data", ("231 HeLa cells,", "drug-synchronised"))
s.box("prep", "data.ipynb", 190, 48, 130, 70, "layer", ("filter, ComBat,", "impute, scale"))
s.arrow("scsis-prep", 164, 83, 188, 83)
s.text("lane1", "Numbered lineage: V1 dataset-specific reference, V2–V5 panel-independent", 350, 44, size=10.5, weight="bold", color="#0072B2")
xs = [350, 460, 570, 680, 790]
names = [("V1", "Dense reference"), ("V2", "Protein set"), ("V3", "Polarity pool"), ("V4", "S-aware heads"), ("V5", "+ pseudo-time")]
for i, (x, (v, n)) in enumerate(zip(xs, names)):
    s.box(f"m{v}", v, x, 54, 96, 58, "layer", (n,), size=13, sub=9.5)
    if i:
        s.arrow(f"lin{i}", xs[i - 1] + 98, 83, x - 2, 83)
s.arrow("prep-v1", 322, 83, 348, 83)
s.text("lane2", "Side experiments on scSIS", 350, 150, size=10.5, weight="bold", color="#555555")
s.box("v6", "V6 · kNN", 560, 160, 108, 50, "branch", ("on frozen", "V4 encoder"), size=10, sub=8.5, dashed=True)
s.box("pt", "Pseudo-time", 680, 160, 100, 50, "branch", ("regressor on", "V4 encoder"), size=10, sub=8.5, dashed=True)
s.box("v51", "V5.1 · sweep", 792, 160, 96, 50, "branch", ("10 configs", "of V5"), size=10, sub=8.5, dashed=True)
s.arrow("v4-v6", 700, 114, 640, 158, dashed=True)
s.arrow("v4-pt", 728, 114, 728, 158, dashed=True)
s.arrow("pt-v5", 772, 158, 812, 116, dashed=True, label=None)
s.arrow("v5-v51", 846, 114, 846, 158, dashed=True)
s.text("lane3", "Cross-dataset experiments (Brunner)", 350, 256, size=10.5, weight="bold", color="#555555")
bw, gap, x0 = 100, 9, 350
for i, (bid, name, lines) in enumerate([
        ("qc", "QC + batch audit", ("datasets 100 %", "separable")),
        ("bv1", "V1 on Brunner", ("Brunner only",)),
        ("transfer", "V5 transfer", ("train scSIS →", "test Brunner")),
        ("inverted", "Inverted V5", ("train Brunner →", "test scSIS")),
        ("comb", "Combined V1", ("both datasets,", "1,453 proteins"))]):
    s.box(bid, name, x0 + i * (bw + gap), 266, bw, 54, "branch", lines, size=10, sub=8.5, dashed=True)
s.box("prep2", "brunner.ipynb", 190, 266, 130, 54, "layer", ("log10,", "per-cell median centring"), size=11, sub=9)
s.arrow("brunner-prep2", 164, 293, 188, 293)
s.arrow("prep2-x", 322, 293, 348, 293)
s.arrow("prep-x", 255, 120, 255, 262, dashed=True, label=None)
s.text("prep-x-label", "scSIS also used here", 262, 200, size=9, color="#555555", italic=True)
s.text("legend-note", "Solid arrows: the numbered architecture lineage. Dashed: experiments branching off it.",
       12, 350, size=9.5, color="#555555", italic=True)
s.save("project_map", width_mm=180)
print("wrote", sorted(p.name for p in OUT.glob("*.svg")))
