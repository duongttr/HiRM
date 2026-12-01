"""Three design options for the 2-slide HiRM talk, drawn as draw.io pages (13.33 x 7.5 in, 100 px/in) so they can be
previewed here; the chosen design is then built as .pptx. Font sizes are given in pt and converted (1 pt = 100/72 px)."""
import base64
import io
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image

S = Path(sys.argv[1])
W, H = 1333, 750
PT = 100 / 72


def img_uri(path, width):
    im = Image.open(path).convert("RGB")
    im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "PNG", optimize=True)
    return "data:image/png," + base64.b64encode(b.getvalue()).decode(), im.width / im.height


IMG = {k: img_uri(p, w) for k, p, w in [("fig2a", S / "fig2a_full.png", 1800), ("fig4g", S / "fig4g_full.png", 1200),
                                         ("fig1b", S / "fig1b.png", 2000)]}

TEXT = dict(
    t1="What current RNA-modification predictors are missing",
    lim=[("Narrow scope",
          "One model per modification, usually in one species. Only 88 of 432 species–modification combinations "
          "have mapped sites, and 52 of these 88 pairs have fewer than 1,000 sites: too few to train a model alone."),
         ("Homology leakage",
          "Splits without cross-species homology control leave homologs of test sites in training, so reported "
          "AUROCs of 0.98–0.99 are inflated."),
         ("No transfer to new species",
          "A model needs labels from the species it predicts, so species without experimental maps cannot be scored.")],
    cap1a="Only 20% of species–modification pairs are mapped (88 of 432)",
    cap1b="Accuracy falls with distance to the nearest training site (AUPRC, 14 pairs)",
    t2="HiRM: one shared, hierarchical model",
    sol=[("Share across species",
          "One encoder (multi-scale CNN + Bi-S4D) for all 88 pairs; head w = w_global + w_mod + w_species + w_pair, "
          "so small pairs borrow from components shared across species."),
         ("Homology-aware benchmark",
          "Sites within 8 mismatches (central 41 nt) form one group kept in one partition; remaining homologs are "
          "removed from training."),
         ("Zero-shot for unseen species",
          "Global + modification components score a species that was never in training.")],
    stats=[("0.735 / 0.755", "macro test AUPRC, HiRM-S / HiRM-ST (11 other methods: 0.190–0.642)"),
           ("+0.181", "AUPRC from sharing vs one model per pair, largest for pairs < 1,000 sites"),
           ("0.523 vs 0.513", "unseen species (zero-shot) vs a model trained on that pair's own labels (n.s.)"),
           ("0.80–0.88", "zero-shot AUROC on A-to-I editing in two fungi never seen in training")],
    src1="Figures: HiRM manuscript, Fig. 2a and Fig. 4g",
    src2="Figure: HiRM manuscript, Fig. 1b",
)

THEMES = {
    "A_teal_academic": dict(bg="FFFFFF", title="0D6B63", text="1A1A1A", muted="5F6B6A", card="EAF4F2", num="0D6B63",
                            numtext="FFFFFF", stat="0D6B63", figbg="FFFFFF", split=None),
    "B_midnight": dict(bg="14213D", title="FFFFFF", text="E8ECF4", muted="A9B4C8", card="1F3157", num="F2A541",
                       numtext="14213D", stat="F2A541", figbg="FFFFFF", split=None),
    "C_split": dict(bg="FFFFFF", title="FFFFFF", text="1A1A1A", muted="5F6B6A", card="F2F4F4", num="B4532A",
                    numtext="FFFFFF", stat="B4532A", figbg="FFFFFF", split="0D6B63"),
}


class Page:
    def __init__(self, bg):
        self.cells, self.n = [], 2
        self.rect(0, 0, W, H, bg, locked=True)

    def add(self, style, x, y, w, h, value=""):
        self.cells.append(f'<mxCell id="c{self.n}" value="{escape(value, {chr(34): "&quot;"})}" style="{style}" vertex="1" '
                          f'parent="1"><mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>')
        self.n += 1

    def rect(self, x, y, w, h, fill, round_=False, locked=False):
        self.add(f"rounded={1 if round_ else 0};arcSize=6;fillColor=#{fill};strokeColor=none;"
                 + ("locked=1;" if locked else ""), x, y, w, h)

    def text(self, x, y, w, h, s, pt, color, bold=False, align="left", valign="top", italic=False):
        fs = (1 if bold else 0) + (2 if italic else 0)
        self.add(f"text;html=0;whiteSpace=wrap;spacing=0;align={align};verticalAlign={valign};fontFamily=Arial;"
                 f"fontSize={pt * PT:.1f};fontColor=#{color};fontStyle={fs};", x, y, w, h, s)

    def circle(self, x, y, d, fill, label, color, pt):
        self.add(f"ellipse;fillColor=#{fill};strokeColor=none;fontFamily=Arial;fontStyle=1;fontSize={pt * PT:.1f};"
                 f"fontColor=#{color};align=center;verticalAlign=middle;html=0;", x, y, d, d, label)

    def image(self, x, y, w, key, framed_fill=None):
        uri, ar = IMG[key]
        h = w / ar
        if framed_fill:
            self.rect(x - 8, y - 8, w + 16, h + 16, framed_fill, round_=True)
        self.add(f"shape=image;image={uri};imageAspect=0;aspect=fixed;", x, y, w, h)
        return h

    def xml(self, name):
        return (f'<diagram name="{name}"><mxGraphModel dx="0" dy="0" grid="0" page="1" pageWidth="{W}" pageHeight="{H}" '
                f'background="none" math="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>{"".join(self.cells)}'
                '</root></mxGraphModel></diagram>')


def rows(p, x, y, w, items, th, gap, hpt=17, bpt=14, dnum=40, rowh=None):
    """numbered rows: circle + bold heading + body"""
    for i, (hd, body) in enumerate(items):
        yy = y + i * (rowh + gap)
        p.rect(x, yy, w, rowh, th["card"], round_=True)
        p.circle(x + 16, yy + 16, dnum, th["num"], str(i + 1), th["numtext"], 18)
        p.text(x + 16 + dnum + 16, yy + 14, w - dnum - 50, 30, hd, hpt, th["title"] if th["split"] is None and th is not None and th["bg"] != "FFFFFF" else th["text"], bold=True)
        p.text(x + 16 + dnum + 16, yy + 44, w - dnum - 50, rowh - 50, body, bpt, th["text"] if th["bg"] == "FFFFFF" or th["split"] else th["text"])


def slide1(th):
    p = Page(th["bg"])
    if th["split"]:
        p.rect(0, 0, 470, H, th["split"])
        p.text(45, 45, 390, 150, TEXT["t1"], 26, "FFFFFF", bold=True)
        for i, (hd, body) in enumerate(TEXT["lim"]):
            yy = 232 + i * 172
            p.circle(45, yy, 38, "FFFFFF", str(i + 1), th["split"], 17)
            p.text(98, yy + 2, 340, 28, hd, 16, "FFFFFF", bold=True)
            p.text(98, yy + 32, 350, 135, body, 12, "E6F2EF")
        x0 = 520
        h = p.image(x0, 45, 720, "fig2a")
        p.text(x0, 45 + h + 8, 720, 22, TEXT["cap1a"], 11, th["muted"], italic=True)
        h2 = p.image(x0, 45 + h + 45, 330, "fig4g")
        p.text(x0 + 350, 45 + h + 55, 370, 80, TEXT["cap1b"], 11, th["muted"], italic=True)
        p.text(x0 + 410, H - 45, 370, 20, TEXT["src1"], 10, th["muted"])
        return p
    p.text(50, 30, W - 100, 50, TEXT["t1"], 28, th["title"], bold=True)
    rows(p, 50, 110, 560, TEXT["lim"], th, 20, rowh=165)
    framed = th["figbg"] if th["bg"] != "FFFFFF" else None
    h = p.image(650, 113, 633, "fig2a", framed)
    p.text(650, 113 + h + 12, 633, 22, TEXT["cap1a"], 11, th["muted"], italic=True)
    y2 = 113 + h + 50
    h2 = p.image(650, y2, 300, "fig4g", framed)
    p.text(1000, y2 + 10, 283, 80, TEXT["cap1b"], 11, th["muted"], italic=True)
    p.text(1000, H - 40, 283, 20, TEXT["src1"], 10, th["muted"])
    return p


def stats(p, x, y, w, th, cols=4, numpt=26, bpt=11.5, boxh=130, fill=None):
    cw = (w - (cols - 1) * 16) / cols
    for i, (num, lab) in enumerate(TEXT["stats"]):
        r, c = divmod(i, cols)
        xx, yy = x + c * (cw + 16), y + r * (boxh + 14)
        p.rect(xx, yy, cw, boxh, fill or th["card"], round_=True)
        p.text(xx + 14, yy + 12, cw - 28, 44, num, numpt, th["stat"], bold=True)
        p.text(xx + 14, yy + 58, cw - 28, boxh - 62, lab, bpt, th["text"])


def slide2(th):
    p = Page(th["bg"])
    if th["split"]:
        p.rect(0, 0, 470, H, th["split"])
        p.text(45, 45, 390, 150, TEXT["t2"], 26, "FFFFFF", bold=True)
        for i, (hd, body) in enumerate(TEXT["sol"]):
            yy = 232 + i * 172
            p.circle(45, yy, 38, "FFFFFF", str(i + 1), th["split"], 17)
            p.text(98, yy + 2, 340, 28, hd, 16, "FFFFFF", bold=True)
            p.text(98, yy + 32, 350, 135, body, 12, "E6F2EF")
        h = p.image(505, 45, 790, "fig1b")
        stats(p, 505, 45 + h + 25, 790, th, cols=2, numpt=24, boxh=118)
        p.text(505, H - 30, 790, 18, TEXT["src2"], 10, th["muted"])
        return p
    p.text(50, 30, W - 100, 50, TEXT["t2"], 28, th["title"], bold=True)
    framed = th["figbg"] if th["bg"] != "FFFFFF" else None
    h = p.image(58, 112, 790, "fig1b", framed)
    for i, (hd, body) in enumerate(TEXT["sol"]):
        yy = 105 + i * 118
        p.circle(880, yy + 4, 34, th["num"], str(i + 1), th["numtext"], 16)
        p.text(926, yy, 360, 26, hd, 15, th["title"] if th["bg"] != "FFFFFF" else th["title"], bold=True)
        p.text(926, yy + 27, 360, 88, body, 12, th["text"])
    stats(p, 50, 112 + h + 40, W - 100, th, cols=4, boxh=150)
    p.text(50, H - 30, 600, 18, TEXT["src2"], 10, th["muted"])
    return p


for name, th in THEMES.items():
    for k, fn in (("slide1", slide1), ("slide2", slide2)):
        page = fn(th)
        (S / f"{name}_{k}.drawio").write_text(f'<mxfile host="Electron">{page.xml(k)}</mxfile>')
print("ok")
