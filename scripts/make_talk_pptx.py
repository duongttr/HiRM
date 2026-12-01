"""The 2-slide HiRM talk (design option A, teal academic), built with python-pptx.

Geometry is the approved draw.io preview's (scripts/slides_previews_drawio.py): 100 px per inch on a 13.333 x 7.5 in
slide. All text is editable PowerPoint text in Arial; the three figures are images cut from the manuscript figures.

usage: ~/opt/slides-venv/bin/python scripts/make_talk_pptx.py manuscript/slides/HiRM_2slides.pptx
"""
import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parent.parent
PX = 9144                                   # EMU per px at 100 px/in
W, H = 1333, 750
TEAL, INK, MUTED, CARD, WHITE = "0D6B63", "1A1A1A", "5F6B6A", "EAF4F2", "FFFFFF"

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
    notes1=("Three gaps. (1) Existing predictors are built one modification and usually one species at a time; only "
            "88 of 432 species-modification combinations have any mapped sites, and most of those pairs are small. "
            "(2) Their test sets are not controlled for homology across species, so near-copies of test sites sit in "
            "training; the right panel shows that every method, ours included, loses accuracy as test sites get "
            "further from the training data. (3) None of them can score a species that has no experimental map."),
    notes2=("HiRM answers each gap. One encoder is shared by all 88 pairs, and the output head is a sum of global, "
            "modification, species and pair components, so small pairs borrow from what is learned across species. "
            "We evaluate on a homology-aware split and remove remaining homologs from training. For a species never "
            "seen, the global and modification components alone give a zero-shot predictor. Numbers: macro AUPRC "
            "0.735/0.755 vs 0.190-0.642 for 11 methods; sharing adds 0.181; zero-shot on held-out species is not "
            "significantly different from a model trained on that species' own labels; and on independent A-to-I "
            "editing data from two fungi never seen in training, zero-shot AUROC is 0.80-0.88."),
)


def rgb(h):
    return RGBColor.from_string(h)


def pic_stream(path_or_img, width, blank_corner=None):
    im = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    im = im.convert("RGB")
    if blank_corner:
        ImageDraw.Draw(im).rectangle((0, 0) + blank_corner, fill="white")
    im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "PNG", optimize=True)
    b.seek(0)
    return b, im.width / im.height


class SlideBuilder:
    def __init__(self, prs):
        self.s = prs.slides.add_slide(prs.slide_layouts[6])     # blank

    def text(self, x, y, w, h, s, pt, color, bold=False, italic=False, name="Text", align=PP_ALIGN.LEFT):
        tb = self.s.shapes.add_textbox(Emu(x * PX), Emu(y * PX), Emu(w * PX), Emu(h * PX))
        tb.name = name
        tf = tb.text_frame
        tf.word_wrap = True
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.TOP
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = s
        f = r.font
        f.name, f.size, f.bold, f.italic = "Arial", Pt(pt), bold, italic
        f.color.rgb = rgb(color)
        return tb

    def shape(self, kind, x, y, w, h, fill, label="", pt=18, color=WHITE, name="Shape"):
        sh = self.s.shapes.add_shape(kind, Emu(x * PX), Emu(y * PX), Emu(w * PX), Emu(h * PX))
        sh.name = name
        if kind == MSO_SHAPE.ROUNDED_RECTANGLE:
            sh.adjustments[0] = 0.06
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
        sh.line.fill.background()
        sh.shadow.inherit = False
        st = sh._element.find("{http://schemas.openxmlformats.org/presentationml/2006/main}style")
        if st is not None:                    # the default style reference draws a drop shadow; the design has none
            sh._element.remove(st)
        tf = sh.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        if label:
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = label
            r.font.name, r.font.size, r.font.bold = "Arial", Pt(pt), True
            r.font.color.rgb = rgb(color)
        return sh

    def image(self, x, y, w, stream_ar, descr, name):
        stream, ar = stream_ar
        pic = self.s.shapes.add_picture(stream, Emu(x * PX), Emu(y * PX), width=Emu(round(w * PX)))
        pic.name = name
        pic._element.nvPicPr.cNvPr.set("descr", descr)
        return w / ar

    def notes(self, s):
        self.s.notes_slide.notes_text_frame.text = s


def build(out):
    D = ROOT / "figs/out/drawio"
    fig2a = pic_stream(D / "panels/fig2_data/a.png", 1600)
    fig4g = pic_stream(D / "panels/fig4_generalisation/g.png", 900)
    fig1b = pic_stream(Image.open(D / "plain/fig1_overview.png").crop((0, 2190, 4320, 4060)), 2000,
                       blank_corner=(200, 170))         # the panel letter "b" is not wanted on a slide

    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(W * PX), Emu(H * PX)
    prs.core_properties.author = ""
    prs.core_properties.title = "HiRM"

    s1 = SlideBuilder(prs)
    s1.text(50, 30, W - 100, 50, TEXT["t1"], 28, TEAL, bold=True, name="Title")
    for i, (hd, body) in enumerate(TEXT["lim"]):
        yy = 110 + i * (165 + 20)
        s1.shape(MSO_SHAPE.ROUNDED_RECTANGLE, 50, yy, 560, 165, CARD, name=f"Card {i + 1}")
        s1.shape(MSO_SHAPE.OVAL, 66, yy + 16, 40, 40, TEAL, str(i + 1), 18, WHITE, name=f"Number {i + 1}")
        s1.text(122, yy + 14, 476, 30, hd, 17, INK, bold=True, name=f"Heading {i + 1}")
        s1.text(122, yy + 44, 476, 115, body, 14, INK, name=f"Body {i + 1}")
    h = s1.image(650, 113, 633, fig2a, "Coverage of the species-modification matrix (manuscript Fig. 2a)", "Fig 2a")
    s1.text(650, 113 + h + 12, 633, 22, TEXT["cap1a"], 11, MUTED, italic=True, name="Caption Fig 2a")
    y2 = 113 + h + 50
    s1.image(650, y2, 300, fig4g, "Macro test AUPRC by homology distance (manuscript Fig. 4g)", "Fig 4g")
    s1.text(1000, y2 + 10, 283, 80, TEXT["cap1b"], 11, MUTED, italic=True, name="Caption Fig 4g")
    s1.text(1000, H - 40, 283, 20, TEXT["src1"], 10, MUTED, name="Source")
    s1.notes(TEXT["notes1"])

    s2 = SlideBuilder(prs)
    s2.text(50, 30, W - 100, 50, TEXT["t2"], 28, TEAL, bold=True, name="Title")
    h = s2.image(58, 112, 790, fig1b, "HiRM architecture (manuscript Fig. 1b)", "Fig 1b")
    for i, (hd, body) in enumerate(TEXT["sol"]):
        yy = 105 + i * 118
        s2.shape(MSO_SHAPE.OVAL, 880, yy + 4, 34, 34, TEAL, str(i + 1), 16, WHITE, name=f"Number {i + 1}")
        s2.text(926, yy, 360, 26, hd, 15, TEAL, bold=True, name=f"Heading {i + 1}")
        s2.text(926, yy + 27, 360, 88, body, 12, INK, name=f"Body {i + 1}")
    cw = (W - 100 - 3 * 16) / 4
    for i, (num, lab) in enumerate(TEXT["stats"]):
        xx, yy = 50 + i * (cw + 16), 112 + h + 40
        s2.shape(MSO_SHAPE.ROUNDED_RECTANGLE, xx, yy, cw, 150, CARD, name=f"Stat card {i + 1}")
        s2.text(xx + 14, yy + 12, cw - 28, 44, num, 26, TEAL, bold=True, name=f"Stat {i + 1}")
        s2.text(xx + 14, yy + 58, cw - 28, 88, lab, 11.5, INK, name=f"Stat label {i + 1}")
    s2.text(50, H - 30, 600, 18, TEXT["src2"], 10, MUTED, name="Source")
    s2.notes(TEXT["notes2"])

    prs.save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    build(sys.argv[1])
