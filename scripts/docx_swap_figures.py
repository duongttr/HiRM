"""Replace the figure images inside the user's Word files with new PNGs, keeping the displayed width and fixing the
height to the new image's aspect ratio (so nothing is stretched). Everything else in the document is untouched.

usage: python -I docx_swap_figures.py IN.docx OUT.docx media/image1.png=NEW1.png [media/image2.png=NEW2.png ...]
"""
import re
import sys
import zipfile

from PIL import Image


def main(src, dst, pairs):
    swap = dict(p.split("=", 1) for p in pairs)
    z = zipfile.ZipFile(src)
    parts = {n: z.read(n) for n in z.namelist()}
    infos = {i.filename: i for i in z.infolist()}
    rels = parts["word/_rels/document.xml.rels"].decode()
    rid = {}
    for m in re.finditer(r"<Relationship [^>]*>", rels):
        i, t = re.search(r'Id="([^"]+)"', m.group(0)), re.search(r'Target="([^"]+)"', m.group(0))
        if i and t:
            rid[i.group(1)] = t.group(1)
    doc = parts["word/document.xml"].decode()
    done = set()

    def fix(m):
        d = m.group(0)
        r = re.search(r'r:embed="([^"]+)"', d)
        if not r or rid.get(r.group(1)) not in swap:
            return d
        med = rid[r.group(1)]
        w, h = Image.open(swap[med]).size
        cx = int(re.search(r'<wp:extent cx="(\d+)"', d).group(1))
        cy = round(cx * h / w)
        d = re.sub(r'(<wp:extent cx="\d+" cy=")\d+(")', rf"\g<1>{cy}\2", d)
        d = re.sub(r'(<a:ext cx="\d+" cy=")\d+(")', rf"\g<1>{cy}\2", d)
        done.add(med)
        print(f"{med}: {swap[med]} ({w}x{h}), displayed {cx / 914400:.3f} x {cy / 914400:.3f} in")
        return d

    doc = re.sub(r"<w:drawing>.*?</w:drawing>", fix, doc, flags=re.S)
    missing = set(swap) - done
    if missing:
        raise SystemExit(f"not found in the document: {sorted(missing)}")
    parts["word/document.xml"] = doc.encode()
    for med, new in swap.items():
        parts["word/" + med] = open(new, "rb").read()
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as w:
        for n, b in parts.items():
            w.writestr(infos[n], b)
    print(f"wrote {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
