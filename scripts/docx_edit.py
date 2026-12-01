"""Text replacements inside a .docx, preserving the user's formatting.

Each edit replaces an exact (unescaped) substring of ONE paragraph's w:t text. The new text goes into the run
where the match starts (inheriting its formatting); the matched characters are removed from the following runs.
Math (m:t) is never touched; an edit whose old text does not occur exactly once fails loudly.

usage: python -I docx_edit.py IN.docx OUT.docx edits.json
edits.json: [{"old": "...", "new": "..."}, ...]
"""
import html
import json
import re
import sys
import zipfile

T_RE = re.compile(r'(<w:t(?:\s[^>]*)?>)([^<]*)(</w:t>)')
P_RE = re.compile(r'<w:p[ >].*?</w:p>', re.S)


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def edit_paragraph(p, old, new):
    ts = [(m.start(), m.end(), m.group(1), html.unescape(m.group(2)), m.group(3)) for m in T_RE.finditer(p)]
    full = "".join(t[3] for t in ts)
    k = full.find(old)
    if k < 0:
        return p, 0
    if full.find(old, k + 1) >= 0:
        raise SystemExit(f"ambiguous inside one paragraph: {old[:60]!r}")
    end = k + len(old)
    texts = [t[3] for t in ts]
    pos, starts = 0, []
    for t in texts:
        starts.append(pos)
        pos += len(t)
    i = max(n for n in range(len(ts)) if starts[n] <= k and (starts[n] + len(texts[n]) > k or len(texts[n]) == 0 and starts[n] == k))
    j = max(n for n in range(len(ts)) if starts[n] < end or (starts[n] == end and n == i))
    a, b = k - starts[i], end - starts[j]
    newtexts = list(texts)
    if i == j:
        newtexts[i] = texts[i][:a] + new + texts[i][b:]
    else:
        newtexts[i] = texts[i][:a] + new
        for n in range(i + 1, j):
            newtexts[n] = ""
        newtexts[j] = texts[j][b:]
    out = p
    for n in reversed(range(len(ts))):
        if newtexts[n] == texts[n]:
            continue
        s, e, o, _, c = ts[n]
        o2 = o if "xml:space" in o else o.replace("<w:t", '<w:t xml:space="preserve"', 1)
        out = out[:s] + o2 + esc(newtexts[n]) + c + out[e:]
    return out, 1


def main(src, dst, edits_file):
    edits = json.load(open(edits_file, encoding="utf8"))
    z = zipfile.ZipFile(src)
    parts = {n: z.read(n) for n in z.namelist()}
    infos = {i.filename: i for i in z.infolist()}
    doc = parts["word/document.xml"].decode("utf8")
    for e in edits:
        hits = 0
        def rep(m):
            nonlocal hits
            if "ctx" in e:        # only paragraphs whose text contains ctx (for short, non-unique targets)
                full = "".join(html.unescape(t.group(2)) for t in T_RE.finditer(m.group(0)))
                if e["ctx"] not in full:
                    return m.group(0)
            q, h = edit_paragraph(m.group(0), e["old"], e["new"])
            hits += h
            return q
        doc2 = P_RE.sub(rep, doc)
        if hits != 1:
            raise SystemExit(f"{hits} paragraphs match {e['old'][:80]!r}")
        doc = doc2
        print(f"ok  {e['old'][:70]!r}")
    parts["word/document.xml"] = doc.encode("utf8")
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as w:
        for n, b in parts.items():
            w.writestr(infos[n], b)
    print(f"wrote {dst}: {len(edits)} edits")


if __name__ == "__main__":
    main(*sys.argv[1:4])
