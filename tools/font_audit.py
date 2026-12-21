"""Font audit for figure PDFs: smallest text size after scaling to print width, and fonts used.

Usage: python tools/font_audit.py [width_mm] fig1.pdf fig2.pdf ...
Each PDF is scaled to width_mm (default 180, Nature double column); sizes below 5 pt are flagged.
"""
import sys, collections
import pymupdf

def audit(path, width_mm=None, min_pt=5.0):
    doc = pymupdf.open(path)
    page = doc[0]
    w_mm = page.rect.width / 72 * 25.4; h_mm = page.rect.height / 72 * 25.4
    if width_mm is None: width_mm = 88.0 if w_mm <= 120 else 180.0      # narrow figures print at one column
    scale = min(width_mm / w_mm, 170.0 / h_mm) * 25.4 / 72 * 72 / 25.4
    sizes, fonts, small = [], collections.Counter(), []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                t = s["text"].strip()
                if not t:
                    continue
                pt = s["size"] * scale
                sizes.append(pt)
                fonts[s["font"].split("+")[-1].split("-")[0]] += 1
                if pt < min_pt - 0.05:
                    small.append((round(pt, 2), t[:40]))
    return (min(sizes) if sizes else float("nan")), fonts, sorted(small)

if __name__ == "__main__":
    args = sys.argv[1:]
    w = None
    if args and args[0].replace(".", "").isdigit():
        w = float(args.pop(0))
    for p in args:
        mn, fonts, small = audit(p, w)
        print(f"{p.split('/')[-1]:34s} min {mn:4.1f} pt  n<5: {len(small):3d}  fonts: {dict(fonts)}")
        for s in small[:6]:
            print("      ", s)
