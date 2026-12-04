"""Render PDF pages to PNG images for quick visual inspection.

    python tools/render_previews.py claim_0007 claim_0012     # specific claims
    python tools/render_previews.py --all                      # every claim (slow-ish)

Images are written to previews/ (git-ignored).
"""

import argparse
from pathlib import Path

import pypdfium2 as pdfium


def render(pdf_path, out_dir, scale=2.0):
    pdf = pdfium.PdfDocument(str(pdf_path))
    paths = []
    for i, page in enumerate(pdf, start=1):
        out = out_dir / f"{pdf_path.stem}_p{i}.png"
        page.render(scale=scale).to_pil().save(out)
        paths.append(out)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("claims", nargs="*", help="claim ids, e.g. claim_0001")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="previews")
    args = ap.parse_args()
    pdf_dir, out_dir = Path(args.data) / "pdfs", Path(args.out)
    out_dir.mkdir(exist_ok=True)
    pdfs = sorted(pdf_dir.glob("claim_*.pdf")) if args.all else [pdf_dir / f"{c}.pdf" for c in args.claims]
    for p in pdfs:
        for out in render(p, out_dir):
            print(out)


if __name__ == "__main__":
    main()
