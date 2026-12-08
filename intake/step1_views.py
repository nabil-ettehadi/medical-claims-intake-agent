"""Step 1a: look at a claim the way a model would see it. No API calls, free.

Run from the repo root:
    python -m intake.step1_views                          # the two default claims
    python -m intake.step1_views claim_0094 claim_0170     # any dev claims

For each claim it writes to outputs/step1/<claim_id>/:
    plain_p1.txt    text, plain mode     (one file per page: _p1, _p2, ...)
    layout_p1.txt   text, layout mode
    page_p1.png     picture of the page

Open them side by side in VS Code / Cursor and ask yourself: if I were the
model and saw only this, could I fill in the claim correctly?
"""

import json
import sys

from intake.config import OUTPUT_DIR, check_is_dev_claim, ground_truth_path, pdf_path
from intake.pdf_views import extract_text_pages, render_page_images

# Two dev-split CMS-1500 claims with different difficulty:
#   claim_0006  dermatology visit, commercial payer, 1 page, 3 service lines
#   claim_0038  physical therapy, Medicare Advantage, "hard", 2 pages, 9 lines
#               (totals are printed on the last page only)
DEFAULT_CLAIMS = ["claim_0006", "claim_0038"]


# =============================================================================
# 1. Save the three views of one claim
# =============================================================================


def save_views(claim_id: str) -> None:
    out_dir = OUTPUT_DIR / "step1" / claim_id
    out_dir.mkdir(parents=True, exist_ok=True)

    pdf = pdf_path(claim_id)
    plain_pages = extract_text_pages(pdf, mode="plain")
    layout_pages = extract_text_pages(pdf, mode="layout")
    images = render_page_images(pdf)

    # enumerate(..., start=1) gives page numbers 1, 2, 3... instead of 0, 1, 2...
    for page_no, (plain, layout, png) in enumerate(
        zip(plain_pages, layout_pages, images), start=1
    ):
        (out_dir / f"plain_p{page_no}.txt").write_text(plain, encoding="utf-8")
        (out_dir / f"layout_p{page_no}.txt").write_text(layout, encoding="utf-8")
        (out_dir / f"page_p{page_no}.png").write_bytes(png)

    print(f"\n=== {claim_id}: {len(images)} page(s) -> {out_dir}")
    print(f"    plain text : {sum(len(p) for p in plain_pages):>6,} characters")
    print(f"    layout text: {sum(len(p) for p in layout_pages):>6,} characters")
    print(f"    images     : {sum(len(i) for i in images) / 1024:>6,.0f} KB of PNG")

    show_box_3(claim_id, plain_pages[0], layout_pages[0])


# =============================================================================
# 2. A concrete example: box 3 (patient's birth date and sex)
# =============================================================================


def show_box_3(claim_id: str, plain_page: str, layout_page: str) -> None:
    """Print the line holding the birth date in both text views.

    Box 3 has two checkboxes, M and F, and an "X" in one of them. On the
    page, the position of the X tells you the sex. Let's see whether the
    text views keep that position.
    """
    answer_key = json.loads(ground_truth_path(claim_id).read_text())
    patient = answer_key["fields"]["patient"]
    year, month, day = patient["date_of_birth"].split("-")
    printed_dob = f"{month} {day} {year}"  # the form prints MM DD YYYY

    print(f"\n    Box 3, answer key: born {patient['date_of_birth']}, sex {patient['sex']}")
    for name, page in [("plain ", plain_page), ("layout", layout_page)]:
        # A page is one long string; splitlines() gives the lines; we keep
        # the first line containing the birth date.
        line = next((ln for ln in page.splitlines() if printed_dob in ln), None)
        # " ".join(line.split()) squeezes runs of spaces so the line fits.
        shown = " ".join(line.split()) if line else "(birth date not found)"
        print(f"    {name} text: {shown}")
    print("    -> In plain text, which letter does the X belong to?")


# =============================================================================
# 3. Entry point
# =============================================================================


def main() -> None:
    # sys.argv[0] is the script name; anything after it is a claim id.
    claim_ids = sys.argv[1:] or DEFAULT_CLAIMS
    for claim_id in claim_ids:
        check_is_dev_claim(claim_id)
        save_views(claim_id)
    print("\nOpen the files in outputs/step1/ and compare the views side by side.")


if __name__ == "__main__":
    main()
