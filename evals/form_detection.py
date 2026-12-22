"""How well the forms are classified (intake/forms.py), on the dev claims and on pages that are not claim
forms.

    python -m evals.form_detection     # writes results/form_detection_dev.md (free: code only, no LLM)

Every dev claim is classified, and the later pages of the claims with more than one are looked at the same
way. The dev claims closest to the line are changed in the ways a page can arrive (generator/page_changes.py),
and pages that are not claim forms (generator/other_pages.py) are classified clean, scanned and faxed.
"""

import argparse
import tempfile
from collections import defaultdict
from datetime import date
from pathlib import Path

from generator.other_pages import make_pages
from generator.page_changes import CHANGES
from generator.render.scan import degrade_pdf
from intake.config import REPO_ROOT, manifest, pdf_path
from intake.forms import (FORMS, MIN_MARGIN, MIN_SIMILARITY, clear_form, detect_form, image_scores, page_picture,
                          read_pages)


def other_pages(folder: Path) -> list[tuple[str, str, Path]]:
    """Pages that are not claim forms, as (kind, capture, path): every page clean, and every other
    page also scanned and faxed, mildly and heavily, the way the claims are."""
    pages = []
    for kind, number, path in make_pages(folder):
        pages.append((kind, "digital", path))
        if number % 2:
            continue
        for source in ("scan", "fax"):
            for severity in ("mild", "heavy"):
                data, _ = degrade_pdf(path.read_bytes(), source, severity, key=f"other-{kind}-{number}",
                                      sent="12/14/2026 10:02", sender="LAKESIDE ORTHO", phone="(253) 555-0177")
                copy = path.with_name(f"{path.stem}_{source}_{severity}.pdf")
                copy.write_bytes(data)
                pages.append((kind, f"{source} {severity}", copy))
    return pages


def own_margin(scores: dict[str, float], form: str) -> float:
    """How much more a page looks like form than like the other form (negative: less)."""
    if len(scores) != len(FORMS):
        return 0.0
    return scores[form] - max(value for other, value in scores.items() if other != form)


def check() -> None:
    """Classify every dev claim (and look at the later pages of the claims with more than one); the dev
    claims closest to the line, changed in the ways a page can arrive; and pages that are not claim
    forms. Write results/form_detection_dev.md."""
    wrong = []
    claims = defaultdict(list)  # (form, capture) -> [(claim_id, guess)]
    for claim_id, row in sorted(manifest().items()):
        if row["split"] != "dev":
            continue
        guess = detect_form(pdf_path(claim_id))
        claims[(row["form_type"], row["source"])].append((claim_id, guess))
        if guess.form != row["form_type"]:
            wrong.append(f"{claim_id} ({row['form_type']}, {row['source']} {row['degradation']}): {guess.reason}")

    later = defaultdict(list)  # (form, capture) -> [(claim_id, scores of a page after page 1)]
    for (form, capture), group in claims.items():
        for claim_id, _ in group:
            for page in read_pages(pdf_path(claim_id))[1:]:
                later[(form, capture)].append((claim_id, image_scores(page.picture)))

    hardest = [(claim_id, form) for (form, _), group in sorted(claims.items())  # 4 per form and capture
               for claim_id, guess in sorted(group, key=lambda item: own_margin(item[1].scores, form))[:4]]
    changed = defaultdict(list)  # change -> [(form, scores)]
    for claim_id, form in hardest:
        picture = page_picture(pdf_path(claim_id))
        for name, change in CHANGES.items():
            scores = image_scores(change(picture))
            changed[name].append((form, scores))
            if clear_form(scores) != form:
                wrong.append(f"{claim_id} ({form}), {name}: the image says {clear_form(scores) or 'neither form'}")

    others = defaultdict(list)  # kind -> [guess]
    with tempfile.TemporaryDirectory() as folder:
        for kind, capture, path in other_pages(Path(folder)):
            guess = detect_form(path)
            others[kind].append(guess)
            if guess.form is not None:
                wrong.append(f"a {kind} page ({capture}) was classified as a {guess.form}: {guess.reason}")

    n_claims = sum(len(group) for group in claims.values())
    right = sum(guess.form == form for (form, _), group in claims.items() for _, guess in group)
    n_changed = sum(len(group) for group in changed.values())
    changed_right = sum(clear_form(scores) == form for group in changed.values() for form, scores in group)
    n_other = sum(len(group) for group in others.values())
    refused = sum(guess.form is None for group in others.values() for guess in group)
    lines = [
        "# Form classification on the dev set",
        "",
        "Before any LLM call, code classifies every claim as a CMS-1500 or a UB-04 (intake/forms.py). The ink "
        "of page 1, cleaned (dark edges removed, straightened) and lined up with each form (moved up to an inch, "
        "printed at 86% to 106%), is compared with a reference image of each form, made from the digital dev "
        f"claims. The better match wins if its similarity is at least {MIN_SIMILARITY:.2f} and it beats the other "
        f"form by at least {MIN_MARGIN:.2f} (the margin). A digital PDF must also carry the form's title where "
        "that form prints it, and the image must agree. Every later page must be the same form, the same way "
        "(a blank page is allowed). Anything else goes to a person: form not recognized.",
        "",
        f"Generated by `python -m evals.form_detection` on {date.today().isoformat()}. Dev claims only; the eval "
        "claims are classified in the final run.",
        "",
        f"**{right} of {n_claims} dev claims classified correctly. Changed in the ways a page can arrive, the dev "
        f"claims closest to the line are still classified correctly in {changed_right} of {n_changed} images. "
        f"{refused} of "
        f"{n_other} pages that are not claim forms sent to a person.**",
        "",
        "## Dev claims",
        "",
        "| Form | Capture | Claims | Classified correctly | Smallest similarity with its form | Smallest margin |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (form, capture), group in sorted(claims.items()):
        lines.append(f"| {form} | {capture} | {len(group)} | {sum(guess.form == form for _, guess in group)} | "
                     f"{min(guess.scores.get(form, 0.0) for _, guess in group):.3f} | "
                     f"{min(own_margin(guess.scores, form) for _, guess in group):.3f} |")
    lines += [
        "",
        "Later pages of the dev claims with more than one page, each looked at the same way as page 1:",
        "",
        "| Form | Capture | Claims with more than one page | Later pages | Smallest similarity with its form "
        "| Smallest margin |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (form, capture), group in sorted(later.items()):
        if group:
            lines.append(f"| {form} | {capture} | {len({claim_id for claim_id, _ in group})} | {len(group)} | "
                         f"{min(scores.get(form, 0.0) for _, scores in group):.3f} | "
                         f"{min(own_margin(scores, form) for _, scores in group):.3f} |")
    lines += [
        "",
        "## Dev claims changed in the ways a page can arrive",
        "",
        f"The {len(hardest)} dev claims with the smallest margins (4 of each form and capture), each changed by "
        "generator/page_changes.py: moved, shrunk, turned, with dark bands at the edges, a barcode, a stamp, "
        "handwriting. The image alone decides.",
        "",
        "| Change | Images | Classified correctly | Smallest similarity with its form | Smallest margin |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, group in changed.items():
        lines.append(f"| {name} | {len(group)} | {sum(clear_form(scores) == form for form, scores in group)} | "
                     f"{min(scores.get(form, 0.0) for form, scores in group):.3f} | "
                     f"{min(own_margin(scores, form) for form, scores in group):.3f} |")
    lines += [
        "",
        "## Pages that are not claim forms",
        "",
        "Made up by generator/other_pages.py, in many layouts. Every page is checked as a digital PDF, and every "
        "other page also scanned and faxed, mildly and heavily, the way the claims are.",
        "",
        "| Kind | Pages | Classified as a claim form | Largest similarity | Largest margin |",
        "|---|---:|---:|---:|---:|",
    ]
    for kind, group in others.items():
        scores = [guess.scores for guess in group if guess.scores]
        lines.append(f"| {kind} | {len(group)} | {sum(guess.form is not None for guess in group)} | "
                     f"{max((max(s.values()) for s in scores), default=0.0):.3f} | "
                     f"{max((max(s.values()) - min(s.values()) for s in scores), default=0.0):.3f} |")
    lines += ["", "A page that is not a claim form can look a little like one (lines of text, margins), but about "
              "as much like both forms: the margin is what tells them apart."]
    if wrong:
        lines += ["", "## Not classified correctly", ""] + [f"- {w}" for w in wrong]
    out = REPO_ROOT / "results" / "form_detection_dev.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    check()


if __name__ == "__main__":
    main()
