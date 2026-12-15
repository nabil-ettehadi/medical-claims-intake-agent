"""The Claim Intake Agent, end to end, for one claim.

    process_claim(client, claim_id)  ->  IntakeResult

    0. SORT     which form: CMS-1500 or UB-04; a page    forms.py
                that is neither goes to a person
    1. READ     the whole claim                          extractor.py  (Step 3)
    2. CHECK    it against rules                         checks.py     (Step 5)
    3. RE-READ  the flagged boxes, blind; code decides   reread.py     (Step 6)
    4. VERIFY   every value against an independent       verify.py     (Step 7)
                reading: the text layer, or a second
                blind reading of a scan
    5. DECIDE   confidence per value; accept the claim,  review.py     (Step 7)
                or send it to a person with a short list

The LLM model only reads (steps 1, 3 and, for scans, 4). Code sorts, checks
and decides; a person approves anything in doubt.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from intake.checks import Flag, run_checks
from intake.config import AUDIT_RATE, DEFAULT_EFFORT, DEFAULT_VIEW, MODEL, pdf_path
from intake.crops import crop_box, is_scanned
from intake.extractor import ExtractionResult, extract_claim
from intake.form_layout import BOXES, LAST_PAGE_BOXES, box24_column
from intake.forms import CMS1500, FormGuess, detect_form
from intake.reread import HEADER_ITEMS, RereadResult, _target, page_count, reread_claim
from intake.review import LOW, READING_DOUBT, REVIEW, ClaimReview, ReviewItem, review_claim
from intake.schema import Cms1500Claim
from intake.verify import Evidence, verify


@dataclass
class IntakeResult:
    claim_id: str
    extraction: ExtractionResult | None  # None: the form was not recognized, so nothing was read
    first_flags: list[Flag]
    reread: RereadResult | None
    evidence: Evidence | None
    review: ClaimReview
    form: FormGuess | None = None

    @property
    def claim(self) -> Cms1500Claim | None:
        """The claim we would submit: the first reading, with the values the re-read changed."""
        if self.reread:
            return self.reread.claim
        return self.extraction.claim if self.extraction else None

    @property
    def decision(self) -> str:
        return self.review.decision

    @property
    def cost(self) -> float:
        return sum(part.cost for part in (self.extraction, self.reread, self.evidence) if part is not None)


def process_claim(client, claim_id: str, *, view: str = DEFAULT_VIEW, effort: str = DEFAULT_EFFORT,
                  model: str = MODEL, audit_rate: float = AUDIT_RATE) -> IntakeResult:
    """Sort, read, check, re-read, verify and decide, for one claim."""
    form = detect_form(pdf_path(claim_id))
    if form.form is None:  # no guessing: a person looks at it
        item = ReviewItem(READING_DOUBT, LOW, f"form not recognized: {form.reason}", [], {})
        return IntakeResult(claim_id, None, [], None, None, ClaimReview(REVIEW, [item], {}), form)
    if form.form != CMS1500:  # a person reads it until the agent reads this form too
        item = ReviewItem(READING_DOUBT, LOW, f"a {form.form}: the agent does not read this form yet", [], {})
        return IntakeResult(claim_id, None, [], None, None, ClaimReview(REVIEW, [item], {}), form)

    extraction = extract_claim(client, claim_id, view=view, effort=effort, model=model)
    if not extraction.ok:
        item = ReviewItem(READING_DOUBT, LOW, f"the claim could not be read: {extraction.error}", [], {})
        return IntakeResult(claim_id, extraction, [], None, None, ClaimReview(REVIEW, [item], {}), form)

    flags = run_checks(extraction.claim, extraction.problems)
    reread = None
    if flags:
        reread = reread_claim(client, claim_id, extraction.raw.model_dump(), extraction.claim,
                              extraction.problems, flags, model=model, effort=effort)
    claim = reread.claim if reread else extraction.claim
    evidence = verify(client, claim_id, model=model, effort=effort)
    review = review_claim(claim, reread.flags if reread else flags, reread.outcomes if reread else [], evidence,
                          claim_id=claim_id, audit_rate=audit_rate)
    return IntakeResult(claim_id, extraction, flags, reread, evidence, review, form)


# =============================================================================
# What goes out: the claim with its confidence, and a review sheet for a person
# =============================================================================


def to_json(result: IntakeResult) -> dict:
    """The output of the agent for one claim."""
    review = result.review
    return {
        "claim_id": result.claim_id,
        "form": result.form.form if result.form else None,
        "decision": review.decision,
        "claim": result.claim.model_dump(mode="json") if result.claim else None,
        "confidence": review.confidence,
        "review_items": [{"kind": i.kind, "confidence": i.confidence, "reason": i.reason, "paths": i.paths,
                          "values": i.values, "other_reading": i.other} for i in review.items],
        "cost": round(result.cost, 4),
    }


def box_of(path: str, n_pages: int) -> tuple[str, int] | None:
    """The box (and page) where a value is printed, to show it to a person."""
    target = _target(path)
    if target is None:
        return None
    if target[0] == "header":
        box = HEADER_ITEMS[target[1]][0]
        return box, n_pages - 1 if box in LAST_PAGE_BOXES else 0
    if target[0] in ("diagnosis", "diagnoses"):
        return "21", 0
    return f"24:{target[1]}", target[2]


def write_review_sheet(claim_id: str, review: ClaimReview, folder: Path) -> Path | None:
    """A short Markdown sheet for the person who reviews the claim, with a close-up of each box.

    Nothing is written for an accepted claim.
    """
    if review.decision != REVIEW:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    pdf = pdf_path(claim_id)
    n_pages, scanned = page_count(str(pdf)), is_scanned(pdf)
    lines = [f"# Review: {claim_id}", "", f"{len(review.items)} item(s) to check. Values with low confidence: "
             f"{len(review.low)}.", ""]
    for n, item in enumerate(review.items, start=1):
        lines += [f"## {n}. {item.kind}: {item.reason}", ""]
        lines += [f"- `{p}`: **{json.dumps(item.values.get(p))}**"
                  + (f" (other reading: {json.dumps(item.other[p])})" if p in item.other else "")
                  for p in item.paths[:12]]
        if len(item.paths) > 12:
            lines.append(f"- ... and {len(item.paths) - 12} more")
        shown = []
        for path in item.paths[:12]:
            where = box_of(path, n_pages)
            if where and where not in shown:
                shown.append(where)
                box, page = where
                region = box24_column(box[3:]) if box.startswith("24:") else BOXES[box]
                image = folder / f"item{n}_p{page + 1}_box{box.replace(':', '_')}.png"
                image.write_bytes(crop_box(pdf, page, region, scanned).png)
                lines.append(f"\n![{region.name}, page {page + 1}]({image.name})")
        lines.append("")
    sheet = folder / "review.md"
    sheet.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return sheet
