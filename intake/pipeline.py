"""The Claim Intake Agent, end to end, for one claim.

    process_claim(client, claim_id)  ->  IntakeResult

    1. SORT     which form: CMS-1500 or UB-04; a page    forms.py
                that is neither goes to a person
    2. READ     the whole claim                          extractor.py
    3. CHECK    it against rules                         checks.py
    4. RE-READ  the flagged boxes, blind; code decides   reread.py
    5. VERIFY   every value against an independent       verify.py
                reading: the text layer, or a second
                blind reading of a scan
    6. DECIDE   confidence per value; accept the claim,  review.py
                or send it to a person with a short list

A UB-04 takes the same steps with its own modules (extractor_ub04.py,
checks_ub04.py, reread_ub04.py, verify_ub04.py) and its own chosen setup
(config.UB04_VIEW and UB04_EFFORT).

The LLM only reads (steps 2, 4 and, for scans, 5). Code sorts, checks
and decides; a person approves anything in doubt.

A claim that arrives as an electronic 837 file needs no reading:
process_x12_claim checks and decides a claim that x12_reader.py has read.
front_door.py takes any file (PDF, picture, 837) and sends each claim the
right way. cli.py runs it from a terminal, on a file or a folder.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from intake import form_layout_ub04, reread_ub04, verify_ub04
from intake.checks import Flag, run_checks, touches
from intake.checks_ub04 import run_ub04_checks
from intake.config import AUDIT_RATE, DEFAULT_EFFORT, DEFAULT_VIEW, MODEL, UB04_EFFORT, UB04_VIEW, pdf_path
from intake.crops import crop_box, is_scanned
from intake.extractor import ExtractionResult, extract_claim
from intake.extractor_ub04 import Ub04ExtractionResult, extract_ub04_claim
from intake.form_layout import BOXES, LAST_PAGE_BOXES, box24_column
from intake.forms import CMS1500, UB04, FormGuess, detect_form
from intake.reread import HEADER_ITEMS, RereadResult, _target, page_count, reread_claim
from intake.reread_ub04 import reread_ub04_claim
from intake.review import (FILE_PROBLEM, LOW, READING_DOUBT, REVIEW, ClaimReview, ReviewItem,
                           review_claim, review_electronic_claim)
from intake.schema import Cms1500Claim
from intake.schema_ub04 import Ub04Claim
from intake.verify import Evidence, verify
from intake.x12_reader import FileProblem, Segment, X12Claim

# Where a claim came from: the output's "source" ("837P" and "837I" for an electronic claim; X12 for
# an X12 file no claim could be read from)
PDF, SCANNED_PDF, IMAGE, X12 = "PDF", "scanned PDF", "image", "X12"

# The steps process_claim reports while it works. A Progress is called twice for each step that runs: with
# the step alone when it starts, and with the step and its result when it ends (sort: the FormGuess, read:
# the extraction, check: the flags, re-read: the RereadResult, verify: the Evidence). The decision is the
# result of process_claim itself.
SORT, READ, CHECK, REREAD, VERIFY = "Sort", "Read", "Check", "Re-read", "Verify"
Progress = Callable[..., None]


def no_progress(step: str, result=None) -> None:
    """The default Progress: reports nothing."""


@dataclass
class IntakeResult:
    claim_id: str
    extraction: ExtractionResult | Ub04ExtractionResult | None  # None: the form was not recognized
    first_flags: list[Flag]
    reread: RereadResult | reread_ub04.RereadResult | None
    evidence: Evidence | None
    review: ClaimReview
    form: FormGuess | None = None
    source: str | None = None     # PDF, SCANNED_PDF, IMAGE, "837P", "837I" or X12; None: not recognized
    x12: X12Claim | None = None   # an electronic claim: as x12_reader.py read it

    @property
    def claim(self) -> Cms1500Claim | Ub04Claim | None:
        """The claim we would submit: the first reading, with the values the re-read changed."""
        if self.x12 is not None:
            return self.x12.claim
        if self.reread:
            return self.reread.claim
        return self.extraction.claim if self.extraction else None

    @property
    def decision(self) -> str:
        return self.review.decision

    @property
    def cost(self) -> float:
        return sum(part.cost for part in (self.extraction, self.reread, self.evidence) if part is not None)


def process_claim(client, claim_id: str, *, view: str | None = None, effort: str | None = None,
                  model: str = MODEL, audit_rate: float = AUDIT_RATE,
                  progress: Progress = no_progress) -> IntakeResult:
    """Sort, read, check, re-read, verify and decide, for one claim. `view` and `effort` default to
    the setup chosen for the claim's form. `progress` is told each step as it starts and ends."""
    progress(SORT)
    form = detect_form(pdf_path(claim_id))
    progress(SORT, form)
    if form.form not in (CMS1500, UB04):  # no guessing: a person looks at it
        item = ReviewItem(READING_DOUBT, LOW, f"form not recognized: {form.reason}", [], {})
        scanned = form.scores and form.method == "picture"   # page 1 was read, and has no text layer
        return IntakeResult(claim_id, None, [], None, None, ClaimReview(REVIEW, [item], {}), form,
                            SCANNED_PDF if scanned else PDF)
    source = SCANNED_PDF if is_scanned(pdf_path(claim_id)) else PDF
    if form.form == UB04:  # the same steps, with the UB-04's own modules and chosen setup
        extract, checks, reread_flagged, verify_claim = (extract_ub04_claim, run_ub04_checks, reread_ub04_claim,
                                                         verify_ub04.verify)
        view, effort = view or UB04_VIEW, effort or UB04_EFFORT
    else:
        extract, checks, reread_flagged, verify_claim = extract_claim, run_checks, reread_claim, verify
        view, effort = view or DEFAULT_VIEW, effort or DEFAULT_EFFORT

    progress(READ)
    extraction = extract(client, claim_id, view=view, effort=effort, model=model)
    progress(READ, extraction)
    if not extraction.ok:
        item = ReviewItem(READING_DOUBT, LOW, f"the claim could not be read: {extraction.error}", [], {})
        return IntakeResult(claim_id, extraction, [], None, None, ClaimReview(REVIEW, [item], {}), form, source)

    progress(CHECK)
    flags = checks(extraction.claim, extraction.problems)
    progress(CHECK, flags)
    reread = None
    if flags:
        progress(REREAD)
        reread = reread_flagged(client, claim_id, extraction.raw.model_dump(), extraction.claim,
                                extraction.problems, flags, model=model, effort=effort)
        progress(REREAD, reread)
    claim = reread.claim if reread else extraction.claim
    progress(VERIFY)
    evidence = verify_claim(client, claim_id, model=model, effort=effort)
    progress(VERIFY, evidence)
    review = review_claim(claim, reread.flags if reread else flags, reread.outcomes if reread else [], evidence,
                          claim_id=claim_id, audit_rate=audit_rate)
    return IntakeResult(claim_id, extraction, flags, reread, evidence, review, form, source)


def process_x12_claim(claim_id: str, x12: X12Claim, file_problems: list[FileProblem]) -> IntakeResult:
    """Check and decide, for one claim read from an 837 file (x12_reader.py). No LLM, no cost.

    Nothing is read from a picture, so there is no re-read and no independent reading: the same checks
    as for a paper form run on the claim, and review.review_electronic_claim decides. `file_problems`
    are the problems of the whole file (its envelope): they send the claim to a person too.
    """
    problems = file_problems + x12.problems
    form = FormGuess(x12.form, "X12 version", f"an {x12.format} file carries a {x12.form} claim")
    if x12.claim is None:  # its values do not make a claim: the problems say why
        return IntakeResult(claim_id, None, [], None, None, file_problems_review(problems), form, x12.format, x12)
    flags = (run_ub04_checks if x12.form == UB04 else run_checks)(x12.claim)
    review = review_electronic_claim(x12.claim, flags, problems)
    return IntakeResult(claim_id, None, flags, None, None, review, form, x12.format, x12)


def file_problems_review(problems: list[FileProblem]) -> ClaimReview:
    """A person looks at a file no claim could be read from: one item for each of its problems."""
    items = [ReviewItem(FILE_PROBLEM, LOW, p.reason, p.paths, dict.fromkeys(p.paths),
                        segments=[p.segment] if p.segment else []) for p in problems]
    return ClaimReview(REVIEW, items or [ReviewItem(FILE_PROBLEM, LOW, "the file holds no claim", [], {})], {})


# =============================================================================
# What goes out: the claim with its confidence, and a review sheet for a person
# =============================================================================


def to_json(result: IntakeResult) -> dict:
    """The output of the agent for one claim."""
    review = result.review
    out = {
        "claim_id": result.claim_id,
        "source": result.source,
        "form": result.form.form if result.form else None,
        "decision": review.decision,
        "claim": result.claim.model_dump(mode="json") if result.claim else None,
        "confidence": review.confidence,
        "review_items": [{"kind": i.kind, "confidence": i.confidence, "reason": i.reason, "paths": i.paths,
                          "values": i.values, "other_reading": i.other} for i in review.items],
        "cost": round(result.cost, 4),
    }
    if result.x12 is not None:  # an electronic claim: its place in the file, and its ID there
        out["x12"] = {"format": result.x12.format, "claim_in_file": result.x12.number, "clm01": result.x12.clm01}
    return out


def box_of(path: str, n_pages: int) -> tuple[str, int] | None:
    """The box (and page) where a value of a CMS-1500 is printed, to show it to a person."""
    target = _target(path)
    if target is None:
        return None
    if target[0] == "header":
        box = HEADER_ITEMS[target[1]][0]
        return box, n_pages - 1 if box in LAST_PAGE_BOXES else 0
    if target[0] in ("diagnosis", "diagnoses"):
        return "21", 0
    return f"24:{target[1]}", target[2]


def box_of_ub04(path: str, n_pages: int) -> tuple[str, int] | None:
    """The box (and page) where a value of a UB-04 is printed (the box its re-read question reads)."""
    target = reread_ub04._target(path)
    if target is None:
        return None
    if target[0] == "header":
        box, part, _, _ = reread_ub04.HEADER_ITEMS[target[1]]
        return box, n_pages - 1 if part == "lines" else 0  # the totals are on the last page
    if target[0] == "item":
        return reread_ub04.LISTS[target[1]].box_of(target[2]), 0
    if target[0] == "list":
        return reread_ub04.LISTS[target[1]].box, 0
    return "lines", target[2]  # a cell of the service-line table: the table of its page


def items_to_check(review: ClaimReview) -> str:
    """The first line of a review sheet: how many items to check, and how many values have low confidence."""
    n = len(review.items)
    return f"{n} item{'' if n == 1 else 's'} to check. Values with low confidence: {len(review.low)}."


def write_review_sheet(claim_id: str, review: ClaimReview, folder: Path, *, form: str | None) -> Path | None:
    """A short Markdown sheet for the person who reviews the claim, with a close-up of each box.
    `form` is the claim's form (CMS1500 or UB04; None if not recognized), which says where its boxes are.

    Nothing is written for an accepted claim.
    """
    if review.decision != REVIEW:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    pdf = pdf_path(claim_id)
    n_pages, scanned = page_count(str(pdf)), is_scanned(pdf)
    lines = [f"# Review: {claim_id}", "", items_to_check(review), ""]
    for n, item in enumerate(review.items, start=1):
        lines += [f"## {n}. {item.kind}: {item.reason}", ""]
        lines += [f"- `{p}`: **{json.dumps(item.values.get(p))}**"
                  + (f" (other reading: {json.dumps(item.other[p])})" if p in item.other else "")
                  for p in item.paths[:12]]
        if len(item.paths) > 12:
            lines.append(f"- ... and {len(item.paths) - 12} more")
        shown = []
        for path in item.paths[:12]:
            where = box_of_ub04(path, n_pages) if form == UB04 else box_of(path, n_pages)
            if where and where[1] < n_pages and where not in shown:  # e.g. a line read past the last page: no box
                shown.append(where)
                box, page = where
                if form == UB04:
                    region = form_layout_ub04.region(box)
                else:
                    region = box24_column(box[3:]) if box.startswith("24:") else BOXES[box]
                image = folder / f"item{n}_p{page + 1}_box{box.replace(':', '_')}.png"
                image.write_bytes(crop_box(pdf, page, region, scanned).png)
                lines.append(f"\n![{region.name}, page {page + 1}]({image.name})")
        lines.append("")
    sheet = folder / "review.md"
    sheet.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return sheet


def write_x12_review_sheet(claim_id: str, review: ClaimReview, folder: Path, *, x12: X12Claim | None,
                           segments: list[Segment]) -> Path | None:
    """The review sheet of a claim from an 837 file: each item with the file's segments it concerns, in
    place of the form's boxes. A file problem shows the segment where it is; any other item, the
    segments its values were read from. `segments` are the file's (x12_reader.X12File.segments).
    Also for a file no claim could be read from (x12 None), or that no route reads (no segments).

    Nothing is written for an accepted claim.
    """
    if review.decision != REVIEW:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    by_position = {s.position: s for s in segments}
    lines = [f"# Review: {claim_id}", ""]
    if x12 is not None:
        lines += [f"An {x12.format} file, claim {x12.number} in the file (CLM01 {x12.clm01!r}).", ""]
    lines += [items_to_check(review), ""]
    for n, item in enumerate(review.items, start=1):
        lines += [f"## {n}. {item.kind}: {item.reason}", ""]
        lines += [f"- `{p}`: **{json.dumps(item.values.get(p))}**" for p in item.paths[:12]]
        if len(item.paths) > 12:
            lines.append(f"- ... and {len(item.paths) - 12} more")
        positions = set(item.segments) or {pos for path in item.paths[:12] for source, found in
                                           (x12.sources.items() if x12 else []) if touches(path, source)
                                           for pos in found}
        shown = [f"{pos:>5}  {by_position[pos].text}" for pos in sorted(positions) if pos in by_position]
        if shown:
            lines += ["", "Segments (number in the file, then the segment):", "", "```", *shown, "```"]
        lines.append("")
    sheet = folder / "review.md"
    sheet.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return sheet
