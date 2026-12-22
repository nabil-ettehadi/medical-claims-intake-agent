"""The review: confidence for every value, and what a person must see.

    review_claim(claim, flags, outcomes, evidence)  ->  ClaimReview

Everything here is code: the LLM never rates its own confidence. A
value's confidence comes from the evidence about it:

    high    no check fails on it, and the independent reading (text layer or
            second reading, verify.py) agrees
    medium  the blind re-read changed it: the two readings differed, and
            the second one passes the checks
    low     a check still fails on it, or the independent reading disagrees

A claim is ACCEPTED only if every value is high. Otherwise it goes to a
person with a short list of review items: each says which values, what to
look at, and what the other reading says.

Four kinds of review item:
    reading doubt   is this what the form says? check it against the image
                    (pipeline.py also makes one for a PDF it cannot read, a
                    form it does not recognize and a failed extraction)
    claim problem   the form really says this, and it is wrong (a check
                    fails and the text layer agrees): back to the provider
    file problem    the file itself: an 837 file that breaks an X12 rule or
                    holds what the reader does not map, or a file no route
                    can read (front_door.py)
    random audit    an accepted claim a person checks anyway, picked by
                    audited(); its values stay high

The same rules for both forms: a UB-04 claim (verify_ub04.py) gets its own
values, independent reading and check titles.

A claim that arrives as an electronic 837 file is not read from a picture,
so nothing about it is a reading doubt (review_electronic_claim): every
value is high unless a check fails on it (a claim problem) or the file
itself has a problem the reader reports (a file problem).
"""

import hashlib
from dataclasses import dataclass, field

from intake import verify_ub04
from intake.checks import CHECKS, Flag, touches
from intake.checks_ub04 import CHECKS as UB04_CHECKS
from intake.reread import FlagOutcome
from intake.reread_ub04 import REMOVED
from intake.schema import Cms1500Claim
from intake.schema_ub04 import Ub04Claim
from intake.verify import TEXT_LAYER, Evidence, disagreements, values_of

HIGH, MEDIUM, LOW = "high", "medium", "low"
ACCEPT, REVIEW = "accept", "review"
READING_DOUBT, CLAIM_PROBLEM, AUDIT = "reading doubt", "claim problem", "random audit"
FILE_PROBLEM = "file problem"  # the file itself: an 837 file that breaks an X12 rule or holds what
                               # the reader does not map, or a file no route can read


@dataclass
class ReviewItem:
    kind: str                  # READING_DOUBT, CLAIM_PROBLEM, AUDIT or FILE_PROBLEM
    confidence: str            # of the values concerned: LOW or MEDIUM (HIGH for a random audit)
    reason: str                # for the person, in words
    paths: list[str]           # the values concerned
    values: dict               # path -> the value we would submit
    other: dict = field(default_factory=dict)  # path -> what another reading says
    segments: list[int] = field(default_factory=list)  # a file problem: where in the 837 file it is
                                                       # (segment numbers, from 1)


@dataclass
class ClaimReview:
    decision: str                      # ACCEPT or REVIEW
    items: list[ReviewItem]
    confidence: dict[str, str]         # every value path -> HIGH, MEDIUM or LOW

    @property
    def low(self) -> list[str]:
        return [p for p, c in self.confidence.items() if c == LOW]


def _concerns(item: ReviewItem, path: str) -> bool:
    return any(touches(path, p) for p in item.paths)


def audited(claim_id: str, rate: float) -> bool:
    """A fixed share of accepted claims goes to a person anyway, to measure the silent error
    rate. A hash of the claim id picks them, so the same claim is always (or never) picked."""
    draw = int(hashlib.sha256(claim_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return draw < rate


def _form(claim) -> tuple:
    """(its values by path, where an independent reading disagrees, the check titles) for the claim's form."""
    if isinstance(claim, Ub04Claim):
        return verify_ub04.values_of, verify_ub04.disagreements, UB04_CHECKS
    return values_of, disagreements, CHECKS


def review_claim(claim: Cms1500Claim | Ub04Claim, flags: list[Flag], outcomes: list[FlagOutcome],
                 evidence: Evidence | None, *, claim_id: str = "", audit_rate: float = 0.0) -> ClaimReview:
    """Confidence for every value of the final claim, and the decision."""
    values, differences, checks = _form(claim)
    ours = values(claim)
    items: list[ReviewItem] = []
    if evidence is None or evidence.claim is None:
        why = evidence.error if evidence else "no independent reading"
        items.append(ReviewItem(READING_DOUBT, LOW, f"no independent reading of this claim ({why}): "
                                "check every value", sorted(ours), dict(ours)))
        differ = {}
    else:
        differ = differences(claim, evidence)

    # 1. Checks that still fail on the final claim (confirmed, unstable, not re-read, unreadable)
    for flag in flags:
        paths = [p for p in ours if any(touches(p, f) for f in flag.paths)] or flag.paths
        printed = (evidence is not None and evidence.kind == TEXT_LAYER and evidence.claim is not None
                   and not any(touches(d, f) for d in differ for f in flag.paths))
        title = checks[flag.rule][0] if flag.rule in checks else "Value could not be read"
        items.append(ReviewItem(CLAIM_PROBLEM if printed else READING_DOUBT, LOW, f"{title}: {flag.message}",
                                paths, {p: ours.get(p) for p in paths}))

    # 2. Values the blind re-read changed (on a UB-04, also list items it removed: blank on the form)
    for outcome in outcomes:
        if outcome.status == "changed":
            paths = [p for p in ours if any(touches(p, f) for f in outcome.flag.paths)]
            removed = [p for p, v in outcome.second.items() if v == REMOVED]  # a UB-04 item taken out: no value left
            paths += removed
            what = ("removed by the re-read (blank on the form)" if removed and len(removed) == len(outcome.second)
                    else "changed or removed by the re-read" if removed else "changed by the re-read")
            items.append(ReviewItem(READING_DOUBT, MEDIUM, f"{what}: the first reading was "
                                    + ", ".join(f"{p} = {v!r}" for p, v in outcome.first.items()),
                                    paths, {p: ours.get(p) for p in paths}))

    # 3. Where the independent reading disagrees: added to an item about the same value, or a new one
    for path, (_, theirs) in differ.items():
        item = next((i for i in items if _concerns(i, path)), None)
        if item is None:
            source = "the text layer" if evidence.kind == TEXT_LAYER else "a second reading"
            item = ReviewItem(READING_DOUBT, LOW, f"{source} disagrees", [path], {path: ours.get(path)})
            items.append(item)
        item.other[path] = theirs
        item.confidence = LOW  # a changed value the independent reading contradicts is no longer medium

    if not items and audited(claim_id, audit_rate):
        items.append(ReviewItem(AUDIT, HIGH, "random audit of an accepted claim: check every value",
                                sorted(ours), dict(ours)))

    confidence = {}
    for path in ours:
        levels = [i.confidence for i in items if i.kind != AUDIT and _concerns(i, path)]
        confidence[path] = LOW if LOW in levels else MEDIUM if MEDIUM in levels else HIGH
    return ClaimReview(REVIEW if items else ACCEPT, items, confidence)


def _within(path: str, whole: str) -> bool:
    """Whether `path` is the value `whole`, or a part of it: 'insured.id' is within 'insured.id' and 'insured'."""
    return path == whole or path.startswith((f"{whole}.", f"{whole}["))


def review_electronic_claim(claim: Cms1500Claim | Ub04Claim, flags: list[Flag], problems: list) -> ClaimReview:
    """Confidence for every value of a claim read from an 837 file (x12_reader.py), and the decision.

    `problems` are the file problems (x12_reader.FileProblem) of the claim and of its file. No
    re-read, no independent reading and no random audit: the file says what it says, and code read
    it. Every value is high unless a file problem or a check concerns it; then it is low. A file
    problem with no paths (the envelope, a file cut short) concerns every value. A failing check is
    a claim problem: the file really says this.
    """
    values, _, checks = _form(claim)
    ours = values(claim)
    items: list[ReviewItem] = []
    for problem in problems:
        paths = [p for p in ours if any(touches(p, f) for f in problem.paths)] if problem.paths else sorted(ours)
        paths = paths or problem.paths
        items.append(ReviewItem(FILE_PROBLEM, LOW, problem.reason, paths, {p: ours.get(p) for p in paths},
                                segments=[problem.segment] if problem.segment else []))
    blanked = [path for problem in problems for path in problem.paths]
    for flag in flags:
        # a value the reader left blank because of a file problem is reported already: not again as a blank box.
        # Only a problem about that value or a part of it: one about a whole part of the claim (all the service
        # lines, say) does not say why this value is blank.
        if flag.rule == "required" and any(_within(path, flag.paths[0]) for path in blanked):
            continue
        paths = [p for p in ours if any(touches(p, f) for f in flag.paths)] or flag.paths
        title = checks[flag.rule][0] if flag.rule in checks else "Value could not be read"
        items.append(ReviewItem(CLAIM_PROBLEM, LOW, f"{title}: {flag.message}", paths,
                                {p: ours.get(p) for p in paths}))
    confidence = {path: LOW if any(_concerns(item, path) for item in items) else HIGH for path in ours}
    return ClaimReview(REVIEW if items else ACCEPT, items, confidence)
