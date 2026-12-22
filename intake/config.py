"""Settings for the intake agent, kept in one place.

Every other module imports from here, so changing the model or a folder
means editing one line instead of hunting through the code.
"""

import csv
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

# =============================================================================
# 1. Folders
# =============================================================================
# The repo root: the folder above intake/.
REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = REPO_ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"                  # the claim documents
GROUND_TRUTH_DIR = DATA_DIR / "ground_truth"  # the answer keys
SPLITS_DIR = DATA_DIR / "splits"              # dev.txt / eval.txt
MANIFEST_PATH = DATA_DIR / "manifest.csv"     # one row per claim: form, difficulty, pages, ...

# Everything our scripts write goes here. It is git-ignored: outputs can be
# regenerated, and they would clutter the repo.
OUTPUT_DIR = REPO_ROOT / "outputs"

# =============================================================================
# 2. The models
# =============================================================================
# Claude Opus 5.5: Anthropic's current default model, and our default.
MODEL = "claude-opus-5-5"

# The input view and effort level the extractor uses by default. Chosen by
# model selection on the 50 dev CMS-1500 claims, digital and scanned or faxed
# (results/model_selection_dev.md): Opus 5.5 had the highest accuracy pooled over
# its runs; within it, the native PDF view read every value right in both of
# its runs (low and medium effort), including the scans and faxes, and low
# effort was the cheaper and faster ($0.061 and 7.6 s per claim). The page-image
# view was 7% cheaper but misread one value on a heavy fax (Z79.84 as 27984) in
# both of its runs; it re-renders pages at 144 dpi, below the fax's 204 dpi
# across the page.
# Text views (plain, layout) cannot read scans: they need a text layer.
DEFAULT_VIEW = "pdf"
DEFAULT_EFFORT = "low"

# The same choice for the UB-04, made by model selection on the 40 dev UB-04 claims
# (results/model_selection_ub04_dev.md), with its own prompts: Opus 5.5 again had
# the highest accuracy pooled over its runs (99.93%); within it, the page-image
# view at low effort was the most accurate (4,633 of 4,634 printed values right),
# at $0.094 and 9.2 s per claim. The four Opus runs had 1 to 5 values wrong.
UB04_VIEW = "image"
UB04_EFFORT = "low"

# The audit: the share of ACCEPTED claims sent to a person anyway, picked by a
# hash of the claim id (the same claim is always, or never, picked). It is how
# a live operation measures the errors that pass every safeguard. The dev
# measurements leave it out, and the final evaluation grades a claim that only
# the audit sent to a person as accepted.
AUDIT_RATE = 0.02

# Price per 1 million tokens (input, output), in US dollars (Anthropic price
# list, Dec 2026). Used only to report what each call cost. Check the pricing
# page if this project runs much later: https://www.anthropic.com/pricing
PRICES_PER_MTOK = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),  # for prompts up to 100K tokens (ours: ~10-20K)
}
MODELS = list(PRICES_PER_MTOK)

# The models that accept the API's server-side refusal fallback ("fallbacks").
# Claude Haiku 5.5 has none: the docs say not to send the parameter to it.
SERVER_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}

# The models a declined request can then be answered by, in the same call.
# Each attempt is billed at the prices of the model that ran it. A model in
# neither list is counted at UNKNOWN_PRICES_PER_MTOK: high, so that a cost
# limit errs on the safe side.
FALLBACK_PRICES_PER_MTOK = {
    "claude-opus-5": (5.00, 25.00),     # for claude-opus-5-5
    "claude-opus-4-8": (5.00, 25.00),   # for claude-opus-5-5
    "claude-sonnet-5": (2.00, 10.00),   # for claude-sonnet-5-5
}
UNKNOWN_PRICES_PER_MTOK = (10.00, 50.00)
# A cache read costs this share of the input price (0.1 on the models not
# listed); a cache write, 1.25 times it (5-minute cache). No request here asks
# for caching, but a fallback attempt reports its fallback credit as cache reads.
CACHE_READ_SHARE = {"claude-opus-5-5": 0.05, "claude-sonnet-5-5": 0.05}
CACHE_WRITE_SHARE = 1.25

# The default model's prices (compare_views.py uses these).
PRICE_PER_MTOK_INPUT, PRICE_PER_MTOK_OUTPUT = PRICES_PER_MTOK[MODEL]

# =============================================================================
# 3. Helpers for finding claims
# =============================================================================


# Claims that come through the front door (front_door.py) from any folder: claim id -> its file (the
# PDF the PDF route reads). Every other claim id is a dataset claim in PDF_DIR. Ids are kept with their
# case folded: ACCT and acct name the same folder on Windows.
_CLAIM_FILES: dict[str, Path] = {}
_CLAIM_FILES_LOCK = threading.Lock()


def pdf_path(claim_id: str) -> Path:
    """data/pdfs/claim_0006.pdf for 'claim_0006', or the file the front door gave this claim id."""
    return _CLAIM_FILES.get(claim_id.casefold()) or PDF_DIR / f"{claim_id}.pdf"


@contextmanager
def claim_file(claim_id: str, path: Path) -> Iterator[None]:
    """Inside this block, pdf_path(claim_id) is `path`: every step of the PDF route reads that file.
    One file at a time for a claim id, whatever its case: while it is in use, another is refused
    (ValueError)."""
    key = claim_id.casefold()
    with _CLAIM_FILES_LOCK:
        if key in _CLAIM_FILES:
            raise ValueError(f"claim id {claim_id!r} is in use: a file with this name is being processed")
        _CLAIM_FILES[key] = Path(path)
    try:
        yield
    finally:
        with _CLAIM_FILES_LOCK:
            del _CLAIM_FILES[key]


def ground_truth_path(claim_id: str) -> Path:
    """data/ground_truth/claim_0006.json for 'claim_0006'."""
    return GROUND_TRUTH_DIR / f"{claim_id}.json"


def dev_claim_ids() -> list[str]:
    """The claims used during development (data/splits/dev.txt).

    The eval claims (eval.txt) stay untouched until the final run: tuning
    prompts or settings on them would make the final score optimistic
    (test-set leakage).
    """
    lines = (SPLITS_DIR / "dev.txt").read_text().splitlines()
    return [line.strip() for line in lines if line.strip()]


def check_is_dev_claim(claim_id: str) -> None:
    """Stop with a clear message if someone passes an eval-split claim."""
    if claim_id not in dev_claim_ids():
        raise SystemExit(
            f"{claim_id} is not in the dev split. While developing, use only "
            f"claims listed in data/splits/dev.txt."
        )


def manifest() -> dict[str, dict]:
    """Every claim's row from data/manifest.csv, by claim id.

    Columns used by model selection: form_type, source (digital / scan / fax),
    degradation (none / mild / moderate / heavy), difficulty (easy /
    moderate / hard), page_count, n_service_lines, has_planted_issues (the
    claim contains known printed errors). All values are text, as read
    from the CSV.
    """
    with MANIFEST_PATH.open(newline="", encoding="utf-8") as f:
        return {row["claim_id"]: row for row in csv.DictReader(f)}


def dev_cms1500_claim_ids() -> list[str]:
    """The dev claims that are CMS-1500 forms, digital and scanned or faxed."""
    rows = manifest()
    return [c for c in dev_claim_ids() if rows[c]["form_type"] == "CMS-1500"]


def dev_ub04_claim_ids() -> list[str]:
    """The dev claims that are UB-04 forms, digital and scanned or faxed."""
    rows = manifest()
    return [c for c in dev_claim_ids() if rows[c]["form_type"] == "UB-04"]


def has_text_layer(claim_id: str) -> bool:
    """True for a digital PDF. Scanned and faxed claims are page images only."""
    return manifest()[claim_id]["source"] == "digital"
