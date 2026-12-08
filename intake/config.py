"""Settings for the intake agent, kept in one place.

Every other module imports from here, so changing the model or a folder
means editing one line instead of hunting through the code.
"""

from pathlib import Path

# =============================================================================
# 1. Folders
# =============================================================================
# Path(__file__) is this file; .parent is intake/; .parent again is the repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = REPO_ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"                  # the claim documents
GROUND_TRUTH_DIR = DATA_DIR / "ground_truth"  # the answer keys
SPLITS_DIR = DATA_DIR / "splits"              # dev.txt / eval.txt

# Everything our scripts write goes here. It is git-ignored: outputs can be
# regenerated, and they would clutter the repo.
OUTPUT_DIR = REPO_ROOT / "outputs"

# =============================================================================
# 2. The model
# =============================================================================
# Claude Opus 5.5: Anthropic's current default model.
MODEL = "claude-opus-5-5"

# Price per 1 million tokens, in US dollars (Anthropic price list, Dec 2026).
# Used only to report what each run cost. Check the pricing page if this
# project runs much later: https://www.anthropic.com/pricing
PRICE_PER_MTOK_INPUT = 4.00
PRICE_PER_MTOK_OUTPUT = 20.00

# =============================================================================
# 3. Helpers for finding claims
# =============================================================================


def pdf_path(claim_id: str) -> Path:
    """data/pdfs/claim_0006.pdf for 'claim_0006'."""
    return PDF_DIR / f"{claim_id}.pdf"


def ground_truth_path(claim_id: str) -> Path:
    """data/ground_truth/claim_0006.json for 'claim_0006'."""
    return GROUND_TRUTH_DIR / f"{claim_id}.json"


def dev_claim_ids() -> list[str]:
    """The 60 claims we are allowed to look at while developing.

    The other 140 (eval.txt) stay untouched until the final run. If we
    tuned our prompts while looking at them, the final score would be
    too optimistic: we would be grading ourselves on questions we had
    already seen.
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
