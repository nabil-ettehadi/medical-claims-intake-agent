"""Step 1b: ask Claude the same questions about a claim, once per view.

Run from the repo root:
    python -m intake.step1_first_call --count-only      # free: token counts only
    python -m intake.step1_first_call                   # real calls (well under $1 for both claims)
    python -m intake.step1_first_call claim_0094 --views pdf image

What it does, for each claim:
  A. Counts the input tokens each view costs (the count_tokens endpoint is free).
  B. Sends each view + the same 7 questions to Claude, and prints the
     answers next to the answer key, with time and cost per call.

What to look for:
  - Which views get the checkboxes (sex, insurance type, relationship) right?
  - Which views find the total on page 2 of claim_0038?
  - How much more does an image or a PDF cost than plain text?
"""

import argparse
import base64
import json
import sys
import time

from intake.config import (
    MODEL,
    OUTPUT_DIR,
    PRICE_PER_MTOK_INPUT,
    check_is_dev_claim,
    ground_truth_path,
    pdf_path,
)
from intake.llm import cost_in_dollars, get_client
from intake.pdf_views import extract_text_pages, read_pdf_bytes, render_page_images
from intake.step1_views import DEFAULT_CLAIMS

ALL_VIEWS = ["plain", "layout", "image", "pdf"]

# =============================================================================
# 1. The prompt
# =============================================================================
# The system prompt sets the role and the ground rules; it is the same for
# every call. The questions go in the user message, after the claim itself
# (Anthropic recommends putting long documents BEFORE the question).

SYSTEM_PROMPT = """\
You read US medical insurance claim forms (CMS-1500).
Answer only from what is printed on the form. Do not guess or correct anything.
If a box is blank, answer BLANK."""

QUESTIONS = """\
Answer these questions about the claim above. Reply with exactly 7 numbered
lines, the answer only, no explanations.

1. Patient's name (box 2), as printed: LAST, FIRST, MIDDLE INITIAL
2. Patient's birth date (box 3), as YYYY-MM-DD
3. Patient's sex (box 3): M or F
4. Which insurance type is checked in box 1? (MEDICARE, MEDICAID, TRICARE,
   CHAMPVA, GROUP HEALTH PLAN, FECA BLK LUNG or OTHER)
5. Patient's relationship to insured (box 6): self, spouse, child or other
6. How many service lines (box 24) does the claim have, over all pages?
7. Total charge (box 28), as a number like 1234.56"""


def expected_answers(claim_id: str) -> list[str]:
    """The same 7 answers, taken from the answer key, for comparison."""
    fields = json.loads(ground_truth_path(claim_id).read_text())["fields"]
    name = fields["patient"]["name"]
    printed_name = ", ".join(
        part for part in (name["last"], name["first"], name["middle_initial"]) if part
    )
    return [
        printed_name,
        fields["patient"]["date_of_birth"],
        fields["patient"]["sex"],
        fields["insurance_type"],
        fields["patient"]["relationship_to_insured"],
        str(len(fields["service_lines"])),
        f"{fields['total_charge']:.2f}",
    ]


# =============================================================================
# 2. Building the message for each view
# =============================================================================
# A user message is a list of "content blocks". Text goes in a "text" block,
# a picture in an "image" block, a PDF in a "document" block. Binary files
# (PNG, PDF) are sent as base64: a way of writing bytes as plain letters so
# they fit inside JSON.


def to_base64(data: bytes) -> str:
    return base64.standard_b64encode(data).decode("ascii")


def build_content(claim_id: str, view: str) -> list[dict]:
    pdf = pdf_path(claim_id)

    if view in ("plain", "layout"):
        pages = extract_text_pages(pdf, mode=view)
        text = "\n\n".join(f"=== Page {i} ===\n{p}" for i, p in enumerate(pages, start=1))
        # XML-style tags tell the model clearly where the claim starts and ends.
        claim_blocks = [{"type": "text", "text": f"<claim>\n{text}\n</claim>"}]

    elif view == "image":
        claim_blocks = [
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": to_base64(png)},
            }
            for png in render_page_images(pdf)  # one image block per page
        ]

    elif view == "pdf":
        # Claude's PDF support: the API extracts the text AND an image of
        # every page, so the model gets both views at once.
        claim_blocks = [
            {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": to_base64(read_pdf_bytes(pdf)),
                },
            }
        ]

    else:
        raise ValueError(f"unknown view {view!r}")

    return claim_blocks + [{"type": "text", "text": QUESTIONS}]


# =============================================================================
# 3. Calling Claude
# =============================================================================


def count_input_tokens(client, content: list[dict]) -> int:
    """How many input tokens this request would cost. Free to call."""
    result = client.messages.count_tokens(
        model=MODEL,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
    )
    return result.input_tokens


def ask_claude(client, content: list[dict]):
    """One request to Claude. Returns (answer_text, response, seconds)."""
    start = time.perf_counter()
    response = client.beta.messages.create(
        model=MODEL,
        # The most tokens Claude may write (thinking + answer). Generous on
        # purpose: hitting the limit cuts the answer off mid-sentence.
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
        # Effort = how hard the model thinks (low/medium/high/xhigh/max).
        # Reading 7 boxes is easy, so "low" keeps it fast and cheap.
        output_config={"effort": "low"},
        # Safety net: if Claude's safety filters wrongly decline a request
        # (rare, but medical text can trigger it), the API retries on a
        # fallback model in the same call instead of failing. This needs the
        # beta endpoint (client.beta.messages) and the beta flag below.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    seconds = time.perf_counter() - start

    # Always check WHY the model stopped before using the answer.
    # "end_turn" is the only normal ending: the model finished its answer.
    # We test for the good case and flag EVERYTHING else, so a stop reason
    # we didn't think of (or one the API adds later) can't slip through.
    if response.stop_reason == "refusal":
        return "(the model declined to answer)", response, seconds
    if response.stop_reason != "end_turn":
        # e.g. "max_tokens" = the answer was cut off at the token limit.
        print(f"    WARNING: unexpected stop_reason {response.stop_reason!r}; "
              f"the answer below may be incomplete")

    # response.content is a list of blocks: "thinking" blocks (empty text by
    # default) and "text" blocks (the answer). We keep the text ones.
    answer = "".join(block.text for block in response.content if block.type == "text")
    return answer.strip(), response, seconds


# =============================================================================
# 4. Running the comparison
# =============================================================================


def run_claim(client, claim_id: str, views: list[str], count_only: bool) -> float:
    """Runs one claim through every view; returns the dollars spent."""
    print(f"\n{'=' * 78}\n{claim_id}\n{'=' * 78}")

    # --- A. Token counts (free) ---------------------------------------------
    contents = {view: build_content(claim_id, view) for view in views}
    print("\nInput tokens per view (claim + prompt), from the free count_tokens endpoint:")
    for view in views:
        tokens = count_input_tokens(client, contents[view])
        input_cost = tokens * PRICE_PER_MTOK_INPUT / 1_000_000
        print(f"    {view:<7} {tokens:>7,} tokens  (input cost ${input_cost:.4f})")
    if count_only:
        return 0.0

    # --- B. Real calls --------------------------------------------------------
    expected = expected_answers(claim_id)
    print("\nAnswer key:")
    for i, answer in enumerate(expected, start=1):
        print(f"    {i}. {answer}")

    out_dir = OUTPUT_DIR / "step1" / claim_id
    out_dir.mkdir(parents=True, exist_ok=True)
    spent = 0.0
    for view in views:
        answer, response, seconds = ask_claude(client, contents[view])
        cost = cost_in_dollars(response.usage)
        spent += cost
        print(
            f"\n--- view: {view}  |  {response.usage.input_tokens:,} in / "
            f"{response.usage.output_tokens:,} out tokens  |  {seconds:.1f} s  |  ${cost:.4f}"
        )
        for line in answer.splitlines():
            print(f"    {line}")
        # Keep the full response for later reading.
        (out_dir / f"answer_{view}.json").write_text(response.to_json(), encoding="utf-8")
    return spent


def main() -> None:
    # Windows terminals sometimes can't print every character; never crash on it.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("claims", nargs="*", default=DEFAULT_CLAIMS, help="dev claim ids")
    parser.add_argument("--views", nargs="+", default=ALL_VIEWS, choices=ALL_VIEWS)
    parser.add_argument("--count-only", action="store_true", help="only count tokens (free)")
    args = parser.parse_args()

    for claim_id in args.claims:
        check_is_dev_claim(claim_id)

    client = get_client()
    total = sum(run_claim(client, c, args.views, args.count_only) for c in args.claims)
    if not args.count_only:
        print(f"\nTotal spent on this run: ${total:.4f}")


if __name__ == "__main__":
    main()
