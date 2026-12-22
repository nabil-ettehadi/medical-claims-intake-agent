"""The extractor: one extraction call. One claim PDF in, one structured claim out.

The extraction of one claim, in four steps:

    1. CALL     send the claim (in the chosen view) + the raw schema to the LLM
    2. STOP?    check why the LLM stopped; anything but a normal end is a failure
    3. VALIDATE parse its JSON reply into RawCms1500Claim (values as printed)
    4. CONVERT  normalize.to_claim() -> Cms1500Claim (final formats) + problems

Every outcome, good or bad, comes back as an ExtractionResult, so a caller
running every dev claim (model selection) never crashes halfway: a failed claim
is recorded with its error, and the run goes on.

pipeline.py wraps this call in the agent's self-check loop: rule checks, one
blind re-read of the flagged boxes, and an independent second reading of every
value, before code decides whether a person must look at the claim.
"""

import time
from dataclasses import dataclass, field

from anthropic import transform_schema
from pydantic import ValidationError

from intake.config import DEFAULT_EFFORT, DEFAULT_VIEW, MODEL, SERVER_FALLBACK_MODELS, pdf_path
from intake.llm import cost_in_dollars
from intake.normalize import Problem, to_claim
from intake.pdf_views import content_blocks
from intake.raw_schema import RawCms1500Claim
from intake.schema import Cms1500Claim

# =============================================================================
# 1. The prompt
# =============================================================================
# The system prompt holds the ground rules that apply to every box. The
# box-by-box instructions are NOT here: they are the field descriptions in
# raw_schema.py, which travel with the request inside the schema.

SYSTEM_PROMPT = """\
You are a medical claims data-entry specialist. You read US CMS-1500 (02/12) \
claim forms and transcribe them into the output schema.

Rules:
- Copy every value exactly as printed. Do not correct, reformat, complete or \
guess anything. Some claims may contain errors: a value that looks wrong must \
still be recorded exactly as printed.
- A blank box is an empty string "".
- Read every page. On multi-page claims the service lines (box 24) continue on \
the next page, and the totals (box 28) are printed on the last page only.
- Each field's description in the output schema says which box to read."""

USER_INSTRUCTION = "Transcribe this claim."

# The raw schema in the form the API wants, computed once when the module is
# imported. transform_schema() adds "additionalProperties": false everywhere.
RAW_JSON_SCHEMA = transform_schema(RawCms1500Claim)

# =============================================================================
# 2. What the extractor returns
# =============================================================================


@dataclass
class ExtractionResult:
    claim_id: str
    view: str
    model: str = MODEL
    raw: RawCms1500Claim | None = None   # what the LLM read (as printed)
    claim: Cms1500Claim | None = None    # the final, normalized claim
    problems: list[Problem] = field(default_factory=list)  # values we couldn't convert
    error: str | None = None             # set when the whole extraction failed
    stop_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    seconds: float = 0.0                 # the API call alone
    total_seconds: float = 0.0           # the whole claim: prepare input + call + validate + convert
    response: object = None              # the full API response, kept for inspection

    @property
    def ok(self) -> bool:
        return self.claim is not None


# =============================================================================
# 3. The extractor
# =============================================================================


def extraction_request(
    claim_id: str, *, view: str = DEFAULT_VIEW, effort: str = DEFAULT_EFFORT, model: str = MODEL
) -> dict:
    """The keyword arguments of the extraction call for one claim, built without calling the API.

    Everything the LLM receives is decided here; the runners fingerprint
    this request (llm.request_fingerprint), so a saved result can be checked
    against the code that made it.
    """
    # Safety net: a wrongly declined request is retried on a
    # fallback model inside the same call. Only some models accept it
    # (Claude Haiku 5.5 doesn't), so it is added only for those.
    fallback = {}
    if model in SERVER_FALLBACK_MODELS:
        fallback = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

    content = content_blocks(pdf_path(claim_id), view) + [{"type": "text", "text": USER_INSTRUCTION}]
    return dict(
        model=model,
        max_tokens=16000,  # thinking + the JSON; a 13-line claim needs a few thousand
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
        output_config={
            # How hard the LLM thinks (low ... max). Chosen on the dev set:
            # see results/model_selection_dev.md.
            "effort": effort,
            # Structured outputs: the reply MUST be JSON matching this schema.
            # The API turns the schema into a grammar that constrains every
            # token the LLM writes, so the JSON can't be malformed.
            "format": {"type": "json_schema", "schema": RAW_JSON_SCHEMA},
        },
        **fallback,
    )


def extract_claim(
    client, claim_id: str, *, view: str = DEFAULT_VIEW, effort: str = DEFAULT_EFFORT, model: str = MODEL
) -> ExtractionResult:
    """Run one claim through the pipeline. Never raises for model-side failures."""
    result = ExtractionResult(claim_id=claim_id, view=view, model=model)
    claim_start = time.perf_counter()
    try:
        _extract(client, result, effort)
    finally:
        result.total_seconds = time.perf_counter() - claim_start
    return result


def _extract(client, result: ExtractionResult, effort: str) -> None:
    """The four steps, filling in `result` as they go."""
    # --- 1. CALL ----------------------------------------------------------
    request = extraction_request(result.claim_id, view=result.view, effort=effort, model=result.model)
    start = time.perf_counter()
    response = client.beta.messages.create(**request)
    result.seconds = time.perf_counter() - start
    result.response = response
    result.stop_reason = response.stop_reason
    result.input_tokens = response.usage.input_tokens
    result.output_tokens = response.usage.output_tokens
    result.cost = cost_in_dollars(response.usage, result.model)

    # --- 2. STOP? (only a normal end is a usable reply) --------------------
    # A cut-off ("max_tokens") or declined ("refusal") reply is not a usable
    # claim, even if part of the JSON came back.
    if response.stop_reason != "end_turn":
        result.error = f"the LLM stopped with stop_reason={response.stop_reason!r}"
        return

    # --- 3. VALIDATE -------------------------------------------------------
    # The reply's text blocks hold the JSON; thinking blocks are skipped.
    json_text = "".join(block.text for block in response.content if block.type == "text")
    try:
        result.raw = RawCms1500Claim.model_validate_json(json_text)
    except ValidationError as error:
        # Should not happen with structured outputs, but we never assume.
        result.error = f"reply does not match the raw schema: {error}"
        return

    # --- 4. CONVERT --------------------------------------------------------
    result.claim, result.problems = to_claim(result.raw)
