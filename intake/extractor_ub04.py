"""Building block 3c for the UB-04: the extractor. One claim PDF in, one structured UB-04 claim out.

The same four steps as extractor.py (the CMS-1500's), except that step 1 is two
calls: one schema with every UB-04 value is too large for the API
(raw_schema_ub04.py says why), so the claim is read once for its header boxes
and once for its service lines.

    1. CALL     send the claim + a raw schema, twice, side by side:
                  "header"  RawUb04Header  every box except the service lines
                  "lines"   RawUb04Lines   the service lines and their totals
    2. STOP?    check why each call stopped; anything but a normal end is a failure
    3. VALIDATE parse each reply into its raw schema (values as printed)
    4. CONVERT  normalize_ub04.to_ub04_claim() -> Ub04Claim (final formats) + problems

Both calls send the same system prompt and the same claim, in the same view,
with the same model and effort; only the instruction and the schema differ.
They run side by side, so a claim takes about as long as its slower call.

Every outcome of the LLM model, good or bad, comes back as a
Ub04ExtractionResult, as in extractor.py. A call that fails at the API
(network, overload) raises, as in extractor.py, for the whole claim: the Step 4
runner then retries the claim, both calls. The other call may have finished and
been paid for: the error carries the result so far as error.partial_result, so a
runner can count that cost.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import anthropic
from pydantic import ValidationError

from intake.config import DEFAULT_EFFORT, DEFAULT_VIEW, MODEL, SERVER_FALLBACK_MODELS, pdf_path
from intake.llm import cost_in_dollars
from intake.normalize import Problem
from intake.normalize_ub04 import to_ub04_claim
from intake.pdf_views import content_blocks
from intake.raw_schema_ub04 import RawUb04Claim, RawUb04Header, RawUb04Lines, api_schema
from intake.schema_ub04 import Ub04Claim

# =============================================================================
# 1. The prompts
# =============================================================================
# The system prompt holds the ground rules that apply to every box; the
# box-by-box instructions are the field descriptions in raw_schema_ub04.py,
# which travel with each request inside its schema.

SYSTEM_PROMPT = """\
You are a medical claims data-entry specialist. You read US UB-04 (CMS-1450) \
claim forms and transcribe them into the output schema.

Rules:
- Copy every value exactly as printed. Do not correct, reformat, complete or \
guess anything. Some claims may contain errors: a value that looks wrong must \
still be recorded exactly as printed.
- A blank box is an empty string "".
- Read every page. Every page repeats the same header boxes. The service lines \
(FL42 to FL48) continue on the next page, and the totals on line 23 are printed \
on the last page only.
- Each field's description in the output schema says which form locator (FL) to read."""

# Each call: its raw schema and its instruction.
CALLS = {
    "header": (RawUb04Header, "Transcribe the header boxes of this claim: every box except the service lines."),
    "lines": (RawUb04Lines, "Transcribe the service lines of this claim and the totals on line 23 of the last page."),
}

# The raw schemas in the form the API receives them, computed once when the module is imported.
RAW_JSON_SCHEMAS = {call: api_schema(model) for call, (model, _) in CALLS.items()}

# The API errors on which a runner stops (run_one in evals/step4_run_eval.py): the request or the key is
# wrong, so every claim would fail the same way. A runner retries any other API error.
STOPPING_ERRORS = (anthropic.BadRequestError, anthropic.AuthenticationError,
                   anthropic.PermissionDeniedError, anthropic.NotFoundError)

# =============================================================================
# 2. What the extractor returns
# =============================================================================


@dataclass
class CallResult:
    """One of the two calls."""

    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    cost: float
    seconds: float          # this call alone
    response: object        # the full API response, kept for inspection


@dataclass
class Ub04ExtractionResult:
    claim_id: str
    view: str
    model: str = MODEL
    raw: RawUb04Claim | None = None      # what the LLM model read (as printed), both replies
    claim: Ub04Claim | None = None       # the final, normalized claim
    problems: list[Problem] = field(default_factory=list)  # values we couldn't convert
    error: str | None = None             # set when the whole extraction failed
    calls: dict[str, CallResult] = field(default_factory=dict)  # "header", "lines"
    seconds: float = 0.0                 # the two API calls, side by side
    total_seconds: float = 0.0           # the whole claim: prepare input + calls + validate + convert

    @property
    def ok(self) -> bool:
        return self.claim is not None

    @property
    def input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.calls.values())

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls.values())

    @property
    def cost(self) -> float:
        return sum(c.cost for c in self.calls.values())

    @property
    def stop_reason(self) -> str | None:
        """'end_turn' when both calls ended normally, else each call's reason."""
        reasons = {call: c.stop_reason for call, c in self.calls.items()}
        if not reasons:
            return None
        if len(set(reasons.values())) == 1:
            return next(iter(reasons.values()))
        return ", ".join(f"{call}={reason}" for call, reason in reasons.items())


# =============================================================================
# 3. The extractor
# =============================================================================


def extraction_requests(
    claim_id: str, *, view: str = DEFAULT_VIEW, effort: str = DEFAULT_EFFORT, model: str = MODEL
) -> dict[str, dict]:
    """The keyword arguments of the two extraction calls for one claim, built without calling the API.

    Everything the LLM model receives is decided here; the runners fingerprint
    these requests (llm.request_fingerprint), so a saved result can be checked
    against the code that made it.
    """
    # The safety net from Step 1, as in extractor.py: only some models accept it.
    fallback = {}
    if model in SERVER_FALLBACK_MODELS:
        fallback = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

    claim = content_blocks(pdf_path(claim_id), view)
    return {
        call: dict(
            model=model,
            max_tokens=16000,  # thinking + the JSON; 41 service lines need a few thousand
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": claim + [{"type": "text", "text": instruction}]}],
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": RAW_JSON_SCHEMAS[call]}},
            **fallback,
        )
        for call, (_, instruction) in CALLS.items()
    }


def extract_ub04_claim(
    client, claim_id: str, *, view: str = DEFAULT_VIEW, effort: str = DEFAULT_EFFORT, model: str = MODEL
) -> Ub04ExtractionResult:
    """Run one UB-04 claim through the pipeline. Never raises for model-side failures."""
    result = Ub04ExtractionResult(claim_id=claim_id, view=view, model=model)
    claim_start = time.perf_counter()
    try:
        _extract(client, result, effort)
    finally:
        result.total_seconds = time.perf_counter() - claim_start
    return result


def _call(client, request: dict, model: str) -> CallResult:
    start = time.perf_counter()
    response = client.beta.messages.create(**request)
    return CallResult(
        stop_reason=response.stop_reason,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        cost=cost_in_dollars(response.usage, model),
        seconds=time.perf_counter() - start,
        response=response,
    )


def _extract(client, result: Ub04ExtractionResult, effort: str) -> None:
    """The four steps, filling in `result` as they go."""
    # --- 1. CALL: both at once ---------------------------------------------
    requests = extraction_requests(result.claim_id, view=result.view, effort=effort, model=result.model)
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        futures = {call: pool.submit(_call, client, request, result.model) for call, request in requests.items()}
    # Leaving the "with" block waits for both calls, so neither is still running here.
    result.seconds = time.perf_counter() - start
    failed = [future.exception() for future in futures.values() if future.exception() is not None]
    result.calls = {call: future.result() for call, future in futures.items() if future.exception() is None}
    if failed:
        # Both calls may have failed: raise the one that matters most, an error that stops a run
        # (or a bug in our code) before one a runner retries. sorted() keeps the order otherwise.
        error = sorted(failed, key=lambda e: isinstance(e, anthropic.APIError)
                       and not isinstance(e, STOPPING_ERRORS))[0]
        error.partial_result = result  # the call that finished was paid for
        raise error

    # --- 2. STOP? (the allowlist from Step 1) ------------------------------
    # A cut-off ("max_tokens") or declined ("refusal") reply is not usable,
    # even if part of the JSON came back.
    for call, outcome in result.calls.items():
        if outcome.stop_reason != "end_turn":
            result.error = f"the LLM model stopped the {call} call with stop_reason={outcome.stop_reason!r}"
            return

    # --- 3. VALIDATE -------------------------------------------------------
    # Each reply's text blocks hold its JSON; thinking blocks are skipped.
    parts = {}
    for call, outcome in result.calls.items():
        json_text = "".join(block.text for block in outcome.response.content if block.type == "text")
        try:
            parts[call] = CALLS[call][0].model_validate_json(json_text)
        except ValidationError as error:
            # Should not happen with structured outputs, but we never assume.
            result.error = f"the {call} reply does not match its raw schema: {error}"
            return
    result.raw = RawUb04Claim(header=parts["header"], lines=parts["lines"])

    # --- 4. CONVERT --------------------------------------------------------
    result.claim, result.problems = to_ub04_claim(result.raw)
