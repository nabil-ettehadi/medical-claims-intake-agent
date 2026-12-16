"""Tests for intake/extractor_ub04.py, with a fake client: no API calls.

The fake client answers each call with what a flawless reader would return for
that call's schema (the perfect reader of tests/test_normalize_ub04.py).
"""

import json
import threading
import time
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from intake.config import MODELS, SERVER_FALLBACK_MODELS
from intake.extractor_ub04 import CALLS, RAW_JSON_SCHEMAS, SYSTEM_PROMPT, extract_ub04_claim, extraction_requests
from intake.llm import cost_in_dollars
from intake.schema_ub04 import load_ub04_answer_key
from tests.test_normalize_ub04 import _fields, printed_as_on_form

CLAIM = "claim_0053"


def _call_of(request: dict) -> str:
    """Which of the two calls a request is, from its schema."""
    schema = request["output_config"]["format"]["schema"]
    return next(call for call, s in RAW_JSON_SCHEMAS.items() if s == schema)


def _api_error(kind, status: int):
    return kind("error", response=httpx2.Response(status, request=httpx2.Request("POST", "https://x")), body=None)


SERVER_ERROR = (anthropic.InternalServerError, 500)  # a runner retries it
BAD_REQUEST = (anthropic.BadRequestError, 400)       # a runner stops on it


class FakeClient:
    """Answers like the API: the right JSON for each call; optionally a bad stop, a bad reply, or an
    API error for a call."""

    def __init__(self, claim_id=CLAIM, stop_reasons=None, replies=None, fail=None, barrier=None, delay=0.0):
        raw = printed_as_on_form(_fields(claim_id))
        self.replies = {"header": raw.header.model_dump_json(), "lines": raw.lines.model_dump_json(), **(replies or {})}
        self.stop_reasons = stop_reasons or {}
        self.fail = fail or {}      # call -> (error class, status): that call fails at the API
        self.barrier = barrier      # makes each call wait until the other has started
        self.delay = delay          # seconds each successful call takes
        self.requests = []
        self.finished = []          # the calls that returned, in the order they returned
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **request):
        call = _call_of(request)
        self.requests.append(request)
        if self.barrier:
            self.barrier.wait()  # raises BrokenBarrierError if the other call never starts alongside
        if call in self.fail:
            raise _api_error(*self.fail[call])
        time.sleep(self.delay)
        tokens = {"header": (9_000, 700), "lines": (5_000, 900)}[call]
        self.finished.append(call)
        return SimpleNamespace(
            model=request["model"], stop_reason=self.stop_reasons.get(call, "end_turn"),
            usage=SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1]),
            content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=self.replies[call])],
        )


# =============================================================================
# The requests
# =============================================================================


@pytest.mark.parametrize("model", MODELS)
def test_the_two_requests_differ_only_in_schema_and_instruction(model):
    requests = extraction_requests(CLAIM, view="pdf", effort="low", model=model)
    assert list(requests) == ["header", "lines"]
    header, lines = requests["header"], requests["lines"]
    for request in (header, lines):
        assert request["model"] == model and request["system"] == SYSTEM_PROMPT
        assert request["output_config"]["effort"] == "low"
        assert ("fallbacks" in request) == (model in SERVER_FALLBACK_MODELS)
    assert header["messages"][0]["content"][:-1] == lines["messages"][0]["content"][:-1]  # the same claim
    assert header["output_config"]["format"]["schema"] == RAW_JSON_SCHEMAS["header"]
    assert lines["output_config"]["format"]["schema"] == RAW_JSON_SCHEMAS["lines"]
    assert [r["messages"][0]["content"][-1]["text"] for r in (header, lines)] == [CALLS[c][1] for c in CALLS]
    same = {k for k in header if k not in ("messages", "output_config")}
    assert all(header[k] == lines[k] for k in same)


def test_the_schemas_sent_hold_no_ref():
    assert "$ref" not in json.dumps(RAW_JSON_SCHEMAS)


# =============================================================================
# The extraction
# =============================================================================


def test_a_flawless_reading_gives_back_the_answer_key():
    result = extract_ub04_claim(FakeClient(), CLAIM, model="claude-opus-5-5")
    assert result.ok and result.error is None and result.problems == []
    assert result.claim.model_dump() == load_ub04_answer_key(CLAIM).model_dump()
    assert result.stop_reason == "end_turn"
    assert (result.input_tokens, result.output_tokens) == (14_000, 1_600)
    usage = SimpleNamespace(input_tokens=14_000, output_tokens=1_600)
    assert result.cost == pytest.approx(cost_in_dollars(usage, "claude-opus-5-5"))


def test_the_two_calls_run_side_by_side():
    result = extract_ub04_claim(FakeClient(barrier=threading.Barrier(2, timeout=5)), CLAIM)
    assert result.ok


@pytest.mark.parametrize("call", ["header", "lines"])
def test_a_cut_off_call_fails_the_claim_and_both_calls_are_paid_for(call):
    result = extract_ub04_claim(FakeClient(stop_reasons={call: "max_tokens"}), CLAIM)
    assert not result.ok and call in result.error and "max_tokens" in result.error
    assert set(result.calls) == {"header", "lines"} and result.input_tokens == 14_000
    assert result.stop_reason == ", ".join(
        f"{c}={'max_tokens' if c == call else 'end_turn'}" for c in ("header", "lines"))


@pytest.mark.parametrize("call", ["header", "lines"])
def test_a_reply_that_does_not_fit_its_schema_fails_the_claim(call):
    result = extract_ub04_claim(FakeClient(replies={call: '{"invented": ""}'}), CLAIM)
    assert not result.ok and result.raw is None
    assert result.error.startswith(f"the {call} reply does not match its raw schema")


@pytest.mark.parametrize("call", ["header", "lines"])
def test_an_api_error_in_either_call_raises_after_the_other_call_finished(call):
    other = "lines" if call == "header" else "header"
    client = FakeClient(fail={call: SERVER_ERROR}, delay=0.3)  # the failing call fails at once
    with pytest.raises(anthropic.InternalServerError) as raised:
        extract_ub04_claim(client, CLAIM, model="claude-opus-5-5")
    assert client.finished == [other]  # the other call was not left running unseen
    paid = raised.value.partial_result.calls  # and its cost is not lost
    assert list(paid) == [other] and paid[other].cost > 0 and paid[other].input_tokens > 0


@pytest.mark.parametrize("stopping_call", ["header", "lines"])
def test_when_both_calls_fail_the_error_that_stops_a_run_is_raised(stopping_call):
    retried_call = "lines" if stopping_call == "header" else "header"
    client = FakeClient(fail={stopping_call: BAD_REQUEST, retried_call: SERVER_ERROR})
    with pytest.raises(anthropic.BadRequestError) as raised:
        extract_ub04_claim(client, CLAIM)
    assert raised.value.partial_result.calls == {}
