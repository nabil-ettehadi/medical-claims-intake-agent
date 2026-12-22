"""Fake clients for dry runs of the final evaluation (evals/final_eval.py). No API call.

Each one answers the requests of ONE claim (final_eval.run asks connect(claim_id) for a client), with
real SDK reply objects (BetaMessage), so its replies go through the same code as real ones: saved by
the reply store, read back, decided.

    ReaderFake   answers as if it read the claim as printed (a perfect reader), or as the raw claims
                 it is given (a faulty reader); a request it does not expect stops the run
    ReplayFake   answers with the replies saved on the dev runs of the chosen setups
    BlankFake    answers every question blank, whatever it is asked; it reads no answer key
"""

import base64
import io
import json
import threading
from pathlib import Path

from anthropic.types.beta import BetaMessage
from PIL import Image

from intake import extractor, extractor_ub04, reread, reread_ub04, verify, verify_ub04
from intake.checks import run_checks
from intake.checks_ub04 import run_ub04_checks
from intake.config import (DEFAULT_EFFORT, DEFAULT_VIEW, MODEL, OUTPUT_DIR, UB04_EFFORT, UB04_VIEW, manifest,
                           pdf_path)
from intake.crops import is_scanned
from intake.forms import CMS1500
from intake.llm import request_fingerprint
from intake.normalize import to_claim
from intake.normalize_ub04 import to_ub04_claim
from intake.raw_schema import RawCms1500Claim
from intake.raw_schema_ub04 import RawUb04Claim
from tests import test_reread, test_reread_ub04


def message(text: str, model: str = MODEL, input_tokens: int = 2_000, output_tokens: int = 300,
            stop_reason: str = "end_turn") -> BetaMessage:
    """A reply of the LLM, as the SDK returns it."""
    return BetaMessage.model_validate({
        "id": "msg_fake", "type": "message", "role": "assistant", "model": model,
        "content": [{"type": "text", "text": text}], "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens}})


def printed(claim_id: str) -> dict:
    """The claim exactly as printed on the form, in the raw format of its form."""
    form = manifest()[claim_id]["form_type"]
    return (test_reread if form == CMS1500 else test_reread_ub04).printed(claim_id)


class _Fake:
    def __init__(self, claim_id: str):
        self.claim_id = claim_id
        self.form = manifest()[claim_id]["form_type"]
        self.beta = self.messages = self
        self.requests: list[dict] = []
        self.lock = threading.Lock()  # the two UB-04 extraction calls come side by side


class ReaderFake(_Fake):
    """Answers like a reader that read `first` (the first reading), `again` (the re-read of the flagged
    boxes) and `second` (the second reading of a scan): raw claims, each the claim as printed unless
    given. Its answers to the re-read and the second reading are built with the tests' own
    truthful_answers, from the plans the agent's code makes; any other request stops the run."""

    def __init__(self, claim_id: str, *, first: dict | None = None, again: dict | None = None,
                 second: dict | None = None, tokens: tuple[int, int] = (2_000, 300)):
        super().__init__(claim_id)
        truth = printed(claim_id)
        self.first, self.again, self.second = first or truth, again or truth, second or truth
        self.tokens = tokens
        self._answers: dict[str, str] | None = None

    def answers(self) -> dict[str, str]:
        """Request fingerprint -> the reply text, for every request the agent may send for this claim."""
        with self.lock:
            if self._answers is None:
                self._answers = self._cms1500() if self.form == CMS1500 else self._ub04()
            return self._answers

    def _cms1500(self) -> dict[str, str]:
        c = self.claim_id
        table = {request_fingerprint([extractor.extraction_request(c, view=DEFAULT_VIEW, effort=DEFAULT_EFFORT,
                                                                   model=MODEL)]): json.dumps(self.first)}
        first = RawCms1500Claim.model_validate(self.first)
        flags = run_checks(*to_claim(first))
        if flags:
            plan = reread.plan_reread(c, flags, first.model_dump(), model=MODEL, effort=DEFAULT_EFFORT)
            table[request_fingerprint([plan.request])] = json.dumps(test_reread.truthful_answers(plan, self.again))
        if is_scanned(pdf_path(c)):
            for plan in verify.plan_second_reading(c, model=MODEL, effort=DEFAULT_EFFORT):
                table[request_fingerprint([plan.request])] = json.dumps(
                    test_reread.truthful_answers(plan, self.second))
        return table

    def _ub04(self) -> dict[str, str]:
        c = self.claim_id
        requests = extractor_ub04.extraction_requests(c, view=UB04_VIEW, effort=UB04_EFFORT, model=MODEL)
        table = {request_fingerprint([requests[part]]): json.dumps(self.first[part]) for part in ("header", "lines")}
        first = RawUb04Claim.model_validate(self.first)
        flags = run_ub04_checks(*to_ub04_claim(first))
        if flags:
            plan = reread_ub04.plan_reread(c, flags, first.model_dump(), model=MODEL, effort=UB04_EFFORT)
            table[request_fingerprint([plan.request])] = json.dumps(
                test_reread_ub04.truthful_answers(plan, reread_ub04.filled_raw(self.again)))
        if is_scanned(pdf_path(c)):
            for plan in verify_ub04.plan_second_reading(c, model=MODEL, effort=UB04_EFFORT):
                table[request_fingerprint([plan.request])] = json.dumps(
                    test_reread_ub04.truthful_answers(plan, self.second))
        return table

    def create(self, **request):
        key = request_fingerprint([request])
        table = self.answers()
        with self.lock:
            self.requests.append(request)
        if key not in table:
            raise AssertionError(f"{self.claim_id}: the agent sent a request the fake reader did not expect")
        return message(table[key], request["model"], *self.tokens)


# The saved dev runs of the chosen setups (see final_eval.DEV_RUNS).
DEV_FIRST_READINGS = {CMS1500: OUTPUT_DIR / "model_selection" / "opus_pdf_low",
                      "UB-04": OUTPUT_DIR / "model_selection_ub04" / "opus_image_low"}
DEV_REREADS = {CMS1500: OUTPUT_DIR / "reread_eval" / "rereads" / "opus_pdf_low",
               "UB-04": OUTPUT_DIR / "reread_eval_ub04" / "rereads" / "opus_image_low"}
DEV_SECOND_READINGS = {CMS1500: OUTPUT_DIR / "review_eval" / "second_readings",
                       "UB-04": OUTPUT_DIR / "review_eval_ub04" / "second_readings"}


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


class ReplayFake(_Fake):
    """Answers with what the LLM answered on the dev runs of the chosen setups, in the order the
    pipeline asks: the first reading (model selection), the re-read of the flagged boxes (the re-read
    evaluation), then the second reading of a scan (the review evaluation). A request whose questions are not
    the ones the saved answer answers stops the run."""

    def __init__(self, claim_id: str):
        super().__init__(claim_id)
        self.first = _load(DEV_FIRST_READINGS[self.form] / "responses" / f"{claim_id}.json")
        self.again = _load(DEV_REREADS[self.form] / f"{claim_id}.json")
        if self.form == CMS1500:
            self.second = _load(DEV_SECOND_READINGS[self.form] / f"{claim_id}.json")
        else:
            self.second = _load(DEV_SECOND_READINGS[self.form] / f"{claim_id}.responses.json")
        self.again_used, self.second_used = False, 0

    def _answer(self, saved: dict, answers: dict, request: dict, tokens: bool) -> BetaMessage:
        asked = set(request["output_config"]["format"]["schema"]["properties"])
        if set(answers) != asked:
            raise AssertionError(f"{self.claim_id}: the saved answers do not answer the questions asked")
        return message(json.dumps(answers), saved["served_model"], saved["input_tokens"] if tokens else 0,
                       saved["output_tokens"] if tokens else 0)

    def create(self, **request):
        with self.lock:
            self.requests.append(request)
            if request["system"] == extractor.SYSTEM_PROMPT:
                return BetaMessage.model_validate(self.first)
            if request["system"] == extractor_ub04.SYSTEM_PROMPT:
                instruction = request["messages"][0]["content"][-1]["text"]
                [part] = [p for p, (_, text) in extractor_ub04.CALLS.items() if text == instruction]
                return BetaMessage.model_validate(self.first[part])
            if not self.again_used and self.again is not None:  # the re-read comes before the second reading
                self.again_used = True
                return self._answer(self.again, self.again["answers"], request, tokens=True)
            k, self.second_used = self.second_used, self.second_used + 1
            if self.form == CMS1500:  # the answers, with the tokens of all the requests on the first one
                return self._answer(self.second, self.second["answers"][k], request, tokens=k == 0)
            return BetaMessage.model_validate(self.second[k])  # the UB-04's replies were saved whole


def blank(schema: dict, defs: dict):
    """The blankest value a JSON schema allows: "" for text and choices that allow it, [] for lists."""
    if "$ref" in schema:
        return blank(defs[schema["$ref"].split("/")[-1]], defs)
    if "anyOf" in schema:
        return blank(schema["anyOf"][0], defs)
    if "enum" in schema:
        return "" if "" in schema["enum"] else schema["enum"][0]
    kind = schema.get("type")
    if kind == "object":
        return {name: blank(sub, defs) for name, sub in schema.get("properties", {}).items()}
    if kind == "array":
        return [blank(schema["items"], defs)] * schema.get("minItems", 0)
    return {"string": "", "integer": 0, "number": 0, "boolean": False, "null": None}.get(kind, "")


class BlankFake(_Fake):
    """Answers every request blank: the first reading finds nothing, so every check fails and the re-read
    asks about every box it can. The largest requests the agent can make for a claim. It records the
    size of each request it gets (pictures, bytes)."""

    def __init__(self, claim_id: str):
        super().__init__(claim_id)
        self.sizes: list[dict] = []

    def create(self, **request):
        schema = request["output_config"]["format"]["schema"]
        images = [block for message_ in request["messages"] for block in message_["content"]
                  if isinstance(block, dict) and block.get("type") == "image"]
        documents = [block for message_ in request["messages"] for block in message_["content"]
                     if isinstance(block, dict) and block.get("type") == "document"]
        sides = [Image.open(io.BytesIO(base64.b64decode(b["source"]["data"]))).size for b in images]
        with self.lock:
            self.requests.append(request)
            self.sizes.append({"system": request["system"][:60], "images": len(images), "documents": len(documents),
                               "image sizes": sides, "bytes": len(json.dumps(request))})
        return message(json.dumps(blank(schema, schema.get("$defs", {}))), request["model"])
