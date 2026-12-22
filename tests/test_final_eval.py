"""Tests for the final evaluation runner (evals/final_eval.py). No API call: fake clients
(tests/fake_readers.py) answer like a perfect reader, a faulty one, or not at all.

What must hold before a paid run: the eval sends exactly the requests chosen on dev; every reply is
saved and never paid twice; a failed call loses nothing; a rejected request stops the run; the
spending limit stops new claims; a run never mixes setups or code; and grading counts a silent error
as silent, with the random audit set aside.
"""

import json

import anthropic
import httpx2
import pytest
from anthropic._models import construct_type
from anthropic.types.beta import BetaMessage

from evals import final_eval, x12_run_dev
from intake.checks import Flag, run_checks
from intake.checks_ub04 import run_ub04_checks
from intake.config import AUDIT_RATE, MODEL, REPO_ROOT, dev_claim_ids, manifest
from intake.forms import CMS1500, UB04
from intake.review import ACCEPT, AUDIT, CLAIM_PROBLEM, READING_DOUBT, REVIEW
from intake.schema import load_answer_key
from intake.schema_ub04 import load_ub04_answer_key
from tests.fake_readers import ReaderFake, message, printed
from tests.pictures import measured_pictures
from tests.test_setups import PROMPTS, EXTRACTION_REQUESTS, REREAD_REQUEST, SECOND_READING_REQUEST

ROWS = manifest()
URL = "https://api.anthropic.com/v1/messages"


def dev_claim(form: str, capture: str, printed_error: bool = False, skip: int = 0) -> str:
    """A dev claim of a group, with or without an error printed on it that a check can see."""
    found = []
    for claim_id in dev_claim_ids():
        if final_eval.group_of(claim_id, ROWS) != (form, capture):
            continue
        key = load_answer_key(claim_id) if form == CMS1500 else load_ub04_answer_key(claim_id)
        if bool((run_checks if form == CMS1500 else run_ub04_checks)(key)) == printed_error:
            found.append(claim_id)
    return found[skip]


CMS_DIGITAL, CMS_SCAN = dev_claim(CMS1500, "digital"), dev_claim(CMS1500, "scan")
UB_DIGITAL, UB_SCAN = dev_claim(UB04, "digital"), dev_claim(UB04, "scan")
CMS_PRINTED_ERROR = dev_claim(CMS1500, "digital", printed_error=True)


@pytest.fixture(scope="module")
def real_setup():
    return final_eval.setup()


@pytest.fixture(autouse=True)
def quick_setup(monkeypatch, real_setup):
    """setup() fingerprints every request builder (about 5 s): computed once for this file."""
    monkeypatch.setattr(final_eval, "setup", lambda: dict(real_setup))


def run(claim_ids, folder, fake=ReaderFake, **kwargs):
    kwargs.setdefault("require_committed", False)
    return final_eval.run(claim_ids, folder, fake, **kwargs)


def records(folder):
    return final_eval.load_records(folder)


def graded(folder, claim_ids):
    replies = {r["request"]: r for r in final_eval.ReplyStore(folder / "replies").replies()}
    return {c: final_eval.grade(r, replies, ROWS) for c, r in records(folder).items() if c in claim_ids}


def change_last(text: str) -> str:
    """The value with its last character misread (a digit for a digit, a letter for a letter)."""
    last = text[-1]
    new = str((int(last) + 1) % 10) if last.isdigit() else ("B" if last == "A" else "A")
    return text[:-1] + new


# =============================================================================
# 1. The claims and the setup
# =============================================================================


def test_the_eval_claims_are_the_held_out_split():
    claim_ids = final_eval.eval_claim_ids()
    assert len(claim_ids) == len(set(claim_ids)) == 210
    assert not set(claim_ids) & set(dev_claim_ids())
    assert all(ROWS[c]["split"] == "eval" for c in claim_ids)


def test_the_pilot_is_the_first_three_claims_of_each_group():
    claim_ids = final_eval.eval_claim_ids()
    pilot = final_eval.pilot_ids(claim_ids)
    assert len(pilot) == 12
    for group in final_eval.GROUPS:
        in_group = [c for c in claim_ids if final_eval.group_of(c, ROWS) == group]
        assert [c for c in pilot if c in in_group] == in_group[:3]


def test_the_run_takes_every_cms1500_claim_before_the_ub04_claims_in_list_order():
    claim_ids = final_eval.eval_claim_ids()
    order = final_eval.run_order(claim_ids)
    assert sorted(order) == sorted(claim_ids)
    forms = [ROWS[c]["form_type"] for c in order]
    assert forms == sorted(forms, key=[CMS1500, UB04].index)
    for form in (CMS1500, UB04):
        assert [c for c in order if ROWS[c]["form_type"] == form] == \
               [c for c in claim_ids if ROWS[c]["form_type"] == form]


# The UB-04 requests the dev runs of the chosen setup were made with (outputs/model_selection_ub04/opus_image_low,
# reread_eval_ub04, review_eval_ub04: their settings.json record exactly these, checked 2026-12-17).
UB04_FINGERPRINTS = {
    "extraction prompt_fingerprint": "1a8ad947a046", "extraction request_fingerprint": "8159dc28a69b",
    "re-read prompt_fingerprint": "1189ddb2a15c", "re-read request_fingerprint": "344c2062c461",
    "second reading prompt_fingerprint": "1189ddb2a15c", "second reading request_fingerprint": "4cf805b60b0b",
}


def test_the_eval_sends_the_requests_of_the_setups_chosen_on_dev(real_setup):
    s = real_setup
    assert s[f"{CMS1500} extraction request_fingerprint"] == EXTRACTION_REQUESTS[(MODEL, "pdf", "low")]
    assert s[f"{CMS1500} extraction prompt_fingerprint"] == PROMPTS["extractor"]
    assert s[f"{CMS1500} re-read prompt_fingerprint"] == s[f"{CMS1500} second reading prompt_fingerprint"] \
        == PROMPTS["reread"]
    prompts = {key: value for key, value in UB04_FINGERPRINTS.items() if key.endswith(" prompt_fingerprint")}
    assert {key: s[f"{UB04} {key}"] for key in prompts} == prompts
    for form, view in ((CMS1500, "pdf"), (UB04, "image")):
        assert (s[f"{form} extraction model"], s[f"{form} extraction view"], s[f"{form} extraction effort"]) == \
               (MODEL, view, "low")
        assert s[f"{form} re-read effort"] == s[f"{form} second reading effort"] == "low"
    assert s["audit_rate"] == AUDIT_RATE


@measured_pictures
def test_the_eval_sends_the_page_pictures_of_the_setups_chosen_on_dev(real_setup):
    """The requests with page pictures: the CMS-1500 re-read and second reading, and every UB-04 request."""
    s = real_setup
    assert s[f"{CMS1500} re-read request_fingerprint"] == REREAD_REQUEST
    assert s[f"{CMS1500} second reading request_fingerprint"] == SECOND_READING_REQUEST
    assert {key: s[f"{UB04} {key}"] for key in UB04_FINGERPRINTS} == UB04_FINGERPRINTS


# =============================================================================
# 2. Running: saved replies, failures, the spending limit, setups and code
# =============================================================================


def test_a_perfect_reader_gets_every_value_right_and_only_printed_errors_go_to_a_person(tmp_path):
    claim_ids = [CMS_DIGITAL, CMS_SCAN, UB_DIGITAL, UB_SCAN, CMS_PRINTED_ERROR]
    assert run(claim_ids, tmp_path) == {final_eval.SAVED: 5}
    grades = graded(tmp_path, claim_ids)
    assert all(not g["wrong"] and g["right_form"] for g in grades.values())
    assert {c: g["decision"] for c, g in grades.items()} == {**dict.fromkeys(claim_ids[:4], ACCEPT),
                                                             CMS_PRINTED_ERROR: REVIEW}
    assert {i["kind"] for i in grades[CMS_PRINTED_ERROR]["output"]["review_items"]} == {CLAIM_PROBLEM}
    lines, met = final_eval.report_lines(tmp_path, claim_ids, "Dry run", x12=None)
    assert met and "**All met.**" in lines


def test_every_reply_is_saved_and_a_claim_run_again_pays_nothing(tmp_path):
    fakes = []

    def connect(claim_id):
        fakes.append(ReaderFake(claim_id))
        return fakes[-1]

    run([CMS_SCAN], tmp_path, connect)
    first = records(tmp_path)[CMS_SCAN]
    asked = len(fakes[0].requests)
    assert asked >= 2 and first["paid_now"] == len(first["replies"]) == asked
    spent = final_eval.ReplyStore(tmp_path / "replies").spent
    (tmp_path / "claims" / f"{CMS_SCAN}.json").unlink()
    run([CMS_SCAN], tmp_path, connect)
    again = records(tmp_path)[CMS_SCAN]
    assert len(fakes[1].requests) == 0 and again["paid_now"] == 0       # every reply came from the store
    assert again["output"] == first["output"]                           # decided exactly as the first time
    assert final_eval.ReplyStore(tmp_path / "replies").spent == spent  # nothing paid twice


class FailingFake(ReaderFake):
    """A reader whose `at`-th request fails with `error`."""

    def __init__(self, claim_id, error, at=1):
        super().__init__(claim_id)
        self.error, self.at, self.calls = error, at, 0

    def create(self, **request):
        self.calls += 1
        if self.calls == self.at:
            raise self.error
        return super().create(**request)


def test_a_claim_whose_call_fails_is_not_saved_and_later_pays_only_for_what_is_missing(tmp_path):
    error = anthropic.APIConnectionError(request=httpx2.Request("POST", URL))
    outcome = run([CMS_SCAN], tmp_path, lambda c: FailingFake(c, error, at=2))  # the second reading fails
    assert outcome == {final_eval.API_ERROR: 1} and not records(tmp_path)
    assert [(e["claim_id"], e["outcome"], e["error"]) for e in logged(tmp_path)] == \
           [(CMS_SCAN, final_eval.API_ERROR, "APIConnectionError")]
    assert len(final_eval.ReplyStore(tmp_path / "replies").replies()) == 1  # the first reading was saved

    fakes = []
    run([CMS_SCAN], tmp_path, lambda c: fakes.append(ReaderFake(c)) or fakes[-1])
    record = records(tmp_path)[CMS_SCAN]
    assert record["paid_now"] == len(record["replies"]) - 1  # the first reading was not paid again
    assert len(fakes[0].requests) == len(record["replies"]) - 1


def logged(folder):
    return [json.loads(line) for line in (folder / "errors.jsonl").read_text().splitlines()]


def api_error(error_class, status):
    return error_class("rejected", response=httpx2.Response(status, request=httpx2.Request("POST", URL)), body=None)


@pytest.mark.parametrize("status, error_class", [(401, anthropic.AuthenticationError),
                                                 (402, anthropic.PaymentRequiredError),
                                                 (403, anthropic.PermissionDeniedError)])
def test_a_wrong_key_or_account_stops_the_run_at_once(tmp_path, status, error_class):
    error = api_error(error_class, status)
    with pytest.raises(error_class):
        run([CMS_DIGITAL, UB_DIGITAL], tmp_path, lambda c: FailingFake(c, error), workers=1)
    assert not records(tmp_path)


def test_a_rejected_request_leaves_its_claim_for_later_and_two_stop_the_run(tmp_path):
    claim_ids = [CMS_DIGITAL, UB_DIGITAL, CMS_SCAN, UB_SCAN]
    reject = {CMS_DIGITAL, CMS_SCAN}
    connect = lambda c: FailingFake(c, api_error(anthropic.BadRequestError, 400)) if c in reject else ReaderFake(c)  # noqa: E731
    outcome = run(claim_ids, tmp_path, connect, workers=1)
    assert outcome == {final_eval.REJECTED: 2, final_eval.SAVED: 1, final_eval.NOT_STARTED: 1}
    assert list(records(tmp_path)) == [UB_DIGITAL]
    assert [(e["claim_id"], e["outcome"]) for e in logged(tmp_path)] == \
           [(CMS_DIGITAL, final_eval.REJECTED), (CMS_SCAN, final_eval.REJECTED)]
    assert run(claim_ids, tmp_path, ReaderFake) == {final_eval.SAVED: 3}  # the next run takes the others


class CrashingFake(ReaderFake):
    """A reader whose first reply makes the agent's code crash after it was paid (it has no content)."""

    def create(self, **request):
        response = super().create(**request)
        return construct_type(type_=BetaMessage, value={**json.loads(response.to_json()), "content": None})


@pytest.mark.filterwarnings("ignore::UserWarning")  # pydantic warns when it writes the reply with no content
def test_a_crash_is_logged_the_run_goes_on_and_two_stop_it(tmp_path):
    claim_ids = [CMS_DIGITAL, UB_DIGITAL, CMS_SCAN, UB_SCAN]
    crash = {CMS_DIGITAL, CMS_SCAN}
    outcome = run(claim_ids, tmp_path, lambda c: CrashingFake(c) if c in crash else ReaderFake(c), workers=1)
    assert outcome == {final_eval.CRASHED: 2, final_eval.SAVED: 1, final_eval.NOT_STARTED: 1}
    assert list(records(tmp_path)) == [UB_DIGITAL]
    entries = logged(tmp_path)
    assert [(e["claim_id"], e["outcome"]) for e in entries] == \
           [(CMS_DIGITAL, final_eval.CRASHED), (CMS_SCAN, final_eval.CRASHED)]
    assert all("Traceback" in e["traceback"] for e in entries)
    paid = {r["claim_id"] for r in final_eval.ReplyStore(tmp_path / "replies").replies()}
    assert crash <= paid  # the replies that made them crash were saved: never paid again


def test_failed_calls_stop_the_run_when_there_are_too_many(tmp_path, monkeypatch):
    monkeypatch.setitem(final_eval.MAX_FAILED, final_eval.API_ERROR, 2)
    error = anthropic.APIConnectionError(request=httpx2.Request("POST", URL))
    outcome = run([CMS_DIGITAL, UB_DIGITAL, CMS_SCAN], tmp_path, lambda c: FailingFake(c, error), workers=1)
    assert outcome == {final_eval.API_ERROR: 2, final_eval.NOT_STARTED: 1}


def test_when_one_ub04_call_fails_the_other_is_paid_once(tmp_path):
    error = anthropic.APIConnectionError(request=httpx2.Request("POST", URL))
    assert run([UB_DIGITAL], tmp_path, lambda c: FailingFake(c, error, at=1)) == {final_eval.API_ERROR: 1}
    assert len(final_eval.ReplyStore(tmp_path / "replies").replies()) == 1  # the call that finished
    fakes = []
    run([UB_DIGITAL], tmp_path, lambda c: fakes.append(ReaderFake(c)) or fakes[-1])
    record = records(tmp_path)[UB_DIGITAL]
    assert len(record["replies"]) == 2 and record["paid_now"] == len(fakes[0].requests) == 1


class NewerApiFake(ReaderFake):
    """A reader whose replies carry a block type and a field this SDK does not know."""

    def create(self, **request):
        response = json.loads(super().create(**request).to_json())
        response["content"] = [{"type": "future_block", "data": 1}, *response["content"]]
        return construct_type(type_=BetaMessage, value={**response, "future_field": 2})


@pytest.mark.filterwarnings("ignore::UserWarning")  # pydantic warns when it writes the unknown block
def test_a_reply_with_something_this_sdk_does_not_know_is_read_as_the_sdk_reads_it(tmp_path):
    run([CMS_DIGITAL], tmp_path / "plain")
    assert run([CMS_DIGITAL], tmp_path / "newer", NewerApiFake) == {final_eval.SAVED: 1}
    assert records(tmp_path / "newer")[CMS_DIGITAL]["output"] == records(tmp_path / "plain")[CMS_DIGITAL]["output"]
    (tmp_path / "newer" / "claims" / f"{CMS_DIGITAL}.json").unlink()
    assert run([CMS_DIGITAL], tmp_path / "newer", NewerApiFake) == {final_eval.SAVED: 1}  # read back from the file


def test_the_spending_limit_stops_new_claims(tmp_path):
    claim_ids = [CMS_DIGITAL, dev_claim(CMS1500, "digital", skip=1), dev_claim(CMS1500, "digital", skip=2)]
    expensive = lambda c: ReaderFake(c, tokens=(1_000_000, 0))  # noqa: E731  $4 a reply
    outcome = run(claim_ids, tmp_path, expensive, limit=1.00, workers=1)
    assert outcome == {final_eval.SAVED: 1, final_eval.NOT_STARTED: 2}
    assert list(records(tmp_path)) == [CMS_DIGITAL]
    assert final_eval.ReplyStore(tmp_path / "replies").spent == pytest.approx(4.0)


def test_a_reply_from_another_model_counts_at_a_high_price():
    usage = message("{}", input_tokens=1_000_000, output_tokens=0).usage
    assert final_eval.reply_cost(usage, MODEL) == pytest.approx(4.00)
    assert final_eval.reply_cost(usage, "claude-other") == pytest.approx(final_eval.UNKNOWN_PRICE[0])


def test_a_run_never_mixes_two_setups(tmp_path):
    run([CMS_DIGITAL], tmp_path)
    settings = json.loads((tmp_path / "settings.json").read_text())
    settings["setup"][f"{CMS1500} extraction prompt_fingerprint"] = "000000000000"
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    with pytest.raises(SystemExit, match="prompt_fingerprint: saved 000000000000"):
        run([UB_DIGITAL], tmp_path)
    with pytest.raises(SystemExit, match="prompt_fingerprint: saved 000000000000"):
        final_eval.report_lines(tmp_path, [CMS_DIGITAL], "Dry run", x12=None)


def test_a_new_evaluation_can_start_with_the_replies_of_an_earlier_one(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    run([CMS_SCAN, UB_SCAN], old)
    fakes = []
    run([CMS_SCAN, UB_SCAN], new, lambda c: fakes.append(ReaderFake(c)) or fakes[-1], replies_from=old)
    assert sum(len(f.requests) for f in fakes) == 0 and all(r["paid_now"] == 0 for r in records(new).values())
    assert {c: r["output"] for c, r in records(new).items()} == {c: r["output"] for c, r in records(old).items()}
    settings = json.loads((new / "settings.json").read_text())
    assert settings["replies_from"] == str(old) and settings["replies_copied"] == len(list((old / "replies").glob("*")))
    assert final_eval.ReplyStore(new / "replies").spent == pytest.approx(final_eval.ReplyStore(old / "replies").spent)
    with pytest.raises(SystemExit, match="starts a new evaluation"):
        run([CMS_SCAN], new, replies_from=old)


def test_replies_of_another_setup_are_never_used(tmp_path):
    old = tmp_path / "old"
    run([CMS_DIGITAL], old)
    settings = json.loads((old / "settings.json").read_text())
    settings["setup"]["audit_rate"] = 0.5
    (old / "settings.json").write_text(json.dumps(settings))
    with pytest.raises(SystemExit, match="audit_rate"):
        run([CMS_DIGITAL], tmp_path / "new", replies_from=old)
    assert not (tmp_path / "new" / "replies").exists()


def test_the_spending_limit_of_the_latest_run_is_kept(tmp_path):
    run([CMS_DIGITAL], tmp_path, limit=12.5)
    assert json.loads((tmp_path / "settings.json").read_text())["limit"] == 12.5
    assert any("(limit $12.50)" in line for line in final_eval.status_lines(tmp_path, [CMS_DIGITAL]))


def test_the_runner_files_may_change_and_the_agent_files_may_not(monkeypatch):
    calls = []
    monkeypatch.setattr(final_eval, "_git", lambda *args: calls.append(args) or
                        type("Done", (), {"returncode": 0, "stdout": "", "stderr": ""})())
    final_eval.code_changes()
    final_eval.code_changes(since="abc1234")
    for args in calls:
        assert {"intake", "evals", "data"} <= set(args)
        assert {f":(exclude){f}" for f in final_eval.RUNNER_FILES} <= set(args)
    assert set(final_eval.RUNNER_FILES) == {"evals/final_eval.py", "evals/x12_run_dev.py"}
    assert all((REPO_ROOT / path).is_file() for path in final_eval.RUNNER_FILES)


def test_the_report_waits_for_every_claim_and_the_code_they_were_run_with(tmp_path, monkeypatch):
    monkeypatch.setattr(final_eval, "code_changes", lambda since=None: "")
    run([CMS_DIGITAL], tmp_path)
    final_eval.check_report(tmp_path, [CMS_DIGITAL], allow_missing=False)
    with pytest.raises(SystemExit, match="1 of 2 claims have no result yet"):
        final_eval.check_report(tmp_path, [CMS_DIGITAL, UB_DIGITAL], allow_missing=False)
    final_eval.check_report(tmp_path, [CMS_DIGITAL, UB_DIGITAL], allow_missing=True)
    lines, met = final_eval.report_lines(tmp_path, [CMS_DIGITAL, UB_DIGITAL], "Dry run", x12=None)
    assert not met and any(UB_DIGITAL in line and "Incomplete" in line for line in lines)
    monkeypatch.setattr(final_eval, "code_changes", lambda since=None: "intake/review.py" if since else "")
    with pytest.raises(SystemExit, match="differs from commit"):
        final_eval.check_report(tmp_path, [CMS_DIGITAL], allow_missing=False)
    monkeypatch.setattr(final_eval, "code_changes", lambda since=None: "" if since else " M intake/review.py")
    with pytest.raises(SystemExit, match="differs from commit"):
        final_eval.check_report(tmp_path, [CMS_DIGITAL], allow_missing=False)


def test_saved_results_without_settings_are_refused(tmp_path):
    (tmp_path / "replies").mkdir()
    (tmp_path / "replies" / "abc.json").write_text("{}")
    with pytest.raises(SystemExit, match="no settings.json"):
        run([CMS_DIGITAL], tmp_path)


def test_the_real_run_needs_committed_code(tmp_path, monkeypatch):
    monkeypatch.setattr(final_eval, "code_changes", lambda since=None: " M intake/review.py")
    with pytest.raises(SystemExit, match="Commit the code first"):
        run([CMS_DIGITAL], tmp_path, require_committed=True)
    assert not (tmp_path / "settings.json").exists()


def test_the_real_run_resumes_only_with_the_code_it_started_with(tmp_path, monkeypatch):
    monkeypatch.setattr(final_eval, "code_changes", lambda since=None: "")
    run([CMS_DIGITAL], tmp_path, require_committed=True)
    monkeypatch.setattr(final_eval, "code_changes", lambda since=None: "intake/review.py" if since else "")
    with pytest.raises(SystemExit, match="The agent's code changed since this evaluation started"):
        run([UB_DIGITAL], tmp_path, require_committed=True)


# =============================================================================
# 3. Grading: a silent error is counted as silent; the audit is set aside
# =============================================================================


def item(kind, paths):
    return {"kind": kind, "confidence": "low", "reason": "r", "paths": paths, "values": {}, "other_reading": {}}


def test_the_random_audit_is_set_aside():
    audited_only = {"decision": REVIEW, "review_items": [item(AUDIT, [])]}
    assert final_eval.decision_without_audit(audited_only) == ACCEPT
    assert final_eval.fate(audited_only, "insured.id") == "silent"


def test_the_fate_of_a_wrong_value():
    output = {"decision": REVIEW, "review_items": [item(READING_DOUBT, ["insured.id"]), item(AUDIT, ["patient.name"])]}
    assert final_eval.fate(output, "insured.id") == "caught"
    assert final_eval.fate(output, "patient.name") == "claim reviewed"  # only the audit points at it
    assert final_eval.fate({"decision": ACCEPT, "review_items": []}, "insured.id") == "silent"


def test_a_misread_both_readings_share_is_a_silent_error_in_the_report(tmp_path):
    raw = printed(CMS_SCAN)
    raw["insured"]["id"] = change_last(raw["insured"]["id"])
    run([CMS_SCAN], tmp_path, lambda c: ReaderFake(c, first=raw, again=raw, second=raw))
    g = graded(tmp_path, [CMS_SCAN])[CMS_SCAN]
    assert g["decision"] == ACCEPT and g["fates"] == {"insured.id": "silent"}
    lines, met = final_eval.report_lines(tmp_path, [CMS_SCAN], "Dry run", x12=None)
    assert not met and f"- Silent errors, {CMS1500} scan: 1 (must be 0)" in lines and "**Not met.**" in lines


def test_a_misread_the_text_layer_contradicts_is_caught(tmp_path):
    raw = printed(CMS_DIGITAL)
    raw["insured"]["id"] = change_last(raw["insured"]["id"])
    run([CMS_DIGITAL], tmp_path, lambda c: ReaderFake(c, first=raw))
    g = graded(tmp_path, [CMS_DIGITAL])[CMS_DIGITAL]
    assert g["decision"] == REVIEW and g["fates"] == {"insured.id": "caught"}


def test_a_claim_sorted_to_the_wrong_form_has_every_printed_value_wrong(tmp_path):
    run([CMS_DIGITAL], tmp_path)
    record = records(tmp_path)[CMS_DIGITAL]
    record["output"] = {**record["output"], "form": UB04, "decision": ACCEPT, "review_items": []}
    replies = {r["request"]: r for r in final_eval.ReplyStore(tmp_path / "replies").replies()}
    g = final_eval.grade(record, replies, ROWS)
    assert not g["right_form"] and g["printed_right"] == 0 and len(g["wrong"]) == g["printed"] > 0
    assert set(g["fates"].values()) == {"silent"}


# =============================================================================
# 4. The 837 files and the report's layout
# =============================================================================


def test_a_value_code_row_named_by_its_code_is_the_row_the_checks_name_by_place():
    claim, _ = x12_run_dev.key_claim("claim_0053")
    rows = [claim.value_codes[0].model_copy(update={"code": "01"}), *claim.value_codes]
    moved = claim.model_copy(update={"value_codes": rows})
    at = [row.code for row in rows].index("80")
    assert at > 0
    assert x12_run_dev.box_path("value_codes[code=80].amount", moved) == f"value_codes[{at}].amount"
    assert x12_run_dev.box_path("value_codes[code=99].amount", moved) == "value_codes[code=99].amount"
    assert x12_run_dev.box_path("total_charges", moved) == "total_charges"


def with_planted(monkeypatch, issue):
    real = x12_run_dev.key_claim

    def key_claim(claim_id):
        claim, planted = real(claim_id)
        return claim, [*planted, issue]

    monkeypatch.setattr(x12_run_dev, "key_claim", key_claim)


def test_a_planted_issue_no_check_looks_for_is_counted_apart(tmp_path, monkeypatch):
    with_planted(monkeypatch, {"type": "invalid_diagnosis_code", "field_path": "diagnosis_codes[0]"})
    m = x12_run_dev.measure(["claim_0005"], tmp_path / "sheets")
    assert m["not_checkable"] == [("claim_0005", "invalid_diagnosis_code")]
    assert (m["n"]["planted in scope"], m["n"]["planted a check can see"], m["n"]["planted to a person"]) == (1, 0, 0)
    assert not x12_run_dev.passed(m) and x12_run_dev.passed_checkable(m)
    assert m["planted_rows"] == ["| claim_0005 | invalid_diagnosis_code | `diagnosis_codes[0]` | "
                                 "out of intake scope (code-list or billing rule; no check looks for it) |"]
    assert "| Planted issues a check can see, to a person | 0 of 0 |" in x12_run_dev.summary_table(m, checkable=True)
    assert len(x12_run_dev.summary_table(m)) + 1 == len(x12_run_dev.summary_table(m, checkable=True))


def test_a_planted_issue_a_check_can_see_and_misses_fails_both_ways(tmp_path, monkeypatch):
    with_planted(monkeypatch, {"type": "total_charge_mismatch", "field_path": "total_charge"})
    monkeypatch.setattr(x12_run_dev, "run_checks", lambda claim: [Flag("total", ["total_charge"], "made up")])
    m = x12_run_dev.measure(["claim_0005"], tmp_path / "sheets")
    assert m["n"]["planted a check can see"] == 1 and m["n"]["planted a check can see, to a person"] == 0
    assert not x12_run_dev.passed(m) and not x12_run_dev.passed_checkable(m)
    assert m["planted_rows"][0].endswith("| MISSED |")


def test_the_837_criterion_counts_the_planted_issues_a_check_can_see(tmp_path, monkeypatch):
    assert CMS_DIGITAL == "claim_0005"
    run([CMS_DIGITAL], tmp_path)
    with_planted(monkeypatch, {"type": "invalid_diagnosis_code", "field_path": "diagnosis_codes[0]"})
    m = x12_run_dev.measure([CMS_DIGITAL], tmp_path / "sheets")
    lines, met = final_eval.report_lines(tmp_path, [CMS_DIGITAL], "Dry run", x12=m)
    assert met and "**All met.**" in lines
    assert "- 837 files: every value right, every planted issue a check can see sent to a person, no false alarm, " \
           "no silent error: yes" in lines
    assert any(line.startswith("1 of the planted issues are of kinds no check looks for (1 invalid_diagnosis_code): ")
               for line in lines)
    assert "## Success criteria" in lines
    assert not any(word in line.lower() for line in lines
                   for word in ("fixed before running", "after seeing", "regrad", "grading changed"))


def test_a_planted_issue_a_check_can_see_and_the_837_route_misses_fails_the_criterion(tmp_path, monkeypatch):
    run([CMS_DIGITAL], tmp_path)
    with_planted(monkeypatch, {"type": "total_charge_mismatch", "field_path": "total_charge"})
    monkeypatch.setattr(x12_run_dev, "run_checks", lambda claim: [Flag("total", ["total_charge"], "made up")])
    m = x12_run_dev.measure([CMS_DIGITAL], tmp_path / "sheets")
    lines, met = final_eval.report_lines(tmp_path, [CMS_DIGITAL], "Dry run", x12=m)
    assert not met and "**Not met.**" in lines
    assert any(line.startswith("- 837 files: ") and line.endswith(": NO") for line in lines)


def test_the_claims_sent_to_a_person_have_one_row_each(tmp_path):
    raw = printed(UB_SCAN)
    raw["header"]["patient_control_number"] = change_last(raw["header"]["patient_control_number"])
    raw["header"]["medical_record_number"] = change_last(raw["header"]["medical_record_number"])
    run([UB_SCAN], tmp_path, lambda c: ReaderFake(c, first=raw))
    lines, _ = final_eval.report_lines(tmp_path, [UB_SCAN], "Dry run", x12=None)
    section = lines[lines.index("## Claims sent to a person"):lines.index("## Every wrong value in the output")]
    rows = [line for line in section if line.startswith(f"| {UB_SCAN} |")]
    assert len(rows) == 1
    assert "| 2 reading doubts | a second reading disagrees (x2) | low |" in rows[0]


def test_a_long_reason_is_cut_at_a_word_and_a_count_has_its_plural():
    npi = ("NPI has 10 digits and a valid check digit: 2069706450 is not a valid NPI (10 digits with a correct "
           "check digit)")
    assert final_eval._cut(npi) == ("NPI has 10 digits and a valid check digit: 2069706450 is not a valid NPI "
                                    "(10 digits with a correct…")
    changed = "changed by the re-read: the first reading was admitting_diagnosis = 'S01.81XA', type_of_bill = '0131'"
    assert final_eval._cut(changed) == ("changed by the re-read: the first reading was admitting_diagnosis = "
                                        "'S01.81XA', type_of_bill…")
    assert final_eval._cut("a second reading disagrees") == "a second reading disagrees"
    assert final_eval._cut("x" * 99 + " " + "y" * 50) == "x" * 99 + "…"
    assert (final_eval._plural(1, "reading doubt"), final_eval._plural(19, "reading doubt")) == (
        "1 reading doubt", "19 reading doubts")


def test_a_claim_with_a_printed_error_and_a_wrong_value_is_named_as_both(tmp_path):
    raw = printed(CMS_PRINTED_ERROR)
    raw["patient"]["account_number"] = change_last(raw["patient"]["account_number"])
    fakes = {CMS_PRINTED_ERROR: raw}
    claims = [CMS_PRINTED_ERROR, CMS_DIGITAL]
    run(claims, tmp_path, lambda c: ReaderFake(c, first=fakes.get(c)))
    lines, _ = final_eval.report_lines(tmp_path, claims, "Dry run", x12=None)
    assert any(line.startswith("1 of 2 claims: 1 have an error printed on them that a check can see, 1 have a wrong "
                               "value (1 of them both), and 0 have neither. ") for line in lines)
