"""Tests for evals/model_selection_ub04.py, with a fake client: no API calls.

Each claim's two calls go to the fake of tests/test_extractor_ub04.py, which
answers like a flawless reader, or with the misreadings, stop reasons and API
errors a test asks for.
"""

import csv
import json
from types import SimpleNamespace

import anthropic
import pytest

from evals import model_selection, model_selection_ub04 as s4u
from intake.config import MODEL, dev_ub04_claim_ids, has_text_layer, manifest, pdf_path
from intake.extractor_ub04 import CALLS
from intake.llm import cost_in_dollars
from intake.pdf_views import read_pdf_bytes, to_base64
from tests.test_extractor_ub04 import BAD_REQUEST, SERVER_ERROR, FakeClient as CallsFake, _call_of
from tests.test_normalize_ub04 import _fields, printed_as_on_form

DIGITAL, SCANNED = "claim_0053", "claim_0211"  # dev UB-04 claims: digital 1 page, scanned 2 pages
HAIKU = "claude-haiku-5-5"


class Client:
    """Stands in for anthropic.Anthropic() on several claims: each claim's calls go to its own
    CallsFake. served: call -> the model that answers it (a fallback), when not the one asked."""

    def __init__(self, fakes: dict, served=None):
        self.by_pdf = {to_base64(read_pdf_bytes(pdf_path(c))): fake for c, fake in fakes.items()}
        self.served = served or {}
        self.calls = 0
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def with_options(self, **_):
        return self

    def create(self, **request):
        self.calls += 1
        fake = self.by_pdf[request["messages"][0]["content"][0]["source"]["data"]]
        response = fake.create(**request)
        response.model = self.served.get(_call_of(request), response.model)
        response.to_json = lambda: json.dumps({"model": response.model,
                                               "content": [{"type": b.type} for b in response.content]})
        return response


def flawless(*claim_ids, **options) -> Client:
    return Client({c: CallsFake(c) for c in claim_ids}, **options)


def new_run(run_dir, model=MODEL, effort="low"):
    (run_dir / "claims").mkdir(parents=True)
    (run_dir / "responses").mkdir()
    setup = s4u.run_setup("pdf", effort, model)
    (run_dir / "settings.json").write_text(json.dumps({"setup": setup, "git_commit": "test", "started": "now"}))
    return setup


def call_cost(call: str, model=MODEL) -> float:
    """What CallsFake's call costs: header 9,000 in / 700 out, lines 5,000 in / 900 out."""
    tokens = {"header": (9_000, 700), "lines": (5_000, 900)}[call]
    return cost_in_dollars(SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1]), model)


def misreading(claim_id: str) -> CallsFake:
    """A reader that gets two values wrong: the tax ID in the header, and the revenue code of line 3."""
    raw = printed_as_on_form(_fields(claim_id))
    header = raw.header.model_copy(update={"federal_tax_id": "111111111"})
    lines = list(raw.lines.service_lines)
    lines[2] = lines[2].model_copy(update={"revenue_code": "0999"})
    replies = {"header": header.model_dump_json(),
               "lines": raw.lines.model_copy(update={"service_lines": lines}).model_dump_json()}
    return CallsFake(claim_id, replies=replies)


# =============================================================================
# The setup
# =============================================================================


def test_the_fingerprint_claims_are_a_digital_and_a_faxed_dev_ub04_claim():
    assert {s4u.FINGERPRINT_CLAIM, s4u.FINGERPRINT_SCAN} <= set(dev_ub04_claim_ids())
    assert has_text_layer(s4u.FINGERPRINT_CLAIM) and not has_text_layer(s4u.FINGERPRINT_SCAN)
    assert manifest()[s4u.FINGERPRINT_SCAN]["source"] == "fax"
    assert {DIGITAL, SCANNED} <= set(dev_ub04_claim_ids()) and not has_text_layer(SCANNED)


def test_a_word_changed_in_either_call_changes_the_setup(monkeypatch):
    before = s4u.run_setup("pdf", "low")
    for call in CALLS:
        model, instruction = CALLS[call]
        with monkeypatch.context() as patch:
            patch.setitem(CALLS, call, (model, instruction + " "))
            after = s4u.run_setup("pdf", "low")
        assert after["prompt_fingerprint"] != before["prompt_fingerprint"]
        assert after["request_fingerprint"] != before["request_fingerprint"]
    assert s4u.run_setup("pdf", "low") == before
    assert s4u.run_setup("image", "low")["request_fingerprint"] != before["request_fingerprint"]
    assert s4u.run_setup("pdf", "medium")["request_fingerprint"] != before["request_fingerprint"]
    assert s4u.run_setup("pdf", "low", HAIKU)["request_fingerprint"] != before["request_fingerprint"]


def test_a_ub04_run_and_a_cms1500_run_are_never_taken_for_each_other(tmp_path):
    cms = tmp_path / "cms"
    (cms / "claims").mkdir(parents=True)
    (cms / "settings.json").write_text(json.dumps({"setup": model_selection.run_setup("pdf", "low"),
                                                   "git_commit": "test", "started": "now"}))
    with pytest.raises(SystemExit, match="not a UB-04 run"):
        s4u.load_run(cms)
    new_run(tmp_path / "ub04")
    with pytest.raises(SystemExit, match="form: saved UB-04, now None"):
        model_selection.load_run(tmp_path / "ub04")


# =============================================================================
# Run and score
# =============================================================================


def test_run_then_score_end_to_end(tmp_path):
    setup = new_run(tmp_path)
    for claim_id in (DIGITAL, SCANNED):
        message = s4u.run_one(flawless(claim_id), claim_id, setup, tmp_path)
        assert f"{claim_id}  ok" in message

    settings, records, scores = s4u.load_run(tmp_path)
    assert set(scores) == {DIGITAL, SCANNED} and all(s.perfect for s in scores.values())
    record = records[SCANNED]
    assert record["served_models"] == {"header": MODEL, "lines": MODEL}
    assert record["cost"] == pytest.approx(call_cost("header") + call_cost("lines"))
    assert record["calls"]["lines"]["output_tokens"] == 900 and record["calls"]["header"]["thinking"]
    assert set(json.loads((tmp_path / "responses" / f"{SCANNED}.json").read_text())) == {"header", "lines"}

    report = "\n".join(s4u.build_report("test", settings, records, scores, s4u.api_errors(tmp_path)))
    assert f"Perfect claims            2/{len(dev_ub04_claim_ids())}" in report
    assert "WRONG VALUES (0" in report and "Conversion problems       0" in report
    assert "header  call: input 9,000 average" in report and "thinking in 2/2" in report


def test_a_wrong_value_is_reported_with_its_group_and_the_text_it_was_read_as(tmp_path):
    setup = new_run(tmp_path)
    s4u.run_one(Client({DIGITAL: misreading(DIGITAL)}), DIGITAL, setup, tmp_path)
    settings, records, scores = s4u.load_run(tmp_path)
    wrong = {v.path: v for v in scores[DIGITAL].wrong}
    assert set(wrong) == {"federal_tax_id", "service_lines[2].revenue_code"}
    assert (wrong["federal_tax_id"].got, wrong["federal_tax_id"].printed_as) == ("111111111", "111111111")
    assert wrong["service_lines[2].revenue_code"].printed_as == "0999"
    assert all(v.printed_as for v in scores[DIGITAL].values if v.printed and not v.path.endswith("line_number"))

    s4u.write_wrong_values(tmp_path / "wrong.csv", scores)
    rows = list(csv.DictReader((tmp_path / "wrong.csv").open(encoding="utf-8-sig")))
    assert {(r["field"], r["field_group"], r["read_on_form"]) for r in rows} == {
        ("federal_tax_id", "provider", "111111111"), ("service_lines[2].revenue_code", "service lines", "0999")}
    report = "\n".join(s4u.build_report("test", settings, records, scores, []))
    assert "WRONG VALUES (2" in report and "Perfect claims            0/" in report


def test_a_cut_off_call_is_saved_as_a_failure_with_the_cost_of_both_calls(tmp_path):
    setup = new_run(tmp_path)
    s4u.run_one(Client({DIGITAL: CallsFake(DIGITAL, stop_reasons={"lines": "max_tokens"})}), DIGITAL, setup, tmp_path)
    settings, records, scores = s4u.load_run(tmp_path)
    assert records[DIGITAL]["status"] == "failed" and not scores
    assert "lines call with stop_reason='max_tokens'" in records[DIGITAL]["error"]
    assert records[DIGITAL]["cost"] == pytest.approx(call_cost("header") + call_cost("lines"))
    assert "FAILED claim_0053" in "\n".join(s4u.build_report("test", settings, records, scores, []))


def test_an_api_error_is_logged_with_the_cost_of_the_finished_call_and_the_claim_is_retried(tmp_path):
    setup = new_run(tmp_path)
    message = s4u.run_one(Client({DIGITAL: CallsFake(DIGITAL, fail={"lines": SERVER_ERROR})}), DIGITAL, setup,
                          tmp_path)
    assert "API ERROR" in message and "spent on the call that finished" in message
    assert not (tmp_path / "claims" / f"{DIGITAL}.json").exists()  # not saved -> retried next time
    [logged] = s4u.api_errors(tmp_path)
    assert logged["error"] == "InternalServerError" and logged["finished_calls"] == ["header"]
    assert logged["cost"] == pytest.approx(call_cost("header"))

    s4u.run_one(flawless(DIGITAL), DIGITAL, setup, tmp_path)  # the retry
    settings, records, scores = s4u.load_run(tmp_path)
    assert scores[DIGITAL].perfect
    report = "\n".join(s4u.build_report("test", settings, records, scores, s4u.api_errors(tmp_path)))
    assert f"API errors: 1 logged (claims retried, not scored), ${call_cost('header'):.4f} spent" in report


def test_an_error_in_our_request_stops_the_run_and_is_logged_with_its_cost(tmp_path):
    setup = new_run(tmp_path)
    with pytest.raises(anthropic.BadRequestError):
        s4u.run_one(Client({DIGITAL: CallsFake(DIGITAL, fail={"header": BAD_REQUEST})}), DIGITAL, setup, tmp_path)
    [logged] = s4u.api_errors(tmp_path)
    assert logged["finished_calls"] == ["lines"] and logged["cost"] == pytest.approx(call_cost("lines"))
    assert not (tmp_path / "claims" / f"{DIGITAL}.json").exists()


def test_a_call_answered_by_a_fallback_model_is_flagged(tmp_path):
    setup = new_run(tmp_path)
    s4u.run_one(flawless(DIGITAL, served={"lines": "claude-opus-4-8"}), DIGITAL, setup, tmp_path)
    settings, records, scores = s4u.load_run(tmp_path)
    assert records[DIGITAL]["served_models"] == {"header": MODEL, "lines": "claude-opus-4-8"}
    assert "WARNING: answered by another model" in "\n".join(s4u.build_report("t", settings, records, scores, []))
    all_claims = next(r for r in s4u.run_summary(tmp_path) if r["claims"] == "all")
    assert all_claims["answers_from_other_model"] == 1 and not model_selection._complete(all_claims)


# =============================================================================
# Saved results must describe today's code
# =============================================================================


def test_a_run_made_with_another_setup_is_refused(tmp_path):
    setup = new_run(tmp_path)
    s4u.run_one(flawless(DIGITAL), DIGITAL, setup, tmp_path)
    settings = json.loads((tmp_path / "settings.json").read_text())
    settings["setup"]["prompt_fingerprint"] = "000000000000"
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    with pytest.raises(SystemExit, match="prompt_fingerprint: saved 000000000000"):
        s4u.load_run(tmp_path)


def test_a_run_is_refused_when_todays_code_converts_a_saved_reading_differently(tmp_path):
    setup = new_run(tmp_path)
    s4u.run_one(flawless(DIGITAL), DIGITAL, setup, tmp_path)
    path = tmp_path / "claims" / f"{DIGITAL}.json"
    record = json.loads(path.read_text())
    record["claim"]["total_charges"] += 1  # as if an older normalize_ub04.py had converted it
    path.write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="converts 1 of its saved readings differently"):
        s4u.load_run(tmp_path)


# =============================================================================
# The commands
# =============================================================================


def _args(run, model=MODEL, effort="low", limit=None):
    return SimpleNamespace(run=run, model=model, view="pdf", effort=effort, workers=2, limit=limit)


@pytest.fixture
def two_claims(tmp_path, monkeypatch):
    """The commands on two dev claims, a digital one and a scanned one, saved under tmp_path."""
    monkeypatch.setattr(s4u, "MODEL_SELECTION_UB04_DIR", tmp_path / "model_selection_ub04")
    monkeypatch.setattr(s4u, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(s4u, "dev_ub04_claim_ids", lambda: [DIGITAL, SCANNED])

    def use(client):
        monkeypatch.setattr(s4u, "get_client", lambda: client)
        return client
    return use


def test_a_run_resumes_without_paying_twice_and_never_mixes_setups(tmp_path, two_claims):
    first = two_claims(flawless(DIGITAL, SCANNED))
    s4u.cmd_run(_args("opus_pdf_low", limit=1))
    saved = [p.stem for p in (tmp_path / "model_selection_ub04" / "opus_pdf_low" / "claims").glob("*.json")]
    assert first.calls == 2 and saved == [DIGITAL]  # one claim, two calls

    second = two_claims(flawless(DIGITAL, SCANNED))
    s4u.cmd_run(_args("opus_pdf_low"))
    assert second.calls == 2  # only the claim not saved yet
    with pytest.raises(SystemExit, match="another setup"):
        s4u.cmd_run(_args("opus_pdf_low", effort="medium"))


def test_the_summary_applies_the_selection_rule_to_the_ub04_runs(tmp_path, two_claims, capsys):
    # The Opus run hits an API error on one claim's lines call; the claim is retried on the next run
    two_claims(Client({DIGITAL: CallsFake(DIGITAL, fail={"lines": SERVER_ERROR}), SCANNED: CallsFake(SCANNED)}))
    s4u.cmd_run(_args("opus_pdf_low"))
    two_claims(flawless(DIGITAL, SCANNED))
    s4u.cmd_run(_args("opus_pdf_low"))
    s4u.cmd_run(_args("haiku_pdf_low", model=HAIKU))

    s4u.cmd_summary(None)  # both perfect: the cheaper model wins
    summary = (tmp_path / "results" / "model_selection_ub04_dev.md").read_text()
    assert "Chosen: **Haiku 5.5, pdf view, effort low**" in summary
    assert "| 2/2 | 0 |" in summary and "| 4/4 |" in summary  # perfect claims; calls with thinking
    total = 2 * sum(call_cost(call, model) for call in CALLS for model in (MODEL, HAIKU))  # 2 claims, 2 runs
    total += call_cost("header")  # the call that finished before the API error
    assert f"Total spent on these 2 runs: ${total:.2f}" in summary
    csv_rows = list(csv.DictReader((tmp_path / "results" / "model_selection_ub04_dev.csv").open(encoding="utf-8")))
    assert len(csv_rows) == 6 and {r["claims"] for r in csv_rows} == {"scanned", "digital", "all"}

    # Haiku misreads two values: Opus is chosen, on pooled accuracy
    haiku = tmp_path / "model_selection_ub04" / "haiku_pdf_low"
    for path in (haiku / "claims").glob("*.json"):
        path.unlink()
    two_claims(Client({DIGITAL: misreading(DIGITAL), SCANNED: CallsFake(SCANNED)}))
    s4u.cmd_run(_args("haiku_pdf_low", model=HAIKU))
    s4u.cmd_summary(None)
    summary = (tmp_path / "results" / "model_selection_ub04_dev.md").read_text()
    assert "Chosen: **Opus 5.5, pdf view, effort low**" in summary


def test_the_summary_refuses_two_runs_of_one_setup(tmp_path, two_claims):
    two_claims(flawless(DIGITAL, SCANNED))
    s4u.cmd_run(_args("opus_pdf_low"))
    s4u.cmd_run(_args("opus_pdf_low_again"))
    with pytest.raises(SystemExit, match="keep one per setup in outputs/model_selection_ub04"):
        s4u.cmd_summary(None)
    assert not (tmp_path / "results").exists()


def test_nothing_is_chosen_while_a_run_is_incomplete_and_no_model_drops_out_silently(tmp_path, two_claims):
    two_claims(flawless(DIGITAL, SCANNED))
    s4u.cmd_run(_args("opus_pdf_low"))
    s4u.cmd_run(_args("haiku_pdf_low", model=HAIKU, limit=1))  # one claim of two
    cut_off = CallsFake(DIGITAL, stop_reasons={"lines": "max_tokens"})
    two_claims(Client({DIGITAL: cut_off, SCANNED: CallsFake(SCANNED)}))
    s4u.cmd_run(_args("sonnet_pdf_low", model="claude-sonnet-5-5"))  # one claim cut off

    s4u.cmd_summary(None)
    summary = (tmp_path / "results" / "model_selection_ub04_dev.md").read_text()
    assert "Chosen:" not in summary
    assert ("Not chosen yet: every run must be complete first. Incomplete: "
            "sonnet_pdf_low (incomplete: 1/2 claims, 1 failed); haiku_pdf_low (incomplete: 1/2 claims).") in summary
    assert "Sonnet 5.5 no complete run, Haiku 5.5 no complete run." in summary


def test_compare_refuses_two_runs_with_no_claim_in_common(tmp_path, two_claims):
    two_claims(flawless(DIGITAL, SCANNED))
    s4u.cmd_run(_args("opus_pdf_low", limit=1))
    two_claims(Client({DIGITAL: CallsFake(DIGITAL, stop_reasons={"header": "refusal"})}))
    s4u.cmd_run(_args("haiku_pdf_low", model=HAIKU, limit=1))
    with pytest.raises(SystemExit, match="no extracted claim in common"):
        s4u.cmd_compare(SimpleNamespace(run_a="opus_pdf_low", run_b="haiku_pdf_low"))


def test_a_units_box_read_as_nan_is_a_conversion_problem_and_the_run_stays_usable(tmp_path):
    raw = printed_as_on_form(_fields(DIGITAL))
    lines = list(raw.lines.service_lines)
    lines[0] = lines[0].model_copy(update={"units": "nan"})
    reply = raw.lines.model_copy(update={"service_lines": lines}).model_dump_json()
    setup = new_run(tmp_path)
    s4u.run_one(Client({DIGITAL: CallsFake(DIGITAL, replies={"lines": reply})}), DIGITAL, setup, tmp_path)
    _, records, scores = s4u.load_run(tmp_path)  # a NaN saved in the claim would make this refuse the run
    assert [p["path"] for p in records[DIGITAL]["problems"]] == ["service_lines[0].units"]
    assert {v.path for v in scores[DIGITAL].wrong} == {"service_lines[0].units"}
