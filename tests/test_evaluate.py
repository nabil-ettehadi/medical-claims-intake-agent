"""Tests for the scorer and the model-selection harness. No API calls, free.

If the scorer is wrong, every number after it is wrong, so it is tested
before it measures anything:
  - known-good: every answer key scored against itself is perfect
  - known-bad: a reader that leaves every box blank scores 0% on printed values
  - one planted mistake of each kind is found, labeled and counted once
  - the whole run -> score pipeline works end to end with a fake API client
"""

import copy
import json
from collections import Counter
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from anthropic.types.beta import BetaUsage

from evals.evaluate import (
    MISSING, blank_reader_baseline, breakdown, compare_runs, field_group, field_type, flatten,
    printed_value, score_claim,
)
from evals.model_selection import (
    build_report, check_comparable, choose, claims_for, cmd_compare, git_commit, load_run, run_one, run_setup,
    run_summary, summary_markdown,
)
from intake.config import GROUND_TRUTH_DIR, MODEL, dev_cms1500_claim_ids, ground_truth_path, has_text_layer, pdf_path
from intake.extractor import extract_claim
from intake.llm import cost_in_dollars
from intake.pdf_views import content_blocks, read_pdf_bytes, to_base64
from intake.schema import load_answer_key
from tests.test_normalize import printed_as_on_form

CMS1500_IDS = sorted(
    p.stem for p in GROUND_TRUTH_DIR.glob("claim_*.json")
    if json.loads(p.read_text())["fields"]["form_type"] == "CMS-1500"
)


def truth(claim_id: str) -> dict:
    return load_answer_key(claim_id).model_dump(mode="json")


def blanked(value):
    """The same claim with every box blank (same number of service lines)."""
    if isinstance(value, dict):
        return {k: blanked(v) for k, v in value.items()}
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        return [blanked(v) for v in value]
    return [] if isinstance(value, list) else None


# =============================================================================
# 1. Known-good and known-bad
# =============================================================================


@pytest.mark.parametrize("claim_id", CMS1500_IDS)
def test_an_answer_key_scored_against_itself_is_perfect(claim_id):
    key = truth(claim_id)
    score = score_claim(claim_id, key, copy.deepcopy(key))
    assert score.perfect and score.lines_match
    assert {field_group(v.path) for v in score.values}  # every path has a group (no KeyError)


def test_a_reader_that_leaves_every_box_blank_scores_zero_on_printed_values():
    key = truth("claim_0038")
    rows = breakdown(score_claim("claim_0038", key, blanked(key)).values, lambda v: "all")["all"]
    assert rows.printed.right == 0 and rows.printed.total > 0
    assert rows.invented == 0
    # ...yet it gets every blank box "right": exactly the blank-box baseline.
    assert rows.all_values.right == blank_reader_baseline([key]).right > 0


# =============================================================================
# 2. One mistake of each kind
# =============================================================================


def test_a_misread_value_is_one_wrong_value_with_its_labels():
    ours = truth("claim_0006")
    ours["service_lines"][1]["charges"] = 248.0  # printed 243.00
    [wrong] = score_claim("claim_0006", truth("claim_0006"), ours).wrong
    assert (wrong.path, wrong.expected, wrong.got, wrong.kind) == ("service_lines[1].charges", 243.0, 248.0, "misread")
    assert field_group(wrong.path) == "service lines"
    assert field_type(wrong.path) == "service_lines[].charges"


def test_a_value_left_blank_is_missed():
    ours = truth("claim_0006")
    ours["patient"]["account_number"] = None
    [wrong] = score_claim("claim_0006", truth("claim_0006"), ours).wrong
    assert wrong.kind == "missed" and wrong.printed


def test_a_value_written_into_a_blank_box_is_invented():
    ours = truth("claim_0006")
    ours["insured"]["name"]["suffix"] = "JR"  # the form has no suffix
    [wrong] = score_claim("claim_0006", truth("claim_0006"), ours).wrong
    assert wrong.kind == "invented" and not wrong.printed


def test_a_whole_box_invented_or_missed_is_compared_field_by_field():
    # claim_0006 has no referring provider; pretend the LLM read one.
    ours = truth("claim_0006")
    ours["referring_provider"] = {"qualifier": "DN", "name": "JUAN YOUNG MD", "npi": "1914282573"}
    wrong = score_claim("claim_0006", truth("claim_0006"), ours).wrong
    assert [v.kind for v in wrong] == ["invented"] * 3
    assert MISSING not in [v.expected for v in wrong] + [v.got for v in wrong]

    # claim_0038 has one; pretend the LLM missed it entirely.
    ours = truth("claim_0038")
    ours["referring_provider"] = None
    wrong = score_claim("claim_0038", truth("claim_0038"), ours).wrong
    assert [v.kind for v in wrong] == ["missed"] * 3


def test_one_skipped_service_line_shows_as_a_wrong_line_count():
    ours = truth("claim_0038")
    del ours["service_lines"][2]  # skip line 3 of 9
    for number, line in enumerate(ours["service_lines"], start=1):
        line["line_number"] = number  # the code renumbers the lines it got
    score = score_claim("claim_0038", truth("claim_0038"), ours)
    assert (score.lines_expected, score.lines_got, score.lines_match) == (9, 8, False)
    assert len(score.wrong) == 32  # one skipped line, 32 wrong values: the cascade
    assert {field_group(v.path) for v in score.wrong} == {"service lines"}


# =============================================================================
# 3. Showing what the LLM read
# =============================================================================


def test_printed_value_finds_the_raw_text_behind_a_final_value():
    fields = json.loads(ground_truth_path("claim_0006").read_text())["fields"]
    raw = flatten(printed_as_on_form(fields).model_dump())
    assert printed_value(raw, "payer.address.city") == "ATLANTA GA 30374"
    assert printed_value(raw, "patient.name.last") == "HUSSAIN, PATRICIA, B"
    assert printed_value(raw, "patient.address.line1") == "7053 FAIRVIEW CT"
    assert printed_value(raw, "service_lines[0].charges") == "171 | 00"
    assert printed_value(raw, "total_charge") == "637 | 00"
    assert printed_value(raw, "service_lines[0].line_number") == ""  # counted by code, not read


@pytest.mark.parametrize("claim_id", CMS1500_IDS[:40])
def test_every_printed_value_has_raw_text(claim_id):
    fields = json.loads(ground_truth_path(claim_id).read_text())["fields"]
    raw = flatten(printed_as_on_form(fields).model_dump())
    for v in score_claim(claim_id, truth(claim_id), truth(claim_id)).values:
        if v.printed and not v.path.endswith("line_number"):
            assert printed_value(raw, v.path), v.path


# =============================================================================
# 4. Comparing two runs
# =============================================================================


def test_compare_runs_counts_the_values_that_differ():
    key = truth("claim_0006")
    worse = truth("claim_0006")
    worse["total_charge"] = 673.0
    a = {"claim_0006": score_claim("claim_0006", key, copy.deepcopy(key))}
    b = {"claim_0006": score_claim("claim_0006", key, worse)}
    counts, differences = compare_runs(a, b)
    assert counts[(True, False)] == 1 and counts[(False, True)] == 0
    assert counts[(True, True)] == len(a["claim_0006"].values) - 1
    assert [va.path for va, vb in differences] == ["total_charge"]


# =============================================================================
# 5. The harness end to end, with a fake API client
# =============================================================================


class FakeClient:
    """Stands in for anthropic.Anthropic(). It answers like a perfect reader:
    the raw claim exactly as printed. `stop_reason` and `fail_with` let a
    test simulate a cut-off reply or a network error."""

    def __init__(self, claim_ids, stop_reason="end_turn", fail_with=None):
        self.by_pdf = {to_base64(read_pdf_bytes(pdf_path(c))): c for c in claim_ids}
        self.stop_reason, self.fail_with = stop_reason, fail_with
        self.requests = []                # every request, to check what was sent
        self.beta = self.messages = self  # client.beta.messages.create(...)

    def create(self, **request):
        self.requests.append(request)
        if self.fail_with:
            raise self.fail_with
        claim_id = self.by_pdf[request["messages"][0]["content"][0]["source"]["data"]]
        fields = json.loads(ground_truth_path(claim_id).read_text())["fields"]
        return SimpleNamespace(
            model=request["model"], stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=10_000, output_tokens=1_000),
            content=[SimpleNamespace(type="text", text=printed_as_on_form(fields).model_dump_json())],
            to_json=lambda: json.dumps({"model": request["model"], "content": [{"type": "text"}]}),
        )


def new_run(tmp_path, model=MODEL):
    (tmp_path / "claims").mkdir(parents=True)
    (tmp_path / "responses").mkdir()
    setup = run_setup("pdf", "medium", model)
    (tmp_path / "settings.json").write_text(json.dumps({"setup": setup, "git_commit": git_commit(), "started": "now"}))
    return setup


def test_run_then_score_end_to_end(tmp_path):
    setup = new_run(tmp_path)
    claims = ["claim_0006", "claim_0038"]
    client = FakeClient(claims)
    for c in claims:
        run_one(client, c, setup, tmp_path)

    settings, records, scores = load_run(tmp_path)
    assert set(scores) == set(claims) and all(s.perfect for s in scores.values())
    report = "\n".join(build_report("test", settings, records, scores))
    n_claims = len(dev_cms1500_claim_ids())
    assert f"Perfect claims            2/{n_claims}" in report and "WRONG VALUES (0" in report


def test_a_cut_off_reply_is_saved_as_a_failure(tmp_path):
    setup = new_run(tmp_path)
    run_one(FakeClient(["claim_0006"], stop_reason="max_tokens"), "claim_0006", setup, tmp_path)
    _, records, scores = load_run(tmp_path)
    assert records["claim_0006"]["status"] == "failed" and not scores


def test_an_api_error_is_logged_not_scored_so_the_next_run_retries_it(tmp_path):
    setup = new_run(tmp_path)
    error = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    message = run_one(FakeClient(["claim_0006"], fail_with=error), "claim_0006", setup, tmp_path)
    assert "API ERROR" in message
    assert not (tmp_path / "claims" / "claim_0006.json").exists()  # not saved -> retried next time
    assert "APIConnectionError" in (tmp_path / "api_errors.jsonl").read_text()


def test_page_images_can_be_rendered_by_several_threads_at_once():
    # PDFium is not thread-safe: without the lock in pdf_views.py, this test
    # crashes the whole test run (exit code 3, no message), as the first image
    # run of model selection did.
    from concurrent.futures import ThreadPoolExecutor

    from intake.config import dev_cms1500_claim_ids
    from intake.pdf_views import render_page_images

    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(lambda c: render_page_images(pdf_path(c)), dev_cms1500_claim_ids()))
    assert len(pages) == len(dev_cms1500_claim_ids()) and all(pages)


# =============================================================================
# 6. Several models
# =============================================================================


def test_fallbacks_are_sent_only_to_models_that_accept_them():
    client = FakeClient(["claim_0006"])
    for model in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"):
        result = extract_claim(client, "claim_0006", view="pdf", model=model)
        assert result.ok and client.requests[-1]["model"] == model
    sent = {r["model"]: "fallbacks" in r for r in client.requests}
    assert sent == {"claude-opus-5-5": True, "claude-sonnet-5-5": True, "claude-haiku-5-5": False}


def test_each_model_is_priced_at_its_own_rate():
    usage = SimpleNamespace(input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost_in_dollars(usage, "claude-opus-5-5") == pytest.approx(24.00)
    assert cost_in_dollars(usage, "claude-sonnet-5-5") == pytest.approx(12.00)
    assert cost_in_dollars(usage, "claude-haiku-5-5") == pytest.approx(0.60)


def attempt(kind: str, model: str | None, tokens_in: int, tokens_out: int, cache_read: int = 0) -> dict:
    return {"type": kind, "model": model, "input_tokens": tokens_in, "output_tokens": tokens_out,
            "cache_read_input_tokens": cache_read, "cache_creation_input_tokens": 0}


def test_each_attempt_of_a_call_is_priced_at_the_rate_of_the_model_that_ran_it():
    """A request the requested model declines can be answered by a fallback model in the same call: the top-level
    counts are then the answer's only, and usage.iterations has every attempt."""
    def usage(*attempts):
        return BetaUsage.model_validate({"input_tokens": 1_000_000, "output_tokens": 1_000_000,
                                         "iterations": list(attempts)})

    one = usage(attempt("message", None, 1_000_000, 1_000_000))   # as every reply of this project came
    declined_then_answered = usage(attempt("message", "claude-opus-5-5", 1_000_000, 100_000),
                                   attempt("fallback_message", "claude-opus-4-8", 1_000_000, 1_000_000))
    credit = usage(attempt("message", "claude-opus-5-5", 1_000_000, 0),
                   attempt("fallback_message", "claude-opus-5", 0, 1_000_000, cache_read=1_000_000))
    unknown = usage(attempt("message", "claude-opus-5-5", 0, 0),
                    attempt("fallback_message", "claude-new", 0, 1_000_000))
    assert cost_in_dollars(one, "claude-opus-5-5") == pytest.approx(24.00)
    assert cost_in_dollars(declined_then_answered, "claude-opus-5-5") == pytest.approx(4.00 + 2.00 + 5.00 + 25.00)
    assert cost_in_dollars(credit, "claude-opus-5-5") == pytest.approx(4.00 + 0.50 + 25.00)
    assert cost_in_dollars(unknown, "claude-opus-5-5") == pytest.approx(50.00)    # counted high


def test_the_whole_claim_is_timed_not_just_the_api_call(tmp_path):
    setup = new_run(tmp_path)
    run_one(FakeClient(["claim_0006"]), "claim_0006", setup, tmp_path)
    record = json.loads((tmp_path / "claims" / "claim_0006.json").read_text())
    assert record["total_seconds"] >= record["seconds"]


def test_the_summary_chooses_the_cheapest_of_equally_accurate_runs(tmp_path, monkeypatch):
    claims = ["claim_0006", "claim_0038"]
    monkeypatch.setattr("evals.model_selection.dev_cms1500_claim_ids", lambda: claims)
    rows = []
    for name, model in (("opus_pdf_medium", "claude-opus-5-5"), ("haiku_pdf_medium", "claude-haiku-5-5")):
        setup = new_run(tmp_path / name, model)
        for c in claims:
            run_one(FakeClient(claims), c, setup, tmp_path / name)
        rows.extend(run_summary(tmp_path / name))

    assert {r["claims"] for r in rows} == {"digital", "all"}      # no scanned claims in this test's dev set
    assert all(r["value_accuracy"] == 1.0 and r["perfect_claims"] == 2 for r in rows)
    best, pooled = choose(rows)
    assert best["model"] == "claude-haiku-5-5"  # same pooled accuracy, ~40x cheaper
    assert pooled["claude-opus-5-5"]["accuracy"] == pooled["claude-haiku-5-5"]["accuracy"] == 1.0
    assert "Chosen: **Haiku 5.5, pdf view, effort medium**" in summary_markdown(rows)


def test_nothing_is_chosen_while_a_run_is_incomplete_and_no_model_drops_out_silently(tmp_path, monkeypatch):
    claims = ["claim_0006", "claim_0038"]
    monkeypatch.setattr("evals.model_selection.dev_cms1500_claim_ids", lambda: claims)
    rows = []
    for name, model, client in (("opus_pdf_medium", "claude-opus-5-5", FakeClient(claims)),
                                ("haiku_pdf_medium", "claude-haiku-5-5", FakeClient(claims, stop_reason="max_tokens"))):
        setup = new_run(tmp_path / name, model)
        run_one(client, claims[0], setup, tmp_path / name)
        run_one(FakeClient(claims), claims[1], setup, tmp_path / name)
        rows.extend(run_summary(tmp_path / name))

    summary = summary_markdown(rows)  # Haiku: one claim cut off, so its only run is incomplete
    assert "Chosen:" not in summary
    assert ("Not chosen yet: every run must be complete first. Incomplete: "
            "haiku_pdf_medium (incomplete: 1/2 claims, 1 failed).") in summary
    assert "Opus 5.5 1 runs / " in summary and ", Haiku 5.5 no complete run." in summary


def test_compare_refuses_two_runs_with_no_claim_in_common(tmp_path, monkeypatch):
    monkeypatch.setattr("evals.model_selection.MODEL_SELECTION_DIR", tmp_path)
    for name, stop_reason in (("ok_run", "end_turn"), ("cut_off_run", "max_tokens")):
        setup = new_run(tmp_path / name)
        run_one(FakeClient(["claim_0006"], stop_reason=stop_reason), "claim_0006", setup, tmp_path / name)
    with pytest.raises(SystemExit, match="no extracted claim in common"):
        cmd_compare(SimpleNamespace(run_a="ok_run", run_b="cut_off_run"))


def test_the_model_is_chosen_on_pooled_accuracy_not_on_one_lucky_run(monkeypatch):
    def row(model, run, right, cost):
        return {"run": run, "model": model, "view": "pdf", "effort": "low", "claims": "all", "claims_expected": 2,
                "claims_extracted": 2, "claims_failed": 0,
                "printed_values_right": right, "printed_values_total": 100, "value_accuracy": right / 100,
                "perfect_claims": 2 if right == 100 else 1, "hallucinated_values": 0, "avg_cost": cost,
                "avg_latency_s": 5.0, "_errors": Counter()}

    rows = [
        row("claude-sonnet-5-5", "lucky", 100, 0.03),   # one lucky perfect run...
        row("claude-sonnet-5-5", "a", 99, 0.03),        # ...but errors in the others
        row("claude-sonnet-5-5", "b", 99, 0.03),
        row("claude-opus-5-5", "c", 100, 0.06),         # never wrong
        row("claude-opus-5-5", "d", 100, 0.05),
    ]
    monkeypatch.setattr("evals.model_selection.dev_cms1500_claim_ids", lambda: ["claim_0006", "claim_0038"])
    best, _ = choose(rows)
    assert (best["model"], best["run"]) == ("claude-opus-5-5", "d")  # best model, then its cheapest run


# =============================================================================
# Scanned and faxed claims
# =============================================================================


def test_text_views_refuse_a_scanned_claim_and_the_harness_skips_them():
    scanned = [c for c in dev_cms1500_claim_ids() if not has_text_layer(c)]
    assert scanned, "the dev set should contain scanned and faxed claims"
    with pytest.raises(ValueError, match="no text layer"):
        content_blocks(pdf_path(scanned[0]), "layout")
    assert len(content_blocks(pdf_path(scanned[0]), "image")) >= 1   # one image block per page
    assert set(claims_for("layout")) == set(dev_cms1500_claim_ids()) - set(scanned)
    assert claims_for("image") == claims_for("pdf") == dev_cms1500_claim_ids()


def test_the_report_breaks_results_down_by_capture(tmp_path):
    setup = new_run(tmp_path)
    fax = next(c for c in dev_cms1500_claim_ids() if not has_text_layer(c))
    claims = ["claim_0006", fax]
    for c in claims:
        run_one(FakeClient(claims), c, setup, tmp_path)
    settings, records, scores = load_run(tmp_path)
    report = "\n".join(build_report("test", settings, records, scores))
    assert "BY CAPTURE AND SEVERITY" in report and "  digital " in report
    rows = {r["claims"]: r for r in run_summary(tmp_path)}
    assert [rows[s]["claims_extracted"] for s in ("scanned", "digital", "all")] == [1, 1, 2]
    assert rows["scanned"]["value_accuracy"] == rows["digital"]["value_accuracy"] == 1.0
    assert rows["all"]["printed_values_total"] == rows["scanned"]["printed_values_total"] + rows["digital"]["printed_values_total"]


def test_a_text_view_run_is_reported_on_digital_claims_only(tmp_path):
    (tmp_path / "claims").mkdir()
    (tmp_path / "responses").mkdir()
    setup = run_setup("layout", "low")
    (tmp_path / "settings.json").write_text(json.dumps({"setup": setup, "git_commit": "x", "started": "now"}))
    rows = run_summary(tmp_path)
    assert [r["claims"] for r in rows] == ["digital"]
    assert rows[0]["claims_expected"] == len([c for c in dev_cms1500_claim_ids() if has_text_layer(c)])


def test_the_summary_refuses_runs_that_are_not_comparable():
    def row(run, claims, prompt="p1", effort="medium"):
        return {"run": run, "model": "claude-opus-5-5", "view": "pdf", "effort": effort, "claims": claims,
                "prompt": prompt}

    check_comparable([row("opus_pdf_medium", "digital"), row("opus_pdf_medium", "all")])   # one run: fine
    with pytest.raises(SystemExit, match="more than one run"):    # the same setup twice
        check_comparable([row("opus_pdf_medium", "all"), row("opus_pdf_medium_repeat", "all")])
    with pytest.raises(SystemExit, match="different prompts"):
        check_comparable([row("opus_pdf_medium", "all"), row("opus_pdf_low", "all", prompt="p2", effort="low")])


def test_a_run_answered_partly_by_a_fallback_model_is_never_chosen(monkeypatch):
    def row(run, cost, fallback):
        return {"run": run, "model": "claude-opus-5-5", "view": "pdf", "effort": "low", "claims": "all",
                "claims_expected": 2, "claims_extracted": 2, "claims_failed": 0, "answers_from_other_model": fallback,
                "printed_values_right": 100, "printed_values_total": 100, "value_accuracy": 1.0, "perfect_claims": 2,
                "hallucinated_values": 0, "avg_cost": cost, "avg_latency_s": 5.0, "_errors": Counter()}

    best, _ = choose([row("cheap_but_fallback", 0.01, 1), row("clean", 0.05, 0)])
    assert best["run"] == "clean"


def test_a_run_that_cannot_read_scans_is_never_chosen(monkeypatch):
    def row(view, claims, extracted, cost):
        return {"run": view, "model": "claude-opus-5-5", "view": view, "effort": "low", "claims": claims,
                "claims_expected": extracted, "claims_extracted": extracted, "claims_failed": 0,
                "printed_values_right": 50 * extracted,
                "printed_values_total": 50 * extracted, "value_accuracy": 1.0, "perfect_claims": extracted,
                "hallucinated_values": 0, "avg_cost": cost, "avg_latency_s": 5.0, "_errors": Counter()}

    monkeypatch.setattr("evals.model_selection.dev_cms1500_claim_ids", lambda: ["claim_0006", "claim_0252"])
    # layout: cheaper and perfect on the digital claim, but it cannot read the fax, so it has no row for all claims
    best, _ = choose([row("layout", "digital", 1, 0.01), row("image", "digital", 1, 0.05), row("image", "all", 2, 0.05)])
    assert best["view"] == "image"
