"""Saved results must describe the code that reports them.

Every run records its setup: the model, the effort, the view, a fingerprint of
the prompts, and a fingerprint of the whole request (llm.request_fingerprint).
Resuming a run, and every report, compare it with what today's code would
send, and refuse results made by other code, or results that do not say which
code made them. These tests pin the CMS-1500 requests that the saved CMS-1500
results were made with, and show that each check fires.
"""

import io
import json
import re
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageOps

from evals import model_selection, checks_eval, reread_eval, review_eval
from intake import extractor, form_layout, pdf_views, reread
from intake.config import DEFAULT_EFFORT, MODEL, dev_cms1500_claim_ids, pdf_path
from intake.crops import is_scanned
from intake.form_layout import BOX24_COLUMNS, LINES_PER_PAGE
from intake.llm import request_fingerprint
from intake.normalize import to_claim
from intake.pdf_views import to_base64
from intake.schema import load_answer_key
from intake.verify import plan_second_reading, read_text_layer, second_reading
from tests.pictures import measured_pictures
from tests.test_review import PartsClient, perfect_replies

# =============================================================================
# 1. The CMS-1500 requests are pinned
# =============================================================================
# These are the CMS-1500 requests of the final evaluation. The saved dev results
# (model selection, re-read, review) were made with the same requests but for one sentence: the
# top description of the extraction schema read "Every v1 core value of one
# CMS-1500 claim, copied as printed (all pages)." (prompt fingerprints
# cb2e588427c5 and ec142fa50ec7, as their reports record). The re-read and
# second-reading requests did not change; their prompt fingerprint covers the
# whole extraction schema, so it changed too. Today's code therefore refuses to
# rebuild those dev reports; the code of commit caed285 still rebuilds them.
# The page pictures are hashed pixel by pixel, as rendered on Windows with the
# pinned pypdfium2 and Pillow. Other systems draw the forms' fonts differently
# (tests/pictures.py), so the requests with page pictures are checked on Windows.
# If one of these tests fails, the CMS-1500 request changed, and results made
# before no longer describe the code: run them again. Never update the numbers
# here without saying which saved results they leave behind.

PROMPTS = {"extractor": "c8906b08023c", "reread": "38a22352dde5"}
EXTRACTION_REQUESTS = {  # (model, view, effort) -> request fingerprint: the 18 model-selection setups
    ("claude-opus-5-5", "pdf", "low"): "60f2a64dc373",
    ("claude-opus-5-5", "pdf", "medium"): "1820a85bff1b",
    ("claude-opus-5-5", "image", "low"): "a8775d0194b0",
    ("claude-opus-5-5", "image", "medium"): "e4fe46367c88",
    ("claude-opus-5-5", "layout", "low"): "31c7546df8b3",
    ("claude-opus-5-5", "layout", "medium"): "d6682187f6ee",
    ("claude-sonnet-5-5", "pdf", "low"): "9656a92c4f4e",
    ("claude-sonnet-5-5", "pdf", "medium"): "90f2da38673b",
    ("claude-sonnet-5-5", "image", "low"): "23d3b24c0de5",
    ("claude-sonnet-5-5", "image", "medium"): "48cd3e9faa50",
    ("claude-sonnet-5-5", "layout", "low"): "9ff9598fde70",
    ("claude-sonnet-5-5", "layout", "medium"): "88c4b61ec032",
    ("claude-haiku-5-5", "pdf", "low"): "4fd861ca8808",
    ("claude-haiku-5-5", "pdf", "medium"): "1d25973637e9",
    ("claude-haiku-5-5", "image", "low"): "4aaa2243b15c",
    ("claude-haiku-5-5", "image", "medium"): "30eba019dd41",
    ("claude-haiku-5-5", "layout", "low"): "fade0ceccda2",
    ("claude-haiku-5-5", "layout", "medium"): "620a9c0421e1",
}
REREAD_REQUEST = "4cf13a03c7b1"  # every kind of re-read question, on claim_0170 and claim_0252
SECOND_READING_REQUEST = "65030ed9e3bb"  # the second reading of claim_0252


def test_the_cms1500_prompts_are_unchanged():
    assert model_selection.prompt_fingerprint() == PROMPTS["extractor"]
    assert reread.prompt_fingerprint() == PROMPTS["reread"]


@pytest.mark.parametrize("model, view, effort", [
    pytest.param(*setup, marks=measured_pictures if setup[1] == "image" else ())
    for setup in sorted(EXTRACTION_REQUESTS)])
def test_the_cms1500_extraction_requests_are_unchanged(model, view, effort):
    setup = model_selection.run_setup(view, effort, model)
    assert setup == {"model": model, "view": view, "effort": effort, "prompt_fingerprint": PROMPTS["extractor"],
                     "request_fingerprint": EXTRACTION_REQUESTS[(model, view, effort)]}


@measured_pictures
def test_the_cms1500_re_read_and_second_reading_requests_are_unchanged():
    common = {"model": MODEL, "effort": DEFAULT_EFFORT, "prompt_fingerprint": PROMPTS["reread"]}
    assert reread_eval.setup() == {**common, "request_fingerprint": REREAD_REQUEST}
    assert review_eval.setup() == {**common, "request_fingerprint": SECOND_READING_REQUEST}


class CapturingClient:
    """Records the request instead of sending it, and stops the caller there."""

    def __init__(self):
        self.requests = []
        self.beta = self.messages = self

    def create(self, **request):
        self.requests.append(request)
        raise RuntimeError("captured, not sent")


@pytest.mark.parametrize("view", ["pdf", pytest.param("image", marks=measured_pictures), "layout"])
def test_the_extractor_sends_exactly_the_requests_that_are_fingerprinted(view):
    client = CapturingClient()
    claims = [model_selection.FINGERPRINT_CLAIM] + ([] if view == "layout" else [model_selection.FINGERPRINT_SCAN])
    for claim_id in claims:  # the digital claim, and the faxed one for the views that read scans
        with pytest.raises(RuntimeError, match="captured"):
            extractor.extract_claim(client, claim_id, view=view, effort="low")
    assert len(client.requests) == len(claims)
    assert request_fingerprint(client.requests) == EXTRACTION_REQUESTS[(MODEL, view, "low")]


def test_the_fingerprint_claims_are_one_digital_and_one_scanned_claim():
    assert not is_scanned(pdf_path(model_selection.FINGERPRINT_CLAIM))
    assert is_scanned(pdf_path(model_selection.FINGERPRINT_SCAN))


def _every_question(claim_id: str):
    """(flags, first reading) pairs that make the re-read ask every kind of question (see reread_eval.setup)."""
    first_raw, n_pages = reread._made_up_first_reading(claim_id)
    return n_pages, [(flags, first_raw) for flags in reread.every_question_flags(n_pages)]


@pytest.mark.parametrize("claim_id", reread_eval.FINGERPRINT_CLAIMS)
def test_the_re_read_fingerprint_asks_every_kind_of_question(claim_id):
    n_pages, ((every, first_raw), (whole_box_21, _)) = _every_question(claim_id)
    items = reread.plan_reread(claim_id, every, first_raw).items
    asked = [item.target for item in items]
    assert len(asked) == len(set(asked))
    assert set(asked) == ({("header", path) for path in reread.HEADER_ITEMS}
                          | {("diagnosis", slot) for slot in range(len(reread.LETTERS))}
                          | {("column", name, page) for name in BOX24_COLUMNS for page in range(n_pages)})
    rows = {item.page: item.rows for item in items if item.target[0] == "column"}
    assert rows == {**{page: LINES_PER_PAGE for page in range(n_pages - 1)}, n_pages - 1: LINES_PER_PAGE - 1}
    assert [item.target for item in reread.plan_reread(claim_id, whole_box_21, first_raw).items] == [("diagnoses",)]


@pytest.mark.parametrize("claim_id", reread_eval.FINGERPRINT_CLAIMS)
def test_the_re_read_fingerprint_routes_every_value_of_the_claim(claim_id):
    routes = dict((path, questions) for path, questions in reread.question_routes(claim_id))
    last_page = reread.page_count(str(pdf_path(claim_id))) - 1
    assert routes["billing_provider.address.zip"] == [["33", 0, ["header", "billing_provider"]]]
    assert routes["insured.name.last"] == [["4", 0, ["header", "insured.name"]]]  # empty in both claims' keys
    assert routes["total_charge"] == [["28", last_page, ["header", "total_charge"]]]  # printed on the last page
    assert routes["diagnosis_codes[11]"] == [["21", 0, ["diagnosis", 11]]]
    assert routes["service_lines[6].charges"] == [["24:charges", 1, ["column", "charges", 1]]]
    assert routes["service_lines"] == []  # no single box to zoom into


def test_the_routes_cover_every_value_of_every_dev_claim():
    routed = {re.sub(r"\[\d+\]", "[]", path) for path, _ in reread.question_routes(model_selection.FINGERPRINT_CLAIM)}
    for claim_id in dev_cms1500_claim_ids():
        claim = load_answer_key(claim_id).model_dump(mode="json")
        assert {re.sub(r"\[\d+\]", "[]", path) for path in reread._paths(claim)} <= routed, claim_id


@pytest.mark.parametrize("claim_id", reread_eval.FINGERPRINT_CLAIMS)
def test_the_re_read_sends_exactly_the_requests_that_are_fingerprinted(claim_id):
    for flags, first_raw in _every_question(claim_id)[1]:
        client = CapturingClient()
        with pytest.raises(RuntimeError, match="captured"):
            reread.reread_claim(client, claim_id, first_raw, load_answer_key(claim_id), [], flags,
                                model=MODEL, effort=DEFAULT_EFFORT)
        plan = reread.plan_reread(claim_id, flags, first_raw, model=MODEL, effort=DEFAULT_EFFORT)
        assert request_fingerprint(client.requests) == request_fingerprint([plan.request])


def test_the_second_reading_sends_exactly_the_requests_that_are_fingerprinted():
    claim_id = review_eval.FINGERPRINT_CLAIM
    client = PartsClient(perfect_replies(claim_id))  # answers every request, so all of them are sent
    evidence = second_reading(client, claim_id, model=MODEL, effort=DEFAULT_EFFORT)
    assert evidence.error is None
    plans = plan_second_reading(claim_id, model=MODEL, effort=DEFAULT_EFFORT)
    assert len(client.requests) == len(plans) == 3  # boxes outside box 24, then box 24 on each of the 2 pages
    assert request_fingerprint(client.requests) == request_fingerprint([plan.request for plan in plans])


# =============================================================================
# 2. What the request fingerprint sees
# =============================================================================


def _png(width: int, height: int, compress_level: int, seed: int = 0) -> bytes:
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG", compress_level=compress_level)
    return buffer.getvalue()


def _request(png: bytes, max_tokens: int = 8000) -> dict:
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": to_base64(png)}}
    return {"model": MODEL, "max_tokens": max_tokens, "system": "Rules.",
            "messages": [{"role": "user", "content": [image, {"type": "text", "text": "Read it."}]}]}


def test_the_fingerprint_sees_every_setting_but_not_how_a_png_is_compressed():
    base = request_fingerprint([_request(_png(120, 60, 9))])
    assert _png(120, 60, 1) != _png(120, 60, 9)  # the same picture, other bytes
    assert request_fingerprint([_request(_png(120, 60, 1))]) == base
    assert request_fingerprint([_request(_png(120, 61, 9))]) != base  # another size: another dpi or crop
    assert request_fingerprint([_request(_png(120, 60, 9, seed=1))]) != base  # same size, other pixels
    assert request_fingerprint([_request(_png(120, 60, 9), max_tokens=16000)]) != base
    assert request_fingerprint([_request(_png(120, 60, 9))] * 2) != base  # one more request
    assert request_fingerprint([_request(_png(120, 60, 9))], [["21", 0, 200, [0, 0, 10, 10]]]) != base
    assert (request_fingerprint([_request(_png(120, 60, 9))], [["21", 0, 200, [0, 0, 10, 10]]])
            != request_fingerprint([_request(_png(120, 60, 9))], [["21", 0, 200, [0, 1, 10, 11]]]))


def test_the_fingerprint_sees_the_dpi_of_the_page_pictures(monkeypatch):
    render = pdf_views.render_page_images
    monkeypatch.setattr(pdf_views, "render_page_images", lambda pdf, dpi=150: render(pdf, dpi))
    setup = model_selection.run_setup("image", "low")
    assert setup["request_fingerprint"] != EXTRACTION_REQUESTS[(MODEL, "image", "low")]


def test_the_fingerprint_sees_a_page_picture_turned_upside_down(monkeypatch):
    render = pdf_views.render_page_images

    def upside_down(*args, **kwargs):
        pages = []
        for png in render(*args, **kwargs):
            buffer = io.BytesIO()
            ImageOps.flip(Image.open(io.BytesIO(png))).save(buffer, format="PNG")
            pages.append(buffer.getvalue())
        return pages

    monkeypatch.setattr(pdf_views, "render_page_images", upside_down)
    setup = model_selection.run_setup("image", "low")
    assert setup["request_fingerprint"] != EXTRACTION_REQUESTS[(MODEL, "image", "low")]


def test_the_fingerprint_sees_any_word_sent_to_the_llm_model(monkeypatch):
    monkeypatch.setattr(extractor, "USER_INSTRUCTION", extractor.USER_INSTRUCTION + " ")
    setup = model_selection.run_setup("pdf", "low")
    assert setup["request_fingerprint"] != EXTRACTION_REQUESTS[(MODEL, "pdf", "low")]


def test_the_fingerprints_see_where_a_close_up_is_cut(monkeypatch):
    region = form_layout.BOXES["21"]
    monkeypatch.setitem(form_layout.BOXES, "21", replace(region, top=region.top + 1, bottom=region.bottom + 1))
    assert reread_eval.setup()["request_fingerprint"] != REREAD_REQUEST
    assert review_eval.setup()["request_fingerprint"] != SECOND_READING_REQUEST


def test_the_fingerprint_sees_a_change_made_only_for_scanned_claims(monkeypatch):
    # The digital claim's request stays the same in both changes: only the scanned claim shows them.
    before = {view: model_selection.run_setup(view, "low")["request_fingerprint"] for view in ("pdf", "image")}
    render = pdf_views.render_page_images

    def sharper_scans(pdf, *args, **kwargs):  # scans rendered at the fax's own 204 dpi, digital claims unchanged
        return render(pdf, 204) if is_scanned(pdf) else render(pdf, *args, **kwargs)

    monkeypatch.setattr(pdf_views, "render_page_images", sharper_scans)
    assert model_selection.run_setup("image", "low")["request_fingerprint"] != before["image"]
    monkeypatch.setattr(pdf_views, "render_page_images", render)

    blocks = extractor.content_blocks

    def scans_as_pictures(pdf, view):  # the pdf view sends scans as page pictures
        return blocks(pdf, "image" if view == "pdf" and is_scanned(pdf) else view)

    monkeypatch.setattr(extractor, "content_blocks", scans_as_pictures)
    assert model_selection.run_setup("pdf", "low")["request_fingerprint"] != before["pdf"]


def test_the_re_read_fingerprint_sees_a_question_that_counts_the_rows(monkeypatch):
    # The made-up first reading has one line less on its last page, so a column of 5 rows is asked too.
    before = reread_eval.setup()["request_fingerprint"]
    item = reread._column_item

    def counted(name, page, rows):  # the question says how many rows the first reading has
        made = item(name, page, rows)
        return replace(made, what=made.what.replace(f"{LINES_PER_PAGE} service-line rows", f"{rows} service-line rows"))

    monkeypatch.setattr(reread, "_column_item", counted)
    assert reread_eval.setup()["request_fingerprint"] != before


def test_the_re_read_fingerprint_sees_where_a_flag_on_part_of_a_box_goes(monkeypatch):
    # Real flags often name part of a box (billing_provider.address.zip for box 33): the made-up
    # flags never do, so only the routes in the fingerprint show this change.
    before = reread_eval.setup()["request_fingerprint"]
    target = reread._target

    def whole_boxes_only(path):  # a flag on part of a box no longer finds its box
        found = target(path)
        return None if found and found[0] == "header" and path != found[1] else found

    monkeypatch.setattr(reread, "_target", whole_boxes_only)
    assert reread_eval.setup()["request_fingerprint"] != before


def test_the_re_read_fingerprint_sees_how_plan_reread_builds_its_request(monkeypatch):
    build = reread.build_plan
    monkeypatch.setattr(reread, "build_plan", lambda *args, **kwargs: build(*args, **{**kwargs, "max_tokens": 2000}))
    assert reread_eval.setup()["request_fingerprint"] != REREAD_REQUEST


def test_the_re_read_fingerprint_sees_the_questions_about_single_diagnosis_slots(monkeypatch):
    monkeypatch.setattr(reread, "LETTERS", reread.LETTERS[1:] + "M")  # every slot asked under the wrong letter
    assert reread_eval.setup()["request_fingerprint"] != REREAD_REQUEST


# =============================================================================
# 3. Comparing a saved setup with today's
# =============================================================================

NOW = {"model": MODEL, "effort": "low", "prompt_fingerprint": "p1", "request_fingerprint": "r1"}


def test_the_differences_name_what_changed():
    assert model_selection.setup_differences(NOW, NOW) == []
    assert model_selection.setup_differences({**NOW, "request_fingerprint": "r0"}, NOW) == [
        "request_fingerprint: saved r0, now r1"]
    assert model_selection.setup_differences({**NOW, "effort": "medium", "form": "UB-04"}, NOW) == [
        "effort: saved medium, now low", "form: saved UB-04, now None"]


def test_a_setup_that_does_not_record_its_request_differs():
    unrecorded = {key: value for key, value in NOW.items() if key != "request_fingerprint"}
    assert model_selection.setup_differences(unrecorded, NOW) == ["request_fingerprint: saved None, now r1"]


# =============================================================================
# 4. Every report refuses results made by other code
# =============================================================================

STALE = "000000000000"


def _write_settings(run_dir, setup: dict) -> None:
    (run_dir / "settings.json").write_text(json.dumps({"setup": setup, "git_commit": "x", "started": "now"}))


def _saved_run(run_dir, setup: dict, claim_id: str = "claim_0006"):
    """A model-selection run folder with one claim, saved the way run_one saves it (read from the text layer)."""
    (run_dir / "claims").mkdir(parents=True)
    _write_settings(run_dir, setup)
    raw = read_text_layer(pdf_path(claim_id))
    claim, problems = to_claim(raw)
    record = {"claim_id": claim_id, "status": "ok", "error": None, "stop_reason": "end_turn", "served_model": MODEL,
              "input_tokens": 0, "output_tokens": 0, "cost": 0.0, "seconds": 0.0, "total_seconds": 0.0,
              "raw": raw.model_dump(mode="json"), "claim": claim.model_dump(mode="json"),
              "problems": [asdict(p) for p in problems]}
    (run_dir / "claims" / f"{claim_id}.json").write_text(json.dumps(record))
    return run_dir


def test_a_run_is_reported_only_while_it_describes_todays_code(tmp_path):
    setup = model_selection.run_setup("pdf", "low")
    run = _saved_run(tmp_path / "opus_pdf_low", setup)
    _, _, scores = model_selection.load_run(run)
    assert scores["claim_0006"].perfect
    for key in ("prompt_fingerprint", "request_fingerprint"):
        _write_settings(run, {**setup, key: STALE})
        with pytest.raises(SystemExit, match=f"{key}: saved {STALE}"):
            model_selection.load_run(run)
    _write_settings(run, {key: value for key, value in setup.items() if key != "request_fingerprint"})
    with pytest.raises(SystemExit, match="request_fingerprint: saved None"):
        model_selection.load_run(run)  # nobody can tell which request made it


def test_a_run_is_refused_when_todays_code_converts_its_readings_differently(tmp_path):
    run = _saved_run(tmp_path / "opus_pdf_low", model_selection.run_setup("pdf", "low"))
    path = run / "claims" / "claim_0006.json"
    record = json.loads(path.read_text())
    record["claim"]["total_charge"] += 1  # as if an older normalize.py had converted it
    path.write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="converts 1 of its saved readings differently"):
        model_selection.load_run(run)


def test_reread_and_review_refuse_model_selection_runs_that_no_longer_describe_the_code(tmp_path, monkeypatch):
    setup = model_selection.run_setup("pdf", "low")
    _saved_run(tmp_path / "model_selection" / "opus_pdf_low", {**setup, "request_fingerprint": STALE})
    _point_reread_and_review_at(tmp_path, monkeypatch)  # nothing saved there: only the model-selection run is stale
    for module in (reread_eval, review_eval):
        monkeypatch.setattr(module, "MODEL_SELECTION_DIR", tmp_path / "model_selection")
    with pytest.raises(SystemExit, match=f"request_fingerprint: saved {STALE}"):
        reread_eval.flagged_jobs()
    with pytest.raises(SystemExit, match=f"request_fingerprint: saved {STALE}"):
        review_eval.grade_all()


def _point_reread_and_review_at(folder, monkeypatch) -> None:
    monkeypatch.setattr(reread_eval, "REREAD_EVAL_DIR", folder / "REREAD_EVAL_DIR")
    monkeypatch.setattr(review_eval, "REVIEW_EVAL_DIR", folder / "REVIEW_EVAL_DIR")
    monkeypatch.setattr(review_eval, "READINGS_DIR", folder / "REVIEW_EVAL_DIR" / "second_readings")


@pytest.mark.parametrize("module, folder", [(reread_eval, "REREAD_EVAL_DIR"), (review_eval, "REVIEW_EVAL_DIR")])
def test_reread_and_review_refuse_their_own_results_made_with_another_setup(tmp_path, monkeypatch, module, folder):
    _point_reread_and_review_at(tmp_path, monkeypatch)
    module.check_saved()  # nothing saved yet: nothing to check
    (tmp_path / folder).mkdir()
    _write_settings(tmp_path / folder, module.setup())
    module.check_saved()
    _write_settings(tmp_path / folder, {**module.setup(), "prompt_fingerprint": STALE})
    with pytest.raises(SystemExit, match=f"prompt_fingerprint: saved {STALE}"):
        module.check_saved()


def _no_api_call(*args, **kwargs):
    raise AssertionError("a test must never reach the API")


ARGS = SimpleNamespace(run="opus_pdf_low", run_a="opus_pdf_low", run_b="opus_pdf_low", view="pdf", effort="low",
                       model=MODEL, limit=None, workers=1)
REREAD_AND_REVIEW_COMMANDS = {
    reread_eval: ("REREAD_EVAL_DIR", ["cmd_estimate", "cmd_run", "cmd_redecide", "cmd_report"]),
    review_eval: ("REVIEW_EVAL_DIR", ["cmd_estimate", "cmd_run", "cmd_report"])}


def _no_api_calls_and_no_reports(tmp_path, monkeypatch) -> None:
    for module in (model_selection, reread_eval, review_eval):
        monkeypatch.setattr(module, "get_client", _no_api_call)
    for module in (model_selection, checks_eval, reread_eval, review_eval):
        monkeypatch.setattr(module, "MODEL_SELECTION_DIR", tmp_path / "model_selection")
    for module in (model_selection, checks_eval, reread_eval, review_eval):
        monkeypatch.setattr(module, "RESULTS_DIR", tmp_path / "results")
    _point_reread_and_review_at(tmp_path, monkeypatch)


def test_every_command_refuses_stale_results_before_any_api_call(tmp_path, monkeypatch):
    _no_api_calls_and_no_reports(tmp_path, monkeypatch)
    args = ARGS

    # Model selection and the checks: a run made with another setup is never resumed, scored, compared or summarized
    _saved_run(tmp_path / "model_selection" / "opus_pdf_low", {**model_selection.run_setup("pdf", "low"),
                                                     "prompt_fingerprint": STALE})
    for command in (model_selection.cmd_run, model_selection.cmd_score, model_selection.cmd_compare,
                    model_selection.cmd_summary, lambda _args: checks_eval.main()):
        with pytest.raises(SystemExit, match=f"prompt_fingerprint: saved {STALE}"):
            command(args)
    assert not (tmp_path / "results").exists()

    # Re-read and review: every command, when their own saved results are stale
    for module, (folder, names) in REREAD_AND_REVIEW_COMMANDS.items():
        (tmp_path / folder).mkdir()
        _write_settings(tmp_path / folder, {**module.setup(), "prompt_fingerprint": STALE})
        for name in names:
            with pytest.raises(SystemExit,
                               match=f"outputs/{folder.removesuffix('_DIR').lower()} was made with another setup"):
                getattr(module, name)(args)

    # The review report also replays the saved re-reads: it refuses them when they are stale
    _write_settings(tmp_path / "REVIEW_EVAL_DIR", review_eval.setup())
    with pytest.raises(SystemExit, match="outputs/reread_eval was made with another setup"):
        review_eval.cmd_report(args)
    assert not (tmp_path / "results").exists()


def test_a_run_is_resumed_only_while_todays_code_converts_its_readings_the_same_way(tmp_path, monkeypatch):
    _no_api_calls_and_no_reports(tmp_path, monkeypatch)
    run = _saved_run(tmp_path / "model_selection" / "opus_pdf_low", model_selection.run_setup("pdf", "low"))
    path = run / "claims" / "claim_0006.json"
    record = json.loads(path.read_text())
    record["claim"]["total_charge"] += 1  # as if an older normalize.py had converted it
    path.write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="converts 1 of its saved readings differently"):
        model_selection.cmd_run(ARGS)


def test_saved_results_that_do_not_say_which_setup_made_them_are_refused(tmp_path, monkeypatch):
    _no_api_calls_and_no_reports(tmp_path, monkeypatch)

    # Model selection: saved claims without a settings.json are never taken over by a new run
    run = _saved_run(tmp_path / "model_selection" / "opus_pdf_low", model_selection.run_setup("pdf", "low"))
    (run / "settings.json").unlink()
    with pytest.raises(SystemExit, match="no settings.json"):
        model_selection.cmd_run(ARGS)
    assert not (run / "settings.json").exists()
    with pytest.raises(SystemExit, match="No run found"):
        model_selection.load_run(run)

    # Re-read and review: saved re-reads or second readings without a settings.json
    for folder, saved in (("REREAD_EVAL_DIR", "rereads/opus_pdf_low/claim_0006.json"),
                          ("REVIEW_EVAL_DIR", "second_readings/claim_0248.json")):
        (tmp_path / folder / saved).parent.mkdir(parents=True)
        (tmp_path / folder / saved).write_text("{}")
    for module, (folder, names) in REREAD_AND_REVIEW_COMMANDS.items():
        for name in ["check_saved", *names]:
            with pytest.raises(SystemExit, match="no settings.json"):
                getattr(module, name)(*([] if name == "check_saved" else [ARGS]))
        assert not (tmp_path / folder / "settings.json").exists()
    assert not (tmp_path / "results").exists()
