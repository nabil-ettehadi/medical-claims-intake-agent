"""Tests for the command (intake/cli.py, python -m intake). Dev claims only; no API calls: fake clients
(tests/fake_readers.py) answer like a reader of the claim.

What must hold: nothing is sent before the user agrees; a run never loses a result it has; one file that
fails does not stop the others, and a key that does not work stops them all; the screen says what happened,
and never shows a value of a claim.
"""

import csv
import errno
import io
import json
import os
import signal
import subprocess
import sys
from types import SimpleNamespace

import anthropic
import httpx2
import pypdf
import pytest

from intake import __version__, cli, pipeline
from intake.cli import CannotRun, Meter, look_at, main, run_intake
from intake.config import REPO_ROOT, dev_claim_ids, manifest, pdf_path
from intake.forms import CMS1500, UB04
from intake import front_door
from intake.front_door import MARK, claim_folder, process_file, seal
from intake.llm import request_fingerprint
from intake.pipeline import to_json
from intake.review import ACCEPT, AUDIT, HIGH, REVIEW, ClaimReview, ReviewItem
from tests import test_reread
from tests.fake_readers import ReaderFake
from tests.test_final_eval import CMS_DIGITAL, CMS_PRINTED_ERROR, CMS_SCAN, UB_DIGITAL, UB_SCAN, api_error, change_last
from tests.test_front_door import CLEAN_I, CLEAN_P, PLANTED_BREAK, X12_DIR, secured, two_claims
from tests.test_review import typed_in_helvetica

ROWS = manifest()
REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


class Readers:
    """One client for the claims of a run: each request goes to the fake reader of its claim. A claim in
    `errors` gets its error instead of an answer."""

    def __init__(self, *claim_ids, errors: dict | None = None, **fakes):
        self.beta = self.messages = self
        self.readers = {c: fakes.get(c) or ReaderFake(c) for c in claim_ids}
        self.errors = errors or {}
        self.asked: list[str] = []

    def create(self, **request):
        key = request_fingerprint([request])
        [claim_id] = [c for c, reader in self.readers.items() if key in reader.answers()]
        self.asked.append(claim_id)
        if claim_id in self.errors:
            raise self.errors[claim_id]
        return self.readers[claim_id].create(**request)


@pytest.fixture(autouse=True)
def no_real_client(monkeypatch):
    """No test may reach the API, or wait for an answer from the keyboard."""
    monkeypatch.setattr(cli, "get_client", lambda: pytest.fail("the real client was asked for"))
    monkeypatch.setattr("builtins.input", lambda: pytest.fail("a question was asked"))


@pytest.fixture
def inbox(tmp_path):
    folder = tmp_path / "inbox"
    folder.mkdir()
    return folder


def put(folder, *claim_ids, kind: str = "pdf"):
    for claim_id in claim_ids:
        source = pdf_path(claim_id) if kind == "pdf" else X12_DIR / f"{claim_id}.837"
        (folder / source.name).write_bytes(source.read_bytes())
    return folder / source.name


def rows_of(out) -> list[dict]:
    with (out / "summary.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def saved(out, claim_id: str) -> dict:
    return json.loads((out / claim_id / "claim.json").read_text(encoding="utf-8"))


def lines_of(text: str) -> list[str]:
    """The screen's lines, without the times."""
    return [" ".join(line.split(" (")[0].split()) for line in text.splitlines() if line.strip()]


# =============================================================================
# 1. An electronic claim: code only
# =============================================================================


@pytest.mark.parametrize("claim_id, name", [(CLEAN_P, "837P (electronic professional claim)"),
                                            (CLEAN_I, "837I (electronic institutional claim)")])
def test_an_electronic_claim_needs_no_key_and_no_question(claim_id, name, inbox, tmp_path, capsys):
    path, out = put(inbox, claim_id, kind="837"), tmp_path / "out"
    assert main([str(path), "--out", str(out)]) == 0
    screen = capsys.readouterr().out
    assert f"Format     X12 {name}" in screen and "Route      plain code: no LLM call, no cost" in screen
    assert "Check      code  no problem found" in screen and "Decide     code  ACCEPTED" in screen
    assert "Done: 1 claim, 1 accepted, 0 for a person. LLM cost: $0.000." in screen
    assert saved(out, claim_id) == to_json(process_file(path)[0])
    [row] = rows_of(out)
    assert (row["file"], row["claim_id"], row["decision"]) == (path.name, claim_id, ACCEPT)
    assert (row["source"], row["items_to_check"], row["llm_calls"], float(row["cost_usd"])) == (name[:4], "0", "0", 0)


def test_an_electronic_claim_with_problems_goes_to_a_person(inbox, tmp_path, capsys):
    out = tmp_path / "out"
    run = run_intake(put(inbox, "claim_0034", kind="837"), out, verbose=True)
    screen = capsys.readouterr().out
    assert run.results[0].decision == REVIEW and (out / "claim_0034" / "review.md").exists()
    assert "Check      code  2 problems found" in screen and "NEEDS A PERSON: 2 items to check" in screen
    assert "- file problem [insured.id]" in screen and "- claim problem [service_lines[0].charges" in screen


def test_a_batch_file_gives_each_claim_its_folder_and_row(inbox, tmp_path, capsys):
    (inbox / "batch.837").write_bytes(two_claims())
    out = tmp_path / "out"
    run = run_intake(inbox / "batch.837", out)
    screen = capsys.readouterr().out
    assert "X12 837P (electronic professional claim), 2 claims" in screen
    assert "batch#1: ACCEPTED" in screen and "batch#2: ACCEPTED" in screen
    assert [r.claim_id for r in run.results] == ["batch#1", "batch#2"] == [row["claim_id"] for row in rows_of(out)]
    assert saved(out, "batch#2")["x12"]["clm01"] == "SECOND"


# =============================================================================
# 2. A claim the LLM reads: one line for each step
# =============================================================================


def test_a_digital_claim_step_by_step(inbox, tmp_path, capsys):
    path, out = put(inbox, CMS_DIGITAL), tmp_path / "out"
    run = run_intake(path, out, yes=True, client=Readers(CMS_DIGITAL))
    lines = lines_of(capsys.readouterr().out)
    assert lines == [
        "This file will be sent to the LLM over the Claude API. Estimated cost: about $0.06.",
        path.name,
        "Format digital PDF, 1 page",
        "Route the LLM reads it, code checks it",
        "1 Sort code CMS-1500",
        "2 Read LLM every box read",
        "3 Check code no problem found",
        "4 Re-read - not needed",
        "5 Verify code every value confirmed by the PDF's text layer",
        "6 Decide code ACCEPTED: every value has high confidence",
        lines[10],                                             # the cost: its seconds vary
        f"Saved {out / CMS_DIGITAL}",
        "Done: 1 claim, 1 accepted, 0 for a person. LLM cost: $0.014.",
        f"Summary: {out / 'summary.csv'}"]
    assert lines[10].startswith("Cost $0.014, 1 LLM call, ")
    assert saved(out, CMS_DIGITAL) == to_json(run.results[0]) and run.cost == run.results[0].cost
    assert sorted(p.name for p in (out / CMS_DIGITAL).iterdir()) == [MARK, "claim.json"]


def test_a_scan_with_a_misread_value_step_by_step(inbox, tmp_path, capsys):
    """The first reading misreads an NPI; the re-read and the second reading read it as printed."""
    first = test_reread.misread(CMS_SCAN, lambda raw: raw["billing_provider"].__setitem__(
        "npi", change_last(raw["billing_provider"]["npi"])))
    reader = ReaderFake(CMS_SCAN, first=first)
    run = run_intake(put(inbox, CMS_SCAN), tmp_path / "out", yes=True, verbose=True,
                     client=Readers(CMS_SCAN, **{CMS_SCAN: reader}))
    screen = capsys.readouterr().out
    lines = lines_of(screen)
    for line in ("Format scanned or faxed PDF, 1 page", "4 Re-read LLM from close-ups: 1 corrected",
                 "5 Verify LLM every value confirmed by a second reading",
                 "6 Decide code NEEDS A PERSON: 1 item to check", "- reading doubt [billing_provider.npi]"):
        assert line in lines
    assert "not passed: NPI has 10 digits and a valid check digit [billing_provider.npi]" in screen
    assert screen.count("LLM call: 2,000 tokens in, 300 out") == len(reader.requests) == 4
    [row] = rows_of(tmp_path / "out")
    assert row["llm_calls"] == "4" and float(row["cost_usd"]) == pytest.approx(run.results[0].cost)
    assert (tmp_path / "out" / CMS_SCAN / "review.md").exists()


def test_a_scan_the_two_readings_disagree_on(inbox, tmp_path, capsys):
    second = test_reread.misread(CMS_SCAN, lambda raw: raw["patient"].__setitem__("account_number", "XX99"))
    run_intake(put(inbox, CMS_SCAN), tmp_path / "out", yes=True,
               client=Readers(CMS_SCAN, **{CMS_SCAN: ReaderFake(CMS_SCAN, second=second)}))
    screen = capsys.readouterr().out
    assert "1 value not confirmed by a second reading" in screen and "NEEDS A PERSON: 1 item to check" in screen


@pytest.mark.parametrize("claim_id, verify, calls", [
    (UB_DIGITAL, "code every value confirmed by the PDF's text layer", 2),
    (UB_SCAN, "LLM every value confirmed by a second reading", None)])
def test_a_ub04_step_by_step(claim_id, verify, calls, inbox, tmp_path, capsys):
    client = Readers(claim_id)
    run = run_intake(put(inbox, claim_id), tmp_path / "out", yes=True, client=client)
    lines = lines_of(capsys.readouterr().out)
    assert "1 Sort code UB-04" in lines and f"5 Verify {verify}" in lines
    assert len(client.asked) == int(rows_of(tmp_path / "out")[0]["llm_calls"]) and calls in (None, len(client.asked))
    assert run.cost == pytest.approx(run.results[0].cost)      # the two calls side by side are both counted


def test_a_picture_is_read_like_a_scan(inbox, tmp_path, capsys):
    image = list(pypdf.PdfReader(pdf_path(CMS_SCAN)).pages[0]["/Resources"]["/XObject"].values())[0].get_object()
    path = inbox / f"{CMS_SCAN}.jpg"
    path.write_bytes(image._data)
    look = look_at(path)
    assert (look.form, look.pages, look.scanned, look.error) == (CMS1500, 1, True, None)
    run = run_intake(path, tmp_path / "out", yes=True, client=Readers(CMS_SCAN))
    assert "Format     picture of a paper form, 1 page" in capsys.readouterr().out
    assert run.results[0].decision == ACCEPT and rows_of(tmp_path / "out")[0]["source"] == "image"
    names = sorted(p.name for p in (tmp_path / "out" / CMS_SCAN).iterdir())
    assert names == [MARK, "claim.json", f"{CMS_SCAN}.pdf"]


class CutOff(Readers):
    """Every reply cut off: no usable reading, the claim goes to a person."""

    def create(self, **request):
        return super().create(**request).model_copy(update={"stop_reason": "max_tokens"})


def test_a_reading_that_was_cut_off_goes_to_a_person(inbox, tmp_path, capsys):
    run = run_intake(put(inbox, CMS_DIGITAL), tmp_path / "out", yes=True, client=CutOff(CMS_DIGITAL))
    screen = capsys.readouterr().out
    assert "2 Read     LLM   no usable reading" in screen and "3 Check" not in screen
    assert "6 Decide   code  NEEDS A PERSON: 1 item to check" in screen
    assert run.results[0].decision == REVIEW and saved(tmp_path / "out", CMS_DIGITAL)["claim"] is None


def test_a_digital_pdf_typed_in_another_font_goes_to_a_person(inbox, tmp_path, capsys):
    typed_in_helvetica(pdf_path(CMS_DIGITAL), inbox / f"{CMS_DIGITAL}.pdf")
    run = run_intake(inbox, tmp_path / "out", yes=True, client=Readers(CMS_DIGITAL))
    lines = lines_of(capsys.readouterr().out)
    assert run.failed == {} and [result.decision for result in run.results] == [REVIEW]
    assert "5 Verify code no usable answer from the PDF's text layer" in lines
    assert "Courier" in saved(tmp_path / "out", CMS_DIGITAL)["review_items"][0]["reason"]


@pytest.mark.parametrize("claim_id", [CMS_PRINTED_ERROR, UB_SCAN])
def test_the_screen_never_shows_a_value_of_the_claim(claim_id, inbox, tmp_path, capsys):
    def leaves(value):
        if isinstance(value, (dict, list)):
            for part in value.values() if isinstance(value, dict) else value:
                yield from leaves(part)
        elif isinstance(value, str) and len(value) >= 5:
            yield value

    path = put(inbox, claim_id)
    path = path.rename(inbox / "a.pdf")
    reader = ReaderFake(claim_id)
    run_intake(path, tmp_path / "out", yes=True, verbose=True, client=type(
        "Only", (Readers,), {"create": lambda self, **request: reader.create(**request)})())
    screen = capsys.readouterr().out
    values = set(leaves(saved(tmp_path / "out", "a")["claim"]))
    assert len(values) > 10 and not [v for v in values if v in screen]


def test_the_random_audit_is_named():
    result = pipeline.IntakeResult("a", None, [], None, None, ClaimReview(REVIEW, [
        ReviewItem(AUDIT, HIGH, "random audit", ["x"], {"x": 1})], {}))
    assert "random audit" in cli._decision(result) and "no problem found" in cli._decision(result)


# =============================================================================
# 3. The pipeline's own report of its steps
# =============================================================================


def test_the_pipeline_reports_each_step_as_it_starts_and_ends():
    events = []
    result = pipeline.process_claim(ReaderFake(CMS_DIGITAL), CMS_DIGITAL, audit_rate=0.0,
                                    progress=lambda step, result=None: events.append((step, result)))
    assert events == [("Sort", None), ("Sort", result.form), ("Read", None), ("Read", result.extraction),
                      ("Check", None), ("Check", []), ("Verify", None), ("Verify", result.evidence)]


def test_the_result_and_the_requests_are_the_same_with_and_without_a_report():
    silent, reported = ReaderFake(UB_SCAN), ReaderFake(UB_SCAN)
    a = pipeline.process_claim(silent, UB_SCAN)
    b = pipeline.process_claim(Meter(reported), UB_SCAN, progress=lambda step, result=None: None)
    assert to_json(a) == to_json(b)
    prints = [sorted(request_fingerprint([request]) for request in fake.requests) for fake in (silent, reported)]
    assert prints[0] == prints[1] and len(prints[0]) >= 5


# =============================================================================
# 4. Nothing is sent before the user agrees
# =============================================================================


@pytest.mark.parametrize("answer", ["n", "", "no", "yes please", EOFError, KeyboardInterrupt])
def test_anything_but_yes_sends_and_saves_nothing(answer, inbox, tmp_path, monkeypatch, capsys):
    def reply():
        if isinstance(answer, str):
            return answer
        raise answer

    put(inbox, CLEAN_P, kind="837")
    put(inbox, CMS_SCAN)
    monkeypatch.setattr("builtins.input", reply)
    client = Readers(CMS_SCAN)
    run = run_intake(inbox, tmp_path / "out", client=client)
    shown = capsys.readouterr()
    said = "1 of 2 files will be sent to the LLM over the Claude API. Estimated cost: about $0.16."
    assert said in shown.out and "Nothing was sent or processed." in shown.out
    assert f"{said}\nContinue? [y/N] " in shown.err  # on stderr, with what it is about (stdout: no terminal)
    assert client.asked == [] and run.results == [] and len(run.not_started) == 2
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("answer", ["y", "Y ", "yes"])
def test_yes_goes_on(answer, inbox, tmp_path, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda: answer)
    assert len(run_intake(put(inbox, CMS_DIGITAL), tmp_path / "out", client=Readers(CMS_DIGITAL)).results) == 1


def test_on_a_terminal_the_question_follows_what_it_is_about(inbox, tmp_path, monkeypatch, capsys):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    screen = Terminal()
    monkeypatch.setattr(sys, "stdout", screen)
    monkeypatch.setattr(cli._Terminal, "lost", False)
    monkeypatch.setattr("builtins.input", lambda: "n")
    run_intake(put(inbox, CMS_DIGITAL), tmp_path / "out", client=Readers(CMS_DIGITAL))
    # (on a real terminal the Enter typed after the answer ends the question's line)
    assert "Estimated cost: about $0.06.\nContinue? [y/N] Nothing was sent" in screen.getvalue()
    assert capsys.readouterr().err == ""


def test_without_a_key_nothing_starts(inbox, tmp_path, monkeypatch, capsys):
    def no_key():
        raise SystemExit("ANTHROPIC_API_KEY is not set.")

    put(inbox, CLEAN_P, kind="837")
    put(inbox, CMS_SCAN)
    monkeypatch.setattr(cli, "get_client", no_key)
    assert main([str(inbox), "--out", str(tmp_path / "out")]) == 2
    assert "Cannot run: ANTHROPIC_API_KEY is not set." in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_a_dry_run_sends_and_saves_nothing(inbox, tmp_path, capsys):
    put(inbox, CLEAN_I, kind="837")
    put(inbox, CMS_DIGITAL, UB_SCAN)
    assert main([str(inbox), "--out", str(tmp_path / "out"), "--dry-run"]) == 0
    screen = capsys.readouterr().out
    pages = int(ROWS[UB_SCAN]["page_count"])
    assert "Form       UB-04 (institutional claim)" in screen and "Cost       about $0.06" in screen
    total = 0.06 + 0.26 + 0.15 * (pages - 1)
    assert f"2 of 3 files would go to the LLM. Estimated cost: about ${total:.2f}." in screen
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("limit", ["0", "-1", "nan", "inf", "0.004"])
def test_a_cost_limit_that_makes_no_sense_is_refused(limit, inbox, tmp_path, capsys):
    path = put(inbox, CLEAN_P, kind="837")
    assert main([str(path), "--out", str(tmp_path / "out"), f"--max-cost={limit}"]) == 2
    assert "must be at least $0.01" in capsys.readouterr().err and not (tmp_path / "out").exists()


def test_a_limit_is_shown_as_it_was_given():
    assert (cli._dollars(2), cli._dollars(0.01), cli._dollars(0.015), cli._dollars(1.5)) == (
        "$2.00", "$0.01", "$0.015", "$1.50")


# =============================================================================
# 5. What is in the folder
# =============================================================================


def test_a_folder_takes_its_claim_files_and_names_what_it_skips(inbox, tmp_path, capsys):
    put(inbox, CLEAN_P, CLEAN_I, kind="837")
    (inbox / "answers.json").write_text("{}")
    (inbox / "empty.pdf").write_bytes(b"")
    (inbox / "older").mkdir()
    put(inbox / "older", "claim_0034", kind="837")
    run = run_intake(inbox, tmp_path / "out")
    screen = capsys.readouterr().out
    assert "Skipped 2 files not recognized as a claim file: answers.json, empty.pdf" in screen
    assert "Not searched: 1 folder inside" in screen and "[2/2]" in screen
    assert sorted(r.claim_id for r in run.results) == sorted([CLEAN_P, CLEAN_I])


def test_many_skipped_files_are_only_counted(inbox, tmp_path, capsys):
    put(inbox, CLEAN_P, kind="837")
    for n in range(6):
        (inbox / f"{n}.txt").write_text("not a claim")
    run_intake(inbox, tmp_path / "out")
    assert "Skipped 6 files not recognized as a claim file (--verbose lists them)" in capsys.readouterr().out
    run_intake(inbox, tmp_path / "out", verbose=True)
    assert "0.txt, 1.txt, 2.txt, 3.txt, 4.txt, 5.txt" in capsys.readouterr().out


def test_nothing_to_do_is_said(inbox, tmp_path, capsys):
    (inbox / "notes.txt").write_text("not a claim")
    for source in (inbox, tmp_path / "nowhere", " "):
        assert main([str(source), "--out", str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err
    assert "no claim file" in err and "there is no such file or folder" in err and "no file or folder was given" in err
    assert not (tmp_path / "out").exists()


def test_a_folder_that_cannot_be_read_is_said(inbox, tmp_path, monkeypatch, capsys):
    def no_access(folder):
        raise PermissionError("no access")

    monkeypatch.setattr(cli.Path, "iterdir", no_access)
    assert main([str(inbox), "--out", str(tmp_path / "out")]) == 2
    assert "it cannot be read (PermissionError)" in capsys.readouterr().err


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="a named pipe is a POSIX file")
def test_a_pipe_in_the_folder_is_skipped_not_read(inbox, tmp_path, capsys):
    put(inbox, CLEAN_P, kind="837")
    os.mkfifo(inbox / "pipe")
    assert len(run_intake(inbox, tmp_path / "out").results) == 1
    assert "Skipped 1 file not recognized as a claim file: pipe" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["a\nb.837", "tab\there.pdf", "b\udc80.pdf"])
def test_a_name_with_a_control_character_or_no_valid_text_is_refused(name, tmp_path):
    with pytest.raises(CannotRun, match="control character or one that is not valid text"):
        cli.check_names([tmp_path / name], tmp_path / "out")


@pytest.mark.parametrize("name", ["summary.csv.837", "Errors.log.pdf", ".work.837", ".work-copy.pdf", ".OLD.pdf",
                                  ".claim-intake.pdf"])
def test_a_name_the_agent_keeps_for_its_own_files_is_refused(name, tmp_path):
    with pytest.raises(CannotRun, match="a name the agent keeps for its own"):
        cli.check_names([tmp_path / name], tmp_path / "out")


def test_two_files_with_the_same_name_are_refused_before_anything_runs(inbox, tmp_path):
    put(inbox, CMS_SCAN)
    (inbox / f"{CMS_SCAN.upper()}.837").write_bytes((X12_DIR / f"{CLEAN_P}.837").read_bytes())
    (inbox / "acct#1.837").write_bytes((X12_DIR / f"{CLEAN_P}.837").read_bytes())
    with pytest.raises(CannotRun) as error:
        run_intake(inbox, tmp_path / "out", yes=True, client=Readers(CMS_SCAN))
    assert "the same results folder" in str(error.value) and "acct#1.837" in str(error.value)   # both are named
    assert not (tmp_path / "out").exists()


def test_one_file_that_is_no_claim_goes_to_a_person_for_free(inbox, tmp_path, capsys):
    damaged = inbox / "damaged.pdf"
    damaged.write_bytes(pdf_path(CMS_DIGITAL).read_bytes()[:3000])
    other = inbox / "notes.dat"
    other.write_bytes(b"not a claim")
    x12 = inbox / "dental.837"
    x12.write_bytes((X12_DIR / f"{CLEAN_P}.837").read_bytes().replace(b"005010X222A1", b"005010X224A2"))
    locked = secured(pdf_path(CMS_DIGITAL), inbox / "secured.pdf")
    for path, words in [(damaged, "PDF, but not clearly a CMS-1500 or a UB-04 form"), (other, "not recognized"),
                        (x12, "X12 file with no 837P or 837I claim"), (locked, "secured (encrypted) PDF")]:
        assert main([str(path), "--out", str(tmp_path / "out")]) == 0       # no key and no question
        screen = capsys.readouterr().out
        assert words in screen and "to a person: no LLM call, no cost" in screen and "NEEDS A PERSON" in screen
        assert saved(tmp_path / "out", path.stem)["decision"] == REVIEW
        assert (tmp_path / "out" / path.stem / "review.md").exists()


# =============================================================================
# 6. When something fails
# =============================================================================


def test_a_file_that_fails_does_not_stop_the_others(inbox, tmp_path, capsys):
    put(inbox, CMS_DIGITAL, UB_DIGITAL)
    error = ValueError("the patient is JANE DOE")
    out = tmp_path / "out"
    run = run_intake(inbox, out, yes=True, client=Readers(CMS_DIGITAL, UB_DIGITAL, errors={CMS_DIGITAL: error}))
    screen = capsys.readouterr().out
    assert run.failed == {f"{CMS_DIGITAL}.pdf": "unexpected error (ValueError)"}
    assert "2 Read     stopped" in screen and "Problem    unexpected error (ValueError)" in screen
    assert "JANE DOE" not in screen and "JANE DOE" in (out / "errors.log").read_text(encoding="utf-8")
    assert UB_DIGITAL in [r.claim_id for r in run.results]
    row = next(row for row in rows_of(out) if row["claim_id"] == CMS_DIGITAL)
    assert (row["decision"], row["problem"], row["llm_calls"]) == ("failed", "unexpected error (ValueError)", "0")


def test_what_a_failed_claim_cost_is_counted(inbox, tmp_path):
    class FailsLater(Readers):
        def create(self, **request):
            if self.asked:                                     # the first reading is paid, the next call fails
                raise anthropic.APITimeoutError(request=REQUEST)
            return super().create(**request)

    run = run_intake(put(inbox, CMS_SCAN), tmp_path / "out", yes=True, client=FailsLater(CMS_SCAN))
    assert run.failed == {f"{CMS_SCAN}.pdf": "the API did not answer in time"} and run.cost > 0
    [row] = rows_of(tmp_path / "out")
    assert row["llm_calls"] == "1" and float(row["cost_usd"]) == pytest.approx(run.cost)


@pytest.mark.parametrize("error, words", [
    (api_error(anthropic.AuthenticationError, 401), "error 401"),
    (api_error(anthropic.PaymentRequiredError, 402), "error 402"),
    (anthropic.BadRequestError("Your credit balance is too low to access the API.",
                               response=httpx2.Response(400, request=REQUEST), body=None), "no credit left"),
    (api_error(anthropic.NotFoundError, 404), "the API does not know this model or address (error 404)"),
])
def test_a_key_that_does_not_work_stops_the_run(error, words, inbox, tmp_path, capsys):
    claims = sorted([CMS_DIGITAL, UB_DIGITAL])
    put(inbox, *claims)
    client = Readers(*claims, errors=dict.fromkeys(claims, error))
    assert main_with(client, [str(inbox), "--out", str(tmp_path / "out"), "--yes"]) == 1
    screen = capsys.readouterr().out
    assert words in screen
    assert "Stopped: the LLM cannot be used: every other file would fail the same way." in screen
    assert set(client.asked) == {claims[0]}                    # the second claim was never sent
    assert [row["decision"] for row in rows_of(tmp_path / "out")] == ["failed", "not started"]


def main_with(client, argv: list[str]) -> int:
    """main, with this client in place of the real one."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli, "get_client", lambda: client)
        return main(argv)


def test_another_rejected_request_does_not_stop_the_run(inbox, tmp_path):
    claims = sorted([CMS_DIGITAL, UB_DIGITAL])
    put(inbox, *claims)
    run = run_intake(inbox, tmp_path / "out", yes=True, client=Readers(*claims, errors={
        claims[0]: api_error(anthropic.BadRequestError, 400)}))
    assert run.failed == {f"{claims[0]}.pdf": "the API answered with error 400"} and len(run.results) == 1


def test_three_failures_in_a_row_stop_the_run(inbox, tmp_path, capsys):
    claims = [c for c in dev_claim_ids() if ROWS[c]["form_type"] == CMS1500 and ROWS[c]["source"] == "digital"][:5]
    put(inbox, *claims)
    down = anthropic.APIConnectionError(request=REQUEST)
    client = Readers(*claims, errors={c: down for c in claims if c != claims[1]})     # fails, works, fails x 3
    run = run_intake(inbox, tmp_path / "out", yes=True, client=client)
    assert "Stopped: 3 files for the LLM failed one after another." in capsys.readouterr().out
    assert client.asked == claims and [r.claim_id for r in run.results] == [claims[1]]
    client = Readers(*claims, errors=dict.fromkeys(claims, down))
    run = run_intake(inbox, tmp_path / "out", yes=True, client=client)
    assert client.asked == claims[:3] and run.not_started == [f"{c}.pdf" for c in claims[3:]]


def test_the_cost_limit_stops_the_paid_files_and_not_the_free_ones(inbox, tmp_path, capsys):
    claims = sorted([CMS_DIGITAL, UB_DIGITAL])
    put(inbox, *claims)
    (inbox / "zz.837").write_bytes((X12_DIR / f"{CLEAN_P}.837").read_bytes())
    client = Readers(*claims)
    run = run_intake(inbox, tmp_path / "out", yes=True, max_cost=0.01, client=client)
    screen = capsys.readouterr().out
    assert "Limit: $0.01." in screen and "not started: the cost limit of $0.01 is reached" in screen
    assert [r.claim_id for r in run.results] == [claims[0], "zz"] and run.not_started == [f"{claims[1]}.pdf"]
    assert set(client.asked) == {claims[0]}
    assert [row["decision"] for row in rows_of(tmp_path / "out")] == [ACCEPT, "not started", ACCEPT]


DIGITAL_CMS = [c for c in dev_claim_ids() if ROWS[c]["form_type"] == CMS1500 and ROWS[c]["source"] == "digital"]


class PressesCtrlC(Readers):
    """Ctrl+C is pressed (`times` times) as the reply to the first request for the claim `at` comes back."""

    def __init__(self, *claim_ids, at: str, times: int):
        super().__init__(*claim_ids)
        self.at, self.times = at, times

    def create(self, **request):
        reply = super().create(**request)
        if self.asked == [*self.asked[:-1], self.at] and self.asked.count(self.at) == 1:
            for _ in range(self.times):
                signal.raise_signal(signal.SIGINT)
        return reply


def test_ctrl_c_lets_the_file_under_way_finish_and_then_stops(inbox, tmp_path, capsys):
    claims = DIGITAL_CMS[:3]
    put(inbox, *claims)
    run = run_intake(inbox, tmp_path / "out", yes=True, client=PressesCtrlC(*claims, at=claims[1], times=1))
    shown = capsys.readouterr()
    assert "Ctrl+C: the file under way is finished and saved, then the run stops." in shown.err
    assert "  2 Read     LLM   every box read" in shown.out and "Stopped: Ctrl+C was pressed." in shown.out
    assert [r.claim_id for r in run.results] == claims[:2] and not run.failed
    assert run.not_started == [f"{claims[2]}.pdf"] and saved(tmp_path / "out", claims[1])["decision"] == ACCEPT
    assert [row["decision"] for row in rows_of(tmp_path / "out")] == [ACCEPT, ACCEPT, "not started"]
    assert float(rows_of(tmp_path / "out")[1]["cost_usd"]) > 0 and run.cost == pytest.approx(
        sum(r.cost for r in run.results))
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler      # as it was before the run


def test_a_second_ctrl_c_stops_at_once_and_keeps_what_is_done(inbox, tmp_path, capsys):
    claims = DIGITAL_CMS[:3]
    put(inbox, *claims)
    run = run_intake(inbox, tmp_path / "out", yes=True, client=PressesCtrlC(*claims, at=claims[1], times=2))
    screen = capsys.readouterr().out
    assert "2 Read     stopped" in screen and "Problem    Ctrl+C was pressed" in screen
    assert "Stopped: stopped at once by Ctrl+C: the file under way was not finished, and a request already sent " \
           "for it may still be billed." in screen
    assert [r.claim_id for r in run.results] == [claims[0]] and saved(tmp_path / "out", claims[0])
    assert run.failed == {f"{claims[1]}.pdf": "Ctrl+C was pressed"} and run.not_started == [f"{claims[2]}.pdf"]
    assert [row["claim_id"] for row in rows_of(tmp_path / "out")] == claims
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_a_file_that_cannot_be_opened_is_reported(inbox, tmp_path, monkeypatch):
    put(inbox, CLEAN_P, CLEAN_I, kind="837")
    real = cli.Path.read_bytes

    def read_bytes(path):
        if path.name == f"{CLEAN_P}.837":
            raise PermissionError("locked")
        return real(path)

    monkeypatch.setattr(cli.Path, "read_bytes", read_bytes)
    run = run_intake(inbox, tmp_path / "out")
    assert run.failed == {f"{CLEAN_P}.837": "a file could not be read or written (PermissionError)"}
    assert [r.claim_id for r in run.results] == [CLEAN_I]


def test_a_summary_that_cannot_be_written_stops_the_run_before_anything_is_sent(inbox, tmp_path):
    (tmp_path / "out" / "summary.csv").mkdir(parents=True)     # as if another program held it
    client = Readers(CMS_DIGITAL)
    with pytest.raises(CannotRun, match="cannot be written"):
        run_intake(put(inbox, CMS_DIGITAL), tmp_path / "out", yes=True, client=client)
    assert client.asked == []


def test_a_summary_this_command_did_not_write_is_left_alone_and_nothing_is_sent(inbox, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "summary.csv").write_bytes(b"name,amount\nJANE,12\n")
    client = Readers(CMS_DIGITAL)
    with pytest.raises(CannotRun, match="not written by this command"):
        run_intake(put(inbox, CMS_DIGITAL), tmp_path / "out", yes=True, client=client)
    assert client.asked == [] and [p.name for p in (tmp_path / "out").iterdir()] == ["summary.csv"]
    assert (tmp_path / "out" / "summary.csv").read_bytes() == b"name,amount\nJANE,12\n"


@pytest.mark.parametrize("start", [b"", b"\xef\xbb\xbf" + ",".join(cli.COLUMNS).encode() + b"\r\nx.837,x\r\n"])
def test_an_empty_summary_or_one_of_an_earlier_run_is_replaced(start, inbox, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "summary.csv").write_bytes(start)      # the second as a spreadsheet program saves it
    run_intake(put(inbox, CLEAN_P, kind="837"), tmp_path / "out")
    assert [row["claim_id"] for row in rows_of(tmp_path / "out")] == [CLEAN_P]


def test_a_folder_of_someone_else_is_left_alone_and_the_others_go_on(inbox, tmp_path, capsys):
    out = tmp_path / "out"
    (out / "a").mkdir(parents=True)
    (out / "a" / "notes.txt").write_text("someone's notes")
    (inbox / "a.837").write_bytes(PLANTED_BREAK)
    (inbox / "b.837").write_bytes(PLANTED_BREAK)
    run = run_intake(inbox, out)
    assert list(run.failed) == ["a.837"] and [r.claim_id for r in run.results] == ["b"]
    assert "is not a folder this agent made" in capsys.readouterr().out
    assert [p.name for p in (out / "a").iterdir()] == ["notes.txt"] and not (out / "errors.log").exists()


def test_a_claim_folder_with_a_reviewers_notes_is_not_replaced_and_nothing_is_sent_for_it(inbox, tmp_path):
    out = tmp_path / "out"
    claims = sorted([CMS_DIGITAL, UB_DIGITAL])
    put(inbox, *claims)
    run_intake(inbox, out, yes=True, client=Readers(*claims))
    (out / claims[0] / "my_notes.txt").write_text("call the clinic")
    client = Readers(*claims)
    run = run_intake(inbox, out, yes=True, client=client)
    assert list(run.failed) == [f"{claims[0]}.pdf"] and "my_notes.txt, which this agent did not write" in run.failed[
        f"{claims[0]}.pdf"]
    assert set(client.asked) == {claims[1]} and [r.claim_id for r in run.results] == [claims[1]]
    assert (out / claims[0] / "my_notes.txt").read_text() == "call the clinic"


def test_what_the_system_adds_to_a_claim_folder_does_not_stop_its_replacement(inbox, tmp_path):
    out, path = tmp_path / "out", inbox / "acct.837"
    path.write_bytes(PLANTED_BREAK)
    run_intake(path, out)
    for name in (".DS_Store", "Thumbs.db", "desktop.ini", "._review.md"):
        (out / "acct" / name).write_bytes(b"system")
    run = run_intake(path, out)
    assert not run.failed and sorted(p.name for p in (out / "acct").iterdir()) == [MARK, "claim.json", "review.md"]


def test_a_claim_folder_that_cannot_be_read_fails_its_file_only(inbox, tmp_path, monkeypatch):
    put(inbox, CLEAN_P, CLEAN_I, kind="837")
    real = cli.old_folders

    def old_folders(folder, name):
        if name == CLEAN_P:
            raise PermissionError("no access")
        return real(folder, name)

    monkeypatch.setattr(cli, "old_folders", old_folders)
    run = run_intake(inbox, tmp_path / "out")
    assert run.failed == {f"{CLEAN_P}.837": "a file could not be read or written (PermissionError)"}
    assert [r.claim_id for r in run.results] == [CLEAN_I]


def test_a_run_that_fails_keeps_the_results_of_an_earlier_run(inbox, tmp_path):
    claims = sorted([CMS_DIGITAL, UB_SCAN])
    put(inbox, *claims)
    out = tmp_path / "out"
    run_intake(inbox, out, yes=True, client=Readers(*claims))
    before = {c: sorted((p.name, p.read_bytes()) for p in (out / c).iterdir()) for c in claims}
    for error in (api_error(anthropic.AuthenticationError, 401), anthropic.APIConnectionError(request=REQUEST)):
        run = run_intake(inbox, out, yes=True, client=Readers(*claims, errors=dict.fromkeys(claims, error)))
        assert not run.results and run.failed
        assert {c: sorted((p.name, p.read_bytes()) for p in (out / c).iterdir()) for c in claims} == before
    assert sorted(p.name for p in out.iterdir()) == sorted([*claims, "errors.log", "summary.csv"])  # no work left


def test_results_that_cannot_be_put_in_place_are_kept_in_the_log(inbox, tmp_path, monkeypatch, capsys):
    def no_room(*args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli, "_put_in_place", no_room)
    run = run_intake(put(inbox, CMS_DIGITAL), tmp_path / "out", yes=True, client=Readers(CMS_DIGITAL))
    assert run.failed == {f"{CMS_DIGITAL}.pdf": "the results could not be saved (OSError): they are in errors.log"}
    log = (tmp_path / "out" / "errors.log").read_text(encoding="utf-8")
    assert f"The results of {CMS_DIGITAL}, which could not be saved in their folder:" in log
    assert '"decision": "accept"' in log
    [row] = rows_of(tmp_path / "out")
    assert row["llm_calls"] == "1" and run.cost > 0 and float(row["cost_usd"]) == pytest.approx(run.cost)
    assert f"Details of what failed: {tmp_path / 'out' / 'errors.log'}" in capsys.readouterr().out


def test_the_earlier_results_are_put_back_if_the_new_ones_cannot_be_moved(tmp_path):
    out, staging = tmp_path / "out", tmp_path / "work" / "1"
    claim_folder(out, "acct")
    (out / "acct" / "claim.json").write_text("the earlier results")
    seal(out / "acct")
    staging.mkdir(parents=True)                                # no new folder in it: moving it fails
    result = pipeline.IntakeResult("acct", None, [], None, None, ClaimReview(ACCEPT, [], {}))
    with pytest.raises(FileNotFoundError):
        cli._put_in_place([result], "acct", staging, out, tmp_path / "aside")
    assert (out / "acct" / "claim.json").read_text() == "the earlier results"


def test_earlier_results_that_cannot_be_put_back_stop_the_run_and_are_kept(inbox, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    (inbox / "acct.837").write_bytes(PLANTED_BREAK)
    (inbox / "next.837").write_bytes(PLANTED_BREAK)
    run_intake(inbox, out)
    real = cli.Path.rename

    def rename(path, target):              # the old folder moves away, and then nothing moves any more
        if cli.WORK in path.parts or cli.WORK_OLD in path.parts:
            raise PermissionError("in use")
        return real(path, target)

    monkeypatch.setattr(cli.Path, "rename", rename)
    run = run_intake(inbox, out)
    kept = out / cli.WORK_OLD / "acct"
    assert run.not_started == ["next.837"] and (kept / "review.md").exists() and not (out / "acct").exists()
    screen = capsys.readouterr().out
    assert f"could not be put back: they are in {kept.parent}" in screen
    assert f"Earlier results are left in {kept.parent}: for each folder in it, move it back to {out}" in screen
    assert "acct" in (out / "errors.log").read_text(encoding="utf-8")
    monkeypatch.setattr(cli.Path, "rename", real)
    with pytest.raises(CannotRun, match="holds claim folders an earlier run moved away"):
        run_intake(inbox, out)
    assert (kept / "review.md").exists()


def test_replaced_results_that_cannot_be_removed_stop_the_run_and_go_with_the_next(inbox, tmp_path, monkeypatch,
                                                                                  capsys):
    out, path = tmp_path / "out", inbox / "acct.837"
    path.write_bytes(two_claims())             # its results: acct#1 and acct#2
    (inbox / "next.837").write_bytes(PLANTED_BREAK)
    run_intake(inbox, out)
    path.write_bytes(PLANTED_BREAK)            # now one claim: its results, acct, replace both
    real = cli._remove
    monkeypatch.setattr(cli, "_remove", lambda folder: False if folder.parent.name == cli.WORK_OLD
                        else real(folder))     # a file in them held by a program
    run = run_intake(inbox, out)
    assert [r.claim_id for r in run.results] == ["acct"] and run.not_started == ["next.837"]
    assert sorted(p.name for p in (out / cli.WORK_OLD).iterdir()) == [MARK, "acct#1", "acct#2"]
    assert sorted(p.name for p in out.iterdir()) == [cli.WORK_OLD, "acct", "next", "summary.csv"]
    screen = capsys.readouterr().out
    assert f"Stopped: earlier results in {out / cli.WORK_OLD} could not be removed." in screen
    assert (f"Earlier results, all replaced, are left in {out / cli.WORK_OLD}: delete it (or the next run will)."
            in screen)
    assert "move it back" not in screen
    monkeypatch.setattr(cli, "_remove", real)
    assert not run_intake(inbox, out).failed
    assert sorted(p.name for p in out.iterdir()) == ["acct", "next", "summary.csv"]


def test_an_output_folder_that_cannot_be_locked_is_said_and_the_run_goes_on(inbox, tmp_path, monkeypatch, capsys):
    if os.name == "nt":
        import msvcrt as module
        name, unlock = "locking", module.LK_UNLCK
    else:
        import fcntl as module
        name, unlock = "flock", module.LOCK_UN

    def no_locks(fd, mode, *args):             # a disk without locks (a network share, say)
        if mode == unlock:
            return None
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(module, name, no_locks)
    out = tmp_path / "out"
    run = run_intake(put(inbox, CLEAN_P, kind="837"), out)
    assert not run.failed and [r.claim_id for r in run.results] == [CLEAN_P]
    assert (f"Note: {out} cannot be locked (ENOLCK): start no other run to it until this one has ended"
            in capsys.readouterr().out)


def test_a_work_folder_that_cannot_be_emptied_keeps_its_mark_for_the_next_run(inbox, tmp_path, monkeypatch):
    out, path = tmp_path / "out", put(inbox, CLEAN_P, kind="837")
    real = cli._remove
    monkeypatch.setattr(cli, "_remove", lambda folder: False if folder.name == cli.COPY else real(folder))
    run_intake(path, out)
    assert sorted(p.name for p in (out / cli.WORK).iterdir()) == [MARK, cli.COPY]
    monkeypatch.setattr(cli, "_remove", real)
    assert not run_intake(path, out).failed and not (out / cli.WORK).exists()


def test_a_batch_file_whose_new_results_cannot_all_be_moved_keeps_all_its_earlier_ones(inbox, tmp_path, monkeypatch):
    out, path = tmp_path / "out", inbox / "batch.837"
    path.write_bytes(two_claims())
    run_intake(path, out)
    (out / "batch#1" / "claim.json").write_text("the earlier first claim")
    seal(out / "batch#1")
    path.write_bytes(two_claims("OTHER"))
    real = cli.Path.rename

    def rename(source, target):            # the new first claim moves in, the second does not
        if source.name == "batch#2" and cli.WORK in source.parts:
            raise PermissionError("in use")
        return real(source, target)

    monkeypatch.setattr(cli.Path, "rename", rename)
    run = run_intake(path, out)
    assert run.failed == {"batch.837": "the results could not be saved (PermissionError): they are in errors.log"}
    assert (out / "batch#1" / "claim.json").read_text() == "the earlier first claim"
    assert saved(out, "batch#2")["x12"]["clm01"] == "SECOND"
    assert sorted(p.name for p in out.iterdir()) == ["batch#1", "batch#2", "errors.log", "summary.csv"]


def test_a_second_run_to_the_same_output_folder_is_refused_while_one_runs(inbox, tmp_path):
    out = tmp_path / "out"
    path = put(inbox, CLEAN_P, kind="837")
    run_intake(path, out)
    summary = (out / "summary.csv").read_bytes()
    work, lock = cli._work_folder(out)       # as a run under way holds it
    with pytest.raises(CannotRun, match="another run is writing to"):
        run_intake(path, out)
    assert (out / "summary.csv").read_bytes() == summary and (work / MARK).exists()
    cli._unlock(lock)
    assert not run_intake(path, out).failed


def test_a_ctrl_c_after_a_file_is_done_does_not_call_it_unfinished(inbox, tmp_path, monkeypatch, capsys):
    put(inbox, CLEAN_P, CLEAN_I, kind="837")
    out, real, seen = tmp_path / "out", cli._empty, []

    def empty(work):                       # once the first file is done, as its work is cleared
        seen.append(work)
        if len(seen) == 2:
            raise KeyboardInterrupt
        return real(work)

    monkeypatch.setattr(cli, "_empty", empty)
    run = run_intake(inbox, out)
    assert [r.claim_id for r in run.results] == [CLEAN_P] and run.not_started == [f"{CLEAN_I}.837"] and not run.failed
    screen = capsys.readouterr().out
    assert "Stopped: stopped at once by Ctrl+C." in screen and "not finished" not in screen
    assert [row["decision"] for row in rows_of(out)] == [ACCEPT, "not started"]


def test_a_persons_files_named_like_the_agents_are_never_removed(inbox, tmp_path):
    out, path = tmp_path / "out", inbox / "acct.837"
    path.write_bytes(PLANTED_BREAK)
    run_intake(path, out)
    (out / "acct" / "acct.pdf").write_bytes(b"%PDF-1.4 the claim, marked up")
    (out / "acct" / "item1_p1_box24_charges.png").write_bytes(b"a picture someone took")
    run = run_intake(path, out)
    assert "acct.pdf, item1_p1_box24_charges.png, which this agent did not write" in run.failed["acct.837"]
    assert (out / "acct" / "acct.pdf").read_bytes() == b"%PDF-1.4 the claim, marked up"
    assert (out / "acct" / "item1_p1_box24_charges.png").exists()


def test_a_review_sheet_someone_typed_in_is_never_replaced(inbox, tmp_path):
    out, path = tmp_path / "out", inbox / "acct.837"
    path.write_bytes(PLANTED_BREAK)
    run_intake(path, out)
    sheet = out / "acct" / "review.md"
    sheet.write_text(sheet.read_text(encoding="utf-8") + "\nCalled the clinic: the NPI is right.\n", encoding="utf-8")
    edited = sheet.read_bytes()
    run = run_intake(path, out)
    assert "review.md, which this agent did not write (or which changed since it wrote them)" in run.failed["acct.837"]
    assert sheet.read_bytes() == edited


def test_a_work_folder_left_by_a_stopped_run_is_removed(inbox, tmp_path):
    out = tmp_path / "out"
    claim_folder(out / cli.WORK, "acct")               # as a run killed in the middle leaves it
    (out / cli.WORK / MARK).write_text("made by the command")
    (out / cli.WORK / cli.COPY).mkdir()
    (out / cli.WORK / cli.COPY / "acct.pdf").write_bytes(b"%PDF-1.4 a copy")
    (out / cli.WORK_OLD).mkdir()                      # all its earlier results put back
    (out / cli.WORK_OLD / MARK).write_text("made by the command")
    run_intake(put(inbox, CLEAN_P, kind="837"), out)
    assert sorted(p.name for p in out.iterdir()) == [CLEAN_P, "summary.csv"]


def test_a_folder_of_someone_else_with_the_name_of_old_results_is_left_alone(inbox, tmp_path):
    out = tmp_path / "out"
    (out / cli.WORK_OLD).mkdir(parents=True)
    (out / cli.WORK_OLD / "notes.txt").write_text("someone's notes")
    with pytest.raises(CannotRun, match="is in the way"):
        run_intake(put(inbox, CLEAN_P, kind="837"), out)
    assert [p.name for p in (out / cli.WORK_OLD).iterdir()] == ["notes.txt"]
    assert [p.name for p in out.iterdir()] == [cli.WORK_OLD]          # no work folder left either


def test_a_swap_undone_after_its_results_were_called_replaced_no_longer_says_so(inbox, tmp_path, monkeypatch,
                                                                                capsys):
    out, path = tmp_path / "out", inbox / "acct.837"
    path.write_bytes(PLANTED_BREAK)
    run_intake(path, out)
    real_write, real_rename = cli.Path.write_text, cli.Path.rename

    def write_text(file, text, *args, **kwargs):
        written = real_write(file, text, *args, **kwargs)
        if text.startswith(cli.REPLACED):
            raise KeyboardInterrupt        # a second Ctrl+C, at that very moment
        return written

    def rename(source, target):
        if cli.WORK_OLD in source.parts:   # and the earlier results cannot go back
            raise PermissionError("in use")
        return real_rename(source, target)

    monkeypatch.setattr(cli.Path, "write_text", write_text)
    monkeypatch.setattr(cli.Path, "rename", rename)
    run_intake(path, out)
    old = out / cli.WORK_OLD
    assert (old / MARK).read_text(encoding="utf-8").splitlines()[0] == cli.MOVED and (old / "acct").is_dir()
    screen = capsys.readouterr().out
    assert "all replaced" not in screen and f"Earlier results are left in {old}: for each folder in it" in screen
    monkeypatch.setattr(cli.Path, "write_text", real_write)
    monkeypatch.setattr(cli.Path, "rename", real_rename)
    with pytest.raises(CannotRun, match="holds claim folders an earlier run moved away"):
        run_intake(path, out)
    assert (old / "acct").is_dir()


def test_earlier_results_wait_where_paths_are_no_longer_than_in_the_work_folder():
    # the check before a file is sent, of how long its paths can be, is made in the work folder: it covers them
    assert len(cli.WORK_OLD) <= len(cli.WORK)


def test_a_work_folder_of_someone_else_is_left_alone(inbox, tmp_path):
    out = tmp_path / "out"
    (out / cli.WORK).mkdir(parents=True)
    (out / cli.WORK / "notes.txt").write_text("someone's notes")
    with pytest.raises(CannotRun, match="is in the way"):
        run_intake(put(inbox, CLEAN_P, kind="837"), out)
    assert [p.name for p in (out / cli.WORK).iterdir()] == ["notes.txt"]


def test_a_review_sheet_that_cannot_be_written_keeps_the_result_in_the_log(inbox, tmp_path, monkeypatch):
    def full_disk(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(front_door, "write_review_sheet", full_disk)
    run = run_intake(put(inbox, CMS_DIGITAL), tmp_path / "out", yes=True, client=CutOff(CMS_DIGITAL))
    assert run.failed == {f"{CMS_DIGITAL}.pdf": "the results could not be saved (OSError): they are in errors.log"}
    log = (tmp_path / "out" / "errors.log").read_text(encoding="utf-8")
    assert f"The results of {CMS_DIGITAL}, which could not be saved" in log and '"decision": "review"' in log
    assert run.cost > 0 and float(rows_of(tmp_path / "out")[0]["cost_usd"]) == pytest.approx(run.cost)


def test_a_claim_folder_too_long_for_a_close_up_fails_before_anything_is_sent(inbox, tmp_path, monkeypatch):
    real = cli.Path.write_bytes

    def write_bytes(path, data):
        if path.name == cli.PROBE:
            raise FileNotFoundError(2, "No such file or directory")
        return real(path, data)

    monkeypatch.setattr(cli.Path, "write_bytes", write_bytes)
    client = Readers(CMS_DIGITAL)
    run = run_intake(put(inbox, CMS_DIGITAL), tmp_path / "out", yes=True, client=client)
    assert client.asked == [] and run.failed == {f"{CMS_DIGITAL}.pdf": (
        "its results cannot be written in the output folder (FileNotFoundError), so nothing was done with it: if the "
        "folder's path is long, a shorter one may help")}
    assert not (tmp_path / "out" / "errors.log").exists()


def test_the_file_is_processed_as_it_was_looked_at(inbox, tmp_path, monkeypatch):
    path = put(inbox, CLEAN_P, kind="837")
    real = cli.process_file

    copies = []

    def process_file(copy, *args, **kwargs):              # the file changes after its check, as it is read
        path.write_bytes(PLANTED_BREAK)
        copies.append(copy)
        return real(copy, *args, **kwargs)

    monkeypatch.setattr(cli, "process_file", process_file)
    out = tmp_path / "out"
    [result] = run_intake(path, out).results
    assert result.decision == ACCEPT and saved(out, CLEAN_P)["decision"] == ACCEPT
    assert copies == [out / cli.WORK / cli.COPY / path.name]   # in the work folder, which the next run clears


def test_ctrl_c_while_the_files_are_looked_at_sends_nothing(inbox, tmp_path, monkeypatch, capsys):
    def interrupted(path):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "look_at", interrupted)
    assert main([str(put(inbox, CMS_DIGITAL)), "--out", str(tmp_path / "out")]) == 2
    assert "stopped by Ctrl+C while the files were looked at: nothing was sent" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_results_that_cannot_be_written_stop_the_file_before_anything_is_sent(inbox, tmp_path, monkeypatch):
    def path_too_long(folder, claim_id):
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(cli, "claim_folder", path_too_long)
    client = Readers(CMS_DIGITAL)
    run = run_intake(put(inbox, CMS_DIGITAL), tmp_path / "out", yes=True, client=client)
    assert client.asked == [] and run.cost == 0
    assert run.failed == {f"{CMS_DIGITAL}.pdf": (
        "its results cannot be written in the output folder (FileNotFoundError), so nothing was done with it: if the "
        "folder's path is long, a shorter one may help")}


def test_a_file_that_changes_after_the_look_is_not_processed(inbox, tmp_path):
    put(inbox, CMS_DIGITAL)
    late = inbox / "late.pdf"
    late.write_bytes(pdf_path(UB_DIGITAL).read_bytes()[:3000])   # still being copied: no claim form yet

    class FinishesTheCopy(Readers):
        def create(self, **request):
            late.write_bytes(pdf_path(UB_DIGITAL).read_bytes())
            return super().create(**request)

    client = FinishesTheCopy(CMS_DIGITAL)
    run = run_intake(inbox, tmp_path / "out", yes=True, client=client)
    assert run.failed == {"late.pdf": "it changed after it was looked at: run again to process it"}
    assert client.asked == [CMS_DIGITAL] and not (tmp_path / "out" / "late").exists()


def test_a_file_not_agreed_for_the_llm_model_cannot_reach_it():
    reader = ReaderFake(CMS_DIGITAL)
    meter = Meter(reader)
    meter.allowed = False
    with pytest.raises(cli.NotAgreed):
        meter.create(model="any")
    assert meter.calls == [] and reader.requests == []


def test_a_second_run_replaces_the_results_of_the_first(inbox, tmp_path):
    out, path = tmp_path / "out", inbox / "acct.837"
    path.write_bytes(PLANTED_BREAK)
    run_intake(path, out)
    assert (out / "acct" / "review.md").exists()
    path.write_bytes((X12_DIR / f"{CLEAN_P}.837").read_bytes())
    run_intake(path, out)
    assert sorted(p.name for p in (out / "acct").iterdir()) == [MARK, "claim.json"]
    assert [row["decision"] for row in rows_of(out)] == [ACCEPT] and saved(out, "acct")["decision"] == ACCEPT


# =============================================================================
# 7. The terminal
# =============================================================================


def test_a_name_the_terminal_cannot_show_does_not_stop_the_run(monkeypatch):
    monkeypatch.setattr(cli._Terminal, "lost", False)
    window = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", window)
    cli._say("\u5f20\u4e09 caf\u00e9 \x1b[31m.pdf")
    assert window.buffer.getvalue().decode("cp1252").rstrip("\r\n") == "?? caf\u00e9 ?[31m.pdf"


def test_a_screen_that_goes_away_stops_the_run_after_the_file_under_way(inbox, tmp_path, monkeypatch):
    class Closes(io.StringIO):
        gone = False

        def write(self, text):
            if self.gone or "2 Read" in text:
                self.gone = True
                raise BrokenPipeError(32, "Broken pipe")
            return super().write(text)

    claims = sorted([CMS_DIGITAL, UB_DIGITAL])
    put(inbox, *claims)
    monkeypatch.setattr(cli._Terminal, "lost", False)
    monkeypatch.setattr(sys, "stdout", Closes())
    run = run_intake(inbox, tmp_path / "out", yes=True, client=Readers(*claims))
    assert [r.claim_id for r in run.results] == [claims[0]] and saved(tmp_path / "out", claims[0])
    assert run.not_started == [f"{claims[1]}.pdf"]
    assert [row["problem"] for row in rows_of(tmp_path / "out")] == ["", "not started: the screen could not be "
                                                                         "written to"]


def test_the_command_with_its_screen_closed_stops_quietly(inbox, tmp_path):
    put(inbox, CLEAN_P, CLEAN_I, kind="837")
    read, write = os.pipe()
    os.close(read)                                             # nothing reads what it prints
    try:
        done = subprocess.run([sys.executable, "-m", "intake", str(inbox), "--out", str(tmp_path / "out")],
                              cwd=REPO_ROOT, stdout=write, stderr=subprocess.PIPE, text=True, timeout=60,
                              env={**os.environ, "ANTHROPIC_API_KEY": "", "ANTHROPIC_BASE_URL": "http://127.0.0.1:9"})
    finally:
        os.close(write)
    assert done.returncode == 1 and done.stderr == ""
    assert [row["problem"] for row in rows_of(tmp_path / "out")] == ["not started: the screen could not be "
                                                                     "written to"] * 2


def test_a_step_is_marked_llm_only_if_it_called_the_llm_model(capsys):
    meter = Meter(None)
    screen = cli.Screen(meter, verbose=False)
    screen.file(cli.FileLook(cli.Path("a.pdf"), form=CMS1500), 1, 1)
    screen.step(pipeline.REREAD)
    screen.step(pipeline.REREAD, SimpleNamespace(claim=None, error=None, answers={}, outcomes=[]))
    screen.step(pipeline.READ)
    meter.calls.append(cli.Call(10, 10, 0.01, 0.1))
    screen.step(pipeline.READ, SimpleNamespace(claim=None, ok=True, problems=["a", "b"]))
    lines = lines_of(capsys.readouterr().out)
    assert "4 Re-read code not asked: these problems have no box to read again" in lines
    assert "2 Read LLM read, but 2 values could not be used as read" in lines


def test_the_estimate_covers_every_form_and_grows_with_the_pages():
    assert set(cli.COSTS) == {(form, scanned) for form in (CMS1500, UB04) for scanned in (False, True)}
    look = cli.FileLook(cli.Path("a.pdf"), form=UB04, pages=3, scanned=True)
    assert look.estimate == pytest.approx(0.26 + 2 * 0.15) and cli.FileLook(cli.Path("a.837")).estimate == 0


def test_the_command_itself(inbox, tmp_path):
    path = put(inbox, "claim_0034", kind="837")
    done = subprocess.run([sys.executable, "-m", "intake", str(path), "--out", str(tmp_path / "out")],
                          cwd=REPO_ROOT, capture_output=True, text=True, timeout=60,
                          env={**os.environ, "ANTHROPIC_API_KEY": "", "ANTHROPIC_BASE_URL": "http://127.0.0.1:9"})
    assert done.returncode == 0 and done.stderr == "" and "NEEDS A PERSON: 2 items to check" in done.stdout
    assert saved(tmp_path / "out", "claim_0034")["decision"] == REVIEW


def test_the_results_go_to_outputs_claims_in_the_current_folder_by_default(inbox, tmp_path, monkeypatch, capsys):
    path = put(inbox, "claim_0034", kind="837")
    monkeypatch.chdir(tmp_path)
    assert cli.DEFAULT_OUT == cli.Path("outputs", "claims") and main([str(path)]) == 0
    assert saved(tmp_path / "outputs" / "claims", "claim_0034")["decision"] == REVIEW
    assert f"Saved {cli.Path('outputs', 'claims', 'claim_0034')}" in lines_of(capsys.readouterr().out)


def test_the_installed_command_calls_itself_claim_intake(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["claim-intake", "--help"])
    with pytest.raises(SystemExit) as stop:
        cli.installed()
    assert stop.value.code == 0 and capsys.readouterr().out.startswith("usage: claim-intake ")


def test_the_command_says_its_version(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"], prog="claim-intake")
    assert stop.value.code == 0
    assert capsys.readouterr().out == f"claim-intake {__version__}\n"
