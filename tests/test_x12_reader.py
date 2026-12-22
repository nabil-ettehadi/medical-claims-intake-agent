"""Tests for intake/x12_reader.py: reading 837P and 837I files. Dev claims only; no API calls.

Every dev file must read exactly as its answer key (data/x12/claim_XXXX.json) says,
with a file problem only where the file breaks the X12 rules (three files). The other
tests change one thing in a dev file (separators, envelope counts, a missing
segment, a bad value, several claims in one file) and check what the reader does.
"""

import ast
import json
import re

import pytest

from intake.checks import run_checks, touches
from intake.claim_paths import flatten
from intake.config import REPO_ROOT, dev_claim_ids
from intake.schema import Cms1500Claim
from intake.schema_ub04 import Ub04Claim
from intake.x12_reader import read_837

X12_DIR = REPO_ROOT / "data" / "x12"
DEV = dev_claim_ids()


def text_of(claim_id: str) -> str:
    return (X12_DIR / f"{claim_id}.837").read_text(encoding="ascii")


def key_of(claim_id: str) -> dict:
    return json.loads((X12_DIR / f"{claim_id}.json").read_text(encoding="utf-8"))


def truth(claim_id: str) -> dict:
    fields = key_of(claim_id)["fields"]
    model = Cms1500Claim if fields["form_type"] == "CMS-1500" else Ub04Claim
    return model.model_validate(fields).model_dump(mode="json")


def segments_of(text: str) -> list[str]:
    """The dataset files have one segment per line: 'NM1*...~'."""
    return [line.removesuffix("~") for line in text.splitlines() if line]


def file_of(segments: list[str]) -> bytes:
    """Segments back to a file, with SE01 (the transaction's segment count) recounted."""
    segments = list(segments)
    starts = [i for i, s in enumerate(segments) if s.startswith("ST*")]
    ends = [i for i, s in enumerate(segments) if s.startswith("SE*")]
    for st, se in zip(starts, ends):
        parts = segments[se].split("*")
        parts[1] = str(se - st + 1)
        segments[se] = "*".join(parts)
    return "".join(f"{s}~\n" for s in segments).encode("ascii")


def dump(f, n: int = 0) -> dict:
    return f.claims[n].claim.model_dump(mode="json")


def all_problems(f) -> list:
    return f.problems + [p for c in f.claims for p in c.problems]


def first_dev(predicate) -> str:
    return next(c for c in DEV if predicate(text_of(c)))


P_SELF = first_dev(lambda t: "005010X222A1" in t and "HL*3*" not in t and "NM108" not in t and "*MI~" not in t)
P_DEPENDENT = first_dev(lambda t: "005010X222A1" in t and "HL*3*2*23*0" in t)
I_TWO_PAYERS = first_dev(lambda t: "005010X223A2" in t and "\nSBR*S*" in t and "*MI~" not in t)


# =============================================================================
# 1. The dev set: exactly the answer keys
# =============================================================================


@pytest.mark.parametrize("claim_id", DEV)
def test_every_dev_file_reads_exactly_its_answer_key(claim_id):
    f = read_837((X12_DIR / f"{claim_id}.837").read_bytes())
    key = key_of(claim_id)
    assert not f.problems and len(f.claims) == 1
    claim = f.claims[0]
    assert claim.format == key["metadata"]["format"] and claim.number == 1
    assert claim.claim.model_dump(mode="json") == truth(claim_id)

    breaks = [i for i in key["metadata"]["planted_issues"] if "breaks_x12_rules" in i]
    if breaks:   # a planted member ID qualifier without the ID: the only files that break the X12 rules
        assert len(claim.problems) == 1
        assert "NM109" in claim.problems[0].reason
        assert claim.problems[0].paths in (["insured.id"], ["insureds[0].unique_id"])
    else:
        assert claim.problems == []

    # every value read can be shown to a person in the segment it came from
    for path, value in flatten(claim.claim.model_dump(mode="json")).items():
        if value not in (None, []):
            assert any(touches(path, source) for source in claim.sources), path


def test_the_dev_set_has_both_formats_and_the_three_planted_files():
    formats = [key_of(c)["metadata"]["format"] for c in DEV]
    assert formats.count("837P") == 50 and formats.count("837I") == 40
    planted = [c for c in DEV if any("breaks_x12_rules" in i for i in key_of(c)["metadata"]["planted_issues"])]
    assert planted == ["claim_0034", "claim_0053", "claim_0240"]


# =============================================================================
# 2. The same claim, written differently
# =============================================================================


def reformat(text: str, element: str, component: str, repetition: str, terminator: str, newline: str) -> bytes:
    out = []
    for seg in segments_of(text):
        parts = seg.split("*")
        if parts[0] == "ISA":
            parts[11], parts[16] = repetition, component
        else:
            parts = [p.replace(":", component) for p in parts]
        out.append(element.join(parts))
    return "".join(s + terminator + newline for s in out).encode("ascii")


@pytest.mark.parametrize("claim_id", [P_SELF, P_DEPENDENT, I_TWO_PAYERS])
@pytest.mark.parametrize("seps", [("|", ">", "!", "~", ""),          # other separators, no line breaks
                                  ("*", ":", "^", "~", "\r\n"),      # Windows line breaks
                                  ("*", ":", "^", "~", ""),          # one long line
                                  ("|", ">", "!", "\n", "")])        # a line break as the terminator
def test_other_separators_and_line_breaks_read_the_same(claim_id, seps):
    text = text_of(claim_id)
    assert not set("|>!") & set(text)
    f = read_837(reformat(text, *seps))
    assert all_problems(f) == [] and len(f.claims) == 1
    assert dump(f) == truth(claim_id)


def test_a_byte_order_mark_and_blank_lines_before_the_isa_are_allowed():
    f = read_837(b"\xef\xbb\xbf\r\n" + text_of(P_SELF).encode("ascii"))
    assert all_problems(f) == [] and dump(f) == truth(P_SELF)


@pytest.mark.parametrize("end", [b"\x1a", b"\r\n\x1a", b"\x1a\r\n"])
def test_the_end_of_file_mark_older_systems_add_is_allowed(end):
    text = text_of(P_SELF)
    f = read_837(text.encode("ascii") + end)                 # Ctrl+Z (0x1A) after the last segment
    assert all_problems(f) == [] and dump(f) == truth(P_SELF)
    cut = read_837(text[: text.index("\nLX*2") + 4].encode("ascii") + end)   # but a file cut short still says so
    assert any("middle of a segment" in p.reason for p in cut.problems)


# =============================================================================
# 3. Many claims in one file
# =============================================================================


def transaction(claim_id: str, control: str) -> list[str]:
    """The ST..SE segments of a dev file, with a new control number."""
    segs = segments_of(text_of(claim_id))
    body = segs[segs.index(next(s for s in segs if s.startswith("ST*"))): -2]
    body[0] = "*".join(p if i != 2 else control for i, p in enumerate(body[0].split("*")))
    body[-1] = f"SE*{len(body)}*{control}"
    return body


def test_several_transactions_and_groups_in_one_file():
    p1, p2, i1 = P_SELF, P_DEPENDENT, I_TWO_PAYERS
    isa = segments_of(text_of(p1))[0]
    segs = [isa,
            "GS*HC*SENDER*RECEIVER*20260101*1200*7*X*005010X222A1", *transaction(p1, "0001"),
            *transaction(p2, "0002"), "GE*2*7",
            "GS*HC*SENDER*RECEIVER*20260101*1200*8*X*005010X223A2", *transaction(i1, "0001"), "GE*1*8",
            f"IEA*2*{isa.split('*')[13]}"]
    f = read_837(file_of(segs))
    assert all_problems(f) == []
    assert [(c.number, c.format) for c in f.claims] == [(1, "837P"), (2, "837P"), (3, "837I")]
    assert [dump(f, n) for n in range(3)] == [truth(p1), truth(p2), truth(i1)]


def test_several_billing_providers_in_one_transaction():
    a, b = segments_of(text_of(P_SELF)), segments_of(text_of(P_DEPENDENT))
    hl_a = [s for s in a if s.startswith("HL*")]

    def first_hl(segs):
        return segs.index(next(s for s in segs if s.startswith("HL*")))

    body_b = b[first_hl(b): -3]
    offset = len(hl_a)
    renumbered = []
    for s in body_b:
        if s.startswith("HL*"):
            parts = s.split("*")
            parts[1] = str(int(parts[1]) + offset)
            parts[2] = str(int(parts[2]) + offset) if parts[2] else ""
            s = "*".join(parts)
        renumbered.append(s)
    segs = a[:-3] + renumbered + a[-3:]
    f = read_837(file_of(segs))
    assert all_problems(f) == []
    assert [dump(f, 0), dump(f, 1)] == [truth(P_SELF), truth(P_DEPENDENT)]


def test_two_claims_for_one_subscriber():
    segs = segments_of(text_of(P_SELF))
    clm = segs.index(next(s for s in segs if s.startswith("CLM*")))
    claim_block = segs[clm:-3]
    second = ["*".join(["CLM", "SECOND", *s.split("*")[2:]]) if s.startswith("CLM*") else s for s in claim_block]
    f = read_837(file_of(segs[:-3] + second + segs[-3:]))
    assert all_problems(f) == [] and len(f.claims) == 2
    expected = truth(P_SELF)
    assert dump(f, 0) == expected
    expected["patient"]["account_number"] = "SECOND"
    assert dump(f, 1) == expected


# =============================================================================
# 4. A broken envelope or a file cut short
# =============================================================================


@pytest.mark.parametrize("seg_id, element, value, words", [
    ("SE", 1, "99", "SE01"), ("SE", 2, "9999", "SE02"), ("GE", 1, "2", "GE01"), ("GE", 2, "9977", "GE02"),
    ("IEA", 1, "2", "IEA01"), ("IEA", 2, "000009977", "IEA02")])
def test_wrong_counts_and_control_numbers_are_file_problems(seg_id, element, value, words):
    segs = segments_of(text_of(P_SELF))
    i = next(n for n, s in enumerate(segs) if s.startswith(seg_id + "*"))
    parts = segs[i].split("*")
    parts[element] = value
    segs[i] = "*".join(parts)
    f = read_837("".join(f"{s}~\n" for s in segs).encode("ascii"))
    assert len(f.problems) == 1 and words in f.problems[0].reason
    assert f.claims[0].problems == [] and dump(f) == truth(P_SELF)   # read, and every claim gets the problem


def test_a_file_cut_short_is_reported():
    text = text_of(P_SELF)
    segs = segments_of(text)
    without_trailers = read_837("".join(f"{s}~\n" for s in segs[:-3]).encode("ascii"))
    reasons = " ".join(p.reason for p in without_trailers.problems)
    assert "no SE" in reasons and "no GE" in reasons and "no IEA" in reasons
    assert dump(without_trailers) == truth(P_SELF)

    mid = read_837(text[: text.index("\nLX*2") + 4].encode("ascii"))   # stops inside "LX*"
    assert any("middle of a segment" in p.reason for p in mid.problems)
    assert len(mid.claims) == 1 and len(mid.claims[0].claim.service_lines) == 1

    isa_only = read_837(text[:107].encode("ascii"))
    assert isa_only.claims == [] and isa_only.problems


@pytest.mark.parametrize("insert, byte", [("É".encode("utf-8"), "0xC3"), (b"\xc9", "0xC9"), (b"\x07", "0x07")])
def test_a_character_outside_the_x12_set_is_reported(insert, byte):
    data = text_of(P_SELF).encode("ascii").replace(b"\nN3*", b"\nN3*" + insert, 1)
    f = read_837(data)
    assert any(byte in p.reason for p in f.problems)


def test_other_claim_types_and_versions_are_refused():
    text = text_of(P_SELF)
    dental = read_837(text.replace("005010X222A1", "005010X224A2").encode("ascii"))
    assert dental.claims == [] and "837D" in dental.problems[0].reason
    old = read_837(text.replace("*00501*", "*00401*", 1).encode("ascii"))
    assert old.claims == [] and "5010" in old.problems[0].reason
    for data in (b"", b"%PDF-1.7\n%...", b"hello"):
        f = read_837(data)
        assert f.claims == [] and len(f.problems) == 1


# =============================================================================
# 5. Missing, unknown or unmapped segments, and values that cannot be converted
# =============================================================================


def edited(claim_id: str, edit) -> object:
    segs = segments_of(text_of(claim_id))
    edit(segs)
    return read_837(file_of(segs))


def drop_first(prefix: str):
    def edit(segs):
        segs.remove(next(s for s in segs if s.startswith(prefix)))
    return edit


def insert_after(prefix: str, *new: str):
    def edit(segs):
        i = segs.index(next(s for s in segs if s.startswith(prefix)))
        segs[i + 1: i + 1] = new
    return edit


def replace_first(prefix: str, new: str):
    def edit(segs):
        i = segs.index(next(s for s in segs if s.startswith(prefix)))
        segs[i] = new
    return edit


def test_a_missing_line_date_is_a_problem_on_that_line():
    f = edited(P_SELF, drop_first("DTP*472*"))
    assert [p.paths for p in all_problems(f)] == [["service_lines[0].date_from"]]
    assert f.claims[0].claim.service_lines[0].date_from is None


@pytest.mark.parametrize("claim_id, prefix, words", [
    (I_TWO_PAYERS, "CL1*", "CL1"),
    (P_SELF, "HI*ABK", "principal diagnosis"),
    (I_TWO_PAYERS, "HI*ABK", "principal diagnosis"),
    (I_TWO_PAYERS, "DTP*434*", "statement period"),
    (P_DEPENDENT, "PAT*", "PAT"),
    (P_SELF, "DMG*", "DMG"),
])
def test_a_missing_required_segment_is_reported(claim_id, prefix, words):
    f = edited(claim_id, drop_first(prefix))
    assert any(words in p.reason for p in all_problems(f))


def test_an_address_without_its_city_line_is_reported():
    def edit(segs):   # the billing provider's N4 (the first N4 of the file)
        segs.remove(next(s for s in segs if s.startswith("N4*")))
    f = edited(P_SELF, edit)
    assert any("N3 without N4" in p.reason for p in all_problems(f))


def test_a_missing_payer_loop_is_reported():
    def edit(segs):
        i = segs.index(next(s for s in segs if s.startswith("NM1*PR*")))
        end = i + 1
        while segs[end].startswith(("N3*", "N4*", "REF*")):
            end += 1
        del segs[i:end]
    f = edited(P_SELF, edit)
    assert any("2010BB" in p.reason for p in all_problems(f))


def test_an_unknown_segment_is_reported():
    f = edited(P_SELF, insert_after("CLM*", "ZZZ*1"))
    assert [p.reason for p in all_problems(f)] == [f"segment {next(s.position for s in f.segments if s.id == 'ZZZ')} "
                                                   "(ZZZ) is not part of loop 2300 of an 837P"]


def test_a_line_rendering_provider_replaces_the_claim_one_on_its_line_only():
    f = edited(P_SELF, insert_after("DTP*472*", "NM1*82*1*DOE*JOHN****XX*1234567893"))
    assert all_problems(f) == []
    lines = f.claims[0].claim.service_lines
    expected = truth(P_SELF)["service_lines"]
    assert lines[0].rendering_provider_npi == "1234567893"
    assert [l.rendering_provider_npi for l in lines[1:]] == [l["rendering_provider_npi"] for l in expected[1:]]


def test_a_service_facility_for_one_line_goes_to_a_person():
    f = edited(P_SELF, insert_after("DTP*472*", "NM1*77*2*OTHER PLACE*****XX*1234567893", "N3*1 MAIN ST",
                                    "N4*OMAHA*NE*68102"))
    assert [p.paths for p in all_problems(f)] == [["service_facility"]]


def test_amounts_in_another_currency_are_reported():
    f = edited(P_SELF, insert_after("HL*1*", "CUR*85*CAD"))
    assert any("CAD" in p.reason for p in all_problems(f))


def test_codes_with_no_box_are_reported_and_left_blank():
    f = edited(P_SELF, lambda segs: segs.__setitem__(
        segs.index(next(s for s in segs if s.startswith("SBR*"))),
        "*".join(next(s for s in segs if s.startswith("SBR*")).split("*")[:9] + ["HM"])))
    assert f.claims[0].claim.insurance_type is None
    assert [p.paths for p in all_problems(f)] == [["insurance_type"]]

    f = edited(P_DEPENDENT, replace_first("PAT*", "PAT*53"))
    assert f.claims[0].claim.patient.relationship_to_insured is None
    assert [p.paths for p in all_problems(f)] == [["patient.relationship_to_insured"]]


@pytest.mark.parametrize("prefix, new, path", [
    ("DTP*472*", "DTP*472*D8*20261345", "service_lines[0].date_from"),
    ("PER*IC**TE*", "PER*IC**TE*402555014", "billing_provider.phone"),
])
def test_a_value_that_cannot_be_converted_is_left_blank(prefix, new, path):
    f = edited(P_SELF, replace_first(prefix, new))
    problems = all_problems(f)
    assert [p.paths for p in problems] == [[path]]
    assert flatten(dump(f))[path] is None


def test_a_charge_that_is_not_a_number_is_left_blank():
    def edit(segs):
        i = segs.index(next(s for s in segs if s.startswith("SV1*")))
        parts = segs[i].split("*")
        parts[2] = "12.3.4"
        segs[i] = "*".join(parts)
    f = edited(P_SELF, edit)
    assert [p.paths for p in all_problems(f)] == [["service_lines[0].charges"]]
    assert f.claims[0].claim.service_lines[0].charges is None


# =============================================================================
# 6. Quieter rule breaks: each would otherwise give a wrong value with no problem
# =============================================================================

P_OTHER_PAYER = first_dev(lambda t: "005010X222A1" in t and "\nSBR*S*" in t)


def set_element(prefix: str, n: int, value: str):
    def edit(segs):
        i = segs.index(next(s for s in segs if s.startswith(prefix)))
        parts = segs[i].split("*")
        parts[n] = value
        segs[i] = "*".join(parts)
    return edit


def insert_after_last(prefix: str, *new: str):
    def edit(segs):
        i = max(n for n, s in enumerate(segs) if s.startswith(prefix))
        segs[i + 1: i + 1] = new
    return edit


def reasons(f) -> str:
    return " | ".join(p.reason for p in all_problems(f))


def test_an_837i_attending_physician_appears_once():
    f = edited(I_TWO_PAYERS, insert_after("NM1*71*", "NM1*71*1*SMITH*JOHN****XX*1234567893"))
    assert "loop 2310A is repeated" in reasons(f)


@pytest.mark.parametrize("first, second", [("", "S"), ("PS", "S"), ("P", "T"), ("S", "S")])
def test_payer_rows_that_cannot_be_placed_are_reported(first, second):
    def edit(segs):
        set_element("SBR*P*", 1, first)(segs)
        set_element("SBR*S*", 1, second)(segs)
    f = edited(I_TWO_PAYERS, edit)
    [problem] = [p for p in all_problems(f) if "SBR01" in p.reason]
    assert problem.paths == ["payers", "insureds"]
    assert [p.name for p in f.claims[0].claim.payers] == [p["name"] for p in truth(I_TWO_PAYERS)["payers"]]


def test_rows_are_placed_by_responsibility_and_their_problems_follow_them():
    def edit(segs):          # the subscriber's insurance is the secondary one now, with a wrong SBR02
        i = segs.index(next(s for s in segs if s.startswith("SBR*P*")))
        j = segs.index(next(s for s in segs if s.startswith("SBR*S*")))
        segs[i] = segs[i].replace("SBR*P*18*", "SBR*S*01*", 1)
        segs[j] = segs[j].replace("SBR*S*", "SBR*P*", 1)
    f = edited(I_TWO_PAYERS, edit)
    claim, expected = f.claims[0].claim, truth(I_TWO_PAYERS)
    assert [p.name for p in claim.payers] == [expected["payers"][1]["name"], expected["payers"][0]["name"]]
    [problem] = all_problems(f)
    assert problem.paths == ["insureds[1].relationship_code"] and "SBR02" in problem.reason
    assert claim.insureds[0].relationship_code == "18" and claim.insureds[1].relationship_code is None
    assert len(f.claims[0].sources["insureds[0].relationship_code"]) == 1
    assert "insureds[1].relationship_code" not in f.claims[0].sources


def test_a_missing_subscriber_sbr_keeps_row_a_and_is_reported():
    f = edited(I_TWO_PAYERS, drop_first("SBR*P*"))
    assert [p.name for p in f.claims[0].claim.payers] == [p["name"] for p in truth(I_TWO_PAYERS)["payers"]]
    paths = [p.paths for p in all_problems(f)]
    assert ["insureds[0]"] in paths and ["payers", "insureds"] in paths


@pytest.mark.parametrize("claim_id, nm1", [(P_OTHER_PAYER, "NM1*DN*1*JONES*AMY****XX*1234567893"),
                                           (P_OTHER_PAYER, "NM1*82*1*JONES*AMY****XX*1234567893"),
                                           (I_TWO_PAYERS, "NM1*72*1*JONES*AMY****XX*1234567893")])
def test_a_provider_after_the_other_payers_is_reported(claim_id, nm1):
    f = edited(claim_id, insert_after_last("NM1*PR*", nm1))
    assert "out of place after the other payers" in reasons(f)


def test_diagnosis_codes_are_kept_as_sent_for_the_checks_to_judge():
    def edit(segs):
        i = segs.index(next(s for s in segs if s.startswith("HI*ABK:")))
        parts = segs[i].split("*")
        parts[1] = parts[1].lower()                       # 'ABK:a419'
        parts[1] = "ABK:" + parts[1][4:]
        parts[2] = parts[2][:7] + " " + parts[2][7:]      # 'ABF:R65 20'
        segs[i] = "*".join(parts)
    f = edited(P_SELF, edit)
    codes = f.claims[0].claim.diagnosis_codes
    assert codes[0] == codes[0].lower() and " " in codes[1]
    assert all_problems(f) == []
    flags = run_checks(f.claims[0].claim)
    assert any(fl.rule == "diagnosis_format" and fl.paths == ["diagnosis_codes[0]"] for fl in flags)
    assert any(fl.rule == "diagnosis_format" and fl.paths == ["diagnosis_codes[1]"] for fl in flags)


def test_837p_diagnoses_in_two_hi_segments_are_reported():
    def edit(segs):
        i = segs.index(next(s for s in segs if s.startswith("HI*ABK:")))
        parts = segs[i].split("*")
        segs[i: i + 1] = ["*".join(parts[:3]), "*".join(["HI", *parts[3:]])]
    f = edited(P_SELF, edit)
    [problem] = [p for p in all_problems(f) if "HI segments" in p.reason]
    assert "diagnosis_codes" in problem.paths and "service_lines[0].diagnosis_pointers" in problem.paths


@pytest.mark.parametrize("hole", ["ABF:", ""])
def test_an_empty_diagnosis_slot_is_reported_and_no_code_moves_up(hole):
    def edit(segs):
        i = segs.index(next(s for s in segs if s.startswith("HI*ABK:")))
        parts = segs[i].split("*")
        parts.insert(2, hole)
        segs[i] = "*".join(parts)
    f = edited(P_SELF, edit)
    [problem] = all_problems(f)
    assert "HI02 has no diagnosis code" in problem.reason
    assert "diagnosis_codes" in problem.paths and "service_lines[0].diagnosis_pointers" in problem.paths


@pytest.mark.parametrize("change", [
    lambda t: t.replace("\nLX*1~", "\nLX*\u00b9~", 1),                 # a superscript one: isdigit, not int
    lambda t: t.replace("\nLX*1~", "\nLX*" + "1" * 5000 + "~", 1),      # past Python's int conversion limit
    lambda t: t.replace("\nGE*1*", "\nGE*\u00b2*", 1),
    lambda t: t.replace("\nIEA*1*", "\nIEA*1*\u00b3", 1),
    lambda t: re.sub(r"(\nSV1\*[^~]*\*)([0-9:]+)~", "\\1\u00b2~", t, count=1),
])
def test_odd_numbers_are_problems_not_crashes(change):
    text = text_of(P_SELF)
    assert change(text) != text
    f = read_837(change(text).encode("latin-1"))
    assert all_problems(f)


def test_a_second_billing_contact_is_allowed_and_the_phone_is_found():
    f = edited(I_TWO_PAYERS, insert_after("REF*EI*", "PER*IC*JANE DOE*EM*BILLING@EXAMPLE.COM"))
    assert all_problems(f) == [] and dump(f) == truth(I_TWO_PAYERS)


@pytest.mark.parametrize("claim_id, edit, path", [
    (I_TWO_PAYERS, set_element("SV2*", 2, "HC"), "service_lines[0].hcpcs"),
    (I_TWO_PAYERS, replace_first("HI*BE:", "HI*BE:48"), "value_codes[0].amount"),
    (I_TWO_PAYERS, replace_first("HI*BE:", "HI*BE::::11.1"), "value_codes[0].code"),
    (P_SELF, set_element("SV1*", 1, "HC"), "service_lines[0].procedure_code"),
    (P_SELF, set_element("SV1*", 2, ""), "service_lines[0].charges"),
    (P_SELF, set_element("DTP*472*", 3, ""), "service_lines[0].date_from"),
    (P_SELF, set_element("CLM*", 2, ""), "total_charge"),
    (P_SELF, set_element("DMG*", 2, ""), "patient.date_of_birth"),
])
def test_a_required_part_left_empty_is_reported(claim_id, edit, path):
    f = edited(claim_id, edit)
    assert any(path in p.paths for p in all_problems(f))


def test_a_form_identification_loop_is_not_part_of_an_837i():
    f = edited(I_TWO_PAYERS, insert_after("DTP*472*", "LQ*UT*01.02", "FRM*1*Y"))
    assert "LQ" in reasons(f)


def test_a_stray_segment_in_the_envelope_is_one_problem():
    segs = segments_of(text_of(P_SELF))
    segs.insert(segs.index(next(s for s in segs if s.startswith("GE*"))), "NTE*ADD*STRAY")
    f = read_837("".join(f"{s}~\n" for s in segs).encode("ascii"))
    assert len(f.problems) == 1 and "out of place" in f.problems[0].reason
    assert dump(f) == truth(P_SELF)


def test_a_separator_that_values_use_is_refused():
    f = read_837(reformat(text_of(I_TWO_PAYERS), "*", ".", "^", "~", ""))   # '11.1' would read as 11
    assert f.claims == [] and "separator" in f.problems[0].reason


def test_a_payer_that_is_a_person_is_reported():
    f = edited(P_SELF, set_element("NM1*PR*", 2, "1"))
    assert any(p.paths == ["payer.name"] for p in all_problems(f)) and f.claims[0].claim.payer.name is None


def test_a_missing_payer_id_concerns_the_payer():
    def edit(segs):
        set_element("NM1*PR*", 8, "")(segs)
        set_element("NM1*PR*", 9, "")(segs)
    f = edited(P_SELF, edit)
    assert [p.paths for p in all_problems(f)] == [["payer"]]


# =============================================================================
# 7. Numbers too long, codes without a code, names, and the form's boxes
# =============================================================================


@pytest.mark.parametrize("claim_id, edit, path", [
    (P_SELF, set_element("SV1*", 4, "9" * 400), "service_lines[0].units"),          # would be infinity
    (P_SELF, set_element("SV1*", 2, "9" * 400), "service_lines[0].charges"),
    (P_SELF, set_element("CLM*", 2, "1234567890123456.7"), "total_charge"),      # would be rounded
    (I_TWO_PAYERS, set_element("SV2*", 5, "9" * 400), "service_lines[0].units"),
    (I_TWO_PAYERS, replace_first("HI*BE:", "HI*BE:48:::" + "9" * 400), "value_codes[0].amount"),
])
def test_a_number_too_long_to_hold_exactly_is_reported(claim_id, edit, path):
    f = edited(claim_id, edit)
    assert any(path in p.paths and "more digits" in p.reason for p in all_problems(f))


def test_amounts_that_are_held_exactly_are_not_reported():
    f = edited(P_SELF, set_element("CLM*", 2, "0012345678901.2300"))
    assert f.claims[0].claim.total_charge == 12345678901.23
    assert not any("more digits" in p.reason for p in all_problems(f))


@pytest.mark.parametrize("claim_id, edit, path", [
    (I_TWO_PAYERS, insert_after("HI*ABF:", "HI*BBR::D8:20260410"), "principal_procedure.code"),
    (I_TWO_PAYERS, insert_after("HI*ABF:", "HI*BBR:0DTJ4ZZ:D8:20260410", "HI*BBQ::D8:20260410"),
     "other_procedures[0].code"),
    (I_TWO_PAYERS, insert_after("HI*ABF:", "HI*DR"), "pps_code"),
    (I_TWO_PAYERS, insert_after("HI*ABF:", "HI*DR:"), "pps_code"),
    (I_TWO_PAYERS, set_element("CLM*", 1, ""), "patient_control_number"),
    (P_SELF, set_element("CLM*", 1, ""), "patient.account_number"),
])
def test_a_code_or_a_claim_id_left_empty_is_reported(claim_id, edit, path):
    f = edited(claim_id, edit)
    assert any(path in p.paths for p in all_problems(f))


def drop_loop(prefix: str):
    def edit(segs):
        i = segs.index(next(s for s in segs if s.startswith(prefix)))
        j = next(k for k in range(i + 1, len(segs)) if segs[k].startswith(("NM1*", "HL*", "CLM*")))
        del segs[i:j]
    return edit


@pytest.mark.parametrize("claim_id, edit, path", [
    (P_SELF, set_element("NM1*IL*", 2, "2"), "patient.name.last"),        # the boxes it would fill, so the
    (I_TWO_PAYERS, set_element("NM1*IL*", 2, "2"), "patient.name.last"),  # review does not list them again
    (P_SELF, drop_loop("NM1*IL*"), "patient"),
    (I_TWO_PAYERS, drop_loop("NM1*IL*"), "patient"),
])
def test_a_patient_name_the_reader_cannot_take_still_gives_a_claim(claim_id, edit, path):
    f = edited(claim_id, edit)
    claim = f.claims[0].claim
    assert claim is not None and claim.patient.name.last is None
    assert any(path in p.paths for p in all_problems(f))
    assert not any("schema" in p.reason for p in all_problems(f))


def test_a_missing_address_concerns_the_boxes_it_would_fill():
    def edit(segs):
        i = segs.index(next(s for s in segs if s.startswith("NM1*85*")))
        assert segs[i + 1].startswith("N3*") and segs[i + 2].startswith("N4*")
        del segs[i + 1: i + 3]
    [problem] = all_problems(edited(I_TWO_PAYERS, edit))
    assert problem.paths == [f"billing_provider.address.{box}" for box in ("line1", "city", "state", "zip")]


@pytest.mark.parametrize("count", [17, 18])
def test_more_other_diagnoses_than_fl67_holds_are_reported(count):
    codes = [f"ABF:R{n:03d}" for n in range(count)]

    def edit(segs):
        i = segs.index(next(s for s in segs if s.startswith("HI*ABF:")))
        segs[i: i + 1] = ["HI*" + "*".join(codes[:12]), "HI*" + "*".join(codes[12:])]
    f = edited(I_TWO_PAYERS, edit)
    assert len(f.claims[0].claim.other_diagnoses) == count
    reported = [p for p in all_problems(f) if "FL67 A-Q hold 17" in p.reason]
    assert [p.paths for p in reported] == ([["other_diagnoses"]] if count > 17 else [])


@pytest.mark.parametrize("providers, reported", [(2, False), (3, True)])
def test_more_other_physicians_than_fl78_79_hold_are_reported(providers, reported):
    loops = ["NM1*ZZ*1*LEE*ANN****XX*1234567893", "NM1*82*1*KIM*BO****XX*1234567893",
             "NM1*DN*1*ROE*JO****XX*1234567893"][:providers]
    f = edited(I_TWO_PAYERS, insert_after("NM1*71*", *loops))
    assert len(f.claims[0].claim.other_providers) == providers
    assert any("FL78-79 hold 2" in p.reason for p in all_problems(f)) == reported


@pytest.mark.parametrize("prefix, n, path", [("N3*", 1, "billing_provider.address.line1"),
                                             ("N4*", 1, "billing_provider.address.city"),
                                             ("N4*", 2, "billing_provider.address.state"),
                                             ("N4*", 3, "billing_provider.address.zip")])
def test_an_address_part_left_empty_is_reported(prefix, n, path):
    f = edited(P_SELF, set_element(prefix, n, ""))    # the billing provider's address: the first N3 and N4
    assert [p.paths for p in all_problems(f)] == [[path]]


def test_the_reader_does_not_use_the_generator():
    tree = ast.parse((REPO_ROOT / "intake" / "x12_reader.py").read_text(encoding="utf-8"))
    modules = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    modules += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not [m for m in modules if m and m.startswith("generator")]
