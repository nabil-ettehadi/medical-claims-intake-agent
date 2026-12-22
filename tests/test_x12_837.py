"""Tests for the electronic claims in data/x12/: the 837P / 837I files and their answer keys.

These tests check that
  * every committed 837 file and answer key is exactly what the writer produces,
  * every file passes X12 validation (pyx12 with the 5010 maps), except the claims
    with a planted missing member ID, which fail for that reason only,
  * each 837 answer key differs from the paper answer key only where it records
    a difference, and only by the rules of docs/X12_837_MAPPING.md, section 5,
  * the answer key keeps every field the intake agent reads,
  * the envelope is consistent (segment count, control numbers, ISA length),
  * made-up values (ZIP+4, payer IDs) are the same wherever they belong to the same thing.
"""

import copy
import io
import json
import logging
import re
from collections import defaultdict
from pathlib import Path

import pytest

from generator.render.x12_837 import (COBA_IDS, KEY_FIELDS, KNOWN_PAYER_IDS, RULES, amount, answer_key, composite,
                                      made_up_digits, project, seg, split_clinician, write_837, zip_plus_4)
from generator.reference.geography import MAC_BY_STATE
from intake.claim_paths import flatten
from intake.schema import Cms1500Claim
from intake.schema_ub04 import Ub04Claim

ROOT = Path(__file__).resolve().parents[1]
X12 = ROOT / "data" / "x12"


def _load():
    out = []
    for p in sorted((ROOT / "data" / "ground_truth").glob("claim_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out.append((d["fields"], d["metadata"]))
    return out


CLAIMS = _load()
IDS = [f["claim_id"] for f, _ in CLAIMS]


def committed(claim_id):
    return ((X12 / f"{claim_id}.837").read_text(encoding="ascii"),
            json.loads((X12 / f"{claim_id}.json").read_text(encoding="utf-8")))


def segments(text):
    assert text.endswith("~\n")
    return [s.split("*") for s in text[:-2].split("~\n")]


def test_every_claim_has_an_837_and_nothing_else_is_there():
    assert sorted(p.name for p in X12.iterdir()) == sorted([f"{i}.837" for i in IDS] + [f"{i}.json" for i in IDS])


@pytest.mark.parametrize("fields,meta", CLAIMS, ids=IDS)
def test_committed_files_are_what_the_writer_writes(fields, meta):
    text, key = committed(fields["claim_id"])
    assert write_837(fields, meta) == text
    assert answer_key(fields, meta) == key


def _pyx12_errors(text):
    import pyx12.params
    import pyx12.x12n_document
    logging.disable(logging.CRITICAL)
    report = io.StringIO()
    valid = pyx12.x12n_document.x12n_document(pyx12.params.params(), io.StringIO(text), io.StringIO(), None,
                                              fd_json=report)

    def walk(node):
        if isinstance(node, dict):
            yield from node.get("errors") or []
            for k, v in node.items():
                if k != "errors":
                    yield from walk(v)
        elif isinstance(node, list):
            for v in node:
                yield from walk(v)

    return valid, [e["err_str"] for e in walk(json.loads(report.getvalue()))
                   if e["err_str"] != "Segment has data element errors"]


def test_837_files_pass_x12_validation():
    """pyx12 accepts every file, with no warning, except a planted missing member ID (NM109)."""
    pytest.importorskip("pyx12")
    failed = []
    for claim_id in IDS:
        text, key = committed(claim_id)
        valid, errors = _pyx12_errors(text)
        planted = any(i["type"] == "missing_insured_id" for i in key["metadata"]["planted_issues"])
        if planted:
            assert not valid and errors, claim_id
            assert all("NM109" in e for e in errors), (claim_id, errors)
            failed.append(claim_id)
        else:
            assert valid and not errors, (claim_id, errors)
    assert len(failed) == sum(any(i["type"] == "missing_insured_id" for i in m["planted_issues"])
                              for _, m in CLAIMS) > 0


# Which fields each rule may change (list indexes written as []).
RULE_FIELDS = {
    "medicare_subscriber": {"insured.name", "patient.relationship_to_insured", "insured.policy_group_or_feca_number"},
    "subscriber_demographics": {"insured.date_of_birth", "insured.sex"},
    "no_credential": {"referring_provider.name", "billing_provider.name"},
    "facility_is_billing_location": {"service_facility"},
    "zip_plus_4": {"billing_provider.address.zip", "service_facility.address.zip"},
    "payer_id": {"payers[].health_plan_id"},
    "no_room_rate": {"service_lines[].rate"},
    "no_outpatient_admission": {"admission.date", "admission.hour"},
    "group_number_or_name": {"insured.insurance_plan_name", "insureds[].group_name"},
}


@pytest.mark.parametrize("fields,meta", CLAIMS, ids=IDS)
def test_answer_key_differs_from_the_paper_only_where_it_says(fields, meta):
    _, key = committed(fields["claim_id"])
    log = key["metadata"]["differences_from_paper"]
    paper = flatten(project(fields, KEY_FIELDS[fields["form_type"]]))
    x12 = flatten(key["fields"])
    changed = {p for p in paper.keys() | x12.keys() if paper.get(p, "<none>") != x12.get(p, "<none>")}
    logged = [d["field"] for d in log]
    assert len(logged) == len(set(logged))
    for p in changed:          # every change is recorded ...
        assert any(p == f or p.startswith(f + ".") for f in logged), p
    for d in log:              # ... and every record is a real change, by a documented rule
        assert d["rule"] in RULES and re.sub(r"\[\d+\]", "[]", d["field"]) in RULE_FIELDS[d["rule"]]
        assert d["paper"] != d["x12"]
        assert any(p == d["field"] or p.startswith(d["field"] + ".") for p in changed)


def test_rule_examples():
    """Spot checks of the rules on the claims they apply to."""
    by_rule = defaultdict(list)
    for fields, meta in CLAIMS:
        _, key = committed(fields["claim_id"])
        for d in key["metadata"]["differences_from_paper"]:
            by_rule[d["rule"]].append((fields, meta, key, d))
    assert set(by_rule) == set(RULES)                  # every rule is used somewhere
    for fields, meta, key, d in by_rule["medicare_subscriber"]:
        assert meta["payer_category"] == "medicare"
        assert key["fields"]["insured"]["name"] == fields["patient"]["name"]
    for fields, meta, key, d in by_rule["subscriber_demographics"]:
        rel = key["fields"]["patient"]["relationship_to_insured"]
        expected = fields["patient"][d["field"].split(".")[1]] if rel == "self" else None
        assert d["x12"] == expected
    for fields, meta, key, d in by_rule["zip_plus_4"]:
        assert re.fullmatch(r"\d{5}-\d{4}", d["x12"]) and d["x12"][:5] == d["paper"]
    for fields, meta, key, d in by_rule["no_outpatient_admission"]:
        assert fields["type_of_bill"][1:3] != "11"
    for fields, meta, key, d in by_rule["group_number_or_name"]:
        k = key["fields"]
        number = (k["insured"]["policy_group_or_feca_number"] if fields["form_type"] == "CMS-1500"
                  else k["insureds"][int(d["field"][9])]["group_number"])
        assert number and d["paper"] and d["x12"] is None


def test_no_sbr_has_both_a_group_number_and_a_group_name():
    """SBR04 only when SBR03 is not used (X12 RFI 2188; the same rule in loop 2320)."""
    sbrs = [s for claim_id in IDS for s in segments(committed(claim_id)[0]) if s[0] == "SBR"]
    assert sbrs and not [s for s in sbrs if len(s) > 4 and s[3] and s[4]]


@pytest.mark.parametrize("fields,meta", CLAIMS, ids=IDS)
def test_answer_key_keeps_every_field_the_agent_reads(fields, meta):
    """The agent's schema reads the same claim from the full paper key and from its projection."""
    model = Cms1500Claim if fields["form_type"] == "CMS-1500" else Ub04Claim
    assert model.model_validate(project(fields, KEY_FIELDS[fields["form_type"]])) == model.model_validate(fields)
    _, key = committed(fields["claim_id"])
    model.model_validate(key["fields"])                 # and the 837 answer key is a valid claim


@pytest.mark.parametrize("fields,meta", CLAIMS, ids=IDS)
def test_planted_issues_in_the_837(fields, meta):
    _, key = committed(fields["claim_id"])
    paper = [i["type"] for i in meta["planted_issues"]]
    x12 = key["metadata"]["planted_issues"]
    assert [i["type"] for i in x12] == [t for t in paper if t != "signature_date_before_service"]
    assert all(("breaks_x12_rules" in i) == (i["type"] == "missing_insured_id") for i in x12)
    assert key["metadata"]["has_planted_issues"] == bool(x12)


@pytest.mark.parametrize("fields,meta", CLAIMS, ids=IDS)
def test_envelope(fields, meta):
    text, key = committed(fields["claim_id"])
    assert text.isascii() and "\r" not in text
    segs = segments(text)
    isa = "*".join(segs[0])
    assert len(isa) + 1 == 106 and isa[101:104] == "*T*" and isa[104] == ":"   # fixed length, with the ~
    ids = [s[0] for s in segs]
    assert ids[:3] == ["ISA", "GS", "ST"] and ids[-3:] == ["SE", "GE", "IEA"]
    st, se, gs, ge, iea = segs[2], segs[-3], segs[1], segs[-2], segs[-1]
    assert int(se[1]) == len(segs) - 4                  # ST to SE, both included
    assert se[2] == st[2] and ge == ["GE", "1", gs[6]] and iea == ["IEA", "1", segs[0][13]]
    assert st[3] == gs[8] == key["metadata"]["x12_version"]
    assert ids.count("CLM") == 1 and ids.count("LX") == len(fields["service_lines"])
    assert [s[1] for s in segs if s[0] == "LX"] == [str(i) for i in range(1, len(fields["service_lines"]) + 1)]


def test_some_values_where_the_mapping_puts_them():
    """A few values read straight from the file, per docs/X12_837_MAPPING.md."""
    for fields, meta in CLAIMS:
        text, key = committed(fields["claim_id"])
        segs = segments(text)
        clm = next(s for s in segs if s[0] == "CLM")
        k = key["fields"]
        if fields["form_type"] == "CMS-1500":
            assert clm[1] == k["patient"]["account_number"] and float(clm[2]) == k["total_charge"]
            hi = next(s for s in segs if s[0] == "HI")
            assert [c.split(":")[1] for c in hi[1:]] == [d.replace(".", "") for d in k["diagnosis_codes"]]
            charges = [float(s[2]) for s in segs if s[0] == "SV1"]
            assert charges == [line["charges"] for line in k["service_lines"]]
        else:
            assert clm[1] == k["patient_control_number"] and float(clm[2]) == k["total_charges"]
            assert clm[5] == f"{k['type_of_bill'][1:3]}:A:{k['type_of_bill'][3]}"
            assert [s[1] for s in segs if s[0] == "SV2"] == [line["revenue_code"] for line in k["service_lines"]]
        billing = next(s for s in segs if s[:2] == ["NM1", "85"])
        n4 = segs[segs.index(billing) + 2]
        assert billing[9] == k["billing_provider"]["npi"] and n4[3] == k["billing_provider"]["address"]["zip"].replace("-", "")


def test_made_up_values_are_stable():
    """The same address always gets the same +4; a payer always gets the same made-up ID, and no
    two payers share one.

    Only the IDs the writer makes up are checked: an ID printed in FL51 is copied as printed.
    Original Medicare on a UB-04 gets one ID per contractor region, whether the row says MEDICARE
    or MEDICARE PART A; on a CMS-1500 the payer name already names the contractor and region.
    """
    zips, ids_of, owners_of = defaultdict(set), defaultdict(set), defaultdict(set)
    published = set(KNOWN_PAYER_IDS.values()) | set(COBA_IDS.values())
    for fields, meta in CLAIMS:
        text, key = committed(fields["claim_id"])
        k = key["fields"]
        addresses = [k["billing_provider"]["address"]]
        if fields["form_type"] == "CMS-1500":
            if k["service_facility"]:
                addresses.append(k["service_facility"]["address"])
            pr = next(s for s in segments(text) if s[:2] == ["NM1", "PR"])       # 2010BB, the primary
            payers = [(pr[3], pr[9])]
        else:
            made_up = {d["field"] for d in key["metadata"]["differences_from_paper"] if d["rule"] == "payer_id"}
            region = MAC_BY_STATE[k["billing_provider"]["address"]["state"]][1]
            payers = [(("MEDICARE", region) if row["name"] in ("MEDICARE", "MEDICARE PART A") else row["name"],
                       row["health_plan_id"])
                      for i, row in enumerate(k["payers"]) if f"payers[{i}].health_plan_id" in made_up]
        for a in addresses:
            zips[(a["line1"], a["city"], a["state"], a["zip"][:5])].add(a["zip"])
        for who, pid in payers:
            ids_of[who].add(pid)
            if pid not in published:
                owners_of[pid].add(who)
    assert len(zips) > 50 and all(len(v) == 1 for v in zips.values())
    assert any(isinstance(who, tuple) for who in ids_of)              # UB-04 Medicare rows are included
    assert {who: v for who, v in ids_of.items() if len(v) > 1} == {}
    assert {pid: v for pid, v in owners_of.items() if len(v) > 1} == {}
    assert made_up_digits(5, "payer", "X") == made_up_digits(5, "payer", "X") != made_up_digits(5, "payer", "Y")
    assert zip_plus_4({"line1": "1 MAIN ST", "city": "A", "state": "NE", "zip": "68102"})[:6] == "68102-"
    with pytest.raises(ValueError):
        zip_plus_4({"line1": "1 MAIN ST", "city": "A", "state": "NE", "zip": "6810"})


# Edge cases the dataset does not contain, written from a changed copy of a clean dev claim.
DEV = set((ROOT / "data" / "splits" / "dev.txt").read_text().split())


def _clean_dev_claim(form):
    for fields, meta in CLAIMS:
        if (fields["claim_id"] in DEV and fields["form_type"] == form and not meta["planted_issues"]
                and meta["payer_category"] == "commercial" and meta["secondary_payer"] is None):
            return copy.deepcopy(fields), copy.deepcopy(meta)
    raise AssertionError(f"no clean dev {form} claim")


def test_edge_cases_the_837p_writes_correctly():
    """A service date range, a line with its own place of service, an auto accident."""
    pytest.importorskip("pyx12")
    fields, meta = _clean_dev_claim("CMS-1500")
    lines = fields["service_lines"]
    first = lines[0]["date_from"]
    lines[0]["date_to"] = first[:8] + f"{int(first[8:]) + 2:02d}" if int(first[8:]) <= 26 else first
    other_pos = "22" if lines[0]["place_of_service"] != "22" else "11"
    lines[-1]["place_of_service"] = other_pos
    fields["condition_related_to"].update(auto_accident=True, auto_accident_state="NE")
    fields["date_of_current_illness"] = {"date": first, "qualifier": "431"}
    text = write_837(fields, meta)
    valid, errors = _pyx12_errors(text)
    assert valid and not errors, errors
    segs = segments(text)
    dates = [s for s in segs if s[:2] == ["DTP", "472"]]
    assert dates[0][2] == "RD8" and dates[0][3] == f"{first.replace('-', '')}-{lines[0]['date_to'].replace('-', '')}"
    sv1 = [s for s in segs if s[0] == "SV1"]
    assert sv1[-1][5] == other_pos and all(len(s) < 6 or s[5] == "" for s in sv1[:-1])
    clm = next(s for s in segs if s[0] == "CLM")
    assert clm[11] == "AA:::NE" and ["DTP", "439", "D8", first.replace("-", "")] in segs


def test_edge_cases_the_837i_refuses_rather_than_writes_wrong():
    """Cases the writer cannot express yet raise an error instead of writing a misleading file."""
    fields, meta = _clean_dev_claim("UB-04")
    third = copy.deepcopy(fields)
    third["payers"] += [copy.deepcopy(fields["payers"][0])] * 2
    third["insureds"] += [copy.deepcopy(fields["insureds"][0])] * 2
    prior = copy.deepcopy(fields)
    prior["payers"][0]["prior_payments"] = 10.0
    order = copy.deepcopy(fields)
    order["other_providers"] = [{"qualifier": "DN", "npi": "1234567893", "last": "DOE", "first": "JANE"},
                                {"qualifier": "82", "npi": "1245319599", "last": "ROE", "first": "JOHN"}]
    for changed in (third, prior, order):
        with pytest.raises(NotImplementedError):
            write_837(changed, meta)


def test_clinician_names_split_and_lose_only_the_credential():
    assert split_clinician("EMMA K LARSON PA-C") == {"last": "LARSON", "first": "EMMA", "middle_initial": "K",
                                                     "suffix": None}
    assert split_clinician("AISHA B JONES PT, DPT")["last"] == "JONES"
    assert split_clinician("AISHA JONES PT DPT") == {"last": "JONES", "first": "AISHA", "middle_initial": None,
                                                     "suffix": None}
    assert split_clinician("RUTH BUTLER PSYD")["first"] == "RUTH"
    with pytest.raises(ValueError):
        split_clinician("MADONNA")
    names = set()
    for fields, meta in CLAIMS:
        if fields["form_type"] == "CMS-1500":
            if fields["referring_provider"]:
                names.add(fields["referring_provider"]["name"])
            if meta.get("rendering_provider"):
                names.add(meta["rendering_provider"]["name"])
    for name in names:
        parts = split_clinician(name)
        rebuilt = " ".join(p for p in (parts["first"], parts["middle_initial"], parts["last"]) if p)
        assert name.startswith(rebuilt + " ") or name == rebuilt


def test_segments_refuse_separators_and_trim_trailing_empty_elements():
    assert seg("NM1", "IL", "1", "DOE", "", "") == "NM1*IL*1*DOE"
    assert seg("HI", composite("ABK", "I214", "", "", "", "", "", "", "Y")) == "HI*ABK:I214:::::::Y"
    assert seg("SV2", "0120", "", "1848", "DA", "2") == "SV2*0120**1848*DA*2"
    for bad in ("A*B", "A:B", "A^B", "A~B", "CAFÉ", "A\nB"):
        with pytest.raises(ValueError):
            seg("NTE", "ADD", bad)
    assert [amount(x) for x in (351.0, 1234.5, 0.0, 11.1, 0.5)] == ["351", "1234.5", "0", "11.1", "0.5"]
