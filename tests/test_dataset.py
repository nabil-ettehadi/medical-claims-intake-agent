"""Consistency tests for the generated dataset.

Run with:  python -m pytest -q

These tests check that
  * the committed data is exactly what the generator produces (reproducibility),
  * every PDF actually shows the values stored in its answer key,
  * the data is internally consistent (totals, dates, codes, NPIs, ages ...)
    EXCEPT where a problem was deliberately planted and documented,
  * the dev/eval split is balanced.
"""

import csv
import datetime as dt
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pytest
from pypdf import PdfReader

from generator.dataset import build_dataset, load_config
from generator.identity import is_valid_npi
from generator.reference import codes as C
from generator.split import assign_split

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "config.toml")
DATA = ROOT / CFG["dataset"]["output_dir"]


def load_all():
    out = []
    for p in sorted((DATA / "ground_truth").glob("claim_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out.append((d["fields"], d["metadata"]))
    return out


CLAIMS = load_all()
MANIFEST = list(csv.DictReader(open(DATA / "manifest.csv", newline="", encoding="utf-8")))


def planted(meta, kind):
    return any(i["type"] == kind for i in meta["planted_issues"])


def ids(claims):
    return [f["claim_id"] for f, _ in claims]


# ---------------------------------------------------------------------------
# counts, split, reproducibility
# ---------------------------------------------------------------------------
def test_counts_match_config():
    forms = Counter(f["form_type"] for f, _ in CLAIMS)
    assert forms["CMS-1500"] == CFG["dataset"]["n_cms1500"]
    assert forms["UB-04"] == CFG["dataset"]["n_ub04"]
    assert len(MANIFEST) == len(CLAIMS)
    assert len(list((DATA / "pdfs").glob("claim_*.pdf"))) == len(CLAIMS)


def test_split_sizes_and_balance():
    n_dev = CFG["split"]["n_dev"]
    dev = [r for r in MANIFEST if r["split"] == "dev"]
    assert len(dev) == n_dev
    frac = n_dev / len(MANIFEST)
    for key in CFG["split"]["stratify_on"]:
        total, in_dev = Counter(r[key] for r in MANIFEST), Counter(r[key] for r in dev)
        for value, n in total.items():
            # each stratum's dev share is within 1-2 documents of proportional
            assert abs(in_dev[value] - n * frac) <= 2, (key, value, in_dev[value], n * frac)
    split_files = {name: (DATA / "splits" / f"{name}.txt").read_text().split() for name in ("dev", "eval")}
    assert set(split_files["dev"]) == {r["claim_id"] for r in dev}
    assert not set(split_files["dev"]) & set(split_files["eval"])


def test_resplit_is_exact_and_deterministic():
    recs = [dict(r) for r in MANIFEST]
    a = assign_split([dict(r) for r in recs], 80, 3, CFG["split"]["stratify_on"])
    b = assign_split([dict(r) for r in recs], 80, 3, CFG["split"]["stratify_on"])
    assert sum(r["split"] == "dev" for r in a) == 80
    assert [r["split"] for r in a] == [r["split"] for r in b]


def _hashes(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file() and p.name != "manifest.csv"}


@pytest.mark.slow
def test_committed_data_is_reproducible(tmp_path, monkeypatch):
    """Rebuilding from config.toml must reproduce the committed files byte-for-byte."""
    cfg = load_config(ROOT / "config.toml")
    cfg["dataset"]["output_dir"] = str(tmp_path / "data")
    monkeypatch.chdir(ROOT)
    build_dataset(cfg, verbose=False)
    fresh = _hashes(tmp_path / "data")
    committed = {k: v for k, v in _hashes(DATA).items() if k in fresh}
    assert fresh.keys() == committed.keys()
    assert fresh == committed


# ---------------------------------------------------------------------------
# PDF <-> answer key agreement
# ---------------------------------------------------------------------------
def pdf_text(claim_id):
    reader = PdfReader(DATA / "pdfs" / f"{claim_id}.pdf")
    return reader, " ".join(page.extract_text() or "" for page in reader.pages)


def norm(s):
    return re.sub(r"\s+", " ", s)


@pytest.mark.parametrize("fields,meta", CLAIMS, ids=ids(CLAIMS))
def test_pdf_shows_answer_key_values(fields, meta):
    reader, text = pdf_text(fields["claim_id"])
    text = norm(text)
    assert len(reader.pages) == fields["page_count"]
    cms = fields["form_type"] == "CMS-1500"
    patient_last = fields["patient"]["name"]["last"]
    assert patient_last in text
    lines = fields["service_lines"]
    if cms:
        dx = fields["diagnosis_codes"]
        member_id = fields["insured"]["id"]
        total = fields["total_charge"]
        for ln in lines:
            assert ln["procedure_code"] in text
    else:
        dx = [fields["principal_diagnosis"]["code"]] + [d["code"] for d in fields["other_diagnoses"]]
        member_id = fields["insureds"][0]["unique_id"]
        total = fields["total_charges"]
        for ln in lines:
            assert ln["revenue_code"] in text
            if ln["hcpcs"]:
                assert ln["hcpcs"] in text
        if fields["pps_code"]:
            assert fields["pps_code"] in text
        if fields["principal_procedure"]:
            assert fields["principal_procedure"]["code"] in text
    for code in dx:
        assert code.replace(".", "") in text, code
    if member_id:
        assert member_id in text
    assert fields["billing_provider"]["npi"] in text
    dollars, cents = f"{total:.2f}".split(".")
    assert f"{dollars} {cents}" in text or f"{dollars}{cents}" in text.replace(" ", "")


# ---------------------------------------------------------------------------
# internal consistency (unless a problem was planted on purpose)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fields,meta", CLAIMS, ids=ids(CLAIMS))
def test_totals(fields, meta):
    if planted(meta, "total_charge_mismatch"):
        return
    if fields["form_type"] == "CMS-1500":
        assert round(sum(l["charges"] for l in fields["service_lines"]), 2) == fields["total_charge"]
    else:
        assert round(sum(l["total_charges"] for l in fields["service_lines"]), 2) == fields["total_charges"]
        for l in fields["service_lines"]:
            if l["rate"] is not None:
                assert round(l["rate"] * l["units"], 2) == l["total_charges"]


@pytest.mark.parametrize("fields,meta", CLAIMS, ids=ids(CLAIMS))
def test_npis(fields, meta):
    npis = [fields["billing_provider"]["npi"]]
    if fields["form_type"] == "CMS-1500":
        npis += [l["rendering_provider_npi"] for l in fields["service_lines"] if l["rendering_provider_npi"]]
        if fields["referring_provider"]:
            npis.append(fields["referring_provider"]["npi"])
    else:
        npis.append(fields["attending_provider"]["npi"])
    bad = [n for n in npis if not is_valid_npi(n)]
    if planted(meta, "invalid_npi_check_digit"):
        assert bad == [fields["billing_provider"]["npi"]]
    else:
        assert not bad


@pytest.mark.parametrize("fields,meta", CLAIMS, ids=ids(CLAIMS))
def test_codes_are_valid(fields, meta):
    if fields["form_type"] == "CMS-1500":
        dx = fields["diagnosis_codes"]
        procs = [l["procedure_code"] for l in fields["service_lines"]]
        for l in fields["service_lines"]:
            assert l["place_of_service"] in C.PLACE_OF_SERVICE
            assert all(m in C.MODIFIERS for m in l["modifiers"])
            letters = "ABCDEFGHIJKL"[:len(dx)]
            if not planted(meta, "diagnosis_pointer_out_of_range"):
                assert all(p in letters for p in l["diagnosis_pointers"])
    else:
        dx = [fields["principal_diagnosis"]["code"]] + [d["code"] for d in fields["other_diagnoses"]]
        dx += [e["code"] for e in fields["external_cause_codes"]]
        procs = [l["hcpcs"] for l in fields["service_lines"] if l["hcpcs"]]
        assert all(l["revenue_code"] in C.REVENUE_CODES for l in fields["service_lines"])
        for p in [fields["principal_procedure"]] + fields["other_procedures"]:
            if p:
                assert p["code"] in C.ICD10_PCS
        assert fields["type_of_bill"][:3] + "1" in C.TYPE_OF_BILL
    invalid = [c for c in dx if c not in C.ICD10_CM]
    if planted(meta, "invalid_diagnosis_code"):
        assert len(invalid) == 1
    else:
        assert not invalid, invalid
    assert all(p in C.CPT_HCPCS for p in procs)


@pytest.mark.parametrize("fields,meta", CLAIMS, ids=ids(CLAIMS))
def test_dates_and_ages(fields, meta):
    start = dt.date.fromisoformat(CFG["dataset"]["service_date_start"])
    latest = dt.date.fromisoformat(CFG["dataset"]["latest_claim_date"])
    dob = dt.date.fromisoformat(fields["patient"]["date_of_birth"])
    if fields["form_type"] == "CMS-1500":
        dos = [dt.date.fromisoformat(l["date_from"]) for l in fields["service_lines"]]
        signed = dt.date.fromisoformat(fields["physician_signature"]["date"])
        if not planted(meta, "signature_date_before_service"):
            assert signed >= max(dos)
        assert signed <= latest
    else:
        sp = fields["statement_period"]
        frm, thr = dt.date.fromisoformat(sp["from"]), dt.date.fromisoformat(sp["through"])
        dos = [frm, thr]
        assert frm <= thr <= dt.date.fromisoformat(fields["creation_date"]) <= latest
        if not planted(meta, "line_date_outside_statement_period"):
            for l in fields["service_lines"]:
                if l["service_date"]:
                    assert frm <= dt.date.fromisoformat(l["service_date"]) <= thr
    assert min(dos) >= start
    assert dob < min(dos)
    age = min(dos).year - dob.year - ((min(dos).month, min(dos).day) < (dob.month, dob.day))
    assert age == meta["patient_age"]
    cat = meta["payer_category"]
    if cat in ("medicare", "medicare_advantage") and meta["scenario"] != "op_dialysis_month":
        assert age >= 65
    if cat in ("commercial", "medicaid", "tricare"):
        assert age < 65


@pytest.mark.parametrize("fields,meta",
                         [c for c in CLAIMS if c[1]["setting"] == "inpatient"],
                         ids=ids([c for c in CLAIMS if c[1]["setting"] == "inpatient"]))
def test_inpatient_days(fields, meta):
    los = meta["length_of_stay"]
    sp = fields["statement_period"]
    assert (dt.date.fromisoformat(sp["through"]) - dt.date.fromisoformat(sp["from"])).days == los
    room_days = sum(l["units"] for l in fields["service_lines"] if l["revenue_code"] in ("0120", "0122", "0200"))
    if not planted(meta, "room_units_los_mismatch"):
        assert room_days == los
    covered = next(v["amount"] for v in fields["value_codes"] if v["code"] == "80")
    if not planted(meta, "covered_days_mismatch"):
        assert covered == los
    if not planted(meta, "missing_drg"):
        assert fields["pps_code"] and len(fields["pps_code"]) == 3


def test_planted_issue_rate():
    n_issue_docs = sum(1 for _, m in CLAIMS if m["planted_issues"])
    expected = (round(CFG["difficulty"]["planted_issue_rate"] * CFG["dataset"]["n_cms1500"])
                + round(CFG["difficulty"]["planted_issue_rate"] * CFG["dataset"]["n_ub04"]))
    assert n_issue_docs == expected
    for _, m in CLAIMS:
        for issue in m["planted_issues"]:
            assert {"type", "location", "field_path", "printed_value", "expected_value", "description"} <= issue.keys()
