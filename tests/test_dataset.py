"""Consistency tests for the generated dataset.

Run with:  python -m pytest -q          (add  -m "not slow"  to skip the two rebuild tests)

These tests check that
  * the committed data is exactly what the generator produces (reproducibility),
  * every PDF shows every value of its answer key, and prints nothing that is
    not in the answer key (two-way check on the typed text),
  * the data is internally consistent (totals, dates, codes, NPIs, ages ...)
    EXCEPT where a problem was planted and documented,
  * the claims follow real-world coding and billing rules (ICD-10-CM
    combination codes, business days, coordination of benefits, Medicare /
    Medicaid conventions, ESRD billing, stable provider identities ...),
  * the dev/eval split is balanced,
  * scanned and faxed claims are image-only PDFs, reproducible, and never
    change the digital claims or their split.
"""

import copy
import csv
import datetime as dt
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest
from pypdf import PdfReader

from generator.builder import (UNSCHEDULED_PROF, apply_coding_rules, federal_holidays, is_business_day,
                               pick_dob, age_on)
from generator.dataset import build_dataset, load_config, plan_documents
from generator.identity import CMS_STATE_CODES, CREDENTIAL_TAXONOMY, is_valid_npi
from generator.issues import ISSUE_TYPES, resolve_path
from generator.reference import codes as C
from generator.reference.scenarios import SCENARIOS
from generator.render.cms1500 import render_cms1500
from generator.render.common import name_lfm, phone_parts, split_money
from generator.render.scan import HEADER_IN, MARGIN_IN, PROFILES, WORK_DPI, _rng, degrade_pdf, placement
from generator.render.ub04 import render_ub04
from generator.split import assign_split, scanned_counts, split_records
from tests.pictures import MEASURED_SYSTEM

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
CMS = [c for c in CLAIMS if c[0]["form_type"] == "CMS-1500"]
UB = [c for c in CLAIMS if c[0]["form_type"] == "UB-04"]
SCANNED = [c for c in CLAIMS if "capture" in c[1]]
MANIFEST = list(csv.DictReader(open(DATA / "manifest.csv", newline="", encoding="utf-8")))
DIGITAL_ROWS = [r for r in MANIFEST if r["source"] == "digital"]
SCANNED_ROWS = [r for r in MANIFEST if r["source"] != "digital"]


def planted(meta, kind):
    return any(i["type"] == kind for i in meta["planted_issues"])


def ids(claims):
    return [f["claim_id"] for f, _ in claims]


def d(s):
    return dt.date.fromisoformat(s)


def all_dx(fields):
    if fields["form_type"] == "CMS-1500":
        return list(fields["diagnosis_codes"])
    return [fields["principal_diagnosis"]["code"]] + [x["code"] for x in fields["other_diagnoses"]]


# ---------------------------------------------------------------------------
# counts, split, reproducibility
# ---------------------------------------------------------------------------
def test_counts_match_config():
    scanned = scanned_counts(CFG)
    digital = Counter(r["form_type"] for r in DIGITAL_ROWS)
    assert digital["CMS-1500"] == CFG["dataset"]["n_cms1500"]
    assert digital["UB-04"] == CFG["dataset"]["n_ub04"]
    assert Counter(r["form_type"] for r in SCANNED_ROWS) == {f: sum(n) for f, n in scanned.items()}
    assert len(SCANNED) == len(SCANNED_ROWS)
    assert len(MANIFEST) == len(CLAIMS)
    assert len(list((DATA / "pdfs").glob("claim_*.pdf"))) == len(CLAIMS)


def test_every_scenario_and_issue_type_appears():
    assert {m["scenario"] for _, m in CLAIMS} == set(SCENARIOS)
    for form in ISSUE_TYPES:
        seen = {i["type"] for f, m in CLAIMS if f["form_type"] == form for i in m["planted_issues"]}
        assert seen == set(ISSUE_TYPES[form]), (form, set(ISSUE_TYPES[form]) - seen)


def test_split_sizes_and_balance():
    n_dev = CFG["split"]["n_dev"]
    dev = [r for r in DIGITAL_ROWS if r["split"] == "dev"]
    assert len(dev) == n_dev
    frac = n_dev / len(DIGITAL_ROWS)
    for key in CFG["split"]["stratify_on"]:
        total, in_dev = Counter(r[key] for r in DIGITAL_ROWS), Counter(r[key] for r in dev)
        for value, n in total.items():
            # each stratum's dev share is within 1-2 documents of proportional
            assert abs(in_dev[value] - n * frac) <= 2, (key, value, in_dev[value], n * frac)
    split_files = {name: (DATA / "splits" / f"{name}.txt").read_text().split() for name in ("dev", "eval")}
    assert set(split_files["dev"]) == {r["claim_id"] for r in MANIFEST if r["split"] == "dev"}
    assert set(split_files["dev"]) | set(split_files["eval"]) == {r["claim_id"] for r in MANIFEST}
    assert not set(split_files["dev"]) & set(split_files["eval"])


def test_scanned_share_is_the_same_in_dev_and_eval():
    for form, (n_dev, n_eval) in scanned_counts(CFG).items():
        rows = [r for r in SCANNED_ROWS if r["form_type"] == form]
        dev = [r for r in rows if r["split"] == "dev"]
        assert (len(dev), len(rows) - len(dev)) == (n_dev, n_eval)
        all_dev = sum(r["split"] == "dev" for r in MANIFEST if r["form_type"] == form)
        all_eval = sum(r["split"] == "eval" for r in MANIFEST if r["form_type"] == form)
        assert abs(n_dev / all_dev - n_eval / all_eval) <= 1 / min(all_dev, all_eval), form
        for key in ("source", "degradation"):        # capture type and severity are balanced too
            for value, n in Counter(r[key] for r in rows).items():
                in_dev = sum(r[key] == value for r in dev)
                assert abs(in_dev - n * n_dev / len(rows)) <= 1.5, (form, key, value, in_dev)


def test_scanned_section_never_changes_the_digital_plan_or_split():
    """Removing or resizing [scanned] leaves the digital plan and the digital split exactly as they are.
    (The digital FILES are checked byte for byte by the slow test below.)"""
    without, bigger = copy.deepcopy(CFG), copy.deepcopy(CFG)
    del without["scanned"]
    bigger["scanned"].update(seed=1, n_cms1500_dev=20, n_ub04_eval=50)
    assert plan_documents(without) == plan_documents(CFG) == plan_documents(bigger)
    alone = split_records([dict(r) for r in DIGITAL_ROWS], without)
    assert {r["claim_id"]: r["split"] for r in alone} == {r["claim_id"]: r["split"] for r in DIGITAL_ROWS}
    # and re-splitting everything reproduces the committed split
    again = split_records([dict(r) for r in MANIFEST], CFG)
    assert [r["split"] for r in again] == [r["split"] for r in MANIFEST]


def test_resplit_is_exact_and_deterministic():
    recs = [dict(r) for r in MANIFEST]
    a = assign_split([dict(r) for r in recs], 80, 3, CFG["split"]["stratify_on"])
    b = assign_split([dict(r) for r in recs], 80, 3, CFG["split"]["stratify_on"])
    assert sum(r["split"] == "dev" for r in a) == 80
    assert [r["split"] for r in a] == [r["split"] for r in b]


def _hashes(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


@pytest.mark.slow
def test_committed_data_is_reproducible(tmp_path, monkeypatch):
    """Rebuilding from config.toml must reproduce every committed data file byte-for-byte, except the dataset's
    license, which is not built. The scans and faxes are drawn from the digital PDFs with the system's fonts
    (tests/pictures.py), so they are compared on Windows, where they were made; elsewhere only their names are."""
    cfg = load_config(ROOT / "config.toml")
    monkeypatch.chdir(tmp_path)               # output_dir is relative, like in the committed build
    build_dataset(cfg, verbose=False)
    built, committed = _hashes(tmp_path / cfg["dataset"]["output_dir"]), _hashes(DATA)
    del committed["LICENSE"]                  # the dataset's license (CC BY 4.0), written by hand
    if not MEASURED_SYSTEM:
        assert built.keys() == committed.keys()
        scans = {(ROOT / row["pdf_path"]).relative_to(DATA).as_posix()
                 for row in MANIFEST if row["source"] != "digital"}
        assert len(scans) == 100
        built, committed = ({path: digest for path, digest in hashes.items() if path not in scans}
                            for hashes in (built, committed))
    assert built == committed


@pytest.mark.slow
def test_digital_claims_are_byte_identical_without_the_scanned_section(tmp_path, monkeypatch):
    """A build without [scanned] writes exactly the committed digital PDFs and answer keys."""
    cfg = load_config(ROOT / "config.toml")
    del cfg["scanned"]
    monkeypatch.chdir(tmp_path)
    build_dataset(cfg, verbose=False)
    built = _hashes(tmp_path / cfg["dataset"]["output_dir"])
    digital = {r["claim_id"] for r in DIGITAL_ROWS}
    committed = {path: h for path, h in _hashes(DATA).items()
                 if path.startswith(("pdfs/", "ground_truth/")) and path.split("/")[1].split(".")[0] in digital}
    assert len(committed) == 2 * len(digital)
    assert {path: built.get(path) for path in committed} == committed
    assert not any(path.split("/")[1].split(".")[0] not in digital for path in built
                   if path.startswith(("pdfs/", "ground_truth/")))      # and no scanned claim at all


# ---------------------------------------------------------------------------
# PDF <-> answer key agreement (two-way, on the typed Courier text)
# ---------------------------------------------------------------------------
def typed_pdf(fields, meta, tmp_path):
    """The PDF whose typed text to check: the claim's own, or for a scanned claim the
    clean render it was captured from (the stored file has no text layer)."""
    if "capture" not in meta:
        return DATA / "pdfs" / f"{fields['claim_id']}.pdf"
    path = tmp_path / f"{fields['claim_id']}_clean.pdf"
    (render_cms1500 if fields["form_type"] == "CMS-1500" else render_ub04)(fields, path)
    return path


def courier_runs(pdf_path):
    """Typed (black Courier) text of each page, one string per drawString call."""
    pages = []
    for page in PdfReader(pdf_path).pages:
        runs = []

        def visit(text, cm, tm, font, size):
            if font and "Courier" in str(font.get("/BaseFont", "")) and text.strip():
                runs.append(text.strip())
        page.extract_text(visitor_text=visit)
        pages.append(runs)
    return pages


MONEY_KEYS = {"charges", "total_charge", "amount_paid", "total_charges", "non_covered_charges", "amount",
              "prior_payments", "estimated_amount_due", "total_non_covered_charges"}
# shown as check boxes (or not printed), not as typed text
CHECKBOX_KEYS = {"claim_id", "form_type", "form_version", "page_count", "line_number", "insurance_type",
                 "relationship_to_insured", "type", "sex"}
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def printed_forms(key, value):
    """The ways a normalized answer-key value can appear as typed text."""
    if key in MONEY_KEYS:
        dollars, cents = split_money(value)
        return [dollars], [dollars, cents]
    if isinstance(value, (int, float)):
        forms = [f"{value:g}", f"{value:.2f}"]
        return forms, forms
    if DATE_RE.match(value):
        x = d(value)
        m, dd, yy, yyyy = f"{x.month:02d}", f"{x.day:02d}", f"{x.year % 100:02d}", str(x.year)
        forms = [f"{m} {dd} {yy}", f"{m}{dd}{yy}", f"{m} {dd} {yyyy}", f"{m}{dd}{yyyy}", f"{m}/{dd}/{yy}"]
        return forms, forms
    forms = [value, value.replace(".", "")]
    if re.fullmatch(r"\(\d{3}\) 555-\d{4}", value):
        area, num = phone_parts(value)
        forms.append(f"({area}) {num}")
    return forms, forms


def leaves(obj, key=None):
    if isinstance(obj, dict):
        if {"last", "first"} <= obj.keys() and "middle_initial" in obj:      # a person name
            yield "name", name_lfm(obj)
        for k, v in obj.items():
            yield from leaves(v, k)
    elif isinstance(obj, list):
        if obj and all(isinstance(x, str) and len(x) == 1 for x in obj):     # 24E pointers "ABD"
            yield key, "".join(obj)
        for v in obj:
            yield from leaves(v, key)
    elif obj is not None and not isinstance(obj, bool):
        yield key, obj


def tokens(text):
    return [t for t in re.split(r"[\s,]+", text) if t]


@pytest.mark.parametrize("fields,meta", CLAIMS, ids=ids(CLAIMS))
def test_pdf_matches_answer_key(fields, meta, tmp_path):
    pages = courier_runs(typed_pdf(fields, meta, tmp_path))
    assert len(pages) == fields["page_count"]
    runs = [r for p in pages for r in p]
    allowed = {"X", "Y", "CONTINUED", "PAGE", "OF", "0001", "SIGNATURE", "ON", "FILE"}
    allowed |= {str(i) for i in range(1, len(pages) + 1)}
    for ln in fields["service_lines"]:          # UB-04 FL44 prints HCPCS + modifiers together
        if ln.get("hcpcs"):
            allowed.add(ln["hcpcs"] + "".join(ln["modifiers"]))
    # forward: every answer-key value is printed
    for key, value in leaves(fields):
        exact, toks = printed_forms(key, value)
        for t in toks:
            allowed.update(tokens(str(t)))
        if key in CHECKBOX_KEYS:
            continue
        if key in MONEY_KEYS:
            assert any(r == exact[0] for r in runs), (key, value)
        else:
            assert any(f in r for f in exact for r in runs), (key, value)
    # reverse: nothing is printed that is not in the answer key
    stray = [t for r in runs for t in tokens(r) if t not in allowed]
    assert not stray, stray


@pytest.mark.parametrize("fields,meta", CMS, ids=ids(CMS))
def test_cms_total_only_on_last_page(fields, meta, tmp_path):
    pages = courier_runs(typed_pdf(fields, meta, tmp_path))
    for p in pages[:-1]:
        assert "CONTINUED" in p
    assert "CONTINUED" not in pages[-1]
    assert split_money(fields["total_charge"])[0] in pages[-1]


# ---------------------------------------------------------------------------
# internal consistency (unless a problem was planted)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fields,meta", CLAIMS, ids=ids(CLAIMS))
def test_planted_issue_records_resolve(fields, meta):
    for issue in meta["planted_issues"]:
        assert {"type", "location", "field_path", "printed_value", "expected_value", "description"} <= issue.keys()
        assert resolve_path(fields, issue["field_path"]) == issue["printed_value"], issue
        assert issue["printed_value"] != issue["expected_value"]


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
        if fields["service_facility"] and fields["service_facility"]["npi"]:
            npis.append(fields["service_facility"]["npi"])
    else:
        npis.append(fields["attending_provider"]["npi"])
        if fields["operating_provider"]:
            npis.append(fields["operating_provider"]["npi"])
        npis += [p["npi"] for p in fields["other_providers"]]
    bad = [n for n in npis if not is_valid_npi(n)]
    if planted(meta, "invalid_npi_check_digit"):
        assert bad == [fields["billing_provider"]["npi"]]
    else:
        assert not bad


def test_same_provider_same_identifiers():
    """An organization (name + city) always has the same NPI, tax ID and address."""
    seen = defaultdict(set)
    for f, m in CLAIMS:
        bp = f["billing_provider"]
        if not planted(m, "invalid_npi_check_digit"):
            tax = f["federal_tax_id"]["number"] if f["form_type"] == "CMS-1500" else f["federal_tax_id"].replace("-", "")
            seen[(bp["name"], bp["address"]["city"])].add((bp["npi"], tax, bp["address"]["line1"]))
        sf = f.get("service_facility")
        if sf and sf["npi"]:
            seen[(sf["name"], sf["address"]["city"])].add((sf["npi"], None, sf["address"]["line1"]))
    for key, vals in seen.items():
        assert len({v[0] for v in vals}) == 1, key
        assert len({v[2] for v in vals}) == 1, key
        assert len({v[1] for v in vals if v[1]}) <= 1, key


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
                assert all(not dx[letters.index(p)][0] in "VWXY" for p in l["diagnosis_pointers"])
    else:
        dx = all_dx(fields) + [e["code"] for e in fields["external_cause_codes"]]
        procs = [l["hcpcs"] for l in fields["service_lines"] if l["hcpcs"]]
        assert all(l["revenue_code"] in C.REVENUE_CODES for l in fields["service_lines"])
        assert all(m in C.MODIFIERS for l in fields["service_lines"] for m in l["modifiers"])
        for p in [fields["principal_procedure"]] + fields["other_procedures"]:
            if p:
                assert p["code"] in C.ICD10_PCS
        assert fields["type_of_bill"][:3] + "1" in C.TYPE_OF_BILL
        assert all(c in C.CONDITION_CODES for c in fields["condition_codes"])
        assert all(o["code"] in C.OCCURRENCE_CODES for o in fields["occurrence_codes"])
        assert all(v["code"] in C.VALUE_CODES for v in fields["value_codes"])
    invalid = [c for c in dx if c not in C.ICD10_CM]
    if planted(meta, "invalid_diagnosis_code"):
        assert len(invalid) == 1
    else:
        assert not invalid, invalid
    assert all(p in C.CPT_HCPCS for p in procs)
    for kind, table in meta["code_descriptions"].items():      # descriptions = what is printed
        assert set(table) <= set(dx) | set(procs) | {fields.get("admitting_diagnosis")} | {
            p["code"] for p in [fields.get("principal_procedure")] + fields.get("other_procedures", []) if p} | {
            l.get("revenue_code") for l in fields["service_lines"]}, kind


@pytest.mark.parametrize("fields,meta", CLAIMS, ids=ids(CLAIMS))
def test_dates_and_ages(fields, meta):
    start = d(CFG["dataset"]["service_date_start"])
    latest = d(CFG["dataset"]["latest_claim_date"])
    dob = d(fields["patient"]["date_of_birth"])
    if fields["form_type"] == "CMS-1500":
        dos = [d(l["date_from"]) for l in fields["service_lines"]]
        signed = d(fields["physician_signature"]["date"])
        if not planted(meta, "signature_date_before_service"):
            assert signed >= max(dos)
            hd = fields["hospitalization_dates"]
            if hd:
                assert d(hd["from"]) <= min(dos) and d(hd["to"]) >= max(dos)
                assert signed >= d(hd["to"])
        assert signed <= latest
    else:
        sp = fields["statement_period"]
        frm, thr = d(sp["from"]), d(sp["through"])
        dos = [frm, thr]
        assert frm <= thr < d(fields["creation_date"]) <= latest
        if not planted(meta, "line_date_outside_statement_period"):
            for l in fields["service_lines"]:
                if l["service_date"]:
                    assert frm <= d(l["service_date"]) <= thr
        if planted(meta, "line_date_outside_statement_period"):
            bad = [d(l["service_date"]) for l in fields["service_lines"]
                   if l["service_date"] and not frm <= d(l["service_date"]) <= thr]
            assert len(bad) == 1 and bad[0] < d(fields["creation_date"]) and bad[0].weekday() != 6
    assert min(dos) >= start
    assert dob < min(dos)
    assert age_on(dob, min(dos)) == meta["patient_age"]
    cat = meta["payer_category"]
    if cat in ("medicare", "medicare_advantage") and meta["scenario"] != "op_dialysis_month":
        assert meta["patient_age"] >= 65
    if cat in ("commercial", "medicaid", "tricare"):
        assert meta["patient_age"] < 65


@pytest.mark.parametrize("fields,meta",
                         [c for c in CLAIMS if c[1]["setting"] == "inpatient"],
                         ids=ids([c for c in CLAIMS if c[1]["setting"] == "inpatient"]))
def test_inpatient_days(fields, meta):
    los = meta["length_of_stay"]
    sp = fields["statement_period"]
    assert (d(sp["through"]) - d(sp["from"])).days == los
    room_days = sum(l["units"] for l in fields["service_lines"] if l["revenue_code"] in ("0120", "0122", "0200"))
    if not planted(meta, "room_units_los_mismatch"):
        assert room_days == los
    covered = next(v["amount"] for v in fields["value_codes"] if v["code"] == "80")
    if not planted(meta, "covered_days_mismatch"):
        assert covered == los
    if not planted(meta, "missing_drg"):
        assert fields["pps_code"] in SCENARIOS[meta["scenario"]]["drg"]
    assert fields["admission"]["date"] == sp["from"]
    if fields["principal_procedure"]:
        assert fields["operating_provider"] is not None


def test_planted_issue_rate():
    rate = CFG["difficulty"]["planted_issue_rate"]
    n_issue_docs = sum(1 for _, m in CLAIMS if m["planted_issues"])
    expected = round(rate * CFG["dataset"]["n_cms1500"]) + round(rate * CFG["dataset"]["n_ub04"])
    expected += sum(round(rate * sum(n)) for n in scanned_counts(CFG).values())
    assert n_issue_docs == expected


# ---------------------------------------------------------------------------
# scanned and faxed claims
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fields,meta", SCANNED, ids=ids(SCANNED))
def test_scanned_pdf_is_image_only(fields, meta):
    row = next(r for r in MANIFEST if r["claim_id"] == fields["claim_id"])
    capture = meta["capture"]
    assert (row["source"], row["degradation"]) == (capture["source"], capture["severity"])
    assert capture["dpi"] == list(PROFILES[(capture["source"], capture["severity"])]["dpi"])
    reader = PdfReader(DATA / "pdfs" / f"{fields['claim_id']}.pdf")
    assert len(reader.pages) == fields["page_count"]
    for page in reader.pages:
        assert not page.extract_text().strip()                           # no text layer
        assert [round(float(v)) for v in page.mediabox[2:]] == [612, 792]  # US Letter
        images = list(page["/Resources"]["/XObject"].values())
        assert len(images) == 1
        image = images[0].get_object()
        assert image["/Filter"] == ("/DCTDecode" if capture["source"] == "scan" else ["/CCITTFaxDecode"])
        assert image["/Width"] == round(8.5 * capture["dpi"][0])
        assert image["/Height"] == round(11 * capture["dpi"][1])


@pytest.mark.parametrize("claim_id", ["claim_0006", "claim_0002"])     # a CMS-1500 and a UB-04
def test_skew_and_shift_never_push_a_mark_off_the_page_or_under_the_fax_header(claim_id):
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(DATA / "pdfs" / f"{claim_id}.pdf")
    page = pdf[0].render(scale=WORK_DPI / 72, grayscale=True).to_pil().convert("L")
    pdf.close()
    marks = page.point(lambda v: 255 if v < 200 else 0)
    margin = MARGIN_IN * WORK_DPI - 2                                    # 2 px for rounding
    for top_in in (MARGIN_IN, HEADER_IN + 0.04):                         # scan, fax
        for i in range(6):
            angle, shift = placement(page, 2.0, 0.15, _rng(f"test:{i}"), top_in)   # the heaviest settings
            left, top, right, bottom = marks.rotate(angle, translate=shift).getbbox()
            assert left >= margin and right <= page.width - margin and bottom <= page.height - margin
            assert top >= top_in * WORK_DPI - 2


def test_capture_is_reproducible_and_seeded():
    clean = (DATA / "pdfs" / "claim_0001.pdf").read_bytes()
    for source in ("scan", "fax"):
        a, _ = degrade_pdf(clean, source, "moderate", "key", sent="01/02/2026 09:00", sender="X", phone="1")
        b, _ = degrade_pdf(clean, source, "moderate", "key", sent="01/02/2026 09:00", sender="X", phone="1")
        c, _ = degrade_pdf(clean, source, "moderate", "other", sent="01/02/2026 09:00", sender="X", phone="1")
        assert a == b and a != c
        assert b"CreationDate" not in a and b"ModDate" not in a                  # no timestamps


# ---------------------------------------------------------------------------
# real-world coding rules
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fields,meta", CLAIMS, ids=ids(CLAIMS))
def test_diagnoses_follow_icd10cm_conventions(fields, meta):
    """Re-applying the coding rules changes nothing (no E11.9 + CKD, I10 + heart failure, ...)."""
    if planted(meta, "invalid_diagnosis_code"):
        return
    dx = all_dx(fields)
    assert apply_coding_rules(dx, age=meta["patient_age"])[0] == dx
    assert len(dx) == len(set(dx))
    if "R65.20" in dx:
        assert "A41.9" in dx and {"J96.01", "N17.9", "G93.41"} & set(dx)
    if fields["form_type"] == "UB-04" and meta["setting"] == "inpatient":
        poa = [fields["principal_diagnosis"]] + fields["other_diagnoses"] + fields["external_cause_codes"]
        for x in poa:
            exempt = "poa_exempt" in C.ICD10_CM.get(x["code"], ("", set()))[1]
            assert (x["poa"] is None) == exempt, x


def test_ndc_and_vaccine_rules():
    for f, m in CMS:
        cat = m["payer_category"]
        for l in f["service_lines"]:
            if l["supplemental_info"]:
                assert re.fullmatch(r"N4\d{11} (ML|UN)\d+(\.\d+)?", l["supplemental_info"]), l
                assert cat in ("medicaid", "commercial")
            if cat == "medicaid" and (l["procedure_code"] in C.NDC_FOR_HCPCS or l["procedure_code"] == "90656"):
                assert l["supplemental_info"], (f["claim_id"], l)
            vfc = cat == "medicaid" and m["patient_age"] < 19 and l["procedure_code"] in C.VACCINE_PRODUCTS
            assert ("SL" in l["modifiers"]) == vfc
            if vfc:
                assert l["charges"] == 0
            assert (l["epsdt"] == "Y") == (cat == "medicaid" and l["procedure_code"] in ("99392", "99393", "99394"))
    for f, m in UB:
        for l in f["service_lines"]:
            if l["supplemental_info"]:
                assert m["payer_category"] == "medicaid"
                assert re.fullmatch(r"N4\d{11} (ML|UN)\d+(\.\d+)?", l["supplemental_info"])


@pytest.mark.parametrize("fields,meta", CMS, ids=ids(CMS))
def test_cms1500_payer_conventions(fields, meta):
    cat = meta["payer_category"]
    ins, oi = fields["insured"], fields["other_insured"]
    if cat == "medicare":       # CMS Pub. 100-04 ch. 26: items left blank for Medicare
        assert fields["patient"]["relationship_to_insured"] is None
        assert ins["name"] is None and ins["address"] is None and ins["policy_group_or_feca_number"] == "NONE"
        assert fields["has_other_health_plan"] is None and fields["resubmission"] is None
        assert all(l["emergency"] is None for l in fields["service_lines"])
        if fields["date_of_current_illness"]:
            assert fields["date_of_current_illness"]["qualifier"] is None
    sec = meta["secondary_payer_category"]
    if sec == "medigap":
        assert oi["insured_name"] == "SAME" and oi["policy_or_group_number"].startswith("MEDIGAP ")
        assert re.fullmatch(r"5[5-9]\d{3}", oi["insurance_plan_name"])
    if cat == "medicare" and sec == "medicaid":
        assert oi is None and fields["claim_codes"].startswith("MCD")
    if not fields["accept_assignment"]:
        assert cat in ("commercial", "medicare") and sec is None
    has_lab = any(C.is_lab_test(l["procedure_code"]) for l in fields["service_lines"])
    if fields["clia_number"]:
        assert has_lab and re.fullmatch(r"\d{2}D\d{7}", fields["clia_number"])
        assert fields["clia_number"][:2] == CMS_STATE_CODES[fields["billing_provider"]["address"]["state"]]
        assert fields["prior_authorization_number"] is None
    if has_lab and cat in ("medicare", "medicare_advantage"):
        assert fields["clia_number"]
    if fields["federal_tax_id"]["type"] == "EIN":
        assert re.fullmatch(r"\d{9}", fields["federal_tax_id"]["number"])
    sf = fields["service_facility"]
    if sf and sf["npi"]:
        assert sf["npi"] != fields["billing_provider"]["npi"]
    if cat in ("medicare", "medicare_advantage"):
        assert sf is not None
    if meta["scenario"] in ("preventive_adult", "well_child", "adult_vaccines"):
        assert fields["amount_paid"] is None               # no cost sharing on preventive care
    if meta["scenario"] == "independent_lab":
        assert any(C.is_lab_test(l["procedure_code"]) and l["procedure_code"] != "36415"
                   for l in fields["service_lines"])
    rp = meta["rendering_provider"]
    if rp and rp["name"].split()[-1] in CREDENTIAL_TAXONOMY:
        assert rp["taxonomy"] == CREDENTIAL_TAXONOMY[rp["name"].split()[-1]]
    oid = fields["billing_provider"]["other_id"]
    if oid and fields["billing_provider"]["name"].split()[-1] in CREDENTIAL_TAXONOMY:
        assert oid == "ZZ" + CREDENTIAL_TAXONOMY[fields["billing_provider"]["name"].split()[-1]]


@pytest.mark.parametrize("fields,meta", CLAIMS, ids=ids(CLAIMS))
def test_coverage_is_coherent(fields, meta):
    """Coordination of benefits: one spouse per patient, parents older than the child, ..."""
    pat = fields["patient"]["name"]
    if fields["form_type"] == "CMS-1500":
        rel = fields["patient"]["relationship_to_insured"]
        ins = fields["insured"]
        if rel == "self":
            assert ins["name"] == pat and ins["date_of_birth"] in (None, fields["patient"]["date_of_birth"])
            assert ins["phone"] == fields["patient"]["phone"]
        if rel in ("spouse", "child"):
            assert ins["name"] != pat
        if rel == "child" and ins["date_of_birth"]:
            assert age_on(d(ins["date_of_birth"]), d(fields["patient"]["date_of_birth"])) >= 18
        oi = fields["other_insured"]
        if rel == "spouse" and oi:     # the spouse's plan is primary only when it is the only plan
            pytest.fail("spouse primary with a second plan")
        if rel == "self" and oi and isinstance(oi["insured_name"], dict):
            assert oi["insured_name"] != pat
    else:
        rows = fields["insureds"]
        spouses = {json.dumps(r["name"], sort_keys=True) for r in rows if r["relationship_code"] == "01"}
        assert len(spouses) <= 1
        for r in rows:
            assert (r["relationship_code"] == "18") == (r["name"] == pat)
        if len(rows) == 2 and rows[0]["relationship_code"] == "01":
            pytest.fail("spouse primary with a second plan")


def test_spouses_and_names_look_like_a_population():
    sexes = []
    for f, m in CMS:
        if f["patient"]["relationship_to_insured"] == "spouse" and f["insured"]["sex"]:
            sexes.append(f["insured"]["sex"] != f["patient"]["sex"])
    assert sexes and sum(sexes) / len(sexes) >= 0.85
    lasts = Counter(f["patient"]["name"]["last"] for f, _ in CLAIMS)
    assert lasts.most_common(1)[0][1] <= 8


SCHEDULED_UB_EXEMPT = {"op_dialysis_month"}


@pytest.mark.parametrize("fields,meta", CLAIMS, ids=ids(CLAIMS))
def test_scheduled_care_on_business_days(fields, meta):
    sc = SCENARIOS[meta["scenario"]]
    if fields["form_type"] == "CMS-1500":
        if sc["key"] in UNSCHEDULED_PROF or (sc["key"] == "wrist_fracture" and
                                             fields["service_lines"][0]["place_of_service"] == "20"):
            return
        dates = {l["date_from"] for l in fields["service_lines"]}
    elif sc["kind"] == "inpatient":
        if fields["admission"]["type"] != "3":
            return
        dates = {fields["admission"]["date"]}
    elif sc["key"] == "op_dialysis_month":
        dates = {l["service_date"] for l in fields["service_lines"] if l["revenue_code"] == "0821"}
        assert all(d(x).weekday() != 6 for x in dates)
        assert len({d(x).month for x in dates}) == 1
        return
    elif sc.get("ed"):
        return
    else:
        dates = {l["service_date"] for l in fields["service_lines"] if l["service_date"]}
        if planted(meta, "line_date_outside_statement_period"):
            dates &= {fields["statement_period"]["from"]}
    assert all(is_business_day(d(x)) for x in dates), sorted(dates)


@pytest.mark.parametrize("fields,meta", UB, ids=ids(UB))
def test_ub04_billing_conventions(fields, meta):
    revs = [l["revenue_code"] for l in fields["service_lines"]]
    assert revs == sorted(revs)                          # ascending revenue codes (NUBC)
    tob = fields["type_of_bill"]
    if tob.endswith("7"):                                 # corrected claim: reason + original DCN
        assert {"D1", "D2", "D9"} & set(fields["condition_codes"]) and fields["document_control_number"]
    if meta["scenario"] == "op_dialysis_month":
        months = {d(l["service_date"]).strftime("%Y-%m") for l in fields["service_lines"]}
        assert len(months) == 1
        assert "71" in fields["condition_codes"]
        assert {"48", "A8", "A9", "D5"} <= {v["code"] for v in fields["value_codes"]}
        assert "51" in {o["code"] for o in fields["occurrence_codes"]}
        hd = [l for l in fields["service_lines"] if l["revenue_code"] == "0821"]
        assert all({"G4", "G5"} & set(l["modifiers"]) for l in hd)
        assert {"V5", "V6", "V7"} & set(hd[-1]["modifiers"])
        for l in fields["service_lines"]:
            if l["hcpcs"] == "Q4081":
                assert l["revenue_code"] == ("0635" if l["units"] >= 100 else "0634") and "JA" in l["modifiers"]
    if meta["scenario"] == "op_physical_therapy":
        assert len({d(l["service_date"]).strftime("%Y-%m") for l in fields["service_lines"]
                    if not planted(meta, "line_date_outside_statement_period")}) == 1
    occ = {o["code"] for o in fields["occurrence_codes"]}
    assert not ({"05", "11"} <= occ)
    # Original Medicare: single-dose drugs carry JZ or are followed by a JW (discarded) line
    lines = fields["service_lines"]
    for i, l in enumerate(lines):
        per = C.SINGLE_DOSE_UNITS.get(l["hcpcs"])
        if not per or "JW" in l["modifiers"] or planted(meta, "duplicate_service_line"):
            continue
        if meta["payer_category"] != "medicare":
            assert not {"JW", "JZ"} & set(l["modifiers"])
        elif "JZ" in l["modifiers"]:
            assert l["units"] % per == 0
        else:
            nxt = lines[i + 1]
            assert nxt["hcpcs"] == l["hcpcs"] and "JW" in nxt["modifiers"]
            assert nxt["service_date"] == l["service_date"] and (l["units"] + nxt["units"]) % per == 0
    if meta["setting"] == "inpatient":
        status, los = fields["patient_discharge_status"], meta["length_of_stay"]
        if status == "03":
            assert los >= 3                               # SNF 3-day qualifying stay
        if meta["scenario"] in ("ip_total_knee", "ip_total_hip"):
            assert status != "62"                         # unilateral joint: no IRF
        if meta["scenario"] == "ip_vaginal_delivery":
            assert los <= 2                               # O80 = uncomplicated delivery
        sev = [x for x in fields["other_diagnoses"] if x["code"] == "R65.20"]
        if sev:
            od = [x["poa"] for x in fields["other_diagnoses"] if x["code"] in ("J96.01", "N17.9", "G93.41")]
            assert sev[0]["poa"] == ("Y" if "Y" in od else od[0])
    if meta["payer_category"] == "medicare":
        assert fields["payers"][0]["name"] == ("MEDICARE PART A" if meta["setting"] == "inpatient" else "MEDICARE")


# ---------------------------------------------------------------------------
# unit tests of the building blocks
# ---------------------------------------------------------------------------
def test_coding_rules_examples():
    assert apply_coding_rules(["E11.9", "N18.30"])[0] == ["E11.22", "N18.30"]
    assert apply_coding_rules(["N18.6", "I10"])[0] == ["N18.6", "I12.0"]
    assert apply_coding_rules(["I50.23", "I10"])[0] == ["I11.0", "I50.23"]
    assert apply_coding_rules(["J44.1", "F17.210", "Z87.891"])[0] == ["J44.1", "F17.210"]
    assert apply_coding_rules(["N39.0", "R30.0"])[0] == ["N39.0"]
    assert apply_coding_rules(["A41.9", "R65.20", "I10"])[0] == ["A41.9", "I10"]
    assert apply_coding_rules(["A41.9", "N17.9"])[0] == ["A41.9", "R65.20", "N17.9"]
    assert apply_coding_rules(["Z00.00", "E78.5"])[0] == ["Z00.01", "E78.5"]
    assert apply_coding_rules(["Z00.01"])[0] == ["Z00.00"]
    assert apply_coding_rules(["Z00.00", "Z68.30"], age=30)[0] == ["Z00.01", "E66.9", "Z68.30"]
    assert apply_coding_rules(["Z00.00", "Z68.30"], age=18)[0] == ["Z00.00"]


def test_federal_holidays_2026():
    assert federal_holidays(2026) == {dt.date(2026, 1, 1), dt.date(2026, 1, 19), dt.date(2026, 2, 16),
                                      dt.date(2026, 5, 25), dt.date(2026, 6, 19), dt.date(2026, 7, 3),
                                      dt.date(2026, 9, 7), dt.date(2026, 10, 12), dt.date(2026, 11, 11),
                                      dt.date(2026, 11, 26), dt.date(2026, 12, 25)}


@pytest.mark.parametrize("service", [dt.date(2028, 2, 29), dt.date(2026, 3, 1), dt.date(2026, 12, 31)])
@pytest.mark.parametrize("age", [0, 1, 4, 65, 94])
def test_pick_dob(service, age):
    import random
    rng = random.Random(1)
    for _ in range(50):
        dob = pick_dob(rng, age, service)
        assert age_on(dob, service) == age and dob < service


def test_medicare_single_dose_drug_modifiers():
    """Original Medicare: JZ when a single-dose vial is fully used, otherwise a JW line for the waste."""
    from generator.builder import build_claim
    f, _, _ = build_claim(9001, "CMS-1500", "easy", "medicare", CFG, scenario_key="ortho_knee_injection")
    kenalog = [l for l in f["service_lines"] if l["procedure_code"] == "J3301"]
    assert kenalog and all("JZ" in l["modifiers"] for l in kenalog)
    f, _, _ = build_claim(9002, "UB-04", "moderate", "medicare", CFG, scenario_key="op_chemotherapy")
    lines = f["service_lines"]
    keytruda = [l for l in lines if l["hcpcs"] == "J9271"]
    assert keytruda and all("JZ" in l["modifiers"] for l in keytruda)          # 200 mg = 2 full vials
    for i, l in enumerate(lines):
        if l["hcpcs"] == "J9305" and "JW" not in l["modifiers"]:               # 500 mg vials
            if l["units"] % 50:
                assert "JW" in lines[i + 1]["modifiers"] and (l["units"] + lines[i + 1]["units"]) % 50 == 0
            else:
                assert "JZ" in l["modifiers"]


class _FirstChoice:
    """A stand-in for the random generator that always takes the first option."""

    def choice(self, seq):
        return seq[0]

    def randint(self, a, b):
        return a

    def random(self):
        return 0.0


def test_planting_never_takes_a_line_a_later_issue_needs():
    """Two issues on one claim: the duplicate (planted first) must leave the only RT/LT line
    to the laterality issue, even when its first draw lands on that line."""
    from generator.issues import plant_issues
    fields, meta = next(copy.deepcopy(c) for c in CMS if len(c[0]["service_lines"]) in (2, 3, 4, 5)
                        and not c[1]["planted_issues"]
                        and [any(m in ("RT", "LT") for m in l["modifiers"]) for l in c[0]["service_lines"]].count(True) == 1)
    lines = fields["service_lines"]
    lines.sort(key=lambda l: not any(m in ("RT", "LT") for m in l["modifiers"]))    # the RT/LT line first
    for i, line in enumerate(lines, start=1):
        line["line_number"] = i
    records = plant_issues(_FirstChoice(), fields, meta, ["duplicate_service_line", "laterality_mismatch"])
    lines_used = [r["field_path"].split("]")[0] for r in records]
    assert [r["type"] for r in records] == ["duplicate_service_line", "laterality_mismatch"]
    assert len(set(lines_used)) == 2 and records[1]["field_path"] == "service_lines[0].modifiers"


def test_issues_that_cannot_each_have_a_line_are_refused():
    from generator.issues import can_plant, plant_issues, scenario_can_carry_all
    fields, meta = next(copy.deepcopy(c) for c in CMS if len(c[0]["service_lines"]) == 1
                        and not c[1]["planted_issues"]
                        and any(m in ("RT", "LT") for m in c[0]["service_lines"][0]["modifiers"]))
    assert can_plant(fields, meta, ["laterality_mismatch"])
    assert not can_plant(fields, meta, ["laterality_mismatch", "diagnosis_pointer_out_of_range"])
    with pytest.raises(ValueError):
        plant_issues(_FirstChoice(), fields, meta, ["laterality_mismatch", "diagnosis_pointer_out_of_range"])
    # planning: the one-line UB-04 knee MRI cannot take laterality with another line-level issue
    mri = SCENARIOS["op_mri_knee"]
    assert scenario_can_carry_all(mri, ["laterality_mismatch", "missing_insured_id"])
    assert not scenario_can_carry_all(mri, ["laterality_mismatch", "line_date_outside_statement_period"])
    assert not scenario_can_carry_all(mri, ["laterality_mismatch", "duplicate_service_line"])


@pytest.mark.parametrize("seed,rate", [(1, 0.4), (2, 0.6), (3, 0.6), (5, 0.6), (8, 0.6)])
def test_other_seeds_build_every_claim(seed, rate):
    """Other seeds and a high planted-issue rate (in memory, nothing written): every claim builds,
    and two issues on one claim never share a service line. Seed 1 at 0.4 once crashed on a
    duplicate line planted on the only RT/LT line."""
    from generator.dataset import build_document
    cfg = copy.deepcopy(CFG)
    cfg["dataset"]["seed"] = seed
    cfg["dataset"]["n_cms1500"], cfg["dataset"]["n_ub04"] = 300, 200
    cfg["difficulty"]["planted_issue_rate"] = rate
    pairs = 0
    for doc in plan_documents(cfg):
        fields, meta = build_document(doc, cfg)
        paths = [i["field_path"].split("]")[0] for i in meta["planted_issues"]
                 if i["field_path"].startswith("service_lines[")]
        assert len(paths) == len(set(paths)), (seed, doc["index"], meta["planted_issues"])
        pairs += len(meta["planted_issues"]) == 2
    assert pairs > 10
