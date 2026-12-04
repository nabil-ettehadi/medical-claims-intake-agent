"""Plant realistic billing problems into a claim.

Each planted issue changes what is PRINTED on the form (so `fields` - the
answer key - contains the wrong value exactly as printed), and is recorded in
metadata["planted_issues"] with the location, the printed value and what the
correct value should have been. This lets you evaluate an agent on two tasks:
  1. extraction  - does it read the (possibly wrong) printed value correctly?
  2. validation  - does it flag the problem?
"""

import copy
import datetime as dt

from .identity import luhn_npi_check_digit
from .reference.codes import ICD10_CM, INVALID_ICD10_EXAMPLES

KNOWN_INVALID = {"M54.50": "M54.5", "R05.9": "R05", "E11.65": "E11.6", "I50.23": "I50.2",
                 "M17.11": "M17.1", "M17.12": "M17.1", "J44.1": "J44", "J44.9": "J44",
                 "S52.501A": "S52.501", "S52.502A": "S52.502", "N18.30": "N18.3"}


def _invalid_version(code):
    """Return a realistic invalid variant of a valid ICD-10-CM code (or None)."""
    if code in KNOWN_INVALID:
        return KNOWN_INVALID[code]
    if "." in code:
        head, tail = code.split(".")
        if len(tail) >= 2:
            cand = f"{head}.{tail[:-1]}"
            if cand not in ICD10_CM:
                return cand
    return None


def _bad_npi(npi):
    good = npi[9]
    bad = str((int(good) + 3) % 10)
    return npi[:9] + bad


def _money(x):
    return round(float(x) + 1e-9, 2)


def _perturb_total(rng, total, lines_key_vals):
    choice = rng.random()
    if choice < 0.4 and lines_key_vals:
        # a line charge was dropped from the total
        return _money(total - rng.choice(lines_key_vals))
    if choice < 0.7:
        # digit transposition, e.g. 1,245.00 -> 1,425.00
        s = f"{total:.2f}"
        digits = [i for i, ch in enumerate(s) if ch.isdigit()]
        for _ in range(10):
            i = rng.randrange(len(digits) - 1)
            a, b = digits[i], digits[i + 1]
            if s[a] != s[b] and s[b - 1] != ".":
                t = list(s)
                t[a], t[b] = t[b], t[a]
                return _money(float("".join(t)))
    return _money(total + rng.choice([10, 25, 50, 100, 150]))


# ---------------------------------------------------------------------------
# CMS-1500
# ---------------------------------------------------------------------------
def _cms_candidates(f, meta):
    c = ["total_charge_mismatch", "invalid_npi_check_digit", "missing_insured_id",
         "signature_date_before_service", "duplicate_service_line"]
    if any(_invalid_version(x) for x in f["diagnosis_codes"]):
        c.append("invalid_diagnosis_code")
    c.append("diagnosis_pointer_out_of_range")
    if any(m in ("RT", "LT") for l in f["service_lines"] for m in l["modifiers"]):
        c.append("laterality_mismatch")
    if meta["scenario"] in ("preventive_adult", "well_child"):
        c.append("preventive_code_age_mismatch")
    return c


def _plant_cms(rng, f, meta, kind):
    lines = f["service_lines"]
    if kind == "total_charge_mismatch":
        correct = f["total_charge"]
        f["total_charge"] = _perturb_total(rng, correct, [l["charges"] for l in lines])
        if f["total_charge"] == correct:
            f["total_charge"] = _money(correct + 50)
        return {"location": "Box 28", "field_path": "total_charge", "printed_value": f["total_charge"],
                "expected_value": correct,
                "description": "Total charge does not equal the sum of the line charges in 24F."}
    if kind == "invalid_npi_check_digit":
        correct = f["billing_provider"]["npi"]
        f["billing_provider"]["npi"] = _bad_npi(correct)
        return {"location": "Box 33a", "field_path": "billing_provider.npi",
                "printed_value": f["billing_provider"]["npi"], "expected_value": correct,
                "description": "Billing provider NPI fails the NPI Luhn check-digit validation."}
    if kind == "missing_insured_id":
        correct = f["insured"]["id"]
        f["insured"]["id"] = None
        return {"location": "Box 1a", "field_path": "insured.id", "printed_value": None,
                "expected_value": correct,
                "description": "Insured's ID number (required) is missing."}
    if kind == "signature_date_before_service":
        last = max(dt.date.fromisoformat(l["date_to"]) for l in lines)
        correct = f["physician_signature"]["date"]
        f["physician_signature"]["date"] = (last - dt.timedelta(days=rng.randint(2, 20))).isoformat()
        return {"location": "Box 31", "field_path": "physician_signature.date",
                "printed_value": f["physician_signature"]["date"], "expected_value": correct,
                "description": "Claim is signed/dated before the last date of service (services billed before they were rendered)."}
    if kind == "duplicate_service_line":
        if len(lines) >= 6 and f["page_count"] == 1:
            return None  # would spill onto a second page; pick another issue
        src = rng.choice(lines)
        dup = copy.deepcopy(src)
        lines.append(dup)
        for i, l in enumerate(lines, start=1):
            l["line_number"] = i
        f["total_charge"] = _money(sum(l["charges"] for l in lines))
        f["page_count"] = (len(lines) + 5) // 6
        return {"location": f"Box 24 line {dup['line_number']}", "field_path": f"service_lines[{dup['line_number'] - 1}]",
                "printed_value": dup["procedure_code"], "expected_value": None,
                "description": f"Service line {dup['line_number']} duplicates line {src['line_number']} "
                               f"(same code, date and units) - likely duplicate billing."}
    if kind == "invalid_diagnosis_code":
        idx = [i for i, x in enumerate(f["diagnosis_codes"]) if _invalid_version(x)]
        i = rng.choice(idx)
        correct = f["diagnosis_codes"][i]
        f["diagnosis_codes"][i] = _invalid_version(correct)
        letter = "ABCDEFGHIJKL"[i]
        why = INVALID_ICD10_EXAMPLES.get(f["diagnosis_codes"][i], "Non-billable / truncated code (not coded to the highest specificity)")
        return {"location": f"Box 21{letter}", "field_path": f"diagnosis_codes[{i}]",
                "printed_value": f["diagnosis_codes"][i], "expected_value": correct,
                "description": f"Invalid ICD-10-CM code: {why}."}
    if kind == "diagnosis_pointer_out_of_range":
        n = len(f["diagnosis_codes"])
        if n >= 12:
            return None
        line = rng.choice(lines)
        correct = list(line["diagnosis_pointers"])
        bad = "ABCDEFGHIJKL"[n + rng.randint(0, min(2, 11 - n))]
        line["diagnosis_pointers"] = correct[:-1] + [bad] if len(correct) > 1 else [bad]
        return {"location": f"Box 24E line {line['line_number']}",
                "field_path": f"service_lines[{line['line_number'] - 1}].diagnosis_pointers",
                "printed_value": line["diagnosis_pointers"], "expected_value": correct,
                "description": f"Diagnosis pointer '{bad}' refers to a diagnosis that is not listed in box 21."}
    if kind == "laterality_mismatch":
        cands = [l for l in lines if any(m in ("RT", "LT") for m in l["modifiers"])]
        line = rng.choice(cands)
        correct = list(line["modifiers"])
        line["modifiers"] = ["LT" if m == "RT" else "RT" if m == "LT" else m for m in line["modifiers"]]
        return {"location": f"Box 24D line {line['line_number']}",
                "field_path": f"service_lines[{line['line_number'] - 1}].modifiers",
                "printed_value": line["modifiers"], "expected_value": correct,
                "description": "Laterality modifier contradicts the laterality of the linked diagnosis code."}
    if kind == "preventive_code_age_mismatch":
        wrong = {"99392": "99394", "99393": "99395", "99394": "99396", "99395": "99396", "99396": "99395"}
        cands = [l for l in lines if l["procedure_code"] in wrong]
        if not cands:
            return None
        line = cands[0]
        correct = line["procedure_code"]
        line["procedure_code"] = wrong[correct]
        return {"location": f"Box 24D line {line['line_number']}",
                "field_path": f"service_lines[{line['line_number'] - 1}].procedure_code",
                "printed_value": line["procedure_code"], "expected_value": correct,
                "description": "Preventive visit code is for a different age band than the patient's age."}
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# UB-04
# ---------------------------------------------------------------------------
def _ub_candidates(f, meta):
    inpatient = meta["setting"] == "inpatient"
    c = ["total_charge_mismatch", "invalid_npi_check_digit", "missing_insured_id"]
    dx = [f["principal_diagnosis"]["code"]] + [d["code"] for d in f["other_diagnoses"]]
    if any(_invalid_version(x) for x in dx):
        c.append("invalid_diagnosis_code")
    if inpatient:
        c += ["room_units_los_mismatch", "covered_days_mismatch", "missing_drg"]
    else:
        c += ["line_date_outside_statement_period", "duplicate_service_line"]
        if any(m in ("RT", "LT") for l in f["service_lines"] for m in l["modifiers"]):
            c.append("laterality_mismatch")
    return c


def _plant_ub(rng, f, meta, kind):
    lines = f["service_lines"]
    if kind == "total_charge_mismatch":
        correct = f["total_charges"]
        f["total_charges"] = _perturb_total(rng, correct, [l["total_charges"] for l in lines])
        if f["total_charges"] == correct:
            f["total_charges"] = _money(correct + 100)
        return {"location": "FL47 line 23 (totals)", "field_path": "total_charges",
                "printed_value": f["total_charges"], "expected_value": correct,
                "description": "Total charges do not equal the sum of the line charges in FL47."}
    if kind == "invalid_npi_check_digit":
        correct = f["billing_provider"]["npi"]
        f["billing_provider"]["npi"] = _bad_npi(correct)
        return {"location": "FL56", "field_path": "billing_provider.npi",
                "printed_value": f["billing_provider"]["npi"], "expected_value": correct,
                "description": "Billing provider NPI fails the NPI Luhn check-digit validation."}
    if kind == "missing_insured_id":
        correct = f["insureds"][0]["unique_id"]
        f["insureds"][0]["unique_id"] = None
        return {"location": "FL60 line A", "field_path": "insureds[0].unique_id", "printed_value": None,
                "expected_value": correct, "description": "Primary insured's unique ID (required) is missing."}
    if kind == "invalid_diagnosis_code":
        entries = [("principal", f["principal_diagnosis"])] + [(i, d) for i, d in enumerate(f["other_diagnoses"])]
        entries = [(k, d) for k, d in entries if _invalid_version(d["code"])]
        k, d = rng.choice(entries)
        correct = d["code"]
        d["code"] = _invalid_version(correct)
        loc = "FL67" if k == "principal" else f"FL67{'ABCDEFGHIJKLMNOPQ'[k]}"
        path = "principal_diagnosis.code" if k == "principal" else f"other_diagnoses[{k}].code"
        why = INVALID_ICD10_EXAMPLES.get(d["code"], "Non-billable / truncated code (not coded to the highest specificity)")
        return {"location": loc, "field_path": path, "printed_value": d["code"], "expected_value": correct,
                "description": f"Invalid ICD-10-CM code: {why}."}
    if kind == "room_units_los_mismatch":
        room = lines[0]
        correct = room["units"]
        room["units"] = correct + rng.choice([1, 2]) if rng.random() < 0.6 or correct <= 1 else correct - 1
        room["total_charges"] = _money(room["rate"] * room["units"])
        f["total_charges"] = _money(sum(l["total_charges"] for l in lines))
        return {"location": "FL46 line 1", "field_path": "service_lines[0].units",
                "printed_value": room["units"], "expected_value": correct,
                "description": "Room & board units do not match the number of days between admission and discharge (minus ICU days)."}
    if kind == "covered_days_mismatch":
        vc = next(v for v in f["value_codes"] if v["code"] == "80")
        correct = vc["amount"]
        vc["amount"] = float(correct + rng.choice([1, 2, -1] if correct > 1 else [1, 2]))
        return {"location": "FL39 value code 80", "field_path": "value_codes[code=80].amount",
                "printed_value": vc["amount"], "expected_value": correct,
                "description": "Covered days (value code 80) disagree with the statement covers period."}
    if kind == "missing_drg":
        correct = f["pps_code"]
        f["pps_code"] = None
        return {"location": "FL71", "field_path": "pps_code", "printed_value": None, "expected_value": correct,
                "description": "Inpatient claim is missing the MS-DRG (PPS code)."}
    if kind == "line_date_outside_statement_period":
        dated = [l for l in lines if l["service_date"]]
        line = rng.choice(dated)
        correct = line["service_date"]
        through = dt.date.fromisoformat(f["statement_period"]["through"])
        line["service_date"] = (through + dt.timedelta(days=rng.randint(3, 40))).isoformat()
        return {"location": f"FL45 line {line['line_number']}",
                "field_path": f"service_lines[{line['line_number'] - 1}].service_date",
                "printed_value": line["service_date"], "expected_value": correct,
                "description": "Line service date falls outside the statement covers period (FL6)."}
    if kind == "duplicate_service_line":
        if len(lines) % 22 == 0:
            return None
        src = rng.choice([l for l in lines if l["hcpcs"]] or lines)
        dup = copy.deepcopy(src)
        lines.insert(lines.index(src) + 1, dup)
        for i, l in enumerate(lines, start=1):
            l["line_number"] = i
        f["total_charges"] = _money(sum(l["total_charges"] for l in lines))
        f["page_count"] = (len(lines) + 21) // 22
        return {"location": f"FL42-47 line {dup['line_number']}",
                "field_path": f"service_lines[{dup['line_number'] - 1}]",
                "printed_value": dup["hcpcs"] or dup["revenue_code"], "expected_value": None,
                "description": f"Service line {dup['line_number']} duplicates line {src['line_number']} - likely duplicate billing."}
    if kind == "laterality_mismatch":
        cands = [l for l in lines if any(m in ("RT", "LT") for m in l["modifiers"])]
        line = rng.choice(cands)
        correct = list(line["modifiers"])
        line["modifiers"] = ["LT" if m == "RT" else "RT" if m == "LT" else m for m in line["modifiers"]]
        return {"location": f"FL44 line {line['line_number']}",
                "field_path": f"service_lines[{line['line_number'] - 1}].modifiers",
                "printed_value": line["modifiers"], "expected_value": correct,
                "description": "Laterality modifier contradicts the laterality of the diagnosis code."}
    raise ValueError(kind)


ISSUE_TYPES = {
    "CMS-1500": ["total_charge_mismatch", "invalid_diagnosis_code", "invalid_npi_check_digit",
                 "missing_insured_id", "diagnosis_pointer_out_of_range", "signature_date_before_service",
                 "duplicate_service_line", "laterality_mismatch", "preventive_code_age_mismatch"],
    "UB-04": ["total_charge_mismatch", "invalid_diagnosis_code", "invalid_npi_check_digit",
              "missing_insured_id", "room_units_los_mismatch", "covered_days_mismatch", "missing_drg",
              "line_date_outside_statement_period", "duplicate_service_line", "laterality_mismatch"],
}


def plant_issues(rng, fields, meta, n_issues, preferred=None):
    """Mutate `fields` in place, return the list of planted issue records.

    `preferred` (optional) is tried first when it applies to this claim; the
    dataset planner rotates it so every issue type appears in the dataset.
    """
    is_cms = fields["form_type"] == "CMS-1500"
    cands = _cms_candidates(fields, meta) if is_cms else _ub_candidates(fields, meta)
    rng.shuffle(cands)
    if preferred in cands:
        cands.remove(preferred)
        cands.insert(0, preferred)
    selected, backups = cands[:n_issues], cands[n_issues:]
    # Some issues (duplicate line, room units) recompute the total; apply the
    # "wrong total" issue last so it is not silently undone.
    selected.sort(key=lambda k: k == "total_charge_mismatch")
    planted = []
    queue = list(selected)
    while queue:
        kind = queue.pop(0)
        rec = (_plant_cms if is_cms else _plant_ub)(rng, fields, meta, kind)
        if rec:
            planted.append({"type": kind, **rec})
        elif backups:
            nxt = backups.pop(0)
            if nxt == "total_charge_mismatch":
                queue.append(nxt)
            else:
                queue.insert(0, nxt)
    return planted
