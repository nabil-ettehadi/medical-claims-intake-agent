"""Plant realistic billing problems into a claim.

Each planted issue changes what is PRINTED on the form (so `fields` - the
answer key - contains the wrong value exactly as printed), and is recorded in
metadata["planted_issues"] with the location, the printed value and what the
correct value should have been. This lets you evaluate an agent on two tasks:
  1. extraction  - does it read the (possibly wrong) printed value correctly?
  2. validation  - does it flag the problem?

Every record's `field_path` resolves (see resolve_path) to its `printed_value`.
When two issues are planted on one claim they never touch the same service
line, the line-adding issue (duplicate) is applied first and the wrong-total
issue last, so no issue silently undoes or shifts another.
"""

import copy
import datetime as dt
import re

from .reference.codes import ICD10_CM, INVALID_ICD10_EXAMPLES

KNOWN_INVALID = {"M54.50": "M54.5", "R05.9": "R05", "E11.65": "E11.6", "I50.23": "I50.2",
                 "M17.11": "M17.1", "M17.12": "M17.1", "J44.1": "J44", "J44.0": "J44",
                 "S52.501A": "S52.501", "S52.502A": "S52.502", "N18.30": "N18.3", "E11.22": "E11.2"}

ISSUE_TYPES = {
    "CMS-1500": ["total_charge_mismatch", "invalid_diagnosis_code", "invalid_npi_check_digit",
                 "missing_insured_id", "diagnosis_pointer_out_of_range", "signature_date_before_service",
                 "duplicate_service_line", "laterality_mismatch", "preventive_code_age_mismatch"],
    "UB-04": ["total_charge_mismatch", "invalid_diagnosis_code", "invalid_npi_check_digit",
              "missing_insured_id", "room_units_los_mismatch", "covered_days_mismatch", "missing_drg",
              "line_date_outside_statement_period", "duplicate_service_line", "laterality_mismatch"],
}
# issue types that only make sense on one kind of UB-04 claim
UB_INPATIENT_ONLY = {"room_units_los_mismatch", "covered_days_mismatch", "missing_drg"}
UB_OUTPATIENT_ONLY = {"line_date_outside_statement_period", "duplicate_service_line", "laterality_mismatch"}
PREVENTIVE_WRONG_BAND = {"99392": "99394", "99393": "99395", "99394": "99396", "99395": "99396", "99396": "99395"}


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


def _perturb_total(rng, total, line_charges):
    """A plausible wrong total: a dropped line, a digit transposition or a small offset."""
    choice = rng.random()
    if choice < 0.4 and len(line_charges) >= 2:
        # one line charge was left out of the total
        wrong = _money(total - rng.choice([c for c in line_charges if c > 0] or [0]))
        if 0 < wrong != total:
            return wrong
    if choice < 0.7:
        # digit transposition, e.g. 1,245.00 -> 1,425.00 (never creating a leading zero)
        s = f"{total:.2f}"
        digits = [i for i, ch in enumerate(s) if ch.isdigit()]
        pairs = [(a, b) for a, b in zip(digits, digits[1:])
                 if b == a + 1 and s[a] != s[b] and not (a == 0 and s[b] == "0")]
        if pairs:
            a, b = rng.choice(pairs)
            t = list(s)
            t[a], t[b] = t[b], t[a]
            return _money(float("".join(t)))
    return _money(total + rng.choice([10, 25, 50, 100, 150]))


def resolve_path(fields, path):
    """Follow a field_path such as 'service_lines[3].modifiers' or 'value_codes[code=80].amount'."""
    cur = fields
    for part in path.split("."):
        m = re.fullmatch(r"(\w+)(?:\[(\d+|code=\w+)\])?", part)
        name, idx = m.group(1), m.group(2)
        cur = cur[name]
        if idx is not None:
            if idx.startswith("code="):
                cur = next(x for x in cur if x["code"] == idx[5:])
            else:
                cur = cur[int(idx)]
    return cur


# ---------------------------------------------------------------------------
# candidates: which issue types can be planted on this claim
# ---------------------------------------------------------------------------
def candidates(fields, meta):
    f = fields
    if f["form_type"] == "CMS-1500":
        c = ["total_charge_mismatch", "invalid_npi_check_digit", "missing_insured_id",
             "signature_date_before_service"]
        if len(f["service_lines"]) % 6 != 0:        # a 7th line would need a new page
            c.append("duplicate_service_line")
        if any(_invalid_version(x) for x in f["diagnosis_codes"]):
            c.append("invalid_diagnosis_code")
        if len(f["diagnosis_codes"]) < 12:
            c.append("diagnosis_pointer_out_of_range")
        if any(m in ("RT", "LT") for l in f["service_lines"] for m in l["modifiers"]):
            c.append("laterality_mismatch")
        if any(l["procedure_code"] in PREVENTIVE_WRONG_BAND for l in f["service_lines"]):
            c.append("preventive_code_age_mismatch")
        return c
    inpatient = meta["setting"] == "inpatient"
    c = ["total_charge_mismatch", "invalid_npi_check_digit", "missing_insured_id"]
    dx = [f["principal_diagnosis"]["code"]] + [d["code"] for d in f["other_diagnoses"]]
    if any(_invalid_version(x) for x in dx):
        c.append("invalid_diagnosis_code")
    if inpatient:
        c += ["room_units_los_mismatch", "covered_days_mismatch", "missing_drg"]
    else:
        c.append("line_date_outside_statement_period")
        if len(f["service_lines"]) % 22 != 0:
            c.append("duplicate_service_line")
        if any(m in ("RT", "LT") for l in f["service_lines"] for m in l["modifiers"]):
            c.append("laterality_mismatch")
    return c


def compatible(form, kinds):
    """Can all these issue types be planted on one claim?"""
    if form == "UB-04":
        return not (set(kinds) & UB_INPATIENT_ONLY and set(kinds) & UB_OUTPATIENT_ONLY)
    return not {"laterality_mismatch", "preventive_code_age_mismatch"} <= set(kinds)


def scenario_can_carry(sc, kind):
    """Cheap scenario-level pre-filter used when building a claim for a given issue type."""
    has_lr = any("{LR}" in ln["mods"] for ln in sc.get("lines", []))
    if sc["form"] == "CMS-1500":
        if kind == "laterality_mismatch":
            return has_lr
        if kind == "preventive_code_age_mismatch":
            return sc["key"] in ("preventive_adult", "well_child")
        return True
    if kind in UB_INPATIENT_ONLY:
        return sc["kind"] == "inpatient"
    if kind == "laterality_mismatch":
        return sc["kind"] == "outpatient" and has_lr
    if kind in UB_OUTPATIENT_ONLY:
        return sc["kind"] == "outpatient"
    return True


# ---------------------------------------------------------------------------
# CMS-1500
# ---------------------------------------------------------------------------
def _plant_cms(rng, f, kind, busy):
    lines = f["service_lines"]
    free = [l for l in lines if l["line_number"] not in busy]
    if kind == "total_charge_mismatch":
        correct = f["total_charge"]
        f["total_charge"] = _perturb_total(rng, correct, [l["charges"] for l in lines])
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
        src = rng.choice(free)
        dup = copy.deepcopy(src)
        lines.append(dup)
        dup["line_number"] = len(lines)
        busy.update({src["line_number"], dup["line_number"]})
        f["total_charge"] = _money(sum(l["charges"] for l in lines))
        f["page_count"] = (len(lines) + 5) // 6
        return {"location": f"Box 24 line {dup['line_number']}",
                "field_path": f"service_lines[{dup['line_number'] - 1}].procedure_code",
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
        line = rng.choice(free)
        busy.add(line["line_number"])
        correct = list(line["diagnosis_pointers"])
        bad = "ABCDEFGHIJKL"[n + rng.randint(0, min(2, 11 - n))]
        line["diagnosis_pointers"] = correct[:-1] + [bad] if len(correct) > 1 else [bad]
        return {"location": f"Box 24E line {line['line_number']}",
                "field_path": f"service_lines[{line['line_number'] - 1}].diagnosis_pointers",
                "printed_value": list(line["diagnosis_pointers"]), "expected_value": correct,
                "description": f"Diagnosis pointer '{bad}' refers to a diagnosis that is not listed in box 21."}
    if kind == "laterality_mismatch":
        line = rng.choice([l for l in free if any(m in ("RT", "LT") for m in l["modifiers"])])
        busy.add(line["line_number"])
        correct = list(line["modifiers"])
        line["modifiers"] = ["LT" if m == "RT" else "RT" if m == "LT" else m for m in line["modifiers"]]
        return {"location": f"Box 24D line {line['line_number']}",
                "field_path": f"service_lines[{line['line_number'] - 1}].modifiers",
                "printed_value": list(line["modifiers"]), "expected_value": correct,
                "description": "Laterality modifier contradicts the laterality of the linked diagnosis code."}
    if kind == "preventive_code_age_mismatch":
        line = next(l for l in free if l["procedure_code"] in PREVENTIVE_WRONG_BAND)
        busy.add(line["line_number"])
        correct = line["procedure_code"]
        line["procedure_code"] = PREVENTIVE_WRONG_BAND[correct]
        return {"location": f"Box 24D line {line['line_number']}",
                "field_path": f"service_lines[{line['line_number'] - 1}].procedure_code",
                "printed_value": line["procedure_code"], "expected_value": correct,
                "description": "Preventive visit code is for a different age band than the patient's age."}
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# UB-04
# ---------------------------------------------------------------------------
def _plant_ub(rng, f, kind, busy):
    lines = f["service_lines"]
    free = [l for l in lines if l["line_number"] not in busy]
    if kind == "total_charge_mismatch":
        correct = f["total_charges"]
        f["total_charges"] = _perturb_total(rng, correct, [l["total_charges"] for l in lines])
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
        room = next(l for l in lines if l["revenue_code"].startswith("01"))
        busy.add(room["line_number"])
        correct = room["units"]
        room["units"] = correct + rng.choice([1, 2]) if (rng.random() < 0.6 or correct <= 1) else correct - 1
        room["total_charges"] = _money(room["rate"] * room["units"])
        f["total_charges"] = _money(sum(l["total_charges"] for l in lines))
        i = room["line_number"]
        return {"location": f"FL46 line {i}", "field_path": f"service_lines[{i - 1}].units",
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
        line = rng.choice([l for l in free if l["service_date"]])
        busy.add(line["line_number"])
        correct = line["service_date"]
        start = dt.date.fromisoformat(f["statement_period"]["from"])
        through = dt.date.fromisoformat(f["statement_period"]["through"])
        latest = dt.date.fromisoformat(f["creation_date"]) - dt.timedelta(days=1)
        # a date that is plausible as a typo (never after the claim was created, never a Sunday)
        options = [through + dt.timedelta(days=k) for k in range(1, 30) if through + dt.timedelta(days=k) <= latest]
        options += [start - dt.timedelta(days=k) for k in range(1, 30)]
        options = [d for d in options if d.weekday() != 6]
        line["service_date"] = rng.choice(options).isoformat()
        return {"location": f"FL45 line {line['line_number']}",
                "field_path": f"service_lines[{line['line_number'] - 1}].service_date",
                "printed_value": line["service_date"], "expected_value": correct,
                "description": "Line service date falls outside the statement covers period (FL6)."}
    if kind == "duplicate_service_line":
        src = rng.choice([l for l in free if l["hcpcs"]] or free)
        dup = copy.deepcopy(src)
        lines.insert(lines.index(src) + 1, dup)
        for i, l in enumerate(lines, start=1):
            l["line_number"] = i
        busy.update({src["line_number"], dup["line_number"]})
        f["total_charges"] = _money(sum(l["total_charges"] for l in lines))
        f["page_count"] = (len(lines) + 21) // 22
        key = "hcpcs" if dup["hcpcs"] else "revenue_code"
        return {"location": f"FL42-47 line {dup['line_number']}",
                "field_path": f"service_lines[{dup['line_number'] - 1}].{key}",
                "printed_value": dup[key], "expected_value": None,
                "description": f"Service line {dup['line_number']} duplicates line {src['line_number']} - likely duplicate billing."}
    if kind == "laterality_mismatch":
        line = rng.choice([l for l in free if any(m in ("RT", "LT") for m in l["modifiers"])])
        busy.add(line["line_number"])
        correct = list(line["modifiers"])
        line["modifiers"] = ["LT" if m == "RT" else "RT" if m == "LT" else m for m in line["modifiers"]]
        return {"location": f"FL44 line {line['line_number']}",
                "field_path": f"service_lines[{line['line_number'] - 1}].modifiers",
                "printed_value": list(line["modifiers"]), "expected_value": correct,
                "description": "Laterality modifier contradicts the laterality of the diagnosis code."}
    raise ValueError(kind)


def plant_issues(rng, fields, meta, kinds):
    """Plant the given issue types (mutating `fields`) and return their records.

    The caller must make sure every kind is in candidates(fields, meta) and that the
    kinds are compatible(); the builder retries claims until that holds.
    """
    cands = candidates(fields, meta)
    missing = [k for k in kinds if k not in cands]
    if missing:
        raise ValueError(f"{fields['claim_id']}: cannot plant {missing}")
    order = sorted(kinds, key=lambda k: (k != "duplicate_service_line", k == "total_charge_mismatch"))
    plant = _plant_cms if fields["form_type"] == "CMS-1500" else _plant_ub
    busy = set()
    records = [{"type": k, **plant(rng, fields, k, busy)} for k in order]
    # a line insertion may have shifted service_lines indexes recorded before it - it never
    # does here because the duplicate is applied first, but verify every record anyway
    for r in records:
        assert resolve_path(fields, r["field_path"]) == r["printed_value"], r
    return records
