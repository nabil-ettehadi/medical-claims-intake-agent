"""The electronic version of a claim: an ASC X12 837 file.

A CMS-1500 claim becomes an 837P (version 005010X222A1) and a UB-04 claim an
837I (005010X223A2): one claim per file, written from the same claim data as
the PDF. docs/X12_837_MAPPING.md says where each box goes.

Nothing here draws a random number. Values that the paper form does not show
but an 837 needs (payer IDs, the +4 of a ZIP code, a submitter ID) are made up
from a hash of what they belong to, so the same payer or address always gets
the same value, and building these files never changes a PDF or an answer key.

The paper form and the 837 do not always carry the same values: Medicare
leaves box 4 blank while an 837 requires the subscriber's name, an 837 has no
element for a room rate, and so on. `x12_view` applies exactly those rules
(docs/X12_837_MAPPING.md, section 5) to a copy of the claim and records every
value it changes. The 837 is written from that view, and the view is also the
837's answer key, so the file and its answer key cannot disagree. A claim with a value the
837 has no place for, and no rule above covers, is refused with an error rather than written.

    write_837(fields, meta)   -> the 837 file, as text
    answer_key(fields, meta)  -> the 837's answer key: the fields the intake
                                 agent reads, as a correct reading of the 837
                                 gives them, plus metadata
"""

import copy
import hashlib
import re

from ..identity import SPECIALTIES
from ..reference.geography import MAC_BY_STATE
from ..reference.payers import COMMERCIAL, MEDICARE_ADVANTAGE, MEDIGAP
from ..reference.scenarios import SCENARIOS

VERSION = {"CMS-1500": "005010X222A1", "UB-04": "005010X223A2"}
FORMAT = {"CMS-1500": "837P", "UB-04": "837I"}

# Separators. The reader takes them from the ISA segment, so other files may use others.
ELEMENT, COMPONENT, REPETITION, TERMINATOR = "*", ":", "^", "~"
SUBMITTER_CONTACT = ("BILLING OFFICE", "EM", "EDI@EXAMPLE.COM")   # 1000A: an e-mail, not the phone

# Electronic payer IDs the payer catalog publishes, and the Medigap insurers' COBA IDs.
KNOWN_PAYER_IDS = {name: pid for name, _addr, pid, _fmt, _plans in COMMERCIAL + MEDICARE_ADVANTAGE if pid}
COBA_IDS = {name: coba for name, _plan, coba in MEDIGAP}

# Every credential a clinician can have, as printed after a name. A solo practice's
# name has its commas removed ("PT DPT"), a provider name in box 17 keeps them ("PT, DPT").
_CREDENTIALS = {c for creds, _tax, _tmpl in SPECIALTIES.values() for c in (creds or [])}
CREDENTIALS = sorted(_CREDENTIALS | {c.replace(",", "") for c in _CREDENTIALS}, key=len, reverse=True)

NDC = re.compile(r"N4(\d{11}) (UN|ML|GR|F2|ME)(\d+(?:\.\d+)?)")   # "N458160084952 ML0.5"
POINTER_LETTERS = "ABCDEFGHIJKL"

# The rules of docs/X12_837_MAPPING.md, section 5: why a value differs from the paper form.
RULES = {
    "medicare_subscriber": "Original Medicare: the 837 names the subscriber (the patient) where the "
                           "paper form leaves boxes 4 and 6 blank and prints NONE in box 11",
    "subscriber_demographics": "The 837 sends the subscriber's birth date and sex only when the patient "
                               "is the subscriber, and then they are the patient's",
    "no_credential": "An 837 name has no element for a credential",
    "facility_is_billing_location": "The 837 sends a service facility only when it is not the billing "
                                    "provider's location",
    "zip_plus_4": "The 837 requires a 9-digit ZIP code for the billing provider and the service facility",
    "payer_id": "The 837 names a payer ID for every payer",
    "no_room_rate": "The 837 has no element for a room rate (SV206 is not used in 5010)",
    "no_outpatient_admission": "The 837 sends an admission date and hour on inpatient claims only",
    "group_number_or_name": "The 837 sends a group or plan name (SBR04) only when there is no group or "
                            "policy number (SBR03): never both",
}

# The fields the intake agent reads (intake/schema.py, intake/schema_ub04.py), as a template:
# None keeps the value whole, a dict keeps the listed keys, [x] applies x to every item.
# claim_id and form_type are kept to identify the claim.
_ADDRESS = None
KEY_FIELDS = {
    "CMS-1500": {
        "claim_id": None, "form_type": None,
        "payer": {"name": None, "address": _ADDRESS},
        "insurance_type": None,
        "insured": {"id": None, "name": None, "date_of_birth": None, "sex": None,
                    "policy_group_or_feca_number": None, "insurance_plan_name": None},
        "patient": {"name": None, "date_of_birth": None, "sex": None, "address": _ADDRESS,
                    "relationship_to_insured": None, "account_number": None},
        "diagnosis_codes": None,
        "service_lines": [{"line_number": None, "date_from": None, "date_to": None, "place_of_service": None,
                           "procedure_code": None, "modifiers": None, "diagnosis_pointers": None,
                           "charges": None, "units": None, "rendering_provider_npi": None}],
        "referring_provider": None,
        "federal_tax_id": None,
        "service_facility": None,
        "billing_provider": {"name": None, "address": _ADDRESS, "phone": None, "npi": None},
        "total_charge": None,
        "amount_paid": None,
    },
    "UB-04": {
        "claim_id": None, "form_type": None,
        "billing_provider": {"name": None, "address": _ADDRESS, "phone": None, "npi": None},
        "patient_control_number": None, "medical_record_number": None, "type_of_bill": None,
        "federal_tax_id": None, "statement_period": None,
        "patient": {"name": None, "address": _ADDRESS, "date_of_birth": None, "sex": None},
        "admission": {"date": None, "hour": None, "type": None, "point_of_origin": None},
        "discharge_hour": None, "patient_discharge_status": None,
        "value_codes": None,
        "service_lines": [{"line_number": None, "revenue_code": None, "hcpcs": None, "modifiers": None,
                           "rate": None, "service_date": None, "units": None, "total_charges": None,
                           "non_covered_charges": None}],
        "total_charges": None, "total_non_covered_charges": None,
        "payers": [{"name": None, "health_plan_id": None, "prior_payments": None}],
        "insureds": [{"name": None, "relationship_code": None, "unique_id": None, "group_name": None,
                      "group_number": None}],
        "principal_diagnosis": None, "other_diagnoses": None, "admitting_diagnosis": None, "pps_code": None,
        "principal_procedure": None, "other_procedures": None,
        "attending_provider": None, "operating_provider": None, "other_providers": None,
    },
}


# =============================================================================
# 1. Small helpers: made-up values, formats, names
# =============================================================================

def made_up_digits(n, *parts):
    """n digits from a hash of `parts`: the same parts always give the same digits."""
    h = int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest(), 16)
    return str(h % 10 ** n).zfill(n)


def zip_plus_4(address):
    """'68102' -> '68102-1234': a made-up +4, the same for every claim at this street address."""
    if not re.fullmatch(r"\d{5}", address["zip"] or ""):
        raise ValueError(f"expected a 5-digit ZIP code, got {address['zip']!r}")
    plus4 = made_up_digits(4, "zip4", address["line1"], address["city"], address["state"], address["zip"])
    return f"{address['zip']}-{'0001' if plus4 == '0000' else plus4}"


def payer_id(name, jurisdiction=None):
    """The payer's electronic ID: the published one where the catalog has it, else made up.

    Original Medicare is paid by a contractor per region, so its made-up ID depends on
    the jurisdiction; every other payer gets one ID wherever the claim comes from.
    (An 837P names the Part B contractor and its region in the payer name already.)
    """
    if name in KNOWN_PAYER_IDS:
        return KNOWN_PAYER_IDS[name]
    if name in COBA_IDS:
        return COBA_IDS[name]
    return made_up_digits(5, "payer", name, jurisdiction or "")


def d8(iso):
    """'2026-07-22' -> '20260722'."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", iso or ""):
        raise ValueError(f"expected a YYYY-MM-DD date, got {iso!r}")
    return iso.replace("-", "")


def amount(x):
    """An X12 decimal: no trailing zeros (351.00 -> '351', 1234.50 -> '1234.5')."""
    if x is None or x < 0:
        raise ValueError(f"expected an amount, got {x!r}")
    return f"{x:.2f}".rstrip("0").rstrip(".")


def phone_digits(phone):
    """'(505) 555-0149' -> '5055550149'."""
    digits = re.sub(r"\D", "", phone or "")
    if len(digits) != 10:
        raise ValueError(f"expected a 10-digit phone number, got {phone!r}")
    return digits


def first_mi_last(name):
    """{'first': 'EMMA', 'middle_initial': 'K', 'last': 'LARSON'} -> 'EMMA K LARSON'."""
    return " ".join(p for p in (name["first"], name.get("middle_initial"), name["last"]) if p)


def split_clinician(text):
    """'EMMA K LARSON PA-C' -> {'last': 'LARSON', 'first': 'EMMA', 'middle_initial': 'K', 'suffix': None}.

    Clinician names are printed FIRST [MI] LAST [CREDENTIAL]. An 837 name has no
    element for the credential, so it is dropped.
    """
    for cred in CREDENTIALS:
        if text.endswith(" " + cred):
            text = text[: -len(cred) - 1]
            break
    first, *rest = text.split()
    mi = rest.pop(0) if len(rest) > 1 and len(rest[0]) == 1 else None
    name = {"last": " ".join(rest), "first": first, "middle_initial": mi, "suffix": None}
    if not rest or first_mi_last(name) != text:
        raise ValueError(f"cannot split the clinician name {text!r}")
    return name


def is_inpatient(type_of_bill):
    """Inpatient or outpatient, from the type of bill (only the bill types this dataset uses)."""
    kind = type_of_bill[1:3]
    if kind == "11":
        return True
    if kind in ("13", "14", "72"):
        return False
    raise ValueError(f"type of bill {type_of_bill}: is it inpatient or outpatient?")


def _bills_as_a_person(meta):
    """A solo practitioner bills under their own name and NPI (an individual, not an organization)."""
    return SCENARIOS[meta["scenario"]].get("billing") == "solo"


def _same_location(facility, billing):
    return facility["address"] == billing["address"]


# =============================================================================
# 2. The 837's view of the claim (also its answer key)
# =============================================================================

def _change(container, key, value, path, rule, log):
    """Set container[key] = value, and record it in `log` if it differs from the paper form."""
    if container[key] != value:
        log.append({"field": path, "paper": copy.deepcopy(container[key]), "x12": copy.deepcopy(value),
                    "rule": rule})
        container[key] = value


def _cms_view(x, meta, log):
    patient, insured = x["patient"], x["insured"]
    if meta["payer_category"] == "medicare":
        if patient["relationship_to_insured"] is not None:
            raise ValueError("an Original Medicare claim leaves box 6 blank")
        _change(insured, "name", copy.deepcopy(patient["name"]), "insured.name", "medicare_subscriber", log)
        _change(patient, "relationship_to_insured", "self", "patient.relationship_to_insured",
                "medicare_subscriber", log)
        if insured["policy_group_or_feca_number"] == "NONE":
            _change(insured, "policy_group_or_feca_number", None, "insured.policy_group_or_feca_number",
                    "medicare_subscriber", log)
    if insured["policy_group_or_feca_number"] and insured["insurance_plan_name"]:
        _change(insured, "insurance_plan_name", None, "insured.insurance_plan_name", "group_number_or_name", log)
    subscriber_is_patient = patient["relationship_to_insured"] == "self"
    for k in ("date_of_birth", "sex"):
        _change(insured, k, patient[k] if subscriber_is_patient else None, f"insured.{k}",
                "subscriber_demographics", log)

    referring = x["referring_provider"]
    if referring:
        _change(referring, "name", first_mi_last(split_clinician(referring["name"])),
                "referring_provider.name", "no_credential", log)

    facility, billing = x["service_facility"], x["billing_provider"]
    if facility and _same_location(facility, billing):
        if facility["npi"]:
            raise ValueError("box 32 has its own NPI at the billing provider's address")
        _change(x, "service_facility", None, "service_facility", "facility_is_billing_location", log)
    elif facility:
        _change(facility["address"], "zip", zip_plus_4(facility["address"]), "service_facility.address.zip",
                "zip_plus_4", log)
    _change(billing["address"], "zip", zip_plus_4(billing["address"]), "billing_provider.address.zip",
            "zip_plus_4", log)
    if _bills_as_a_person(meta):
        _change(billing, "name", first_mi_last(split_clinician(billing["name"])), "billing_provider.name",
                "no_credential", log)


def _ub_view(x, meta, log):
    billing = x["billing_provider"]
    jurisdiction = MAC_BY_STATE[billing["address"]["state"]][1]
    for i, row in enumerate(x["payers"]):
        if row["health_plan_id"] is None:
            # Original Medicare: an institutional claim, inpatient ("MEDICARE PART A") or outpatient
            # ("MEDICARE"), goes to the region's Part A contractor, so both names get one ID per region.
            medicare = row["name"] in ("MEDICARE", "MEDICARE PART A")
            pid = payer_id("MEDICARE PART A", jurisdiction) if medicare else payer_id(row["name"])
            _change(row, "health_plan_id", pid, f"payers[{i}].health_plan_id", "payer_id", log)
    for i, ins in enumerate(x["insureds"]):
        if ins["group_number"] and ins["group_name"]:
            _change(ins, "group_name", None, f"insureds[{i}].group_name", "group_number_or_name", log)
    for i, line in enumerate(x["service_lines"]):
        if line["rate"] is not None:
            _change(line, "rate", None, f"service_lines[{i}].rate", "no_room_rate", log)
    _change(billing["address"], "zip", zip_plus_4(billing["address"]), "billing_provider.address.zip",
            "zip_plus_4", log)
    if not is_inpatient(x["type_of_bill"]):
        for k in ("date", "hour"):
            _change(x["admission"], k, None, f"admission.{k}", "no_outpatient_admission", log)


def x12_view(fields, meta):
    """The claim as its 837 carries it, and the list of values that differ from the paper form.

    Only the fields the agent reads are adjusted; the other fields keep their paper
    values and are used only to write the parts of the 837 that nobody scores.
    """
    x, log = copy.deepcopy(fields), []
    (_cms_view if fields["form_type"] == "CMS-1500" else _ub_view)(x, meta, log)
    return x, log


def project(value, template):
    """Keep the parts of `value` that `template` lists (see KEY_FIELDS)."""
    if template is None or value is None:
        return copy.deepcopy(value)
    if isinstance(template, list):
        return [project(v, template[0]) for v in value]
    return {k: project(value[k], t) for k, t in template.items()}


def answer_key(fields, meta):
    """The 837's answer key: the agent's fields as a correct reading of the 837 gives them."""
    view, log = x12_view(fields, meta)
    form = fields["form_type"]
    issues = []
    for issue in meta["planted_issues"]:
        if issue["type"] == "signature_date_before_service":
            continue                       # an 837 has no signature date: the problem cannot exist
        issue = dict(issue)
        if issue["type"] == "missing_insured_id":
            issue["breaks_x12_rules"] = ("The subscriber's member ID (NM109) is required, and NM108 and "
                                         "NM109 come in pairs")
        issues.append(issue)
    return {
        "fields": project(view, KEY_FIELDS[form]),
        "metadata": {
            "format": FORMAT[form], "x12_version": VERSION[form],
            "differences_from_paper": log,
            "planted_issues": issues, "has_planted_issues": bool(issues),
            "generator_version": meta["generator_version"], "synthetic": True,
        },
    }


# =============================================================================
# 3. Segments
# =============================================================================

class _Composite(str):
    """An element made of components, already checked."""


def _clean(value):
    text = "" if value is None else str(value)
    if not text.isascii() or set(text) & {ELEMENT, COMPONENT, REPETITION, TERMINATOR, "\n", "\r"}:
        raise ValueError(f"{text!r} cannot go in an X12 element")
    return text


def composite(*parts):
    """A composite element: components joined by ':', without trailing empty components."""
    parts = [_clean(p) for p in parts]
    while parts and parts[-1] == "":
        parts.pop()
    return _Composite(COMPONENT.join(parts))


def seg(seg_id, *elements):
    """One segment, without its terminator. Trailing empty elements are left out."""
    elements = [e if isinstance(e, _Composite) else _clean(e) for e in elements]
    while elements and elements[-1] == "":
        elements.pop()
    return ELEMENT.join([seg_id, *elements])


def nm1(entity, name, id_qualifier=None, id_value=None):
    """NM1: an organization (a string) or a person (a name dict), with an optional ID.

    A missing ID keeps its qualifier, as a sender that left the ID blank would write it:
    NM1*IL*1*DOE*JANE***MI breaks the rule that NM108 and NM109 come in pairs.
    """
    if isinstance(name, str):
        parts = ["2", name, "", "", "", ""]
    else:
        parts = ["1", name["last"], name["first"], name.get("middle_initial"), "", name.get("suffix")]
    return seg("NM1", entity, *parts, id_qualifier, id_value)


def address(addr):
    """N3 and N4. A ZIP+4 ('68102-1234') is sent as 9 digits."""
    return [seg("N3", addr["line1"], addr["line2"]),
            seg("N4", addr["city"], addr["state"], addr["zip"].replace("-", ""))]


def demographics(person):
    return seg("DMG", "D8", d8(person["date_of_birth"]), person["sex"])


def hi(qualifier, codes, extra=None):
    """HI segments of one qualifier, 12 codes per segment: [HI*ABF:E1165*ABF:I10 ...]."""
    items = [composite(qualifier, *(extra(c) if extra else [c])) for c in codes]
    return [seg("HI", *items[i:i + 12]) for i in range(0, len(items), 12)]


def no_dot(code):
    return code.replace(".", "")


def ndc_segments(supplemental_info):
    """2410: the drug's NDC (LIN) and quantity (CTP), from 'N458160084952 ML0.5'."""
    m = NDC.fullmatch(supplemental_info)
    if not m:
        raise ValueError(f"cannot read the NDC in {supplemental_info!r}")
    ndc, unit, qty = m.groups()
    return [seg("LIN", "", "N4", ndc), seg("CTP", "", "", "", qty, composite(unit))]


# =============================================================================
# 4. The 837P (CMS-1500)
# =============================================================================

def _cms_other_payer(x, meta):
    """The secondary payer of a CMS-1500 claim, from boxes 9, 9a, 9d and 10d."""
    sec = meta["secondary_payer"]
    if sec is None:
        return None
    patient, other = x["patient"], x["other_insured"]
    category = meta["secondary_payer_category"]
    if category == "medigap":         # 9 "SAME", 9a "MEDIGAP" + policy number, 9d the COBA ID
        if other["insured_name"] != "SAME" or not other["policy_or_group_number"].startswith("MEDIGAP "):
            raise ValueError("unexpected Medigap boxes")
        return {"relationship": "18", "name": patient["name"],
                "member_id": other["policy_or_group_number"].removeprefix("MEDIGAP "),
                "group": None, "group_name": None, "filing": "CI",
                "payer": sec, "payer_id": other["insurance_plan_name"]}
    if category == "medicaid":        # dual eligible: box 10d "MCD" + Medicaid ID
        if not (x["claim_codes"] or "").startswith("MCD"):
            raise ValueError("a Medicaid secondary payer is shown in box 10d")
        return {"relationship": "18", "name": patient["name"], "member_id": x["claim_codes"][3:],
                "group": None, "group_name": None, "filing": "MC", "payer": sec, "payer_id": payer_id(sec)}
    # a second commercial plan: the other parent's (for a child) or the spouse's
    return {"relationship": "19" if patient["relationship_to_insured"] == "child" else "01",
            "name": other["insured_name"],
            "member_id": made_up_digits(9, "member", sec, first_mi_last(other["insured_name"])),
            "group": other["policy_or_group_number"],
            "group_name": None if other["policy_or_group_number"] else other["insurance_plan_name"],
            "filing": "BL" if "BLUE" in sec else "CI", "payer": sec, "payer_id": payer_id(sec)}


def _filing_code(category, payer_name, institutional):
    """SBR09, the claim filing indicator."""
    if category == "medicare":
        return "MA" if institutional else "MB"     # Medicare Part A / Part B
    return {"medicare_advantage": "16", "medicaid": "MC", "tricare": "CH",
            "medigap": "CI"}.get(category, "BL" if "BLUE" in payer_name else "CI")


def _other_payer_loops(o, assignment, release):
    """2320 (other subscriber), 2330A (its insured) and 2330B (its payer): a secondary payer.

    SBR04 (group name) only when there is no SBR03 (group number). OI03 is the assignment
    of benefits (FL53, box 13), OI06 the release of information (FL52, box 12).
    """
    if o["group"] and o["group_name"]:
        raise ValueError("2320: a group name next to a group number")
    return [seg("SBR", "S", o["relationship"], o["group"], o["group_name"], "", "", "", "", o["filing"]),
            seg("OI", "", "", assignment, "", "", release),
            nm1("IL", o["name"], "MI", o["member_id"]),
            nm1("PR", o["payer"], "PI", o["payer_id"])]


def _837p(x, meta):
    s = []
    billing, patient, insured = x["billing_provider"], x["patient"], x["insured"]
    lines = x["service_lines"]

    # 2000A / 2010AA billing provider
    s.append(seg("HL", "1", "", "20", "1"))
    if billing["other_id"]:
        if not billing["other_id"].startswith("ZZ"):
            raise ValueError("box 33b: expected ZZ + taxonomy code")
        s.append(seg("PRV", "BI", "PXC", billing["other_id"][2:]))
    billing_name = split_clinician(billing["name"]) if _bills_as_a_person(meta) else billing["name"]
    s.append(nm1("85", billing_name, "XX", billing["npi"]))
    s += address(billing["address"])
    tax = x["federal_tax_id"]
    s.append(seg("REF", {"EIN": "EI", "SSN": "SY"}[tax["type"]], tax["number"]))
    s.append(seg("PER", "IC", "", "TE", phone_digits(billing["phone"])))

    # 2000B / 2010BA subscriber / 2010BB payer
    subscriber_is_patient = patient["relationship_to_insured"] == "self"
    if subscriber_is_patient and insured["name"] != patient["name"]:
        raise ValueError("relationship 'self' but the insured's name is not the patient's")
    s.append(seg("HL", "2", "1", "22", "0" if subscriber_is_patient else "1"))
    s.append(seg("SBR", "P", "18" if subscriber_is_patient else "", insured["policy_group_or_feca_number"],
                 insured["insurance_plan_name"], "", "", "", "",
                 _filing_code(meta["payer_category"], x["payer"]["name"], institutional=False)))
    s.append(nm1("IL", insured["name"], "MI", insured["id"]))
    if subscriber_is_patient:
        s += address(patient["address"])
        s.append(demographics(insured))
    receiver_id = payer_id(x["payer"]["name"])
    s.append(nm1("PR", x["payer"]["name"], "PI", receiver_id))
    s += address(x["payer"]["address"])

    # 2000C / 2010CA patient, when the patient is not the subscriber
    if not subscriber_is_patient:
        s.append(seg("HL", "3", "2", "23", "0"))
        s.append(seg("PAT", {"spouse": "01", "child": "19", "other": "G8"}[patient["relationship_to_insured"]]))
        s.append(nm1("QC", patient["name"]))
        s += address(patient["address"])
        s.append(demographics(patient))

    # 2300 claim
    claim_pos = lines[0]["place_of_service"]
    resub = x["resubmission"]
    cond = x["condition_related_to"]
    causes = [c for c, on in (("EM", cond["employment"]), ("AA", cond["auto_accident"]),
                              ("OA", cond["other_accident"])) if on]
    if len(causes) > 2:
        raise ValueError("an 837P carries at most two related causes")
    two = causes + [""] * (2 - len(causes))    # CLM11: cause, cause, (not used), auto accident state
    clm11 = composite(two[0], two[1], "", cond["auto_accident_state"] if cond["auto_accident"] else "") \
        if causes else ""
    s.append(seg("CLM", patient["account_number"], amount(x["total_charge"]), "", "",
                 composite(claim_pos, "B", resub["code"] if resub else "1"),
                 "Y" if x["physician_signature"] else "N",
                 "A" if x["accept_assignment"] else "C",
                 "Y" if x["insured_signature"] else "N",
                 "Y" if x["patient_signature"] else "I", "", clm11))
    illness = x["date_of_current_illness"]
    qualifier = (illness["qualifier"] or "431") if illness else None   # no qualifier printed: the onset
    if qualifier == "431":
        s.append(seg("DTP", "431", "D8", d8(illness["date"])))
    if causes and causes != ["EM"]:
        if not illness:
            raise ValueError("an accident claim needs the accident date (box 14)")
        s.append(seg("DTP", "439", "D8", d8(illness["date"])))
    if qualifier == "484":
        s.append(seg("DTP", "484", "D8", d8(illness["date"])))
    for unused in ("other_date", "unable_to_work"):
        if x[unused]:
            raise NotImplementedError(f"{unused} is not written to the 837 yet")
    hosp = x["hospitalization_dates"]
    if hosp:
        s.append(seg("DTP", "435", "D8", d8(hosp["from"])))
        if hosp["to"]:
            s.append(seg("DTP", "096", "D8", d8(hosp["to"])))
    if x["amount_paid"] is not None:
        s.append(seg("AMT", "F5", amount(x["amount_paid"])))
    if x["prior_authorization_number"]:
        s.append(seg("REF", "G1", x["prior_authorization_number"]))
    if resub:
        s.append(seg("REF", "F8", resub["original_ref_no"]))
    if x["clia_number"]:
        s.append(seg("REF", "X4", x["clia_number"]))
    if x["additional_claim_information"]:
        s.append(seg("NTE", "ADD", x["additional_claim_information"]))
    if any(line["epsdt"] for line in lines):
        s.append(seg("CRC", "ZZ", "N", "NU"))      # EPSDT screening, no referral given
    if x["icd_indicator"] != "0" or not 1 <= len(x["diagnosis_codes"]) <= 12:
        raise ValueError("expected 1 to 12 ICD-10-CM codes")
    dx = [no_dot(c) for c in x["diagnosis_codes"]]
    s.append(seg("HI", composite("ABK", dx[0]), *(composite("ABF", c) for c in dx[1:])))

    # 2310A referring, 2310B rendering, 2310C service facility
    referring = x["referring_provider"]
    if referring and referring["qualifier"] not in ("DN", "DK"):
        raise NotImplementedError(f"box 17 qualifier {referring['qualifier']}")
    if referring and referring["qualifier"] == "DN":
        s.append(nm1("DN", split_clinician(referring["name"]), "XX", referring["npi"]))
    rendering = {line["rendering_provider_npi"] for line in lines}
    if rendering != {None}:
        doc = meta["rendering_provider"]
        if len(rendering) != 1 or doc["npi"] not in rendering:
            raise ValueError("expected one rendering provider for every line")
        s.append(nm1("82", split_clinician(doc["name"]), "XX", doc["npi"]))
    facility = x["service_facility"]
    if facility:
        s.append(nm1("77", facility["name"], "XX" if facility["npi"] else "", facility["npi"]))
        s += address(facility["address"])

    # 2320 / 2330A / 2330B other payer
    other = _cms_other_payer(x, meta)
    if other:                          # boxes 13 and 12, as in CLM08 and CLM09
        s += _other_payer_loops(other, "Y" if x["insured_signature"] else "N",
                                "Y" if x["patient_signature"] else "I")

    # 2400 service lines
    if x["outside_lab"]["yes"]:
        raise NotImplementedError("box 20 (purchased services) is not written to the 837 yet")
    for i, line in enumerate(lines, start=1):
        if line["line_number"] != i or not 1 <= len(line["diagnosis_pointers"]) <= 4 or len(line["modifiers"]) > 4:
            raise ValueError(f"line {i}: unexpected line number, pointers or modifiers")
        s.append(seg("LX", str(i)))
        pos = line["place_of_service"]
        s.append(seg("SV1", composite("HC", line["procedure_code"], *line["modifiers"]),
                     amount(line["charges"]), "UN", amount(line["units"]),
                     "" if pos == claim_pos else pos, "",
                     composite(*(str(POINTER_LETTERS.index(p) + 1) for p in line["diagnosis_pointers"])), "",
                     "Y" if line["emergency"] else "", "",
                     "Y" if line["epsdt"] else "", "Y" if line["family_planning"] else ""))
        if line["date_to"] in (None, line["date_from"]):
            s.append(seg("DTP", "472", "D8", d8(line["date_from"])))
        else:
            s.append(seg("DTP", "472", "RD8", f"{d8(line['date_from'])}-{d8(line['date_to'])}"))
        if line["supplemental_info"]:
            s += ndc_segments(line["supplemental_info"])
        if referring and referring["qualifier"] == "DK":       # 2420E ordering provider, on every line
            s.append(nm1("DK", split_clinician(referring["name"]), "XX", referring["npi"]))
    return s, receiver_id


# =============================================================================
# 5. The 837I (UB-04)
# =============================================================================

UB_RELATIONSHIPS = {"01", "18", "19", "20", "21", "39", "40", "53", "G8"}


def _837i(x, meta):
    s = []
    billing, patient = x["billing_provider"], x["patient"]
    payers, insureds, lines = x["payers"], x["insureds"], x["service_lines"]
    inpatient = is_inpatient(x["type_of_bill"])
    for unused in ("pay_to_provider", "occurrence_spans"):
        if x[unused]:
            raise NotImplementedError(f"{unused} is not written to the 837 yet")
    if len(payers) != len(insureds) or not 1 <= len(payers) <= 3:
        raise ValueError("expected one insured row per payer row, 1 to 3 rows")
    if len(payers) == 3:
        raise NotImplementedError("a third payer row (SBR01 T, its own filing code) is not written yet")
    if payers[0]["prior_payments"] is not None or x["total_non_covered_charges"] is not None:
        raise NotImplementedError("FL54 row A and the FL48 total have no place in the 837 yet")

    # 2000A / 2010AA billing provider
    s.append(seg("HL", "1", "", "20", "1"))
    if x["code_code"]:
        if x["code_code"]["qualifier"] != "B3":
            raise ValueError("FL81: expected B3 + taxonomy code")
        s.append(seg("PRV", "BI", "PXC", x["code_code"]["code"]))
    s.append(nm1("85", billing["name"], "XX", billing["npi"]))
    s += address(billing["address"])
    s.append(seg("REF", "EI", x["federal_tax_id"].replace("-", "")))
    s.append(seg("PER", "IC", "", "TE", phone_digits(billing["phone"])))

    # 2000B / 2010BA subscriber / 2010BB payer (row A)
    row, ins = payers[0], insureds[0]
    if not {i["relationship_code"] for i in insureds} <= UB_RELATIONSHIPS:
        raise ValueError("unexpected FL59 relationship code")
    subscriber_is_patient = ins["relationship_code"] == "18"
    if subscriber_is_patient and ins["name"] != patient["name"]:
        raise ValueError("relationship 18 but the insured's name is not the patient's")
    s.append(seg("HL", "2", "1", "22", "0" if subscriber_is_patient else "1"))
    if ins["group_number"] and ins["group_name"]:
        raise ValueError("2000B: a group name next to a group number")
    s.append(seg("SBR", "P", "18" if subscriber_is_patient else "", ins["group_number"], ins["group_name"],
                 "", "", "", "", _filing_code(meta["payer_category"], row["name"], institutional=True)))
    s.append(nm1("IL", ins["name"], "MI", ins["unique_id"]))
    if subscriber_is_patient:
        s += address(patient["address"])
        s.append(demographics(patient))
    receiver_id = row["health_plan_id"]
    s.append(nm1("PR", row["name"], "PI", receiver_id))

    # 2000C / 2010CA patient, when the patient is not the subscriber
    if not subscriber_is_patient:
        s.append(seg("HL", "3", "2", "23", "0"))
        s.append(seg("PAT", ins["relationship_code"]))
        s.append(nm1("QC", patient["name"]))
        s += address(patient["address"])
        s.append(demographics(patient))

    # 2300 claim
    tob = x["type_of_bill"]
    if not re.fullmatch(r"0\d{3}", tob) or any(r["assignment_of_benefits"] not in ("Y", "N", "W")
                                                or r["release_of_information"] not in ("Y", "I") for r in payers):
        raise ValueError("unexpected type of bill, FL52 or FL53")
    s.append(seg("CLM", x["patient_control_number"], amount(x["total_charges"]), "", "",
                 composite(tob[1:3], "A", tob[3]), "", "A",
                 row["assignment_of_benefits"], row["release_of_information"]))
    if x["discharge_hour"]:
        if not inpatient:
            raise ValueError("a discharge hour on an outpatient claim")
        s.append(seg("DTP", "096", "TM", x["discharge_hour"] + "00"))
    period = x["statement_period"]
    s.append(seg("DTP", "434", "RD8", f"{d8(period['from'])}-{d8(period['through'])}"))
    adm = x["admission"]
    if adm["date"]:                    # inpatient only (the view has removed it from other claims)
        if adm["hour"]:
            s.append(seg("DTP", "435", "DT", d8(adm["date"]) + adm["hour"] + "00"))
        else:
            s.append(seg("DTP", "435", "D8", d8(adm["date"])))
    s.append(seg("CL1", adm["type"], adm["point_of_origin"], x["patient_discharge_status"]))
    if row["estimated_amount_due"] is not None:
        s.append(seg("AMT", "F3", amount(row["estimated_amount_due"])))
    auth = x["treatment_authorization_codes"]
    if len(auth) > len(payers):
        raise ValueError("more FL63 codes than payer rows")
    if auth and auth[0]:
        s.append(seg("REF", "G1", auth[0]))
    if x["document_control_number"]:
        s.append(seg("REF", "F8", x["document_control_number"]))
    if x["accident_state"]:
        s.append(seg("REF", "LU", x["accident_state"]))
    if x["medical_record_number"]:
        s.append(seg("REF", "EA", x["medical_record_number"]))
    if x["remarks"]:
        s.append(seg("NTE", "ADD", x["remarks"]))

    def poa(d):                        # code, then the present-on-admission flag in component 9
        return [no_dot(d["code"]), "", "", "", "", "", "", d["poa"]]

    if x["dx_version_qualifier"] != "0":
        raise ValueError("expected ICD-10 codes (FL66 = 0)")
    s += hi("ABK", [x["principal_diagnosis"]], poa)
    if x["admitting_diagnosis"]:
        s += hi("ABJ", [no_dot(x["admitting_diagnosis"])])
    if len(x["patient_reason_diagnoses"]) > 3 or len(x["external_cause_codes"]) > 12:
        raise ValueError("too many FL70 or FL72 codes")
    if x["patient_reason_diagnoses"]:
        s += hi("APR", [no_dot(c) for c in x["patient_reason_diagnoses"]])
    if x["external_cause_codes"]:
        s += hi("ABN", x["external_cause_codes"], poa)
    if x["pps_code"]:
        s += hi("DR", [x["pps_code"]])
    if len(x["other_diagnoses"]) > 24:
        raise ValueError("an 837I carries at most 24 other diagnoses")
    s += hi("ABF", x["other_diagnoses"], poa)
    if x["principal_procedure"]:
        s += hi("BBR", [x["principal_procedure"]], lambda p: [p["code"], "D8", d8(p["date"])])
    s += hi("BBQ", x["other_procedures"], lambda p: [p["code"], "D8", d8(p["date"])])
    s += hi("BH", x["occurrence_codes"], lambda o: [o["code"], "D8", d8(o["date"])])
    s += hi("BE", x["value_codes"], lambda v: [v["code"], "", "", amount(v["amount"])])
    s += hi("BG", x["condition_codes"])

    # 2310 providers: A attending, B operating, C other operating, D rendering, F referring
    def physician(entity, p):
        return nm1(entity, {"last": p["last"], "first": p["first"]}, "XX", p["npi"])

    if x["attending_provider"]:
        s.append(physician("71", x["attending_provider"]))
    if x["operating_provider"]:
        s.append(physician("72", x["operating_provider"]))
    others = {}
    for p in x["other_providers"]:
        if p["qualifier"] not in ("ZZ", "82", "DN") or p["qualifier"] in others:
            raise NotImplementedError(f"FL78-79 qualifier {p['qualifier']}")
        others[p["qualifier"]] = p
    loop_order = [q for q in ("ZZ", "82", "DN") if q in others]    # loops 2310C, 2310D, 2310F
    if list(others) != loop_order:
        raise NotImplementedError("FL78-79 in another order than the 837's loops: the answer key "
                                  "would have to list them in the file's order")
    for qualifier in loop_order:
        s.append(physician(qualifier, others[qualifier]))

    # 2320 / 2330A / 2330B rows B and C
    for i in range(1, len(payers)):
        row, ins = payers[i], insureds[i]
        o = {"relationship": ins["relationship_code"], "group": ins["group_number"],
             "group_name": ins["group_name"], "name": ins["name"], "member_id": ins["unique_id"],
             "filing": _filing_code(meta["secondary_payer_category"], row["name"], institutional=True),
             "payer": row["name"], "payer_id": row["health_plan_id"]}
        loops = _other_payer_loops(o, row["assignment_of_benefits"], row["release_of_information"])
        if row["prior_payments"] is not None:
            loops.insert(1, seg("AMT", "D", amount(row["prior_payments"])))
        if i < len(auth) and auth[i]:
            loops.append(seg("REF", "G1", auth[i]))
        s += loops

    # 2400 service lines
    for i, line in enumerate(lines, start=1):
        if line["line_number"] != i or len(line["modifiers"]) > 4:
            raise ValueError(f"line {i}: unexpected line number or modifiers")
        s.append(seg("LX", str(i)))
        procedure = ""
        if line["hcpcs"]:
            hipps = line["revenue_code"] in ("0022", "0023", "0024")
            procedure = composite("HP" if hipps else "HC", line["hcpcs"], *line["modifiers"])
        elif line["modifiers"]:
            raise ValueError(f"line {i}: modifiers without a code")
        days = "0100" <= line["revenue_code"] <= "0219"          # accommodation: units are days
        s.append(seg("SV2", line["revenue_code"], procedure, amount(line["total_charges"]),
                     "DA" if days else "UN", amount(line["units"]), "",
                     amount(line["non_covered_charges"]) if line["non_covered_charges"] is not None else ""))
        if line["service_date"]:
            s.append(seg("DTP", "472", "D8", d8(line["service_date"])))
        if line["supplemental_info"]:
            s += ndc_segments(line["supplemental_info"])
    return s, receiver_id


# =============================================================================
# 6. The envelope and the whole file
# =============================================================================

def _file_date(fields, meta):
    """The day the claim was sent: the box 31 date (CMS-1500) or the creation date (UB-04)."""
    if fields["form_type"] == "UB-04":
        return fields["creation_date"]
    signed = fields["physician_signature"]["date"]
    for issue in meta["planted_issues"]:
        if issue["type"] == "signature_date_before_service":
            signed = issue["expected_value"]   # the 837 has no signature date; it was sent on the real one
    return signed


def write_837(fields, meta):
    """The claim's 837 file, as text: one segment per line."""
    view, _ = x12_view(fields, meta)
    form = fields["form_type"]
    body, receiver_id = (_837p if form == "CMS-1500" else _837i)(view, meta)
    claim_no = int(fields["claim_id"].removeprefix("claim_"))
    date, version = d8(_file_date(fields, meta)), VERSION[form]
    billing = view["billing_provider"]
    submitter_id = made_up_digits(9, "submitter", billing["name"], billing["address"]["line1"],
                                  billing["address"]["zip"])
    st_control = f"{claim_no:04d}"

    billing_name = (split_clinician(billing["name"]) if form == "CMS-1500" and _bills_as_a_person(meta)
                    else billing["name"])
    payer_name = view["payer"]["name"] if form == "CMS-1500" else view["payers"][0]["name"]
    transaction = [
        seg("ST", "837", st_control, version),
        seg("BHT", "0019", "00", f"CLAIM{claim_no:04d}", date, "1200", "CH"),
        nm1("41", billing_name, "46", submitter_id),          # 1000A submitter: the billing provider
        seg("PER", "IC", *SUBMITTER_CONTACT),
        nm1("40", payer_name, "46", receiver_id),             # 1000B receiver: the primary payer
        *body,
    ]
    transaction.append(seg("SE", str(len(transaction) + 1), st_control))
    isa = (f"ISA*00*{'':10}*00*{'':10}*ZZ*{submitter_id:<15}*ZZ*{receiver_id:<15}*{date[2:]}*1200"
           f"*{REPETITION}*00501*{claim_no:09d}*0*T*{COMPONENT}")
    segments = [isa,
                seg("GS", "HC", submitter_id, receiver_id, date, "1200", str(claim_no), "X", version),
                *transaction,
                seg("GE", "1", str(claim_no)),
                seg("IEA", "1", f"{claim_no:09d}")]
    return "".join(f"{s}{TERMINATOR}\n" for s in segments)
