"""Building block 5 for the UB-04: rule-based checks on an extracted UB-04 claim.

    run_ub04_checks(claim, problems)  ->  list of Flags  (an empty list = nothing suspicious)

The same design as checks.py (see there): plain Python, free and instant. A
flag says "look at this box again" and never changes a value: the LLM model
may have misread the form, or the claim may be printed that way. Step 6
re-reads the flagged boxes to tell the two cases apart.

The rules come from Medicare's instructions for the form: Medicare Claims
Processing Manual, chapter 25, section 75 ("FL 69: Required. For inpatient
hospital claims ..."). A comment names any other source. Many rules depend on
the type of bill (FL4), because an inpatient stay and an outpatient visit
fill different boxes.

Four kinds of checks:
  1. FORMAT     one value alone has an impossible shape         (POA indicator "0")
  2. REQUIRED   a box that must be filled is blank               (no member ID in FL60)
  3. NOT USED   a box this claim should leave blank is filled     (admitting diagnosis on an outpatient bill)
  4. AGREE      boxes contradict each other                      (line charges vs the total)

Out of scope, as for the CMS-1500: whether a code exists, and whether the
billing makes sense. That is the Claim Scrubber's job (Project 2). One
exception: a procedure code must be in the ICD-10-PCS code set (icd10_pcs.py).
Its 7 characters have few shapes to check, and a misread often keeps the shape
(027034Z read as 0270342), so the code set is the check that catches it.
"""

import re
from datetime import date, timedelta

from intake.checks import ICD10_CM, MBI, STATES, UNREADABLE, Findings, Flag, touches, valid_npi
from intake.icd10_pcs import SHAPE as PCS_SHAPE
from intake.icd10_pcs import is_pcs_code
from intake.normalize import Problem
from intake.schema_ub04 import Ub04Claim
from intake.zip_prefixes import states_for_zip

# =============================================================================
# 1. The type of bill (FL4)
# =============================================================================
# FL4 is a leading 0, the type of facility, the bill classification and the
# frequency: 0111 = hospital (1), inpatient Part A (1), admit through discharge (1);
# 0131 = hospital (1), outpatient (3), admit through discharge (1).

TYPE_OF_BILL = re.compile(r"0[1-8][0-9][0-9A-Z]")

# Inpatient bills: a hospital (1), a skilled nursing facility (2), a religious
# nonmedical institution (4) or an intermediate care facility (6), billing an
# inpatient stay (classification 1 Part A, 2 Part B, or 8 swing bed).
INPATIENT_FACILITIES, INPATIENT_CLASSES = "1246", "128"

# Outpatient bills (facility and class digits): hospital and skilled nursing outpatient
# (13, 14, 23, 24), home health (32-34), clinics (71-77), ambulatory surgery (83) and
# critical access hospital outpatient (85). They do not use the boxes of an inpatient
# admission (FL69, FL74, the POA indicators).
OUTPATIENT_BILLS = {"13", "14", "23", "24", "32", "33", "34", "71", "72", "73", "74", "75", "76", "77", "83", "85"}
# FL45: "There must be a single line item date of service (LIDOS) for every iteration
# of every revenue code on all outpatient bills (TOBs 013X, ...) and on inpatient Part
# B bills (TOBs 012x and 022x)." Its list also holds hospice (081X, 082X). 085X is
# left out here: the same paragraph exempts critical access hospitals ("with the
# exception of CAHs"), so a CAH bill without line dates may be correct.
LINE_DATE_BILLS = (OUTPATIENT_BILLS - {"85"}) | {"12", "22", "81", "82"}


def bill_type(claim: Ub04Claim) -> str | None:
    """The facility and classification digits of FL4 ("0111" -> "11"); None when FL4 can't
    be read, so that no rule depends on a type of bill we don't know."""
    tob = claim.type_of_bill
    return tob[1:3] if tob and TYPE_OF_BILL.fullmatch(tob) else None


def is_inpatient(kind: str | None) -> bool:
    return kind is not None and kind[0] in INPATIENT_FACILITIES and kind[1] in INPATIENT_CLASSES


def frequency(claim: Ub04Claim) -> str | None:
    """The last character of FL4: 1 admit through discharge, 2-4 interim bills, 5 late charges
    only, 7 a replacement, A-E notices (a hospice election, for example), ..."""
    return claim.type_of_bill[3] if bill_type(claim) else None


def _day(text: str | None) -> date | None:
    """A YYYY-MM-DD date, or None when the value is blank or not a date (no check may crash on it)."""
    try:
        return date.fromisoformat(text) if text else None
    except ValueError:
        return None


# =============================================================================
# 2. FORMAT: one value alone
# =============================================================================
# A blank value is never a format error; blanks are handled by check_required.


def _diagnoses(claim: Ub04Claim) -> dict:
    """Every diagnosis code with its path: FL67, FL67 A-Q and FL69."""
    codes = {"principal_diagnosis.code": claim.principal_diagnosis.code}
    codes |= {f"other_diagnoses[{i}].code": d.code for i, d in enumerate(claim.other_diagnoses)}
    codes["admitting_diagnosis"] = claim.admitting_diagnosis
    return codes


def check_diagnosis_format(claim: Ub04Claim) -> Findings:
    for path, code in _diagnoses(claim).items():
        if code and not ICD10_CM.fullmatch(code):
            yield [path], f"{code} does not look like an ICD-10 code"


# Present on admission (FL67, the small box after each code), CMS "POA Indicator Options
# and Definitions": Y, N, U, W, and 1 for a code exempt from POA reporting ("equivalent to
# a blank on the UB-04").
POA = {"Y", "N", "U", "W", "1"}


def _poas(claim: Ub04Claim) -> dict:
    poas = {"principal_diagnosis.poa": claim.principal_diagnosis.poa}
    return poas | {f"other_diagnoses[{i}].poa": d.poa for i, d in enumerate(claim.other_diagnoses)}


def check_poa(claim: Ub04Claim) -> Findings:
    for path, poa in _poas(claim).items():
        if poa and poa not in POA:
            yield [path], f"present-on-admission indicator {poa} is not Y, N, U, W or 1"


def _procedures(claim: Ub04Claim) -> dict:
    """FL74 and FL74 a-e, by path."""
    procedures = {"principal_procedure": claim.principal_procedure} if claim.principal_procedure else {}
    return procedures | {f"other_procedures[{i}]": p for i, p in enumerate(claim.other_procedures)}


def check_procedure_format(claim: Ub04Claim) -> Findings:
    """ICD-10-PCS: 7 characters, digits and letters without I and O (they look like 1 and 0)."""
    for path, procedure in _procedures(claim).items():
        if procedure.code and not PCS_SHAPE.fullmatch(procedure.code):
            yield [f"{path}.code"], f"{procedure.code} does not look like an ICD-10-PCS code"


def check_procedure_code(claim: Ub04Claim) -> Findings:
    """A procedure code of the right shape is in the ICD-10-PCS code set (icd10_pcs.py): only some
    combinations of its 7 characters are codes. A code of the wrong shape is check_procedure_format's."""
    for path, procedure in _procedures(claim).items():
        if procedure.code and PCS_SHAPE.fullmatch(procedure.code) and not is_pcs_code(procedure.code):
            yield [f"{path}.code"], f"{procedure.code} is not in the ICD-10-PCS code set"


def _npis(claim: Ub04Claim) -> dict:
    npis = {"billing_provider.npi": claim.billing_provider.npi}
    for name in ("attending_provider", "operating_provider"):
        physician = getattr(claim, name)
        if physician:
            npis[f"{name}.npi"] = physician.npi
    return npis | {f"other_providers[{i}].npi": o.npi for i, o in enumerate(claim.other_providers)}


def check_npi(claim: Ub04Claim) -> Findings:
    for path, npi in _npis(claim).items():
        if npi and not valid_npi(npi):
            yield [path], f"{npi} is not a valid NPI (10 digits with a correct check digit)"


# FL78-79: "DN - Referring Provider", "ZZ - Other Operating Physician", "82 - Rendering Provider".
OTHER_PROVIDER_QUALIFIERS = {"DN", "ZZ", "82"}


def check_other_provider_qualifier(claim: Ub04Claim) -> Findings:
    for i, other in enumerate(claim.other_providers):
        if other.qualifier and other.qualifier not in OTHER_PROVIDER_QUALIFIERS:
            yield ([f"other_providers[{i}].qualifier"],
                   f"FL78-79 qualifier {other.qualifier} is not DN, ZZ or 82")


# Revenue codes 0022 to 0024 carry a HIPPS rate code in FL44 (skilled nursing,
# home health, inpatient rehabilitation), not a HCPCS code.
HIPPS_REVENUE_CODES = {"0022", "0023", "0024"}


def check_service_codes(claim: Ub04Claim) -> Findings:
    for i, line in enumerate(claim.service_lines):
        path = f"service_lines[{i}]"
        code = line.revenue_code
        if code and not re.fullmatch(r"0[0-9]{3}", code):
            yield [f"{path}.revenue_code"], f"revenue code {code} is not 4 digits starting with 0"
        elif code == "0001":  # FL42: the total line, not a service
            yield [f"{path}.revenue_code"], "revenue code 0001 is the total line, not a service line"
        if line.hcpcs:
            if code in HIPPS_REVENUE_CODES:
                shape_ok = re.fullmatch(r"[0-9A-Z]{5}", line.hcpcs)
            else:  # CPT: 5 digits, or 4 digits and a letter. HCPCS: a letter and 4 digits.
                shape_ok = re.fullmatch(r"[0-9]{4}[0-9A-Z]|[A-Z][0-9]{4}", line.hcpcs)
            if not shape_ok:
                yield [f"{path}.hcpcs"], f"{line.hcpcs} does not look like a HCPCS code"
        # FL44: "Form CMS-1450 accommodates up to four modifiers, two characters each."
        if len(line.modifiers) > 4 or any(not re.fullmatch(r"[0-9A-Z]{2}", m) for m in line.modifiers):
            yield [f"{path}.modifiers"], f"modifiers {line.modifiers} are not up to four of 2 characters"


# The shape of each coded box (NUBC code lists): the code is checked, not its meaning.
CODE_SHAPES = {
    "type_of_bill": (TYPE_OF_BILL, "4 characters: 0, the facility, the classification, the frequency"),
    # 99 is "Hour unknown" in some payers' lists (e.g. Iowa Medicaid's UB-04 instructions).
    "admission.hour": (re.compile(r"[01][0-9]|2[0-3]|99"), "an hour from 00 to 23, or 99"),
    "discharge_hour": (re.compile(r"[01][0-9]|2[0-3]|99"), "an hour from 00 to 23, or 99"),
    "admission.type": (re.compile(r"[1-59]"), "1 to 5, or 9"),
    "admission.point_of_origin": (re.compile(r"[0-9A-Z]"), "1 digit or letter"),
    "patient_discharge_status": (re.compile(r"[0-9]{2}"), "2 digits"),
    "patient.sex": (re.compile(r"[MFU]"), "M, F or U"),
}


def check_code_shapes(claim: Ub04Claim) -> Findings:
    values = {
        "type_of_bill": claim.type_of_bill,
        "admission.hour": claim.admission.hour,
        "discharge_hour": claim.discharge_hour,
        "admission.type": claim.admission.type,
        "admission.point_of_origin": claim.admission.point_of_origin,
        "patient_discharge_status": claim.patient_discharge_status,
        "patient.sex": claim.patient.sex,
    }
    for path, value in values.items():
        shape, expected = CODE_SHAPES[path]
        if value and not shape.fullmatch(value):
            yield [path], f"{value} is not {expected}"
    two_characters = {f"value_codes[{i}].code": v.code for i, v in enumerate(claim.value_codes)}
    two_characters |= {f"insureds[{i}].relationship_code": r.relationship_code
                       for i, r in enumerate(claim.insureds)}
    for path, value in two_characters.items():
        if value and not re.fullmatch(r"[0-9A-Z]{2}", value):
            yield [path], f"{value} is not a 2-character code"


def _original_medicare(payer_name: str | None) -> bool:
    """FL50: "If Medicare is the primary payer, the provider must enter 'Medicare' on line A"."""
    return bool(payer_name) and re.fullmatch(r"MEDICARE( PART [AB])?", payer_name.upper()) is not None


def _addresses(claim: Ub04Claim) -> dict:
    return {"billing_provider.address": claim.billing_provider.address, "patient.address": claim.patient.address}


def check_ids_and_addresses(claim: Ub04Claim) -> Findings:
    for path, address in _addresses(claim).items():
        if address.state and address.state not in STATES:
            yield [f"{path}.state"], f"{address.state} is not a US state code"
        if address.zip and not re.fullmatch(r"[0-9]{5}(-?[0-9]{4})?", address.zip):
            yield [f"{path}.zip"], f"{address.zip} is not a ZIP code"
    tax_id = claim.federal_tax_id  # FL5: "The format is NN-NNNNNNN."
    if tax_id and not re.fullmatch(r"[0-9]{2}-?[0-9]{7}", tax_id):
        yield ["federal_tax_id"], f"tax ID {tax_id} is not 9 digits"
    # Each payer row (FL50 A, B, C) goes with the insured row of the same letter (FL58-62).
    for i, (payer, insured) in enumerate(zip(claim.payers, claim.insureds)):
        member_id = insured.unique_id
        if _original_medicare(payer.name) and member_id and not MBI.fullmatch(member_id.replace("-", "")):
            yield [f"insureds[{i}].unique_id"], f"{member_id} does not match the Medicare ID pattern"


# =============================================================================
# 3. REQUIRED: boxes that must be filled
# =============================================================================


def check_required(claim: Ub04Claim) -> Findings:
    kind = bill_type(claim)
    billing, patient = claim.billing_provider, claim.patient
    values = {
        # FL1: "The minimum entry is the provider name, city, State, and nine-digit ZIP Code."
        "billing_provider.name": billing.name,
        "billing_provider.address.city": billing.address.city,
        "billing_provider.address.state": billing.address.state,
        "billing_provider.address.zip": billing.address.zip,
        "billing_provider.npi": billing.npi,  # FL56
        "patient_control_number": claim.patient_control_number,  # FL3a
        "type_of_bill": claim.type_of_bill,  # FL4
        "federal_tax_id": claim.federal_tax_id,  # FL5
        "statement_period.from": claim.statement_period.from_,  # FL6
        "statement_period.through": claim.statement_period.through,
        "patient.name.last": patient.name.last,  # FL8
        "patient.name.first": patient.name.first,
        "patient.address.line1": patient.address.line1,  # FL9: the full mailing address
        "patient.address.city": patient.address.city,
        "patient.address.state": patient.address.state,
        "patient.address.zip": patient.address.zip,
        "patient.date_of_birth": patient.date_of_birth,  # FL10
        "patient.sex": patient.sex,  # FL11
        "admission.type": claim.admission.type,  # FL14
        "payers": claim.payers,  # FL50 A
        "insureds": claim.insureds,  # FL58 A
        "principal_diagnosis.code": claim.principal_diagnosis.code,  # FL67
    }
    # A notice (frequency A to E: a hospice election, a home health admission, ...) bills no charges.
    if frequency(claim) not in tuple("ABCDE"):
        values["service_lines"] = claim.service_lines  # FL42-47
        values["total_charges"] = claim.total_charges  # FL47, line 23 (revenue code 0001)
    # FL76: "Required when claim/encounter contains any services other than nonscheduled
    # transportation services" (ambulance, revenue code 054x).
    lines = claim.service_lines
    if not (lines and all((line.revenue_code or "").startswith("054") for line in lines)):
        values["attending_provider"] = claim.attending_provider
    if kind != "14":  # FL15: "Required except for Bill Type 014X."
        values["admission.point_of_origin"] = claim.admission.point_of_origin
    if is_inpatient(kind) or (kind and kind[0] == "3"):  # FL12: "Required For Inpatient and Home Health."
        values["admission.date"] = claim.admission.date
    if kind == "11":  # FL69: "For inpatient hospital claims subject to QIO review ... required."
        values["admitting_diagnosis"] = claim.admitting_diagnosis
    # FL17: "For all Part A inpatient, SNF, hospice, home health agency (HHA) and outpatient hospital services."
    if kind and (kind[0] in "123" or kind in ("41", "61", "81", "82", "85")):
        values["patient_discharge_status"] = claim.patient_discharge_status
    if claim.attending_provider:
        for name in ("npi", "last", "first"):
            values[f"attending_provider.{name}"] = getattr(claim.attending_provider, name)
    for i, line in enumerate(claim.service_lines):
        for name in ("revenue_code", "units", "total_charges"):  # FL42, FL46, FL47
            values[f"service_lines[{i}].{name}"] = getattr(line, name)
        if kind in LINE_DATE_BILLS:  # FL45, on the bill types it lists
            values[f"service_lines[{i}].service_date"] = line.service_date
    if claim.payers:
        values["payers[0].name"] = claim.payers[0].name
    for i, insured in enumerate(claim.insureds):
        values[f"insureds[{i}].name"] = insured.name  # FL58 A, B, C
        values[f"insureds[{i}].relationship_code"] = insured.relationship_code  # FL59
    if claim.insureds:
        values["insureds[0].unique_id"] = claim.insureds[0].unique_id  # FL60 A
    for path, value in values.items():
        if value is None or value == []:  # not `if not value`: a charge of 0.00 is filled in
            yield [path], f"required box {path} is blank"
    # Not checked: FL77 "Required when a surgical procedure code is listed". Which ICD-10-PCS
    # codes count as surgical is a judgement (a bedside intubation is in the surgical section),
    # so a blank FL77 next to a procedure is not flagged.


# =============================================================================
# 4. NOT USED: boxes this claim should leave blank
# =============================================================================


def check_inpatient_boxes(claim: Ub04Claim) -> Findings:
    """On an outpatient bill: FL69 is for an admission ("the condition identified by the physician at
    the time of the patient's admission requiring hospitalization"), FL74 is "Not used on outpatient
    claims", and a POA indicator says whether a diagnosis was "present at time of inpatient
    admission" (CMS "POA Indicator Options and Definitions"). The patient's reason for visit has
    its own box, FL70, right of FL69."""
    kind = bill_type(claim)
    if kind not in OUTPATIENT_BILLS:
        return
    tob = claim.type_of_bill
    if claim.admitting_diagnosis:
        yield (["admitting_diagnosis", "type_of_bill"],
               f"admitting diagnosis {claim.admitting_diagnosis} (FL69) on an outpatient bill ({tob})")
    for path, procedure in _procedures(claim).items():
        shown = procedure.code or f"dated {procedure.date}"
        yield [path, "type_of_bill"], f"ICD-10-PCS procedure {shown} (FL74) on an outpatient bill ({tob})"
    for path, poa in _poas(claim).items():
        if poa:
            yield [path, "type_of_bill"], f"present-on-admission indicator {poa} on an outpatient bill ({tob})"


def _is_not_a_procedure(hcpcs: str) -> bool:
    """A CPT code from a section with no surgical procedures: diagnostic radiology (70010-74999),
    ultrasound and fluoroscopy (76000-76999), nuclear medicine imaging (78012-78999), pathology and
    laboratory (80047-89398), or evaluation and management, the visits (99202-99499). Any other
    code (a CPT surgery code, an invasive Medicine code such as a heart catheterisation, a HCPCS
    Level II or Category III code) may be a procedure."""
    if not (hcpcs.isdigit() and len(hcpcs) == 5):
        return False
    code = int(hcpcs)
    return any(low <= code <= high for low, high in
               ((70010, 74999), (76000, 76999), (78012, 78999), (80047, 89398), (99202, 99499)))


def check_operating_physician(claim: Ub04Claim) -> Findings:
    """FL77: "Required when a surgical procedure code is listed on this claim. If not required, do
    not send." So an operating physician is out of place on an inpatient bill with no procedure
    in FL74 ("Required on inpatient claims when a procedure was performed"), and on an outpatient
    bill whose FL44 codes are only visits, laboratory tests and imaging."""
    if not claim.operating_provider:
        return
    kind = bill_type(claim)
    if is_inpatient(kind) and not _procedures(claim):
        yield (["operating_provider", "principal_procedure"],
               "an operating physician (FL77) is listed, but no procedure (FL74)")
    codes = [line.hcpcs for line in claim.service_lines if line.hcpcs]
    if kind in OUTPATIENT_BILLS and codes and all(_is_not_a_procedure(code) for code in codes):
        yield (["operating_provider"],
               f"an operating physician (FL77) is listed, but the HCPCS codes ({', '.join(codes)}) "
               f"are visits, laboratory tests or imaging, not surgery")


# =============================================================================
# 5. AGREE: boxes that must not contradict each other
# =============================================================================


def _cents(amount: float) -> int:
    return round(amount * 100)


def check_total(claim: Ub04Claim) -> Findings:
    """FL47 line 23 (revenue code 0001) "represents the grand total of all charges billed"."""
    charges = [line.total_charges for line in claim.service_lines]
    if claim.total_charges is None or not charges or None in charges:
        return  # a missing amount is reported by check_required
    line_sum = sum(_cents(c) for c in charges)
    if line_sum != _cents(claim.total_charges):
        paths = ["total_charges"] + [f"service_lines[{i}].total_charges" for i in range(len(charges))]
        yield paths, f"line charges add up to {line_sum / 100:.2f}, but the total is {claim.total_charges:.2f}"


def check_non_covered(claim: Ub04Claim) -> Findings:
    """FL48 is the non-covered part of the line's FL47, and line 23 sums it ("This is the same line on
    which non-covered charges, in FL 48, if any, are summed")."""
    lines = claim.service_lines
    for i, line in enumerate(lines):
        if line.non_covered_charges is not None and line.total_charges is not None \
                and _cents(line.non_covered_charges) > _cents(line.total_charges):
            yield ([f"service_lines[{i}].non_covered_charges", f"service_lines[{i}].total_charges"],
                   f"non-covered {line.non_covered_charges:.2f} is more than the line total {line.total_charges:.2f}")
    filled = [i for i, line in enumerate(lines) if line.non_covered_charges is not None]
    total = claim.total_non_covered_charges
    line_sum = sum(_cents(lines[i].non_covered_charges) for i in filled)
    if (filled or total is not None) and line_sum != _cents(total or 0):
        paths = ["total_non_covered_charges"] + [f"service_lines[{i}].non_covered_charges" for i in filled]
        shown = "blank" if total is None else f"{total:.2f}"
        yield paths, f"non-covered charges add up to {line_sum / 100:.2f}, but the total is {shown}"


def check_rate(claim: Ub04Claim) -> Findings:
    """An accommodation line: the rate (FL44) times the days (FL46) is the charge (FL47)."""
    for i, line in enumerate(claim.service_lines):
        if line.rate is None or line.units is None or line.total_charges is None:
            continue
        if round(line.rate * line.units * 100) != _cents(line.total_charges):
            paths = [f"service_lines[{i}].{name}" for name in ("rate", "units", "total_charges")]
            yield paths, (f"rate {line.rate:.2f} x {line.units:g} units = {line.rate * line.units:.2f}, "
                          f"but the line charge is {line.total_charges:.2f}")


def _is_accommodation(revenue_code: str | None) -> bool:
    """Revenue codes 0100 to 0219: room and board, nursery, leave of absence (018x), subacute,
    intensive and coronary care. Their units are days (FL46: "number of days in a particular
    type of accommodation")."""
    return bool(revenue_code) and re.fullmatch(r"0[0-9]{3}", revenue_code) is not None \
        and "0100" <= revenue_code <= "0219"


def check_room_days(claim: Ub04Claim) -> Findings:
    """On an inpatient stay the accommodation days fill the billed period.

    Medicare counts inpatient days in full days from midnight: "A part of a
    day, including the day of discharge or death, or a day on which a patient
    begins a leave of absence, is not counted as a day", and a stay that
    begins and ends on the same day "counts as one inpatient day" (Social
    Security POMS HI 00601.070, Inpatient Day Defined). A patient still in at
    the end (FL17 "30") has the last day counted too. Covered days (value
    code 80) plus non-covered days (81) are the days of care: leave-of-absence
    days (018x) are not among them.
    """
    if not is_inpatient(bill_type(claim)) or frequency(claim) == "5":  # 5: a bill of late charges only
        return
    rooms = [i for i, line in enumerate(claim.service_lines) if _is_accommodation(line.revenue_code)]
    units = [claim.service_lines[i].units for i in rooms]
    if not rooms or None in units:
        return
    unit_paths = [f"service_lines[{i}].units" for i in rooms]
    start, end = claim.statement_period.from_, claim.statement_period.through
    if _day(start) and _day(end) and start <= end:
        days = (_day(end) - _day(start)).days
        days = max(1, days + (claim.patient_discharge_status == "30"))
        if sum(units) != days:
            yield (unit_paths + ["statement_period.from", "statement_period.through"],
                   f"accommodation units add up to {sum(units):g}, but the stay {start} to {end} is {days} "
                   f"day{'s' if days != 1 else ''}")
    codes = {v.code: (i, v.amount) for i, v in enumerate(claim.value_codes)}
    if "80" in codes and codes["80"][1] is not None:
        care_days = sum(u for i, u in zip(rooms, units) if not claim.service_lines[i].revenue_code.startswith("018"))
        index, covered = codes["80"]
        non_covered = codes["81"][1] if "81" in codes and codes["81"][1] is not None else 0
        if covered + non_covered != care_days:
            paths = unit_paths + [f"value_codes[{index}].amount"] + ([f"value_codes[{codes['81'][0]}].amount"]
                                                                     if "81" in codes else [])
            yield paths, (f"covered days (value code 80: {covered:g}) plus non-covered days ({non_covered:g}) "
                          f"are not the {care_days:g} accommodation days billed")


def check_dates(claim: Ub04Claim) -> Findings:
    """ISO dates sort correctly as text, so < and > compare them directly."""
    start, end = claim.statement_period.from_, claim.statement_period.through
    if start and end and start > end:
        yield (["statement_period.from", "statement_period.through"],
               f"the period ends ({end}) before it starts ({start})")
    admitted = claim.admission.date  # FL12: the admission or the start of care, before or on the first billed day
    if admitted and start and admitted > start:
        yield ["admission.date", "statement_period.from"], f"admission {admitted} is after the period starts ({start})"
    birth, known = claim.patient.date_of_birth, [d for d in (admitted, start) if d]
    if birth and known and birth > min(known):
        yield ["patient.date_of_birth"], f"birth date {birth} is after the stay begins ({min(known)})"
    if not (_day(start) and _day(end) and start <= end):
        return
    # A service done up to 3 days before the admission can be billed on the inpatient claim:
    # services "within 3 days prior to and including the date of the beneficiary's admission
    # are deemed to be inpatient services" (the payment window, Medicare Claims Processing
    # Manual, chapter 3, section 40.3). The admission can be before FROM (an interim bill).
    first_day = min(d for d in (admitted, start) if _day(d))
    window = (_day(first_day) - timedelta(days=3)).isoformat()
    inpatient = is_inpatient(bill_type(claim))
    for i, line in enumerate(claim.service_lines):  # FL45 dates fall within FL6
        # A HIPPS line (0022-0024) is left out: its date can belong to the patient assessment.
        if not line.service_date or line.revenue_code in HIPPS_REVENUE_CODES:
            continue
        if not (window if inpatient else start) <= line.service_date <= end:
            yield ([f"service_lines[{i}].service_date", "statement_period.from", "statement_period.through"],
                   f"service date {line.service_date} is outside the period {start} to {end}")
    for path, procedure in _procedures(claim).items():
        if procedure.date and not window <= procedure.date <= end:
            yield ([f"{path}.date", "statement_period.from", "statement_period.through"],
                   f"procedure date {procedure.date} is outside {window} (3 days before {first_day}) to {end}")


def check_order(claim: Ub04Claim) -> Findings:
    """FL42: "the provider must list revenue codes in ascending numeric sequence" (an outpatient bill
    repeats a code once per service date, so equal neighbours are fine). FL39-41: "codes are shown
    in ascending numeric sequence", filled row a (39a, 40a, 41a) before row b."""
    lines = claim.service_lines
    for i in range(len(lines) - 1):
        first, second = lines[i].revenue_code, lines[i + 1].revenue_code
        if first and second and first > second:
            yield ([f"service_lines[{i}].revenue_code", f"service_lines[{i + 1}].revenue_code"],
                   f"revenue code {first} comes before {second}: not in ascending order")
    codes = [v.code for v in claim.value_codes if v.code]
    if codes != sorted(codes):
        yield ["value_codes"], f"value codes {', '.join(codes)} are not in ascending order"


def check_payer_rows(claim: Ub04Claim) -> Findings:
    """Each payer row (FL50 A, B, C) has its insured on the row of the same letter (FL58-62)."""
    if claim.payers and claim.insureds and len(claim.payers) != len(claim.insureds):
        yield ["payers", "insureds"], f"{len(claim.payers)} payer rows but {len(claim.insureds)} insured rows"


SELF = "18"  # FL59: the patient is the insured


def check_self(claim: Ub04Claim) -> Findings:
    """FL59 "18" (self) means the insured (FL58) IS the patient (FL8); any other code, another person.
    The UB-04 has no insured birth date, so the names alone decide."""
    patient = claim.patient.name
    for i, insured in enumerate(claim.insureds):
        if not insured.relationship_code or not insured.name or not patient.last:
            continue
        same = (patient.last, patient.first, patient.suffix) == (insured.name.last, insured.name.first,
                                                                 insured.name.suffix)
        paths = [f"insureds[{i}].relationship_code", "patient.name", f"insureds[{i}].name"]
        if insured.relationship_code == SELF and not same:
            yield paths, "relationship is 18 (self), but the patient and insured names differ"
        elif insured.relationship_code != SELF and same:
            yield paths, f"relationship is {insured.relationship_code}, but the insured has the patient's name"


def check_zip_state(claim: Ub04Claim) -> Findings:
    """The first 3 digits of a ZIP code belong to one state (zip_prefixes.py), as in checks.py."""
    for path, address in _addresses(claim).items():
        state, zip_code = address.state, address.zip
        if not state or not zip_code or state not in STATES or not re.fullmatch(r"[0-9]{5}(-?[0-9]{4})?", zip_code):
            continue
        states = states_for_zip(zip_code)
        if states and state not in states:
            yield ([f"{path}.state", f"{path}.zip"],
                   f"ZIP {zip_code} is in {' or '.join(sorted(states))}, but the state is {state}")


# =============================================================================
# 6. Running all checks
# =============================================================================

# rule name -> (what it checks, the function). To add a check: write the
# function and add a line here.
CHECKS = {
    "diagnosis_format": ("Diagnosis code looks like ICD-10-CM (FL67, FL69)", check_diagnosis_format),
    "poa": ("Present-on-admission indicator is Y, N, U, W or 1 (FL67)", check_poa),
    "procedure_format": ("Procedure code looks like ICD-10-PCS (FL74)", check_procedure_format),
    "procedure_code": ("Procedure code is in the ICD-10-PCS code set (FL74)", check_procedure_code),
    "npi": ("NPI has 10 digits and a valid check digit (FL56, FL76-79)", check_npi),
    "other_provider_qualifier": ("Other provider qualifier is DN, ZZ or 82 (FL78-79)",
                                 check_other_provider_qualifier),
    "service_codes": ("Revenue code, HCPCS code and modifiers have the right shape (FL42, FL44)",
                      check_service_codes),
    "code_shapes": ("Type of bill, hours, admission and status codes have the right shape", check_code_shapes),
    "ids_and_addresses": ("State, ZIP, tax ID, Medicare ID have the right shape", check_ids_and_addresses),
    "required": ("Required boxes are filled, for this type of bill", check_required),
    "inpatient_boxes": ("An outpatient bill leaves the inpatient boxes blank (FL69, FL74, POA)",
                        check_inpatient_boxes),
    "operating_physician": ("An operating physician comes with a procedure (FL77)",
                            check_operating_physician),
    "total": ("Line charges add up to the total (FL47)", check_total),
    "non_covered": ("Non-covered charges fit the line and add up to the total (FL48)", check_non_covered),
    "rate": ("Rate times units is the line charge (FL44, FL46, FL47)", check_rate),
    "room_days": ("Accommodation days fill the inpatient stay, and match value codes 80-81", check_room_days),
    "dates": ("Dates are in order, and line and procedure dates fall within the period", check_dates),
    "order": ("Revenue codes and value codes are in ascending order (FL42, FL39-41)", check_order),
    "payer_rows": ("Every payer row has an insured row (FL50, FL58)", check_payer_rows),
    "self": ("Relationship 18 (self) agrees with the patient and insured names", check_self),
    "zip_state": ("ZIP code belongs to the state", check_zip_state),
}


def _problem_paths(problem: Problem) -> list[str]:
    """Where a conversion problem sits in the final claim: one printed piece can hold several values."""
    if problem.path.endswith(".city_state_zip"):  # FL1: city, state and ZIP on one line
        address = problem.path.removesuffix(".city_state_zip")
        return [f"{address}.{part}" for part in ("city", "state", "zip")]
    if problem.path.endswith(".hcpcs_rate"):  # FL44: a code and its modifiers, or a rate
        line = problem.path.removesuffix(".hcpcs_rate")
        return [f"{line}.{part}" for part in ("hcpcs", "modifiers", "rate")]
    return [problem.path]


def run_ub04_checks(claim: Ub04Claim, problems: list[Problem] = ()) -> list[Flag]:
    """Every flag for one UB-04 claim: values we could not convert first, then the checks."""
    flags = [Flag(UNREADABLE, _problem_paths(p), f"read as {p.raw!r}: {p.message}") for p in problems]
    unreadable = [path for flag in flags for path in flag.paths]
    for rule, (_, check) in CHECKS.items():
        for paths, message in check(claim):
            # An unreadable value is stored as None. It is not blank on the form,
            # and it is flagged already, so don't report it as a blank box too.
            if rule == "required" and any(touches(paths[0], path) for path in unreadable):
                continue
            flags.append(Flag(rule, paths, message))
    return flags
