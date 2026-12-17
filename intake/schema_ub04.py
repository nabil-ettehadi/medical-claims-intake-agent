"""The output schema (the "contract") for a UB-04 claim, also called the CMS-1450.

The UB-04 is the institutional claim: a hospital or another facility bills it
for a stay or an outpatient visit. Its boxes are called form locators (FL1 to
FL81). This file is to the UB-04 what schema.py is to the CMS-1500, with the
same design rules (see there):

  - Field names and nesting copy the answer key's `fields`, so the scorer
    compares the two path by path (statement_period.from,
    service_lines[3].total_charges).
  - Every box may be blank: a blank box is None, and blank is an answer.
  - No defaults: every field is required.
  - Shape, not correctness: a value that looks wrong is still a value.

This is the FINAL schema: values in the answer key's formats (2026-09-09,
S01.81XA, 38.88). The LLM model never sees it. It reads the form into the
raw schema (raw_schema_ub04.py, values exactly as printed), and code converts.

Scope (v1): the core form locators, the same scope as the CMS-1500's v1. Who
billed (FL1, FL5, FL56), the patient (FL3, FL8-11), the stay (FL4, FL6,
FL12-17), value codes (FL39-41), the service lines and totals (FL42-48), who
pays (FL50-51, FL54) and for whom (FL58-62), why (FL67, FL69, FL71), the
procedures (FL74) and the physicians (FL76-79). Left for later: condition,
occurrence and span codes (FL18-36), the responsible party (FL38), the line
descriptions (FL43), prior authorization (FL63), remarks (FL80) and the rest.
"""

import json

from pydantic import ConfigDict, Field

from intake.config import ground_truth_path
from intake.schema import PersonName, Text, _Base

# =============================================================================
# 1. Small building blocks
# =============================================================================


class StreetAddress(_Base):
    """An address on the UB-04: one street line (the form has room for no other), city, state, ZIP."""

    line1: Text = Field(description="Street address or PO box.")
    city: Text = Field(description="City.")
    state: Text = Field(description="2-letter state code.")
    zip: Text = Field(description="ZIP code, kept as text (e.g. '02139').")


class Diagnosis(_Base):
    code: Text = Field(description="ICD-10-CM code with its decimal point, e.g. 'S01.81XA'.")
    poa: Text = Field(description="Present on admission: Y, N, U, W, or None when blank.")


class Procedure(_Base):
    code: Text = Field(description="ICD-10-PCS procedure code, e.g. '0FT44ZZ'.")
    date: Text = Field(description="Date of the procedure, YYYY-MM-DD.")


class Physician(_Base):
    npi: Text = Field(description="10-digit NPI.")
    last: Text = Field(description="Last name.")
    first: Text = Field(description="First name.")


class OtherPhysician(_Base):
    qualifier: Text = Field(description="Provider type, e.g. DN referring, ZZ other operating.")
    npi: Text = Field(description="10-digit NPI.")
    last: Text = Field(description="Last name.")
    first: Text = Field(description="First name.")


# =============================================================================
# 2. The parts of the claim
# =============================================================================


class BillingProvider(_Base):
    name: Text = Field(description="FL1, first line.")
    address: StreetAddress = Field(description="FL1, the address lines.")
    phone: Text = Field(description="FL1 phone, as (AAA) NNN-NNNN.")
    npi: Text = Field(description="FL56, the billing provider's NPI.")


class StatementPeriod(_Base):
    # "from" is a Python keyword, so the field is called from_ in code and
    # "from" in the answer key and in every dump (serialize_by_alias).
    model_config = ConfigDict(serialize_by_alias=True, validate_by_name=True)

    from_: Text = Field(alias="from", description="FL6 FROM, YYYY-MM-DD.")
    through: Text = Field(description="FL6 THROUGH, YYYY-MM-DD.")


class Patient(_Base):
    name: PersonName = Field(description="FL8b.")
    address: StreetAddress = Field(description="FL9 a-d.")
    date_of_birth: Text = Field(description="FL10, YYYY-MM-DD.")
    sex: Text = Field(description="FL11, a letter such as M, F or U.")


class Admission(_Base):
    date: Text = Field(description="FL12 admission or start of care date, YYYY-MM-DD.")
    hour: Text = Field(description="FL13 admission hour, 00-23, as text.")
    type: Text = Field(description="FL14 priority (type) of admission or visit, e.g. '1' emergency.")
    point_of_origin: Text = Field(description="FL15 point of origin (source) of the admission or visit.")


class ValueCode(_Base):
    code: Text = Field(description="FL39-41 value code, e.g. '80' covered days.")
    amount: float | None = Field(description="The amount next to the code.")


class ServiceLine(_Base):
    line_number: int = Field(description="1-based, counting across pages: page 2 line 1 is line 23.")
    revenue_code: Text = Field(description="FL42, 4 digits as text, e.g. '0450'.")
    hcpcs: Text = Field(description="FL44 HCPCS or CPT code, without its modifiers.")
    modifiers: list[str] = Field(description="FL44 modifiers after the code, in printed order.")
    rate: float | None = Field(description="FL44 accommodation rate, printed instead of a code.")
    service_date: Text = Field(description="FL45, YYYY-MM-DD.")
    units: float | None = Field(description="FL46 service units.")
    total_charges: float | None = Field(description="FL47.")
    non_covered_charges: float | None = Field(description="FL48.")


class Payer(_Base):
    name: Text = Field(description="FL50 payer name.")
    health_plan_id: Text = Field(description="FL51.")
    prior_payments: float | None = Field(description="FL54.")


class Insured(_Base):
    name: PersonName | None = Field(description="FL58.")
    relationship_code: Text = Field(description="FL59 patient's relationship to the insured, e.g. '18' self.")
    unique_id: Text = Field(description="FL60 insured's unique ID (member ID).")
    group_name: Text = Field(description="FL61.")
    group_number: Text = Field(description="FL62.")


# =============================================================================
# 3. The whole claim
# =============================================================================


class Ub04Claim(_Base):
    """The fields this agent reads from one UB-04 claim (all pages together), in form order."""

    billing_provider: BillingProvider
    patient_control_number: Text = Field(description="FL3a, the hospital's account number for this bill.")
    medical_record_number: Text = Field(description="FL3b.")
    type_of_bill: Text = Field(description="FL4, 4 digits as text, e.g. '0111'.")
    federal_tax_id: Text = Field(description="FL5, as printed, e.g. '26-8780500'.")
    statement_period: StatementPeriod
    patient: Patient
    admission: Admission
    discharge_hour: Text = Field(description="FL16, 00-23, as text.")
    patient_discharge_status: Text = Field(description="FL17, 2 digits as text, e.g. '01' home.")
    value_codes: list[ValueCode] = Field(description="FL39-41, in reading order (39a, 40a, 41a, 39b, ...).")
    service_lines: list[ServiceLine] = Field(description="FL42-48, every line on every page, in order.")
    total_charges: float | None = Field(description="FL47 line 23 TOTALS, on the last page.")
    total_non_covered_charges: float | None = Field(description="FL48 line 23 TOTALS, on the last page.")
    payers: list[Payer] = Field(description="FL50-54 rows A, B, C that are filled.")
    insureds: list[Insured] = Field(description="FL58-62 rows A, B, C that are filled.")
    principal_diagnosis: Diagnosis = Field(description="FL67.")
    other_diagnoses: list[Diagnosis] = Field(description="FL67 A-Q, in order.")
    admitting_diagnosis: Text = Field(description="FL69, ICD-10-CM with its decimal point.")
    pps_code: Text = Field(description="FL71, e.g. the MS-DRG of an inpatient stay.")
    principal_procedure: Procedure | None = Field(description="FL74. None if blank.")
    other_procedures: list[Procedure] = Field(description="FL74 a-e, in order.")
    attending_provider: Physician | None = Field(description="FL76. None if blank.")
    operating_provider: Physician | None = Field(description="FL77. None if blank.")
    other_providers: list[OtherPhysician] = Field(description="FL78-79, the filled rows.")


# =============================================================================
# 4. Reading the answer key into the same shape
# =============================================================================


def load_ub04_answer_key(claim_id: str) -> Ub04Claim:
    """The answer key of one UB-04 claim, cut down to the fields this agent reads (see schema.load_answer_key)."""
    fields = json.loads(ground_truth_path(claim_id).read_text())["fields"]
    if fields["form_type"] != "UB-04":
        raise ValueError(f"{claim_id} is a {fields['form_type']}, not a UB-04")
    return Ub04Claim.model_validate(fields)
