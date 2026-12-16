"""The RAW schemas of a UB-04: what the LLM model returns, every value as printed.

    PDF --(LLM model, 2 calls)--> RawUb04Header + RawUb04Lines --(code converts)--> Ub04Claim (schema_ub04.py)
                                  "090926"                                          "2026-09-09"
                                  "S0181XA"                                         "S01.81XA"
                                  "38" + "88"                                       38.88
                                  "9928325"                                         hcpcs "99283", modifiers ["25"]

The same rules as the CMS-1500's raw schema (raw_schema.py, see there why):
  - Every value is plain text, copied as printed; a blank box is "". There
    is no null anywhere, so these schemas have no union-type fields at all.
  - Money is asked as its two printed columns, dollars and cents.
  - What the form prints in one piece is asked in one piece and split by
    code: a name "LAST, FIRST, MI", a line "DETROIT MI 48202", and FL44,
    where a HCPCS code and its modifiers are printed run together.
  - No line numbers: code numbers the service lines in order.

Two differences, both forced by the size of the UB-04:

  1. Two schemas, two calls. Before the LLM model writes, the API compiles the
     schema into a grammar that holds its output to the schema, and it
     refuses a grammar above an internal size limit ("The compiled grammar is
     too large"). One schema with every v1 value of the UB-04 is above it, in
     every shape we tried. So the claim is read twice: once for the header
     boxes (RawUb04Header) and once for the service lines and their totals
     (RawUb04Lines). The two calls ask for different values, so no value is
     asked twice.
  2. Flat. Nested objects and $ref links make the grammar much larger than
     the same values side by side, so each part of the form is a set of
     prefixed fields (billing_provider_name, not billing_provider.name), and
     api_schema() writes each list's item object in place of its $ref. Only
     the items of a list are objects.

Class docstrings and field descriptions are part of the schemas the LLM model
reads, so they are written as instructions to it.
"""

import copy

from anthropic import transform_schema
from pydantic import BaseModel, ConfigDict, Field

# =============================================================================
# 1. Shared wording and the base class
# =============================================================================

AS_PRINTED = 'Copy exactly as printed, keeping spaces. Empty string "" if blank.'
DATE_AS_PRINTED = (
    'Date exactly as printed, e.g. "021926" (MMDDYY) or "11161963" (MMDDYYYY). Empty string "" if blank.'
)
DOLLARS = 'Dollars column (left of the dotted line). Empty string "" if blank.'
CENTS = 'Cents column (right of the dotted line). Empty string "" if blank.'
ICD_AS_PRINTED = (
    'Code exactly as printed; no decimal point is printed, do not add one. Empty string "" if blank.'
)


class _Raw(BaseModel):
    # Forbid fields we didn't define, so a typo in a test fails loudly.
    model_config = ConfigDict(extra="forbid")


# =============================================================================
# 2. The items of the lists (the only objects inside a raw UB-04)
# =============================================================================


class RawValueCode(_Raw):
    """One filled value code box (FL39 to FL41): CODE and AMOUNT."""

    code: str = Field(description=f"Value code (CODE column). {AS_PRINTED}")
    amount_dollars: str = Field(description=f"AMOUNT, {DOLLARS}")
    amount_cents: str = Field(description=f"AMOUNT, {CENTS}")


class RawPayer(_Raw):
    """One filled payer row (A, B or C) of FL50 to FL55."""

    name: str = Field(description=f"FL50 payer name. {AS_PRINTED}")
    health_plan_id: str = Field(description=f"FL51 health plan ID. {AS_PRINTED}")
    prior_payments_dollars: str = Field(description=f"FL54 prior payments, {DOLLARS}")
    prior_payments_cents: str = Field(description=f"FL54 prior payments, {CENTS}")


class RawInsured(_Raw):
    """One filled insured row (A, B or C) of FL58 to FL62."""

    name: str = Field(description=f'FL58 insured\'s name, printed as "LAST, FIRST, MI". {AS_PRINTED}')
    relationship_code: str = Field(description=f"FL59 patient's relationship (P. REL). {AS_PRINTED}")
    unique_id: str = Field(description=f"FL60 insured's unique ID. {AS_PRINTED}")
    group_name: str = Field(description=f"FL61 group name. {AS_PRINTED}")
    group_number: str = Field(description=f"FL62 insurance group number. {AS_PRINTED}")


class RawDiagnosis(_Raw):
    """One filled diagnosis slot of FL67 A to Q: the code, and the present-on-admission letter in the
    small box at its right."""

    code: str = Field(description=ICD_AS_PRINTED)
    poa: str = Field(description=f"The letter in the small box at the right of the slot. {AS_PRINTED}")


class RawProcedure(_Raw):
    """One filled OTHER PROCEDURE box of FL74 a to e: CODE and DATE."""

    code: str = Field(description=f"CODE. {AS_PRINTED}")
    date: str = Field(description=f"DATE. {DATE_AS_PRINTED}")


class RawOtherPhysician(_Raw):
    """A filled OTHER physician row (FL78 or FL79)."""

    qualifier: str = Field(description=f"The 2-character code in the small box before the NPI. {AS_PRINTED}")
    npi: str = Field(description=f"NPI. {AS_PRINTED}")
    last: str = Field(description=f"LAST name. {AS_PRINTED}")
    first: str = Field(description=f"FIRST name. {AS_PRINTED}")


class RawServiceLine(_Raw):
    """One filled service line (lines 1 to 22 of a page)."""

    revenue_code: str = Field(description=f"FL42 revenue code. {AS_PRINTED}")
    hcpcs_rate: str = Field(
        description="FL44 (HCPCS / RATE / HIPPS CODE): everything printed there, as one string, "
        f'e.g. "9928325" (a code with its modifiers run together) or "2162.00" (a rate). {AS_PRINTED}'
    )
    service_date: str = Field(description=f"FL45 service date. {DATE_AS_PRINTED}")
    units: str = Field(description=f"FL46 service units. {AS_PRINTED}")
    total_dollars: str = Field(description=f"FL47 total charges, {DOLLARS}")
    total_cents: str = Field(description=f"FL47 total charges, {CENTS}")
    non_covered_dollars: str = Field(description=f"FL48 non-covered charges, {DOLLARS}")
    non_covered_cents: str = Field(description=f"FL48 non-covered charges, {CENTS}")


# =============================================================================
# 3. Call 1: the header boxes
# =============================================================================


class RawUb04Header(_Raw):
    """Every box of one UB-04 claim except the service lines (FL42 to FL48), copied as printed. Every
    page repeats the same header boxes."""

    billing_provider_name: str = Field(description=f"FL1 first line (provider name). {AS_PRINTED}")
    billing_provider_street: str = Field(description=f"FL1 second line (street or PO box). {AS_PRINTED}")
    billing_provider_city_state_zip: str = Field(
        description=f'FL1 third line, the city, state and ZIP, e.g. "DETROIT MI 48202". {AS_PRINTED}'
    )
    billing_provider_phone: str = Field(description=f"FL1 fourth line (phone). {AS_PRINTED}")
    patient_control_number: str = Field(description=f"FL3a PAT. CNTL #. {AS_PRINTED}")
    medical_record_number: str = Field(description=f"FL3b MED. REC. #. {AS_PRINTED}")
    type_of_bill: str = Field(description=f"FL4 type of bill. {AS_PRINTED}")
    federal_tax_id: str = Field(description=f"FL5 federal tax number. {AS_PRINTED}")
    statement_from: str = Field(description=f"FL6 statement covers period, FROM. {DATE_AS_PRINTED}")
    statement_through: str = Field(description=f"FL6 statement covers period, THROUGH. {DATE_AS_PRINTED}")
    patient_name: str = Field(description=f'FL8b patient name, printed as "LAST, FIRST, MI". {AS_PRINTED}')
    patient_street: str = Field(description=f"FL9a patient address, street line. {AS_PRINTED}")
    patient_city: str = Field(description=f"FL9b patient address, city. {AS_PRINTED}")
    patient_state: str = Field(description=f"FL9c patient address, state. {AS_PRINTED}")
    patient_zip: str = Field(description=f"FL9d patient address, ZIP code. {AS_PRINTED}")
    patient_date_of_birth: str = Field(description=f"FL10 birth date. {DATE_AS_PRINTED}")
    patient_sex: str = Field(description=f"FL11 sex. {AS_PRINTED}")
    admission_date: str = Field(description=f"FL12 admission date. {DATE_AS_PRINTED}")
    admission_hour: str = Field(description=f"FL13 admission hour (HR). {AS_PRINTED}")
    admission_type: str = Field(description=f"FL14 admission type. {AS_PRINTED}")
    admission_point_of_origin: str = Field(description=f"FL15 admission source (SRC). {AS_PRINTED}")
    discharge_hour: str = Field(description=f"FL16 discharge hour (DHR). {AS_PRINTED}")
    patient_discharge_status: str = Field(description=f"FL17 patient discharge status (STAT). {AS_PRINTED}")
    value_codes: list[RawValueCode] = Field(
        description="FL39 to FL41: every filled code and amount pair, in reading order: row a from left "
        "to right (39a, 40a, 41a), then row b, and so on. [] if none."
    )
    payers: list[RawPayer] = Field(description="FL50 to FL55 rows A, B, C: one item per filled row, in order.")
    billing_provider_npi: str = Field(description=f'FL56 NPI, printed next to the "56 NPI" label. {AS_PRINTED}')
    insureds: list[RawInsured] = Field(description="FL58 to FL62 rows A, B, C: one item per filled row, in order.")
    principal_diagnosis_code: str = Field(
        description=f"FL67, the first diagnosis slot (labelled 67): the code. {ICD_AS_PRINTED}"
    )
    principal_diagnosis_poa: str = Field(
        description=f"FL67, the first diagnosis slot: the letter in the small box at its right. {AS_PRINTED}"
    )
    other_diagnoses: list[RawDiagnosis] = Field(
        description="FL67 slots A to Q in order (A to H on the first row, after 67; I to Q on the "
        "second row), skipping blank slots. [] if none."
    )
    admitting_diagnosis: str = Field(description=f"FL69 ADMIT DX. {ICD_AS_PRINTED}")
    pps_code: str = Field(description=f"FL71 PPS CODE. {AS_PRINTED}")
    principal_procedure_code: str = Field(description=f"FL74 PRINCIPAL PROCEDURE, CODE. {AS_PRINTED}")
    principal_procedure_date: str = Field(description=f"FL74 PRINCIPAL PROCEDURE, DATE. {DATE_AS_PRINTED}")
    other_procedures: list[RawProcedure] = Field(
        description="FL74 a to e OTHER PROCEDURE boxes in order, skipping blank boxes. [] if none."
    )
    attending_npi: str = Field(description=f"FL76 ATTENDING, NPI. {AS_PRINTED}")
    attending_last: str = Field(description=f"FL76 ATTENDING, LAST name. {AS_PRINTED}")
    attending_first: str = Field(description=f"FL76 ATTENDING, FIRST name. {AS_PRINTED}")
    operating_npi: str = Field(description=f"FL77 OPERATING, NPI. {AS_PRINTED}")
    operating_last: str = Field(description=f"FL77 OPERATING, LAST name. {AS_PRINTED}")
    operating_first: str = Field(description=f"FL77 OPERATING, FIRST name. {AS_PRINTED}")
    other_providers: list[RawOtherPhysician] = Field(
        description="FL78 and FL79 OTHER: one item per filled row, in order. [] if none."
    )


# =============================================================================
# 4. Call 2: the service lines
# =============================================================================


class RawUb04Lines(_Raw):
    """The service lines of one UB-04 claim (FL42 to FL48) on every page, and the totals on line 23
    of the last page, copied as printed."""

    service_lines: list[RawServiceLine] = Field(
        description="Every filled service line (lines 1 to 22 of FL42 to FL48), on every page, top to "
        "bottom, page by page. Line 23 (PAGE, CREATION DATE, TOTALS) is not a service line."
    )
    total_dollars: str = Field(
        description=f"FL47 on line 23 (TOTALS) of the LAST page; earlier pages leave it blank. {DOLLARS}"
    )
    total_cents: str = Field(description=f"FL47 on line 23 (TOTALS) of the last page. {CENTS}")
    total_non_covered_dollars: str = Field(description=f"FL48 on line 23 (TOTALS) of the last page. {DOLLARS}")
    total_non_covered_cents: str = Field(description=f"FL48 on line 23 (TOTALS) of the last page. {CENTS}")


class RawUb04Claim(_Raw):
    """Both replies of one claim, kept together by the extractor. Python side only: never sent."""

    header: RawUb04Header
    lines: RawUb04Lines


# =============================================================================
# 5. The schemas as the API receives them
# =============================================================================


def api_schema(model: type[_Raw]) -> dict:
    """The JSON schema the API receives for `model`.

    transform_schema() is what the SDK applies before sending (it adds
    "additionalProperties": false everywhere). Pydantic writes each list's item
    object once, under $defs, and points to it with a $ref; here each $ref is
    replaced by a copy of that object, which keeps the compiled grammar small.
    """
    schema = transform_schema(model)
    defs = schema.pop("$defs", {})

    def in_place(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return in_place(copy.deepcopy(defs[node["$ref"].removeprefix("#/$defs/")]))
            return {key: in_place(value) for key, value in node.items()}
        if isinstance(node, list):
            return [in_place(value) for value in node]
        return node

    return in_place(schema)
