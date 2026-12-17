"""Building block 2: the output schema (the "contract") for a CMS-1500 claim.

This file answers one question: what exactly should the extractor give back?
It is written as Pydantic models (Python classes that describe data), and
those models do three jobs at once:

  1. They tell CLAUDE what to produce. The SDK turns them into a JSON schema
     and sends it with the request ("structured outputs"); the API then
     guarantees the reply has exactly this shape. The `description=` texts
     below are part of that schema, so they are instructions to the model:
     write them as carefully as a prompt.
  2. They VALIDATE what comes back (right types, no missing fields).
  3. They read the ANSWER KEY. Field names and nesting copy
     data/ground_truth/*.json `fields`, so Step 4 can compare our output to
     the answer key path by path (e.g. `patient.name.last`).

Scope (v1): the core fields only. Who the patient and insured are, who
pays, why (diagnoses), what was done, where/when/by whom, how much, and the
service lines. Other boxes come later, once v1 works.

Design rules, each with a reason:

  A. Shape, not correctness. The schema checks types and structure, never
     whether a value is valid. The extractor records what is PRINTED, and
     real claims are sometimes printed wrong (an NPI with a bad check digit,
     a deleted ICD-10 code, a missing member ID). If the schema rejected
     those, the model would be forced to "fix" them. Catching them is the
     job of the checks (Step 5) and of Project 2.
  B. Every box may be blank, and blank is an answer we record. In Python a
     blank box is None (like the answer key). Claude, however, writes an
     empty string "" for a blank box, and we turn "" into None when we read
     its reply. Why the detour: the API compiles our schema into a grammar
     that constrains Claude's output, and it allows at most 16 fields of the
     "this OR null" kind (a "union type") per request. Our schema has
     about 50 boxes that can be blank, so "" keeps it under the limit.
     Only 7 fields stay real unions: the 4 money/number fields and the 3
     boxes that can be blank as a whole (insured name, box 17, box 32).
  C. No defaults: every field is required. The model must give an answer
     for every box, even if the answer is "blank". Otherwise a field it
     skipped and a box that was really empty would look the same.

Codes and IDs are strings, not numbers: place of service "02" would become 2,
and ZIP "02139" would become 2139.
"""

import json
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, WithJsonSchema

from intake.config import ground_truth_path

# =============================================================================
# 1. Field types for "a box that may be blank" (design rule B)
# =============================================================================


def _blank_to_none(value):
    """Claude writes "" for a blank box; Python stores None."""
    return None if value == "" else value


# Annotated[type, extras...] attaches extra behavior to a type:
#   str | None            -> what Python stores (None = blank box)
#   BeforeValidator(...)  -> runs first on the incoming value: "" becomes None
#   WithJsonSchema(...)   -> what Claude is shown: a plain string, no union
Text = Annotated[str | None, BeforeValidator(_blank_to_none), WithJsonSchema({"type": "string"})]


def Choice(*options: str):
    """A checkbox group: one of `options`, or blank.

    Literal[...] means "only these values". This is about shape, not
    correctness: the form physically offers only these boxes, so any other
    value would be a misread. Claude may also answer "" (nothing checked).
    """
    return Annotated[
        Literal[options] | None,
        BeforeValidator(_blank_to_none),
        WithJsonSchema({"type": "string", "enum": [*options, ""]}),
    ]


# Reused descriptions, so the same rule is worded the same way everywhere.
BLANK = 'Empty string "" if the box is blank.'
DATE = f"Date as YYYY-MM-DD. The form prints MM DD YY or MM DD YYYY; 2-digit years are 20YY. {BLANK}"
PHONE = f"Phone as (AAA) NNN-NNNN; the form prints (AAA) NNNNNNN. {BLANK}"
NPI = f"10-digit NPI exactly as printed, even if it looks invalid. {BLANK}"

# =============================================================================
# 2. A shared base class
# =============================================================================


class _Base(BaseModel):
    # When we read an answer key, it has many more fields than v1 extracts.
    # extra="ignore" quietly drops the ones not listed here. (What Claude sees
    # is stricter: the SDK marks every object "additionalProperties: false".)
    model_config = ConfigDict(extra="ignore")


# =============================================================================
# 3. Small building blocks used in several places
# =============================================================================


class PersonName(_Base):
    """A name printed as LAST SUFFIX, FIRST, MI (e.g. SMITH JR, JOHN, A)."""

    last: Text = Field(description=f"Last name, without the suffix. {BLANK}")
    first: Text = Field(description=f"First name. {BLANK}")
    middle_initial: Text = Field(description=f"Middle initial, one letter. {BLANK}")
    suffix: Text = Field(description=f"Suffix such as JR, SR, II, III. {BLANK}")


class Address(_Base):
    line1: Text = Field(description=f"Street address or PO box, as printed. {BLANK}")
    line2: Text = Field(description=f"Second address line. {BLANK}")
    city: Text = Field(description=f"City. {BLANK}")
    state: Text = Field(description=f"2-letter state code. {BLANK}")
    zip: Text = Field(description=f"ZIP code as printed, kept as text (e.g. '02139'). {BLANK}")


# =============================================================================
# 4. Who pays: the carrier block (top right) and box 1
# =============================================================================


class Payer(_Base):
    name: Text = Field(description=f"Insurance company name from the carrier block, top right. {BLANK}")
    address: Address = Field(description="Claim mailing address from the carrier block.")


InsuranceType = Choice(
    "MEDICARE", "MEDICAID", "TRICARE", "CHAMPVA", "GROUP HEALTH PLAN", "FECA BLK LUNG", "OTHER"
)

# =============================================================================
# 5. Who: the patient and the insured (boxes 1a-11c)
# =============================================================================


class Patient(_Base):
    name: PersonName = Field(description="Box 2, printed LAST, FIRST, MI.")
    date_of_birth: Text = Field(description=f"Box 3 birth date. {DATE}")
    sex: Choice("M", "F") = Field(description=f"Box 3: the checked box, M or F. {BLANK}")
    address: Address = Field(description="Box 5.")
    relationship_to_insured: Choice("self", "spouse", "child", "other") = Field(
        description=f"Box 6: the checked box. {BLANK}"
    )
    account_number: Text = Field(description=f"Box 26, patient's account number. {BLANK}")


class Insured(_Base):
    id: Text = Field(description=f"Box 1a, insured's ID (member ID), as printed. {BLANK}")
    name: PersonName | None = Field(
        description="Box 4, printed LAST, FIRST, MI. null if box 4 is blank "
        "(it is left blank when Original Medicare is primary)."
    )
    date_of_birth: Text = Field(description=f"Box 11a. {DATE}")
    sex: Choice("M", "F") = Field(description=f"Box 11a: the checked box. {BLANK}")
    policy_group_or_feca_number: Text = Field(
        description=f"Box 11, as printed (Original Medicare claims print NONE). {BLANK}"
    )
    insurance_plan_name: Text = Field(description=f"Box 11c. {BLANK}")


# =============================================================================
# 6. By whom and where: providers (boxes 17, 25, 32, 33)
# =============================================================================


class ReferringProvider(_Base):
    qualifier: Choice("DN", "DK", "DQ") = Field(
        description=f"Qualifier printed before the name in box 17: DN referring, "
        f"DK ordering, DQ supervising. {BLANK}"
    )
    name: Text = Field(description=f"Box 17 name as printed, e.g. 'JUAN YOUNG MD'. {BLANK}")
    npi: Text = Field(description=f"Box 17b. {NPI}")


class FederalTaxId(_Base):
    number: Text = Field(description=f"Box 25 number as printed, digits only. {BLANK}")
    type: Choice("SSN", "EIN") = Field(description=f"Box 25: the checked box. {BLANK}")


class ServiceFacility(_Base):
    name: Text = Field(description=f"Box 32, first line. {BLANK}")
    address: Address = Field(description="Box 32, the address lines.")
    npi: Text = Field(description=f"Box 32a. {NPI}")


class BillingProvider(_Base):
    name: Text = Field(description=f"Box 33, first line. {BLANK}")
    address: Address = Field(description="Box 33, the address lines.")
    phone: Text = Field(description=f"Box 33 phone, printed after 'PH #'. {PHONE}")
    npi: Text = Field(description=f"Box 33a. {NPI}")


# =============================================================================
# 7. What was done, when, and for how much: the service lines (box 24)
# =============================================================================


class ServiceLine(_Base):
    line_number: int = Field(
        description="1-based line number counting across pages: page 1 has rows 1-6, "
        "page 2 row 1 is line 7, and so on. Only rows with a service count."
    )
    date_from: Text = Field(description=f"24A 'From' date. {DATE}")
    date_to: Text = Field(description=f"24A 'To' date. {DATE}")
    place_of_service: Text = Field(description=f"24B, 2-digit code as text, e.g. '11' or '02'. {BLANK}")
    procedure_code: Text = Field(description=f"24D CPT/HCPCS code, as printed. {BLANK}")
    modifiers: list[str] = Field(
        description="24D modifiers in printed order, e.g. ['GP'] or ['RT', '59']. Empty list if none."
    )
    diagnosis_pointers: list[str] = Field(
        description="24E letters as separate items: 'AB' -> ['A', 'B']. Empty list if blank."
    )
    # Numbers keep a real "number OR null" type (one of the 7 unions).
    charges: float | None = Field(
        description="24F charge as a number. Dollars and cents are printed in separate "
        "columns: '171 | 00' -> 171.00. null if blank."
    )
    units: float | None = Field(description="24G days or units, as a number. null if blank.")
    rendering_provider_npi: Text = Field(description=f"24J. {NPI}")


# =============================================================================
# 8. The whole claim
# =============================================================================


class Cms1500Claim(_Base):
    """The fields this agent reads from one CMS-1500 claim (all pages together)."""

    payer: Payer
    insurance_type: InsuranceType = Field(description=f"Box 1: the checked box. {BLANK}")
    insured: Insured
    patient: Patient
    diagnosis_codes: list[str] = Field(
        description="Box 21 ICD-10-CM codes in order A, B, C, ... (skip blank slots). "
        "Codes are printed without the decimal point; add it after the 3rd character "
        "when the code is longer than 3 characters: E1165 -> E11.65, I10 -> I10. "
        "Record each code as printed even if it looks invalid."
    )
    service_lines: list[ServiceLine] = Field(
        description="Every filled row of box 24, on all pages, in order."
    )
    referring_provider: ReferringProvider | None = Field(description="Box 17. null if blank.")
    federal_tax_id: FederalTaxId = Field(description="Box 25.")
    service_facility: ServiceFacility | None = Field(description="Box 32. null if blank.")
    billing_provider: BillingProvider = Field(description="Box 33.")
    total_charge: float | None = Field(
        description="Box 28 total charge as a number. On multi-page claims it is printed "
        "on the last page only (earlier pages say CONTINUED). null if blank."
    )
    amount_paid: float | None = Field(description="Box 29 amount paid. null if blank.")


# =============================================================================
# 9. Reading the answer key into the same shape
# =============================================================================


def load_answer_key(claim_id: str) -> Cms1500Claim:
    """The answer key of one claim, cut down to the fields this agent reads.

    Because of extra="ignore", validating the full answer key against
    Cms1500Claim keeps exactly the fields this schema has. So "what the
    extractor should return" and "what we grade against" come from the
    same class and can never drift apart.
    """
    fields = json.loads(ground_truth_path(claim_id).read_text())["fields"]
    if fields["form_type"] != "CMS-1500":
        raise ValueError(f"{claim_id} is a {fields['form_type']}, not a CMS-1500")
    return Cms1500Claim.model_validate(fields)
