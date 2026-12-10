"""Building block 3a: the RAW schema, what the LLM model returns.

Step 2's schema (schema.py, `Cms1500Claim`) is the FINAL output: clean,
normalized values in the answer key's formats (1963-11-16, E11.65, 171.00).
We decided (option B) that the LLM model should not do those conversions.
It only READS the form and copies each value exactly as printed; Python code
(normalize.py) converts afterwards. So the LLM model gets this second schema:

    PDF --(LLM model reads)--> RawCms1500Claim --(normalize.py)--> Cms1500Claim
                                "11 16 1963"                        "1963-11-16"
                                "E1165"                             "E11.65"
                                "171" + "00"                        171.0

Why two schemas instead of one: each has one job. The raw schema is about
READING (what is on the paper), the final schema is about MEANING (what the
value is). When something is wrong, we can tell which side made the mistake:
the raw value shows whether the LLM model misread the box, and the code
shows whether the conversion was wrong.

How the raw schema differs from the final one:
  - Every value is plain text, written as it appears. A blank box is "".
    There is no null anywhere, so this schema has ZERO union-type fields
    (the API allows 16), and the LLM model never has to choose between ""
    and null.
  - Where the form prints parts in separate places, we ask for the parts:
    money is printed as dollars | cents in two columns, so we ask for two
    fields. Where the form prints one string that WE split (a name as
    "LAST, FIRST, MI", an address line as "BOISE ID 83709"), we ask for the
    whole string and split it in code.
  - Checkboxes stay a choice from fixed options: deciding WHICH box is
    marked is reading, not converting, so there is nothing for code to do.
  - No line numbers: code numbers the service lines 1, 2, 3, ... in order.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# =============================================================================
# 1. Shared wording and the base class
# =============================================================================

AS_PRINTED = 'Copy exactly as printed, keeping spaces. Empty string "" if blank.'
DATE_AS_PRINTED = (
    'Date exactly as printed, keeping the spaces, e.g. "02 19 26" or "11 16 1963". '
    'Empty string "" if blank.'
)
CITY_STATE_ZIP = 'The city, state and ZIP line exactly as printed, e.g. "BOISE ID 83709".'


class _Raw(BaseModel):
    # Forbid fields we didn't define, so a typo in a test fails loudly.
    model_config = ConfigDict(extra="forbid")


# =============================================================================
# 2. Address blocks
# =============================================================================


class RawAddressBlock(_Raw):
    """An address typed as lines: the carrier block, box 32, box 33."""

    line1: str = Field(description=f"First street or PO box line. {AS_PRINTED}")
    line2: str = Field(
        description='Second street line, only if the block has two street lines; otherwise "".'
    )
    city_state_zip: str = Field(description=CITY_STATE_ZIP)


class RawPatientAddress(_Raw):
    """Box 5 has separate sub-boxes for street, city, state and ZIP."""

    street: str = Field(description=f"Box 5 street line. {AS_PRINTED}")
    city: str = Field(description=f"Box 5 CITY. {AS_PRINTED}")
    state: str = Field(description=f"Box 5 STATE. {AS_PRINTED}")
    zip: str = Field(description=f"Box 5 ZIP CODE. {AS_PRINTED}")


# =============================================================================
# 3. The parts of the claim
# =============================================================================


class RawPayer(_Raw):
    name: str = Field(description=f"Insurance company name, first line of the carrier block (top right). {AS_PRINTED}")
    address: RawAddressBlock = Field(
        description='The address lines under the payer name. Ignore any "PAGE x OF y" text.'
    )


class RawPatient(_Raw):
    name: str = Field(description=f'Box 2, printed as "LAST, FIRST, MI". {AS_PRINTED}')
    date_of_birth: str = Field(description=f"Box 3 birth date. {DATE_AS_PRINTED}")
    sex: Literal["M", "F", ""] = Field(description='Box 3: the checked box. "" if none.')
    address: RawPatientAddress
    relationship_to_insured: Literal["self", "spouse", "child", "other", ""] = Field(
        description='Box 6: the checked box. "" if none is checked.'
    )
    account_number: str = Field(description=f"Box 26. {AS_PRINTED}")


class RawInsured(_Raw):
    id: str = Field(description=f"Box 1a, insured's ID number. {AS_PRINTED}")
    name: str = Field(description=f'Box 4, printed as "LAST, FIRST, MI". {AS_PRINTED}')
    date_of_birth: str = Field(description=f"Box 11a date of birth. {DATE_AS_PRINTED}")
    sex: Literal["M", "F", ""] = Field(description='Box 11a: the checked box. "" if none.')
    policy_group_or_feca_number: str = Field(description=f"Box 11. {AS_PRINTED}")
    insurance_plan_name: str = Field(description=f"Box 11c. {AS_PRINTED}")


class RawReferringProvider(_Raw):
    """Box 17. If box 17 is blank, every field is ""."""

    qualifier: Literal["DN", "DK", "DQ", ""] = Field(
        description='The 2-letter qualifier printed before the name in box 17. "" if blank.'
    )
    name: str = Field(description=f"Box 17 name after the qualifier. {AS_PRINTED}")
    npi: str = Field(description=f"Box 17b NPI. {AS_PRINTED}")


class RawFederalTaxId(_Raw):
    number: str = Field(description=f"Box 25 number. {AS_PRINTED}")
    type: Literal["SSN", "EIN", ""] = Field(description='Box 25: the checked box. "" if none.')


class RawServiceFacility(_Raw):
    """Box 32. If box 32 is blank, every field is ""."""

    name: str = Field(description=f"Box 32 first line (facility name). {AS_PRINTED}")
    address: RawAddressBlock = Field(description='Box 32 address lines (all "" if blank).')
    npi: str = Field(description=f"Box 32a NPI. {AS_PRINTED}")


class RawBillingProvider(_Raw):
    phone: str = Field(
        description=f'Phone printed in the box 33 header, after "PH #", e.g. "(208) 5550131". {AS_PRINTED}'
    )
    name: str = Field(description=f"Box 33 first line (provider name). {AS_PRINTED}")
    address: RawAddressBlock = Field(description="Box 33 address lines.")
    npi: str = Field(description=f"Box 33a NPI. {AS_PRINTED}")


class RawServiceLine(_Raw):
    """One filled row of box 24."""

    date_from: str = Field(description=f"24A From date. {DATE_AS_PRINTED}")
    date_to: str = Field(description=f"24A To date. {DATE_AS_PRINTED}")
    place_of_service: str = Field(description=f"24B. {AS_PRINTED}")
    procedure_code: str = Field(description=f"24D CPT/HCPCS code. {AS_PRINTED}")
    modifiers: list[str] = Field(
        description="24D MODIFIER columns, left to right, one item per filled column. [] if none."
    )
    diagnosis_pointers: str = Field(description=f'24E letters, e.g. "A" or "AB". {AS_PRINTED}')
    charge_dollars: str = Field(description=f"24F dollars column (left of the dotted line). {AS_PRINTED}")
    charge_cents: str = Field(description=f"24F cents column (right of the dotted line). {AS_PRINTED}")
    units: str = Field(description=f"24G days or units. {AS_PRINTED}")
    rendering_provider_npi: str = Field(description=f"24J NPI. {AS_PRINTED}")


# =============================================================================
# 4. The whole claim, as printed
# =============================================================================


class RawCms1500Claim(_Raw):
    """Every v1 core value of one CMS-1500 claim, copied as printed (all pages)."""

    payer: RawPayer
    insurance_type: Literal[
        "MEDICARE", "MEDICAID", "TRICARE", "CHAMPVA", "GROUP HEALTH PLAN", "FECA BLK LUNG", "OTHER", ""
    ] = Field(description='Box 1: the checked box. "" if none.')
    insured: RawInsured
    patient: RawPatient
    diagnosis_codes: list[str] = Field(
        description="Box 21 codes in slot order A, B, C, ..., skipping blank slots, each copied "
        "exactly as printed (no decimal point is printed; do not add one)."
    )
    service_lines: list[RawServiceLine] = Field(
        description="Every filled row of box 24, on every page, top to bottom, page by page."
    )
    referring_provider: RawReferringProvider
    federal_tax_id: RawFederalTaxId
    service_facility: RawServiceFacility
    billing_provider: RawBillingProvider
    total_charge_dollars: str = Field(
        description='Box 28 dollars column. On multi-page claims use the LAST page '
        '(earlier pages print "CONTINUED"). "" if blank.'
    )
    total_charge_cents: str = Field(description='Box 28 cents column, from the same page. "" if blank.')
    amount_paid_dollars: str = Field(description='Box 29 dollars column. "" if blank.')
    amount_paid_cents: str = Field(description='Box 29 cents column. "" if blank.')
