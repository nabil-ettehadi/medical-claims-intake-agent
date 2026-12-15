"""Building block 6a: where each box sits on a CMS-1500 (02/12) form.

The CMS-1500 is a standard form: every box is always in the same place. So,
like any forms-processing system, we keep a template of the box positions,
measured once from the form. Step 6 uses it to cut a close-up of a flagged
box out of the page (crops.py).

Coordinates are PDF points (72 points = 1 inch) from the TOP-LEFT corner of
a US Letter page (612 x 792 points), the way you read a form. A test
(tests/test_reread.py) checks that every printed value of the dev claims
lies inside its box.

Each region is the box as drawn on the form, including its printed label
("1a. INSURED'S I.D. NUMBER"). The label matters: on a scan the page can be
tilted and shifted, so the crop gets a margin and may show part of the
neighbouring boxes. The label tells the LLM model which box is meant.
"""

from dataclasses import dataclass

PAGE_W, PAGE_H = 612.0, 792.0  # US Letter, in points
LINES_PER_PAGE = 6             # box 24 has 6 service-line rows per page


@dataclass(frozen=True)
class Region:
    name: str      # how the LLM model is told which box to read
    x0: float      # left edge, points from the left of the page
    top: float     # top edge, points from the top of the page
    x1: float      # right edge
    bottom: float  # bottom edge


# =============================================================================
# 1. The boxes outside box 24 (printed on every page)
# =============================================================================

BOXES = {
    "carrier": Region("the carrier block at the top right of the form: the payer's name and address "
                      "(it has no box number)", 330, 12, 590, 58),
    "1": Region("box 1 (insurance type checkboxes: MEDICARE, MEDICAID, TRICARE, CHAMPVA, "
                "GROUP HEALTH PLAN, FECA BLK LUNG, OTHER)", 22, 96, 372, 118),
    "1a": Region("box 1a (INSURED'S I.D. NUMBER)", 372, 96, 590, 118),
    "2": Region("box 2 (PATIENT'S NAME)", 22, 118, 232, 140),
    "3": Region("box 3 (PATIENT'S BIRTH DATE and SEX)", 232, 118, 372, 140),
    "4": Region("box 4 (INSURED'S NAME)", 372, 118, 590, 140),
    "5": Region("box 5 (PATIENT'S ADDRESS: street, CITY, STATE, ZIP CODE)", 22, 140, 232, 206),
    "6": Region("box 6 (PATIENT RELATIONSHIP TO INSURED)", 232, 140, 372, 162),
    "11": Region("box 11 (INSURED'S POLICY GROUP OR FECA NUMBER)", 372, 206, 590, 228),
    "11a": Region("box 11a (INSURED'S DATE OF BIRTH and SEX, in the right column)", 372, 228, 590, 250),
    "11c": Region("box 11c (INSURANCE PLAN NAME OR PROGRAM NAME, in the right column)", 372, 272, 590, 294),
    "17": Region("box 17 (NAME OF REFERRING PROVIDER) with 17b (NPI)", 22, 368, 372, 390),
    "21": Region("box 21 (DIAGNOSIS OR NATURE OF ILLNESS OR INJURY, slots A. to L.)", 22, 412, 372, 456),
    "25": Region("box 25 (FEDERAL TAX I.D. NUMBER, with SSN and EIN checkboxes)", 22, 624, 170, 646),
    "26": Region("box 26 (PATIENT'S ACCOUNT NO.)", 170, 624, 290, 646),
    "28": Region("box 28 (TOTAL CHARGE)", 372, 624, 460, 646),
    "29": Region("box 29 (AMOUNT PAID)", 460, 624, 540, 646),
    "32": Region("box 32 (SERVICE FACILITY LOCATION INFORMATION) with 32a (NPI)", 190, 646, 372, 700),
    "33": Region("box 33 (BILLING PROVIDER INFO & PH #) with 33a (NPI)", 372, 646, 590, 700),
}

# Box 28 and 29 are printed on the last page only (earlier pages say CONTINUED).
LAST_PAGE_BOXES = {"28", "29"}

# =============================================================================
# 2. Box 24: one column at a time, header and all 6 rows
# =============================================================================
# Rows are only 1/3 inch apart, less than a scan may shift the page, so a
# crop of one row could show the wrong row. Instead a crop is one COLUMN,
# from the column header down through all 6 rows, and the LLM model reads
# the column top to bottom: the position in its answer is the row.

BOX24_TOP, BOX24_BOTTOM = 456, 624  # the column headers, then 6 rows of 24 points

BOX24_COLUMNS = {  # field -> (column label, left, right)
    "date_from": ("24A DATE(S) OF SERVICE, From", 22, 70),
    "date_to": ("24A DATE(S) OF SERVICE, To", 70, 118),
    "place_of_service": ("24B PLACE OF SERVICE", 118, 136),
    "procedure_code": ("24D CPT/HCPCS", 152, 196),
    "modifiers": ("24D MODIFIER", 196, 248),
    "diagnosis_pointers": ("24E DIAGNOSIS POINTER", 248, 284),
    "charges": ("24F $ CHARGES", 284, 350),
    "units": ("24G DAYS OR UNITS", 350, 376),
    "rendering_provider_npi": ("24J RENDERING PROVIDER ID. #", 416, 590),
}


def box24_column(field: str) -> Region:
    label, x0, x1 = BOX24_COLUMNS[field]
    return Region(f"column {label} of box 24", x0, BOX24_TOP, x1, BOX24_BOTTOM)
