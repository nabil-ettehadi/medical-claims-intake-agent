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


# =============================================================================
# 3. Inside the boxes: where each typed value and each checkbox sits
# =============================================================================
# Used by the text-layer check (Step 7), which reads the typed text of a
# digital PDF by position. A zone says where a typed value STARTS (its first
# character), so a long value may run past the zone's right edge.


def zone(x0: float, top: float, x1: float, bottom: float) -> Region:
    return Region("", x0, top, x1, bottom)


# Single values: raw-schema field -> zone (boxes 1a, 2, 4, 11, 11c and 26 hold one value each)
VALUE_ZONES = {
    ("insured", "id"): BOXES["1a"],
    ("insured", "name"): BOXES["4"],
    ("insured", "policy_group_or_feca_number"): BOXES["11"],
    ("insured", "date_of_birth"): zone(372, 228, 510, 250),        # box 11a, left of the SEX boxes
    ("insured", "insurance_plan_name"): BOXES["11c"],
    ("patient", "name"): BOXES["2"],
    ("patient", "date_of_birth"): zone(232, 118, 318, 140),        # box 3, left of the SEX boxes
    ("patient", "address", "street"): zone(22, 140, 232, 162),     # box 5, first row
    ("patient", "address", "city"): zone(22, 162, 195, 184),       # box 5, CITY
    ("patient", "address", "state"): zone(195, 162, 232, 184),     # box 5, STATE
    ("patient", "address", "zip"): zone(22, 184, 110, 206),        # box 5, ZIP CODE (TELEPHONE is right of it)
    ("patient", "account_number"): BOXES["26"],
    ("referring_provider", "qualifier"): zone(22, 368, 40, 390),   # box 17, before the name
    ("referring_provider", "name"): zone(40, 368, 232, 390),
    ("referring_provider", "npi"): zone(232, 368, 372, 390),       # 17b
    ("federal_tax_id", "number"): zone(22, 624, 122, 646),         # box 25, left of the SSN/EIN boxes
}

# Address blocks: typed lines, top to bottom (name, street, [second street], city state ZIP)
BLOCKS = {
    "payer": BOXES["carrier"],
    "service_facility": zone(190, 646, 372, 688),   # box 32, above 32a/32b
    "billing_provider": zone(372, 656, 590, 688),   # box 33, below the phone line, above 33a/33b
}
BILLING_PHONE = zone(372, 646, 590, 656)            # box 33 header line ("PH #")
FACILITY_NPI = zone(190, 688, 275, 700)             # 32a
BILLING_NPI = zone(372, 688, 462, 700)              # 33a

# Money: dollars left of the dotted line, cents right of it (last page only)
MONEY_ZONES = {
    "total_charge": (zone(372, 624, 440, 646), zone(440, 624, 460, 646)),   # box 28
    "amount_paid": (zone(460, 624, 522, 646), zone(522, 624, 540, 646)),    # box 29
}

# Box 21: 12 slots A-L in 3 rows of 4; a code starts right of its slot letter
DIAGNOSIS_SLOTS = [zone(36 + (i % 4) * 87, 428 + (i // 4) * 9.5, 110 + (i % 4) * 87, 434 + (i // 4) * 9.5)
                   for i in range(12)]

# Box 24: each row is a shaded band (supplemental information) and, under it,
# the line itself; only the line is read.
ROW_TOP, ROW_H, SHADED_H = 480, 24, 10
CHARGE_CENTS_X = 336  # the dotted line in 24F


def box24_cell(field: str, row: int) -> Region:
    _, x0, x1 = BOX24_COLUMNS[field]
    top = ROW_TOP + row * ROW_H
    return zone(x0, top + SHADED_H, x1, top + ROW_H)


# Checkboxes: box -> option -> the square's top-left corner, and its size.
# A checked box holds a typed "X".
CHECKBOXES = {
    "1": ({"MEDICARE": (26, 106), "MEDICAID": (74, 106), "TRICARE": (122, 106), "CHAMPVA": (168, 106),
           "GROUP HEALTH PLAN": (214, 106), "FECA BLK LUNG": (272, 106), "OTHER": (322, 106)}, 6.0),
    "3": ({"M": (320, 130), "F": (350, 130)}, 6.0),
    "6": ({"self": (252, 153), "spouse": (286, 153), "child": (318, 153), "other": (350, 153)}, 5.5),
    "11a": ({"M": (512, 239), "F": (552, 239)}, 6.0),
    "25": ({"SSN": (124, 632), "EIN": (142, 632)}, 5.5),
}
