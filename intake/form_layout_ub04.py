"""Building block 6a for the UB-04: where each box sits on a UB-04 (CMS-1450) form.

Like form_layout.py for the CMS-1500: the UB-04 is a standard form, so every
form locator (FL) is always in the same place, and we keep a template of the
box positions, measured once from the form. Step 6 cuts a close-up of a
flagged box out of the page with it (crops.py, the same code as for the
CMS-1500).

Coordinates are PDF points (72 points = 1 inch) from the TOP-LEFT corner of a
US Letter page (612 x 792 points). A test (tests/test_reread_ub04.py) checks
that every printed value of the digital dev UB-04 claims lies inside its box.

Each region is the box as drawn, with its printed FL number and label, which
tell the LLM model which box is meant when a crop also shows its neighbours.
Small boxes that sit side by side in one row (FL10 to FL17) share one region:
a crop of one of them would show the others anyway.
"""

from intake.form_layout import Region

LINES_PER_PAGE = 22  # service lines 1 to 22 on every page; line 23 holds PAGE n OF m and the TOTALS

# =============================================================================
# 1. The boxes outside the service lines (printed on every page)
# =============================================================================

BOXES = {
    "1": Region("box 1 (billing provider: name, street, city state ZIP, phone; top left)", 18, 18, 200, 66),
    "3a": Region("box 3a (PAT. CNTL #)", 382, 18, 540, 32),
    "3b": Region("box 3b (MED. REC. #)", 382, 32, 540, 46),
    "4": Region("box 4 (TYPE OF BILL)", 540, 18, 594, 46),
    "5": Region("box 5 (FED. TAX NO.)", 382, 46, 444, 66),
    "6": Region("box 6 (STATEMENT COVERS PERIOD, FROM and THROUGH)", 444, 46, 560, 66),
    "8": Region("box 8 (PATIENT NAME, line b)", 18, 66, 250, 92),
    "9": Region("box 9 (PATIENT ADDRESS: a street, b city, c state, d ZIP)", 250, 66, 594, 92),
    "10-17": Region("boxes 10 to 17 (10 BIRTHDATE, 11 SEX, ADMISSION 12 DATE, 13 HR, 14 TYPE, 15 SRC, "
                    "16 DHR, 17 STAT)", 18, 92, 222, 114),
    "39-41": Region("boxes 39 to 41 (VALUE CODES: CODE and AMOUNT, rows a to d)", 282, 144, 594, 200),
    "50-55": Region("boxes 50 to 55 (payer rows A, B, C: 50 PAYER NAME, 51 HEALTH PLAN ID, 54 PRIOR PAYMENTS)",
                    10, 457.8, 464, 499.8),
    "56": Region('box 56 (NPI, printed next to the "56 NPI" label)', 464, 457.8, 594, 466.8),
    "58-62": Region("boxes 58 to 62 (insured rows A, B, C: 58 INSURED'S NAME, 59 P. REL, 60 INSURED'S "
                    "UNIQUE ID, 61 GROUP NAME, 62 INSURANCE GROUP NO.)", 10, 501.8, 594, 543.8),
    "66-67": Region("boxes 66 and 67 (66 DX; 67 the principal diagnosis slot, then slots A to Q, each with a "
                    "small present-on-admission box at its right)", 18, 590.8, 540, 614.8),
    "69": Region("box 69 (ADMIT DX)", 18, 616.8, 90, 632.8),
    "71": Region("box 71 (PPS CODE)", 270, 616.8, 324, 632.8),
    "74": Region("box 74 (74 PRINCIPAL PROCEDURE and a. to e. OTHER PROCEDURE: CODE and DATE)",
                 18, 634.8, 312, 682.8),
    "76": Region("box 76 (ATTENDING: NPI, LAST, FIRST)", 336, 634.8, 594, 652.8),
    "77": Region("box 77 (OPERATING: NPI, LAST, FIRST)", 336, 652.8, 594, 670.8),
    "78": Region("box 78 (OTHER: qualifier, NPI, LAST, FIRST)", 336, 670.8, 594, 688.8),
    "79": Region("box 79 (OTHER: qualifier, NPI, LAST, FIRST)", 336, 688.8, 594, 706.8),
}

# =============================================================================
# 2. The service lines: the whole table, one page at a time
# =============================================================================
# The rows are only 10.6 points apart (0.15 inch), about as much as a scan may
# shift the page, so a crop of one row, or of one column without the row
# numbers, could show the wrong row. Instead a crop is the whole table of a
# page: the column headers (FL42 to FL49), the 22 numbered service lines and
# line 23 (PAGE n OF m, CREATION DATE, TOTALS), with the row numbers printed
# at the left edge. The LLM model gives each answer with its row number.

LINES_TOP, LINES_BOTTOM = 202, 212 + 23 * 10.6  # the column headers, then 23 rows of 10.6 points
LINES = Region("the service-line table (boxes 42 to 49, with the row numbers 1 to 23 at its left edge)",
               6, LINES_TOP, 594, LINES_BOTTOM)

LINE_COLUMNS = {  # raw field -> the column, as printed in its header
    "revenue_code": "42 REV. CD.",
    "hcpcs_rate": "44 HCPCS / RATE / HIPPS CODE",
    "service_date": "45 SERV. DATE",
    "units": "46 SERV. UNITS",
    "total": "47 TOTAL CHARGES",
    "non_covered": "48 NON-COVERED CHARGES",
}


def region(box: str) -> Region:
    """The region of a box key ("lines" is the service-line table)."""
    return LINES if box == "lines" else BOXES[box]
