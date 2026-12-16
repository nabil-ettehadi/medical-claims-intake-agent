"""Building block 6a for the UB-04: where each box sits on a UB-04 (CMS-1450) form.

Like form_layout.py for the CMS-1500: the UB-04 is a standard form, so every
form locator (FL) is always in the same place, and we keep a template of the
box positions, measured once from the form. Step 6 cuts a close-up of a
flagged box out of the page with it (crops.py, the same code as for the
CMS-1500), and Step 7 reads the typed text of a digital claim by position
with the zones of section 3.

Coordinates are PDF points (72 points = 1 inch) from the TOP-LEFT corner of a
US Letter page (612 x 792 points). A test (tests/test_reread_ub04.py) checks
that every printed value of the digital dev UB-04 claims lies inside its box.

Each region is the box as drawn, with its printed FL number and label, which
tell the LLM model which box is meant when a crop also shows its neighbours.
Small boxes that sit side by side in one row (FL10 to FL17) share one region:
a crop of one of them would show the others anyway.
"""

from intake.form_layout import Region, zone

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


# =============================================================================
# 3. Inside the boxes: where each typed value starts
# =============================================================================
# Used by the text-layer reading (Step 7, verify_ub04.py), which reads the
# typed text of a digital PDF by position, as form_layout.py section 3 does for
# the CMS-1500. A zone says where a typed value STARTS (the first character, on
# its baseline): a long value may run past the zone's right edge, and an amount
# printed against the right edge of its column starts inside the column too.
# Keys are the fields of the raw schema (raw_schema_ub04.py). The header boxes
# are read on the first page (every page repeats them).

HEADER_ZONES = {
    # FL1: four typed lines, 10 points apart
    "billing_provider_name": zone(18, 23, 200, 33),
    "billing_provider_street": zone(18, 33, 200, 43),
    "billing_provider_city_state_zip": zone(18, 43, 200, 53),
    "billing_provider_phone": zone(18, 53, 200, 63),
    "patient_control_number": BOXES["3a"],
    "medical_record_number": BOXES["3b"],
    "type_of_bill": BOXES["4"],
    "federal_tax_id": BOXES["5"],
    "statement_from": zone(444, 46, 502, 66),      # FL6, left of the line between FROM and THROUGH
    "statement_through": zone(502, 46, 560, 66),
    "patient_name": zone(18, 78, 250, 92),         # FL8 line b (line a holds the patient ID)
    "patient_street": zone(250, 66, 594, 78),      # FL9 line a
    "patient_city": zone(250, 78, 450, 92),        # FL9 b
    "patient_state": zone(450, 78, 480, 92),       # FL9 c
    "patient_zip": zone(480, 78, 550, 92),         # FL9 d (e, at its right, is not used)
    # FL10 to FL17: one cell each, side by side (the condition codes FL18-28 start at x 222)
    "patient_date_of_birth": zone(18, 96, 70, 114),
    "patient_sex": zone(70, 96, 88, 114),
    "admission_date": zone(88, 96, 132, 114),
    "admission_hour": zone(132, 96, 148, 114),
    "admission_type": zone(148, 96, 166, 114),
    "admission_point_of_origin": zone(166, 96, 184, 114),
    "discharge_hour": zone(184, 96, 202, 114),
    "patient_discharge_status": zone(202, 96, 222, 114),
    "billing_provider_npi": BOXES["56"],
    "admitting_diagnosis": BOXES["69"],            # FL70, at its right, is another box
    "pps_code": BOXES["71"],
}


def _value_code_slot(k: int) -> dict:
    """FL39 to FL41, slot k in reading order (39a, 40a, 41a, 39b, ...): CODE, then AMOUNT in dollars
    and cents on either side of the dotted line."""
    row, col = divmod(k, 3)
    x, top = 288 + col * 102, 154 + row * 11.5
    return {"code": zone(x, top, x + 22, top + 11.5), "amount_dollars": zone(x + 22, top, x + 86, top + 11.5),
            "amount_cents": zone(x + 86, top, x + 102, top + 11.5)}


def _payer_row(row: int) -> dict:
    """FL50 to FL55, row A, B or C (FL52, FL53 and FL55 are not read)."""
    top = 466.8 + row * 11
    return {"name": zone(18, top, 190, top + 11), "health_plan_id": zone(190, top, 276, top + 11),
            "prior_payments_dollars": zone(316, top, 374, top + 11),
            "prior_payments_cents": zone(374, top, 390, top + 11)}


def _insured_row(row: int) -> dict:
    """FL58 to FL62, row A, B or C."""
    top = 510.8 + row * 11
    return {"name": zone(18, top, 198, top + 11), "relationship_code": zone(198, top, 222, top + 11),
            "unique_id": zone(222, top, 352, top + 11), "group_name": zone(352, top, 482, top + 11),
            "group_number": zone(482, top, 594, top + 11)}


DIAGNOSIS_SLOT_WIDTH = (540 - 32) / 9


def _diagnosis_slot(i: int) -> dict:
    """FL67, slot i: 0 is the principal diagnosis (labelled 67), then A to H on the first row and I to
    Q on the second. The present-on-admission letter sits in a small box at the slot's right."""
    row, col = divmod(i, 9)
    x, top, w = 32 + col * DIAGNOSIS_SLOT_WIDTH, 590.8 + row * 12, DIAGNOSIS_SLOT_WIDTH
    return {"code": zone(x, top, x + w - 9, top + 12), "poa": zone(x + w - 9, top, x + w, top + 12)}


def _procedure_slot(i: int) -> dict:
    """FL74, slot i: 0 is the principal procedure, then a to e; three slots a row."""
    row, col = divmod(i, 3)
    x, top = 18 + col * 98, 634.8 + row * 24
    return {"code": zone(x, top, x + 58, top + 24), "date": zone(x + 58, top, x + 98, top + 24)}


def _physician_row(i: int) -> dict:
    """FL76 to FL79, row i (76 ATTENDING, 77 OPERATING, 78 and 79 OTHER): the qualifier (78 and 79
    only) and the NPI on the top line, LAST and FIRST on the bottom line."""
    top = 634.8 + i * 18
    return {"qualifier": zone(364, top, 380, top + 9), "npi": zone(380, top, 594, top + 9),
            "last": zone(336, top + 9, 470, top + 18), "first": zone(470, top + 9, 594, top + 18)}


VALUE_CODE_SLOTS = [_value_code_slot(k) for k in range(12)]
PAYER_ROWS = [_payer_row(row) for row in range(3)]
INSURED_ROWS = [_insured_row(row) for row in range(3)]
DIAGNOSIS_SLOTS = [_diagnosis_slot(i) for i in range(18)]
PROCEDURE_SLOTS = [_procedure_slot(i) for i in range(6)]
PHYSICIAN_ROWS = [_physician_row(i) for i in range(4)]

# The service-line table: row r of a page (0 to 21 the service lines, 22 the TOTALS line)
ROW_TOP, ROW_H = LINES_TOP + 10, 10.6  # under the column headers
TOTALS_ROW = LINES_PER_PAGE
LINE_CELLS = {  # raw field -> the column's left and right edge (FL43 DESCRIPTION is not read)
    "revenue_code": (18, 50),
    "hcpcs_rate": (222, 314),
    "service_date": (314, 360),
    "units": (360, 410),
    "total_dollars": (410, 468),        # FL47, left of the dotted line
    "total_cents": (468, 482),
    "non_covered_dollars": (482, 540),  # FL48, left of the dotted line
    "non_covered_cents": (540, 554),
}


def line_cell(field: str, row: int) -> Region:
    """Where a typed value of the service-line table starts, in row `row` of a page."""
    x0, x1 = LINE_CELLS[field]
    top = ROW_TOP + row * ROW_H
    return zone(x0, top, x1, top + ROW_H)
