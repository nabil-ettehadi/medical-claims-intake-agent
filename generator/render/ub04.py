"""Render a UB-04 (CMS-1450) institutional claim as a PDF.

The layout follows the NUBC UB-04 form locator (FL) numbering and relative
positions. 22 service lines fit on a page; line 23 carries the page number,
creation date and (on the last page only) the totals - which is how
multi-page UB-04 claims are printed in practice.
"""

from reportlab.pdfgen.canvas import Canvas

from .common import (SHADE, Sheet, fmt_mmddyy, fmt_mmddyyyy, name_lfm, nodot, phone_parts,
                     split_money, PAGE_H)

X0, X1 = 18, 594
LINES_PER_PAGE = 22
LH = 10.6           # service line height
FS = 7.2            # data font size


def _b(top, h):
    return top + h - 2.6


def _money_cell(s, x_sep, base, amount, size=FS):
    d, c = split_money(amount)
    s.text_right(x_sep - 1.5, base, d, size=size)
    s.text(x_sep + 1.5, base, c, size=size)


def _hcpcs_text(line):
    if line["hcpcs"]:
        return line["hcpcs"] + "".join(line["modifiers"])
    if line["rate"] is not None:
        return f"{line['rate']:.2f}"
    return None


def draw_page(c, f, page_lines, page_no, n_pages, is_last):
    s = Sheet(c)
    bp = f["billing_provider"]

    # --------------------------------------------------------------- FL1-FL7
    t = 18
    s.box(X0, t, 182, 48, "1")
    s.text_fit(X0 + 8, t + 10, bp["name"], 172, size=FS)
    s.text_fit(X0 + 8, t + 20, bp["address"]["line1"], 172, size=FS)
    s.text(X0 + 8, t + 30, f"{bp['address']['city']} {bp['address']['state']} {bp['address']['zip']}", size=FS)
    s.text(X0 + 8, t + 40, bp["phone"], size=FS)
    s.box(200, t, 182, 48, "2")
    pt = f["pay_to_provider"]
    if pt:
        s.text(208, t + 10, pt["name"], size=FS)
    s.box(382, t, 158, 14, "3a PAT.")
    s.label(383, t + 7, "CNTL #", size=4.2)
    s.text(410, _b(t, 14), f["patient_control_number"], size=FS)
    s.box(382, t + 14, 158, 14, "b. MED.")
    s.label(383, t + 21, "REC. #", size=4.2)
    s.text(410, _b(t + 14, 14), f["medical_record_number"], size=FS)
    s.box(540, t, X1 - 540, 28, "4 TYPE")
    s.label(541, t + 7, "OF BILL", size=4.2)
    s.text(552, _b(t, 28), f["type_of_bill"], size=FS + 0.5)
    s.box(382, t + 28, 62, 20, "5 FED. TAX NO.")
    s.text(385, _b(t + 28, 20), f["federal_tax_id"], size=FS)
    s.box(444, t + 28, 116, 20, "6     STATEMENT COVERS PERIOD")
    s.label(452, t + 34, "FROM", size=4.2)
    s.label(512, t + 34, "THROUGH", size=4.2)
    s.vline(502, t + 34, t + 48, width=0.3)
    sp = f["statement_period"]
    s.text(450, _b(t + 28, 20), fmt_mmddyy(sp["from"], sep=""), size=FS)
    s.text(510, _b(t + 28, 20), fmt_mmddyy(sp["through"], sep=""), size=FS)
    s.box(560, t + 28, X1 - 560, 20, "7")

    # --------------------------------------------------------------- FL8-FL9
    t = 66
    pat = f["patient"]
    s.box(X0, t, 232, 12, "8 PATIENT NAME      a")
    s.text(X0 + 78, _b(t, 12), pat["id"], size=FS)
    s.box(X0, t + 12, 232, 14, "b")
    s.text_fit(X0 + 8, _b(t + 12, 14), name_lfm(pat["name"]), 222, size=FS)
    pa = pat["address"]
    s.box(250, t, X1 - 250, 12, "9 PATIENT ADDRESS      a")
    s.text_fit(330, _b(t, 12), pa["line1"], X1 - 334, size=FS)
    s.box(250, t + 12, 200, 14, "b")
    s.text(258, _b(t + 12, 14), pa["city"], size=FS)
    s.box(450, t + 12, 30, 14, "c")
    s.text(458, _b(t + 12, 14), pa["state"], size=FS)
    s.box(480, t + 12, 70, 14, "d")
    s.text(488, _b(t + 12, 14), pa["zip"], size=FS)
    s.box(550, t + 12, X1 - 550, 14, "e")

    # --------------------------------------------------------------- FL10-FL30
    t = 92
    h = 22
    adm = f["admission"]
    cells = [(X0, 52, "10 BIRTHDATE", fmt_mmddyyyy(pat["date_of_birth"], sep="")),
             (70, 18, "11 SEX", pat["sex"]),
             (88, 44, "12 DATE", fmt_mmddyy(adm["date"], sep="")),
             (132, 16, "13 HR", adm["hour"]),
             (148, 18, "14 TYPE", adm["type"]),
             (166, 18, "15 SRC", adm["point_of_origin"]),
             (184, 18, "16 DHR", f["discharge_hour"]),
             (202, 20, "17 STAT", f["patient_discharge_status"])]
    s.label(92, t + 0.1, "ADMISSION", size=3.8)
    for x, w, lab, val in cells:
        s.box(x, t + 4, w, h - 4)
        s.label(x + 1, t + 5, lab, size=3.8)
        s.text(x + 2, _b(t + 4, h - 4), val, size=FS)
    s.label(300, t + 0.1, "CONDITION CODES", size=3.8)
    cc = f["condition_codes"]
    for i in range(11):
        x = 222 + i * 24
        s.box(x, t + 4, 24, h - 4)
        s.label(x + 1, t + 5, str(18 + i), size=3.8)
        if i < len(cc):
            s.text(x + 5, _b(t + 4, h - 4), cc[i], size=FS)
    s.box(486, t + 4, 36, h - 4)
    s.label(487, t + 5, "29 ACDT STATE", size=3.6)
    s.text(496, _b(t + 4, h - 4), f["accident_state"], size=FS)
    s.box(522, t + 4, X1 - 522, h - 4, "30", size=3.8)

    # --------------------------------------------------------------- FL31-FL37
    t = 114
    occ = f["occurrence_codes"]
    for i in range(4):
        x = X0 + i * 66
        s.box(x, t, 66, 8)
        s.label(x + 1, t + 1, f"{31 + i}  OCCURRENCE", size=3.8)
        s.label(x + 3, t + 4.5, "CODE", size=3.0)
        s.label(x + 28, t + 4.5, "DATE", size=3.0)
        for row in range(2):
            rt = t + 8 + row * 11
            s.rect(x, rt, 22, 11)
            s.rect(x + 22, rt, 44, 11)
            k = i + row * 4
            if k < len(occ):
                s.text(x + 4, _b(rt, 11), occ[k]["code"], size=FS)
                s.text(x + 25, _b(rt, 11), fmt_mmddyy(occ[k]["date"], sep=""), size=FS)
    for i in range(2):
        x = 282 + i * 92
        s.box(x, t, 92, 8)
        s.label(x + 1, t + 1, f"{35 + i}  OCCURRENCE SPAN", size=3.8)
        s.label(x + 3, t + 4.5, "CODE          FROM               THROUGH", size=3.0)
        for row in range(2):
            rt = t + 8 + row * 11
            s.rect(x, rt, 22, 11)
            s.rect(x + 22, rt, 35, 11)
            s.rect(x + 57, rt, 35, 11)
    s.box(466, t, X1 - 466, 30, "37")

    # --------------------------------------------------------------- FL38-FL41
    t = 144
    s.box(X0, t, 270, 56, "38")
    rp = f["responsible_party"]
    if rp:
        s.text_fit(X0 + 10, t + 12, name_lfm(rp["name"]), 255, size=FS)
        s.text(X0 + 10, t + 22, rp["address"]["line1"], size=FS)
        s.text(X0 + 10, t + 32, f"{rp['address']['city']} {rp['address']['state']} {rp['address']['zip']}", size=FS)
    vc = f["value_codes"]
    for col in range(3):
        x = 288 + col * 102
        s.box(x, t, 102, 10)
        s.label(x + 1, t + 1, f"{39 + col}  VALUE CODES", size=3.8)
        s.label(x + 3, t + 5.5, "CODE", size=3.0)
        s.label(x + 50, t + 5.5, "AMOUNT", size=3.0)
        for row in range(4):
            rt = t + 10 + row * 11.5
            if col == 0:
                s.label(x - 6, rt + 2, "abcd"[row], size=4)
            s.rect(x, rt, 22, 11.5)
            s.rect(x + 22, rt, 80, 11.5)
            s.vline(x + 86, rt, rt + 11.5, width=0.3, dash=(1, 1))
            k = row * 3 + col
            if k < len(vc):
                s.text(x + 5, _b(rt, 11.5), vc[k]["code"], size=FS)
                _money_cell(s, x + 86, _b(rt, 11.5), vc[k]["amount"])

    # --------------------------------------------------------------- FL42-FL49 lines
    t = 202
    cols = [(X0, 32, "42 REV. CD."), (50, 172, "43 DESCRIPTION"), (222, 92, "44 HCPCS / RATE / HIPPS CODE"),
            (314, 46, "45 SERV. DATE"), (360, 50, "46 SERV. UNITS"), (410, 72, "47 TOTAL CHARGES"),
            (482, 72, "48 NON-COVERED CHARGES"), (554, X1 - 554, "49")]
    for x, w, lab in cols:
        s.box(x, t, w, 10, lab, size=4.0)
    t += 10
    for i in range(LINES_PER_PAGE + 1):
        lt = t + i * LH
        fill = SHADE if i % 2 == 1 else None
        for x, w, _ in cols:
            s.rect(x, lt, w, LH, fill=fill, width=0.35)
        s.vline(468, lt, lt + LH, width=0.3, dash=(1, 1))
        s.vline(540, lt, lt + LH, width=0.3, dash=(1, 1))
        s.label(X0 - 9, lt + 3, str(i + 1), size=5, bold=True)
        b = _b(lt, LH)
        if i < LINES_PER_PAGE and i < len(page_lines):
            ln = page_lines[i]
            s.text(X0 + 3, b, ln["revenue_code"], size=FS)
            # FL43: Medicaid drug lines carry the NDC ("N4" + NDC + unit + quantity)
            desc = f"{ln['supplemental_info']} {ln['description']}" if ln["supplemental_info"] else ln["description"]
            s.text_fit(53, b, desc, 166, size=FS)
            s.text(225, b, _hcpcs_text(ln), size=FS)
            s.text(317, b, fmt_mmddyy(ln["service_date"], sep=""), size=FS)
            s.text_right(406, b, f"{ln['units']:g}", size=FS)
            _money_cell(s, 468, b, ln["total_charges"])
            if ln["non_covered_charges"]:
                _money_cell(s, 540, b, ln["non_covered_charges"])
        if i == LINES_PER_PAGE:   # line 23
            s.text(X0 + 3, b, "0001", size=FS)
            s.label(53, lt + 3, "PAGE", size=4.5)
            s.text(72, b, str(page_no), size=FS)
            s.label(84, lt + 3, "OF", size=4.5)
            s.text(96, b, str(n_pages), size=FS)
            s.label(225, lt + 3, "CREATION DATE", size=4.5)
            s.text(317, b, fmt_mmddyy(f["creation_date"], sep=""), size=FS)
            s.label(362, lt + 3, "TOTALS", size=4.5, bold=True)
            if is_last:
                _money_cell(s, 468, b, f["total_charges"])
                if f["total_non_covered_charges"]:
                    _money_cell(s, 540, b, f["total_non_covered_charges"])

    # --------------------------------------------------------------- FL50-FL57
    t += (LINES_PER_PAGE + 1) * LH + 2
    pcols = [(X0, 172, "50 PAYER NAME"), (190, 86, "51 HEALTH PLAN ID"), (276, 20, "52 REL"),
             (296, 20, "53 ASG"), (316, 74, "54 PRIOR PAYMENTS"), (390, 74, "55 EST. AMOUNT DUE"),
             (464, X1 - 464, "56 NPI")]
    for x, w, lab in pcols:
        s.box(x, t, w, 9, lab, size=3.4 if w < 30 else 3.6)
    s.text(490, _b(t, 9) + 0.6, bp["npi"], size=FS)        # FL56 NPI sits in the header row
    s.label(277.5, t + 4.6, "INFO", size=3.2)
    s.label(297.5, t + 4.6, "BEN.", size=3.2)
    payers = f["payers"]
    for row in range(3):
        rt = t + 9 + row * 11
        s.label(X0 - 7, rt + 3, "ABC"[row], size=5, bold=True)
        for x, w, _ in pcols:
            s.rect(x, rt, w, 11, width=0.35)
        s.vline(374, rt, rt + 11, width=0.3, dash=(1, 1))
        s.vline(448, rt, rt + 11, width=0.3, dash=(1, 1))
        s.label(466, rt + 1.5, ["57", "OTHER", "PRV ID"][row], size=3.6)   # FL57 A-C (not used)
        if row < len(payers):
            p = payers[row]
            s.text_fit(X0 + 3, _b(rt, 11), p["name"], 168, size=FS)
            s.text(193, _b(rt, 11), p["health_plan_id"], size=FS)
            s.text(282, _b(rt, 11), p["release_of_information"], size=FS)
            s.text(302, _b(rt, 11), p["assignment_of_benefits"], size=FS)
            if p["prior_payments"] is not None:
                _money_cell(s, 374, _b(rt, 11), p["prior_payments"])
            if p["estimated_amount_due"] is not None:
                _money_cell(s, 448, _b(rt, 11), p["estimated_amount_due"])

    # --------------------------------------------------------------- FL58-FL62
    t += 9 + 33 + 2
    icols = [(X0, 180, "58 INSURED'S NAME"), (198, 24, "59 P. REL"), (222, 130, "60 INSURED'S UNIQUE ID"),
             (352, 130, "61 GROUP NAME"), (482, X1 - 482, "62 INSURANCE GROUP NO.")]
    for x, w, lab in icols:
        s.box(x, t, w, 9, lab, size=3.6)
    ins = f["insureds"]
    for row in range(3):
        rt = t + 9 + row * 11
        s.label(X0 - 7, rt + 3, "ABC"[row], size=5, bold=True)
        for x, w, _ in icols:
            s.rect(x, rt, w, 11, width=0.35)
        if row < len(ins):
            r = ins[row]
            s.text_fit(X0 + 3, _b(rt, 11), name_lfm(r["name"]), 176, size=FS)
            s.text(203, _b(rt, 11), r["relationship_code"], size=FS)
            s.text(225, _b(rt, 11), r["unique_id"], size=FS)
            s.text_fit(355, _b(rt, 11), r["group_name"], 125, size=FS)
            s.text(485, _b(rt, 11), r["group_number"], size=FS)

    # --------------------------------------------------------------- FL63-FL65
    t += 9 + 33 + 2
    acols = [(X0, 180, "63 TREATMENT AUTHORIZATION CODES"), (198, 170, "64 DOCUMENT CONTROL NUMBER"),
             (368, X1 - 368, "65 EMPLOYER NAME")]
    for x, w, lab in acols:
        s.box(x, t, w, 9, lab, size=3.6)
    for row in range(3):
        rt = t + 9 + row * 11
        for x, w, _ in acols:
            s.rect(x, rt, w, 11, width=0.35)
        if row < len(f["treatment_authorization_codes"]):
            s.text(X0 + 3, _b(rt, 11), f["treatment_authorization_codes"][row], size=FS)
        if row == 0:
            s.text(201, _b(rt, 11), f["document_control_number"], size=FS)
        if row < len(f["employer_names"]):
            s.text_fit(371, _b(rt, 11), f["employer_names"][row], X1 - 374, size=FS)

    # --------------------------------------------------------------- FL66-FL68 diagnoses
    t += 9 + 33 + 3
    s.box(X0, t, 14, 24)
    s.label(X0 + 1, t + 1, "66", size=3.6)
    s.label(X0 + 1, t + 5, "DX", size=3.6)
    s.text(X0 + 4, t + 20, f["dx_version_qualifier"], size=FS)
    dx = [f["principal_diagnosis"]] + f["other_diagnoses"]
    labels = ["67"] + list("ABCDEFGH") + list("IJKLMNOPQ")
    w = (540 - 32) / 9
    for i in range(18):
        row, col = divmod(i, 9)
        x = 32 + col * w
        rt = t + row * 12
        s.rect(x, rt, w, 12, width=0.35)
        s.vline(x + w - 9, rt + 4, rt + 12, width=0.3, dash=(1, 1))
        s.label(x + 1, rt + 0.8, labels[i], size=3.6)
        if i < len(dx):
            s.text(x + 6, _b(rt, 12), nodot(dx[i]["code"]), size=FS)
            s.text(x + w - 7.5, _b(rt, 12), dx[i]["poa"], size=FS)
    s.box(540, t, X1 - 540, 24, "68", size=3.6)

    # --------------------------------------------------------------- FL69-FL73
    t += 26
    s.box(X0, t, 72, 16, "69 ADMIT DX", size=3.6)
    s.text(X0 + 16, _b(t, 16), nodot(f["admitting_diagnosis"]), size=FS)
    s.box(90, t, 180, 16, "70 PATIENT REASON DX", size=3.6)
    for i in range(3):
        x = 96 + i * 58
        s.label(x, t + 7, "abc"[i], size=4)
        if i < len(f["patient_reason_diagnoses"]):
            s.text(x + 6, _b(t, 16), nodot(f["patient_reason_diagnoses"][i]), size=FS)
    s.box(270, t, 54, 16, "71 PPS CODE", size=3.6)
    s.text(284, _b(t, 16), f["pps_code"], size=FS)
    s.box(324, t, 190, 16, "72 ECI", size=3.6)
    eci = f["external_cause_codes"]
    for i in range(3):
        x = 344 + i * 56
        s.label(x - 6, t + 7, "abc"[i], size=4)
        if i < len(eci):
            s.text(x, _b(t, 16), nodot(eci[i]["code"]), size=FS)
            s.text(x + 40, _b(t, 16), eci[i]["poa"], size=FS)
    s.box(514, t, X1 - 514, 16, "73", size=3.6)

    # --------------------------------------------------------------- FL74-FL79
    t += 18
    procs = [f["principal_procedure"]] + f["other_procedures"]
    plabels = ["74 PRINCIPAL PROCEDURE", "a. OTHER PROCEDURE", "b. OTHER PROCEDURE",
               "c. OTHER PROCEDURE", "d. OTHER PROCEDURE", "e. OTHER PROCEDURE"]
    for i in range(6):
        row, col = divmod(i, 3)
        x = X0 + col * 98
        rt = t + row * 24
        s.box(x, rt, 98, 24, plabels[i], size=3.6)
        s.label(x + 3, rt + 6, "CODE", size=3.4)
        s.label(x + 62, rt + 6, "DATE", size=3.4)
        s.vline(x + 58, rt + 6, rt + 24, width=0.3)
        p = procs[i] if i < len(procs) else None
        if p:
            s.text(x + 4, _b(rt, 24), p["code"], size=FS)
            s.text(x + 61, _b(rt, 24), fmt_mmddyy(p["date"], sep=""), size=FS)
    s.box(312, t, 24, 48, "75", size=3.6)

    phys = [("76 ATTENDING", f["attending_provider"], None),
            ("77 OPERATING", f["operating_provider"], None)]
    others = f["other_providers"]
    phys.append(("78 OTHER", others[0] if len(others) > 0 else None, others[0]["qualifier"] if others else None))
    phys.append(("79 OTHER", others[1] if len(others) > 1 else None, others[1]["qualifier"] if len(others) > 1 else None))
    for i, (lab, pv, qual) in enumerate(phys):
        rt = t + i * 18
        s.box(336, rt, X1 - 336, 18)
        s.label(338, rt + 1.5, lab, size=3.8)
        s.label(392, rt + 1.5, "NPI", size=3.8)
        if i >= 2:      # FL78/79 provider-type qualifier box sits before the NPI
            s.rect(364, rt + 1, 16, 7.5)
        s.label(500, rt + 1.5, "QUAL", size=3.8)
        s.label(338, rt + 10.5, "LAST", size=3.8)
        s.label(470, rt + 10.5, "FIRST", size=3.8)
        s.text(366, rt + 7.6, qual, size=6.5)
        if pv:
            s.text(408, rt + 7.8, pv["npi"], size=FS)
            s.text(352, rt + 16.5, pv["last"], size=FS)
            s.text(488, rt + 16.5, pv["first"], size=FS)

    # --------------------------------------------------------------- FL80-FL81
    t += 48
    s.box(X0, t, 200, 24, "80 REMARKS", size=3.6)
    s.text(X0 + 4, t + 16, f["remarks"], size=FS)
    s.box(218, t, 118, 24, "81CC", size=3.6)
    cc = f["code_code"]
    if cc:
        s.label(222, t + 9, "a", size=4)
        s.text(228, t + 12, cc["qualifier"], size=FS)
        s.text(244, t + 12, cc["code"], size=FS)
    t += 24
    s.label(X0, t + 4, "UB-04 CMS-1450", size=6, bold=True)
    s.label(110, t + 4, "APPROVED OMB NO. 0938-0997", size=4.5)
    s.label(260, t + 4, "THE CERTIFICATIONS ON THE REVERSE APPLY TO THIS BILL AND ARE MADE A PART HEREOF.", size=4.2)
    s.label_right(X1, t + 4, "NUBC  National Uniform Billing Committee", size=4.5, bold=True)


def render_ub04(fields, path):
    lines = fields["service_lines"]
    pages = [lines[i:i + LINES_PER_PAGE] for i in range(0, len(lines), LINES_PER_PAGE)] or [[]]
    c = Canvas(str(path), pagesize=(612, PAGE_H), invariant=1)
    c.setTitle(f"UB-04 claim {fields['claim_id']}")
    c.setAuthor("Synthetic claims generator")
    c.setSubject("Synthetic data - not a real claim")
    for n, chunk in enumerate(pages, start=1):
        draw_page(c, fields, chunk, n, len(pages), n == len(pages))
        c.showPage()
    c.save()
