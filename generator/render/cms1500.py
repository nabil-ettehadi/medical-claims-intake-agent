"""Render a CMS-1500 (02/12) professional claim as a PDF.

The layout follows the NUCC 1500 form box-by-box (box numbers, labels and
relative positions). Up to 6 service lines fit on a page; longer claims
continue on additional pages, each repeating the header information, with the
total charge printed on the last page only ("CONTINUED" on earlier pages).
"""

from reportlab.pdfgen.canvas import Canvas

from .common import (SHADE, Sheet, fmt_mmddyy, fmt_mmddyyyy, name_lfm, nodot, phone_parts,
                     split_money, PAGE_H)

X0, XM, X1 = 22, 372, 590
XL = 232            # left boundary of the middle column (boxes 3, 6, 8, 10)
R = 22              # standard row height
TOP = 96            # top of box 1
LINE_H = 24
LINES_PER_PAGE = 6

INSURANCE_TYPES = [("MEDICARE", "MEDICARE", "(Medicare#)"), ("MEDICAID", "MEDICAID", "(Medicaid#)"),
                   ("TRICARE", "TRICARE", "(ID#/DoD#)"), ("CHAMPVA", "CHAMPVA", "(Member ID#)"),
                   ("GROUP HEALTH PLAN", "GROUP HEALTH PLAN", "(ID#)"),
                   ("FECA BLK LUNG", "FECA BLK LUNG", "(ID#)"), ("OTHER", "OTHER", "(ID#)")]


def _v(top, h=R):
    """Baseline for data typed in a box that starts at `top`."""
    return top + h - 4.5


def _yes_no(s, x, top, value, yes_x=None, no_x=None):
    yes_x = yes_x or x
    no_x = no_x or x + 40
    s.checkbox(yes_x, top, checked=value is True)
    s.label(yes_x + 8, top + 0.5, "YES")
    s.checkbox(no_x, top, checked=value is False)
    s.label(no_x + 8, top + 0.5, "NO")


def _addr_lines(a):
    if not a:
        return None, None, None, None
    return a["line1"], a["city"], a["state"], a["zip"]


def draw_page(c, f, page_lines, page_no, n_pages):
    s = Sheet(c)
    payer = f["payer"]

    # ------------------------------------------------------------------ header
    s.label(X0, 14, "1500", size=16, bold=True)
    s.label(X0 + 70, 58, "HEALTH INSURANCE CLAIM FORM", size=12, bold=True)
    s.label(X0, 78, "APPROVED BY NATIONAL UNIFORM CLAIM COMMITTEE (NUCC) 02/12", size=5)
    s.rect(X0, 86, 8, 7)
    s.label(X0 + 10, 87, "PICA", size=5)
    s.rect(X1 - 8, 86, 8, 7)
    s.label_right(X1 - 10, 87, "PICA", size=5)
    s.vertical_label(X1 + 10, 88, "CARRIER")
    # carrier block (payer name and address, typed top-right)
    s.text_fit(332, 22, payer["name"], X1 - 332, size=8.5)
    a = payer["address"]
    s.text(332, 32, a["line1"], size=8.5)
    y = 42
    if a.get("line2"):
        s.text(332, y, a["line2"], size=8.5)
        y += 10
    s.text(332, y, f"{a['city']} {a['state']} {a['zip']}", size=8.5)
    if n_pages > 1:
        s.text(332, 66, f"PAGE {page_no} OF {n_pages}", size=8)
    s.vertical_label(X1 + 10, 440, "PATIENT AND INSURED INFORMATION")

    # ------------------------------------------------------------------ box 1 / 1a
    t = TOP
    s.box(X0, t, XM - X0, R, "1.")
    xs = [26, 74, 122, 168, 214, 272, 322]
    for (key, label, sub), x in zip(INSURANCE_TYPES, xs):
        s.checkbox(x, t + 10, checked=f["insurance_type"] == key)
        s.label(x + 8, t + 6, label, size=4.2)
        s.label(x + 8, t + 12, sub, size=4.0)
    s.box(XM, t, X1 - XM, R, "1a. INSURED'S I.D. NUMBER                    (For Program in Item 1)")
    s.text(XM + 4, _v(t), f["insured"]["id"])

    # ------------------------------------------------------------------ row 2
    t += R
    s.box(X0, t, XL - X0, R, "2. PATIENT'S NAME (Last Name, First Name, Middle Initial)")
    s.text_fit(X0 + 3, _v(t), name_lfm(f["patient"]["name"]), XL - X0 - 5)
    s.box(XL, t, XM - XL, R, "3. PATIENT'S BIRTH DATE              SEX")
    s.label(XL + 6, t + 7.5, "MM  |  DD  |  YY", size=3.8)
    s.text(XL + 4, _v(t), fmt_mmddyyyy(f["patient"]["date_of_birth"]), size=8.5)
    s.checkbox(XL + 88, t + 12, checked=f["patient"]["sex"] == "M")
    s.label(XL + 82, t + 12.5, "M", size=5)
    s.checkbox(XL + 118, t + 12, checked=f["patient"]["sex"] == "F")
    s.label(XL + 112, t + 12.5, "F", size=5)
    s.box(XM, t, X1 - XM, R, "4. INSURED'S NAME (Last Name, First Name, Middle Initial)")
    s.text_fit(XM + 4, _v(t), name_lfm(f["insured"]["name"]), X1 - XM - 6)

    # ------------------------------------------------------------------ row 3
    t += R
    s.box(X0, t, XL - X0, R, "5. PATIENT'S ADDRESS (No., Street)")
    s.text_fit(X0 + 3, _v(t), f["patient"]["address"]["line1"], XL - X0 - 5)
    s.box(XL, t, XM - XL, R, "6. PATIENT RELATIONSHIP TO INSURED")
    rel = f["patient"]["relationship_to_insured"]
    for x, lab, key in [(XL + 4, "Self", "self"), (XL + 34, "Spouse", "spouse"),
                        (XL + 70, "Child", "child"), (XL + 102, "Other", "other")]:
        s.label(x, t + 8, lab, size=4.6)
        s.checkbox(x + 16 if lab != "Spouse" else x + 20, t + 13, size=5.5, checked=rel == key)
    s.box(XM, t, X1 - XM, R, "7. INSURED'S ADDRESS (No., Street)")
    ia = f["insured"]["address"]
    s.text_fit(XM + 4, _v(t), ia["line1"] if ia else None, X1 - XM - 6)

    # ------------------------------------------------------------------ rows 4-5
    t += R
    pa = f["patient"]["address"]
    s.box(X0, t, 195 - X0, R, "CITY")
    s.text_fit(X0 + 3, _v(t), pa["city"], 195 - X0 - 5)
    s.box(195, t, XL - 195, R, "STATE")
    s.text(199, _v(t), pa["state"])
    s.box(XL, t, XM - XL, 2 * R, "8. RESERVED FOR NUCC USE")
    s.box(XM, t, 545 - XM, R, "CITY")
    s.text(XM + 4, _v(t), ia["city"] if ia else None)
    s.box(545, t, X1 - 545, R, "STATE")
    s.text(549, _v(t), ia["state"] if ia else None)
    t += R
    s.box(X0, t, 110 - X0, R, "ZIP CODE")
    s.text(X0 + 3, _v(t), pa["zip"])
    s.box(110, t, XL - 110, R, "TELEPHONE (Include Area Code)")
    area, num = phone_parts(f["patient"]["phone"])
    if area:
        s.text(114, _v(t), f"({area}) {num}")
    s.box(XM, t, 460 - XM, R, "ZIP CODE")
    s.text(XM + 4, _v(t), ia["zip"] if ia else None)
    s.box(460, t, X1 - 460, R, "TELEPHONE (Include Area Code)")
    area, num = phone_parts(f["insured"]["phone"])
    if area:
        s.text(464, _v(t), f"({area}) {num}")

    # ------------------------------------------------------------------ rows 6-10 (9, 10, 11)
    t += R
    oi = f["other_insured"]
    s.box(X0, t, XL - X0, R, "9. OTHER INSURED'S NAME (Last name, First Name, Middle Initial)")
    s.text_fit(X0 + 3, _v(t), name_lfm(oi["insured_name"]) if oi else None, XL - X0 - 5)
    s.box(XL, t, XM - XL, R, "10. IS PATIENT'S CONDITION RELATED TO:")
    s.box(XM, t, X1 - XM, R, "11. INSURED'S POLICY GROUP OR FECA NUMBER")
    s.text(XM + 4, _v(t), f["insured"]["policy_group_or_feca_number"])
    t += R
    cr = f["condition_related_to"]
    s.box(X0, t, XL - X0, R, "a. OTHER INSURED'S POLICY OR GROUP NUMBER")
    s.text_fit(X0 + 3, _v(t), oi["policy_or_group_number"] if oi else None, XL - X0 - 5)
    s.box(XL, t, XM - XL, R, "a. EMPLOYMENT? (Current or Previous)")
    _yes_no(s, XL + 30, t + 11, cr["employment"])
    s.box(XM, t, X1 - XM, R, "a. INSURED'S DATE OF BIRTH                           SEX")
    s.text(XM + 4, _v(t), fmt_mmddyyyy(f["insured"]["date_of_birth"]))
    s.checkbox(XM + 140, t + 11, checked=f["insured"]["sex"] == "M")
    s.label(XM + 132, t + 11.5, "M")
    s.checkbox(XM + 180, t + 11, checked=f["insured"]["sex"] == "F")
    s.label(XM + 172, t + 11.5, "F")
    t += R
    s.box(X0, t, XL - X0, R, "b. RESERVED FOR NUCC USE")
    s.box(XL, t, XM - XL, R, "b. AUTO ACCIDENT?                    PLACE (State)")
    _yes_no(s, XL + 30, t + 11, cr["auto_accident"])
    s.text(XL + 112, _v(t), cr["auto_accident_state"])
    s.box(XM, t, X1 - XM, R, "b. OTHER CLAIM ID (Designated by NUCC)")
    s.text(XM + 4, _v(t), f["insured"]["other_claim_id"])
    t += R
    s.box(X0, t, XL - X0, R, "c. RESERVED FOR NUCC USE")
    s.box(XL, t, XM - XL, R, "c. OTHER ACCIDENT?")
    _yes_no(s, XL + 30, t + 11, cr["other_accident"])
    s.box(XM, t, X1 - XM, R, "c. INSURANCE PLAN NAME OR PROGRAM NAME")
    s.text_fit(XM + 4, _v(t), f["insured"]["insurance_plan_name"], X1 - XM - 6)
    t += R
    s.box(X0, t, XL - X0, R, "d. INSURANCE PLAN NAME OR PROGRAM NAME")
    s.text_fit(X0 + 3, _v(t), oi["insurance_plan_name"] if oi else None, XL - X0 - 5)
    s.box(XL, t, XM - XL, R, "10d. CLAIM CODES (Designated by NUCC)")
    s.text(XL + 4, _v(t), f["claim_codes"])
    s.box(XM, t, X1 - XM, R, "d. IS THERE ANOTHER HEALTH BENEFIT PLAN?")
    _yes_no(s, XM + 6, t + 11, f["has_other_health_plan"])
    s.label(XM + 80, t + 12, "If yes, complete items 9, 9a, and 9d.", size=4.5)

    # ------------------------------------------------------------------ 12 / 13
    t += R
    h = 30
    s.box(X0, t, XM - X0, h)
    s.label(X0 + 2, t + 1.5, "READ BACK OF FORM BEFORE COMPLETING & SIGNING THIS FORM.", size=5, bold=True)
    s.label(X0 + 2, t + 8, "12. PATIENT'S OR AUTHORIZED PERSON'S SIGNATURE I authorize the release of any medical or other information", size=4.3)
    s.label(X0 + 2, t + 13, "necessary to process this claim. I also request payment of government benefits either to myself or to the party who accepts assignment below.", size=4.0)
    s.label(X0 + 2, t + 22, "SIGNED", size=5)
    s.text(X0 + 26, t + 27, f["patient_signature"]["text"], size=8)
    s.label(X0 + 220, t + 22, "DATE", size=5)
    s.text(X0 + 240, t + 27, fmt_mmddyy(f["patient_signature"]["date"]), size=8)
    s.box(XM, t, X1 - XM, h)
    s.label(XM + 2, t + 2, "13. INSURED'S OR AUTHORIZED PERSON'S SIGNATURE I authorize", size=4.3)
    s.label(XM + 2, t + 7, "payment of medical benefits to the undersigned physician or supplier for", size=4.0)
    s.label(XM + 2, t + 12, "services described below.", size=4.0)
    s.label(XM + 2, t + 22, "SIGNED", size=5)
    s.text(XM + 26, t + 27, f["insured_signature"], size=8)

    # ------------------------------------------------------------------ 14-16
    t += h
    s.vertical_label(X1 + 10, 700, "PHYSICIAN OR SUPPLIER INFORMATION")
    s.box(X0, t, 195 - X0, R, "14. DATE OF CURRENT ILLNESS, INJURY, or PREGNANCY (LMP)")
    ci = f["date_of_current_illness"]
    if ci:
        s.text(X0 + 3, _v(t), fmt_mmddyy(ci["date"]))
        s.label(X0 + 80, t + 12, "QUAL.", size=4.5)
        s.text(X0 + 98, _v(t), ci["qualifier"])
    s.box(195, t, XM - 195, R, "15. OTHER DATE      QUAL.")
    s.box(XM, t, X1 - XM, R, "16. DATES PATIENT UNABLE TO WORK IN CURRENT OCCUPATION")
    s.label(XM + 4, t + 9, "FROM", size=4.5)
    s.label(XM + 110, t + 9, "TO", size=4.5)

    t += R
    rp = f["referring_provider"]
    s.box(X0, t, XL - X0, R, "17. NAME OF REFERRING PROVIDER OR OTHER SOURCE")
    if rp:
        s.text(X0 + 3, _v(t), rp["qualifier"], size=8)
        s.text_fit(X0 + 20, _v(t), rp["name"], XL - X0 - 22, size=8)
    s.box(XL, t, XM - XL, R / 2, "17a.", fill=SHADE)
    s.box(XL, t + R / 2, XM - XL, R / 2, "17b.  NPI")
    if rp:
        s.text(XL + 40, t + R - 2.5, rp["npi"], size=8)
    s.box(XM, t, X1 - XM, R, "18. HOSPITALIZATION DATES RELATED TO CURRENT SERVICES")
    hd = f["hospitalization_dates"]
    s.label(XM + 4, t + 9, "FROM", size=4.5)
    s.label(XM + 110, t + 9, "TO", size=4.5)
    if hd:
        s.text(XM + 22, _v(t), fmt_mmddyy(hd["from"]))
        s.text(XM + 124, _v(t), fmt_mmddyy(hd["to"]))

    t += R
    s.box(X0, t, XM - X0, R, "19. ADDITIONAL CLAIM INFORMATION (Designated by NUCC)")
    s.text(X0 + 3, _v(t), f["additional_claim_information"])
    s.box(XM, t, X1 - XM, R, "20. OUTSIDE LAB?                       $ CHARGES")
    _yes_no(s, XM + 6, t + 11, f["outside_lab"]["yes"])

    # ------------------------------------------------------------------ 21-23
    t += R
    h21 = 2 * R
    s.box(X0, t, XM - X0, h21, "21. DIAGNOSIS OR NATURE OF ILLNESS OR INJURY  Relate A-L to service line below (24E)")
    s.label(XM - 70, t + 7, "ICD Ind.", size=4.5)
    s.text(XM - 48, t + 13, f["icd_indicator"], size=8)
    letters = "ABCDEFGHIJKL"
    for i in range(12):
        col, row = i % 4, i // 4
        x = X0 + 6 + col * 87
        y = t + 20 + row * 9.5
        s.label(x, y - 5.5, letters[i] + ".", size=5)
        s.hline(x + 8, x + 74, y + 1.5, width=0.3)
        if i < len(f["diagnosis_codes"]):
            s.text(x + 12, y, nodot(f["diagnosis_codes"][i]), size=8.5)
    s.box(XM, t, X1 - XM, R, "22. RESUBMISSION                  ORIGINAL REF. NO.")
    s.label(XM + 4, t + 7, "CODE", size=4.5)
    rs = f["resubmission"]
    if rs:
        s.text(XM + 6, _v(t), rs["code"])
        s.text(XM + 90, _v(t), rs["original_ref_no"])
    s.box(XM, t + R, X1 - XM, R, "23. PRIOR AUTHORIZATION NUMBER")
    # item 23 holds either a prior authorization number or the CLIA number
    s.text(XM + 4, _v(t + R), f["clia_number"] or f["prior_authorization_number"])

    # ------------------------------------------------------------------ 24 header
    t += h21
    hh = 24
    cols = {"A1": 22, "A2": 70, "B": 118, "C": 136, "D": 152, "M": 196, "E": 248, "F": 284,
            "Fc": 336, "G": 350, "H": 376, "I": 392, "J": 416, "end": X1}
    s.rect(X0, t, X1 - X0, hh)
    s.label(X0 + 2, t + 1, "24. A.      DATE(S) OF SERVICE", size=5)
    s.label(cols["A1"] + 4, t + 8, "From", size=4.5)
    s.label(cols["A2"] + 4, t + 8, "To", size=4.5)
    s.label(cols["A1"] + 2, t + 15, "MM   DD   YY", size=4.5)
    s.label(cols["A2"] + 2, t + 15, "MM   DD   YY", size=4.5)
    s.label(cols["B"] + 1, t + 6, "B.", size=4.5)
    s.label(cols["B"] + 1, t + 11, "PLACE OF", size=3.1)
    s.label(cols["B"] + 1, t + 15, "SERVICE", size=3.1)
    s.label(cols["C"] + 2, t + 6, "C.", size=4.5)
    s.label(cols["C"] + 2, t + 13, "EMG", size=4.5)
    s.label(cols["D"] + 2, t + 1, "D. PROCEDURES, SERVICES, OR SUPPLIES", size=4.1)
    s.label(cols["D"] + 2, t + 7, "(Explain Unusual Circumstances)", size=4.2)
    s.label(cols["D"] + 2, t + 15, "CPT/HCPCS", size=4.5)
    s.label(cols["M"] + 6, t + 15, "MODIFIER", size=4.5)
    s.label(cols["E"] + 2, t + 6, "E.", size=4.5)
    s.label(cols["E"] + 2, t + 11, "DIAGNOSIS", size=4.0)
    s.label(cols["E"] + 2, t + 15, "POINTER", size=4.0)
    s.label(cols["F"] + 2, t + 6, "F.", size=4.5)
    s.label(cols["F"] + 2, t + 13, "$ CHARGES", size=4.5)
    s.label(cols["G"] + 1, t + 6, "G.", size=4.5)
    s.label(cols["G"] + 1, t + 11, "DAYS OR", size=3.6)
    s.label(cols["G"] + 1, t + 15, "UNITS", size=3.6)
    s.label(cols["H"] + 1, t + 6, "H.", size=4.5)
    s.label(cols["H"] + 1, t + 10, "EPSDT", size=3.4)
    s.label(cols["H"] + 1, t + 14, "Family", size=3.4)
    s.label(cols["H"] + 1, t + 18, "Plan", size=3.4)
    s.label(cols["I"] + 1, t + 6, "I.", size=4.5)
    s.label(cols["I"] + 1, t + 13, "ID. QUAL.", size=3.8)
    s.label(cols["J"] + 2, t + 6, "J.", size=4.5)
    s.label(cols["J"] + 2, t + 11, "RENDERING", size=4.5)
    s.label(cols["J"] + 2, t + 16, "PROVIDER ID. #", size=4.5)
    for k in ("A2", "B", "C", "D", "M", "E", "F", "G", "H", "I", "J"):
        start = {"A2": 7, "M": 12}.get(k, 0)
        s.vline(cols[k], t + start, t + hh, width=0.4)

    # ------------------------------------------------------------------ 24 lines
    t += hh
    for i in range(LINES_PER_PAGE):
        lt = t + i * LINE_H
        s.rect(X0, lt, X1 - X0, LINE_H / 2.4, fill=SHADE, width=0.3)
        s.rect(X0, lt + LINE_H / 2.4, X1 - X0, LINE_H - LINE_H / 2.4, width=0.4)
        for k in ("A2", "B", "C", "D", "E", "F", "G", "H", "I", "J"):
            s.vline(cols[k], lt + LINE_H / 2.4, lt + LINE_H, width=0.4)
        for k in range(4):
            s.vline(cols["M"] + k * 13, lt + LINE_H / 2.4, lt + LINE_H, width=0.3, dash=(1, 1))
        s.vline(cols["Fc"], lt + LINE_H / 2.4, lt + LINE_H, width=0.3, dash=(1, 1))
        s.label(cols["I"] + 4, lt + LINE_H / 2.4 + 4, "NPI", size=5)
        s.label(X0 - 9, lt + LINE_H - 10, str(i + 1), size=7, bold=True)
        if i >= len(page_lines):
            continue
        ln = page_lines[i]
        b = lt + LINE_H - 3.5
        if ln["supplemental_info"]:   # shaded area, kept clear of the 24H EPSDT field
            s.text_fit(cols["A1"] + 3, lt + 7.5, ln["supplemental_info"], cols["H"] - cols["A1"] - 6, size=7.5)
        s.text(cols["A1"] + 3, b, fmt_mmddyy(ln["date_from"]), size=8)
        s.text(cols["A2"] + 3, b, fmt_mmddyy(ln["date_to"]), size=8)
        s.text(cols["B"] + 3, b, ln["place_of_service"], size=8)
        s.text(cols["C"] + 4, b, "Y" if ln["emergency"] else None, size=8)
        s.text(cols["D"] + 3, b, ln["procedure_code"], size=8.5)
        for k, m in enumerate(ln["modifiers"][:4]):
            s.text(cols["M"] + 1 + k * 13, b, m, size=8)
        s.text(cols["E"] + 3, b, "".join(ln["diagnosis_pointers"]), size=8)
        dollars, cents = split_money(ln["charges"])
        s.text_right(cols["Fc"] - 2, b, dollars, size=8.5)
        s.text(cols["Fc"] + 1.5, b, cents, size=8.5)
        s.text(cols["G"] + 3, b, f"{ln['units']:g}", size=8.5)       # 24G: left justified
        s.text_right(cols["I"] - 2, lt + 7.5, ln["epsdt"], size=7.5)  # 24H shaded: EPSDT
        s.text(cols["H"] + 3, b, ln["family_planning"], size=8)       # 24H unshaded: family plan
        s.text(cols["J"] + 4, b, ln["rendering_provider_npi"], size=8.5)

    # ------------------------------------------------------------------ 25-30
    t += LINES_PER_PAGE * LINE_H
    s.box(X0, t, 170 - X0, R, "25. FEDERAL TAX I.D. NUMBER       SSN  EIN")
    s.checkbox(124, t + 8, size=5.5, checked=f["federal_tax_id"]["type"] == "SSN")
    s.checkbox(142, t + 8, size=5.5, checked=f["federal_tax_id"]["type"] == "EIN")
    s.text(X0 + 3, _v(t), f["federal_tax_id"]["number"])
    s.box(170, t, 290 - 170, R, "26. PATIENT'S ACCOUNT NO.")
    s.text(173, _v(t), f["patient"]["account_number"])
    s.box(290, t, XM - 290, R, "27. ACCEPT ASSIGNMENT?")
    s.label(292, t + 6, "(For govt. claims, see back)", size=3.6)
    _yes_no(s, 294, t + 12, f["accept_assignment"], yes_x=294, no_x=330)
    s.box(XM, t, 460 - XM, R, "28. TOTAL CHARGE")
    s.box(460, t, 540 - 460, R, "29. AMOUNT PAID")
    s.box(540, t, X1 - 540, R, "30. Rsvd for NUCC Use", size=4.0)
    s.label(XM + 3, t + 12, "$", size=6)
    s.label(463, t + 12, "$", size=6)
    s.vline(440, t + 9, t + R, width=0.3, dash=(1, 1))
    s.vline(522, t + 9, t + R, width=0.3, dash=(1, 1))
    if f["_render_total"] is not None:
        if f["_render_total"] == "CONTINUED":
            s.text(XM + 12, _v(t), "CONTINUED", size=8)
        else:
            dollars, cents = split_money(f["_render_total"])
            s.text_right(438, _v(t), dollars)
            s.text(442, _v(t), cents)
    if f["_render_paid"] is not None:
        dollars, cents = split_money(f["_render_paid"])
        s.text_right(520, _v(t), dollars)
        s.text(524, _v(t), cents)

    # ------------------------------------------------------------------ 31-33
    t += R
    h = 54
    s.box(X0, t, 190 - X0, h)
    s.label(X0 + 2, t + 1.5, "31. SIGNATURE OF PHYSICIAN OR SUPPLIER", size=4.6)
    s.label(X0 + 2, t + 7, "INCLUDING DEGREES OR CREDENTIALS", size=4.6)
    s.label(X0 + 2, t + 12.5, "(I certify that the statements on the reverse", size=4.2)
    s.label(X0 + 2, t + 17.5, "apply to this bill and are made a part thereof.)", size=4.2)
    ps = f["physician_signature"]
    s.text_fit(X0 + 3, t + 32, ps["name"], 160, size=8)
    s.label(X0 + 2, t + h - 9, "SIGNED", size=5)
    s.label(X0 + 100, t + h - 9, "DATE", size=5)
    s.text(X0 + 118, t + h - 3.5, fmt_mmddyy(ps["date"], sep="/") if ps["date"] else None, size=8)

    s.box(190, t, XM - 190, h, "32. SERVICE FACILITY LOCATION INFORMATION")
    sf = f["service_facility"]
    if sf:
        s.text_fit(193, t + 15, sf["name"], XM - 196, size=8)
        s.text_fit(193, t + 24, sf["address"]["line1"], XM - 196, size=8)
        s.text(193, t + 33, f"{sf['address']['city']} {sf['address']['state']} {sf['address']['zip']}", size=8)
    s.rect(190, t + h - 12, 85, 12)
    s.rect(275, t + h - 12, XM - 275, 12, fill=SHADE)
    s.label(192, t + h - 11, "a.", size=5)
    s.label(277, t + h - 11, "b.", size=5)
    if sf and sf.get("npi"):
        s.text(200, t + h - 3, sf["npi"], size=8)

    bp = f["billing_provider"]
    s.box(XM, t, X1 - XM, h, "33. BILLING PROVIDER INFO & PH #")
    area, num = phone_parts(bp["phone"])
    s.text(XM + 130, t + 7, f"({area}) {num}", size=8)
    s.text_fit(XM + 4, t + 15, bp["name"], X1 - XM - 6, size=8)
    s.text(XM + 4, t + 24, bp["address"]["line1"], size=8)
    s.text(XM + 4, t + 33, f"{bp['address']['city']} {bp['address']['state']} {bp['address']['zip']}", size=8)
    s.rect(XM, t + h - 12, 90, 12)
    s.rect(XM + 90, t + h - 12, X1 - XM - 90, 12, fill=SHADE)
    s.label(XM + 2, t + h - 11, "a.", size=5)
    s.label(XM + 92, t + h - 11, "b.", size=5)
    s.text(XM + 10, t + h - 3, bp["npi"], size=8)
    s.text(XM + 100, t + h - 3, bp["other_id"], size=8)

    # ------------------------------------------------------------------ footer
    t += h
    s.label(X0, t + 4, "NUCC Instruction Manual available at: www.nucc.org", size=5, bold=True)
    s.label(250, t + 4, "PLEASE PRINT OR TYPE", size=6, bold=True)
    s.label_right(X1, t + 4, "APPROVED OMB-0938-1197 FORM 1500 (02-12)", size=5, bold=True)


def render_cms1500(fields, path):
    lines = fields["service_lines"]
    pages = [lines[i:i + LINES_PER_PAGE] for i in range(0, len(lines), LINES_PER_PAGE)] or [[]]
    c = Canvas(str(path), pagesize=(612, PAGE_H), invariant=1)
    c.setTitle(f"CMS-1500 claim {fields['claim_id']}")
    c.setAuthor("Synthetic claims generator")
    c.setSubject("Synthetic data - not a real claim")
    for n, chunk in enumerate(pages, start=1):
        f = dict(fields)
        last = n == len(pages)
        f["_render_total"] = fields["total_charge"] if last else "CONTINUED"
        f["_render_paid"] = fields["amount_paid"] if last else None
        draw_page(c, f, chunk, n, len(pages))
        c.showPage()
    c.save()
