"""Clinical scenarios: coherent diagnosis + procedure bundles.

A scenario describes one kind of encounter (e.g. "type 2 diabetes follow-up
office visit" or "elective total knee replacement admission"). The claim
builder picks a scenario that is compatible with the patient's age, sex and
payer, then samples concrete codes, units, dates and charges from it.

Conventions used in the specs below
-----------------------------------
dx        : list of required diagnosis "slots"; each slot is a tuple of
            alternatives (one is chosen). Slot 0 is the principal/first-listed.
opt_dx    : optional extra diagnoses; between opt_k[0] and opt_k[1] are added.
"{k}"     : laterality digit inside an ICD-10 code (1 = right, 2 = left).
"{LR}"    : laterality modifier (RT / LT), matched to the same side.
Line ptr  : "all" -> point to the first (up to) 4 diagnoses, otherwise a list
            of diagnosis slot indexes (ints) or literal codes (strings; the
            line is skipped if that code is not on the claim when
            requires=True).
Special codes (resolved by the builder): "PREV" (age-specific preventive
visit), "FLU" (flu vaccine + admin, age/payer specific), "PEDS_VAX" (childhood
vaccines by age, ACIP schedule), "ADULT_VAX" (adult vaccines by age),
"COLO" (screening vs diagnostic colonoscopy), "HOSPITAL_COURSE"
(hospitalist daily visits).

Diagnosis lists are post-processed by builder.apply_coding_rules() (ICD-10-CM
combination codes, Excludes1 pairs, integral symptoms), so e.g. E11.9 + N18.x
becomes E11.22 + N18.x on the claim.
"""

ADULT_PAYERS = None  # None = any payer category whose age range fits
NON_MEDICARE = {"medicaid", "commercial", "tricare"}
MEDICARE_ONLY = {"medicare", "medicare_advantage"}


def L(code, ptr="all", mods=(), units=(1, 1), p=1.0, requires=False, per_visit=True, first_only=False):
    return {"code": code, "ptr": ptr, "mods": list(mods), "units": units, "p": p,
            "requires": requires, "per_visit": per_visit, "first_only": first_only}


def P(key, specialty, pos, age, lines, dx, opt_dx=(), opt_k=(0, 2), sex=None, payers=None,
      weight=1.0, visits=(1, 1), visit_gap=(7, 7), side=False, referring=None,
      hospitalization=False, accident=False, prior_auth_p=0.0, facility="office",
      billing="group"):
    """Professional (CMS-1500) scenario."""
    return dict(form="CMS-1500", key=key, specialty=specialty, pos=pos, age=age, lines=lines,
                dx=dx, opt_dx=list(opt_dx), opt_k=opt_k, sex=sex, payers=payers, weight=weight,
                visits=visits, visit_gap=visit_gap, side=side, referring=referring,
                hospitalization=hospitalization, accident=accident, prior_auth_p=prior_auth_p,
                facility=facility, billing=billing)


PROFESSIONAL = [
    P("pcp_diabetes_followup", "Family Medicine", ["11"], (30, 90),
      dx=[("E11.65", "E11.9", "E11.40")],
      opt_dx=["I10", "E78.5", "Z79.84", "Z79.4", "E66.9", "Z68.30"], opt_k=(1, 3),
      lines=[L(("99214", "99213")), L("83036", [0]), L("80053", [0], p=0.4),
             L("80061", ["E78.5"], requires=True, p=0.7), L("36415", [0])], weight=8),
    P("pcp_hypertension", "Internal Medicine", ["11"], (35, 92),
      dx=[("I10",)], opt_dx=["E78.5", "E66.9", "F17.210", "Z87.891", "K21.9"], opt_k=(0, 3),
      lines=[L(("99213", "99214")), L("80048", [0], p=0.6), L("36415", [0], p=0.6)], weight=5),
    P("pcp_htn_ckd", "Internal Medicine", ["11"], (50, 92),
      dx=[("I12.9",), ("N18.30", "N18.4")], opt_dx=["E78.5", "E11.9", "D64.9"], opt_k=(0, 2),
      lines=[L(("99214", "99215")), L("80048", [0, 1]), L("85025", [1], p=0.6), L("36415", [0])], weight=3),
    P("preventive_adult", "Family Medicine", ["11"], (18, 64), payers=NON_MEDICARE,
      dx=[("Z00.00", "Z00.01")], opt_dx=["E78.5", "E66.9", "Z68.30"], opt_k=(0, 2),
      lines=[L("PREV", [0]), L("FLU", p=0.35), L("80061", [0], p=0.6), L("85025", [0], p=0.4),
             L("80053", [0], p=0.5), L("36415", [0], p=0.8)], weight=6),
    P("medicare_wellness", "Family Medicine", ["11"], (65, 95), payers=MEDICARE_ONLY,
      dx=[("Z00.00", "Z00.01")], opt_dx=["I10", "E78.5", "E11.9"], opt_k=(0, 2),
      lines=[L(("G0439", "G0438"), [0]), L("FLU", p=0.5)], weight=4),
    P("well_child", "Pediatrics", ["11"], (1, 11), payers=NON_MEDICARE,
      dx=[("Z00.129",), ("Z23",)], lines=[L("PREV", [0]), L("PEDS_VAX")], weight=5),
    P("urgent_care_uti", "Urgent Care", ["20"], (18, 85), sex="F",
      dx=[("N39.0",)], opt_dx=["R50.9", "Z87.440"], opt_k=(0, 1),
      lines=[L(("99203", "99213", "99214")), L("81003", [0]), L("87086", [0], p=0.6)], weight=4),
    P("urgent_care_respiratory", "Urgent Care", ["20"], (2, 80),
      dx=[("J02.0", "J02.9", "J06.9")], opt_dx=["J45.909", "F17.210"], opt_k=(0, 1),
      lines=[L(("99213", "99203", "99214")), L("87880", [0], p=0.6), L("87804", [0], p=0.3),
             L("87635", [0], p=0.3)], weight=4),
    P("telehealth_psychotherapy", "Psychology", ["10", "02"], (14, 75),
      dx=[("F33.1", "F32.A", "F41.1", "F43.23")], opt_dx=["F41.1", "F17.210"], opt_k=(0, 1),
      lines=[L(("90837", "90834", "90832"), mods=["95"])], visits=(1, 4), visit_gap=(6, 8),
      weight=5, billing="solo"),
    P("psych_diagnostic_eval", "Psychology", ["11"], (14, 75),
      dx=[("F43.23", "F41.1", "F33.1")], lines=[L("90791")], weight=2, billing="solo"),
    P("physical_therapy_series", "Physical Therapy", ["11"], (16, 85),
      dx=[("M54.50", "M54.16", "M25.56{k}", "M17.1{k}", "M75.101")], side=True,
      lines=[L(("97161", "97162"), mods=["GP"], first_only=True),
             L("97110", mods=["GP"], units=(1, 3)), L("97140", mods=["GP"], units=(1, 2), p=0.8),
             L("97530", mods=["GP"], units=(1, 2), p=0.5), L("97112", mods=["GP"], p=0.3)],
      visits=(1, 4), visit_gap=(2, 4), referring="DN", weight=5),
    P("ortho_knee_injection", "Orthopedic Surgery", ["11"], (45, 90), side=True,
      dx=[("M17.1{k}",)], opt_dx=["E66.9", "I10"], opt_k=(0, 1),
      lines=[L(("99213", "99214"), mods=["25"]), L("20610", [0], mods=["{LR}"]),
             L("J3301", [0], units=(4, 4)), L("73562", [0], mods=["{LR}"], p=0.4)], weight=4),
    P("dermatology_lesions", "Dermatology", ["11"], (40, 90),
      dx=[("L57.0",)], opt_dx=["D49.2", "L82.1"], opt_k=(0, 2),
      lines=[L("99213", mods=["25"], p=0.5), L("17000", [0]), L("17003", [0], units=(2, 12), p=0.7),
             L("11102", ["D49.2"], mods=["59"], requires=True)], weight=3),
    P("cardiology_afib", "Cardiology", ["11"], (50, 92),
      dx=[("I48.91",)], opt_dx=["I10", "Z79.01", "I25.10", "E78.5", "E66.9"], opt_k=(1, 3),
      lines=[L(("99214", "99215", "99204")), L("93000", [0]), L("93306", [0], p=0.35)], weight=3),
    P("ed_physician", "Emergency Medicine", ["23"], (18, 92), facility="hospital",
      dx=[("R07.9", "R07.89", "R10.9", "R55", "R51.9")], opt_dx=["I10", "E86.0"], opt_k=(0, 2),
      lines=[L(("99284", "99285", "99283")), L("93010", ["R07.9", "R07.89", "R55"], requires=True, p=0.7)],
      weight=4),
    P("hospitalist_admission", "Hospitalist", ["21"], (40, 95), facility="hospital",
      dx=[("J18.9", "I50.23", "J44.1", "A41.9")], opt_dx=["J96.01", "E87.1", "N17.9", "I10", "E11.9"],
      opt_k=(1, 3), lines=[L("HOSPITAL_COURSE")], visits=(3, 6), visit_gap=(1, 1),
      hospitalization=True, weight=4),
    P("surgeon_total_knee", "Orthopedic Surgery", ["21"], (55, 85), facility="hospital", side=True,
      dx=[("M17.1{k}",)], opt_dx=["E66.9", "I10"], opt_k=(0, 1),
      lines=[L("27447", [0], mods=["{LR}"])], hospitalization=True, prior_auth_p=0.7, weight=2),
    P("surgeon_lap_chole", "General Surgery", ["21", "22"], (25, 80), facility="hospital",
      dx=[("K80.10",)], lines=[L("47562", [0])], prior_auth_p=0.4, weight=1.5),
    P("surgeon_lap_appy", "General Surgery", ["21"], (8, 70), facility="hospital",
      dx=[("K35.80",)], lines=[L("44970", [0])], hospitalization=True, weight=1.5),
    P("radiology_chest_read", "Radiology", ["22", "23"], (18, 95), facility="hospital", referring="DK",
      dx=[("R05.9", "J18.9", "R07.9")], opt_dx=["R50.9"], opt_k=(0, 1),
      lines=[L("71046", [0], mods=["26"])], weight=2),
    P("radiology_ct_head_read", "Radiology", ["22", "23"], (18, 95), facility="hospital", referring="DK",
      dx=[("R51.9", "G43.909", "R55")], lines=[L("70450", [0], mods=["26"])], weight=1.5),
    P("radiology_mri_knee_read", "Radiology", ["22"], (18, 85), facility="hospital", referring="DK",
      side=True, dx=[("M25.56{k}",)], lines=[L("73721", [0], mods=["26", "{LR}"])],
      prior_auth_p=0.6, weight=1.5),
    P("independent_lab", "Clinical Laboratory", ["81"], (18, 90), referring="DK", billing="org_only",
      dx=[("E78.5", "E11.9", "E03.9", "I10")], opt_dx=["Z79.84", "D64.9"], opt_k=(0, 1),
      lines=[L("80053", [0], p=0.7), L("80061", [0], p=0.6), L("85025", "all", p=0.6),
             L("84443", [0], p=0.4), L("83036", ["E11.9"], requires=True), L("36415", [0])], weight=3),
    P("ophthalmology_cataract", "Ophthalmology", ["11"], (60, 92),
      dx=[("H25.13",)], opt_dx=["H52.4", "E11.9"], opt_k=(0, 2), lines=[L(("92014", "92004"))], weight=2),
    P("colonoscopy", "Gastroenterology", ["24", "22"], (45, 80), facility="asc",
      dx=[("Z12.11",)], opt_dx=["K63.5", "K57.30"], opt_k=(0, 2), lines=[L("COLO")], weight=3),
    P("allergy_testing", "Allergy", ["11"], (6, 65),
      dx=[("J30.9",)], opt_dx=["J45.909"], opt_k=(0, 1),
      lines=[L(("99204", "99203"), mods=["25"]), L("95004", [0], units=(30, 60))], weight=2),
    P("wrist_fracture", "Orthopedic Surgery", ["11", "20"], (18, 85), side=True, accident=True,
      dx=[("S52.50{k}A",), ("W19.XXXA", "W01.0XXA")],
      lines=[L("25600", [0], mods=["{LR}"]), L("73110", [0], mods=["{LR}"])], weight=2),
    P("medicare_flu_shot", "Family Medicine", ["11"], (65, 95), payers=MEDICARE_ONLY,
      dx=[("Z23",)], lines=[L("FLU")], weight=2),
    P("adult_vaccines", "Family Medicine", ["11"], (19, 64), payers=NON_MEDICARE,
      dx=[("Z23",)], lines=[L("ADULT_VAX")], weight=1.5),
    P("telehealth_followup", "Family Medicine", ["10", "02"], (18, 85),
      dx=[("I10", "E11.9", "J45.909", "K21.9", "G43.909", "E03.9")], opt_dx=["E78.5", "F41.1"],
      opt_k=(0, 2), lines=[L(("99213", "99214"), mods=["95"])], weight=2),
]


# ---------------------------------------------------------------------------
# Institutional (UB-04) scenarios
# ---------------------------------------------------------------------------
def A(rev, units=None, unit_charge=None, p=1.0, hcpcs=None, mods=()):
    """Ancillary (non-room) inpatient line."""
    return {"rev": rev, "units": units, "unit_charge": unit_charge, "p": p, "hcpcs": hcpcs,
            "mods": list(mods)}


# default (units range, per-unit charge range) by revenue code for inpatient ancillaries
ANCILLARY_DEFAULTS = {
    "0250": ((8, 60), (35, 220)), "0258": ((2, 12), (45, 160)), "0270": ((3, 25), (20, 140)),
    "0272": ((1, 6), (40, 180)), "0278": ((1, 2), (2500, 6500)), "0300": ((3, 20), (40, 260)),
    "0301": ((3, 20), (45, 240)), "0305": ((2, 10), (40, 160)), "0306": ((1, 4), (120, 380)),
    "0310": ((1, 2), (300, 650)), "0320": ((1, 3), (280, 600)), "0324": ((1, 3), (300, 520)),
    "0351": ((1, 1), (2100, 2600)), "0352": ((1, 1), (3600, 4200)), "0360": ((1, 1), (6000, 14000)),
    "0370": ((1, 1), (1800, 4500)), "0390": ((1, 2), (800, 1500)), "0402": ((1, 1), (690, 1100)),
    "0410": ((4, 24), (85, 260)), "0420": ((2, 6), (160, 260)), "0424": ((1, 1), (340, 420)),
    "0450": ((1, 1), (2350, 3850)), "0480": ((1, 2), (600, 2900)), "0481": ((1, 1), (12000, 28000)),
    "0610": ((1, 1), (2650, 4200)), "0636": ((2, 15), (25, 400)), "0710": ((1, 1), (1200, 3200)),
    "0720": ((1, 1), (3500, 7800)), "0730": ((1, 3), (185, 185)),
    "0251": ((4, 30), (12, 90)), "0252": ((1, 8), (60, 420)), "0260": ((1, 4), (180, 420)),
    "0271": ((2, 12), (15, 95)), "0302": ((1, 3), (90, 260)), "0307": ((1, 2), (60, 180)),
    "0381": ((1, 3), (450, 900)), "0391": ((1, 1), (350, 650)), "0412": ((2, 12), (75, 190)),
    "0430": ((1, 4), (150, 260)), "0434": ((1, 1), (320, 420)), "0440": ((1, 3), (160, 280)),
    "0444": ((1, 1), (330, 450)), "0460": ((1, 1), (280, 520)), "0731": ((1, 4), (240, 520)),
    "0921": ((1, 1), (650, 1200)), "0942": ((1, 2), (90, 180)),
}

COMMON_ADMIT = [A("0250"), A("0258", p=0.8), A("0270", p=0.8), A("0301"), A("0305"), A("0730", p=0.5)]
# Additional services seen on longer / more complex stays (one summary line per
# revenue code; added to moderate and hard inpatient claims)
EXTRA_ANCILLARIES = ["0251", "0252", "0260", "0271", "0302", "0306", "0307", "0402", "0412",
                     "0430", "0434", "0440", "0444", "0460", "0731", "0921", "0942"]
ED_ADMIT = [A("0450")]
SURGICAL = [A("0360"), A("0370"), A("0710"), A("0272", p=0.7)]


def I(key, principal, drg, los, ancillaries, age, opt_dx=(), opt_k=(0, 2), req_dx=(), eci=(),
      procedures=(), sex=None, payers=None, weight=1.0, adm_type=("1",), origin=("1",),
      status=("01",), room="0120", icu=(0, 0), side=False, prior_auth_p=0.0, operating=False,
      occurrence=None, cc_excl=(), attending="Hospitalist", operating_specialty=None):
    """Inpatient (TOB 0111) scenario.

    drg = (no CC/MCC, with CC, with MCC) - MS-DRG v43 numbers.
    cc_excl = secondary codes that do not count as CC/MCC with this principal
              (MS-DRG CC exclusion list), e.g. R65.20 with principal A41.9.
    """
    return dict(form="UB-04", kind="inpatient", tob="0111", key=key, principal=principal, drg=drg,
                los=los, ancillaries=ancillaries, age=age, opt_dx=list(opt_dx), opt_k=opt_k,
                req_dx=list(req_dx), eci=list(eci), procedures=list(procedures), sex=sex,
                payers=payers, weight=weight, adm_type=adm_type, origin=origin, status=status,
                room=room, icu=icu, side=side, prior_auth_p=prior_auth_p, operating=operating,
                occurrence=occurrence, cc_excl=set(cc_excl), attending=attending,
                operating_specialty=operating_specialty)


INPATIENT = [
    I("ip_sepsis", ("A41.9",), ("872", "872", "871"), (3, 7), ED_ADMIT + COMMON_ADMIT + [A("0306"), A("0324", p=0.7)],
      (40, 95), opt_dx=["N17.9", "J96.01", "E87.1", "E86.0", "I10", "E11.9", "N39.0", "G93.41"],
      opt_k=(1, 4), icu=(0, 2), status=("01", "06", "03"), cc_excl=("R65.20",), weight=3),
    I("ip_pneumonia", ("J18.9",), ("195", "194", "193"), (2, 5), ED_ADMIT + COMMON_ADMIT + [A("0324"), A("0410")],
      (30, 95), opt_dx=["J96.01", "E87.1", "J44.0", "I10", "E11.9", "F17.210", "E86.0"],
      opt_k=(0, 3), status=("01", "06"), weight=3),
    I("ip_heart_failure", ("I11.0",), ("291", "291", "291"), (3, 6),
      ED_ADMIT + COMMON_ADMIT + [A("0480"), A("0324", p=0.7)], (50, 95), req_dx=["I50.23"],
      opt_dx=["N18.4", "N17.9", "I48.91", "E78.5", "Z79.01"], opt_k=(1, 3), status=("01", "06", "03"), weight=3),
    I("ip_copd_exacerbation", ("J44.1",), ("192", "191", "190"), (2, 5), ED_ADMIT + COMMON_ADMIT + [A("0410"), A("0324")],
      (45, 92), opt_dx=["J96.01", "F17.210", "Z87.891", "I10", "E87.1"], opt_k=(1, 3), weight=2.5),
    I("ip_nstemi_pci", ("I21.4",), ("322", "322", "321"), (2, 4),
      ED_ADMIT + COMMON_ADMIT + [A("0481"), A("0278", units=(1, 2), unit_charge=(2500, 6500))],
      (45, 90), opt_dx=["I25.10", "E78.5", "I10", "E11.9", "Z87.891", "N17.9"], opt_k=(1, 3),
      procedures=["027034Z", "4A023N7"], icu=(1, 1), operating=True, attending="Cardiology", weight=2),
    I("ip_total_knee", ("M17.1{k}",), ("470", "470", "469"), (1, 3),
      COMMON_ADMIT + SURGICAL + [A("0278", units=(1, 1), unit_charge=(9000, 18000)), A("0424"), A("0420"), A("0320")],
      (55, 85), opt_dx=["E66.9", "I10", "E78.5", "Z68.30"], opt_k=(0, 2), procedures=["0SR{K}0J9"],
      side=True, adm_type=("3",), origin=("2",), status=("01", "06", "03"), prior_auth_p=0.8,
      operating=True, attending="Orthopedic Surgery", weight=2.5),
    I("ip_total_hip", ("M16.1{k}",), ("470", "470", "469"), (1, 3),
      COMMON_ADMIT + SURGICAL + [A("0278", units=(1, 1), unit_charge=(9000, 18000)), A("0424"), A("0420"), A("0320")],
      (55, 85), opt_dx=["E66.9", "I10", "E78.5"], opt_k=(0, 2), procedures=["0SR{H}0J9"],
      side=True, adm_type=("3",), origin=("2",), status=("01", "06", "03"), prior_auth_p=0.8,
      operating=True, attending="Orthopedic Surgery", weight=1.5),
    I("ip_lap_chole", ("K80.00", "K80.12"), ("419", "418", "417"), (1, 3),
      ED_ADMIT + COMMON_ADMIT + SURGICAL + [A("0402")], (25, 80), opt_dx=["E66.9", "I10", "E87.1"],
      opt_k=(0, 2), procedures=["0FT44ZZ"], adm_type=("1", "2"), operating=True,
      attending="General Surgery", weight=1.5),
    I("ip_appendectomy", ("K35.80",), ("399", "398", "397"), (1, 3),
      ED_ADMIT + COMMON_ADMIT + SURGICAL + [A("0352")], (8, 70), opt_dx=["E86.0"], opt_k=(0, 1),
      procedures=["0DTJ4ZZ"], operating=True, attending="General Surgery", weight=1.5),
    I("ip_vaginal_delivery", ("O80",), ("807", "807", "807"), (1, 2),
      [A("0250"), A("0258", p=0.8), A("0270"), A("0300"), A("0720"), A("0370", p=0.7)],
      (18, 42), sex="F", req_dx=["Z37.0", "Z3A.39"], procedures=["10E0XZZ"],
      payers={"medicaid", "commercial", "tricare"}, adm_type=("2",), room="0122", operating=True,
      attending="Obstetrics Gynecology", weight=2),
    I("ip_stroke", ("I63.9",), ("066", "065", "064"), (2, 5),
      ED_ADMIT + COMMON_ADMIT + [A("0351"), A("0610", p=0.7), A("0420"), A("0424")], (50, 95),
      opt_dx=["I10", "E78.5", "I48.91", "E11.9", "N17.9"], opt_k=(1, 3),
      status=("01", "62", "03", "06"), weight=2),
    I("ip_acute_kidney_injury", ("N17.9",), ("684", "683", "682"), (2, 5), ED_ADMIT + COMMON_ADMIT,
      (45, 95), opt_dx=["E86.0", "E87.1", "I10", "E11.9", "D64.9"], opt_k=(1, 3), weight=1.5),
    I("ip_hip_fracture", ("S72.00{k}A",), ("482", "481", "480"), (3, 6),
      ED_ADMIT + COMMON_ADMIT + SURGICAL + [A("0278", units=(1, 1), unit_charge=(4000, 9000)), A("0320"), A("0424"), A("0420")],
      (65, 95), opt_dx=["D62", "E87.1", "I10", "D64.9"], opt_k=(1, 3), eci=["W19.XXXA", "Y92.009"],
      procedures=["0QS{F}04Z"], side=True, status=("03", "62"), operating=True,
      operating_specialty="Orthopedic Surgery", occurrence="05", weight=1.5),
    I("ip_gi_bleed", ("K92.2",), ("379", "378", "377"), (2, 4),
      ED_ADMIT + COMMON_ADMIT + [A("0750", units=(1, 1), unit_charge=(2800, 4200)), A("0310")],
      (40, 92), opt_dx=["D62", "I10", "Z79.01", "K21.9", "E86.0"], opt_k=(1, 3),
      procedures=["0DB68ZX", "30233N1"], operating=True, operating_specialty="Gastroenterology",
      weight=1.5),
    I("ip_gastroenteritis", ("A08.4",), ("392", "392", "391"), (1, 3), ED_ADMIT + COMMON_ADMIT,
      (18, 90), req_dx=["E86.0"], opt_dx=["E87.1", "N17.9", "I10"], opt_k=(0, 2), weight=1.5),
    I("ip_covid_pneumonia", ("U07.1",), ("179", "178", "177"), (3, 8),
      ED_ADMIT + COMMON_ADMIT + [A("0324"), A("0410")], (30, 95), req_dx=["J12.82"],
      opt_dx=["J96.01", "E11.9", "I10", "E66.9", "N17.9"], opt_k=(1, 3), status=("01", "06"), weight=1.5),
]


def O(key, tob, dx, lines, age, opt_dx=(), opt_k=(0, 2), sex=None, payers=None, weight=1.0,
      visits=(1, 1), visit_gap=(7, 7), side=False, ed=False, eci=(), prior_auth_p=0.0,
      medicare_under_65=False, referring=False, monthly=False, attending="Family Medicine"):
    """Outpatient UB-04 scenario. Lines are L() specs whose code is (rev, hcpcs).

    monthly = repetitive service billed once per calendar month (PT, chemotherapy,
              dialysis): every visit on the claim falls in the same month.
    """
    return dict(form="UB-04", kind="outpatient", tob=tob, key=key, dx=dx, lines=lines, age=age,
                opt_dx=list(opt_dx), opt_k=opt_k, sex=sex, payers=payers, weight=weight,
                visits=visits, visit_gap=visit_gap, side=side, ed=ed, eci=list(eci),
                prior_auth_p=prior_auth_p, medicare_under_65=medicare_under_65,
                referring=referring, monthly=monthly, attending=attending)


OUTPATIENT = [
    O("op_ed_chest_pain", "0131", [("R07.9", "R07.89")], [
        L(("0450", ("99284", "99285"))), L(("0301", "80053")), L(("0305", "85025")),
        L(("0301", "84484"), units=(1, 2)), L(("0324", "71046")), L(("0730", "93005")),
        L(("0250", None), units=(1, 4), p=0.5)],
      (25, 90), opt_dx=["I10", "E78.5", "R00.2"], opt_k=(0, 2), ed=True, weight=3),
    O("op_ed_laceration", "0131", [("S01.81XA",)], [
        L(("0450", "99283"), mods=["25"]), L(("0450", "12002")), L(("0270", None), units=(1, 3))],
      (5, 85), ed=True, eci=["W22.8XXA"], weight=1.5),
    O("op_ed_abdominal_pain", "0131", [("R10.31", "R10.9")], [
        L(("0450", ("99284", "99285"))), L(("0301", "80053")), L(("0305", "85025")),
        L(("0300", "81003")), L(("0352", "74177")), L(("0260", "96374")), L(("0260", "96375")),
        L(("0260", "96361")), L(("0636", "J2405"), units=(4, 4)), L(("0636", "J1885")),
        L(("0258", "J7030"))],
      (18, 80), opt_dx=["K57.30", "E86.0"], opt_k=(0, 1), ed=True, weight=2),
    O("op_ed_uti", "0131", [("N39.0",)], [
        L(("0450", "99283")), L(("0300", "81003")), L(("0306", "87086"))],
      (18, 90), opt_dx=["R50.9", "Z87.440"], opt_k=(0, 1), sex="F", ed=True, weight=1.5),
    O("op_mri_knee", "0131", [("M25.56{k}",)], [L(("0610", "73721"), mods=["{LR}"])],
      (18, 85), side=True, prior_auth_p=0.7, referring=True, weight=1.5),
    O("op_ct_head", "0131", [("R51.9", "G43.909")], [L(("0351", "70450"))], (18, 90),
      referring=True, weight=1),
    O("op_colonoscopy", "0131", [("Z12.11",)], [
        L(("0750", "COLO")), L(("0310", "88305"), ["K63.5"], requires=True),
        L(("0370", None)), L(("0710", None)), L(("0250", None), units=(1, 3)), L(("0272", None), units=(1, 2))],
      (45, 80), opt_dx=["K63.5", "K57.30"], opt_k=(0, 2), referring=True,
      attending="Gastroenterology", weight=2),
    # Carboplatin + pemetrexed + pembrolizumab every 21 days (non-squamous NSCLC):
    # one initial infusion (96413), two sequential infusions (96417), two IV-push
    # pre-medications (96375 x2). Chemotherapy + immunotherapy -> Z51.11 and Z51.12.
    O("op_chemotherapy", "0131", [("Z51.11",), ("Z51.12",), ("C34.90",)], [
        L(("0335", "96413")), L(("0335", "96417"), units=(2, 2)), L(("0260", "96375"), units=(2, 2)),
        L(("0636", "J9271"), units=(200, 200)), L(("0636", "J9305"), units=(80, 100)),
        L(("0636", "J9045"), units=(10, 14)), L(("0636", "J2405"), units=(8, 8)),
        L(("0636", "J1100"), units=(12, 12)), L(("0258", "J7030"))],
      (40, 85), opt_dx=["D64.9", "F17.210", "Z87.891", "I10"], opt_k=(0, 1), visits=(1, 2),
      visit_gap=(21, 21), prior_auth_p=0.8, monthly=True, attending="Hematology Oncology", weight=1.5),
    O("op_observation", "0131", [("R07.89", "R55")], [
        L(("0450", "99285"), per_visit=False), L(("0762", "G0378"), units=(18, 40), per_visit=False),
        L(("0301", "80053"), per_visit=False), L(("0301", "84484"), units=(2, 3), per_visit=False),
        L(("0305", "85025"), per_visit=False), L(("0730", "93005"), per_visit=False),
        L(("0483", "93306"), p=0.6, per_visit=False), L(("0250", None), units=(2, 6), per_visit=False)],
      (40, 90), opt_dx=["I10", "E78.5", "E11.9"], opt_k=(1, 2), ed=True, weight=1.5),
    O("op_physical_therapy", "0131", [("M54.50", "M17.1{k}", "M75.101", "M25.56{k}")], [
        L(("0424", "97162"), mods=["GP"], first_only=True), L(("0420", "97110"), mods=["GP"], units=(1, 3)),
        L(("0420", "97140"), mods=["GP"], units=(1, 2), p=0.8), L(("0420", "97530"), mods=["GP"], p=0.5)],
      (18, 85), side=True, visits=(2, 6), visit_gap=(2, 4), referring=True, monthly=True, weight=1.5),
    # Non-patient specimen (TOB 014x): the hospital lab only receives a specimen, so
    # no venipuncture; the ordering physician is reported as attending (FL76).
    O("op_reference_lab", "0141", [("E78.5", "E11.9", "E03.9")], [
        L(("0301", "80053"), p=0.8), L(("0301", "80061"), p=0.7), L(("0305", "85025"), p=0.6),
        L(("0301", "84443"), p=0.5), L(("0301", "83036"), ["E11.9"], requires=True)],
      (18, 90), opt_dx=["I10", "Z79.84"], opt_k=(0, 1), weight=1),
    # Monthly in-center hemodialysis (TOB 072x); sessions, ESA, labs and the ESRD
    # value/occurrence/condition codes are generated by the builder.
    O("op_dialysis_month", "0721", [("I12.0",), ("N18.6",), ("Z99.2",)], [
        L(("0821", "90999"))], (30, 85), opt_dx=["E11.9", "D64.9"], opt_k=(0, 1),
      medicare_under_65=True, payers={"medicare", "medicare_advantage", "medicaid", "commercial"},
      monthly=True, attending="Nephrology", weight=1.5),
]

INSTITUTIONAL = INPATIENT + OUTPATIENT
SCENARIOS = {sc["key"]: sc for sc in PROFESSIONAL + INSTITUTIONAL}
assert len(SCENARIOS) == len(PROFESSIONAL) + len(INSTITUTIONAL), "scenario keys must be unique"
