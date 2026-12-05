"""Reference code tables used by the generator.

All codes are real, currently valid US code-set values (ICD-10-CM, ICD-10-PCS,
CPT/HCPCS Level II, NUBC revenue codes, CMS place-of-service codes). The short
descriptions are our own paraphrases written for readability; they are NOT the
official (copyrighted) CPT descriptors.

Charges are synthetic "chargemaster" prices (what a provider bills, which is
typically 2-4x what Medicare pays). They are deliberately in a realistic range
but are not tied to any real provider's prices.
"""

# ---------------------------------------------------------------------------
# ICD-10-CM diagnosis codes
#   flags: "cc" / "mcc" = complication/comorbidity level used by our simplified
#          MS-DRG logic; "poa_exempt" = exempt from present-on-admission
#          reporting (left blank on the UB-04).
# ---------------------------------------------------------------------------
ICD10_CM = {
    # Endocrine / metabolic
    "E11.9": ("Type 2 diabetes mellitus without complications", set()),
    "E11.65": ("Type 2 diabetes mellitus with hyperglycemia", set()),
    "E11.40": ("Type 2 diabetes mellitus with diabetic neuropathy, unspecified", set()),
    "E11.22": ("Type 2 diabetes mellitus with diabetic chronic kidney disease", set()),
    "E78.5": ("Hyperlipidemia, unspecified", set()),
    "E78.00": ("Pure hypercholesterolemia, unspecified", set()),
    "E03.9": ("Hypothyroidism, unspecified", set()),
    "E66.9": ("Obesity, unspecified", set()),
    "E86.0": ("Dehydration", set()),
    "E87.1": ("Hypo-osmolality and hyponatremia", {"cc"}),
    "E43": ("Unspecified severe protein-calorie malnutrition", {"mcc"}),
    "D64.9": ("Anemia, unspecified", set()),
    "D62": ("Acute posthemorrhagic anemia", {"cc"}),
    "D63.1": ("Anemia in chronic kidney disease", set()),
    # Infection / sepsis
    "A41.9": ("Sepsis, unspecified organism", set()),
    "R65.20": ("Severe sepsis without septic shock", {"mcc"}),
    # Circulatory
    "I12.0": ("Hypertensive CKD with stage 5 CKD or end stage renal disease", set()),
    "I10": ("Essential (primary) hypertension", set()),
    "I12.9": ("Hypertensive CKD with stage 1-4 or unspecified CKD", set()),
    "I11.0": ("Hypertensive heart disease with heart failure", set()),
    "I13.0": ("Hypertensive heart and CKD with heart failure and stage 1-4/unsp CKD", set()),
    "I50.22": ("Chronic systolic (congestive) heart failure", {"cc"}),
    "I50.23": ("Acute on chronic systolic (congestive) heart failure", {"mcc"}),
    "I48.91": ("Unspecified atrial fibrillation", set()),
    "I25.10": ("Atherosclerotic heart disease of native coronary artery w/o angina", set()),
    "I21.4": ("Non-ST elevation (NSTEMI) myocardial infarction", {"mcc"}),
    "I63.9": ("Cerebral infarction, unspecified", set()),
    "R07.9": ("Chest pain, unspecified", set()),
    "R07.89": ("Other chest pain", set()),
    "R00.2": ("Palpitations", set()),
    "R55": ("Syncope and collapse", set()),
    # Respiratory
    "J18.9": ("Pneumonia, unspecified organism", set()),
    "J12.82": ("Pneumonia due to coronavirus disease 2019", {"mcc"}),
    "U07.1": ("COVID-19", set()),
    "J44.0": ("COPD with (acute) lower respiratory infection", {"cc"}),
    "J44.1": ("COPD with (acute) exacerbation", {"cc"}),
    "J44.9": ("Chronic obstructive pulmonary disease, unspecified", set()),
    "J45.909": ("Unspecified asthma, uncomplicated", set()),
    "J96.01": ("Acute respiratory failure with hypoxia", {"mcc"}),
    "J06.9": ("Acute upper respiratory infection, unspecified", set()),
    "J02.9": ("Acute pharyngitis, unspecified", set()),
    "J02.0": ("Streptococcal pharyngitis", set()),
    "J30.9": ("Allergic rhinitis, unspecified", set()),
    "R05.9": ("Cough, unspecified", set()),
    "R50.9": ("Fever, unspecified", set()),
    # Digestive
    "K21.9": ("Gastro-esophageal reflux disease without esophagitis", set()),
    "K80.10": ("Calculus of gallbladder with chronic cholecystitis w/o obstruction", set()),
    "K80.00": ("Calculus of gallbladder with acute cholecystitis w/o obstruction", set()),
    "K80.12": ("Calculus of gallbladder w/ acute and chronic cholecystitis w/o obstruction", set()),
    "K35.80": ("Unspecified acute appendicitis", set()),
    "K92.2": ("Gastrointestinal hemorrhage, unspecified", set()),
    "K63.5": ("Polyp of colon", set()),
    "K57.30": ("Diverticulosis of large intestine w/o perforation/abscess w/o bleeding", set()),
    "A08.4": ("Viral intestinal infection, unspecified", set()),
    "R10.9": ("Unspecified abdominal pain", set()),
    "R10.31": ("Right lower quadrant pain", set()),
    "R10.11": ("Right upper quadrant pain", set()),
    # Genitourinary / renal
    "N39.0": ("Urinary tract infection, site not specified", set()),
    "R30.0": ("Dysuria", set()),
    "Z87.440": ("Personal history of urinary (tract) infections", set()),
    "N17.9": ("Acute kidney failure, unspecified", {"cc"}),
    "N18.30": ("Chronic kidney disease, stage 3 unspecified", set()),
    "N18.4": ("Chronic kidney disease, stage 4 (severe)", {"cc"}),
    "N18.6": ("End stage renal disease", {"mcc"}),
    "Z99.2": ("Dependence on renal dialysis", {"poa_exempt"}),
    # Musculoskeletal / injury
    "M54.50": ("Low back pain, unspecified", set()),
    "M54.16": ("Radiculopathy, lumbar region", set()),
    "M25.561": ("Pain in right knee", set()),
    "M25.562": ("Pain in left knee", set()),
    "M17.11": ("Unilateral primary osteoarthritis, right knee", set()),
    "M17.12": ("Unilateral primary osteoarthritis, left knee", set()),
    "M16.11": ("Unilateral primary osteoarthritis, right hip", set()),
    "M16.12": ("Unilateral primary osteoarthritis, left hip", set()),
    "M75.101": ("Unspecified rotator cuff tear, right shoulder, not traumatic", set()),
    "S52.501A": ("Unspecified fracture of lower end of right radius, initial, closed", set()),
    "S52.502A": ("Unspecified fracture of lower end of left radius, initial, closed", set()),
    "S93.401A": ("Sprain of unspecified ligament of right ankle, initial", set()),
    "S93.402A": ("Sprain of unspecified ligament of left ankle, initial", set()),
    "S72.001A": ("Fracture of unspecified part of neck of right femur, initial, closed", set()),
    "S72.002A": ("Fracture of unspecified part of neck of left femur, initial, closed", set()),
    "S01.81XA": ("Laceration w/o foreign body of other part of head, initial", set()),
    "W19.XXXA": ("Unspecified fall, initial encounter", set()),
    "W01.0XXA": ("Fall on same level from slipping/tripping w/o striking object, initial", set()),
    "W22.8XXA": ("Striking against or struck by other objects, initial", set()),
    # Nervous / mental
    "G43.909": ("Migraine, unspecified, not intractable, without status migrainosus", set()),
    "R51.9": ("Headache, unspecified", set()),
    "G93.41": ("Metabolic encephalopathy", {"mcc"}),
    "F33.1": ("Major depressive disorder, recurrent, moderate", set()),
    "F32.A": ("Depression, unspecified", set()),
    "F41.1": ("Generalized anxiety disorder", set()),
    "F43.23": ("Adjustment disorder with mixed anxiety and depressed mood", set()),
    "F17.210": ("Nicotine dependence, cigarettes, uncomplicated", set()),
    "G47.33": ("Obstructive sleep apnea (adult) (pediatric)", set()),
    "M19.90": ("Unspecified osteoarthritis, unspecified site", set()),
    "E55.9": ("Vitamin D deficiency, unspecified", set()),
    "Z95.1": ("Presence of aortocoronary bypass graft", {"poa_exempt"}),
    "Z86.73": ("Personal history of TIA and cerebral infarction w/o residual deficits", {"poa_exempt"}),
    "Z88.0": ("Allergy status to penicillin", {"poa_exempt"}),
    # Skin / eye / neoplasm
    "L57.0": ("Actinic keratosis", set()),
    "L82.1": ("Other seborrheic keratosis", set()),
    "D49.2": ("Neoplasm of unspecified behavior of bone, soft tissue, and skin", set()),
    "H25.13": ("Age-related nuclear cataract, bilateral", set()),
    "H52.4": ("Presbyopia", set()),
    "C34.90": ("Malignant neoplasm of unsp part of unsp bronchus or lung", set()),
    "Z51.11": ("Encounter for antineoplastic chemotherapy", set()),
    "Z51.12": ("Encounter for antineoplastic immunotherapy", set()),
    # Pregnancy
    "O80": ("Encounter for full-term uncomplicated delivery", {"poa_exempt"}),
    "Z37.0": ("Single live birth", {"poa_exempt"}),
    "Z3A.39": ("39 weeks gestation of pregnancy", {"poa_exempt"}),
    # Z codes / status
    "Z00.00": ("General adult medical exam without abnormal findings", set()),
    "Z00.01": ("General adult medical exam with abnormal findings", set()),
    "Z00.129": ("Routine child health exam without abnormal findings", set()),
    "Z23": ("Encounter for immunization", set()),
    "Z12.11": ("Encounter for screening for malignant neoplasm of colon", set()),
    "Z79.4": ("Long term (current) use of insulin", {"poa_exempt"}),
    "Z79.84": ("Long term (current) use of oral hypoglycemic drugs", {"poa_exempt"}),
    "Z79.01": ("Long term (current) use of anticoagulants", {"poa_exempt"}),
    "Z87.891": ("Personal history of nicotine dependence", {"poa_exempt"}),
    "Z68.30": ("Body mass index [BMI] 30.0-30.9, adult", {"poa_exempt"}),
    "Z96.651": ("Presence of right artificial knee joint", set()),
    "Y92.009": ("Unspecified place in unspecified non-institutional residence", {"poa_exempt"}),
}

# Codes that are commonly (and wrongly) submitted: deleted or non-billable
# "header" codes. Used to plant realistic "invalid diagnosis code" problems.
INVALID_ICD10_EXAMPLES = {
    "M54.5": "Non-billable header since 10/01/2021 - must use M54.50/M54.51/M54.59",
    "R05": "Non-billable since 10/01/2021 - must use R05.1-R05.9",
    "E11.6": "Non-billable category - requires 5th/6th character",
    "I50.2": "Non-billable category - requires 5th character",
    "M17.1": "Non-billable category - requires laterality",
    "J44": "Non-billable category - requires 4th character",
    "S52.501": "Missing 7th character (encounter type)",
    "N18.3": "Non-billable since 10/01/2020 - must use N18.30-N18.32",
}

# ---------------------------------------------------------------------------
# ICD-10-PCS inpatient procedure codes
# ---------------------------------------------------------------------------
ICD10_PCS = {
    "0SRC0J9": "Replacement of right knee joint with synthetic substitute, cemented, open",
    "0SRD0J9": "Replacement of left knee joint with synthetic substitute, cemented, open",
    "0SR90J9": "Replacement of right hip joint with synthetic substitute, cemented, open",
    "0SRB0J9": "Replacement of left hip joint with synthetic substitute, cemented, open",
    "0FT44ZZ": "Resection of gallbladder, percutaneous endoscopic approach",
    "0DTJ4ZZ": "Resection of appendix, percutaneous endoscopic approach",
    "10E0XZZ": "Delivery of products of conception, external approach",
    "027034Z": "Dilation of coronary artery, one artery, with drug-eluting intraluminal device, percutaneous",
    "4A023N7": "Measurement of cardiac sampling and pressure, left heart, percutaneous",
    "0QS604Z": "Reposition right upper femur with internal fixation device, open",
    "0QS704Z": "Reposition left upper femur with internal fixation device, open",
    "0DB68ZX": "Excision of stomach, via natural/artificial opening endoscopic, diagnostic",
    "30233N1": "Transfusion of nonautologous red blood cells into peripheral vein, percutaneous",
    "5A1945Z": "Respiratory ventilation, 24-96 consecutive hours",
}

# ---------------------------------------------------------------------------
# CPT / HCPCS Level II
#   code: (short description, professional charge, facility charge)
#   A charge of None means the code is not normally billed in that setting.
# ---------------------------------------------------------------------------
CPT_HCPCS = {
    # Office / outpatient E/M
    "99202": ("Office visit, new patient, straightforward", 165, None),
    "99203": ("Office visit, new patient, low complexity", 245, None),
    "99204": ("Office visit, new patient, moderate complexity", 375, None),
    "99205": ("Office visit, new patient, high complexity", 480, None),
    "99212": ("Office visit, established, straightforward", 120, None),
    "99213": ("Office visit, established, low complexity", 185, None),
    "99214": ("Office visit, established, moderate complexity", 270, None),
    "99215": ("Office visit, established, high complexity", 380, None),
    # Emergency department
    "99283": ("ED visit, low medical decision making", 285, 1450),
    "99284": ("ED visit, moderate medical decision making", 465, 2350),
    "99285": ("ED visit, high medical decision making", 690, 3850),
    # Hospital inpatient E/M
    "99222": ("Initial hospital care, moderate complexity", 330, None),
    "99223": ("Initial hospital care, high complexity", 455, None),
    "99231": ("Subsequent hospital care, straightforward/low", 110, None),
    "99232": ("Subsequent hospital care, moderate", 175, None),
    "99233": ("Subsequent hospital care, high", 255, None),
    "99238": ("Hospital discharge day management, 30 min or less", 165, None),
    "99239": ("Hospital discharge day management, more than 30 min", 235, None),
    # Preventive
    "99392": ("Preventive visit, established, age 1-4", 215, None),
    "99393": ("Preventive visit, established, age 5-11", 220, None),
    "99394": ("Preventive visit, established, age 12-17", 235, None),
    "99395": ("Preventive visit, established, age 18-39", 260, None),
    "99396": ("Preventive visit, established, age 40-64", 290, None),
    "G0438": ("Annual wellness visit, initial", 295, None),
    "G0439": ("Annual wellness visit, subsequent", 215, None),
    # Immunizations
    "90460": ("Immunization admin through age 18 w/ counseling, first component", 42, None),
    "90461": ("Immunization admin through age 18 w/ counseling, each addl component", 28, None),
    "90471": ("Immunization administration, first vaccine", 38, None),
    "90472": ("Immunization administration, each additional vaccine", 26, None),
    "G0008": ("Administration of influenza virus vaccine", 38, None),
    "90656": ("Influenza vaccine, trivalent, preservative free, IM", 48, None),
    "90662": ("Influenza vaccine, high-dose (enhanced immunogenicity), IM", 95, None),
    "90653": ("Influenza vaccine, adjuvanted, IM", 88, None),
    "90707": ("MMR vaccine, live, subcutaneous", 115, None),
    "90700": ("DTaP vaccine, younger than 7 years, IM", 62, None),
    "90713": ("Poliovirus vaccine, inactivated (IPV)", 64, None),
    "90716": ("Varicella vaccine, live, subcutaneous", 195, None),
    "90744": ("Hepatitis B vaccine, pediatric/adolescent, IM", 48, None),
    "90633": ("Hepatitis A vaccine, pediatric/adolescent, 2 dose, IM", 72, None),
    "90734": ("Meningococcal conjugate vaccine (MenACWY), IM", 185, None),
    "90651": ("HPV vaccine, 9-valent, IM", 305, None),
    "90715": ("Tdap vaccine, 7 years or older, IM", 78, None),
    "90750": ("Zoster (shingles) vaccine, recombinant, IM", 245, None),
    # Laboratory
    "36415": ("Routine venipuncture", 20, 35),
    "80048": ("Basic metabolic panel", 55, 145),
    "80053": ("Comprehensive metabolic panel", 75, 210),
    "80061": ("Lipid panel", 70, 185),
    "83036": ("Hemoglobin A1c", 55, 140),
    "84443": ("Thyroid stimulating hormone (TSH)", 80, 195),
    "85025": ("Complete blood count with automated differential", 45, 120),
    "81003": ("Urinalysis, automated, without microscopy", 18, 55),
    "87086": ("Urine culture, quantitative colony count", 60, 165),
    "87880": ("Strep A antigen, rapid immunoassay", 45, None),
    "84484": ("Troponin, quantitative", 95, 285),
    "85610": ("Prothrombin time (PT)", 25, 90),
    "87635": ("SARS-CoV-2 amplified probe technique (PCR)", 150, 260),
    "87804": ("Influenza antigen, rapid immunoassay", 50, 120),
    "88305": ("Surgical pathology, gross and microscopic, level IV", 185, 420),
    # Radiology / cardiology diagnostics
    "71046": ("Chest X-ray, 2 views", 210, 420),
    "73110": ("Wrist X-ray, 3 or more views", 185, 380),
    "73562": ("Knee X-ray, 3 views", 180, 390),
    "72100": ("Lumbosacral spine X-ray, 2-3 views", 190, 410),
    "70450": ("CT head/brain without contrast", 420, 2250),
    "74177": ("CT abdomen and pelvis with contrast", 650, 3900),
    "73721": ("MRI lower extremity joint without contrast", 560, 2650),
    "76705": ("Ultrasound abdomen, limited", 260, 690),
    "93000": ("ECG, routine 12-lead, with interpretation and report", 85, None),
    "93005": ("ECG, routine 12-lead, tracing only", None, 185),
    "93010": ("ECG, routine 12-lead, interpretation and report only", 32, None),
    "93306": ("Echocardiography, transthoracic, complete with Doppler", 1450, 2900),
    # Procedures
    "20610": ("Arthrocentesis/injection, major joint, without ultrasound", 265, None),
    "J3301": ("Injection, triamcinolone acetonide, per 10 mg", 12, 30),
    "11102": ("Tangential biopsy of skin, single lesion", 215, None),
    "17000": ("Destruction of premalignant lesion, first lesion", 165, None),
    "17003": ("Destruction of premalignant lesions, 2-14, each", 26, None),
    "12002": ("Simple repair of superficial wound, 2.6-7.5 cm", 385, 980),
    "25600": ("Closed treatment distal radial fracture, without manipulation", 640, None),
    "29125": ("Application of short arm splint, static", 150, None),
    "45378": ("Colonoscopy, diagnostic", 1150, 3350),
    "45380": ("Colonoscopy with biopsy, single or multiple", 1290, 3700),
    "G0121": ("Colorectal cancer screening; colonoscopy, not high risk", 1150, 3350),
    "27447": ("Total knee arthroplasty", 6850, None),
    "47562": ("Laparoscopic cholecystectomy", 3250, None),
    "44970": ("Laparoscopic appendectomy", 2900, None),
    "95004": ("Percutaneous allergy skin tests, each allergen", 12, None),
    # Therapy
    "97161": ("PT evaluation, low complexity", 220, 340),
    "97162": ("PT evaluation, moderate complexity", 245, 380),
    "97110": ("Therapeutic exercise, each 15 minutes", 95, 165),
    "97112": ("Neuromuscular re-education, each 15 minutes", 98, 170),
    "97140": ("Manual therapy techniques, each 15 minutes", 90, 160),
    "97530": ("Therapeutic activities, each 15 minutes", 102, 175),
    # Behavioral health
    "90791": ("Psychiatric diagnostic evaluation", 325, None),
    "90832": ("Psychotherapy, 30 minutes", 140, None),
    "90834": ("Psychotherapy, 45 minutes", 200, None),
    "90837": ("Psychotherapy, 60 minutes", 265, None),
    # Eye
    "92004": ("Eye exam, new patient, comprehensive", 285, None),
    "92014": ("Eye exam, established patient, comprehensive", 240, None),
    # Facility-only services (UB-04)
    "96360": ("IV infusion, hydration, initial 31 min to 1 hour", None, 420),
    "96361": ("IV infusion, hydration, each additional hour", None, 185),
    "96374": ("IV push, single or initial substance/drug", None, 465),
    "96375": ("IV push, each additional sequential new drug", None, 185),
    "96413": ("Chemotherapy IV infusion, up to 1 hour, single/initial drug", None, 980),
    "96415": ("Chemotherapy IV infusion, each additional hour", None, 210),
    "96417": ("Chemotherapy IV infusion, each additional sequential infusion, up to 1 hour", None, 420),
    "G0378": ("Hospital observation service, per hour", None, 62),
    "90999": ("Unlisted dialysis procedure, inpatient or outpatient", None, 465),
    "J9271": ("Injection, pembrolizumab, 1 mg", None, 112),
    "J9305": ("Injection, pemetrexed, not otherwise specified, 10 mg", None, 85),
    "J9045": ("Injection, carboplatin, 50 mg", None, 45),
    "J2405": ("Injection, ondansetron HCl, per 1 mg", None, 6),
    "J1885": ("Injection, ketorolac tromethamine, per 15 mg", None, 32),
    "J7030": ("Infusion, normal saline solution, 1000 cc", None, 48),
    "J1100": ("Injection, dexamethasone sodium phosphate, 1 mg", None, 5),
    "Q4081": ("Injection, epoetin alfa, 100 units (ESRD on dialysis)", None, 19),
}

# National Drug Codes (11-digit 5-4-2 billing format) reported with drug and
# vaccine lines as "N4<NDC> <unit qualifier><quantity>" (CMS-1500 box 24 shaded
# area / UB-04 FL43). Every NDC below was verified against the FDA NDC Directory,
# DailyMed and the CMS ASP NDC-HCPCS crosswalk (or the CDC vaccine NDC tables)
# in December 2026. Values: (NDC, unit qualifier, quantity per HCPCS/CPT unit).
#   ML = milliliters, UN = units (vials of powder are reported as whole vials).
NDC_FOR_HCPCS = {
    "J3301": ("00003029305", "ML", 0.25),    # Kenalog-40, 40 mg/mL 1 mL vial; 10 mg = 0.25 mL
    "90707": ("00006468100", "ML", 0.5),     # M-M-R II, 10 single-dose vials
    "90716": ("00006482700", "ML", 0.5),     # Varivax, 10 single-dose vials
    "90700": ("49281028610", "ML", 0.5),     # Daptacel, 10 single-dose vials
    "90713": ("49281086010", "ML", 0.5),     # IPOL, 5 mL multi-dose vial
    "90744": ("00006409302", "ML", 0.5),     # Recombivax HB pediatric, 10 syringes
    "90633": ("58160082552", "ML", 0.5),     # Havrix pediatric, 10 syringes
    "90715": ("58160084252", "ML", 0.5),     # Boostrix, 10 syringes
    "90734": ("58160082730", "ML", 0.5),     # Menveo (MenACWY-CRM), 10 vials
    "90651": ("00006412102", "ML", 0.5),     # Gardasil 9, 10 syringes
    "90750": ("58160084952", "ML", 0.5),     # Shingrix, 10 syringes
    "J2405": ("00409475503", "ML", 0.5),     # ondansetron 4 mg/2 mL vials (Hospira); 1 mg = 0.5 mL
    "J1885": ("25021070101", "ML", 0.5),     # ketorolac 30 mg/mL (Sagent); 15 mg = 0.5 mL
    "J1100": ("63323016501", "ML", 0.25),    # dexamethasone 4 mg/mL (Fresenius Kabi); 1 mg = 0.25 mL
    "J7030": ("00338004904", "ML", 1000),    # 0.9% NaCl 1000 mL bag (Baxter)
    "J9271": ("00006302602", "ML", 0.04),    # Keytruda 100 mg/4 mL; 1 mg = 0.04 mL
    "J9305": ("00002762301", "UN", 0.02),    # Alimta 500 mg vial (powder); 10 mg = 1/50 vial
    "J9045": ("00703424801", "ML", 5),       # carboplatin 10 mg/mL 45 mL vial (Teva); 50 mg = 5 mL
    "Q4081": ("55513014410", "ML", 0.01),    # Epogen 10,000 U/mL vials; 100 U = 0.01 mL
}
# Separately payable drugs supplied in single-dose containers (billing units per
# container). Medicare requires JZ (nothing discarded) or a separate JW line for the
# discarded amount on these (CMS JW/JZ policy; ESRD facilities since 1/1/2025).
SINGLE_DOSE_UNITS = {"Q4081": 100, "J9271": 100, "J9305": 50, "J3301": 4}
# Seasonal influenza vaccine (CPT 90656, Fluzone trivalent 0.5 mL syringes, carton
# of 10): the NDC changes every season (July-June). Key = first year of the season.
FLU_90656_NDC = {2025: "49281042550", 2026: "49281042650"}


def ndc_for(code, units, service_date):
    """Return the NDC supplemental string for a drug/vaccine line, or None."""
    import math
    if code == "90656":
        season = service_date.year if service_date.month >= 7 else service_date.year - 1
        ndc = FLU_90656_NDC.get(season)
        return f"N4{ndc} ML{0.5 * units:g}" if ndc else None
    if code not in NDC_FOR_HCPCS:
        return None
    ndc, unit, per = NDC_FOR_HCPCS[code]
    qty = per * units
    qty = math.ceil(qty - 1e-9) if unit == "UN" else round(qty, 3)
    return f"N4{ndc} {unit}{qty:g}"


# ---------------------------------------------------------------------------
# UB-04 revenue codes (NUBC) with the standard abbreviated descriptions that
# hospitals print in FL43, and a default per-unit charge used when the line has
# no HCPCS code.
# ---------------------------------------------------------------------------
REVENUE_CODES = {
    "0120": ("ROOM-BOARD/SEMI", 2150),
    "0122": ("OB/2BED", 2350),
    "0200": ("ICU", 5400),
    "0206": ("ICU/INTERMEDIATE", 3600),
    "0250": ("PHARMACY", 0),
    "0251": ("DRUGS/GENERIC", 0),
    "0252": ("DRUGS/NONGENERIC", 0),
    "0258": ("IV SOLUTIONS", 0),
    "0260": ("IV THERAPY", 0),
    "0270": ("MED-SUR SUPPLIES", 0),
    "0271": ("NONSTERILE SUPPLY", 0),
    "0272": ("STERILE SUPPLY", 0),
    "0278": ("SUPPLY/IMPLANTS", 0),
    "0300": ("LABORATORY", 0),
    "0301": ("LAB/CHEMISTRY", 0),
    "0302": ("LAB/IMMUNOLOGY", 0),
    "0305": ("LAB/HEMATOLOGY", 0),
    "0306": ("LAB/BACT-MICRO", 0),
    "0307": ("LAB/UROLOGY", 0),
    "0310": ("PATHOLOGY LAB", 0),
    "0320": ("DX X-RAY", 0),
    "0324": ("DX X-RAY/CHEST", 0),
    "0335": ("CHEMOTHERAPY/IV", 0),
    "0350": ("CT SCAN", 0),
    "0351": ("CT SCAN/HEAD", 0),
    "0352": ("CT SCAN/BODY", 0),
    "0360": ("OR SERVICES", 0),
    "0370": ("ANESTHESIA", 0),
    "0381": ("BLOOD/PKD RED", 0),
    "0391": ("BLOOD/ADMIN", 0),
    "0402": ("ULTRASOUND", 0),
    "0410": ("RESPIRATORY SVC", 0),
    "0412": ("INHALATION SVC", 0),
    "0420": ("PHYSICAL THERP", 0),
    "0424": ("PHYS THERP/EVAL", 0),
    "0430": ("OCCUPATION THER", 0),
    "0434": ("OCCUP THERP/EVAL", 0),
    "0440": ("SPEECH PATHOLOGY", 0),
    "0444": ("SPEECH PATH/EVAL", 0),
    "0460": ("PULMONARY FUNC", 0),
    "0450": ("EMERG ROOM", 0),
    "0480": ("CARDIOLOGY", 0),
    "0481": ("CARDIAC CATH LAB", 0),
    "0483": ("ECHOCARDIOLOGY", 0),
    "0610": ("MRI", 0),
    "0634": ("EPO/<10,000 UNITS", 0),
    "0635": ("EPO/10,000+ UNITS", 0),
    "0636": ("DRUGS/DETAIL CODE", 0),
    "0710": ("RECOVERY ROOM", 0),
    "0720": ("LABOR ROOM/DELIVERY", 0),
    "0730": ("EKG/ECG", 0),
    "0731": ("TELEMETRY", 0),
    "0750": ("GASTR-INTS SVS", 0),
    "0762": ("OBSERVATION ROOM", 0),
    "0821": ("HEMO/COMPOSITE", 0),
    "0921": ("PERI VASCUL LAB", 0),
    "0942": ("EDUC/TRAINING", 0),
}

# ---------------------------------------------------------------------------
# CMS place-of-service codes used on the CMS-1500 (box 24B)
# ---------------------------------------------------------------------------
PLACE_OF_SERVICE = {
    "02": "Telehealth provided other than in patient's home",
    "10": "Telehealth provided in patient's home",
    "11": "Office",
    "20": "Urgent care facility",
    "21": "Inpatient hospital",
    "22": "On campus - outpatient hospital",
    "23": "Emergency room - hospital",
    "24": "Ambulatory surgical center",
    "81": "Independent laboratory",
}

# Common CPT/HCPCS modifiers used in the dataset
MODIFIERS = {
    "25": "Significant, separately identifiable E/M service on same day",
    "26": "Professional component",
    "33": "Preventive service",
    "59": "Distinct procedural service",
    "95": "Synchronous telemedicine service",
    "GP": "Services delivered under an outpatient physical therapy plan of care",
    "PT": "Colorectal cancer screening test converted to diagnostic",
    "RT": "Right side",
    "LT": "Left side",
    "XS": "Separate structure",
    "QW": "CLIA-waived test",
    "SL": "State-supplied vaccine (Vaccines for Children program)",
    "JA": "Administered intravenously",
    "G4": "Most recent URR reading of 70 to 74.9",
    "G5": "Most recent URR reading of 75 or greater",
    "V5": "Vascular access: any vascular catheter",
    "V6": "Vascular access: arteriovenous graft",
    "V7": "Vascular access: arteriovenous fistula",
    "JW": "Drug amount discarded/not administered to any patient",
    "JZ": "Zero drug amount discarded/not administered to any patient",
}

# UB-04 code sets (subset)
ADMISSION_TYPE = {"1": "Emergency", "2": "Urgent", "3": "Elective", "4": "Newborn",
                  "9": "Information not available"}
POINT_OF_ORIGIN = {
    "1": "Non-health care facility point of origin",
    "2": "Clinic or physician's office",
    "4": "Transfer from a hospital",
}
DISCHARGE_STATUS = {
    "01": "Discharged to home or self care",
    "03": "Discharged to skilled nursing facility",
    "06": "Discharged to home under care of home health service",
    "62": "Discharged to inpatient rehabilitation facility",
}
TYPE_OF_BILL = {
    "0111": "Hospital inpatient, admit through discharge claim",
    "0131": "Hospital outpatient, admit through discharge claim",
    "0141": "Hospital non-patient (referenced diagnostic services)",
    "0721": "Clinic - hospital-based or independent renal dialysis facility",
}
VALUE_CODES = {"48": "Hemoglobin reading", "80": "Covered days", "A8": "Patient weight (kg)",
               "A9": "Patient height (cm)", "D5": "Result of last Kt/V reading"}
OCCURRENCE_CODES = {"05": "Accident/no medical or liability coverage", "11": "Onset of symptoms/illness",
                    "35": "Date treatment started for physical therapy", "51": "Date of last Kt/V reading"}
CONDITION_CODES = {"71": "Full care in unit (hemodialysis)", "D1": "Claim change: changes to charges",
                   "D2": "Claim change: revenue codes/HCPCS", "D9": "Claim change: any other change"}

# Vaccine product codes (billed at $0.00 with modifier SL when state-supplied
# through the Vaccines for Children program, i.e. Medicaid patients under 19)
VACCINE_PRODUCTS = {"90633", "90651", "90653", "90656", "90662", "90700", "90707", "90713", "90715",
                    "90716", "90734", "90744", "90750"}
# Laboratory tests performed with CLIA-waived kits in an office (modifier QW for Medicare)
CLIA_WAIVED = {"87880", "87804"}


def is_lab_test(code):
    """Pathology/laboratory CPT range 80047-89398 (needs a CLIA number on the claim)."""
    return code.isdigit() and 80047 <= int(code) <= 89398


def icd_description(code: str) -> str:
    return ICD10_CM[code][0]


def icd_flags(code: str) -> set:
    return ICD10_CM[code][1]
