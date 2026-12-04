"""Synthetic people, addresses, provider organizations and identifiers.

Everything here is fake. NPIs pass the official Luhn check-digit rule (so they
look valid to a validator) but are randomly generated and are not intended to
match any real provider.
"""

from .reference.geography import STREET_NAMES, STREET_SUFFIXES, UNIT_PREFIXES

FIRST_NAMES_F = [
    "MARIA", "JENNIFER", "LINDA", "PATRICIA", "ELIZABETH", "SUSAN", "JESSICA", "SARAH", "KAREN",
    "NANCY", "LISA", "BETTY", "MARGARET", "SANDRA", "ASHLEY", "KIMBERLY", "EMILY", "DONNA",
    "MICHELLE", "CAROL", "AMANDA", "MELISSA", "DEBORAH", "STEPHANIE", "ROSA", "GUADALUPE",
    "AISHA", "FATIMA", "PRIYA", "MEI", "LIN", "NGOC", "KEISHA", "TAMIKA", "SOFIA", "ISABELLA",
    "OLIVIA", "EMMA", "AVA", "MIA", "CHLOE", "ZOE", "NORA", "HANNAH", "YESENIA", "ANA",
    "DOROTHY", "RUTH", "SHIRLEY", "JOAN", "EVELYN", "GLORIA", "FRANCES", "MARTHA",
]
FIRST_NAMES_M = [
    "JAMES", "ROBERT", "JOHN", "MICHAEL", "DAVID", "WILLIAM", "RICHARD", "JOSEPH", "THOMAS",
    "CHARLES", "CHRISTOPHER", "DANIEL", "MATTHEW", "ANTHONY", "MARK", "DONALD", "STEVEN",
    "PAUL", "ANDREW", "JOSHUA", "KEVIN", "BRIAN", "GEORGE", "TIMOTHY", "JOSE", "LUIS",
    "CARLOS", "JUAN", "MIGUEL", "AHMED", "OMAR", "RAJ", "ARJUN", "WEI", "MINH", "HIEU",
    "DESHAWN", "MALIK", "TERRELL", "ETHAN", "NOAH", "LIAM", "MASON", "LUCAS", "ELIJAH",
    "AIDEN", "MATEO", "SAMUEL", "HAROLD", "WALTER", "ARTHUR", "EUGENE", "RALPH", "FRANK",
]
LAST_NAMES = [
    "SMITH", "JOHNSON", "WILLIAMS", "BROWN", "JONES", "GARCIA", "MILLER", "DAVIS", "RODRIGUEZ",
    "MARTINEZ", "HERNANDEZ", "LOPEZ", "GONZALEZ", "WILSON", "ANDERSON", "THOMAS", "TAYLOR",
    "MOORE", "JACKSON", "MARTIN", "LEE", "PEREZ", "THOMPSON", "WHITE", "HARRIS", "SANCHEZ",
    "CLARK", "RAMIREZ", "LEWIS", "ROBINSON", "WALKER", "YOUNG", "ALLEN", "KING", "WRIGHT",
    "SCOTT", "TORRES", "NGUYEN", "HILL", "FLORES", "GREEN", "ADAMS", "NELSON", "BAKER",
    "HALL", "RIVERA", "CAMPBELL", "MITCHELL", "CARTER", "ROBERTS", "PATEL", "SHAH", "KHAN",
    "CHEN", "WANG", "KIM", "PARK", "TRAN", "LE", "PHAM", "OKAFOR", "MENSAH", "ABDULLAH",
    "HUSSAIN", "COHEN", "MURPHY", "SULLIVAN", "KOWALSKI", "NOWAK", "PETERSON", "JENSEN",
    "OLSON", "LARSON", "MORALES", "REYES", "CRUZ", "ORTIZ", "GUTIERREZ", "CHAVEZ", "RUIZ",
    "WASHINGTON", "BUTLER", "BROOKS", "WATSON", "BENNETT", "GRAY", "JAMES", "WATTS",
]
# Harder name shapes used at moderate/hard difficulty
TRICKY_LAST_NAMES = [
    "O'BRIEN", "O'CONNOR", "MCDONALD", "DE LA CRUZ", "VAN DYKE", "SAINT-JOHN",
    "GARCIA-LOPEZ", "SMITH-JONES", "D'ANGELO", "MACKENZIE", "DEL ROSARIO", "AL-RASHID",
]
SUFFIXES = ["JR", "SR", "II", "III"]


def luhn_npi_check_digit(first9: str) -> str:
    """NPI check digit: Luhn over the prefix '80840' + first 9 digits."""
    digits = "80840" + first9
    total = 0
    # double every second digit from the right (starting with the rightmost,
    # since the check digit will be appended after it)
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - total % 10) % 10)


def is_valid_npi(npi: str) -> bool:
    return (len(npi) == 10 and npi.isdigit() and npi[0] in "12"
            and luhn_npi_check_digit(npi[:9]) == npi[9])


def make_npi(rng, entity_type=1) -> str:
    first9 = str(entity_type) + "".join(rng.choice("0123456789") for _ in range(8))
    return first9 + luhn_npi_check_digit(first9)


def make_ein(rng) -> str:
    prefix = rng.choice(["20", "26", "27", "31", "35", "36", "38", "39", "41", "45", "46",
                         "47", "51", "52", "54", "56", "58", "61", "62", "71", "74", "75",
                         "81", "82", "83", "84", "86", "87", "88", "91", "93", "95"])
    return prefix + "-" + "".join(rng.choice("0123456789") for _ in range(7))


def phone(rng, area_code) -> str:
    # 555-0100..0199 is reserved for fictional use
    return f"({area_code}) 555-01{rng.randint(0, 99):02d}"


def street_address(rng, allow_unit=True):
    number = rng.randint(100, 9899)
    line1 = f"{number} {rng.choice(STREET_NAMES)} {rng.choice(STREET_SUFFIXES)}"
    if rng.random() < 0.15:
        line1 = f"{number} {rng.choice(['N', 'S', 'E', 'W'])} {rng.choice(STREET_NAMES)} {rng.choice(STREET_SUFFIXES)}"
    if allow_unit and rng.random() < 0.2:
        line1 += f" {rng.choice(UNIT_PREFIXES)} {rng.randint(1, 450)}"
    return line1


def address_in(rng, city_info, allow_unit=True):
    city, state, zips, *_ = city_info
    return {"line1": street_address(rng, allow_unit), "line2": None,
            "city": city, "state": state, "zip": rng.choice(zips)}


def person_name(rng, sex, tricky=False, last=None):
    first = rng.choice(FIRST_NAMES_F if sex == "F" else FIRST_NAMES_M)
    if last is None:
        last = rng.choice(TRICKY_LAST_NAMES) if (tricky and rng.random() < 0.5) else rng.choice(LAST_NAMES)
    mi = rng.choice("ABCDEFGHJKLMNPRSTW") if rng.random() < 0.7 else None
    suffix = rng.choice(SUFFIXES) if (sex == "M" and rng.random() < (0.12 if tricky else 0.04)) else None
    return {"last": last, "first": first, "middle_initial": mi, "suffix": suffix}


def format_name_last_first(name, include_mi=True):
    """'LAST SUFFIX, FIRST MI' - the NUCC/NUBC convention for printed names."""
    last = name["last"] + (f" {name['suffix']}" if name.get("suffix") else "")
    s = f"{last}, {name['first']}"
    if include_mi and name.get("middle_initial"):
        s += f" {name['middle_initial']}"
    return s


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------
# specialty: (credential choices, taxonomy code, org-name templates)
SPECIALTIES = {
    "Family Medicine": (["MD", "DO", "NP", "PA-C"], "207Q00000X",
                        ["{city} FAMILY MEDICINE", "{place} PRIMARY CARE", "{last} FAMILY PRACTICE"]),
    "Internal Medicine": (["MD", "DO"], "207R00000X",
                          ["{place} INTERNAL MEDICINE", "{city} INTERNAL MEDICINE ASSOCIATES"]),
    "Pediatrics": (["MD", "DO", "NP"], "208000000X",
                   ["{place} PEDIATRICS", "{city} CHILDRENS CLINIC"]),
    "Cardiology": (["MD", "DO"], "207RC0000X",
                   ["{place} CARDIOLOGY ASSOCIATES", "{city} HEART AND VASCULAR"]),
    "Orthopedic Surgery": (["MD", "DO"], "207X00000X",
                           ["{place} ORTHOPEDIC GROUP", "{city} BONE AND JOINT"]),
    "Dermatology": (["MD", "DO", "PA-C"], "207N00000X",
                    ["{place} DERMATOLOGY", "{city} SKIN AND CANCER CENTER"]),
    "Physical Therapy": (["PT, DPT"], "225100000X",
                         ["{place} PHYSICAL THERAPY", "{city} SPORTS AND SPINE REHAB"]),
    "Psychology": (["PSYD", "PHD", "LCSW", "LPC"], "103T00000X",
                   ["{place} BEHAVIORAL HEALTH", "{city} COUNSELING CENTER"]),
    "Emergency Medicine": (["MD", "DO"], "207P00000X",
                           ["{place} EMERGENCY PHYSICIANS", "{city} EMERGENCY MEDICINE GROUP"]),
    "Hospitalist": (["MD", "DO"], "208M00000X",
                    ["{place} HOSPITALIST GROUP", "{city} INPATIENT PHYSICIANS"]),
    "General Surgery": (["MD", "DO"], "208600000X",
                        ["{place} SURGICAL ASSOCIATES", "{city} GENERAL SURGERY"]),
    "Radiology": (["MD", "DO"], "2085R0202X",
                  ["{place} RADIOLOGY ASSOCIATES", "{city} IMAGING PHYSICIANS"]),
    "Gastroenterology": (["MD", "DO"], "207RG0100X",
                         ["{place} GASTROENTEROLOGY", "{city} DIGESTIVE HEALTH"]),
    "Allergy": (["MD", "DO"], "207K00000X",
                ["{place} ALLERGY AND ASTHMA", "{city} ALLERGY CLINIC"]),
    "Ophthalmology": (["MD", "OD"], "207W00000X",
                      ["{place} EYE ASSOCIATES", "{city} VISION CENTER"]),
    "Clinical Laboratory": ([], "291U00000X",
                            ["{place} DIAGNOSTIC LABORATORIES", "{city} CLINICAL LAB"]),
    "Hematology Oncology": (["MD", "DO"], "207RH0003X",
                            ["{place} CANCER CENTER", "{city} ONCOLOGY ASSOCIATES"]),
    "Nephrology": (["MD", "DO"], "207RN0300X",
                   ["{place} KIDNEY CARE", "{city} NEPHROLOGY ASSOCIATES"]),
    "Urgent Care": (["MD", "DO", "NP", "PA-C"], "261QU0200X",
                    ["{place} URGENT CARE", "{city} WALK-IN CLINIC"]),
}
PLACE_WORDS = ["RIVERSIDE", "LAKEVIEW", "NORTHGATE", "SUMMIT", "PINECREST", "WESTSIDE", "EASTWOOD",
               "MAPLEWOOD", "STONEBRIDGE", "CEDAR HILLS", "GREENVALLEY", "HARBOR POINT", "OAK PARK",
               "PRAIRIE VIEW", "SILVER CREEK", "BRIDGEWATER", "FAIRMONT", "HIGHLAND PARK"]
HOSPITAL_TEMPLATES = ["{place} REGIONAL MEDICAL CENTER", "{place} COMMUNITY HOSPITAL",
                      "{city} GENERAL HOSPITAL", "ST {saint} HOSPITAL", "{place} HEALTH SYSTEM",
                      "{place} MEMORIAL HOSPITAL"]
SAINTS = ["ANNE", "BRENDAN", "CLARE", "DOMINIC", "ELIAS", "GABRIEL", "HELENA", "JUDE", "LUCIA",
          "MATTHIAS", "RAPHAEL", "SEBASTIAN", "TERESA", "VINCENT"]
HOSPITAL_TAXONOMY = "282N00000X"   # General acute care hospital
RENAL_TAXONOMY = "261QE0700X"      # End-stage renal disease treatment clinic


def clinician(rng, specialty, city_info):
    creds, taxonomy, _ = SPECIALTIES[specialty]
    sex = rng.choice("MF")
    name = person_name(rng, sex)
    name["suffix"] = None
    return {"name": name, "credential": rng.choice(creds) if creds else None,
            "npi": make_npi(rng, 1), "taxonomy": taxonomy, "specialty": specialty}


def provider_org(rng, specialty, city_info, area_code):
    _, taxonomy, templates = SPECIALTIES[specialty]
    name = rng.choice(templates).format(city=city_info[0], place=rng.choice(PLACE_WORDS),
                                        last=rng.choice(LAST_NAMES))
    suffix = rng.choice(["", " LLC", " PC", " PA", " PLLC", " INC"])
    return {"name": (name + suffix).strip(), "address": address_in(rng, city_info, allow_unit=False),
            "phone": phone(rng, area_code), "npi": make_npi(rng, 2), "ein": make_ein(rng),
            "taxonomy": taxonomy}


def hospital(rng, city_info, area_code, renal=False):
    if renal:
        name = f"{rng.choice(PLACE_WORDS)} DIALYSIS CENTER"
        taxonomy = RENAL_TAXONOMY
    else:
        name = rng.choice(HOSPITAL_TEMPLATES).format(city=city_info[0], place=rng.choice(PLACE_WORDS),
                                                     saint=rng.choice(SAINTS))
        taxonomy = HOSPITAL_TAXONOMY
    addr = address_in(rng, city_info, allow_unit=False)
    if not renal and rng.random() < 0.5:
        addr["line1"] = f"{rng.randint(100, 4999)} {rng.choice(['MEDICAL CENTER DR', 'HOSPITAL DR', 'HEALTH PKWY', 'WELLNESS WAY'])}"
    return {"name": name, "address": addr, "phone": phone(rng, area_code), "npi": make_npi(rng, 2),
            "ein": make_ein(rng), "taxonomy": taxonomy}
