"""Payer (insurance company / government program) catalog.

Payer *names* are real organizations so that documents look like real-world
claims. Claim mailing addresses (PO boxes) and most member/group numbers are
synthetic. Electronic payer IDs listed here are the commonly published ones,
used only for realism.
"""

from .geography import MAC_BY_STATE, MAC_CLAIMS_OFFICE, TRICARE_WEST

# name, claims city/state/zip for the (synthetic) PO box, EDI payer id,
# member-id format key, typical plan names
COMMERCIAL = [
    ("AETNA", ("EL PASO", "TX", "79998"), "60054", "aetna",
     ["AETNA OPEN ACCESS MANAGED CHOICE", "AETNA CHOICE POS II", "AETNA HMO"]),
    ("UNITEDHEALTHCARE", ("ATLANTA", "GA", "30374"), "87726", "uhc",
     ["UHC CHOICE PLUS", "UHC NAVIGATE HMO", "UHC OPTIONS PPO"]),
    ("CIGNA HEALTHCARE", ("CHATTANOOGA", "TN", "37422"), "62308", "cigna",
     ["CIGNA OPEN ACCESS PLUS", "CIGNA LOCALPLUS", "CIGNA CONNECT"]),
    ("OSCAR HEALTH", ("SAN ANTONIO", "TX", "78265"), None, "oscar",
     ["OSCAR SILVER EPO", "OSCAR BRONZE CLASSIC"]),
    ("AMBETTER FROM CENTENE", ("FARMINGTON", "MO", "63640"), None, "ambetter",
     ["AMBETTER BALANCED CARE", "AMBETTER ESSENTIAL CARE"]),
]
# rough national market share among the non-Blue commercial insurers above
COMMERCIAL_WEIGHTS = [3.0, 3.5, 2.5, 0.8, 0.9]
BCBS_PLANS = ["PPO", "BLUE CHOICE HMO", "BLUECARD PPO", "EPO"]

MEDICARE_ADVANTAGE = [
    ("HUMANA MEDICARE", ("LOUISVILLE", "KY", "40512"), "61101", "humana",
     ["HUMANA GOLD PLUS HMO", "HUMANA CHOICE PPO"]),
    ("UNITEDHEALTHCARE MEDICARE", ("SALT LAKE CITY", "UT", "84130"), "87726", "uhc_ma",
     ["AARP MEDICARE ADVANTAGE CHOICE PPO", "AARP MEDICARE ADVANTAGE HMO"]),
    ("AETNA MEDICARE", ("LEXINGTON", "KY", "40512"), "60054", "aetna",
     ["AETNA MEDICARE PREMIER PPO", "AETNA MEDICARE ELITE HMO"]),
    ("WELLCARE MEDICARE", ("TAMPA", "FL", "33631"), "14163", "wellcare",
     ["WELLCARE NO PREMIUM HMO", "WELLCARE GIVEBACK PPO"]),
]

# Medigap (Medicare supplement) insurers: name, plan, COBA Medigap claim-based ID.
# Box 9d of a Medicare claim carries the 5-digit COBA ID (range 55000-59999); the
# IDs below are synthetic values in that range.
MEDIGAP = [
    ("AARP MEDICARE SUPPLEMENT", "AARP MEDICARE SUPPLEMENT PLAN G", "55891"),
    ("MUTUAL OF OMAHA", "MEDICARE SUPPLEMENT PLAN G", "56157"),
    ("CIGNA MEDICARE SUPPLEMENT", "CIGNA MEDICARE SUPPLEMENT PLAN N", "57106"),
]

EMPLOYERS = [
    "NORTHFIELD LOGISTICS LLC", "SUMMIT RIDGE ENGINEERING", "BRIGHTWATER FOODS INC",
    "HARBORVIEW SCHOOL DISTRICT", "CRESTLINE MANUFACTURING", "BLUE HERON SOFTWARE",
    "MIDLAND REGIONAL BANK", "PIONEER FREIGHT SYSTEMS", "COPPERLEAF HOSPITALITY",
    "GREENFIELD UNIFIED SCHOOLS", "IRONWOOD CONSTRUCTION CO", "LAKESHORE RETAIL GROUP",
    "CITY OF RIVERTON", "ALDER & PINE ACCOUNTING", "SILVERLINE TELECOM",
    "MERIDIAN INSURANCE SERVICES", "OAKHURST UNIVERSITY", "TRIDENT AEROSPACE CORP",
]


def _digits(rng, n):
    return "".join(rng.choice("0123456789") for _ in range(n))


def _letters(rng, n, alphabet="ABCDEFGHJKLMNPRSTUVWXYZ"):
    return "".join(rng.choice(alphabet) for _ in range(n))


def medicare_mbi(rng):
    """Medicare Beneficiary Identifier: 11 chars, CMS-published format.

    Positions: 1 numeric 1-9, 2 alpha, 3 alphanumeric, 4 numeric, 5 alpha,
    6 alphanumeric, 7 numeric, 8 alpha, 9 alpha, 10 numeric, 11 numeric.
    Letters S, L, O, I, B, Z are never used.
    """
    alpha = "ACDEFGHJKMNPQRTUVWXY"
    alnum = alpha + "0123456789"
    return "".join([
        rng.choice("123456789"), rng.choice(alpha), rng.choice(alnum), rng.choice("0123456789"),
        rng.choice(alpha), rng.choice(alnum), rng.choice("0123456789"), rng.choice(alpha),
        rng.choice(alpha), rng.choice("0123456789"), rng.choice("0123456789"),
    ])


def member_id(rng, fmt):
    if fmt == "aetna":
        return "W" + _digits(rng, 9)
    if fmt in ("uhc", "uhc_ma"):
        return _digits(rng, 9)
    if fmt == "cigna":
        return "U" + _digits(rng, 8) + "01"
    if fmt == "oscar":
        return "OSC" + _digits(rng, 8)
    if fmt == "ambetter":
        return "U7" + _digits(rng, 8)
    if fmt == "humana":
        return "H" + _digits(rng, 8)
    if fmt == "wellcare":
        return _digits(rng, 8)
    if fmt == "bcbs":
        return _letters(rng, 3) + _digits(rng, 9)
    if fmt == "medicaid":
        return _digits(rng, rng.choice([9, 10, 12]))
    if fmt == "tricare":
        return _digits(rng, 11)
    raise ValueError(fmt)


def group_number(rng, fmt):
    if fmt == "aetna":   # NUCC: no hyphens or spaces in group numbers
        return _digits(rng, 7) + _digits(rng, 3) + _digits(rng, 5)
    if fmt == "uhc":
        return _digits(rng, 6)
    if fmt == "cigna":
        return _digits(rng, 7)
    if fmt == "bcbs":
        return _letters(rng, 2) + _digits(rng, 6)
    return _digits(rng, 6)


def po_box_address(rng, city, state, zip_code):
    return {"line1": f"PO BOX {_digits(rng, 5 if rng.random() < 0.6 else 6)}",
            "line2": None, "city": city, "state": state, "zip": zip_code}


def build_payer(rng, category, city_info):
    """Return a payer dict for a payer category, for a patient living in city_info."""
    city, state, _zips, _ac, bcbs_name, medicaid_name, mcos = city_info
    if category == "medicare":
        mac, jur = MAC_BY_STATE[state]
        return {
            "category": "medicare", "name": "MEDICARE",
            "display_name": f"MEDICARE PART B - {mac.upper()} ({jur})",
            "plan_name": "MEDICARE", "payer_id": None, "id_format": "mbi",
            "insurance_type": "MEDICARE",
            "address": po_box_address(rng, *MAC_CLAIMS_OFFICE[mac]),
            "mac": mac, "jurisdiction": jur,
        }
    if category == "medicare_advantage":
        name, claim_addr, pid, fmt, plans = rng.choice(MEDICARE_ADVANTAGE)
        return {"category": category, "name": name, "display_name": name,
                "plan_name": rng.choice(plans), "payer_id": pid, "id_format": fmt,
                "insurance_type": "GROUP HEALTH PLAN",
                "address": po_box_address(rng, *claim_addr)}
    if category == "medicaid":
        if mcos and rng.random() < 0.7:
            name = rng.choice(mcos).upper()
            return {"category": category, "subtype": "medicaid_managed_care", "name": name,
                    "display_name": name, "plan_name": f"{name} MEDICAID",
                    "payer_id": _digits(rng, 5), "id_format": "medicaid",
                    "insurance_type": "MEDICAID",
                    "address": po_box_address(rng, city, state, city_info[2][0])}
        name = medicaid_name.upper()
        return {"category": category, "subtype": "medicaid_ffs", "name": name,
                "display_name": name, "plan_name": name, "payer_id": None,
                "id_format": "medicaid", "insurance_type": "MEDICAID",
                "address": po_box_address(rng, city, state, city_info[2][0])}
    if category == "commercial":
        if rng.random() < 0.35:   # local Blue plan
            name = bcbs_name.upper()
            return {"category": category, "name": name, "display_name": name,
                    "plan_name": f"{name.split(' OF ')[0] if ' OF ' in name else 'BCBS'} {rng.choice(BCBS_PLANS)}",
                    "payer_id": None, "id_format": "bcbs", "insurance_type": "GROUP HEALTH PLAN",
                    "address": po_box_address(rng, city, state, city_info[2][0])}
        name, claim_addr, pid, fmt, plans = rng.choices(COMMERCIAL, weights=COMMERCIAL_WEIGHTS)[0]
        return {"category": category, "name": name, "display_name": name,
                "plan_name": rng.choice(plans), "payer_id": pid, "id_format": fmt,
                "insurance_type": "GROUP HEALTH PLAN",
                "address": po_box_address(rng, *claim_addr)}
    if category == "tricare":
        if state in TRICARE_WEST:
            name, addr = "TRICARE WEST REGION (TRIWEST)", ("PHOENIX", "AZ", "85072")
        else:
            name, addr = "TRICARE EAST REGION (HUMANA MILITARY)", ("LOUISVILLE", "KY", "40201")
        return {"category": category, "name": name, "display_name": name,
                "plan_name": rng.choice(["TRICARE PRIME", "TRICARE SELECT"]), "payer_id": None,
                "id_format": "tricare", "insurance_type": "TRICARE",
                "address": po_box_address(rng, *addr)}
    raise ValueError(category)


def build_secondary(rng, primary, city_info):
    """Pick a realistic secondary payer for a given primary, or None."""
    cat = primary["category"]
    if cat == "medicare":
        if rng.random() < 0.3:
            # dual eligible: Medicaid is always the payer of last resort
            return build_payer(rng, "medicaid", city_info)
        name, plan, coba = rng.choice(MEDIGAP)
        return {"category": "medigap", "name": name, "display_name": name, "plan_name": plan,
                "coba_id": coba, "payer_id": None, "id_format": "uhc", "insurance_type": "OTHER",
                "address": po_box_address(rng, "OMAHA", "NE", "68175")}
    if cat == "commercial":
        # a second commercial plan (e.g. the spouse's employer plan) - from a different insurer
        for _ in range(20):
            sec = build_payer(rng, "commercial", city_info)
            if sec["name"] != primary["name"]:
                return sec
        return None
    if cat == "tricare":
        return None
    return None
