"""Build one structured claim (the answer key) from a scenario.

The output of build_claim() is a pair (fields, metadata):
  * fields   - every value that is printed on the form, normalized
               (ISO dates, numbers for money, dotted ICD-10 codes, ...).
               This is the ground truth an extraction agent is scored on.
  * metadata - generation details that are NOT printed on the form
               (scenario, difficulty, code descriptions, planted issues ...).
"""

import datetime as dt
import random

from . import identity as ident
from .reference import codes as C
from .reference.geography import CITIES
from .reference.payers import build_payer, build_secondary, member_id, group_number, EMPLOYERS
from .reference.scenarios import PROFESSIONAL, INSTITUTIONAL, ANCILLARY_DEFAULTS

PAYER_AGE = {"medicare": (65, 94), "medicare_advantage": (65, 92), "medicaid": (0, 64),
             "commercial": (0, 64), "tricare": (0, 64)}
FLU_SEASON_MONTHS = {1, 2, 3, 9, 10, 11, 12}
SIDE_PCS = {"K": {"1": "C", "2": "D"}, "H": {"1": "9", "2": "B"}, "F": {"1": "6", "2": "7"}}
ACUTE_POA_CODES = {"N17.9", "E87.1", "D62", "G93.41", "J96.01", "E86.0", "R65.20"}
ADMITTING_DX = {"A41.9": "R50.9", "J18.9": "R05.9", "I21.4": "R07.9", "K35.80": "R10.31",
                "K80.10": "R10.9", "A08.4": "R10.9", "U07.1": "R50.9"}
SURGICAL_ATTENDING = {"ip_total_knee": "Orthopedic Surgery", "ip_total_hip": "Orthopedic Surgery",
                      "ip_lap_chole": "General Surgery", "ip_appendectomy": "General Surgery",
                      "ip_nstemi_pci": "Cardiology", "ip_vaginal_delivery": "Family Medicine"}
OUTPATIENT_ATTENDING = {"op_chemotherapy": "Hematology Oncology", "op_dialysis_month": "Nephrology",
                        "op_colonoscopy": "Gastroenterology"}
# Chronic conditions commonly listed as secondary diagnoses on inpatient claims
COMORBIDITY_POOL = ["I10", "E78.5", "E11.9", "Z87.891", "Z79.01", "F32.A", "K21.9", "E66.9",
                    "G47.33", "N18.30", "I25.10", "E03.9", "D64.9", "M19.90", "E55.9", "F41.1",
                    "Z95.1", "Z86.73", "Z88.0", "Z79.84"]
CONFLICTS = [({"I10"}, {"I11.0", "I12.9", "I12.0"}), ({"E11.9"}, {"E11.65", "E11.40"}),
             ({"Z79.84"}, {"Z79.4"}), ({"Z87.891"}, {"F17.210"}), ({"N18.30"}, {"N18.4", "N18.6"}),
             ({"I25.10"}, {"I21.4"}), ({"Z86.73"}, {"I63.9"}), ({"D64.9"}, {"D62"}),
             ({"F32.A"}, {"F33.1"}), ({"Z79.84"}, set())]


def add_comorbidities(ctx, principal, secondary, scenario_key):
    """Append realistic chronic secondary diagnoses (more for harder documents)."""
    k = {"easy": (0, 1), "moderate": (1, 3), "hard": (3, 6)}[ctx.difficulty]
    want = ctx.rng.randint(*k)
    present = {principal, *secondary}
    pool = [c for c in COMORBIDITY_POOL if c not in present]
    ctx.rng.shuffle(pool)
    for code in pool:
        if want <= 0:
            break
        blocked = any((code in a and present & b) or (code in b and present & a) for a, b in CONFLICTS)
        if code == "Z79.84" and not any(c.startswith("E11") for c in present):
            blocked = True
        if code == "N18.30" and "I10" in present:
            blocked = True
        if code == "I10" and any(c.startswith("N18") for c in present):
            blocked = True
        if scenario_key == "ip_vaginal_delivery":
            blocked = True   # O80 is only for uncomplicated deliveries
        if blocked:
            continue
        secondary.append(code)
        present.add(code)
        want -= 1
    return secondary


ACUTE_PROF = {"urgent_care_uti", "urgent_care_respiratory", "ed_physician", "wrist_fracture"}


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def money(x):
    return round(float(x) + 1e-9, 2)


def iso(d):
    return d.isoformat() if d else None


def age_on(dob, on):
    return on.year - dob.year - ((on.month, on.day) < (dob.month, dob.day))


def weighted_choice(rng, items, weights):
    return rng.choices(items, weights=weights, k=1)[0]


def apply_side(code, side):
    if code is None:
        return None
    if "{k}" in code:
        code = code.replace("{k}", side)
    for key, mapping in SIDE_PCS.items():
        code = code.replace("{" + key + "}", mapping[side])
    return code


def lr(side):
    return "RT" if side == "1" else "LT"


def is_external_cause(code):
    return code[0] in "VWXY"


def pick_dob(rng, age, service_date):
    # choose a birthday so the patient is exactly `age` on the service date
    start = service_date.replace(year=service_date.year - age - 1) + dt.timedelta(days=1)
    end = service_date.replace(year=service_date.year - age) if not (
        service_date.month == 2 and service_date.day == 29) else service_date - dt.timedelta(days=365 * age)
    span = (end - start).days
    return start + dt.timedelta(days=rng.randint(0, max(span, 0)))


# ---------------------------------------------------------------------------
# scenario selection
# ---------------------------------------------------------------------------
def scenario_age_range(sc, payer_cat):
    lo, hi = PAYER_AGE[payer_cat]
    if sc.get("medicare_under_65") and payer_cat in ("medicare", "medicare_advantage"):
        lo = 30
    a_lo, a_hi = max(lo, sc["age"][0]), min(hi, sc["age"][1])
    return (a_lo, a_hi) if a_lo <= a_hi else None


def is_multi_line_capable(sc):
    if sc["form"] == "UB-04":
        return sc.get("kind") == "inpatient" or sc.get("visits", (1, 1))[1] > 1
    codes = [ln["code"] for ln in sc["lines"]]
    return sc["visits"][1] > 1 or "PEDS_VAX" in codes or "HOSPITAL_COURSE" in codes


def choose_scenario(rng, form, payer_cat, difficulty):
    pool = PROFESSIONAL if form == "CMS-1500" else INSTITUTIONAL
    cands, weights = [], []
    for sc in pool:
        if sc["payers"] is not None and payer_cat not in sc["payers"]:
            continue
        if scenario_age_range(sc, payer_cat) is None:
            continue
        w = sc["weight"]
        if difficulty == "hard" and is_multi_line_capable(sc):
            w *= 4
        if difficulty == "easy" and is_multi_line_capable(sc):
            w *= 0.6
        cands.append(sc)
        weights.append(w)
    return weighted_choice(rng, cands, weights)


# ---------------------------------------------------------------------------
# people and insurance
# ---------------------------------------------------------------------------
class Ctx:
    """Mutable state shared while building one claim."""

    def __init__(self, rng, cfg, index, form, difficulty, payer_cat):
        self.rng, self.cfg, self.index = rng, cfg, index
        self.form, self.difficulty, self.payer_cat = form, difficulty, payer_cat
        self.tricky = difficulty != "easy"
        self.city = rng.choice(CITIES)
        self.area_code = self.city[3]
        self.window_start = dt.date.fromisoformat(cfg["dataset"]["service_date_start"])
        self.window_end = dt.date.fromisoformat(cfg["dataset"]["service_date_end"])
        self.latest_claim = dt.date.fromisoformat(cfg["dataset"]["latest_claim_date"])
        self.descriptions = {}

    def describe(self, code, kind):
        table = {"icd10cm": lambda c: C.ICD10_CM[c][0], "icd10pcs": C.ICD10_PCS.get,
                 "cpt_hcpcs": lambda c: C.CPT_HCPCS[c][0], "revenue": lambda c: C.REVENUE_CODES[c][0]}
        try:
            self.descriptions.setdefault(kind, {})[code] = table[kind](code)
        except KeyError:
            pass


def make_patient(ctx, sc, first_dos):
    rng = ctx.rng
    lo, hi = scenario_age_range(sc, ctx.payer_cat)
    age = rng.randint(lo, hi)
    sex = sc["sex"] or rng.choice("MF")
    dob = pick_dob(rng, age, first_dos)
    name = ident.person_name(rng, sex, tricky=ctx.tricky)
    if age < 18:
        name["suffix"] = None
    return {"name": name, "sex": sex, "date_of_birth": dob, "age": age,
            "address": ident.address_in(rng, ctx.city),
            "phone": ident.phone(rng, ctx.area_code)}


def make_coverage(ctx, patient):
    """Primary/secondary payer + insured person(s)."""
    rng = ctx.rng
    primary = build_payer(rng, ctx.payer_cat, ctx.city)
    sec_p = {"easy": 0.0, "moderate": 0.25, "hard": 0.7}[ctx.difficulty]
    secondary = build_secondary(rng, primary, ctx.city) if rng.random() < sec_p else None

    def subscriber_for(payer, force_self=False):
        if payer["category"] in ("commercial", "tricare") and not force_self:
            if patient["age"] < 19:
                rel = "child"
            elif ctx.tricky and rng.random() < 0.3:
                rel = "spouse"
            else:
                rel = "self"
        else:
            rel = "self"
        if rel == "self":
            person = {"name": patient["name"], "sex": patient["sex"],
                      "date_of_birth": patient["date_of_birth"], "address": patient["address"],
                      "phone": patient["phone"]}
        else:
            sex = rng.choice("MF")
            if rel == "child":
                p_age = rng.randint(max(patient["age"] + 18, 22), patient["age"] + 45)
            else:
                p_age = max(19, min(64, patient["age"] + rng.randint(-6, 6)))
            dob = pick_dob(rng, p_age, ctx.window_start)
            last = patient["name"]["last"] if rng.random() < 0.8 else None
            name = ident.person_name(rng, sex, tricky=ctx.tricky, last=last)
            same_addr = rng.random() < 0.85
            person = {"name": name, "sex": sex, "date_of_birth": dob,
                      "address": patient["address"] if same_addr else ident.address_in(rng, ctx.city),
                      "phone": patient["phone"]}
        fmt = payer["id_format"]
        mid = member_id(rng, "medicaid" if fmt == "medicaid" else fmt) if fmt != "mbi" else None
        if fmt == "mbi":
            from .reference.payers import medicare_mbi
            mid = medicare_mbi(rng)
        grp = None
        employer = None
        if payer["category"] == "commercial":
            grp = group_number(rng, fmt)
            employer = rng.choice(EMPLOYERS) if rng.random() < 0.85 else None
        return {"relationship": rel, "person": person, "member_id": mid, "group_number": grp,
                "employer": employer}

    cov = {"primary": primary, "primary_sub": subscriber_for(primary), "secondary": secondary}
    if secondary:
        # the secondary policy belongs to the patient (Medigap/Medicaid) or to a spouse
        if secondary["category"] == "commercial":
            sub = subscriber_for(secondary, force_self=False)
            if sub["relationship"] == "self" and cov["primary_sub"]["relationship"] == "self":
                # make the second commercial plan the spouse's policy
                sub["relationship"] = "spouse"
                sex = "F" if patient["sex"] == "M" else "M"
                sub["person"] = {"name": ident.person_name(rng, sex, last=patient["name"]["last"]),
                                 "sex": sex, "date_of_birth": pick_dob(rng, max(19, min(64, patient["age"] + rng.randint(-5, 5))), ctx.window_start),
                                 "address": patient["address"], "phone": patient["phone"]}
            cov["secondary_sub"] = sub
        else:
            cov["secondary_sub"] = subscriber_for(secondary, force_self=True)
    return cov


# ---------------------------------------------------------------------------
# dates
# ---------------------------------------------------------------------------
def pick_first_date(ctx, span_days, flu_season=False):
    rng = ctx.rng
    last_start = ctx.window_end - dt.timedelta(days=span_days)
    for _ in range(200):
        d = ctx.window_start + dt.timedelta(days=rng.randint(0, (last_start - ctx.window_start).days))
        if flu_season and d.month not in FLU_SEASON_MONTHS:
            continue
        # outpatient scheduled care mostly on weekdays
        if d.weekday() >= 5 and rng.random() < 0.8:
            continue
        return d
    return ctx.window_start


def visit_dates(ctx, first, n, gap):
    dates = [first]
    for _ in range(n - 1):
        dates.append(dates[-1] + dt.timedelta(days=ctx.rng.randint(*gap)))
    return dates


# ---------------------------------------------------------------------------
# diagnoses
# ---------------------------------------------------------------------------
def choose_diagnoses(ctx, slots, opt_dx, opt_k, side, max_total=12):
    rng = ctx.rng
    chosen = []
    for slot in slots:
        chosen.append(apply_side(rng.choice(slot), side))
    lo, hi = opt_k
    if ctx.difficulty == "easy":
        hi = min(hi, 1)
    elif ctx.difficulty == "hard":
        lo = min(hi, lo + 1)
        hi = hi + 1
    k = rng.randint(lo, hi) if hi >= lo else 0
    pool = [apply_side(c, side) for c in opt_dx if apply_side(c, side) not in chosen]
    rng.shuffle(pool)
    for c in pool[:k]:
        if len(chosen) < max_total:
            chosen.append(c)
    # avoid clinically contradictory pairs
    if "I12.9" in chosen and "I10" in chosen:
        chosen.remove("I10")
    if "Z79.4" in chosen and "Z79.84" in chosen:
        chosen.remove("Z79.84")
    # external cause codes are never first-listed
    first = [c for c in chosen if not is_external_cause(c)]
    ext = [c for c in chosen if is_external_cause(c)]
    return first + ext


# ---------------------------------------------------------------------------
# CMS-1500
# ---------------------------------------------------------------------------
def resolve_pointers(ptr, dx_list, slot_codes):
    letters = "ABCDEFGHIJKL"
    usable = [i for i, c in enumerate(dx_list) if not is_external_cause(c)]
    if ptr == "all":
        idx = usable[:4]
    else:
        idx = []
        for p in ptr:
            if isinstance(p, int):
                code = slot_codes[p] if p < len(slot_codes) else None
            else:
                code = p
            if code in dx_list and dx_list.index(code) not in idx:
                idx.append(dx_list.index(code))
        if not idx:
            idx = usable[:1]
    return [letters[i] for i in idx[:4]]


def preventive_code(age):
    if age <= 4:
        return "99392"
    if age <= 11:
        return "99393"
    if age <= 17:
        return "99394"
    if age <= 39:
        return "99395"
    return "99396"


VACCINE_COMPONENTS = {"90707": 3, "90700": 3, "90713": 1, "90716": 1, "90744": 1, "90656": 1, "90715": 3}


def build_professional_lines(ctx, sc, dx, slot_codes, dates, patient, payer_cat, side):
    rng = ctx.rng
    medicare_like = payer_cat in ("medicare", "medicare_advantage")
    lines = []

    def add(code, ptrs, d, mods=(), units=1, d_to=None):
        lines.append({"code": code, "mods": [m for m in mods if m], "ptr": ptrs, "units": units,
                      "date_from": d, "date_to": d_to or d})

    for v_i, d in enumerate(dates):
        for spec in sc["lines"]:
            if spec["first_only"] and v_i > 0:
                continue
            if spec["p"] < 1.0 and rng.random() > spec["p"]:
                continue
            code = spec["code"]
            mods = [lr(side) if m == "{LR}" else m for m in spec["mods"]]
            if spec["requires"] and not any(isinstance(p, str) and p in dx for p in spec["ptr"]):
                continue
            if code == "PREV":
                add(preventive_code(patient["age"]), resolve_pointers(spec["ptr"], dx, slot_codes), d)
            elif code == "FLU":
                if d.month not in FLU_SEASON_MONTHS:
                    continue
                if "Z23" not in dx:
                    dx.append("Z23")
                p = resolve_pointers(["Z23"], dx, slot_codes)
                add("G0008" if medicare_like else "90471", p, d)
                add("90656", p, d)
            elif code == "PEDS_VAX":
                pool = ["90707", "90716", "90700", "90713", "90744"] if patient["age"] <= 6 else ["90744", "90715" if patient["age"] >= 11 else "90713"]
                if d.month in FLU_SEASON_MONTHS:
                    pool.append("90656")
                n = {"easy": (1, 2), "moderate": (2, 3), "hard": (3, 5)}[ctx.difficulty]
                vax = rng.sample(pool, min(len(pool), rng.randint(*n)))
                p = resolve_pointers([1], dx, slot_codes)
                extra = sum(VACCINE_COMPONENTS[v] - 1 for v in vax)
                for v in vax:
                    add(v, p, d)
                add("90460", p, d, units=len(vax))
                if extra:
                    add("90461", p, d, units=extra)
            elif code == "COLO":
                ptrs = resolve_pointers([0, "K63.5"], dx, slot_codes)
                if "K63.5" in dx:
                    add("45380", ptrs, d, mods=["PT" if medicare_like else "33"])
                elif medicare_like:
                    add("G0121", ptrs, d)
                else:
                    add("45378", ptrs, d, mods=["33"])
            elif code == "HOSPITAL_COURSE":
                n = len(dates)
                if v_i == 0:
                    c = rng.choice(["99223", "99222"])
                elif v_i == n - 1:
                    c = rng.choice(["99238", "99239"])
                else:
                    c = rng.choice(["99232", "99232", "99233", "99231"])
                add(c, resolve_pointers("all", dx, slot_codes), d)
            else:
                c = rng.choice(code) if isinstance(code, tuple) else code
                units = rng.randint(*spec["units"])
                add(c, resolve_pointers(spec["ptr"], dx, slot_codes), d, mods=mods, units=units)
    return lines


def name_first_last(name, credential=None):
    s = f"{name['first']} {name['middle_initial'] + ' ' if name.get('middle_initial') else ''}{name['last']}"
    return f"{s} {credential}" if credential else s


def build_cms1500(ctx, sc):
    rng = ctx.rng
    n_visits = rng.randint(*sc["visits"])
    if ctx.difficulty == "hard":
        n_visits = sc["visits"][1]
    elif ctx.difficulty == "easy":
        n_visits = min(n_visits, 2)
    span = (n_visits - 1) * sc["visit_gap"][1] + 2
    flu_only = sc["key"] == "medicare_flu_shot"
    first = pick_first_date(ctx, span, flu_season=flu_only)
    dates = visit_dates(ctx, first, n_visits, sc["visit_gap"])
    side = rng.choice("12") if sc["side"] else "1"

    patient = make_patient(ctx, sc, first)
    cov = make_coverage(ctx, patient)
    payer = cov["primary"]

    slot_codes = [apply_side(rng.choice(s), side) for s in sc["dx"]]
    dx = choose_diagnoses(ctx, [(c,) for c in slot_codes], sc["opt_dx"], sc["opt_k"], side)
    lines = build_professional_lines(ctx, sc, dx, slot_codes, dates, patient, payer["category"], side)
    if not lines:  # e.g. FLU-only claim out of season -> fall back to a single line
        raise RuntimeError("no lines")

    # providers
    org = ident.provider_org(rng, sc["specialty"], ctx.city, ctx.area_code)
    doc = ident.clinician(rng, sc["specialty"], ctx.city) if sc["billing"] != "org_only" else None
    if sc["billing"] == "solo" and doc:
        org["name"] = f"{doc['name']['first']} {doc['name']['last']} {doc['credential']}".replace(",", "")
        org["npi"] = doc["npi"]
    facility = None
    if sc["facility"] in ("hospital", "asc"):
        facility = ident.hospital(rng, ctx.city, ctx.area_code)
        if sc["facility"] == "asc":
            facility["name"] = facility["name"].split(" ")[0] + " ENDOSCOPY CENTER"
    elif rng.random() < 0.5:
        facility = {"name": org["name"], "address": org["address"], "npi": org["npi"]}

    multiplier = rng.uniform(0.85, 1.25)
    pos = rng.choice(sc["pos"])
    if sc["key"] == "colonoscopy" and pos == "22":
        facility["name"] = ident.hospital(rng, ctx.city, ctx.area_code)["name"]
    service_lines = []
    for i, ln in enumerate(lines, start=1):
        prof = C.CPT_HCPCS[ln["code"]][1]
        unit_price = money(round(prof * multiplier))
        ndc = C.NDC_FOR_HCPCS.get(ln["code"])
        supp = None
        if ndc and (payer["category"] == "medicaid" or rng.random() < 0.5):
            qty = ndc[2] * (ln["units"] if ln["code"] == "J3301" else 1)
            qty_s = f"{qty:g}"
            supp = f"N4{ndc[0]} {ndc[1]}{qty_s}"
        epsdt = "Y" if (sc["key"] == "well_child" and payer["category"] == "medicaid" and i == 1) else None
        ctx.describe(ln["code"], "cpt_hcpcs")
        service_lines.append({
            "line_number": i, "date_from": iso(ln["date_from"]), "date_to": iso(ln["date_to"]),
            "place_of_service": pos, "emergency": True if pos == "23" else None,
            "procedure_code": ln["code"], "modifiers": ln["mods"][:4],
            "diagnosis_pointers": ln["ptr"], "charges": money(unit_price * ln["units"]),
            "units": ln["units"], "epsdt_family_plan": epsdt,
            "rendering_provider_npi": doc["npi"] if (doc and sc["billing"] == "group") else None,
            "supplemental_info": supp,
        })
    for c in dx:
        ctx.describe(c, "icd10cm")
    total = money(sum(l["charges"] for l in service_lines))
    last_dos = max(dates)
    claim_date = min(last_dos + dt.timedelta(days=rng.randint(1, 12)), ctx.latest_claim)

    # ---- insured / box 4-11 -------------------------------------------------
    sub = cov["primary_sub"]
    medicare_primary = payer["category"] == "medicare"
    ins_person = sub["person"]
    insured = {
        "id": sub["member_id"],
        "name": None if medicare_primary else ins_person["name"],
        "address": None if medicare_primary else ins_person["address"],
        "phone": None if (medicare_primary or rng.random() < 0.5) else ins_person["phone"],
        "policy_group_or_feca_number": "NONE" if medicare_primary else sub["group_number"],
        "date_of_birth": None if (medicare_primary or payer["category"] == "medicaid") else iso(ins_person["date_of_birth"]),
        "sex": None if (medicare_primary or payer["category"] == "medicaid") else ins_person["sex"],
        "other_claim_id": None,
        "insurance_plan_name": None if medicare_primary else payer["plan_name"],
    }
    other = None
    if cov["secondary"]:
        s2 = cov["secondary_sub"]
        other = {"insured_name": s2["person"]["name"],
                 "policy_or_group_number": s2["member_id"] if cov["secondary"]["category"] != "commercial" else (s2["group_number"] or s2["member_id"]),
                 "insurance_plan_name": cov["secondary"]["plan_name"]}
        if cov["secondary"]["category"] == "medigap":
            other["policy_or_group_number"] = "MEDIGAP " + s2["member_id"]

    referring = None
    if sc["referring"]:
        rdoc = ident.clinician(rng, "Family Medicine", ctx.city)
        referring = {"qualifier": sc["referring"], "name": name_first_last(rdoc["name"], rdoc["credential"]),
                     "npi": rdoc["npi"]}

    hosp = None
    if sc["hospitalization"] or pos == "21":
        h_from = dates[0] - dt.timedelta(days=0 if sc["key"].startswith("hospitalist") else rng.randint(0, 1))
        h_to = dates[-1] + dt.timedelta(days=0 if sc["key"].startswith("hospitalist") else rng.randint(1, 3))
        hosp = {"from": iso(h_from), "to": iso(min(h_to, ctx.latest_claim))}

    current_illness = None
    if sc["accident"]:
        current_illness = {"date": iso(dates[0] - dt.timedelta(days=rng.randint(0, 2))), "qualifier": "431"}
    elif sc["key"] in ACUTE_PROF and rng.random() < 0.5:
        current_illness = {"date": iso(dates[0] - dt.timedelta(days=rng.randint(0, 5))), "qualifier": "431"}

    resub = None
    rs_p = {"easy": 0.0, "moderate": 0.05, "hard": 0.2}[ctx.difficulty]
    if rng.random() < rs_p:
        resub = {"code": "7", "original_ref_no": "".join(rng.choice("0123456789") for _ in range(13))}
    prior_auth = None
    if sc["prior_auth_p"] and payer["category"] != "medicare" and rng.random() < sc["prior_auth_p"]:
        prior_auth = rng.choice(["PA", "AUTH", ""]) + "".join(rng.choice("0123456789") for _ in range(rng.randint(8, 11)))

    copay = None
    if payer["category"] == "commercial" and pos in ("11", "20", "10", "02") and rng.random() < 0.35:
        copay = money(rng.choice([20, 25, 30, 40, 50, 75]))

    rel = sub["relationship"]
    fields = {
        "claim_id": f"claim_{ctx.index:04d}",
        "form_type": "CMS-1500",
        "form_version": "02/12",
        "page_count": (len(service_lines) + 5) // 6,
        "payer": {"name": payer["display_name"], "address": payer["address"]},
        "insurance_type": payer["insurance_type"],
        "insured": insured,
        "patient": {
            "name": patient["name"], "date_of_birth": iso(patient["date_of_birth"]), "sex": patient["sex"],
            "address": patient["address"],
            "phone": patient["phone"] if rng.random() < 0.7 else None,
            "relationship_to_insured": rel,
            "account_number": rng.choice(["", "A", "PT", "ACCT"]) + "".join(rng.choice("0123456789") for _ in range(rng.randint(6, 9))),
        },
        "other_insured": other,
        "condition_related_to": {"employment": False, "auto_accident": False, "auto_accident_state": None,
                                 "other_accident": bool(sc["accident"])},
        "claim_codes": None,
        "patient_signature": {"text": "SIGNATURE ON FILE", "date": iso(claim_date) if rng.random() < 0.5 else None},
        "insured_signature": "SIGNATURE ON FILE",
        "date_of_current_illness": current_illness,
        "other_date": None,
        "unable_to_work": None,
        "referring_provider": referring,
        "hospitalization_dates": hosp,
        "additional_claim_information": "CORRECTED CLAIM" if resub else None,
        "outside_lab": {"yes": False, "charges": None},
        "icd_indicator": "0",
        "diagnosis_codes": dx,
        "resubmission": resub,
        "prior_authorization_number": prior_auth,
        "service_lines": service_lines,
        "federal_tax_id": {"number": org["ein"], "type": "EIN"},
        "accept_assignment": True if rng.random() < 0.96 else False,
        "has_other_health_plan": bool(cov["secondary"]),
        "total_charge": total,
        "amount_paid": copay,
        "physician_signature": {
            "name": "SIGNATURE ON FILE" if doc is None else name_first_last(doc["name"], doc["credential"]),
            "date": iso(claim_date)},
        "service_facility": None if facility is None else {
            "name": facility["name"], "address": facility["address"], "npi": facility.get("npi")},
        "billing_provider": {
            "name": org["name"], "address": org["address"], "phone": org["phone"], "npi": org["npi"],
            "other_id": ("ZZ" + org["taxonomy"]) if rng.random() < 0.4 else None},
    }
    meta = {"scenario": sc["key"], "specialty": sc["specialty"], "setting": "professional",
            "payer_category": payer["category"], "payer_subtype": payer.get("subtype"),
            "payer_plan": payer["plan_name"],
            "secondary_payer": cov["secondary"]["display_name"] if cov["secondary"] else None,
            "secondary_payer_category": cov["secondary"]["category"] if cov["secondary"] else None,
            "patient_age": patient["age"],
            "rendering_provider": None if doc is None else {
                "name": name_first_last(doc["name"], doc["credential"]), "npi": doc["npi"],
                "taxonomy": doc["taxonomy"]}}
    return fields, meta


# ---------------------------------------------------------------------------
# UB-04
# ---------------------------------------------------------------------------
def assign_poa(ctx, code, principal=False):
    if C.ICD10_CM[code][1] & {"poa_exempt"}:
        return None
    if principal:
        return "Y"
    if code in ACUTE_POA_CODES:
        return ctx.rng.choices(["Y", "N", "U", "W"], weights=[75, 17, 5, 3])[0]
    return "Y"


def drg_for(sc, dx_secondary):
    flags = set()
    for c in dx_secondary:
        flags |= C.ICD10_CM[c][1]
    base, cc, mcc = sc["drg"]
    if "mcc" in flags:
        return mcc
    if "cc" in flags:
        return cc
    return base


def clinician_for(ctx, specialty):
    return ident.clinician(ctx.rng, specialty, ctx.city)


def build_ub04(ctx, sc):
    rng = ctx.rng
    side = rng.choice("12") if sc.get("side") else "1"
    inpatient = sc["kind"] == "inpatient"
    lines = []

    if inpatient:
        los = rng.randint(*sc["los"])
        if ctx.difficulty == "hard":
            los = sc["los"][1] + rng.randint(0, 2)
        admit = pick_first_date(ctx, los + 2)
        discharge = admit + dt.timedelta(days=los)
        dates = [admit, discharge]
    else:
        n_visits = rng.randint(*sc["visits"])
        if ctx.difficulty == "hard":
            n_visits = sc["visits"][1] + (2 if sc["key"] == "op_physical_therapy" else 0)
        elif ctx.difficulty == "easy":
            n_visits = min(n_visits, max(sc["visits"][0], 2))
        first = pick_first_date(ctx, (n_visits - 1) * sc["visit_gap"][1] + 2)
        dates = visit_dates(ctx, first, n_visits, sc["visit_gap"])

    patient = make_patient(ctx, sc, dates[0])
    cov = make_coverage(ctx, patient)
    payer = cov["primary"]
    medicare_like = payer["category"] in ("medicare", "medicare_advantage")
    hospital = ident.hospital(rng, ctx.city, ctx.area_code, renal=(sc["key"] == "op_dialysis_month"))
    mult = rng.uniform(0.85, 1.3)

    # ---------------- diagnoses ----------------
    if inpatient:
        principal = apply_side(rng.choice(sc["principal"]), side)
        secondary = [apply_side(c, side) for c in sc["req_dx"]]
        secondary += [c for c in choose_diagnoses(ctx, [], sc["opt_dx"], sc["opt_k"], side) if c not in secondary and c != principal]
        if "I12.9" in secondary and "I10" in secondary:
            secondary.remove("I10")
        secondary = add_comorbidities(ctx, principal, secondary, sc["key"])
        eci = list(sc["eci"])
    else:
        slot_codes = [apply_side(rng.choice(s), side) for s in sc["dx"]]
        all_dx = choose_diagnoses(ctx, [(c,) for c in slot_codes], sc["opt_dx"], sc["opt_k"], side)
        principal, secondary = all_dx[0], all_dx[1:]
        eci = list(sc["eci"])
    secondary = secondary[:17]

    def line(rev, hcpcs=None, mods=(), units=1, unit_charge=None, d=None, rate=None):
        total = money(unit_charge * units)
        lines.append({"revenue_code": rev, "description": C.REVENUE_CODES[rev][0],
                      "hcpcs": hcpcs, "modifiers": list(mods), "rate": rate,
                      "service_date": iso(d), "units": units, "total_charges": total,
                      "non_covered_charges": None})
        ctx.describe(rev, "revenue")
        if hcpcs:
            ctx.describe(hcpcs, "cpt_hcpcs")

    if inpatient:
        icu_days = rng.randint(*sc["icu"]) if los > 1 else 0
        room_days = los - icu_days
        room_rate = money(round(C.REVENUE_CODES[sc["room"]][1] * mult))
        line(sc["room"], units=room_days, unit_charge=room_rate, rate=room_rate)
        if icu_days:
            icu_rate = money(round(C.REVENUE_CODES["0200"][1] * mult))
            line("0200", units=icu_days, unit_charge=icu_rate, rate=icu_rate)
        itemize = ctx.difficulty == "hard"
        for a in sc["ancillaries"]:
            if a["p"] < 1.0 and rng.random() > a["p"]:
                continue
            u_rng, c_rng = ANCILLARY_DEFAULTS.get(a["rev"], ((1, 3), (100, 500)))
            u_rng = a["units"] or u_rng
            c_rng = a["unit_charge"] or c_rng
            if itemize and a["rev"] in ("0250", "0301", "0305", "0258", "0410"):
                for day in range(los):
                    d = admit + dt.timedelta(days=day)
                    units = max(1, rng.randint(*u_rng) // max(1, los))
                    line(a["rev"], units=units, unit_charge=money(rng.uniform(*c_rng)), d=d)
            else:
                units = rng.randint(*u_rng)
                line(a["rev"], units=units, unit_charge=money(rng.uniform(*c_rng)))
    else:
        for v_i, d in enumerate(dates):
            for spec in sc["lines"]:
                if spec["first_only"] and v_i > 0:
                    continue
                if not spec["per_visit"] and v_i > 0:
                    continue
                if spec["p"] < 1.0 and rng.random() > spec["p"]:
                    continue
                if spec["requires"] and not any(isinstance(p, str) and p in ([principal] + secondary) for p in spec["ptr"]):
                    continue
                rev, hc = spec["code"]
                mods = [lr(side) if m == "{LR}" else m for m in spec["mods"]]
                if isinstance(hc, tuple):
                    hc = rng.choice(hc)
                if hc == "COLO":
                    if "K63.5" in secondary:
                        hc, mods = "45380", ["PT" if medicare_like else "33"]
                    elif medicare_like:
                        hc = "G0121"
                    else:
                        hc, mods = "45378", ["33"]
                units = rng.randint(*spec["units"])
                if hc:
                    unit_charge = money(round(C.CPT_HCPCS[hc][2] * mult, 2))
                else:
                    u_rng, c_rng = ANCILLARY_DEFAULTS.get(rev, ((1, 3), (100, 500)))
                    unit_charge = money(rng.uniform(*c_rng))
                line(rev, hcpcs=hc, mods=mods, units=units, unit_charge=unit_charge, d=d)
            if sc["key"] == "op_dialysis_month" and (ctx.difficulty != "easy") and rng.random() < (0.95 if ctx.difficulty == "hard" else 0.4):
                units = rng.choice([40, 60, 80, 100])
                line("0636", hcpcs="Q4081", units=units, unit_charge=money(C.CPT_HCPCS["Q4081"][2] * mult), d=d)
        if sc["key"] == "op_dialysis_month":
            for hc in ("80053", "85025"):
                rev = "0301" if hc == "80053" else "0305"
                line(rev, hcpcs=hc, units=1, unit_charge=money(C.CPT_HCPCS[hc][2] * mult), d=dates[0])

    # sort outpatient lines: by revenue code then date (the usual UB-04 convention)
    if not inpatient:
        lines.sort(key=lambda l: (l["revenue_code"], l["service_date"] or ""))
    for i, l in enumerate(lines, start=1):
        l["line_number"] = i

    total = money(sum(l["total_charges"] for l in lines))
    stmt_from, stmt_to = (dates[0], dates[-1])
    claim_date = min(stmt_to + dt.timedelta(days=rng.randint(2, 15)), ctx.latest_claim)

    # ---------------- providers ----------------
    if inpatient:
        att_spec = SURGICAL_ATTENDING.get(sc["key"], "Hospitalist")
    elif sc.get("ed"):
        att_spec = "Emergency Medicine"
    else:
        att_spec = OUTPATIENT_ATTENDING.get(sc["key"], "Family Medicine")
    attending = clinician_for(ctx, att_spec)
    operating = None
    if inpatient and sc["operating"]:
        if sc["key"] == "ip_hip_fracture":
            operating = clinician_for(ctx, "Orthopedic Surgery")
        else:
            operating = attending
    other_prov = []
    if sc.get("referring"):
        ref = clinician_for(ctx, "Family Medicine")
        other_prov.append({"qualifier": "DN", "npi": ref["npi"], "last": ref["name"]["last"], "first": ref["name"]["first"]})

    # ---------------- procedures ----------------
    principal_proc, other_procs = None, []
    if inpatient and sc["procedures"]:
        pdate = admit if sc["adm_type"] == ("3",) else admit + dt.timedelta(days=rng.randint(0, min(1, los - 1)))
        codes_ = [apply_side(p, side) for p in sc["procedures"]]
        if "30233N1" in codes_ and "D62" not in secondary:
            codes_.remove("30233N1")
        principal_proc = {"code": codes_[0], "date": iso(pdate)}
        other_procs = [{"code": c, "date": iso(pdate)} for c in codes_[1:]]
        for c in codes_:
            ctx.describe(c, "icd10pcs")

    # ---------------- codes / dates boxes ----------------
    tob = sc["tob"]
    dcn = None
    rs_p = {"easy": 0.0, "moderate": 0.05, "hard": 0.15}[ctx.difficulty]
    if rng.random() < rs_p:
        tob = tob[:3] + "7"
        dcn = "".join(rng.choice("0123456789") for _ in range(14))

    occurrence = []
    if inpatient and sc.get("occurrence"):
        occurrence.append({"code": sc["occurrence"], "date": iso(admit - dt.timedelta(days=rng.randint(0, 1)))})
    if not inpatient and sc.get("eci"):
        occurrence.append({"code": "05", "date": iso(dates[0])})
    if (sc.get("ed") or inpatient) and rng.random() < 0.35:
        occurrence.append({"code": "11", "date": iso(dates[0] - dt.timedelta(days=rng.randint(0, 3)))})

    value_codes = []
    if inpatient:
        value_codes.append({"code": "80", "amount": float(los)})
    if sc.get("value_codes"):
        value_codes.append({"code": "A8", "amount": money(rng.uniform(52, 118))})
        value_codes.append({"code": "A9", "amount": money(rng.choice(range(150, 193)))})

    admission = {"date": None, "hour": None, "type": None, "point_of_origin": None}
    discharge_hour = None
    if inpatient:
        adm_type = rng.choice(sc["adm_type"])
        hour = rng.randint(5, 8) if adm_type == "3" else rng.randint(0, 23)
        admission = {"date": iso(admit), "hour": f"{hour:02d}",
                     "type": adm_type, "point_of_origin": rng.choice(sc["origin"])}
        discharge_hour = f"{rng.randint(9, 19):02d}"
        status = rng.choice(sc["status"])
        if patient["age"] < 60 and status in ("03", "62"):
            status = "01"
    elif sc.get("ed"):
        admission = {"date": iso(dates[0]), "hour": f"{rng.randint(0, 23):02d}", "type": "1", "point_of_origin": "1"}
        status = "01"
    else:
        status = "01"

    # ---------------- payers / insureds ----------------
    def payer_row(p):
        name = p["display_name"]
        if p["category"] == "medicare":
            # institutional claims go to Medicare Part A (the MAC's Part A unit)
            name = f"MEDICARE PART A - {p['mac'].upper()}"
        return {"name": name, "health_plan_id": p.get("payer_id"),
                "release_of_information": "Y", "assignment_of_benefits": "Y",
                "prior_payments": None, "estimated_amount_due": None}

    rel_code = {"self": "18", "spouse": "01", "child": "19"}

    def insured_row(sub, payer_):
        return {"name": sub["person"]["name"], "relationship_code": rel_code[sub["relationship"]],
                "unique_id": sub["member_id"],
                "group_name": sub["employer"] if payer_["category"] == "commercial" else None,
                "group_number": sub["group_number"]}

    payers = [payer_row(payer)]
    insureds = [insured_row(cov["primary_sub"], payer)]
    if cov["secondary"]:
        payers.append(payer_row(cov["secondary"]))
        insureds.append(insured_row(cov["secondary_sub"], cov["secondary"]))
    auth = []
    if sc.get("prior_auth_p") and payer["category"] != "medicare" and rng.random() < sc["prior_auth_p"]:
        auth.append(rng.choice(["", "AUTH", "PA"]) + "".join(rng.choice("0123456789") for _ in range(rng.randint(8, 11))))
    employers = []
    if payer["category"] == "commercial" and cov["primary_sub"]["employer"] and rng.random() < 0.5:
        employers.append(cov["primary_sub"]["employer"])

    other_dx = [{"code": c, "poa": assign_poa(ctx, c) if inpatient else None} for c in secondary]
    for c in [principal] + secondary + eci:
        ctx.describe(c, "icd10cm")
    drg = drg_for(sc, secondary) if inpatient else None
    admitting = ADMITTING_DX.get(principal, principal) if inpatient else None
    if admitting:
        ctx.describe(admitting, "icd10cm")

    responsible = None
    if rng.random() < 0.6:
        p = cov["primary_sub"]["person"]
        responsible = {"name": p["name"], "address": p["address"]}

    fields = {
        "claim_id": f"claim_{ctx.index:04d}",
        "form_type": "UB-04",
        "form_version": "CMS-1450",
        "page_count": (len(lines) + 21) // 22,
        "billing_provider": {"name": hospital["name"], "address": hospital["address"],
                             "phone": hospital["phone"], "npi": hospital["npi"]},
        "pay_to_provider": None,
        "patient_control_number": "".join(rng.choice("0123456789") for _ in range(rng.randint(8, 12))),
        "medical_record_number": rng.choice(["MR", "M", ""]) + "".join(rng.choice("0123456789") for _ in range(rng.randint(6, 9))),
        "type_of_bill": tob,
        "federal_tax_id": hospital["ein"],
        "statement_period": {"from": iso(stmt_from), "through": iso(stmt_to)},
        "patient": {"id": None, "name": patient["name"], "address": patient["address"],
                    "date_of_birth": iso(patient["date_of_birth"]), "sex": patient["sex"]},
        "admission": admission,
        "discharge_hour": discharge_hour,
        "patient_discharge_status": status,
        "condition_codes": [],
        "accident_state": None,
        "occurrence_codes": occurrence,
        "occurrence_spans": [],
        "responsible_party": responsible,
        "value_codes": value_codes,
        "service_lines": lines,
        "total_charges": total,
        "total_non_covered_charges": None,
        "creation_date": iso(claim_date),
        "payers": payers,
        "insureds": insureds,
        "treatment_authorization_codes": auth,
        "document_control_number": dcn,
        "employer_names": employers,
        "dx_version_qualifier": "0",
        "principal_diagnosis": {"code": principal, "poa": "Y" if inpatient else None},
        "other_diagnoses": other_dx,
        "admitting_diagnosis": admitting,
        "patient_reason_diagnoses": [principal] if (sc.get("ed") and not inpatient) else [],
        "pps_code": drg,
        "external_cause_codes": [{"code": c, "poa": None if inpatient else None} for c in eci],
        "principal_procedure": principal_proc,
        "other_procedures": other_procs,
        "attending_provider": {"npi": attending["npi"], "last": attending["name"]["last"], "first": attending["name"]["first"]},
        "operating_provider": None if operating is None else {"npi": operating["npi"], "last": operating["name"]["last"], "first": operating["name"]["first"]},
        "other_providers": other_prov,
        "remarks": "CORRECTED CLAIM" if dcn else None,
        "code_code": {"qualifier": "B3", "code": hospital["taxonomy"]},
    }
    meta = {"scenario": sc["key"], "setting": sc["kind"], "payer_category": payer["category"],
            "payer_subtype": payer.get("subtype"), "payer_plan": payer["plan_name"],
            "secondary_payer": cov["secondary"]["display_name"] if cov["secondary"] else None,
            "secondary_payer_category": cov["secondary"]["category"] if cov["secondary"] else None,
            "patient_age": patient["age"],
            "length_of_stay": los if inpatient else None,
            "drg_note": "MS-DRG assigned with simplified CC/MCC logic, not a certified grouper" if inpatient else None}
    return fields, meta


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------
def build_claim(index, form, difficulty, payer_cat, cfg):
    """Build one claim. Deterministic for a given (seed, index)."""
    seed = cfg["dataset"]["seed"]
    first_ok = None
    for attempt in range(20):
        rng = random.Random(f"{seed}:{index}:{attempt}")
        ctx = Ctx(rng, cfg, index, form, difficulty, payer_cat)
        sc = choose_scenario(rng, form, payer_cat, difficulty)
        try:
            if form == "CMS-1500":
                fields, meta = build_cms1500(ctx, sc)
            else:
                fields, meta = build_ub04(ctx, sc)
        except RuntimeError:
            continue
        meta["difficulty"] = difficulty
        meta["code_descriptions"] = ctx.descriptions
        meta["rng_key"] = f"{seed}:{index}:{attempt}"
        result = (fields, meta, rng)
        # Hard documents: prefer a claim that spills onto more than one page
        # (up to 8 tries); otherwise keep the first successful build.
        if difficulty != "hard" or fields["page_count"] > 1:
            return result
        if first_ok is None:
            first_ok = result
        if attempt >= 7:
            break
    if first_ok is not None:
        return first_ok
    raise RuntimeError(f"could not build claim {index}")
