"""Build one structured claim (the answer key) from a scenario.

The output of build_claim() is a pair (fields, metadata):
  * fields   - every value that is printed on the form, normalized
               (ISO dates, numbers for money, dotted ICD-10 codes, ...).
               This is the ground truth an extraction agent is scored on.
  * metadata - generation details that are NOT printed on the form
               (scenario, difficulty, code descriptions, planted issues ...).

Real-world rules implemented here (references in docs/SCHEMA.md):
  * ICD-10-CM conventions: combination codes (E11.22, I12.x, I13.0, I11.0,
    J44.0), Excludes1 pairs, integral symptoms, severe-sepsis rule, BMI codes.
  * Scheduling: elective/office care on business days (no weekends or US
    federal holidays); repetitive outpatient services (PT, chemotherapy,
    dialysis) billed per calendar month.
  * Coordination of benefits: the patient's own plan is primary over a
    spouse's plan; children of two insured parents follow the birthday rule.
  * Payer-specific CMS-1500 / UB-04 conventions (Medicare blanks, Medigap
    "SAME"/COBA ID, Medicaid dual eligibles in box 10d, VFC vaccines, NDCs,
    CLIA numbers, ESRD value/occurrence/condition codes, ...).
"""

import datetime as dt
import random
from functools import lru_cache

from . import identity as ident
from .reference import codes as C
from .reference.geography import CITIES
from .reference.payers import build_payer, build_secondary, member_id, group_number, medicare_mbi, EMPLOYERS
from .reference.scenarios import (PROFESSIONAL, INSTITUTIONAL, ANCILLARY_DEFAULTS, EXTRA_ANCILLARIES,
                                  SCENARIOS)

PAYER_AGE = {"medicare": (65, 94), "medicare_advantage": (65, 92), "medicaid": (0, 64),
             "commercial": (0, 64), "tricare": (0, 64)}
FLU_SEASON_MONTHS = {1, 2, 3, 9, 10, 11, 12}
SIDE_PCS = {"K": {"1": "C", "2": "D"}, "H": {"1": "9", "2": "B"}, "F": {"1": "6", "2": "7"}}
ACUTE_POA_CODES = {"N17.9", "E87.1", "D62", "G93.41", "J96.01", "E86.0", "R65.20"}
ADMITTING_DX = {"A41.9": "R50.9", "J18.9": "R05.9", "I21.4": "R07.9", "K35.80": "R10.31",
                "K80.00": "R10.11", "K80.12": "R10.11", "A08.4": "R10.9", "U07.1": "R50.9"}
TRICKY_RATE = {"easy": 0.04, "moderate": 0.15, "hard": 0.2}
# Chronic conditions commonly listed as secondary diagnoses on inpatient claims
COMORBIDITY_POOL = ["I10", "E78.5", "E11.9", "Z87.891", "Z79.01", "F32.A", "K21.9", "E66.9",
                    "G47.33", "N18.30", "I25.10", "E03.9", "D64.9", "M19.90", "E55.9", "F41.1",
                    "Z95.1", "Z86.73", "Z88.0", "Z79.84"]

# ---------------------------------------------------------------------------
# ICD-10-CM coding conventions applied to every diagnosis list
# ---------------------------------------------------------------------------
# code -> codes whose presence means it must NOT also be reported
# (Excludes1 notes, or a more specific code for the same condition)
DROP_IF_PRESENT = {
    "Z87.891": {"F17.210"},                         # history of vs current nicotine dependence
    "D64.9": {"D62", "D63.1"},                      # unspecified vs specified anemia
    "E11.9": {"E11.65", "E11.40", "E11.22"},        # "without complications" vs a complication
    "F32.A": {"F33.1"},
    "N18.30": {"N18.4", "N18.6"},
    "N18.4": {"N18.6"},
    "Z86.73": {"I63.9"},                            # history of stroke vs current stroke
    "I10": {"I11.0", "I12.0", "I12.9", "I13.0"},    # hypertension is part of the combination code
    "M19.90": {"M16.11", "M16.12", "M17.11", "M17.12"},  # unspecified-site vs site-specific arthritis
}
# chronic conditions / status codes that are implausible below a minimum age
MIN_AGE = {"I25.10": 40, "Z95.1": 50, "Z86.73": 40, "N18.30": 40, "M19.90": 40, "I48.91": 40,
           "Z79.01": 30, "E78.5": 25, "G47.33": 25, "Z96.651": 40}
# stays where a "hard" document must not mean a longer, complicated stay
NO_LOS_BUMP = {"ip_vaginal_delivery", "ip_total_knee", "ip_total_hip"}
# sign/symptom -> definitive diagnoses it is routinely part of (guideline I.B.5)
INTEGRAL_SYMPTOMS = {
    "R30.0": {"N39.0"},
    "R05.9": {"J18.9", "J12.82", "U07.1", "J06.9", "J02.0", "J02.9", "J44.0", "J44.1"},
    "R50.9": {"A41.9", "J18.9", "J12.82", "U07.1"},
    "R00.2": {"I48.91"},
    "R07.9": {"I21.4"}, "R07.89": {"I21.4"},
    "R10.31": {"K35.80"},
    "R51.9": {"G43.909"},
    "M25.561": {"M17.11"}, "M25.562": {"M17.12"},
}
ORGAN_DYSFUNCTION = {"J96.01", "N17.9", "G93.41"}     # sepsis-associated (severe sepsis R65.20)


def apply_coding_rules(codes, age=None, max_total=None):
    """Apply ICD-10-CM conventions to a diagnosis list (first code = principal).

    Returns (codes, mapping) where mapping[old] is the code that replaced `old`
    (or None if it was removed). The first-listed code is never dropped.
    """
    out = list(dict.fromkeys(codes))
    mapping = {}

    def replace(old, new):
        i = out.index(old)
        if new in out:
            out.pop(i)
        else:
            out[i] = new
        mapping[old] = new

    def drop(code):
        if code in out[1:]:
            out.remove(code)
            mapping[code] = None

    # hypertension + heart failure -> I11.0, sequenced before the I50 code (I.C.9.a.1)
    i50 = next((c for c in out if c.startswith("I50.")), None)
    if i50 and "I10" in out:
        out.remove("I10")
        out.insert(out.index(i50), "I11.0")
        mapping["I10"] = "I11.0"
    # chronic kidney disease combination codes ("with" convention, I.A.15 / I.C.9.a.2-3)
    ckd = [c for c in out if c.startswith("N18.")]
    if ckd:
        stage5 = "N18.6" in ckd
        if "E11.9" in out:
            replace("E11.9", "E11.22")
        elif any(c.startswith("E11.") for c in out) and "E11.22" not in out:
            last_e11 = max(i for i, c in enumerate(out) if c.startswith("E11."))
            out.insert(last_e11 + 1, "E11.22")
        if "I11.0" in out and not stage5:
            replace("I11.0", "I13.0")
        if "I10" in out:
            replace("I10", "I12.0" if stage5 else "I12.9")
    # COPD with a lower respiratory infection -> J44.0
    if "J44.9" in out and any(c in out for c in ("J18.9", "J12.82")):
        replace("J44.9", "J44.0")
    # severe sepsis (R65.20) only with sepsis + associated acute organ dysfunction
    if "A41.9" in out and any(c in ORGAN_DYSFUNCTION for c in out):
        if "R65.20" not in out:
            out.insert(out.index("A41.9") + 1, "R65.20")
    elif "R65.20" in out:
        drop("R65.20")
    # Excludes1 / less specific duplicates, integral symptoms
    for code, blockers in DROP_IF_PRESENT.items():
        if code in out and blockers & set(out):
            drop(code)
    for code, definitive in INTEGRAL_SYMPTOMS.items():
        if code in out and definitive & set(out):
            drop(code)
    # status codes that need their condition
    for code in ("Z79.84", "Z79.4"):
        if code in out and not any(c.startswith("E11.") for c in out):
            drop(code)
    # adult BMI codes: age 20+, and only with an associated weight diagnosis
    if "Z68.30" in out:
        if age is not None and age < 20:
            drop("Z68.30")
        elif not any(c.startswith("E66") for c in out):
            out.insert(out.index("Z68.30"), "E66.9")
    # general exam: "with abnormal findings" only when a finding is coded
    if out[0] in ("Z00.00", "Z00.01"):
        new = "Z00.01" if any(not c.startswith("Z") for c in out[1:]) else "Z00.00"
        if new != out[0]:
            mapping[out[0]] = new
            out[0] = new
    # external cause codes are never first-listed and go last
    first = [c for c in out if not is_external_cause(c)]
    out = first + [c for c in out if is_external_cause(c)]
    if max_total is not None:
        for c in out[max_total:]:
            mapping[c] = None
        out = out[:max_total]
    return out, mapping


CONFLICTS = [({"I10"}, {"I11.0", "I12.9", "I12.0", "I13.0"}), ({"E11.9"}, {"E11.65", "E11.40", "E11.22"}),
             ({"Z87.891"}, {"F17.210"}), ({"N18.30"}, {"N18.4", "N18.6"}), ({"Z86.73"}, {"I63.9"}),
             ({"D64.9"}, {"D62", "D63.1"}), ({"F32.A"}, {"F33.1"})]


def add_comorbidities(ctx, principal, secondary, scenario_key):
    """Append realistic chronic secondary diagnoses (more for harder documents)."""
    if scenario_key == "ip_vaginal_delivery":
        return secondary      # O80 is only for uncomplicated deliveries
    k = {"easy": (0, 1), "moderate": (1, 3), "hard": (3, 6)}[ctx.difficulty]
    want = ctx.rng.randint(*k)
    present = {principal, *secondary}
    pool = [c for c in COMORBIDITY_POOL if c not in present and ctx.age >= MIN_AGE.get(c, 0)]
    ctx.rng.shuffle(pool)
    for code in pool:
        if want <= 0:
            break
        blocked = any((code in a and present & b) or (code in b and present & a) for a, b in CONFLICTS)
        if code == "Z79.84" and not any(c.startswith("E11") for c in present):
            blocked = True
        if blocked:
            continue
        secondary.append(code)
        present.add(code)
        want -= 1
    return secondary


ACUTE_PROF = {"urgent_care_uti", "urgent_care_respiratory", "ed_physician", "wrist_fracture"}
# Professional scenarios that are not scheduled in advance (any day of the week)
UNSCHEDULED_PROF = {"urgent_care_uti", "urgent_care_respiratory", "ed_physician", "hospitalist_admission",
                    "surgeon_lap_appy", "radiology_chest_read", "radiology_ct_head_read"}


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


def _years_before(d, n):
    """The same calendar day n years earlier (Feb 29 -> Feb 28 in non-leap years)."""
    try:
        return d.replace(year=d.year - n)
    except ValueError:
        return d.replace(year=d.year - n, day=28)


def pick_dob(rng, age, service_date):
    """A birth date such that the patient is exactly `age` on service_date."""
    start = _years_before(service_date, age + 1) + dt.timedelta(days=1)
    end = _years_before(service_date, age)
    if age == 0:
        end = service_date - dt.timedelta(days=1)
    dob = start + dt.timedelta(days=rng.randint(0, max((end - start).days, 0)))
    assert age_on(dob, service_date) == age, (dob, service_date, age)
    return dob


# ---------------------------------------------------------------------------
# calendar
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def federal_holidays(year):
    """US federal holidays (observed dates) for a year."""
    def nth_weekday(month, weekday, n):
        if n > 0:
            d = dt.date(year, month, 1)
            d += dt.timedelta(days=(weekday - d.weekday()) % 7)
            return d + dt.timedelta(weeks=n - 1)
        d = (dt.date(year, month + 1, 1) if month < 12 else dt.date(year + 1, 1, 1)) - dt.timedelta(days=1)
        return d - dt.timedelta(days=(d.weekday() - weekday) % 7)

    def observed(d):
        return d - dt.timedelta(days=1) if d.weekday() == 5 else d + dt.timedelta(days=1) if d.weekday() == 6 else d

    fixed = [observed(dt.date(year, m, day)) for m, day in ((1, 1), (6, 19), (7, 4), (11, 11), (12, 25))]
    floating = [nth_weekday(1, 0, 3), nth_weekday(2, 0, 3), nth_weekday(5, 0, -1),
                nth_weekday(9, 0, 1), nth_weekday(10, 0, 2), nth_weekday(11, 3, 4)]
    return frozenset(fixed + floating)


def is_business_day(d):
    return d.weekday() < 5 and d not in federal_holidays(d.year)


def next_business_day(d):
    while not is_business_day(d):
        d += dt.timedelta(days=1)
    return d


# ---------------------------------------------------------------------------
# scenario selection
# ---------------------------------------------------------------------------
def scenario_age_range(sc, payer_cat):
    lo, hi = PAYER_AGE[payer_cat]
    if sc.get("medicare_under_65") and payer_cat in ("medicare", "medicare_advantage"):
        lo = 30
    a_lo, a_hi = max(lo, sc["age"][0]), min(hi, sc["age"][1])
    return (a_lo, a_hi) if a_lo <= a_hi else None


def scenario_fits(sc, payer_cat):
    return (sc["payers"] is None or payer_cat in sc["payers"]) and scenario_age_range(sc, payer_cat) is not None


def compatible_scenarios(form, payer_cat):
    pool = PROFESSIONAL if form == "CMS-1500" else INSTITUTIONAL
    return [sc for sc in pool if scenario_fits(sc, payer_cat)]


def is_multi_line_capable(sc):
    if sc["form"] == "UB-04":
        return sc.get("kind") == "inpatient" or sc.get("visits", (1, 1))[1] > 1 or sc["key"] == "op_dialysis_month"
    codes = [ln["code"] for ln in sc["lines"]]
    return sc["visits"][1] > 1 or "PEDS_VAX" in codes or "HOSPITAL_COURSE" in codes


def choose_scenario(rng, form, payer_cat, difficulty, scenario_filter=None):
    cands, weights = [], []
    for sc in compatible_scenarios(form, payer_cat):
        if scenario_filter and not scenario_filter(sc):
            continue
        w = sc["weight"]
        if difficulty == "hard" and is_multi_line_capable(sc):
            w *= 4
        if difficulty == "easy" and is_multi_line_capable(sc):
            w *= 0.6
        cands.append(sc)
        weights.append(w)
    if not cands:
        raise RuntimeError("no compatible scenario")
    return weighted_choice(rng, cands, weights)


# ---------------------------------------------------------------------------
# people and insurance
# ---------------------------------------------------------------------------
class Ctx:
    """Mutable state shared while building one claim."""

    def __init__(self, rng, cfg, index, form, difficulty, payer_cat):
        self.rng, self.cfg, self.index = rng, cfg, index
        self.form, self.difficulty, self.payer_cat = form, difficulty, payer_cat
        self.tricky_rate = TRICKY_RATE[difficulty]
        self.ekey = f"{cfg['dataset']['seed']}:entities"
        self.city = rng.choice(CITIES)
        self.area_code = self.city[3]
        self.window_start = dt.date.fromisoformat(cfg["dataset"]["service_date_start"])
        self.window_end = dt.date.fromisoformat(cfg["dataset"]["service_date_end"])
        self.latest_claim = dt.date.fromisoformat(cfg["dataset"]["latest_claim_date"])
        self.dx_map = {}     # diagnosis code -> code that replaced it (coding rules)
        self.age = 0         # patient age, set once the patient exists


def make_patient(ctx, sc, first_dos):
    rng = ctx.rng
    lo, hi = scenario_age_range(sc, ctx.payer_cat)
    age = rng.randint(lo, hi)
    sex = sc["sex"] or rng.choice("MF")
    dob = pick_dob(rng, age, first_dos)
    ctx.age = age
    name = ident.person_name(rng, sex, tricky_rate=ctx.tricky_rate)
    if age < 18:
        name["suffix"] = None
    return {"name": name, "sex": sex, "date_of_birth": dob, "age": age,
            "address": ident.address_in(rng, ctx.city),
            "phone": ident.phone(rng, ctx.area_code)}


class Household:
    """The patient's family members who can hold insurance (created once, reused)."""

    def __init__(self, ctx, patient):
        self.ctx, self.patient = ctx, patient
        self._spouse, self._parents = None, None

    def _person(self, sex, age, last, same_addr_p):
        rng, p = self.ctx.rng, self.patient
        return {"name": ident.person_name(rng, sex, tricky_rate=self.ctx.tricky_rate, last=last),
                "sex": sex, "date_of_birth": pick_dob(rng, age, self.ctx.window_start),
                "address": p["address"] if rng.random() < same_addr_p else ident.address_in(rng, self.ctx.city),
                "phone": p["phone"]}

    def spouse(self):
        if self._spouse is None:
            rng, p = self.ctx.rng, self.patient
            other = "F" if p["sex"] == "M" else "M"
            sex = other if rng.random() < 0.97 else p["sex"]
            age = max(19, min(70, p["age"] + rng.randint(-6, 6)))
            last = p["name"]["last"] if rng.random() < 0.8 else None
            self._spouse = self._person(sex, age, last, 0.9)
        return self._spouse

    def parents(self):
        """Two parents, ordered by the birthday rule (earlier month/day in the year first)."""
        if self._parents is None:
            rng, p = self.ctx.rng, self.patient
            sexes = ["F", "M"] if rng.random() < 0.97 else [rng.choice("MF")] * 2
            people = []
            for i, sex in enumerate(sexes):
                age = min(66, p["age"] + rng.randint(20, 40))
                last = p["name"]["last"] if rng.random() < (0.85 if i == 0 else 0.6) else None
                people.append(self._person(sex, age, last, 0.9))
            people.sort(key=lambda q: (q["date_of_birth"].month, q["date_of_birth"].day))
            self._parents = people
        return self._parents


def make_coverage(ctx, patient):
    """Primary/secondary payer + insured person(s), following coordination-of-benefits rules."""
    rng = ctx.rng
    primary = build_payer(rng, ctx.payer_cat, ctx.city)
    sec_p = {"easy": 0.0, "moderate": 0.25, "hard": 0.7}[ctx.difficulty]
    secondary = build_secondary(rng, primary, ctx.city) if rng.random() < sec_p else None
    house = Household(ctx, patient)

    def subscriber(payer, rel, person):
        fmt = payer["id_format"]
        mid = medicare_mbi(rng) if fmt == "mbi" else member_id(rng, fmt)
        grp, employer = None, None
        if payer["category"] == "commercial":
            grp = group_number(rng, fmt)
            employer = rng.choice(EMPLOYERS) if rng.random() < 0.85 else None
        if rel == "self":
            person = {k: patient[k] for k in ("name", "sex", "date_of_birth", "address", "phone")}
        return {"relationship": rel, "person": person, "member_id": mid, "group_number": grp,
                "employer": employer}

    cat = primary["category"]
    cov = {"primary": primary, "secondary": secondary}
    if cat in ("commercial", "tricare"):
        age = patient["age"]
        dependent_child = age < 19 or (cat == "commercial" and age <= 25 and rng.random() < 0.5)
        if dependent_child:
            p1, p2 = house.parents()
            cov["primary_sub"] = subscriber(primary, "child", p1)
            if secondary:   # birthday rule: parent whose birthday comes first is primary
                cov["secondary_sub"] = subscriber(secondary, "child", p2)
        elif secondary:     # own (employee) plan is primary over the spouse's plan
            cov["primary_sub"] = subscriber(primary, "self", None)
            cov["secondary_sub"] = subscriber(secondary, "spouse", house.spouse())
        else:
            covered_by_spouse = ctx.difficulty != "easy" and rng.random() < 0.3
            cov["primary_sub"] = (subscriber(primary, "spouse", house.spouse()) if covered_by_spouse
                                  else subscriber(primary, "self", None))
    else:
        cov["primary_sub"] = subscriber(primary, "self", None)
        if secondary:      # Medigap / Medicaid (dual eligible): the patient's own coverage
            cov["secondary_sub"] = subscriber(secondary, "self", None)
    return cov


# ---------------------------------------------------------------------------
# dates
# ---------------------------------------------------------------------------
def pick_first_date(ctx, span_days, flu_season=False, scheduled=False):
    rng = ctx.rng
    last_start = ctx.window_end - dt.timedelta(days=span_days)
    n_days = (last_start - ctx.window_start).days
    if n_days < 0:
        raise RuntimeError("service window too short")
    for _ in range(500):
        d = ctx.window_start + dt.timedelta(days=rng.randint(0, n_days))
        if flu_season and d.month not in FLU_SEASON_MONTHS:
            continue
        if scheduled and not is_business_day(d):
            continue
        return d
    raise RuntimeError("no suitable date")


def visit_dates(ctx, first, n, gap, scheduled=False):
    dates = [first]
    for _ in range(n - 1):
        d = dates[-1] + dt.timedelta(days=ctx.rng.randint(*gap))
        dates.append(next_business_day(d) if scheduled else d)
    if dates[-1] > ctx.window_end:
        raise RuntimeError("visits run past the service window")
    return dates


def visits_in_one_month(ctx, n, gap, scheduled=True):
    """Repetitive outpatient services are billed monthly: all visits in one calendar month."""
    for n_try in range(n, 0, -1):
        span = (n_try - 1) * (gap[1] + 3)
        for _ in range(60):
            try:
                first = pick_first_date(ctx, span + 2, scheduled=scheduled)
                dates = visit_dates(ctx, first, n_try, gap, scheduled)
            except RuntimeError:
                continue
            if dates[-1].month == first.month and dates[-1].year == first.year:
                return dates
    raise RuntimeError("could not fit visits in one month")


def dialysis_sessions(ctx):
    """In-center hemodialysis three times a week for one whole calendar month."""
    rng = ctx.rng
    months = []
    d = ctx.window_start.replace(day=1)
    while d <= ctx.window_end:
        nxt = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        if d >= ctx.window_start and nxt - dt.timedelta(days=1) <= ctx.window_end:
            months.append(d)
        d = nxt
    if not months:
        raise RuntimeError("no full month in the service window")
    start = rng.choice(months)
    nxt = (start.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    weekdays = rng.choice([(0, 2, 4), (1, 3, 5)])          # Mon/Wed/Fri or Tue/Thu/Sat
    sessions = [start + dt.timedelta(days=i) for i in range((nxt - start).days)
                if (start + dt.timedelta(days=i)).weekday() in weekdays]
    if ctx.difficulty != "easy" and rng.random() < 0.3:     # one missed treatment
        sessions.pop(rng.randrange(1, len(sessions) - 1))
    return sessions


# ---------------------------------------------------------------------------
# diagnoses
# ---------------------------------------------------------------------------
def sample_optional(ctx, opt_dx, opt_k, side, exclude=()):
    rng = ctx.rng
    lo, hi = opt_k
    if ctx.difficulty == "easy":
        hi = min(hi, 1)
    elif ctx.difficulty == "hard":
        lo = min(hi, lo + 1)
        hi = hi + 1
    k = rng.randint(lo, hi) if hi >= lo else 0
    pool = [apply_side(c, side) for c in opt_dx
            if apply_side(c, side) not in exclude and ctx.age >= MIN_AGE.get(apply_side(c, side), 0)]
    rng.shuffle(pool)
    return pool[:k]


def choose_diagnoses(ctx, slot_codes, opt_dx, opt_k, side, age, max_total=12):
    chosen = list(dict.fromkeys(slot_codes))
    chosen += sample_optional(ctx, opt_dx, opt_k, side, exclude=chosen)
    out, mapping = apply_coding_rules(chosen, age=age, max_total=max_total)
    ctx.dx_map.update(mapping)
    return out


# ---------------------------------------------------------------------------
# CMS-1500
# ---------------------------------------------------------------------------
def resolve_pointers(ptr, dx_list, slot_codes, dx_map):
    letters = "ABCDEFGHIJKL"
    usable = [i for i, c in enumerate(dx_list) if not is_external_cause(c)]
    if ptr == "all":
        idx = usable[:4]
    else:
        idx = []
        for p in ptr:
            code = (slot_codes[p] if p < len(slot_codes) else None) if isinstance(p, int) else dx_map.get(p, p)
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


# number of vaccine components (antigens) counseled, for 90460/90461
VACCINE_COMPONENTS = {"90707": 3, "90700": 3, "90713": 1, "90716": 1, "90744": 1, "90656": 1, "90715": 3,
                      "90633": 1, "90734": 1, "90651": 1}


def pediatric_vaccines(rng, age, d, difficulty):
    """Vaccines due at a well-child visit by age (ACIP routine schedule, simplified)."""
    if age <= 1:     # 12-18 months: MMR #1, varicella #1, DTaP #4, HepB #3, HepA #1
        pool = ["90707", "90716", "90700", "90744", "90633"]
    elif age <= 3:   # HepA #2 / catch-up
        pool = ["90633"]
    elif age <= 6:   # 4-6 years: MMR #2, varicella #2, DTaP #5, IPV #4
        pool = ["90707", "90716", "90700", "90713"]
    elif age <= 10:
        pool = []
    else:            # 11-12 years: Tdap, MenACWY #1, HPV #1
        pool = ["90715", "90734", "90651"]
    n = {"easy": (1, 2), "moderate": (2, 3), "hard": (3, 5)}[difficulty]
    vax = rng.sample(pool, min(len(pool), rng.randint(*n))) if pool else []
    if d.month in FLU_SEASON_MONTHS and rng.random() < 0.7:
        vax.append("90656")
    return vax


def adult_vaccines(rng, age):
    if age >= 50:   # recombinant zoster from age 50 (ACIP)
        return ["90750"] + (["90715"] if rng.random() < 0.4 else [])
    return ["90715"] + (["90651"] if age <= 26 and rng.random() < 0.5 else [])


def build_professional_lines(ctx, sc, dx, slot_codes, dates, patient, payer_cat, side, pos):
    rng = ctx.rng
    medicare_like = payer_cat in ("medicare", "medicare_advantage")
    lines = []

    def add(code, ptrs, d, mods=(), units=1):
        lines.append({"code": code, "mods": [m for m in mods if m], "ptr": ptrs, "units": units,
                      "date_from": d, "date_to": d})

    def ptrs(p):
        return resolve_pointers(p, dx, slot_codes, ctx.dx_map)

    for v_i, d in enumerate(dates):
        for spec in sc["lines"]:
            if spec["first_only"] and v_i > 0:
                continue
            if spec["p"] < 1.0 and rng.random() > spec["p"]:
                continue
            code = spec["code"]
            mods = [lr(side) if m == "{LR}" else m for m in spec["mods"]]
            if spec["requires"] and not any(isinstance(p, str) and ctx.dx_map.get(p, p) in dx for p in spec["ptr"]):
                continue
            if code == "PREV":
                add(preventive_code(patient["age"]), ptrs(spec["ptr"]), d)
            elif code == "FLU":
                if d.month not in FLU_SEASON_MONTHS:
                    continue
                if "Z23" not in dx:
                    if len(dx) >= 12:
                        continue
                    dx.append("Z23")
                p = ptrs(["Z23"])
                if medicare_like:   # 65+: high-dose or adjuvanted vaccine preferred (ACIP)
                    add("G0008", p, d)
                    add(rng.choice(["90662", "90653"]), p, d)
                else:
                    add("90471", p, d)
                    add("90656", p, d)
            elif code == "PEDS_VAX":
                vax = pediatric_vaccines(rng, patient["age"], d, ctx.difficulty)
                if not vax:
                    continue
                p = ptrs([1])
                for v in vax:
                    add(v, p, d)
                add("90460", p, d, units=len(vax))
                extra = sum(VACCINE_COMPONENTS[v] - 1 for v in vax)
                if extra:
                    add("90461", p, d, units=extra)
            elif code == "ADULT_VAX":
                vax = adult_vaccines(rng, patient["age"])
                p = ptrs([0])
                add("90471", p, d)
                if len(vax) > 1:
                    add("90472", p, d, units=len(vax) - 1)
                for v in vax:
                    add(v, p, d)
            elif code == "COLO":
                p = ptrs([0, "K63.5"])
                if "K63.5" in dx:
                    add("45380", p, d, mods=["PT" if medicare_like else "33"])
                elif medicare_like:
                    add("G0121", p, d)
                else:
                    add("45378", p, d, mods=["33"])
            elif code == "HOSPITAL_COURSE":
                n = len(dates)
                if v_i == 0:
                    c = rng.choice(["99223", "99222"])
                elif v_i == n - 1:
                    c = rng.choice(["99238", "99239"])
                else:
                    c = rng.choice(["99232", "99232", "99233", "99231"])
                add(c, ptrs("all"), d)
            else:
                c = rng.choice(code) if isinstance(code, tuple) else code
                add(c, ptrs(spec["ptr"]), d, mods=mods, units=rng.randint(*spec["units"]))

    # a venipuncture is only billed when a laboratory test is billed
    if not any(C.is_lab_test(l["code"]) for l in lines):
        lines[:] = [l for l in lines if l["code"] != "36415"]
    # Z23 listed for vaccines that were not given (e.g. no vaccine due) -> remove
    if dx and dx[-1] == "Z23" and not any(l["code"] in C.VACCINE_PRODUCTS for l in lines):
        dx.pop()
    for ln in lines:
        # NCCI: manual therapy with therapeutic activities on the same day needs modifier 59
        if ln["code"] == "97140" and any(o["code"] == "97530" and o["date_from"] == ln["date_from"] for o in lines):
            ln["mods"] = ["59"] + ln["mods"]
        # Medicare: CLIA-waived office tests carry modifier QW
        if medicare_like and pos in ("11", "20") and ln["code"] in C.CLIA_WAIVED:
            ln["mods"].append("QW")
        # Original Medicare: single-dose container fully used -> JZ (a whole Kenalog vial here)
        if payer_cat == "medicare" and ln["code"] in C.SINGLE_DOSE_UNITS \
                and ln["units"] % C.SINGLE_DOSE_UNITS[ln["code"]] == 0:
            ln["mods"].append("JZ")
    return lines


def name_first_last(name, credential=None):
    s = f"{name['first']} {name['middle_initial'] + ' ' if name.get('middle_initial') else ''}{name['last']}"
    return f"{s} {credential}" if credential else s


def build_cms1500(ctx, sc):
    rng = ctx.rng
    pos = rng.choice(sc["pos"])
    scheduled = sc["key"] not in UNSCHEDULED_PROF and not (sc["key"] == "wrist_fracture" and pos == "20")
    n_visits = rng.randint(*sc["visits"])
    if ctx.difficulty == "hard":
        n_visits = sc["visits"][1]
    elif ctx.difficulty == "easy":
        n_visits = min(n_visits, 2)
    span = (n_visits - 1) * (sc["visit_gap"][1] + (3 if scheduled else 0)) + 4
    first = pick_first_date(ctx, span, flu_season=(sc["key"] == "medicare_flu_shot"), scheduled=scheduled)
    dates = visit_dates(ctx, first, n_visits, sc["visit_gap"], scheduled)
    side = rng.choice("12") if sc["side"] else "1"

    patient = make_patient(ctx, sc, first)
    cov = make_coverage(ctx, patient)
    payer = cov["primary"]
    cat = payer["category"]
    medicare_primary = cat == "medicare"
    sec = cov["secondary"]

    slot_codes = [apply_side(rng.choice(s), side) for s in sc["dx"]]
    dx = choose_diagnoses(ctx, slot_codes, sc["opt_dx"], sc["opt_k"], side, patient["age"])
    slot_codes = [ctx.dx_map.get(c, c) for c in slot_codes]
    lines = build_professional_lines(ctx, sc, dx, slot_codes, dates, patient, cat, side, pos)
    if not lines:
        raise RuntimeError("no lines")

    # ---- providers --------------------------------------------------------
    org = ident.provider_org(rng, sc["specialty"], ctx.city, ctx.ekey)
    doc = ident.clinician(rng, sc["specialty"], ctx.city, ctx.ekey) if sc["billing"] != "org_only" else None
    if sc["billing"] == "solo" and doc:
        org = ident.solo_practice(doc, ctx.city, ctx.ekey)
    # Box 32: an outside facility (hospital / ASC, with its NPI), or the billing
    # provider's own office (name/address only - 32a is never the billing NPI).
    if sc["facility"] == "hospital" or (sc["facility"] == "asc" and pos == "22"):
        h = ident.hospital(rng, ctx.city, ctx.ekey)
        facility = {"name": h["name"], "address": h["address"], "npi": h["npi"]}
    elif sc["facility"] == "asc":
        a = ident.asc(rng, ctx.city, ctx.ekey)
        facility = {"name": a["name"], "address": a["address"], "npi": a["npi"]}
    elif cat in ("medicare", "medicare_advantage") or rng.random() < 0.4:
        facility = {"name": org["name"], "address": org["address"], "npi": None}
    else:
        facility = None

    # ---- service lines ----------------------------------------------------
    multiplier = rng.uniform(0.85, 1.25)
    vfc = cat == "medicaid" and patient["age"] < 19
    report_ndc = cat == "medicaid" or (cat == "commercial" and rng.random() < 0.4)
    service_lines = []
    for i, ln in enumerate(lines, start=1):
        code, mods = ln["code"], list(ln["mods"])
        prof = C.CPT_HCPCS[code][1]
        if "26" in mods:              # professional component only (~30% of the global fee)
            prof *= 0.3
        unit_price = money(round(prof * multiplier))
        if vfc and code in C.VACCINE_PRODUCTS:
            unit_price, mods = 0.0, ["SL"] + mods   # state-supplied (VFC) vaccine: no charge
        supp = C.ndc_for(code, ln["units"], ln["date_from"]) if report_ndc else None
        is_well_visit = code in ("99392", "99393", "99394")
        service_lines.append({
            "line_number": i, "date_from": iso(ln["date_from"]), "date_to": iso(ln["date_to"]),
            "place_of_service": pos, "emergency": True if (pos == "23" and not medicare_primary) else None,
            "procedure_code": code, "modifiers": mods[:4],
            "diagnosis_pointers": ln["ptr"], "charges": money(unit_price * ln["units"]),
            "units": ln["units"],
            "epsdt": "Y" if (cat == "medicaid" and is_well_visit) else None,
            "family_planning": None,
            "rendering_provider_npi": doc["npi"] if (doc and sc["billing"] == "group") else None,
            "supplemental_info": supp,
        })
    total = money(sum(l["charges"] for l in service_lines))
    last_dos = max(dates)

    # ---- dates (box 18 discharge is never after the claim is signed) ------
    hosp = None
    end_ref = last_dos
    if sc["hospitalization"] or pos == "21":
        hospitalist = sc["key"].startswith("hospitalist")
        # elective surgery: admitted the morning of surgery; urgent surgery: up to a day before
        h_from = dates[0] - dt.timedelta(days=0 if (hospitalist or scheduled) else rng.randint(0, 1))
        h_to = dates[-1] + dt.timedelta(days=0 if hospitalist else rng.randint(1, 2 if scheduled else 3))
        hosp = {"from": iso(h_from), "to": iso(h_to)}
        end_ref = max(end_ref, h_to)
    claim_date = min(end_ref + dt.timedelta(days=rng.randint(1, 12)), ctx.latest_claim)
    if claim_date < end_ref:
        raise RuntimeError("claim would be signed before the services ended")

    # ---- insured / boxes 4-11 ---------------------------------------------
    sub = cov["primary_sub"]
    ins_person = sub["person"]
    rel = sub["relationship"]
    patient_phone = patient["phone"] if rng.random() < 0.7 else None
    if medicare_primary:
        insured_phone = None
    elif rel == "self":
        insured_phone = patient_phone
    else:
        insured_phone = ins_person["phone"] if rng.random() < 0.5 else None
    no_dob = medicare_primary or cat == "medicaid"
    insured = {
        "id": sub["member_id"],
        "name": None if medicare_primary else ins_person["name"],
        "address": None if medicare_primary else ins_person["address"],
        "phone": insured_phone,
        "policy_group_or_feca_number": "NONE" if medicare_primary else sub["group_number"],
        "date_of_birth": None if no_dob else iso(ins_person["date_of_birth"]),
        "sex": None if no_dob else ins_person["sex"],
        "other_claim_id": None,
        "insurance_plan_name": None if medicare_primary else payer["plan_name"],
    }
    other, claim_codes = None, None
    if sec:
        s2 = cov["secondary_sub"]
        if sec["category"] == "medigap":
            # CMS item 9: "SAME" when the Medigap enrollee is the patient; 9a "MEDIGAP" + policy
            # number; 9d the Medigap insurer's 5-digit COBA ID
            other = {"insured_name": "SAME" if s2["relationship"] == "self" else s2["person"]["name"],
                     "policy_or_group_number": "MEDIGAP " + s2["member_id"],
                     "insurance_plan_name": sec["coba_id"]}
        elif sec["category"] == "medicaid" and medicare_primary:
            claim_codes = "MCD" + s2["member_id"]       # dual eligible: CMS item 10d
        else:
            other = {"insured_name": s2["person"]["name"],
                     "policy_or_group_number": s2["group_number"] or s2["member_id"],
                     "insurance_plan_name": sec["plan_name"]}

    referring = None
    if sc["referring"]:
        rdoc = ident.clinician(rng, "Family Medicine", ctx.city, ctx.ekey)
        referring = {"qualifier": sc["referring"], "name": name_first_last(rdoc["name"], rdoc["credential"]),
                     "npi": rdoc["npi"]}

    current_illness = None
    if sc["accident"] or (sc["key"] in ACUTE_PROF and rng.random() < 0.5):
        back = rng.randint(0, 2) if sc["accident"] else rng.randint(0, 5)
        current_illness = {"date": iso(dates[0] - dt.timedelta(days=back)),
                           "qualifier": None if medicare_primary else "431"}

    resub = None
    rs_p = {"easy": 0.0, "moderate": 0.05, "hard": 0.2}[ctx.difficulty]
    if not medicare_primary and rng.random() < rs_p:   # Medicare: box 22 not used
        resub = {"code": "7", "original_ref_no": "".join(rng.choice("0123456789") for _ in range(13))}
    # Box 23: CLIA number for laboratory tests, otherwise a prior authorization number
    has_lab = any(C.is_lab_test(l["procedure_code"]) for l in service_lines)
    clia = org["clia"] if has_lab and (cat in ("medicare", "medicare_advantage") or rng.random() < 0.5) else None
    prior_auth = None
    if not clia and sc["prior_auth_p"] and cat != "medicare" and rng.random() < sc["prior_auth_p"]:
        prior_auth = rng.choice(["PA", "AUTH", ""]) + "".join(rng.choice("0123456789") for _ in range(rng.randint(8, 11)))

    copay = None
    preventive_only = sc["key"] in ("preventive_adult", "well_child", "adult_vaccines")   # ACA sec. 2713
    if cat == "commercial" and pos in ("11", "20", "10", "02") and not preventive_only and rng.random() < 0.35:
        copay = money(rng.choice([20, 25, 30, 40, 50, 75]))

    # Box 27: assignment is mandatory for Medicaid, Medicare labs and non-physician
    # practitioners, dual eligibles and Medigap crossovers; only some non-participating
    # physicians (Medicare) and out-of-network providers (commercial) decline it.
    accept = True
    if cat == "commercial" and rng.random() < 0.03:
        accept = False
    elif medicare_primary and not sec and doc and doc["credential"] in ("MD", "DO") and rng.random() < 0.04:
        accept = False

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
            "address": patient["address"], "phone": patient_phone,
            "relationship_to_insured": None if medicare_primary else rel,
            "account_number": rng.choice(["", "A", "PT", "ACCT"]) + "".join(rng.choice("0123456789") for _ in range(rng.randint(6, 9))),
        },
        "other_insured": other,
        "condition_related_to": {"employment": False, "auto_accident": False, "auto_accident_state": None,
                                 "other_accident": bool(sc["accident"])},
        "claim_codes": claim_codes,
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
        "clia_number": clia,
        "service_lines": service_lines,
        "federal_tax_id": {"number": org["ein"].replace("-", ""), "type": "EIN"},
        "accept_assignment": accept,
        "has_other_health_plan": None if medicare_primary else bool(sec),
        "total_charge": total,
        "amount_paid": copay,
        "physician_signature": {
            "name": "SIGNATURE ON FILE" if doc is None else name_first_last(doc["name"], doc["credential"]),
            "date": iso(claim_date)},
        "service_facility": facility,
        "billing_provider": {
            "name": org["name"], "address": org["address"], "phone": org["phone"], "npi": org["npi"],
            "other_id": ("ZZ" + org["taxonomy"]) if (not medicare_primary and rng.random() < 0.4) else None},
    }
    meta = {"scenario": sc["key"], "specialty": sc["specialty"], "setting": "professional",
            "payer_category": cat, "payer_subtype": payer.get("subtype"),
            "payer_plan": payer["plan_name"],
            "secondary_payer": sec["display_name"] if sec else None,
            "secondary_payer_category": sec["category"] if sec else None,
            "patient_age": patient["age"],
            "rendering_provider": None if doc is None else {
                "name": name_first_last(doc["name"], doc["credential"]), "npi": doc["npi"],
                "taxonomy": doc["taxonomy"]}}
    return fields, meta


# ---------------------------------------------------------------------------
# UB-04
# ---------------------------------------------------------------------------
def assign_poa(ctx, code, principal=False):
    if "poa_exempt" in C.ICD10_CM[code][1]:
        return None
    if principal:
        return "Y"
    if code in ACUTE_POA_CODES:
        return ctx.rng.choices(["Y", "N", "U", "W"], weights=[75, 17, 5, 3])[0]
    return "Y"


def drg_for(sc, dx_secondary):
    """Simplified MS-DRG severity: any MCC -> MCC DRG, else any CC -> CC DRG (with CC exclusions)."""
    flags = set()
    for c in dx_secondary:
        if c not in sc["cc_excl"]:
            flags |= C.ICD10_CM[c][1]
    base, cc, mcc = sc["drg"]
    if "mcc" in flags:
        return mcc
    if "cc" in flags:
        return cc
    return base


def clinician_for(ctx, specialty):
    return ident.clinician(ctx.rng, specialty, ctx.city, ctx.ekey)


def build_ub04(ctx, sc):
    rng = ctx.rng
    key = sc["key"]
    side = rng.choice("12") if sc.get("side") else "1"
    inpatient = sc["kind"] == "inpatient"
    dialysis = key == "op_dialysis_month"
    lines = []

    # ---------------- dates ----------------
    adm_type = rng.choice(sc["adm_type"]) if inpatient else None
    if inpatient:
        los = rng.randint(*sc["los"])
        if ctx.difficulty == "hard" and key not in NO_LOS_BUMP:
            los = sc["los"][1] + rng.randint(0, 2)
        admit = pick_first_date(ctx, los + 2, scheduled=(adm_type == "3"))
        discharge = admit + dt.timedelta(days=los)
        dates = [admit, discharge]
    elif dialysis:
        dates = dialysis_sessions(ctx)
    else:
        n_visits = rng.randint(*sc["visits"])
        if ctx.difficulty == "hard":
            n_visits = sc["visits"][1] + (2 if key == "op_physical_therapy" else 0)
        elif ctx.difficulty == "easy":
            n_visits = min(n_visits, max(sc["visits"][0], 2))
        scheduled = not sc.get("ed")
        if sc.get("monthly"):
            dates = visits_in_one_month(ctx, n_visits, sc["visit_gap"], scheduled)
        else:
            first = pick_first_date(ctx, (n_visits - 1) * (sc["visit_gap"][1] + 3) + 4, scheduled=scheduled)
            dates = visit_dates(ctx, first, n_visits, sc["visit_gap"], scheduled)

    patient = make_patient(ctx, sc, dates[0])
    cov = make_coverage(ctx, patient)
    payer = cov["primary"]
    cat = payer["category"]
    medicare_like = cat in ("medicare", "medicare_advantage")
    hospital = ident.hospital(rng, ctx.city, ctx.ekey, renal=dialysis)
    mult = rng.uniform(0.85, 1.3)
    esa = dialysis and ctx.difficulty != "easy" and rng.random() < (0.95 if ctx.difficulty == "hard" else 0.6)

    # ---------------- diagnoses ----------------
    if inpatient:
        principal = apply_side(rng.choice(sc["principal"]), side)
        secondary = [apply_side(c, side) for c in sc["req_dx"]]
        secondary += sample_optional(ctx, sc["opt_dx"], sc["opt_k"], side, exclude=[principal] + secondary)
        secondary = add_comorbidities(ctx, principal, secondary, key)
        all_dx, _ = apply_coding_rules([principal] + secondary, age=patient["age"], max_total=18)
    else:
        slot_codes = [apply_side(rng.choice(s), side) for s in sc["dx"]]
        all_dx = choose_diagnoses(ctx, slot_codes, sc["opt_dx"], sc["opt_k"], side, patient["age"], max_total=18)
        if esa:   # anemia in CKD is the indication for the ESA (Ch. 8 sec. 60.4)
            all_dx.insert(all_dx.index("N18.6") + 1, "D63.1")
            all_dx, _ = apply_coding_rules(all_dx, age=patient["age"], max_total=18)
    principal, secondary = all_dx[0], all_dx[1:]
    eci = list(sc["eci"])

    def line(rev, hcpcs=None, mods=(), units=1, unit_charge=None, d=None, rate=None):
        lines.append({"revenue_code": rev, "description": C.REVENUE_CODES[rev][0],
                      "hcpcs": hcpcs, "modifiers": list(mods), "rate": rate,
                      "service_date": iso(d), "units": units, "total_charges": money(unit_charge * units),
                      "non_covered_charges": None, "supplemental_info": None})

    def default_charge(rev):
        u_rng, c_rng = ANCILLARY_DEFAULTS.get(rev, ((1, 3), (100, 500)))
        return u_rng, c_rng

    # ---------------- service lines ----------------
    obs_through = None
    if inpatient:
        icu_days = rng.randint(*sc["icu"]) if los > 1 else 0
        room_rate = money(round(C.REVENUE_CODES[sc["room"]][1] * mult))
        line(sc["room"], units=los - icu_days, unit_charge=room_rate, rate=room_rate)
        if icu_days:
            icu_rate = money(round(C.REVENUE_CODES["0200"][1] * mult))
            line("0200", units=icu_days, unit_charge=icu_rate, rate=icu_rate)
        for a in sc["ancillaries"]:
            if a["p"] < 1.0 and rng.random() > a["p"]:
                continue
            u_rng, c_rng = default_charge(a["rev"])
            u_rng, c_rng = a["units"] or u_rng, a["unit_charge"] or c_rng
            line(a["rev"], units=rng.randint(*u_rng), unit_charge=money(rng.uniform(*c_rng)))
        if key == "ip_gi_bleed" and "D62" in secondary:     # transfusion of packed red cells
            for rev in ("0381", "0391"):
                u_rng, c_rng = default_charge(rev)
                line(rev, units=rng.randint(*u_rng), unit_charge=money(rng.uniform(*c_rng)))
        # longer / more complex stays use more ancillary departments (one summary line each)
        if key != "ip_vaginal_delivery":
            n_extra = {"easy": 0, "moderate": rng.randint(0, 3), "hard": rng.randint(9, 13)}[ctx.difficulty]
            used = {l["revenue_code"] for l in lines}
            pool = [r for r in EXTRA_ANCILLARIES if r not in used]
            for rev in rng.sample(pool, min(n_extra, len(pool))):
                u_rng, c_rng = default_charge(rev)
                line(rev, units=rng.randint(*u_rng), unit_charge=money(rng.uniform(*c_rng)))
    elif dialysis:
        urr_mod = rng.choices(["G5", "G4"], weights=[85, 15])[0]
        access_mod = rng.choices(["V7", "V6", "V5"], weights=[65, 20, 15])[0]
        esa_units = rng.choice([40, 60, 80, 100])
        esa_rev = "0635" if esa_units >= 100 else "0634"      # EPO <10,000 vs 10,000+ units
        hd_charge = money(round(C.CPT_HCPCS["90999"][2] * mult, 2))
        for i, d in enumerate(dates):
            mods = [urr_mod] + ([access_mod] if i == len(dates) - 1 else [])
            line("0821", hcpcs="90999", mods=mods, units=1, unit_charge=hd_charge, d=d)
            if esa:
                line(esa_rev, hcpcs="Q4081", mods=["JA"], units=esa_units,
                     unit_charge=money(C.CPT_HCPCS["Q4081"][2] * mult), d=d)
        for hc, rev in (("80053", "0301"), ("85025", "0305")):     # monthly ESRD labs
            line(rev, hcpcs=hc, units=1, unit_charge=money(C.CPT_HCPCS[hc][2] * mult), d=dates[0])
    else:
        for v_i, d in enumerate(dates):
            for spec in sc["lines"]:
                if spec["first_only"] and v_i > 0:
                    continue
                if not spec["per_visit"] and v_i > 0:
                    continue
                if spec["p"] < 1.0 and rng.random() > spec["p"]:
                    continue
                if spec["requires"] and not any(isinstance(p, str) and ctx.dx_map.get(p, p) in all_dx
                                                for p in spec["ptr"]):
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
                    unit_charge = money(rng.uniform(*default_charge(rev)[1]))
                line(rev, hcpcs=hc, mods=mods, units=units, unit_charge=unit_charge, d=d)
        for ln in lines:   # NCCI: 97140 with 97530 on the same day -> modifier 59
            if ln["hcpcs"] == "97140" and any(o["hcpcs"] == "97530" and o["service_date"] == ln["service_date"]
                                              for o in lines):
                ln["modifiers"] = ["59"] + ln["modifiers"]
    # observation stays: hours run from the ED arrival; the stay can cross midnight
    arrival_hour = rng.randint(0, 23) if sc.get("ed") else None
    if key == "op_observation":
        obs_hours = next(l["units"] for l in lines if l["hcpcs"] == "G0378")
        end = dt.datetime.combine(dates[0], dt.time(arrival_hour)) + dt.timedelta(hours=obs_hours + rng.randint(2, 4))
        obs_through = end.date()
        if obs_through > dates[0]:
            for ln in lines:      # echo done the next morning
                if ln["hcpcs"] == "93306":
                    ln["service_date"] = iso(dates[0] + dt.timedelta(days=1))
    # Original Medicare: drugs from single-dose containers carry JZ (nothing discarded) or
    # are followed by a JW line with the discarded amount (CMS JW/JZ policy)
    if cat == "medicare":
        for ln in list(lines):
            per = C.SINGLE_DOSE_UNITS.get(ln["hcpcs"])
            if not per:
                continue
            waste = -ln["units"] % per
            if waste == 0:
                ln["modifiers"].append("JZ")
            else:
                jw = dict(ln, modifiers=[m for m in ln["modifiers"] if m in ("JA", "JB")] + ["JW"], units=waste,
                          total_charges=money(ln["total_charges"] / ln["units"] * waste))
                lines.insert(lines.index(ln) + 1, jw)
    # Medicaid requires the NDC for physician-administered drugs (FL43)
    if cat == "medicaid":
        for ln in lines:
            if ln["hcpcs"] and ln["revenue_code"] in ("0636", "0634", "0635", "0258"):
                ln["supplemental_info"] = C.ndc_for(ln["hcpcs"], ln["units"], dt.date.fromisoformat(ln["service_date"]))

    # revenue codes in ascending order (NUBC); outpatient lines by date within a code
    lines.sort(key=lambda l: (l["revenue_code"], l["service_date"] or ""))
    for i, l in enumerate(lines, start=1):
        l["line_number"] = i

    total = money(sum(l["total_charges"] for l in lines))
    stmt_from = dates[0]
    stmt_to = max([dates[-1], obs_through or dates[-1]] +
                  [dt.date.fromisoformat(l["service_date"]) for l in lines if l["service_date"]])
    claim_date = min(stmt_to + dt.timedelta(days=rng.randint(2, 15)), ctx.latest_claim)
    if claim_date < stmt_to:
        raise RuntimeError("claim created before the statement period ended")

    # ---------------- providers ----------------
    if inpatient:
        att_spec = sc["attending"]
    elif sc.get("ed"):
        att_spec = "Emergency Medicine"
    else:
        att_spec = sc["attending"]
    attending = clinician_for(ctx, att_spec)
    other_prov = []
    if sc.get("referring"):
        ref = clinician_for(ctx, "Family Medicine")
        other_prov.append({"qualifier": "DN", "npi": ref["npi"], "last": ref["name"]["last"], "first": ref["name"]["first"]})

    # ---------------- procedures (FL74) and operating physician (FL77) ----------------
    principal_proc, other_procs, operating = None, [], None
    if inpatient and sc["procedures"]:
        pdate = admit if adm_type == "3" else admit + dt.timedelta(days=rng.randint(0, min(1, los - 1)))
        codes_ = [apply_side(p, side) for p in sc["procedures"]]
        if "30233N1" in codes_ and "D62" not in secondary:
            codes_.remove("30233N1")
        principal_proc = {"code": codes_[0], "date": iso(pdate)}
        other_procs = [{"code": c, "date": iso(pdate)} for c in codes_[1:]]
        operating = clinician_for(ctx, sc["operating_specialty"]) if sc["operating_specialty"] else attending

    # ---------------- codes / dates boxes ----------------
    tob = sc["tob"]
    dcn, remarks = None, None
    condition_codes = ["71"] if dialysis else []       # full care in unit
    rs_p = {"easy": 0.0, "moderate": 0.05, "hard": 0.15}[ctx.difficulty]
    if rng.random() < rs_p:
        tob = tob[:3] + "7"
        dcn = "".join(rng.choice("0123456789") for _ in range(14))
        reason = rng.choice(["D1", "D2", "D9"])        # claim change reason (required on xx7)
        condition_codes.append(reason)
        remarks = {"D1": "CORRECTED CLAIM - REVISED CHARGES",
                   "D2": "CORRECTED CLAIM - REVISED HCPCS/REV CODES",
                   "D9": "CORRECTED CLAIM - CORRECTED DIAGNOSIS CODES"}[reason]
    condition_codes.sort()

    occurrence = []
    if inpatient and sc.get("occurrence"):
        occurrence.append({"code": sc["occurrence"], "date": iso(admit - dt.timedelta(days=rng.randint(0, 1)))})
    if not inpatient and sc.get("eci"):
        occurrence.append({"code": "05", "date": iso(dates[0])})
    unscheduled = sc.get("ed") or (inpatient and adm_type in ("1", "2") and key != "ip_vaginal_delivery")
    if unscheduled and not occurrence and rng.random() < 0.35:   # onset of symptoms (not with an accident)
        occurrence.append({"code": "11", "date": iso(dates[0] - dt.timedelta(days=rng.randint(0, 3)))})
    if key == "op_physical_therapy" and any(l["hcpcs"] in ("97161", "97162") for l in lines):
        occurrence.append({"code": "35", "date": iso(dates[0])})     # PT start of care
    if dialysis:
        occurrence.append({"code": "51", "date": iso(rng.choice(dates[: max(1, len(dates) // 2)]))})
    occurrence.sort(key=lambda o: o["code"])

    value_codes = []
    if inpatient:
        value_codes.append({"code": "80", "amount": float(los)})
    if dialysis:
        value_codes += [{"code": "48", "amount": money(round(rng.uniform(9.6, 12.2), 1))},   # hemoglobin
                        {"code": "A8", "amount": money(rng.uniform(52, 118))},             # weight kg
                        {"code": "A9", "amount": money(rng.choice(range(150, 193)))},      # height cm
                        {"code": "D5", "amount": money(round(rng.uniform(1.25, 1.85), 2))}]  # Kt/V
    value_codes.sort(key=lambda v: v["code"])

    if inpatient:
        hour = rng.randint(5, 8) if adm_type == "3" else rng.randint(0, 23)
        admission = {"date": iso(admit), "hour": f"{hour:02d}", "type": adm_type,
                     "point_of_origin": rng.choice(sc["origin"])}
        discharge_hour = f"{rng.randint(9, 19):02d}"
        status = rng.choice(sc["status"])
        if patient["age"] < 60 and status in ("03", "62"):
            status = "01"
        if status == "03" and los < 3:     # SNF needs a 3-day qualifying stay (42 CFR 409.30)
            status = "06"
    elif sc.get("ed"):
        admission = {"date": iso(dates[0]), "hour": f"{arrival_hour:02d}", "type": "1", "point_of_origin": "1"}
        discharge_hour, status = None, "01"
    elif tob.startswith("014"):     # non-patient specimen: no admission, priority 9
        admission = {"date": None, "hour": None, "type": "9", "point_of_origin": None}
        discharge_hour, status = None, "01"
    else:                           # scheduled outpatient visit
        admission = {"date": None, "hour": None, "type": "3",
                     "point_of_origin": "2" if sc.get("referring") else rng.choice(["1", "2"])}
        discharge_hour, status = None, "01"

    # ---------------- payers / insureds ----------------
    def payer_row(p):
        name = p["display_name"]
        if p["category"] == "medicare":
            name = "MEDICARE PART A" if inpatient else "MEDICARE"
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
    if sc.get("prior_auth_p") and cat != "medicare" and rng.random() < sc["prior_auth_p"]:
        auth.append(rng.choice(["", "AUTH", "PA"]) + "".join(rng.choice("0123456789") for _ in range(rng.randint(8, 11))))
    employers = []
    if cat == "commercial" and cov["primary_sub"]["employer"] and rng.random() < 0.5:
        employers.append(cov["primary_sub"]["employer"])

    other_dx = [{"code": c, "poa": assign_poa(ctx, c) if inpatient else None} for c in secondary]
    # severe sepsis is present on admission exactly when one of its organ dysfunctions is
    sev = next((x for x in other_dx if x["code"] == "R65.20"), None)
    if sev and inpatient:
        od = [x["poa"] for x in other_dx if x["code"] in ORGAN_DYSFUNCTION]
        sev["poa"] = "Y" if "Y" in od else od[0]
    drg = drg_for(sc, secondary) if inpatient else None
    admitting = ADMITTING_DX.get(principal, principal) if inpatient else None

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
        "condition_codes": condition_codes,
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
        "principal_diagnosis": {"code": principal, "poa": assign_poa(ctx, principal, principal=True) if inpatient else None},
        "other_diagnoses": other_dx,
        "admitting_diagnosis": admitting,
        "patient_reason_diagnoses": [principal] if (sc.get("ed") and not inpatient) else [],
        "pps_code": drg,
        "external_cause_codes": [{"code": c, "poa": assign_poa(ctx, c) if inpatient else None} for c in eci],
        "principal_procedure": principal_proc,
        "other_procedures": other_procs,
        "attending_provider": {"npi": attending["npi"], "last": attending["name"]["last"], "first": attending["name"]["first"]},
        "operating_provider": None if operating is None else {"npi": operating["npi"], "last": operating["name"]["last"], "first": operating["name"]["first"]},
        "other_providers": other_prov,
        "remarks": remarks,
        "code_code": {"qualifier": "B3", "code": hospital["taxonomy"]},
    }
    meta = {"scenario": key, "setting": sc["kind"], "payer_category": cat,
            "payer_subtype": payer.get("subtype"), "payer_plan": payer["plan_name"],
            "secondary_payer": cov["secondary"]["display_name"] if cov["secondary"] else None,
            "secondary_payer_category": cov["secondary"]["category"] if cov["secondary"] else None,
            "patient_age": patient["age"],
            "length_of_stay": los if inpatient else None,
            "drg_note": "MS-DRG v43 family; severity from a simplified CC/MCC rule, not a certified grouper" if inpatient else None}
    return fields, meta


def code_descriptions(fields):
    """Descriptions of every code printed on the claim (invalid codes are marked as such)."""
    icd, pcs, cpt, rev = set(), set(), set(), set()
    if fields["form_type"] == "CMS-1500":
        icd.update(fields["diagnosis_codes"])
        cpt.update(l["procedure_code"] for l in fields["service_lines"])
    else:
        icd.add(fields["principal_diagnosis"]["code"])
        icd.update(d["code"] for d in fields["other_diagnoses"] + fields["external_cause_codes"])
        icd.update(fields["patient_reason_diagnoses"])
        if fields["admitting_diagnosis"]:
            icd.add(fields["admitting_diagnosis"])
        procs = [fields["principal_procedure"]] + fields["other_procedures"]
        pcs.update(p["code"] for p in procs if p)
        cpt.update(l["hcpcs"] for l in fields["service_lines"] if l["hcpcs"])
        rev.update(l["revenue_code"] for l in fields["service_lines"])

    def icd_desc(c):
        if c in C.ICD10_CM:
            return C.ICD10_CM[c][0]
        return "INVALID CODE - " + C.INVALID_ICD10_EXAMPLES.get(c, "not a valid billable ICD-10-CM code")

    out = {"icd10cm": {c: icd_desc(c) for c in sorted(icd)},
           "cpt_hcpcs": {c: C.CPT_HCPCS[c][0] for c in sorted(cpt)}}
    if fields["form_type"] == "UB-04":
        out["icd10pcs"] = {c: C.ICD10_PCS[c] for c in sorted(pcs)}
        out["revenue"] = {c: C.REVENUE_CODES[c][0] for c in sorted(rev)}
    return out


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------
def build_claim(index, form, difficulty, payer_cat, cfg, scenario_key=None, scenario_filter=None,
                accept=None, max_attempts=60):
    """Build one claim. Deterministic for a given (seed, index, arguments).

    scenario_key    - force a scenario (used to make sure every template appears)
    scenario_filter - restrict the scenario choice (e.g. to scenarios that can carry a
                      given planted issue)
    accept          - predicate(fields, meta); attempts that fail it are rejected
    """
    seed = cfg["dataset"]["seed"]
    first_ok = None
    for attempt in range(max_attempts):
        rng = random.Random(f"{seed}:{index}:{attempt}")
        ctx = Ctx(rng, cfg, index, form, difficulty, payer_cat)
        try:
            sc = SCENARIOS[scenario_key] if scenario_key else choose_scenario(rng, form, payer_cat, difficulty,
                                                                             scenario_filter)
            fields, meta = build_cms1500(ctx, sc) if form == "CMS-1500" else build_ub04(ctx, sc)
        except RuntimeError:
            continue
        if accept and not accept(fields, meta):
            continue
        meta["difficulty"] = difficulty
        meta["code_descriptions"] = code_descriptions(fields)
        meta["rng_key"] = f"{seed}:{index}:{attempt}"
        result = (fields, meta, rng)
        # Hard documents: prefer a claim that spills onto more than one page
        # (up to 8 successful tries); otherwise keep the first successful build.
        if difficulty != "hard" or fields["page_count"] > 1:
            return result
        if first_ok is None:
            first_ok = (result, attempt)
        if attempt - first_ok[1] >= 7:
            break
    if first_ok is not None:
        return first_ok[0]
    raise RuntimeError(f"could not build claim {index}")
