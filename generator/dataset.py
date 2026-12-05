"""Build the whole dataset: assign attributes, build claims, render PDFs, write answer keys."""

import datetime as dt
import json
import random
import tomllib
from pathlib import Path

from .builder import build_claim, code_descriptions, compatible_scenarios, is_multi_line_capable
from .issues import ISSUE_TYPES, candidates, compatible, plant_issues, scenario_can_carry
from .reference.scenarios import PROFESSIONAL, INSTITUTIONAL
from .render.cms1500 import render_cms1500
from .render.ub04 import render_ub04
from .split import _largest_remainder, assign_split, write_split, split_summary

GENERATOR_VERSION = "1.1.0"
SCHEMA_VERSION = "1.1"
FORMS = ("CMS-1500", "UB-04")
PAYER_CATEGORIES = ("medicare", "medicare_advantage", "medicaid", "commercial", "tricare")


def load_config(path="config.toml"):
    with open(path, "rb") as fh:
        cfg = tomllib.load(fh)
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    """Fail early, with a clear message, on an inconsistent config.toml."""
    ds, diff, sp = cfg["dataset"], cfg["difficulty"], cfg["split"]
    errors = []
    for k in ("n_cms1500", "n_ub04"):
        if not isinstance(ds[k], int) or ds[k] < 0:
            errors.append(f"dataset.{k} must be a non-negative integer")
    start, end = (dt.date.fromisoformat(ds[k]) for k in ("service_date_start", "service_date_end"))
    latest = dt.date.fromisoformat(ds["latest_claim_date"])
    if (end - start).days < 70:
        errors.append("the service date window must span at least 70 days")
    if latest < end:
        errors.append("latest_claim_date must not be before service_date_end")
    if any(diff[k] < 0 for k in ("easy", "moderate", "hard")) or not sum(diff[k] for k in ("easy", "moderate", "hard")):
        errors.append("difficulty weights must be non-negative and not all zero")
    if not 0 <= diff["planted_issue_rate"] <= 1:
        errors.append("difficulty.planted_issue_rate must be between 0 and 1")
    unknown = set(cfg["payer_mix"]) - set(PAYER_CATEGORIES)
    if unknown:
        errors.append(f"unknown payer categories in payer_mix: {sorted(unknown)}")
    if any(v < 0 for v in cfg["payer_mix"].values()) or not sum(cfg["payer_mix"].values()):
        errors.append("payer_mix weights must be non-negative and not all zero")
    if not 0 <= sp["n_dev"] <= ds["n_cms1500"] + ds["n_ub04"]:
        errors.append("split.n_dev must be between 0 and the number of documents")
    if errors:
        raise ValueError("Invalid config:\n  - " + "\n  - ".join(errors))


def _assign_issue_types(rng, form, docs):
    """Give every issue document 1-2 issue types so that each type appears at least once."""
    types = list(ISSUE_TYPES[form])
    issue_docs = [d for d in docs if d["n_issues"]]
    # make sure there are at least as many issue slots as issue types
    upgradable = sorted([d for d in issue_docs if d["n_issues"] == 1],
                        key=lambda d: {"hard": 0, "moderate": 1, "easy": 2}[d["difficulty"]])
    while sum(d["n_issues"] for d in issue_docs) < len(types) and upgradable:
        upgradable.pop(0)["n_issues"] = 2

    def feasible(doc, kinds):
        if not compatible(form, kinds):
            return False
        pool = compatible_scenarios(form, doc["payer_category"])
        return any(all(scenario_can_carry(sc, k) for k in kinds) for sc in pool)

    queue = []
    for doc in issue_docs:
        doc["issue_types"] = []
        for _ in range(doc["n_issues"]):
            if not queue:
                queue = list(types)
                rng.shuffle(queue)
            pick = next((k for k in queue if k not in doc["issue_types"]
                         and feasible(doc, doc["issue_types"] + [k])), None)
            if pick is None:     # nothing left in this round fits: any feasible type
                options = [k for k in types if k not in doc["issue_types"] and feasible(doc, doc["issue_types"] + [k])]
                pick = rng.choice(options)
            else:
                queue.remove(pick)
            doc["issue_types"].append(pick)


def _assign_scenarios(rng, form, docs):
    """Force every scenario template onto at least one issue-free document."""
    pool = list(PROFESSIONAL if form == "CMS-1500" else INSTITUTIONAL)
    rng.shuffle(pool)
    free = [d for d in docs if not d["n_issues"]]
    rng.shuffle(free)
    for sc in pool:
        fits = [d for d in free if d["scenario"] is None and sc in compatible_scenarios(form, d["payer_category"])]
        if not fits:
            raise ValueError(f"no document can carry scenario {sc['key']} - adjust payer_mix or document counts")
        # multi-line templates go to hard/moderate documents, short ones to easy/moderate
        rank = ({"hard": 0, "moderate": 1, "easy": 2} if is_multi_line_capable(sc)
                else {"easy": 0, "moderate": 1, "hard": 2})
        fits.sort(key=lambda d: rank[d["difficulty"]])
        fits[0]["scenario"] = sc["key"]


def plan_documents(cfg):
    """Decide form type, difficulty, payer category, scenario and planted issues for every document.

    Quotas are exact per form type (largest-remainder rounding), so e.g. 10% of
    the CMS-1500s and 10% of the UB-04s carry planted issues. Every scenario
    template and every planted-issue type appears at least once.
    """
    ds = cfg["dataset"]
    rng = random.Random(f"plan:{ds['seed']}")
    counts = {"CMS-1500": ds["n_cms1500"], "UB-04": ds["n_ub04"]}
    per_form = {}
    for form in FORMS:
        n = counts[form]
        diff_w = {k: cfg["difficulty"][k] for k in ("easy", "moderate", "hard")}
        diff_q = _largest_remainder(diff_w, n, rng)
        payer_q = _largest_remainder(dict(cfg["payer_mix"]), n, rng)
        diffs = [k for k, q in diff_q.items() for _ in range(q)]
        payers = [k for k, q in payer_q.items() for _ in range(q)]
        rng.shuffle(diffs)
        rng.shuffle(payers)
        n_issue_docs = round(cfg["difficulty"]["planted_issue_rate"] * n)
        issue_slots = set(rng.sample(range(n), n_issue_docs))
        docs = []
        for i, (d, p) in enumerate(zip(diffs, payers)):
            n_issues = 0
            if i in issue_slots:
                n_issues = 2 if (d == "hard" and rng.random() < 0.4) else 1
            docs.append({"form_type": form, "difficulty": d, "payer_category": p, "n_issues": n_issues,
                         "issue_types": [], "scenario": None})
        if n_issue_docs:
            _assign_issue_types(rng, form, docs)
        if n >= len(PROFESSIONAL if form == "CMS-1500" else INSTITUTIONAL) * 2:
            _assign_scenarios(rng, form, docs)
        per_form[form] = docs
    order = [f for f in FORMS for _ in range(counts[f])]
    rng.shuffle(order)
    iters = {f: iter(per_form[f]) for f in FORMS}
    return [dict(next(iters[f]), index=i) for i, f in enumerate(order, start=1)]


def build_document(doc, cfg):
    """Build one claim (answer key + metadata) for a planned document, with its planted issues."""
    kinds = doc["issue_types"]
    accept, scenario_filter = None, None
    if kinds:
        def scenario_filter(sc):
            return all(scenario_can_carry(sc, k) for k in kinds)

        def accept(fields, meta):
            return set(kinds) <= set(candidates(fields, meta))
    fields, meta, rng = build_claim(doc["index"], doc["form_type"], doc["difficulty"], doc["payer_category"],
                                    cfg, scenario_key=doc["scenario"], scenario_filter=scenario_filter,
                                    accept=accept)
    issues = plant_issues(rng, fields, meta, kinds) if kinds else []
    meta["code_descriptions"] = code_descriptions(fields)    # what is printed, after planting
    meta.update({"planted_issues": issues, "has_planted_issues": bool(issues),
                 "generator_version": GENERATOR_VERSION, "schema_version": SCHEMA_VERSION,
                 "synthetic": True})
    return fields, meta


def build_dataset(cfg, verbose=True):
    out = Path(cfg["dataset"]["output_dir"])
    pdf_dir, gt_dir = out / "pdfs", out / "ground_truth"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    # remove stale outputs from a previous (possibly larger) build
    for old in list(pdf_dir.glob("claim_*.pdf")) + list(gt_dir.glob("claim_*.json")):
        old.unlink()

    records = []
    for doc in plan_documents(cfg):
        fields, meta = build_document(doc, cfg)
        issues = meta["planted_issues"]
        cid = fields["claim_id"]
        pdf_path, gt_path = pdf_dir / f"{cid}.pdf", gt_dir / f"{cid}.json"
        (render_cms1500 if doc["form_type"] == "CMS-1500" else render_ub04)(fields, pdf_path)
        gt_path.write_text(json.dumps({"fields": fields, "metadata": meta}, indent=2) + "\n",
                           encoding="utf-8", newline="\n")  # LF on every OS -> identical bytes
        is_cms = doc["form_type"] == "CMS-1500"
        n_dx = len(fields["diagnosis_codes"]) if is_cms else 1 + len(fields["other_diagnoses"])
        records.append({
            "claim_id": cid, "form_type": doc["form_type"], "setting": meta["setting"],
            "scenario": meta["scenario"], "payer_category": meta["payer_category"],
            "payer_name": fields["payer"]["name"] if is_cms else fields["payers"][0]["name"],
            "difficulty": doc["difficulty"], "has_planted_issues": bool(issues),
            "n_planted_issues": len(issues), "planted_issue_types": ";".join(i["type"] for i in issues),
            "page_count": fields["page_count"], "n_service_lines": len(fields["service_lines"]),
            "n_diagnoses": n_dx, "has_secondary_insurance": meta["secondary_payer"] is not None,
            "total_charges": fields["total_charge"] if is_cms else fields["total_charges"],
            "pdf_path": pdf_path.as_posix(), "ground_truth_path": gt_path.as_posix(),
        })
        if verbose and doc["index"] % 25 == 0:
            print(f"  built {doc['index']} documents ...")
    sp = cfg["split"]
    assign_split(records, sp["n_dev"], sp["seed"], sp["stratify_on"])
    write_split(out, records)
    if verbose:
        print(f"Built {len(records)} documents into {out}/")
        print(split_summary(records, sp["stratify_on"]))
    return records
