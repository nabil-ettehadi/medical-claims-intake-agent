"""Build the whole dataset: assign attributes, build claims, render PDFs, write answer keys."""

import json
import random
import tomllib
from pathlib import Path

from .builder import build_claim
from .issues import ISSUE_TYPES, plant_issues
from .render.cms1500 import render_cms1500
from .render.ub04 import render_ub04
from .split import _largest_remainder, assign_split, write_split, split_summary

GENERATOR_VERSION = "1.0.0"
SCHEMA_VERSION = "1.0"
FORMS = ("CMS-1500", "UB-04")


def load_config(path="config.toml"):
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def plan_documents(cfg):
    """Decide form type, difficulty, payer category and planted issues for every document.

    Quotas are exact per form type (largest-remainder rounding), so e.g. 10% of
    the CMS-1500s and 10% of the UB-04s carry planted issues.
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
        types = list(ISSUE_TYPES[form])
        rng.shuffle(types)
        docs = []
        k = 0
        for i, (d, p) in enumerate(zip(diffs, payers)):
            doc = {"form_type": form, "difficulty": d, "payer_category": p, "n_issues": 0,
                   "preferred_issue": None}
            if i in issue_slots:
                doc["n_issues"] = 2 if (d == "hard" and rng.random() < 0.4) else 1
                doc["preferred_issue"] = types[k % len(types)]
                k += 1
            docs.append(doc)
        per_form[form] = docs
    order = [f for f in FORMS for _ in range(counts[f])]
    rng.shuffle(order)
    iters = {f: iter(per_form[f]) for f in FORMS}
    return [dict(next(iters[f]), index=i) for i, f in enumerate(order, start=1)]


def build_dataset(cfg, config_path="config.toml", verbose=True):
    out = Path(cfg["dataset"]["output_dir"])
    pdf_dir, gt_dir = out / "pdfs", out / "ground_truth"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    # remove stale outputs from a previous (possibly larger) build
    for old in list(pdf_dir.glob("claim_*.pdf")) + list(gt_dir.glob("claim_*.json")):
        old.unlink()

    records = []
    for doc in plan_documents(cfg):
        fields, meta, rng = build_claim(doc["index"], doc["form_type"], doc["difficulty"],
                                        doc["payer_category"], cfg)
        issues = (plant_issues(rng, fields, meta, doc["n_issues"], doc["preferred_issue"])
                  if doc["n_issues"] else [])
        meta.update({"planted_issues": issues, "has_planted_issues": bool(issues),
                     "generator_version": GENERATOR_VERSION, "schema_version": SCHEMA_VERSION,
                     "synthetic": True})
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
