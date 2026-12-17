"""Build the whole dataset: assign attributes, build claims, render PDFs, write answer keys.

Two kinds of documents are built:
  * digital claims (claim_0001 ...): PDFs with a text layer, as printed by a
    practice-management system ([dataset] in config.toml);
  * scanned and faxed claims, numbered after them: image-only PDFs made by
    passing the rendered claim through a scanner or fax model ([scanned]).
The two are planned from separate random streams, so the scanned claims can be
added or changed without altering any digital claim or its split.

Every claim also gets its electronic version, an X12 837 file with its own
answer key (data/x12/, generator/render/x12_837.py). The 837 writer draws no
random numbers, so it changes nothing else.
"""

import datetime as dt
import json
import random
import tempfile
import tomllib
from pathlib import Path

from .builder import build_claim, code_descriptions, compatible_scenarios, is_multi_line_capable
from .issues import ISSUE_TYPES, candidates, compatible, plant_issues, scenario_can_carry
from .reference.scenarios import PROFESSIONAL, INSTITUTIONAL
from .render.cms1500 import render_cms1500
from .render.scan import SEVERITIES, SOURCES, degrade_pdf
from .render.ub04 import render_ub04
from .render.x12_837 import answer_key as x12_answer_key, write_837
from .split import _largest_remainder, scanned_counts, split_records, split_summary, write_split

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
    sc = cfg.get("scanned")
    if sc:
        for k in ("n_cms1500_dev", "n_cms1500_eval", "n_ub04_dev", "n_ub04_eval"):
            if not isinstance(sc[k], int) or sc[k] < 0:
                errors.append(f"scanned.{k} must be a non-negative integer")
        if not 0 <= sc["fax"] <= 1:
            errors.append("scanned.fax must be between 0 and 1")
        if any(sc[k] < 0 for k in SEVERITIES) or not sum(sc[k] for k in SEVERITIES):
            errors.append("scanned severity weights must be non-negative and not all zero")
    if errors:
        raise ValueError("Invalid config:\n  - " + "\n  - ".join(errors))


def _assign_issue_types(rng, form, docs, cover_all=True):
    """Give every issue document 1-2 issue types, spread evenly over the types.

    With cover_all, documents get a second issue where needed so that each type
    appears at least once.
    """
    types = list(ISSUE_TYPES[form])
    issue_docs = [d for d in docs if d["n_issues"]]
    # make sure there are at least as many issue slots as issue types
    upgradable = sorted([d for d in issue_docs if d["n_issues"] == 1],
                        key=lambda d: {"hard": 0, "moderate": 1, "easy": 2}[d["difficulty"]])
    while cover_all and sum(d["n_issues"] for d in issue_docs) < len(types) and upgradable:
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


def _plan_form(rng, form, n, cfg, cover_all=True):
    """Plan n documents of one form type: difficulty, payer category, planted issues, scenario.

    Quotas are exact (largest-remainder rounding), so e.g. 10% of the documents
    carry planted issues. With cover_all, every scenario template and every
    planted-issue type appears at least once (given enough documents).
    """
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
        _assign_issue_types(rng, form, docs, cover_all)
    if cover_all and n >= len(PROFESSIONAL if form == "CMS-1500" else INSTITUTIONAL) * 2:
        _assign_scenarios(rng, form, docs)
    return docs


def _interleave(rng, per_form, first_index):
    """Mix the form types in a random order and number the documents from first_index."""
    order = [f for f in FORMS for _ in range(len(per_form[f]))]
    rng.shuffle(order)
    iters = {f: iter(per_form[f]) for f in FORMS}
    return [dict(next(iters[f]), index=i) for i, f in enumerate(order, start=first_index)]


def plan_documents(cfg):
    """Plan the digital documents (claim_0001 ...): every scenario and planted-issue type appears."""
    ds = cfg["dataset"]
    rng = random.Random(f"plan:{ds['seed']}")
    counts = {"CMS-1500": ds["n_cms1500"], "UB-04": ds["n_ub04"]}
    per_form = {form: _plan_form(rng, form, counts[form], cfg) for form in FORMS}
    return _interleave(rng, per_form, first_index=1)


def plan_scanned_documents(cfg):
    """Plan the scanned and faxed documents, numbered after the digital ones.

    They are drawn from their own random stream, so the digital plan is the same
    whatever [scanned] says. Within each form type, the mix of capture type
    (scan / fax) and severity (mild / moderate / heavy) has exact quotas.
    """
    sc, ds = cfg.get("scanned"), cfg["dataset"]
    if not sc:
        return []
    rng = random.Random(f"plan-scanned:{sc['seed']}")
    cells = {(src, sev): (sc["fax"] if src == "fax" else 1 - sc["fax"]) * sc[sev]
             for src in SOURCES for sev in SEVERITIES}
    per_form = {}
    for form in FORMS:
        n = sum(scanned_counts(cfg)[form])
        docs = _plan_form(rng, form, n, cfg, cover_all=False)
        quotas = _largest_remainder(cells, n, rng)
        captures = [cell for cell in cells for _ in range(quotas[cell])]
        rng.shuffle(captures)
        for doc, (src, sev) in zip(docs, captures):
            doc.update(source=src, degradation=sev)
        per_form[form] = docs
    return _interleave(rng, per_form, first_index=ds["n_cms1500"] + ds["n_ub04"] + 1)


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


def _sent_on(fields):
    """The date a claim leaves the office: its signature / creation date, else its last service date."""
    if fields["form_type"] == "CMS-1500":
        signed = (fields.get("physician_signature") or {}).get("date")
        return dt.date.fromisoformat(signed or max(l["date_to"] or l["date_from"] for l in fields["service_lines"]))
    return dt.date.fromisoformat(fields.get("creation_date") or fields["statement_period"]["through"])


def render_captured(fields, meta, source, severity, render, pdf_path):
    """Render the claim, pass it through a scanner or fax model, and write the image-only PDF.

    Returns the capture details recorded in the answer key's metadata.
    """
    with tempfile.TemporaryDirectory() as tmp:
        clean = Path(tmp) / "clean.pdf"
        render(fields, clean)
        clean_pdf = clean.read_bytes()
    rng = random.Random(f"capture:{meta['rng_key']}")
    sent = _sent_on(fields) + dt.timedelta(days=rng.randint(0, 2))
    stamp = f"{sent:%m/%d/%Y} {rng.randint(7, 17):02d}:{rng.randint(0, 59):02d}"
    provider = fields["billing_provider"]
    pdf, capture = degrade_pdf(clean_pdf, source, severity, meta["rng_key"], sent=stamp,
                               sender=provider["name"], phone=provider.get("phone") or "")
    pdf_path.write_bytes(pdf)
    return capture


def build_dataset(cfg, verbose=True):
    out = Path(cfg["dataset"]["output_dir"])
    pdf_dir, gt_dir, x12_dir = out / "pdfs", out / "ground_truth", out / "x12"
    for folder in (pdf_dir, gt_dir, x12_dir):
        folder.mkdir(parents=True, exist_ok=True)
    # remove stale outputs from a previous (possibly larger) build
    for old in (list(pdf_dir.glob("claim_*.pdf")) + list(gt_dir.glob("claim_*.json"))
                + list(x12_dir.glob("claim_*.837")) + list(x12_dir.glob("claim_*.json"))):
        old.unlink()

    records = []
    for doc in plan_documents(cfg) + plan_scanned_documents(cfg):
        fields, meta = build_document(doc, cfg)
        issues = meta["planted_issues"]
        cid = fields["claim_id"]
        pdf_path, gt_path = pdf_dir / f"{cid}.pdf", gt_dir / f"{cid}.json"
        render = render_cms1500 if doc["form_type"] == "CMS-1500" else render_ub04
        source, degradation = doc.get("source", "digital"), doc.get("degradation", "none")
        if source == "digital":
            render(fields, pdf_path)
        else:
            meta["capture"] = render_captured(fields, meta, source, degradation, render, pdf_path)
        gt_path.write_text(json.dumps({"fields": fields, "metadata": meta}, indent=2) + "\n",
                           encoding="utf-8", newline="\n")  # LF on every OS -> identical bytes
        # the electronic version (837P / 837I) and its answer key
        (x12_dir / f"{cid}.837").write_bytes(write_837(fields, meta).encode("ascii"))
        (x12_dir / f"{cid}.json").write_text(json.dumps(x12_answer_key(fields, meta), indent=2) + "\n",
                                             encoding="utf-8", newline="\n")
        is_cms = doc["form_type"] == "CMS-1500"
        n_dx = len(fields["diagnosis_codes"]) if is_cms else 1 + len(fields["other_diagnoses"])
        records.append({
            "claim_id": cid, "form_type": doc["form_type"], "source": source, "degradation": degradation,
            "setting": meta["setting"],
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
    split_records(records, cfg)
    write_split(out, records)
    if verbose:
        print(f"Built {len(records)} documents into {out}/")
        print(split_summary(records, cfg["split"]["stratify_on"] + ["source", "degradation"]))
    return records
