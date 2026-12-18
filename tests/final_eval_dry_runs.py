"""Dry runs of the final evaluation (intake/final_eval.py) with fake clients: no API call, no cost.

    python -m tests.final_eval_dry_runs perfect FOLDER   # D2: a perfect reader, every dev claim
    python -m tests.final_eval_dry_runs faulty FOLDER    # D3: planted misreadings, some no safeguard can see
    python -m tests.final_eval_dry_runs replay FOLDER    # D4: the replies saved on the dev runs, every dev claim
    python -m tests.final_eval_dry_runs blank FOLDER     # D5: every eval claim, every answer blank

Each runs final_eval.run, the same code the paid run uses, into FOLDER (which must not exist), and prints
what it shows. D2 to D4 use dev claims only. D5 takes the eval claims through the runner only to show
that nothing crashes and every request is within the limits: its fake reads no answer key, and it
prints no decision and no result.
"""

import json
import sys
from collections import Counter
from pathlib import Path

from intake import final_eval, step6_run_reread, step7_run_review, step7_run_review_ub04
from intake.checks import run_checks
from intake.checks_ub04 import run_ub04_checks
from intake.config import dev_claim_ids, manifest
from intake.crops import fits
from intake.forms import CMS1500, UB04
from intake.reread import SYSTEM_PROMPT as REREAD_PROMPT
from intake.reread_ub04 import SYSTEM_PROMPT as REREAD_UB04_PROMPT
from intake.review import ACCEPT, AUDIT, REVIEW
from intake.schema import load_answer_key
from intake.schema_ub04 import load_ub04_answer_key
from intake.step5_run_checks_ub04 import chosen_run_name
from tests.fake_readers import BlankFake, ReaderFake, ReplayFake, printed

ROWS = manifest()


def run(claim_ids: list[str], folder: Path, connect) -> None:
    if folder.exists():
        raise SystemExit(f"{folder} exists: give a new folder")
    final_eval.run(claim_ids, folder, connect, require_committed=False)


def summary(folder: Path, claim_ids: list[str], title: str) -> tuple[list[str], bool]:
    lines, met = final_eval.report_lines(folder, claim_ids, title, x12=None)
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    start = lines.index("## Results")
    end = lines.index("## Claims sent to a person")
    print("\n".join(lines[start:end]))
    return lines, met


def graded(folder: Path) -> dict[str, dict]:
    replies = {r["request"]: r for r in final_eval.ReplyStore(folder / "replies").replies()}
    return {c: final_eval.grade(r, replies, ROWS) for c, r in final_eval.load_records(folder).items()}


def printed_error(claim_id: str) -> bool:
    form = ROWS[claim_id]["form_type"]
    key = load_answer_key(claim_id) if form == CMS1500 else load_ub04_answer_key(claim_id)
    return bool((run_checks if form == CMS1500 else run_ub04_checks)(key))


# =============================================================================
# D2: a perfect reader
# =============================================================================


def perfect(folder: Path) -> None:
    """Every dev claim read exactly as printed. Predicted before running, from the answer keys: no wrong
    value; a claim goes to a person if and only if a check sees an error printed on it."""
    claim_ids = dev_claim_ids()
    predicted = {c: REVIEW if printed_error(c) else ACCEPT for c in claim_ids}
    run(claim_ids, folder, ReaderFake)
    grades = graded(folder)
    summary(folder, claim_ids, "Dry run D2: a perfect reader on the dev claims")
    differ = [c for c in claim_ids if grades[c]["decision"] != predicted[c] or grades[c]["wrong"]]
    print(f"\nPredicted: {Counter(predicted.values())}. Claims that differ from the prediction: {differ or 'none'}.")
    print(f"Random audit picked: {[c for c, g in grades.items() if g['audited']]}")


# =============================================================================
# D3: a faulty reader
# =============================================================================


def change_last(text: str) -> str:
    last = text[-1]
    return text[:-1] + (str((int(last) + 1) % 10) if last.isdigit() else ("B" if last == "A" else "A"))


def first_clean(form: str, capture: str, skip: int = 0) -> str:
    return [c for c in dev_claim_ids() if final_eval.group_of(c, ROWS) == (form, capture) and not printed_error(c)][skip]


def faulty(folder: Path) -> None:
    """Misreadings planted in the readings, with the fate each must get. Two of them no safeguard can
    see: both readings of a scan make the same mistake, and no check fails. The report must count
    exactly those two as silent errors."""
    def misread(claim_id, change):
        raw = printed(claim_id)
        change(raw)
        return raw

    def insured_id(raw):
        raw["insured"]["id"] = change_last(raw["insured"]["id"])

    def diagnosis(raw):  # a letter read as a digit: the format check fails
        raw["diagnosis_codes"][0] = "1" + raw["diagnosis_codes"][0][1:]

    def control_number(raw):
        raw["header"]["patient_control_number"] = change_last(raw["header"]["patient_control_number"])

    cms_d, cms_d2, cms_s = first_clean(CMS1500, "digital"), first_clean(CMS1500, "digital", 1), first_clean(CMS1500, "scan")
    ub_d, ub_s, ub_s2 = first_clean(UB04, "digital"), first_clean(UB04, "scan"), first_clean(UB04, "scan", 1)
    cases = {  # claim -> (what the fake reads, the misread value, the fate it must get)
        cms_d: (dict(first=misread(cms_d, insured_id)), "insured.id", "caught"),        # the text layer differs
        cms_d2: (dict(first=misread(cms_d2, diagnosis), again=misread(cms_d2, diagnosis)),
                 "diagnosis_codes", "caught"),                                         # a check, re-read the same
        cms_s: (dict(first=misread(cms_s, insured_id), again=misread(cms_s, insured_id),
                     second=misread(cms_s, insured_id)), "insured.id", "silent"),        # both readings agree
        ub_d: (dict(first=misread(ub_d, control_number)), "patient_control_number", "caught"),
        ub_s: (dict(first=misread(ub_s, control_number), again=misread(ub_s, control_number),
                    second=misread(ub_s, control_number)), "patient_control_number", "silent"),
        ub_s2: (dict(first=misread(ub_s2, control_number)), "patient_control_number", "caught"),  # second reading right
    }
    run(list(cases), folder, lambda c: ReaderFake(c, **cases[c][0]))
    grades = graded(folder)
    lines, met = summary(folder, list(cases), "Dry run D3: planted misreadings")
    print()
    for claim_id, (_, path, wanted) in cases.items():
        g = grades[claim_id]
        print(f"{claim_id} {g['form']:<8} {g['capture']:<7} {path:<24} wanted {wanted:<7} got {g['fates']}  "
              f"{'OK' if g['fates'] == {path: wanted} else 'WRONG'}")
    print("\n" + "\n".join(line for line in lines if line.startswith("- Silent errors")) + f"\nCriteria met: {met}")


# =============================================================================
# D4: the replies saved on the dev runs
# =============================================================================


def expected_rows() -> dict[str, dict]:
    """The Step 7 rows of the chosen setups, as the step runners grade them (saved Step 4, 6 and 7 replies,
    decided by today's code). The CMS-1500 runs predate one sentence of the extraction schema's
    description, so their fingerprint check is skipped here; the UB-04 runs pass theirs."""
    step7_run_review.check_saved = step7_run_review.check_saved_rereads = lambda: None
    step7_run_review.check_run = lambda run_dir: (None, {p.stem: json.loads(p.read_text(encoding="utf-8"))
                                                          for p in (run_dir / "claims").glob("*.json")})
    rows = {r["claim_id"]: r for r in step7_run_review.grade_all() if r["run"] == step6_run_reread.CHOSEN_RUN}
    rows |= {r["claim_id"]: r for r in step7_run_review_ub04.grade_all() if r["run"] == chosen_run_name()}
    return rows


def replay(folder: Path) -> None:
    """Every dev claim with the replies the LLM model gave on the dev runs. The decisions, the items, the
    final claims and the costs must be the ones the Step 7 reports were built from."""
    claim_ids = dev_claim_ids()
    expected = expected_rows()
    run(claim_ids, folder, ReplayFake)
    grades = graded(folder)
    summary(folder, claim_ids, "Dry run D4: the replies saved on the dev runs")
    differ = []
    for claim_id in claim_ids:
        g, row = grades[claim_id], expected[claim_id]
        items = [(i["kind"], i["reason"], i["paths"]) for i in g["output"]["review_items"] if i["kind"] != AUDIT]
        wanted = [(i.kind, i.reason, i.paths) for i in row["review"].items]
        checks = {"decision": g["decision"] == row["review"].decision, "items": items == wanted,
                  "claim": g["output"]["claim"] == row["claim"].model_dump(mode="json"),
                  "cost": round(g["cost"], 6) == round(row["cost"], 6)}
        if not all(checks.values()):
            differ.append(f"{claim_id}: {[k for k, ok in checks.items() if not ok]} (cost {g['cost']:.6f} vs "
                          f"{row['cost']:.6f})")
    print(f"\nClaims compared with the Step 7 rows: {len(claim_ids)}. Differences: {len(differ)}")
    print("\n".join(differ))


# =============================================================================
# D5: every eval claim, every answer blank
# =============================================================================


def blank(folder: Path) -> None:
    """Every eval claim through the runner with blank answers: the largest requests the agent can make.
    Prints only whether anything crashed, and the sizes of the requests."""
    fakes = []

    def connect(claim_id):
        fakes.append(BlankFake(claim_id))
        return fakes[-1]

    claim_ids = final_eval.run_order(final_eval.eval_claim_ids())
    run(claim_ids, folder, connect)
    saved = final_eval.load_records(folder)
    sizes = [s for fake in fakes for s in fake.sizes]
    kind = {REREAD_PROMPT[:60]: "re-read or second reading", REREAD_UB04_PROMPT[:60]: "re-read or second reading"}
    by_kind = Counter(kind.get(s["system"], "first reading") for s in sizes)
    crops = [side for s in sizes if s["system"] in kind for side in s["image sizes"]]
    pages = [side for s in sizes if s["system"] not in kind for side in s["image sizes"]]
    print(f"\nClaims saved: {len(saved)} of {len(claim_ids)}. Requests: {len(sizes)} {dict(by_kind)}.")
    print(f"Most pictures in one request: {max(s['images'] for s in sizes)}; largest request: "
          f"{max(s['bytes'] for s in sizes) / 1e6:.1f} MB (the API takes up to 32 MB).")
    print(f"Close-ups: {len(crops)}, every one within the image limits (crops.fits): {all(fits(*c) for c in crops)}; "
          f"largest {max(crops, key=lambda c: c[0] * c[1])}.")
    print(f"Page pictures (first readings, image view): {len(pages)}, sizes {sorted(Counter(pages).items())}.")
    print(f"PDF documents sent (first readings, pdf view): {sum(s['documents'] for s in sizes)}.")


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in ("perfect", "faulty", "replay", "blank"):
        raise SystemExit(__doc__)
    {"perfect": perfect, "faulty": faulty, "replay": replay, "blank": blank}[sys.argv[1]](Path(sys.argv[2]))


if __name__ == "__main__":
    main()
