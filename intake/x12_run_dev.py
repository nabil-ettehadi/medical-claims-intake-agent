"""The 837 route on the dev set: every dev claim's 837 file through the front door. Free: no LLM model.

    python -m intake.x12_run_dev      # results/x12_dev_837.md; review sheets in outputs/x12_dev/

Every claim of the dataset also comes as an 837 file (data/x12/claim_NNNN.837), with an answer key
(claim_NNNN.json): the values a correct reading of the file gives, and the planted issues the file
still carries. What is measured, for each dev file taken through front_door.process_file:

  - values           every value the reader gives, against the answer key
  - planted issues   each one in a box the agent reads goes to a person: a check fails on it, or
                     the file breaks an X12 rule there (a missing member ID is both). Each is also
                     marked by whether a check can see it at all (a check fails on the answer key there,
                     or it breaks an X12 rule): the PDF claims count only those.
  - false alarms     review items on a value no planted issue concerns
  - silent errors    a wrong value on a claim that is accepted

Success criteria, fixed before running: every value right, every planted issue to a person, no false
alarm, no silent error. Only dev claims are read here: final_eval.py measures the eval claims' 837 files.
"""

import json
import re
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

from intake.checks import run_checks, touches
from intake.checks_ub04 import run_ub04_checks
from intake.config import OUTPUT_DIR, REPO_ROOT, dev_claim_ids
from intake.evaluate import flatten
from intake.front_door import process_file
from intake.pipeline import to_json
from intake.review import ACCEPT, FILE_PROBLEM
from intake.schema import Cms1500Claim
from intake.schema_ub04 import Ub04Claim
from intake.step4_run_eval import RESULTS_DIR

X12_DIR = REPO_ROOT / "data" / "x12"
SHEETS_DIR = OUTPUT_DIR / "x12_dev" / "review_sheets"


def key_claim(claim_id: str) -> tuple[Cms1500Claim | Ub04Claim, list[dict]]:
    """(the answer key's claim, as the agent's model; its planted issues)."""
    key = json.loads((X12_DIR / f"{claim_id}.json").read_text(encoding="utf-8"))
    model = Cms1500Claim if key["fields"]["form_type"] == "CMS-1500" else Ub04Claim
    return model.model_validate(key["fields"]), key["metadata"]["planted_issues"]


def answer_key(claim_id: str) -> tuple[dict, dict, list[dict]]:
    """(the key's values by path, the key's model fields, its planted issues)."""
    claim, planted = key_claim(claim_id)
    return flatten(claim.model_dump(mode="json")), type(claim).model_fields, planted


SELECTOR = re.compile(r"^(\w+)\[code=([^\]]+)\]")


def box_path(path: str, claim: Cms1500Claim | Ub04Claim) -> str:
    """A planted issue's box as the checks and review items name it. The answer key names a value-code
    row by its code (value_codes[code=80].amount); the checks name it by its place in the list
    (value_codes[0].amount)."""
    match = SELECTOR.match(path)
    if match:
        rows = claim.model_dump(mode="json").get(match[1]) or []
        for i, row in enumerate(rows):
            if isinstance(row, dict) and str(row.get("code")) == match[2]:
                return f"{match[1]}[{i}]{path[match.end():]}"
    return path


def measure(claim_ids: list[str], sheets_dir: Path) -> dict:
    """Every claim's 837 file through the front door, against its answer key. Review sheets go to
    `sheets_dir`, emptied first. Shared with the final evaluation (final_eval.py)."""
    shutil.rmtree(sheets_dir, ignore_errors=True)
    n = Counter()
    planted_rows, false_alarms, wrong_values, silent, not_checkable = [], [], [], [], []
    for claim_id in claim_ids:
        results = process_file(X12_DIR / f"{claim_id}.837", folder=sheets_dir)
        assert len(results) == 1 and results[0].claim_id == claim_id, claim_id
        result = results[0]
        out = to_json(result)
        n[f"{out['source']} files"] += 1
        n[f"decision {out['decision']}"] += 1
        claim, planted = key_claim(claim_id)
        expected, fields = flatten(claim.model_dump(mode="json")), type(claim).model_fields
        boxes = [box_path(issue["field_path"], claim) for issue in planted]
        flags = (run_checks if isinstance(claim, Cms1500Claim) else run_ub04_checks)(claim)
        got = flatten(out["claim"]) if out["claim"] else {}
        n["values"] += len(expected)
        wrong = [p for p in expected if got.get(p, "<missing>") != expected[p]]
        wrong += [p for p in got if p not in expected]
        wrong_values += [f"- {claim_id}: `{p}` read {got.get(p)!r}, key {expected.get(p)!r}" for p in wrong]
        if out["decision"] == ACCEPT and wrong:
            silent.append(claim_id)
        for item in result.review.items:
            n[f"item {item.kind}"] += 1
            if not any(touches(box, p) for box in boxes for p in item.paths):
                false_alarms.append(f"- {claim_id}: {item.kind}: {item.reason}")
        for issue, box in zip(planted, boxes):
            if issue["field_path"].split(".")[0].split("[")[0] not in fields:
                result_text = "not checked (a box this agent does not read)"
            else:
                n["planted in scope"] += 1
                seen = bool(issue.get("breaks_x12_rules")) or any(touches(box, p) for f in flags for p in f.paths)
                kinds = sorted({i.kind for i in result.review.items if any(touches(box, p) for p in i.paths)})
                n["planted to a person"] += bool(kinds)
                n["planted a check can see"] += seen
                n["planted a check can see, to a person"] += seen and bool(kinds)
                if not seen:
                    not_checkable.append((claim_id, issue["type"]))
                result_text = (f"to a person: {', '.join(kinds)}" if kinds else
                               "MISSED" if seen else "MISSED (no check looks for this)")
                if issue.get("breaks_x12_rules"):
                    n["X12 rule breaks"] += 1
                    n["X12 rule breaks found as file problems"] += FILE_PROBLEM in kinds
            planted_rows.append(f"| {claim_id} | {issue['type']} | `{issue['field_path']}` | {result_text} |")
    return {"claims": len(claim_ids), "n": n, "planted_rows": planted_rows, "false_alarms": false_alarms,
            "wrong_values": wrong_values, "silent": silent, "not_checkable": not_checkable}


def passed(m: dict) -> bool:
    """The success criteria: every value right, every planted issue to a person, no false alarm, no
    silent error."""
    n = m["n"]
    return (not m["wrong_values"] and n["planted to a person"] == n["planted in scope"]
            and n["X12 rule breaks found as file problems"] == n["X12 rule breaks"]
            and not m["false_alarms"] and not m["silent"])


def passed_checkable(m: dict) -> bool:
    """The same, counting only the planted issues a check can see, as the PDF claims are counted."""
    n = m["n"]
    return (not m["wrong_values"] and n["planted a check can see, to a person"] == n["planted a check can see"]
            and n["X12 rule breaks found as file problems"] == n["X12 rule breaks"]
            and not m["false_alarms"] and not m["silent"])


def summary_table(m: dict, checkable: bool = False) -> list[str]:
    """The table of measures, as markdown lines; `checkable` adds the planted issues a check can see."""
    n, claims, wrong_values, false_alarms, silent = (m["n"], m["claims"], m["wrong_values"], m["false_alarms"],
                                                     m["silent"])
    accepted = n[f"decision {ACCEPT}"]
    return [
        "| Measure | Result |",
        "|---|---|",
        f"| Values right | {n['values'] - len(wrong_values)} of {n['values']} |",
        f"| Claims accepted | {accepted} of {claims} |",
        f"| Claims to a person | {claims - accepted} |",
        f"| Planted issues to a person | {n['planted to a person']} of {n['planted in scope']} in the boxes the "
        "agent reads |",
        *([f"| Planted issues a check can see, to a person | {n['planted a check can see, to a person']} of "
           f"{n['planted a check can see']} |"] if checkable else []),
        f"| X12 rule breaks found as file problems | {n['X12 rule breaks found as file problems']} of "
        f"{n['X12 rule breaks']} |",
        f"| False alarms | {len(false_alarms)} |",
        f"| Silent errors (accepted with a wrong value) | {len(silent)} |",
        "",
        f"Review items: {n[f'item {FILE_PROBLEM}']} file problems, {n['item claim problem']} claim problems.",
    ]


def details(m: dict, heading: str = "##") -> list[str]:
    """The planted issues, wrong values and false alarms, as markdown lines."""
    return [
        f"{heading} Planted issues",
        "",
        "| Claim | Planted issue | Box | Result |",
        "|---|---|---|---|",
        *m["planted_rows"],
        "",
        f"{heading} Wrong values",
        "",
        *(m["wrong_values"] or ["None."]),
        "",
        f"{heading} False alarms",
        "",
        *(m["false_alarms"] or ["None: every review item concerns a planted issue."]),
        "",
    ]


def main() -> None:
    m = measure(dev_claim_ids(), SHEETS_DIR)
    n = m["n"]
    lines = [
        "# The 837 route on the dev set",
        "",
        f"Run on {datetime.now():%Y-%m-%d} with `python -m intake.x12_run_dev` (free: code only, no LLM model).",
        f"Every dev claim's 837 file ({n['837P files']} 837P, {n['837I files']} 837I) taken through the front "
        "door (`intake/front_door.py`): read by `intake/x12_reader.py`, checked by the same checks as a paper "
        "form (Step 5), and decided by `review.review_electronic_claim`.",
        "",
        *summary_table(m),
        "",
        *details(m),
    ]
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "x12_dev_837.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines[6:18]))
    print(f"Saved x12_dev_837.md to {RESULTS_DIR}; review sheets in {SHEETS_DIR}")


if __name__ == "__main__":
    main()
