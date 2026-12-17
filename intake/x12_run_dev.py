"""The 837 route on the dev set: every dev claim's 837 file through the front door. Free: no LLM model.

    python -m intake.x12_run_dev      # results/x12_dev_837.md; review sheets in outputs/x12_dev/

Every claim of the dataset also comes as an 837 file (data/x12/claim_NNNN.837), with an answer key
(claim_NNNN.json): the values a correct reading of the file gives, and the planted issues the file
still carries. What is measured, for each dev file taken through front_door.process_file:

  - values           every value the reader gives, against the answer key
  - planted issues   each one in a box the agent reads goes to a person: a check fails on it, or
                     the file breaks an X12 rule there (a missing member ID is both)
  - false alarms     review items on a value no planted issue concerns
  - silent errors    a wrong value on a claim that is accepted

Success criteria, fixed before running: every value right, every planted issue to a person, no false
alarm, no silent error. Only dev claims are read: the eval claims' 837 files wait for the final run.
"""

import json
import shutil
from collections import Counter
from datetime import datetime

from intake.checks import touches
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


def answer_key(claim_id: str) -> tuple[dict, dict, list[dict]]:
    """(the key's values by path, the key's model fields, its planted issues)."""
    key = json.loads((X12_DIR / f"{claim_id}.json").read_text(encoding="utf-8"))
    model = Cms1500Claim if key["fields"]["form_type"] == "CMS-1500" else Ub04Claim
    return (flatten(model.model_validate(key["fields"]).model_dump(mode="json")), model.model_fields,
            key["metadata"]["planted_issues"])


def main() -> None:
    shutil.rmtree(SHEETS_DIR, ignore_errors=True)
    claim_ids = dev_claim_ids()
    n = Counter()
    planted_rows, false_alarms, wrong_values, silent = [], [], [], []
    for claim_id in claim_ids:
        results = process_file(X12_DIR / f"{claim_id}.837", folder=SHEETS_DIR)
        assert len(results) == 1 and results[0].claim_id == claim_id, claim_id
        result = results[0]
        out = to_json(result)
        n[f"{out['source']} files"] += 1
        n[f"decision {out['decision']}"] += 1
        expected, fields, planted = answer_key(claim_id)
        got = flatten(out["claim"]) if out["claim"] else {}
        n["values"] += len(expected)
        wrong = [p for p in expected if got.get(p, "<missing>") != expected[p]]
        wrong += [p for p in got if p not in expected]
        wrong_values += [f"- {claim_id}: `{p}` read {got.get(p)!r}, key {expected.get(p)!r}" for p in wrong]
        if out["decision"] == ACCEPT and wrong:
            silent.append(claim_id)
        for item in result.review.items:
            n[f"item {item.kind}"] += 1
            if not any(touches(i["field_path"], p) for i in planted for p in item.paths):
                false_alarms.append(f"- {claim_id}: {item.kind}: {item.reason}")
        for issue in planted:
            if issue["field_path"].split(".")[0].split("[")[0] not in fields:
                result_text = "not checked (box not read in v1)"
            else:
                n["planted in scope"] += 1
                kinds = sorted({i.kind for i in result.review.items if any(touches(issue["field_path"], p)
                                                                           for p in i.paths)})
                n["planted to a person"] += bool(kinds)
                result_text = f"to a person: {', '.join(kinds)}" if kinds else "MISSED"
                if issue.get("breaks_x12_rules"):
                    n["X12 rule breaks"] += 1
                    n["X12 rule breaks found as file problems"] += FILE_PROBLEM in kinds
            planted_rows.append(f"| {claim_id} | {issue['type']} | `{issue['field_path']}` | {result_text} |")

    accepted = n[f"decision {ACCEPT}"]
    lines = [
        "# The 837 route on the dev set",
        "",
        f"Run on {datetime.now():%Y-%m-%d} with `python -m intake.x12_run_dev` (free: code only, no LLM model).",
        f"Every dev claim's 837 file ({n['837P files']} 837P, {n['837I files']} 837I) taken through the front "
        "door (`intake/front_door.py`): read by `intake/x12_reader.py`, checked by the same checks as a paper "
        "form (Step 5), and decided by `review.review_electronic_claim`.",
        "",
        "| Measure | Result |",
        "|---|---|",
        f"| Values right | {n['values'] - len(wrong_values)} of {n['values']} |",
        f"| Claims accepted | {accepted} of {len(claim_ids)} |",
        f"| Claims to a person | {len(claim_ids) - accepted} |",
        f"| Planted issues to a person | {n['planted to a person']} of {n['planted in scope']} in the boxes the "
        "agent reads |",
        f"| X12 rule breaks found as file problems | {n['X12 rule breaks found as file problems']} of "
        f"{n['X12 rule breaks']} |",
        f"| False alarms | {len(false_alarms)} |",
        f"| Silent errors (accepted with a wrong value) | {len(silent)} |",
        "",
        f"Review items: {n[f'item {FILE_PROBLEM}']} file problems, {n['item claim problem']} claim problems.",
        "",
        "## Planted issues",
        "",
        "| Claim | Planted issue | Box | Result |",
        "|---|---|---|---|",
        *planted_rows,
        "",
        "## Wrong values",
        "",
        *(wrong_values or ["None."]),
        "",
        "## False alarms",
        "",
        *(false_alarms or ["None: every review item concerns a planted issue."]),
        "",
    ]
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "x12_dev_837.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines[6:18]))
    print(f"Saved x12_dev_837.md to {RESULTS_DIR}; review sheets in {SHEETS_DIR}")


if __name__ == "__main__":
    main()
