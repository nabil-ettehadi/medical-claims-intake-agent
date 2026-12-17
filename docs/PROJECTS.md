# Projects built on this dataset

Three agentic AI projects, built in order. Each one reuses the previous one's output:
**read the claim → check it → answer questions about it**, all measured, with a human in the loop.
All three live in this repo, share the data and the evaluation code, and get their own folder and
results table.

## 1. Claim Intake Agent (reads a claim PDF and turns it into structured data)

- **Builds:** reads a PDF (digital, scanned or faxed) into checked JSON; a check, re-read and retry loop; per-field confidence
  scores; low-confidence fields sent to a person.
- **Skills:** structured outputs, tool use, self-correction, and an evaluation harness measuring
  per-field accuracy, the share of claims that need no human touch, and cost and time per claim.
- **Real-world match:** paper claim intake at insurers, third-party administrators and workers'
  comp/auto insurers.
- **Scope (v1):** the core fields first: who the patient and insured are, who pays, why (diagnoses),
  what was done, where/when/by whom, how much, plus the service lines. Expand to every answer-key field
  once v1 is validated.
- **Rule:** the extractor records what is printed and does not fix it. Fixing errors is Project 2's job.

### Configuration chosen on the dev set

The model, the input view and the effort level were chosen on the 50 dev CMS-1500 claims (36 digital,
14 scanned or faxed), with one run per model, view and effort and the same prompt for every model.
Accuracy of the values printed on the forms, pooled over each model's pdf and image runs:

| Model (4 runs each) | Scanned or faxed (14 claims) | Digital PDFs (36 claims) | All 50 claims | Avg cost / claim |
|---|---|---|---|---|
| Opus 5.5 | 99.95% (2 wrong) | 100.00% (0 wrong) | 99.99% (2 wrong) | $0.0588 |
| Sonnet 5.5 | 99.72% (12 wrong) | 99.96% (4 wrong) | 99.89% (16 wrong) | $0.0293 |
| Haiku 5.5 | 99.63% (16 wrong) | 99.60% (43 wrong) | 99.61% (59 wrong) | $0.0019 |

Rule: accuracy first, then cost, then latency, with the model chosen on its pooled accuracy so that one
lucky run cannot decide. **Chosen: Opus 5.5, pdf view, low effort**: every value right on all 50 claims,
$0.061 and 7.6 s per claim. The page-image view was 7% cheaper but misread one diagnosis code on a heavy
fax. Full tables (scanned, digital and all claims, per run): [results/step4_dev_summary.md](../results/step4_dev_summary.md).
These are dev numbers, used for the choice only; the final results come from the held-out eval split.

### Checks on the extracted claim

Thirteen rule-based checks ([intake/checks.py](../intake/checks.py)) flag values to look at again: formats
(ICD-10 shape, NPI check digit, ...), required boxes, and boxes that must agree (line charges and total,
box 6 and the patient and insured, box 1 and the payer, a ZIP code and its state, ...). A flag never changes a value: the form may
be misread or printed wrong. On the 50 dev answer keys the checks raise no false alarm and find all 5
printed errors in the extracted boxes. When one character of a correct reading is changed into a
look-alike, they flag every changed NPI, 98% of changed charges, 21% of changed diagnosis codes and 16%
of changed addresses; names and most IDs cannot be checked by rules. Details:
[results/step5_dev_checks.md](../results/step5_dev_checks.md).

### Blind re-read of flagged boxes

When a check flags a box, the LLM model reads a close-up of just that box once more
([intake/reread.py](../intake/reread.py)), cut out of the page with a box map of the form and a margin
wide enough for a skewed or shifted scan ([intake/crops.py](../intake/crops.py)). The re-read is blind:
it never sees the first reading or why the box was flagged, so it cannot "fix" an error that is really
printed on the claim. Code then decides: the same value again is confirmed and stays flagged for a
person; a new value that passes the check replaces the first one, with both readings kept; anything
else goes to a person. A box read blank passes most checks (there is nothing to check), so a new value
counts only if no other check now fires on it (a required box read blank does) and if it still passes
the checks once put into the final claim. One round only. On the 90 flagged claim reads of the saved
dev runs, the re-read fixed 43 of 50 misreads and confirmed all 60 errors printed on the claims,
never changing a correct value. The 7 misreads left are on heavy scans where the ink itself misleads (a Z that looks like a 2, the
G of "GA" printed like a C), and they stay flagged for a person.
Cost: under one cent per flagged claim. Details: [results/step6_dev_reread.md](../results/step6_dev_reread.md).

The UB-04 (the hospital claim form) gets the same re-read, with its own box map and questions
([intake/reread_ub04.py](../intake/reread_ub04.py)). A close-up of the service lines is the whole table
of a page, and every answer comes with its printed row number. The questions name the neighbouring
boxes that first readings sometimes copy from: the patient's reason for visit (box 70) read as the
admitting diagnosis, the ICD version "0" (box 66) read as a diagnosis, the taxonomy code of box 81 read
as a physician. A flagged list item whose box comes back blank, at the end of its list, is removed.
Because a box read blank proves little, a change may never blank or remove a value that no check
flagged, a list may not get shorter, and an item is never removed from the middle of a list. On the
110 flagged claim reads of the 12 saved UB-04 dev runs, the re-read fixed 174 of 190 misreads and
confirmed all 60 errors printed on the claims, without changing a correct value anywhere on a claim;
the wrong values on those claim reads, flagged or not, fell from 318 to 146. The misreads left go to a
person: a table the first reading put one row off (fixing only the flagged values would leave the claim
inconsistent), a D that a fax turns into a 0, a procedure code whose Z is printed like a 2 (read the
same way again in 6 of 8 re-reads), and one column of charges that the re-read itself put one row off,
which the total check caught. Cost: $0.024 per flagged claim. Details:
[results/step6_ub04_dev_reread.md](../results/step6_ub04_dev_reread.md).

### Confidence per value and human review

Most values cannot break any rule, so every value also gets an independent second reading
([intake/verify.py](../intake/verify.py)). On a digital PDF it is the text layer, read by code from the
box positions: free, and exact on all 120 digital CMS-1500 claims of the dataset. A scanned or faxed
claim gets one more blind reading of every box from close-ups. Code then gives each value a confidence
([intake/review.py](../intake/review.py)): **high** when no check fails and the second reading agrees,
**medium** when the re-read changed it, **low** when a check still fails or the readings disagree. A
claim is accepted only if every value is high; otherwise it goes to a person with a short list of what
to check and a close-up of each box. An error that the text layer proves is printed on the form is
labeled a claim problem, to send back to the provider. A small random share of accepted claims is
audited by a person, to keep measuring the errors that pass every safeguard
([intake/config.py](../intake/config.py)). The whole agent for one claim is
[intake/pipeline.py](../intake/pipeline.py).

On the dev set, the chosen setup accepts 44 of 50 claims (33 of 36 digital, 11 of 14 scanned), with no
wrong value on an accepted claim. All 4 claims with an error printed on them go to a person, and 2 go
because the second reading misread a heavy fax. Across all 12 saved runs, including the weaker
readers, all 57 wrong values left after the re-read are caught, including the 50 that no check flags.
Two readings can share a misread when the ink itself misleads: on one fax the G of "GA" prints as a C
and both readings said "CA"; the ZIP code check (30309 is in Georgia) sends that claim to a person.
Cost per claim: $0.065 digital, $0.171 scanned ($0.118 for the second reading). Details: [results/step7_dev_review.md](../results/step7_dev_review.md).

The UB-04 gets the same review ([intake/verify_ub04.py](../intake/verify_ub04.py)). Its text layer is
read by code from a map of where each value starts on the form
([intake/form_layout_ub04.py](../intake/form_layout_ub04.py)), and it matches what is printed on all 80
digital UB-04 claims of the dataset. The second reading of a scan asks for every box, blind, in a few
requests, because one answer format for the whole form is too large for the API's structured outputs:
one for boxes 1 to 41, one for boxes 50 to 79, and one per page of service lines, where every row comes
with its printed row number. On the 16 scanned dev claims it was exact on 13. Two of the others misread
a heavy scan (a stray space in an ID; a D and an 8 read as 0), which sends the claim to a person but
never changes a value. The third is a misread shared with the first reading: the Z of procedure code
027034Z prints like a 2, and both readings said 0270342. That is not a code, so a check against the
CMS list of ICD-10-PCS codes ([intake/icd10_pcs.py](../intake/icd10_pcs.py)) flags it. That check raises
no false alarm on the dev answer keys, and it catches 94% of procedure codes with one character changed
into a look-alike, up from 12%. On the dev set the chosen setup accepts 33 of 40 claims (22 of 24
digital, 11 of 16 scanned), with no wrong value on an accepted claim. Both claims with an error printed
on them go to a person, and 5 go with nothing wrong on them, mostly because a second reading of a scan
misread a box. Across all 12 saved runs, all 157 wrong values left after the re-read are caught,
including the 131 that no check flags. Cost per claim: $0.093 digital, $0.295 scanned ($0.194 for the
second reading). Details: [results/step7_ub04_dev_review.md](../results/step7_ub04_dev_review.md).

## 2. Claim Scrubber Agent (finds problems before the claim is submitted)

- **Builds:** finds problems on a claim, explains each one and suggests a fix. It labels each problem
  as a likely rejection or a likely denial, with the expected denial reason code (CARC). Code tools make
  the rule decisions (code lookups, NPI check digit, CMS's public NCCI edit tables), and the LLM
  handles judgment calls and writes the explanations. Later: a policy-based medical-necessity check
  (does the pointed diagnosis support the service, per Medicare's public coverage code lists).
- **Skills:** combining code-based checks with LLM judgment, and measuring issues caught against false
  alarms, both on the answer keys and end to end on Project 1's output.
- **Real-world match:** denial prevention at hospitals and billing companies, and payment integrity at
  insurers.
- **Data:** a separate set of deliberately broken claims, built when this project starts, so detection
  rates are measured on enough examples. The committed `data/` stays untouched.

## 3. Claims Copilot (answers any question about a claim)

- **Builds:** answers questions about a claim by routing them to Projects 1 and 2 and a code-lookup
  tool. It cites the box or form locator it used, and says "not on this form" instead of guessing.
- **Skills:** multi-agent coordination, refusing to make things up, LLM-as-judge evaluation, tracing,
  and a small demo UI.
- **Real-world match:** assistants for insurance claims examiners and provider service teams.

## Design rules for all three

- The model reads, code decides, people approve.
- Codes are looked up, never recalled from the model's memory.
- Every result is measured on the held-out `eval` split and reported in a results table.
