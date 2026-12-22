# Claim Intake Agent: Design and Evaluation

The agent turns a medical claim into checked, structured data. Its main work is **paper claims**: the
CMS-1500 and the UB-04, as digital PDFs, scans, faxes or image files of the form, read by an LLM. X12 837
files, the electronic format, are supported too, on a [route of their own](#electronic-claims-x12-837-and-the-front-door)
that needs no LLM. The [README](../README.md) has the overview and the final results. This page explains
each part and the choices behind it.

- **What it does:** reads a claim, checks it, reads doubtful boxes once more, compares every value with a second
  reading, and gives each value a confidence. A claim with any doubt goes to a person.
- **Scope:** extracting the data correctly. It reads the core boxes: who the patient and insured are, who pays,
  why (diagnoses), what was done, where, when and by whom, how much, and the service lines. It flags what its
  checks can see. Judging whether a claim is coded and billed correctly is [future work](#future-work).
- **Rule:** the extractor records what is printed and does not fix it.

**Design rules**
- The model reads, code decides, people approve.
- A code is looked up in a published code list, never in the model's memory: the UB-04's procedure codes are
  looked up in the CMS list of ICD-10-PCS codes. The other codes are checked for their format only.
- Choices are made on the 90 claims of the dev split. The final results are measured on the 210 claims of the
  held-out eval split. How the claims were made: [DATASET.md](DATASET.md).

## Form classification

Code classifies every claim as a CMS-1500 or a UB-04 before any call to the LLM
([intake/forms.py](../intake/forms.py)). The ink of page 1 is cleaned (dark edges removed, straightened), lined
up with each form (moved up to an inch, printed at 86% to 106%) and compared with a reference image of each
form, made from the digital dev claims. The better match wins if its similarity is at least 0.45 and it beats
the other form by at least 0.25. A digital PDF must also carry the form's title in its text layer, and every
later page must be the same form (a blank page is allowed). Anything else goes to a person: form not
recognized. All 90 dev claims are classified correctly, and so are the 24 hardest of them when moved, shrunk,
turned, stamped or written on (360 images). None of 336 pages that are not claim forms (letters, tables, other
forms) is taken for one. Details: [results/form_detection_dev.md](../results/form_detection_dev.md).

## Configuration chosen on the dev set

The model, the input view and the effort level were chosen on the 50 dev CMS-1500 claims (36 digital,
14 scanned or faxed), with one run per model, view and effort and the same prompt for every model.
Accuracy of the values printed on the forms, pooled over each model's pdf and image runs:

| Model (4 runs each) | Scanned or faxed (14 claims) | Digital PDFs (36 claims) | All 50 claims | Avg cost / claim |
|---|---|---|---|---|
| Opus 5.5 | 99.95% (2 wrong) | 100.00% (0 wrong) | 99.99% (2 wrong) | $0.0588 |
| Sonnet 5.5 | 99.72% (12 wrong) | 99.96% (4 wrong) | 99.89% (16 wrong) | $0.0293 |
| Haiku 5.5 | 99.63% (16 wrong) | 99.60% (43 wrong) | 99.61% (59 wrong) | $0.0019 |

Rule: accuracy first, then cost, then latency, with the model chosen on its accuracy pooled over its four runs,
so that no single run decides. **Chosen: Opus 5.5, pdf view, low effort**: every value right on all 50 claims,
$0.061 and 7.6 s per claim. The page-image view was 7% cheaper but misread one diagnosis code on a heavy
fax. Full tables (scanned, digital and all claims, per run):
[results/model_selection_dev.md](../results/model_selection_dev.md).

The same choice was made for the UB-04, with its own prompts, on the 40 dev UB-04 claims (24 digital, 16
scanned or faxed). Opus 5.5 again had the best accuracy pooled over its four runs: 99.93% (13 wrong values),
against 99.83% (31) for Sonnet 5.5 and 99.01% (184) for Haiku 5.5. **Chosen: Opus 5.5, page-image view, low
effort**: 4,633 of 4,634 printed values right, $0.094 and 9.2 s per claim. The form is read in two calls,
side by side, one for the header boxes and one for the service lines: structured outputs compile the answer
schema into a grammar, and a schema for the whole form compiles to one above the API's size limit. Full tables:
[results/model_selection_ub04_dev.md](../results/model_selection_ub04_dev.md).

These are dev numbers, used for the choice only. The final results come from the held-out eval split
([below](#final-evaluation-on-held-out-claims)).

## Checks on the extracted claim

Thirteen rule-based checks ([intake/checks.py](../intake/checks.py)) flag values to look at again: formats
(ICD-10 shape, NPI check digit, ...), required boxes, and boxes that must agree (line charges and total,
box 6 and the patient and insured, box 1 and the payer, a ZIP code and its state, ...). A flag never changes a
value: the form may be misread or printed wrong. On the 50 dev answer keys (the ground truth), the checks
raise no false alarm and find all 5 printed errors in the extracted boxes. When one character of a correct
reading is changed into a look-alike, they flag every changed NPI, 98% of changed charges, 21% of changed
diagnosis codes and 16% of changed addresses. Payer and provider names and most IDs cannot be checked by
rules. Details: [results/checks_dev.md](../results/checks_dev.md).

The UB-04 has 21 checks of its own ([intake/checks_ub04.py](../intake/checks_ub04.py)), from Medicare's
instructions for the form. Besides formats and required boxes, they look for boxes a claim should leave
blank (an admitting diagnosis on an outpatient bill) and for boxes that must agree (room days and the
length of the stay, service dates and the statement period, line charges and the total, ...). On the 40 dev
answer keys they raise no false alarm and find all 3 printed errors in the boxes the agent reads. With one
character changed into a look-alike, they flag every changed NPI, line charge and total, 94% of procedure
codes, 23% of diagnosis codes and 18% of addresses, but no changed phone number, tax ID or patient control
number. Details: [results/checks_ub04_dev.md](../results/checks_ub04_dev.md).

## Blind re-read of flagged boxes

When a check flags a box, the LLM reads a close-up (a field crop) of just that box once more
([intake/reread.py](../intake/reread.py)), cut out of the page with a box map of the form and a margin
wide enough for a skewed or shifted scan ([intake/crops.py](../intake/crops.py)). The re-read is blind:
it never sees the first reading or why the box was flagged, so it cannot "fix" an error that is really
printed on the claim. Code then decides: the same value again is confirmed and stays flagged for a
person; a new value that passes the check replaces the first one, with both readings kept; anything
else goes to a person. A box read blank passes most checks (there is nothing to check), so a new value
counts only if no other check now fires on it (a required box read blank does) and if it still passes
the checks once put into the final claim. The loop is bounded to one round, so cost and behavior stay
predictable. On the 90 flagged claim reads of the saved dev runs, the re-read fixed 43 of 50 misreads and
confirmed all 60 errors printed on the claims, never changing a correct value. The 7 misreads left are on
heavy scans where the ink itself misleads (a Z that looks like a 2, the G of "GA" printed like a C), and
they stay flagged for a person. Cost: under one cent per flagged claim. Details:
[results/reread_dev.md](../results/reread_dev.md).

The UB-04 (the hospital claim form) gets the same re-read, with its own box map and questions
([intake/reread_ub04.py](../intake/reread_ub04.py)). A close-up of the service lines is the whole table
of a page, and every answer comes with its printed row number. The questions name the neighboring
boxes that first readings sometimes copy from: the patient's reason for visit (box 70) read as the
admitting diagnosis, the ICD version "0" (box 66) read as a diagnosis, the taxonomy code of box 81 read
as a physician. A flagged list item whose box comes back blank, at the end of its list, is removed.
Because a box read blank proves little, a change may never blank or remove a value that no check
flagged, a list re-read as a whole may not come back shorter, and an item is never removed from the
middle of a list. On the 110 flagged claim reads of the 12 saved UB-04 dev runs, the re-read fixed 174
of 190 misreads and
confirmed all 60 errors printed on the claims, without changing a correct value anywhere on a claim;
the wrong values on those claim reads, flagged or not, fell from 318 to 146. The misreads left go to a
person: a table the first reading put one row off (fixing only the flagged values would leave the claim
inconsistent), a D that a fax turns into a 0, a procedure code whose Z is printed like a 2 (read the
same way again in 6 of 8 re-reads), and one column of charges that the re-read itself put one row off,
which the total check caught. Cost: $0.024 per flagged claim. Details:
[results/reread_ub04_dev.md](../results/reread_ub04_dev.md).

## Confidence per value and human review

Most values cannot break any rule, so every value also gets a second reading, made without seeing the first
([intake/verify.py](../intake/verify.py)). On a digital PDF it is the text layer, read by code from the
box positions: free, and exact on all 120 digital CMS-1500 claims of the dataset. The positions are
calibrated to this dataset's drawing of the form, and another layout would need its own calibration: where
they do not fit, the two readings disagree and the claim goes to a person. (A PDF whose text layer holds
nothing typed in Courier, the typeface of this dataset's values, has no second reading, so it goes to a
person with every value to check.) A scanned or faxed claim gets one more blind reading of every box
from close-ups. Code then gives each value a confidence
([intake/review.py](../intake/review.py)): **high** when no check fails and the second reading agrees,
**medium** when the re-read changed it, **low** when a check still fails or the readings disagree. A
claim is accepted only if every value is high; otherwise it goes to a person with a short list of what
to check and a close-up of each box. An error that the text layer proves is printed on the form is
labeled a claim problem, to send back to the provider. A small share of accepted claims (2%, picked by a
hash of the claim id, so a claim is always or never picked) is audited by a person, to keep measuring the
errors that pass every safeguard ([intake/config.py](../intake/config.py)). The whole agent for one claim is
[intake/pipeline.py](../intake/pipeline.py).

On the dev set, the chosen setup accepts 44 of 50 claims (33 of 36 digital, 11 of 14 scanned), with no
wrong value on an accepted claim. All 4 claims with an error printed on them go to a person, and 2 go
because the second reading misread a heavy fax and a heavy scan. Across all 12 saved runs, including the weaker
readers, all 57 wrong values left after the re-read are caught, including the 50 that no check flags.
The two readings can also make the same mistake (a correlated error) when the ink itself misleads: on one
fax the G of "GA" prints as a C and both readings said "CA"; the ZIP code check (30309 is in Georgia) sends
that claim to a person.
Cost per claim: $0.065 digital, $0.171 scanned ($0.118 for the second reading). Details:
[results/review_dev.md](../results/review_dev.md).

The UB-04 gets the same review ([intake/verify_ub04.py](../intake/verify_ub04.py)). Its text layer is
read by code from a map of where each value starts on the form
([intake/form_layout_ub04.py](../intake/form_layout_ub04.py)), and it matches what is printed on all 80
digital UB-04 claims of the dataset. The second reading of a scan asks for every box, blind, in a few
requests, because a schema for the whole form would compile to a grammar above the API's size limit:
one for boxes 1 to 41, one for boxes 50 to 79, and one per page of service lines, where every row comes
with its printed row number. On the 16 scanned dev claims it was exact on 13. Two of the others misread
a heavy fax (a stray space in an ID; a D and an 8 read as 0), which sends the claim to a person but
never changes a value. The third is a misread shared with the first reading: the Z of procedure code
027034Z prints like a 2, and both readings said 0270342. That is not a code, so a check against the
CMS list of ICD-10-PCS codes ([intake/icd10_pcs.py](../intake/icd10_pcs.py)) flags it. That check raises
no false alarm on the dev answer keys, and it catches 94% of procedure codes with one character changed
into a look-alike, up from 12% (21 of 179) when only the format was checked. On the dev set the chosen
setup accepts 33 of 40 claims (22 of 24 digital, 11 of 16 scanned), with no wrong value on an accepted
claim. Both claims with an error printed on them go to a person, and 5 go with nothing wrong on them,
mostly because a second reading of a scan misread a box. Across all 12 saved runs, all 157 wrong values
left after the re-read are caught, including the 131 that no check flags. Cost per claim: $0.093
digital, $0.295 scanned ($0.194 for the
second reading). Details: [results/review_ub04_dev.md](../results/review_ub04_dev.md).

## Electronic claims (X12 837) and the front door

Most claims reach a payer as an X12 837 file, not on paper, and every claim of the dataset also comes as
one: an 837P for a CMS-1500, an 837I for a UB-04 ([docs/X12_837_MAPPING.md](X12_837_MAPPING.md)). The
reader ([intake/x12_reader.py](../intake/x12_reader.py)) is plain code, with no LLM and no cost. It
checks the envelope (the headers and trailers around the claims, with their counts and control
numbers), walks the loops, and maps each claim to the same claim schema as the paper form. It never
guesses. A value it cannot map exactly, a code the form has no box for, a break of the X12 rules (a
required element left empty, a segment out of place or repeated) or more codes than the form has boxes
for is a **file problem**: it names the values it concerns and the segment it is in, and the claim goes
to a person. A broken envelope sends every claim of the file to a person. A file can hold many claims
(a batch), and each gets its own result.

An 837 claim needs no second reading: code read what the file says
([intake/review.py](../intake/review.py), `review_electronic_claim`). It goes through the same checks
as the paper form, and every value is high unless a check fails on it or a file problem concerns it. A
failing check is a claim problem, to send back to the provider. The review sheet shows the file's
segments in place of close-ups of the form. There is no random audit: it measures the misreads that
pass every safeguard, and the reader's mapping is tested against every dev answer key instead.

On the 90 dev claims' 837 files (50 837P, 40 837I), every one of the 11,487 values is right, 84 claims
are accepted, and there is no false alarm and no wrong value on an accepted claim. All 8 planted (injected) issues
in the boxes the agent reads go to a person: the 3 missing member IDs as file problems (an ID qualifier
sent without the ID breaks the X12 rules), and the 5 others (a total that does not add up, room days
that do not match the stay, a diagnosis pointer with no diagnosis) through the checks. The tests change
one thing at a time in a dev file (a separator, a count, a missing, repeated or misplaced segment, an
empty or malformed value, a code with no box) and check that the reader reports it instead of giving a
wrong value. Details: [results/x12_dev_837.md](../results/x12_dev_837.md).

The front door ([intake/front_door.py](../intake/front_door.py)) takes any file and tells what it is
from its content, not its name. An 837 file goes to the reader and a PDF to the PDF route; a secured
(encrypted) PDF goes to a person, because the agent does not decrypt it. An image file (TIFF, PNG or JPEG,
as a scanner or a fax server sends it) is made a PDF, one letter page per image
with every pixel unchanged (a JPEG goes in as it is, any other image without loss), and then takes
the scanned route. Anything else goes to a person. The page images of the 30 scanned and faxed dev
claims (36 pages), sent as image files, come out pixel-identical. Both forms are printed on letter
paper and the close-ups assume it, so an image without a letter page's shape (within 1%) is refused
and goes to a person; some real fax sizes, such as A4-length pages, would go to a person this way. A
claim's id is the file's name (`name#1`, `name#2`, ... for the claims of a batch), and each result says
where the claim came from (`source`: 837P, 837I, PDF, scanned PDF or image).

## The command

`claim-intake <file or folder>` ([intake/cli.py](../intake/cli.py); `python -m intake` in a copy of the
repository) takes claim files through the front door one at a time, and prints a short line for each step as it
happens: first the file's format and the route it takes, then each step, whether code or the LLM did it and
what came of it, then the decision, the cost and where the results went. The screen never shows a value read from
a claim, only file names, box names and counts. Before anything is sent, code looks at every file (its format,
form and route, and about what it will cost), and the command asks before it calls the LLM. `--dry-run`
stops there, and `--max-cost` sends no other file once that much is spent. A file that fails is reported and the
others go on. A key the API refuses, an account with no credit left, or three files for the LLM failing one
after another stop the run.

A run must not lose what was paid for, or what a person wrote:

- A file's results are written in a work folder first, from a copy of the file as it was looked at. They
  replace what an earlier run of the file left only once they are complete, so a run that fails or is
  stopped loses no earlier result.
- A claim folder is replaced only if it holds just the files the agent wrote there, unchanged (its
  `.claim-intake` file lists them, with their SHA-256). A person's notes, or a review sheet someone typed
  in, are never removed: that file is refused, and the others go on.
- Results the LLM was paid for that cannot be saved in their folder (a full disk, say) go to
  `errors.log`, and their cost is counted. A path too long for the system fails before anything is sent.
- A file that changes after it was looked at is not sent, and a second run to the same output folder is
  refused while one runs.
- Ctrl+C lets the file under way finish, then stops the run; a second Ctrl+C stops at once. On Windows, a
  Ctrl+C takes effect when the reply under way arrives.

Run through the command, the 210 PDFs of the final evaluation give the same results as in the evaluation
(its saved replies answer the same requests), and the 300 837 files the same results as the front door gave
before the command was added. Two dev claims run through the command with live LLM calls, a digital CMS-1500
and a 2-page scanned UB-04, had every printed value right (75 of 75, and 164 of 164) and were accepted, for
$0.44 in all.

## Final evaluation on held-out claims

The whole agent ran on the 210 claims of the eval split, with the setups chosen on the dev split
([evals/final_eval.py](../evals/final_eval.py) runs it). The random audit is set aside, so that it cannot
hide an error.

| Claims | Accepted, dev | Accepted, eval | Wrong values, eval | On accepted claims | Cost per claim | Time per claim |
|---|---:|---:|---:|---:|---:|---:|
| CMS-1500, digital | 33 of 36 (92%) | 81 of 84 (96%) | 0 | 0 | $0.061 | 8.0 s |
| CMS-1500, scanned or faxed | 11 of 14 (79%) | 27 of 33 (82%) | 2 | 0 | $0.175 | 19.5 s |
| UB-04, digital | 22 of 24 (92%) | 50 of 56 (89%) | 0 | 0 | $0.091 | 8.8 s |
| UB-04, scanned or faxed | 11 of 16 (69%) | 18 of 37 (49%) | 9 | 0 | $0.282 | 35.8 s |
| All | 77 of 90 (86%) | 176 of 210 (84%) | 11 | 0 | $0.126 | 15.0 s |

- **No wrong value on an accepted claim.** All 11 wrong values are pointed out to the person who gets the claim.
  Five are line charges on two UB-04 scans, five are one misread character in a name, an address or an ID, and
  one is a modifier left out.
- **All 14 claims with a printed error that a check can see went to a person.**
- **UB-04 scans have the lowest straight-through rate**: 18 of 37 (49%), against 11 of 16 on the dev split, a
  difference that is not statistically significant (Fisher's exact test, p = 0.23). Of the 19 sent to a
  person, 6 have a wrong value, 4 have a printed error and 9 have nothing wrong: two readings disagreed, or
  the re-read had changed a value.
- **On the 837 files of the same claims**, all 24,419 values are right and 196 of 210 claims are accepted, with no
  false alarm. All 14 planted errors that a check can see went to a person. The files carry 10 more, of kinds no
  check looks for (duplicate lines, invalid diagnosis codes, laterality, age and missing-DRG problems). These are
  coding and billing problems, outside the scope of the intake. The PDFs of these claims carry them too.

Every claim sent to a person and every wrong value: [results/final_eval.md](../results/final_eval.md).

## Alternatives tested and rejected

Choices the measurements ruled out, and limits that shaped the design:

- **Cheaper models.** Sonnet 5.5 cost half as much per claim as Opus 5.5, and Haiku 5.5 about a thirtieth, but
  on the 50 dev CMS-1500 claims they left 16 and 59 wrong values over four runs each, against 2
  ([above](#configuration-chosen-on-the-dev-set)).
- **The text layer as the input.** On digital PDFs the LLM read it as accurately as the page, but a scan or
  a fax has no text layer, and the input must work for every claim. On a digital PDF it became the second
  reading instead, read by code.
- **Page images for the CMS-1500.** Rendered at 144 dpi (about 1,224 × 1,584 pixels: a higher resolution costs
  more image tokens, and the API scales very large images down), below the scans' 150 to 200 dpi and the
  faxes' 204 dpi across the page, they led the LLM to read the Z of a diagnosis code as a 2 on a heavy fax, in
  both runs. The PDF itself, sent as it is, was read right. (For the UB-04, page images were the most accurate
  view, and it uses them.)
- **One request for a whole UB-04.** Structured outputs compile the answer schema into a grammar, and the API
  refuses a grammar above its size limit ("The compiled grammar is too large"). A schema with every UB-04 value
  the agent reads is above it, in every shape tried, so the form is read in two calls (the header boxes and the
  service lines), and its second reading in a few.
- **Rules alone.** With one character changed into a look-alike, the CMS-1500 checks flag every changed NPI and
  98% of changed charges, but only 21% of changed diagnosis codes and 16% of changed addresses, and names and
  most IDs cannot be checked by rules. That is why every value also gets a second reading.
- **A second reading alone.** The two readings can make the same mistake (a correlated error) when the ink
  misleads: the Z of procedure code 027034Z prints like a 2, and both readings said 0270342. Looking codes up in
  the CMS list of ICD-10-PCS codes catches 94% of procedure codes with one character changed into a look-alike,
  up from 12% (21 of 179) when only the format was checked.

## Future work

- **Claim Scrubber Agent** (finds problems before the claim is submitted): explains each problem, suggests a fix,
  and labels it as a likely rejection or a likely denial, with the expected denial reason code (CARC). Code makes
  the rule decisions (code lookups, CMS's public NCCI edit tables), and the LLM handles judgment calls and
  writes the explanations. It needs its own set of claims with many more planted problems, so that detection
  rates are measured on enough examples.
- **Claims Copilot** (answers any question about a claim): uses the intake, the scrubber and a code-lookup tool,
  cites the box each answer comes from, and says "not on this form" instead of guessing.
- **A second reader that is not the same LLM.** On a scan, both readings come from the same LLM, so they can
  make the same mistake (a correlated error, as with 027034Z above). A different model or an OCR engine as the
  second reader would make a shared mistake less likely. It needs its own measurement on the dev scans.
- **Lower cost per claim, and more claims per hour.** Not yet evaluated: the API's batch processing (at a
  discount, for claim queues that can wait), prompt caching of the instructions that every request of a step
  repeats, and reading several claims at once (the command reads one claim at a time: at 15 s per claim, about
  4 hours per 1,000 claims).
