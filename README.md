# Claim Intake Agent for US Medical Claims (CMS-1500 and UB-04)

An agentic system that reads paper medical claims (PDFs, scans, faxes and pictures) and turns them into
checked, structured data. An LLM model reads the form. Code checks every value, has doubtful boxes read
again, and compares the result with a second reading made without seeing the first. A claim is accepted
only when every value holds up. Otherwise it goes to a person, with a short list of what to look at.

**On 210 held-out synthetic claims, it accepted 176 (84%) with no wrong value on any of them. All 11 wrong
values left in its output were on claims it sent to a person. A claim took 15 seconds and cost $0.13 on
average.**

It covers the two standard US claim forms. A third format, the electronic X12 837 file, has a route of
its own that needs no LLM model.

| CMS-1500 (professional claim) | UB-04 (institutional claim) |
|---|---|
| ![CMS-1500 sample](docs/images/sample_cms1500.png) | ![UB-04 sample](docs/images/sample_ub04.png) |

Scanned (left) and faxed (right) claims, top of the page:

![A scanned and a faxed CMS-1500](docs/images/sample_scan_fax.png)

> **All data in this repository is synthetic.** There are no real patients and no protected health
> information (PHI). See [The dataset](#the-dataset).

## How it works

```mermaid
flowchart LR
    PAPER(["<b>Paper claim</b><br/>PDF, scan, fax"]) --> SORT["<b>1 · Sort</b><br/>which form?"]
    SORT --> READ["LLM CALL<br/><b>2 · Read</b><br/>every value"]
    READ --> LOOP
    subgraph LOOP["<b>Self-check loop</b> (one round)"]
        direction TB
        CHECK["<b>3 · Check</b><br/>against the rules"]
        CHECK -->|"looks wrong"| REREAD["LLM CALL<br/><b>4 · Re-read</b><br/>those boxes, close up"]
        REREAD -->|"check again"| CHECK
    end
    LOOP --> VERIFY["LLM CALL for scans<br/><b>5 · Verify</b><br/>a second reading"]
    VERIFY --> DECIDE{"<b>6 · Decide</b><br/>any doubt?"}
    EDI(["<b>Electronic claim</b><br/>X12 837 file"]) --> X12["<b>Read and check</b><br/>no LLM needed"]
    X12 --> DECIDE
    DECIDE -->|"no"| OK(["<b>Accepted</b>"])
    DECIDE -->|"yes"| PERSON(["<b>A person</b><br/>reviews it"])

    classDef llm fill:#6D28D9,stroke:#C4B5FD,stroke-width:2px,color:#FFFFFF
    classDef llmScans fill:#6D28D9,stroke:#C4B5FD,stroke-width:3px,stroke-dasharray:6 4,color:#FFFFFF
    classDef code fill:#334155,stroke:#94A3B8,stroke-width:1px,color:#FFFFFF
    classDef person fill:#9A3412,stroke:#FDBA74,stroke-width:2px,color:#FFFFFF
    classDef accepted fill:#166534,stroke:#86EFAC,stroke-width:2px,color:#FFFFFF
    class READ,REREAD llm
    class VERIFY llmScans
    class PAPER,EDI,SORT,CHECK,X12,DECIDE code
    class PERSON person
    class OK accepted
    style LOOP fill:none,stroke:#8B5CF6,stroke-width:3px,stroke-dasharray:8 5
```

**Purple**: the LLM model is called (dashed border: only for scans and faxes; a digital PDF is verified by code from
its text layer). **Gray**: plain code. **Orange**: a person. A file that is not recognized, or a page that is neither
form, also goes to a person.

| Step | What happens | Done by |
|---|---|---|
| 1. Sort | Compares page 1 with a reference picture of each form, and checks that every later page is the same form ([forms.py](intake/forms.py)) | Code |
| 2. Read | Copies every value exactly as printed, into a fixed structure; code then converts the formats ([extractor.py](intake/extractor.py), [extractor_ub04.py](intake/extractor_ub04.py)) | LLM model |
| 3. Check | 13 checks for a CMS-1500 and 21 for a UB-04: formats, required boxes, and boxes that must agree ([checks.py](intake/checks.py), [checks_ub04.py](intake/checks_ub04.py)) | Code |
| 4. Re-read | Reads each flagged box once more from a close-up, without being told the first reading or why it was flagged; code decides which reading stands ([reread.py](intake/reread.py), [reread_ub04.py](intake/reread_ub04.py)) | LLM model, then code |
| 5. Verify | Gives every value a second reading, made without seeing the first: from the PDF's text layer, or from close-ups of a scan ([verify.py](intake/verify.py), [verify_ub04.py](intake/verify_ub04.py)) | Code or LLM model |
| 6. Decide | Gives each value high, medium or low confidence, and accepts the claim or sends it to a person; a random 2% of accepted claims also goes to a person, to keep measuring the errors nobody sees ([review.py](intake/review.py)) | Code |

Three rules shape the design:

- **The model reads, code decides, people approve.** The LLM model never decides whether a claim is accepted.
- **Copy, don't fix.** If a claim is printed with a mistake, the agent records what is printed and sends the
  claim to a person. It does not correct it.
- **The worst error is the one nobody sees**: a wrong value on an accepted claim. When in doubt, the agent
  sends the claim to a person, even if that costs some work.

**Scope.** This is a claim intake agent: its job is to get the data out of a medical claim correctly. It
flags what its checks can see, such as a total that does not add up or a missing member ID. Judging whether
a claim is coded and billed correctly is a separate job (see [Future work](#future-work)).

The design of each part, and what it measured on the development claims, is in
[docs/PROJECTS.md](docs/PROJECTS.md).

## Results

The final evaluation ran the whole agent on the 210 claims of the held-out eval split. The LLM model
is Claude Opus 5.5 at low effort. The model, the way it sees a page and its effort level were chosen on 90
other claims (the dev split).

| Claims | Accepted without a person | Printed values right | Wrong values, all caught | Wrong values on accepted claims | Cost per claim | Time per claim |
|---|---:|---:|---:|---:|---:|---:|
| CMS-1500, digital (84) | 81 (96%) | 5,777 of 5,777 | 0 | **0** | $0.061 | 8.0 s |
| CMS-1500, scanned or faxed (33) | 27 (82%) | 2,480 of 2,482 | 2 | **0** | $0.175 | 19.5 s |
| UB-04, digital (56) | 50 (89%) | 5,737 of 5,737 | 0 | **0** | $0.091 | 8.8 s |
| UB-04, scanned or faxed (37) | 18 (49%) | 3,684 of 3,693 | 9 | **0** | $0.282 | 35.8 s |
| **All (210)** | **176 (84%)** | **17,678 of 17,689** | **11** | **0** | **$0.126** | **15.0 s** |

- **34 claims went to a person.** 14 have an error printed on them that a check can see (all 14 such claims
  were found), 8 have a wrong value (one of them has both), and 13 have nothing wrong.
- **UB-04 scans are the weak spot.** Only 18 of 37 were accepted. Of the 19 sent to a person, 6 have a wrong
  value, 4 have a printed error, and 9 have nothing wrong: two readings disagreed, or the re-read had
  changed a value. The agent stays safe on them, but it saves less work.
- **Zero is a measurement, not a guarantee.** With 0 errors on 176 accepted claims, the true rate on claims
  like these could still be as high as about 1.7% (95% confidence).
- The random audit is set aside in these numbers, so that it cannot hide an error. The text-layer readers
  are plain code, and the tests run them on every digital claim of the dataset, eval claims included.

Every claim sent to a person and every wrong value is listed in
[results/final_eval.md](results/final_eval.md). The development measurements are in [results/](results/).

### Electronic claims (X12 837)

Most US claims travel as X12 837 files. They are already structured, so plain code reads them
([x12_reader.py](intake/x12_reader.py)), with no LLM model and no cost, and they go through the same checks.
They are supported so that the agent covers the main claim formats.

On the 837 files of the same 210 claims, all 24,419 values are right, 196 claims are accepted, and there are
no false alarms. The files carry 24 planted errors in the boxes the agent reads. All 14 that a check can see
go to a person. The other 10 are coding and billing problems, such as a deleted diagnosis code or a
duplicate line, which are outside the scope of the intake: no check looks for them, on either route.

## The dataset

Real claims hold PHI, and HIPAA restricts who may see it and where it may go. Real claims can't be published
in a repository or sent to a model API without the right agreements, so the agent is built and measured on
**300 synthetic claims** made for it:

- 167 CMS-1500 and 133 UB-04 claims: 200 digital PDFs and 100 simulated scans and faxes, from mild to heavy
  damage. Each one also comes as an X12 837 file.
- A generator builds each claim from one of 58 clinical scenarios, with real code sets (ICD-10, CPT/HCPCS,
  revenue codes), matching diagnoses and procedures, and realistic payers and prices.
- The form is drawn from the answer key, so every value on the page has an exact correct answer.
- About 10% of the claims carry planted billing problems, such as a wrong total or a missing member ID.

How the claims are made, what is in them and their limits: [docs/DATASET.md](docs/DATASET.md).

## Quick start

Requires **Python 3.12+**.

```bash
git clone https://github.com/nabil-ettehadi/insurance-claims-agent.git
cd insurance-claims-agent
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt          # exact versions: requirements-lock.txt
```

**Read an electronic claim** (free, no API key):

```python
from intake.front_door import process_file

result = process_file("data/x12/claim_0034.837")[0]   # a file can hold several claims
print(result.decision)                                # "accept" or "review"
for item in result.review.items:                      # what a person should look at, and why
    print(item.kind, item.paths, item.reason)
print(result.claim.model_dump_json(indent=2))         # the claim as structured data
```

**Read a PDF, a scan or a picture** (calls the LLM model, about $0.05 to $0.45 a claim). Copy `.env.example`
to `.env` and put an Anthropic API key in it, then:

```python
from intake.front_door import process_file
from intake.llm import get_client

result = process_file("data/pdfs/claim_0034.pdf", get_client(), folder="outputs/claims")[0]
print(result.decision, f"${result.cost:.3f}")
```

This claim is printed with a wrong total and no member ID, so it goes to a person. A claim that does gets a
review sheet in `folder`, with a close-up of each box to check.

**Run the tests** (free, no API key; about 5 minutes):

```bash
python -m pytest -q                      # 7,000+ tests
```

**Run the evaluations.** The `intake/step*.py` scripts build and measure each part on the dev claims, and
`intake/final_eval.py` runs the final evaluation. The commands that call the API say so in the script's
description. The replies of the LLM model are not in the repository, so steps 5 to 7 need the Step 4 runs
first (about $48 for all of them). The final evaluation costs about $26 and does not need them:

```bash
python -m intake.x12_run_dev             # the 837 route on the dev claims (free)
python -m intake.final_eval run          # the whole agent on the eval claims (COSTS MONEY)
python -m intake.final_eval report       # writes results/final_eval.md (free, after the run)
```

## Repository layout

```
intake/                     <- the agent
  front_door.py             <- start here: any claim file in, one checked result per claim out
  pipeline.py               <- the six steps for one claim
  forms.py                  <- 1. sort
  extractor*.py             <- 2. read (with raw_schema*.py, normalize*.py and schema*.py)
  checks*.py                <- 3. check
  reread*.py, crops.py      <- 4. re-read, from close-ups (form_layout*.py: where each box is)
  verify*.py                <- 5. verify
  review.py                 <- 6. decide
  x12_reader.py             <- the reader of X12 837 files
  config.py, llm.py         <- the model, its settings and prices; the API client
  evaluate.py, step*.py     <- the scorer, and one script per development step
  final_eval.py             <- the final evaluation
results/                    <- every measurement, as a report
docs/
  PROJECTS.md               <- how each part of the agent works, and what it measured
  DATASET.md                <- how the claims are made, and what is in them
  SCHEMA.md                 <- the answer keys, field by field
  X12_837_MAPPING.md        <- where each box goes in an 837 file
data/                       <- the 300 claims (PDF and 837), their answer keys and the dev/eval split
generator/, config.toml     <- the code and settings that make the claims
tests/                      <- tests of the agent, the dataset and the evaluations (no API calls)
tools/render_previews.py    <- PDF pages to PNG, for a quick look
```

Files with `_ub04` in the name are the UB-04 version of a step. The others are for the CMS-1500 or for both.

## Limitations

- **Measured on synthetic claims only.** The scans and faxes are simulated, with no handwriting, stamps or
  folds. Real claims would need their own evaluation, and an agreement with the API provider that covers PHI.
- **The box positions fit this dataset's drawing of the two forms.** The text-layer readings and the close-ups
  depend on them, so claims printed by other software would need checking first.
- **Core boxes only**: who the patient, insured, payer and providers are, the diagnoses, procedures, service
  lines and amounts. The other boxes of the forms are not read.
- **Two readings can share a misread.** If both are wrong in the same way and no check fails, a wrong value
  would be accepted. It did not happen in the final evaluation, but it can.
- **Letter-size pages only.** A picture file with another page shape goes to a person, but the page size of a
  PDF is not checked.

## Future work

- **Claim Scrubber Agent**: finds problems before the claim is submitted, such as wrong codes, duplicate
  lines and services that do not match the diagnosis.
- **Claims Copilot**: answers any question about a claim.
