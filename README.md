# Claim Intake Agent: LLM Extraction and Validation of US Medical Claims (CMS-1500, UB-04, X12 837)

[![tests](https://github.com/nabil-ettehadi/medical-claims-intake-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/nabil-ettehadi/medical-claims-intake-agent/actions/workflows/tests.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![Code license: MIT](https://img.shields.io/badge/code%20license-MIT-green)](LICENSE)
[![Data license: CC BY 4.0](https://img.shields.io/badge/data%20license-CC%20BY%204.0-lightgrey)](data/LICENSE)

Many US medical claims still arrive on paper: PDFs, scans, faxes and image files of the two standard claim
forms. Before a claim can be paid, every box on it must become data, and a misread member ID, code or amount
can get the claim rejected or paid incorrectly.

This agent does that reading, for the claims-intake team of a clearinghouse or a health plan. An LLM reads the
form. Code checks the result against validation rules, has doubtful boxes read again, and compares every value
with a second reading made without seeing the first. A claim is accepted only when every value holds up.
Otherwise it goes to a person, with a short list of what to look at.

**On 210 held-out synthetic claims, it accepted 176 (84%) with no wrong value on any of them. All 11 wrong
values left in its output were on claims it sent to a person. A claim took 15 seconds and cost $0.13 on
average.**

![The command on two claims, with the costs and times of a real run. For each claim, its format and route, then each step (whether code or the LLM did it, and what came of it), then the decision, the cost and where the results went.](docs/images/terminal.svg)

It covers the two standard US claim forms. A third format, the electronic X12 837 file, has a route of
its own that needs no LLM.

**Built with:** Python 3.12+ · Anthropic Claude API (Claude Opus 5.5: native PDF and image input, structured
outputs) · Pydantic v2 · pypdf, PDFium, NumPy, Pillow, ReportLab · pytest (7,000+ tests) · Ruff · GitHub
Actions CI (Linux and Windows)

**Techniques:** document AI with a multimodal LLM (vision on PDFs and page images, no separate OCR step) ·
structured outputs constrained by a JSON schema · Pydantic validation and normalization · deterministic rule
checks as guardrails · a bounded self-check loop with a blind re-read of flagged fields · independent
verification · confidence from evidence, never from the model's self-assessment · human-in-the-loop review ·
held-out evaluation with fingerprinted, replayable LLM replies

> **No real patient data.** No real claims, patient data or protected health information (PHI) were used to
> build, test or evaluate this system. Every claim was made by the generator in this repository, and the whole
> dataset, with its dev and eval split, is here for anyone to use under the CC BY 4.0 license
> ([the dataset](#the-dataset)).
>
> **Never send real patient data through this tool** unless the LLM API you use is covered by a Business
> Associate Agreement (BAA) and set up for HIPAA. This is a caution, not legal advice.

## Try it (5 minutes)

Requires Python 3.12+ and [pipx](https://pipx.pypa.io), which installs the command in an environment of its
own (or use pip in a virtual environment, as in [Install](#install)). pipx does not come with Python: install it
once, then open a new terminal ([other ways to install it](https://pipx.pypa.io/stable/how-to/install-pipx.html)):

```bash
python -m pip install --user pipx
python -m pipx ensurepath                     # puts pipx's commands on your PATH
```

No API key is needed for this:

```bash
git clone https://github.com/nabil-ettehadi/medical-claims-intake-agent.git
cd medical-claims-intake-agent
pipx install .                                # installs the command claim-intake
claim-intake data/x12/claim_0034.837          # an electronic claim, read by code: free
```

This claim goes to a person, and `outputs/claims/claim_0034/review.md` says why: a missing member ID, and a
total that does not add up. [examples/](examples/) shows five claims and the agent's output for each, from
PDFs read by the LLM to an 837 file.

A PDF, a scan or an image file costs about $0.05 to $0.45 to read. With an Anthropic API key in a `.env` file
in the current folder (one line, `ANTHROPIC_API_KEY=...`, as in [.env.example](.env.example)):

```bash
claim-intake data/pdfs/claim_0005.pdf         # a digital CMS-1500: about $0.06, once you say yes
```

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/pipeline-dark.svg">
  <img src="docs/images/pipeline-light.svg" alt="The pipeline. A paper claim (PDF, scan or fax) goes through six steps: 1 Sort, by code; 2 Read, an LLM call; 3 Check, by code; 4 Re-read, an LLM call for the boxes that look wrong, which are then checked again, for one round; 5 Verify, an LLM call for scans; 6 Decide, by code. With no doubt the claim is accepted; with any doubt a person reviews it. An electronic claim (X12 837 file) is read and checked by plain code, then goes to step 6.">
</picture>

**Architecture.** The agent is a code-orchestrated agentic workflow: the order of the steps is fixed in code,
so every run can be audited and a claim takes a bounded number of LLM calls. The LLM does the perception: it
extracts the claim (step 2), reads the boxes the checks flag once more (step 4), and on a scan makes the
independent verification reading (step 5). Steps 3 and 4 form a bounded self-check loop: validate, re-read
the flagged boxes blind, validate again, one round. Confidence comes from evidence (the checks, and whether
two independent readings agree), never from the model's own assessment, and any doubt sends the claim to a
person.

In step 5, a digital PDF is verified by code, from its text layer; only scans and faxes need the LLM. A file that
is not recognized, or a page that is neither form, also goes to a person.

| Step | What happens | Done by |
|---|---|---|
| 1. Sort | Classifies the form: compares page 1 with a reference image of each form, and checks that every later page is the same form ([forms.py](intake/forms.py)) | Code |
| 2. Read | Copies every value exactly as printed, into a fixed structure; code then converts the formats ([extractor.py](intake/extractor.py), [extractor_ub04.py](intake/extractor_ub04.py)) | LLM |
| 3. Check | 13 checks for a CMS-1500 and 21 for a UB-04: formats, required boxes, and boxes that must agree ([checks.py](intake/checks.py), [checks_ub04.py](intake/checks_ub04.py)) | Code |
| 4. Re-read | Reads each flagged box once more from a close-up (a field crop), without being told the first reading or why it was flagged; code decides which reading stands ([reread.py](intake/reread.py), [reread_ub04.py](intake/reread_ub04.py)) | LLM, then code |
| 5. Verify | Gives every value a second reading, made without seeing the first: from the PDF's text layer, or from close-ups of a scan ([verify.py](intake/verify.py), [verify_ub04.py](intake/verify_ub04.py)) | Code or LLM |
| 6. Decide | Gives each value high, medium or low confidence, and accepts the claim or sends it to a person; 2% of accepted claims, picked by a hash of the claim id, also go to a person, to keep measuring the errors nobody sees ([review.py](intake/review.py)) | Code |

Three rules shape the design:

- **The model reads, code decides, people approve.** The LLM never decides whether a claim is accepted.
- **Copy, don't fix.** If a claim is printed with a mistake, the agent records what is printed. It does not
  correct it: a mistake that a check can see sends the claim to a person.
- **The worst error is the one nobody sees**: a wrong value on an accepted claim. When in doubt, the agent
  sends the claim to a person, even if that costs some work.

The design of each part, what it measured on the development claims, and the alternatives tested and rejected
are in [docs/DESIGN.md](docs/DESIGN.md).

## Results

The final evaluation ran the whole agent on the 210 claims of the held-out eval split, with Claude Opus 5.5
and the API's `effort` parameter at `low`. The model, the input view (how the model sees a page) and the
effort were chosen on the 90 other claims (the dev split), where medium effort was no more accurate than low
(every CMS-1500 value right at both; on the UB-04, 99.98% at low and 99.94% at medium).

| Claims | Straight-through (accepted, no person) | Field-level accuracy (printed values right) | Wrong values (all caught) | Silent errors (wrong values on accepted claims) | Cost per claim | Time per claim |
|---|---:|---:|---:|---:|---:|---:|
| CMS-1500, digital (84) | 81 (96%) | 100% (5,777 of 5,777) | 0 | **0** | $0.061 | 8.0 s |
| CMS-1500, scanned or faxed (33) | 27 (82%) | 99.92% (2,480 of 2,482) | 2 | **0** | $0.175 | 19.5 s |
| UB-04, digital (56) | 50 (89%) | 100% (5,737 of 5,737) | 0 | **0** | $0.091 | 8.8 s |
| UB-04, scanned or faxed (37) | 18 (49%) | 99.76% (3,684 of 3,693) | 9 | **0** | $0.282 | 35.8 s |
| **All (210)** | **176 (84%)** | **99.94% (17,678 of 17,689)** | **11** | **0** | **$0.126** | **15.0 s** |

- **No hallucinated values.** The agent never wrote a value where the form is blank, or for a line that does
  not exist. Field-level accuracy counts the values printed on the forms.
- **34 claims went to a person.** 14 have an error printed on them that a check can see (all 14 such claims
  were found), 8 have a wrong value (one of them has both), and 13 have nothing wrong.
- **UB-04 scans have the lowest straight-through rate: 18 of 37 (49%)**, against 11 of 16 on the dev split, a
  difference that is not statistically significant (Fisher's exact test, p = 0.23). None of their 9 wrong
  values reached an accepted claim; the cost is more human review. Of the 19 sent to a person, 6 have a wrong
  value, 4 have a printed error, and 9 have nothing wrong: two readings disagreed, or the re-read had changed a
  value.
- **Zero is a measurement, not a guarantee.** With 0 silent errors on 176 accepted claims, the true rate on
  claims like these could still be as high as about 1.7% (95% confidence, by the rule of three).
- **How it was graded.** A claim that only the random audit sent to a person is graded as accepted, so the
  audit cannot hide an error. The text-layer readers are deterministic code, and their regression tests run
  them on every digital claim of the dataset, eval claims included. Every model, prompt and setting was chosen
  on the dev split.

Every claim sent to a person and every wrong value is listed in [results/final_eval.md](results/final_eval.md).
The run itself, with its 517 LLM replies and each claim's record, is in
[results/final_eval_run/](results/final_eval_run), and it can be re-run and re-graded for free
([below](#run-the-tests-and-the-evaluations)). The development measurements are in [results/](results/).

### Electronic claims (X12 837)

Most US claims travel as X12 837 files. They are already structured, so plain code reads them
([x12_reader.py](intake/x12_reader.py)), with no LLM and no cost, and they go through the same checks.

On the 837 files of the same 210 claims, all 24,419 values are right, 196 claims are accepted, and there are
no false alarms. The files carry 24 planted (injected) errors in the fields the agent reads. All 14 that a
check can see go to a person. The other 10 are coding and billing problems, such as a deleted diagnosis code
or a duplicate line, which are outside the scope of the intake: no check looks for them, on either route.

## Scope and intended use

This is a claim intake agent, for the intake step of a clearinghouse's or a health plan's claims operation.
Its job is to get the data out of a medical claim correctly, and to send the claim to a person whenever it is
not sure. It flags what its checks can see, such as a total that does not add up or a missing member ID.

- **Not a judge of coding or billing.** Whether a claim is coded and billed correctly is a separate job
  ([Future work](#future-work)).
- **Not a certified billing, claims or payment product**, and not tested on real claims: every number here
  comes from synthetic ones.
- **Not HIPAA-compliant on its own.** Whether a deployment may handle PHI depends on where it runs, and on
  agreements such as a BAA with the LLM API provider.

## The dataset

Real claims hold PHI, and HIPAA restricts who may see it and where it may go. Real claims can't be published
in a repository or sent to a model API without the right agreements, so the agent is built and measured on
**300 synthetic claims** made for it:

- 167 CMS-1500 and 133 UB-04 claims: 200 digital PDFs and 100 simulated scans and faxes, from mild to heavy
  damage. Each one also comes as an X12 837 file.
- A generator builds each claim from one of 58 clinical scenarios, with real code sets (ICD-10, CPT/HCPCS,
  revenue codes), matching diagnoses and procedures, and realistic payers and prices.
- The form is drawn from the answer key (the ground truth), so every value on the page has an exact correct
  answer.
- About 10% of the claims carry planted (injected) billing problems, such as a wrong total or a missing member
  ID.

**The whole dataset is in this repository, for anyone to use.** Every result here was measured on it: the 300
claims as PDFs ([data/pdfs](data/pdfs)) and as 837 files ([data/x12](data/x12)), their answer keys
([data/ground_truth](data/ground_truth), and [data/x12](data/x12) for the 837 files), and the split
([data/splits](data/splits)): 90 dev claims, used to build and tune the agent, and 210 held-out eval claims,
kept for the final evaluation. [data/manifest.csv](data/manifest.csv) describes each claim: its split, form,
scan or fax damage, scenario and planted problems. Another way of reading claims can be measured on the same
held-out claims and compared with the results here. The dataset is under the Creative Commons Attribution 4.0
license ([CC BY 4.0](data/LICENSE)): anyone may share and adapt it, also commercially, with credit to its
author. [data/LICENSE](data/LICENSE) says how to credit it, and [CITATION.cff](CITATION.cff) how to cite this
work.

| CMS-1500 (professional claim) | UB-04 (institutional claim) |
|---|---|
| ![CMS-1500 sample](docs/images/sample_cms1500.png) | ![UB-04 sample](docs/images/sample_ub04.png) |

Scanned (left) and faxed (right) claims, top of the page:

![A scanned and a faxed CMS-1500](docs/images/sample_scan_fax.png)

How the claims are made, what is in them and their limits: [docs/DATASET.md](docs/DATASET.md).

## Install

Requires **Python 3.12+**. The command alone, with [pipx](https://pipx.pypa.io) (to install pipx, see
[Try it](#try-it-5-minutes)):

```bash
pipx install git+https://github.com/nabil-ettehadi/medical-claims-intake-agent
```

Or a copy of the repository, with the dataset, the evaluations and the tests:

```bash
git clone https://github.com/nabil-ettehadi/medical-claims-intake-agent.git
cd medical-claims-intake-agent
python -m venv .venv
# Windows:  .venv\Scripts\activate      Git Bash:  source .venv/Scripts/activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt          # exact versions: requirements-lock.txt
pip install -e .                         # the command claim-intake
```

In a copy of the repository, `python -m intake` is the same command as `claim-intake`, and needs no
`pip install -e .`.

## Use

Give the command one claim file, or a folder of them (`incoming` below):

```bash
claim-intake data/x12/claim_0034.837          # an electronic claim: free, no API key
claim-intake data/x12 --out outputs/x12       # every claim file in a folder: 300 837 files, free (the .json
                                              # answer keys beside them are skipped)
claim-intake incoming --dry-run               # each file's format, form, route and cost: nothing is sent
claim-intake incoming                         # PDFs, scans and image files: asks before it calls the LLM
```

A PDF, a scan or an image file is read by the LLM, for about $0.05 to $0.45 a claim. That needs an Anthropic
API key: `ANTHROPIC_API_KEY` in the environment, or in a `.env` file in the folder the command runs in (copy
[.env.example](.env.example)). `.env` is git-ignored, and a key must never be committed. The command says what
each file is and which way it goes, then each step as it happens, as in the image at the top.

Each claim gets a folder in `--out` (default `outputs/claims` in the current folder): `claim.json` holds the
claim as data, with the confidence of each value and the decision, and a claim that goes to a person also gets
`review.md`, with what to check (and a close-up of each box, or for an 837 file its segments). `summary.csv` has
one row per claim of the run; a `summary.csv` the command did not write is never replaced. `--verbose` adds
which check flagged which box and each LLM call's tokens, time and cost; `--max-cost 2.00` sends no other file
once that much is spent; `--yes` does not ask; `--version` prints the version. The screen never shows a value
read from a claim.

**From Python**, the same: `run_intake` ([intake/cli.py](intake/cli.py)) takes a file or a folder, and
`process_file` ([intake/front_door.py](intake/front_door.py)) one file, with no screen:

```python
from intake.front_door import process_file
from intake.llm import get_client

result = process_file("data/x12/claim_0034.837")[0]   # an 837 file: no client needed (a batch file gives several)
print(result.decision)                                # "accept" or "review"
for item in result.review.items:                      # what a person should look at, and why
    print(item.kind, item.paths, item.reason)
print(result.claim.model_dump_json(indent=2))         # the claim as structured data

result = process_file("data/pdfs/claim_0034.pdf", get_client(), folder="outputs/review")[0]   # costs money
print(result.decision, f"${result.cost:.3f}")
```

This claim is printed with a wrong total and no member ID, so it goes to a person. A claim that goes to a
person gets a review sheet in `folder`, with a close-up of each box to check. (Give `process_file` a folder of
its own: in the command's output folder, it would replace a claim's folder with one that has no `claim.json`.)

## Run the tests and the evaluations

The tests are free and need no API key: 7,000+ of them, about 7 minutes in one process. With
[pytest-xdist](https://pypi.org/project/pytest-xdist/) installed, `-n auto` runs them on every core, as the CI
does:

```bash
python -m pytest -q
python -m pytest -q -n auto              # after: pip install pytest-xdist
ruff check .                             # the lint check the CI runs (after: pip install ruff==0.17.8)
```

Windows is the reference platform: the dataset and every measurement were made there. The tests that pin page
images run on Windows only ([tests/pictures.py](tests/pictures.py)), because the PDFs do not embed their
standard fonts and other systems render them with other fonts ([Limitations](#limitations)). On Linux and
macOS, pytest skips them (`-rs` says why), and the CI runs the rest of the suite on Linux too.

The scripts in `evals/` measure each part on the dev claims, and `evals/final_eval.py` runs the final
evaluation. The commands that call the API say so in the script's description. The LLM replies of the
development runs are not in the repository, so the measurements of the checks, the re-read and the review need
the model-selection runs first (about $48 for all of them), and the re-read and the review make calls of their
own (about $8 more).

The final evaluation's own run is in [results/final_eval_run/](results/final_eval_run): its settings, its 517
LLM replies and each claim's record. A new run that starts from those replies gets each reply back for free,
so it takes the whole agent through the 210 eval claims again and grades it at no cost: its report matches
[results/final_eval.md](results/final_eval.md), apart from the setup line (the commit and the dates, and a note
that the run started from saved replies) and the time per claim, which only a run that pays for its replies
measures. A reply is used again only for the same request: the same settings, prompts and answer schema, the
same PDF bytes and the same image pixels. On Windows, every request is the same; elsewhere, the requests that
carry page images of a digital claim can differ, and those claims would need the API. With the settings below,
a request that has no saved reply fails instead of reaching the API, so the run cannot cost money:

```bash
python -m evals.x12_run_dev              # the 837 route on the dev claims (free)
ANTHROPIC_API_KEY=unused ANTHROPIC_BASE_URL=http://127.0.0.1:9 \
  python -m evals.final_eval run --replies-from results/final_eval_run   # the final run again, from its replies (free)
python -m evals.final_eval report        # writes results/final_eval.md (free, after the run)
```

A new evaluation, with new LLM calls, is `python -m evals.final_eval run` (about $26).

## Repository layout

```
intake/                     <- the agent
  front_door.py             <- start here: any claim file in, one checked result per claim out
  cli.py, __main__.py       <- the command (claim-intake, or python -m intake): files through the front door
  pipeline.py               <- the six steps for one claim
  forms.py                  <- 1. sort
  extractor*.py             <- 2. read (with raw_schema*.py, normalize*.py and schema*.py)
  checks*.py                <- 3. check
  reread*.py, crops.py      <- 4. re-read, from close-ups (form_layout*.py: where each box is)
  verify*.py                <- 5. verify
  review.py                 <- 6. decide
  x12_reader.py             <- the reader of X12 837 files
  config.py, llm.py         <- the model, its settings and prices; the API client
evals/                      <- the measurements, listed in evals/__init__.py: never imported by the agent
  input_views.py            <- the three input views of a claim, saved to compare them (no API)
  compare_views.py          <- the same questions about a claim, asked with each view
  schema_check*.py          <- the output schema against the answer keys (no API except the UB-04 probe)
  extract_one*.py           <- one claim extracted and compared with its answer key
  model_selection*.py       <- the choice of model, input view and effort, on the dev claims
  checks_eval*.py           <- the rule checks, on the dev claims (no API)
  reread_eval*.py           <- the blind re-read of flagged boxes, on the dev claims
  review_eval*.py           <- confidence and human review, on the dev claims
  form_detection.py         <- the form classification, on the dev claims and other pages (no API)
  x12_run_dev.py            <- the 837 route, on the dev claims (no API)
  evaluate.py               <- the scorer
  final_eval.py             <- the final evaluation, on the held-out eval claims
results/                    <- every measurement, as a report
  final_eval_run/           <- the final evaluation's run: its settings, LLM replies and claim records
examples/                   <- five claims, and the agent's output for each
docs/
  DESIGN.md                 <- how each part of the agent works, what it measured, and the alternatives rejected
  DATASET.md                <- how the claims are made, and what is in them
  SCHEMA.md                 <- the answer keys, field by field
  X12_837_MAPPING.md        <- where each box goes in an 837 file
  images/                   <- the images of this page, and the scripts that draw the diagram and the screen
data/                       <- the 300 claims (PDF and 837), their answer keys and the dev/eval split (CC BY 4.0)
generator/, config.toml     <- the code and settings that make the claims
tests/                      <- tests of the agent, the dataset and the evaluations (no API calls)
tools/render_previews.py    <- PDF pages to PNG, for a quick look
pyproject.toml              <- the installable command, claim-intake
.github/                    <- the tests on Linux and Windows, run at every push to main and every pull request
                               (CI), and the issue forms
```

Files with `_ub04` in the name are the UB-04 version of a module. The others are for the CMS-1500 or for both.

## Limitations

- **Measured on synthetic claims only.** The scans and faxes are simulated, with no handwriting, stamps or
  folds. Real claims would need their own evaluation, and an agreement with the API provider that covers PHI.
- **Layout calibrated to this dataset's renderings.** The text-layer reading and the close-ups rely on box
  positions measured on this dataset's drawing of the two forms, so claims printed by other software would need
  their own calibration. Where the layout does not fit, the agent fails closed: a value the second reading does
  not confirm sends the claim to a person, and a PDF whose text layer holds no values typed in Courier, this
  dataset's typeface (another program's PDF, or a scan made searchable), gets no second reading and goes to a
  person with every value to check. A secured (encrypted) PDF goes to a person unread.
- **Core boxes only**: who the patient, insured, payer and providers are, the diagnoses, procedures, service
  lines and amounts. The other boxes of the forms are not read.
- **A corrected or void CMS-1500 reads like a new claim.** Box 22 (the resubmission code and the original
  claim's number) is not read, and an 837P file's claim frequency code (CLM05-3) and original claim number
  (`REF*F8`) are not kept. On a UB-04 the type of bill (FL4) still says so, but FL64 (the original claim's
  number) is not read.
- **One claim per PDF.** A PDF that holds two claims of the same form, one after the other, is read as one
  claim of several pages.
- **A claim's own text reaches the LLM.** Words printed on a claim that read like instructions (prompt
  injection) could change a reading. The checks still apply, and a digital PDF is verified by code from its text
  layer, but on a scan both readings come from the LLM.
- **Correlated errors.** The two readings can make the same mistake when the ink itself misleads, and if no
  check catches it, the wrong value is accepted. It did not happen in the final evaluation, but it can.
- **Letter-size pages only.** An image file with another page shape goes to a person, but the page size of a
  PDF is not checked.
- **Reference platform: Windows.** The PDFs use the standard fonts Helvetica and Courier without embedding them,
  and PDFium renders them with the fonts the system has. So on Linux and macOS, the page images of a digital
  claim (a UB-04 is read from them, and the close-ups are cut from them) differ slightly from the measured ones,
  and the results there were not measured.

## Future work

- **Claim Scrubber Agent**: finds problems before the claim is submitted, such as wrong codes, duplicate
  lines and services that do not match the diagnosis.
- **Claims Copilot**: answers questions about a claim with the intake, the scrubber and a code-lookup tool,
  cites the box each answer comes from, and says "not on this form" instead of guessing.

## License, citation and contributing

The repository is under the MIT license ([LICENSE](LICENSE)), except the dataset in [data/](data), which is
under the Creative Commons Attribution 4.0 license ([data/LICENSE](data/LICENSE)). [CITATION.cff](CITATION.cff)
says how to cite this work, and [CONTRIBUTING.md](CONTRIBUTING.md) how to report a problem or propose a change.
Never put real claim data in an issue, and report a security problem privately ([SECURITY.md](SECURITY.md)).
