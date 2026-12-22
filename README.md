# Claim Intake Agent for US Medical Claims (CMS-1500 and UB-04)

[![tests](https://github.com/nabil-ettehadi/medical-claims-intake-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/nabil-ettehadi/medical-claims-intake-agent/actions/workflows/tests.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![Code license: MIT](https://img.shields.io/badge/code%20license-MIT-green)](LICENSE)
[![Data license: CC BY 4.0](https://img.shields.io/badge/data%20license-CC%20BY%204.0-lightgrey)](data/LICENSE)

Many US medical claims still arrive on paper: PDFs, scans, faxes and pictures of the two standard claim forms.
Before a claim can be paid, every box on it must become data, and a misread member ID, code or amount can get
the claim rejected or paid wrong.

This agent does that reading. An LLM model reads the form. Code checks every value, has doubtful boxes read
again, and compares the result with a second reading made without seeing the first. A claim is accepted only
when every value holds up. Otherwise it goes to a person, with a short list of what to look at.

**On 210 held-out synthetic claims, it accepted 176 (84%) with no wrong value on any of them. All 11 wrong
values left in its output were on claims it sent to a person. A claim took 15 seconds and cost $0.13 on
average.**

![The command on two claims, with the costs and times of a real run. For each claim, its format and route, then each step (whether code or the LLM model did it, and what came of it), then the decision, the cost and where the results went.](docs/images/terminal.svg)

It covers the two standard US claim forms. A third format, the electronic X12 837 file, has a route of
its own that needs no LLM model.

> **No real patient data.** No real claims, patient data or protected health information (PHI) were used to
> build, test or evaluate this system. Every claim was made by the generator in this repository, and the whole
> dataset, with its dev and eval split, is here for anyone to use under the CC BY 4.0 license
> ([the dataset](#the-dataset)).
>
> **Never send real patient data through this tool** unless the LLM API you use is covered by a Business
> Associate Agreement (BAA) and set up for HIPAA. This is a caution, not legal advice.

## Try it (5 minutes)

Requires Python 3.12+ and [pipx](https://pipx.pypa.io) (or see [Install](#install)). No API key is needed for
this:

```bash
git clone https://github.com/nabil-ettehadi/medical-claims-intake-agent.git
cd medical-claims-intake-agent
pipx install .                                # installs the command claim-intake
claim-intake data/x12/claim_0034.837          # an electronic claim, read by code: free
```

This claim goes to a person, and `outputs/claims/claim_0034/review.md` says why: a missing member ID, and a
total that does not add up. [examples/](examples/) shows five claims and what the agent made of them, from
PDFs read by the LLM model to an 837 file.

A PDF, a scan or a picture costs about $0.05 to $0.45 to read. With an Anthropic API key in a `.env` file in
the current folder (one line, `ANTHROPIC_API_KEY=...`, as in [.env.example](.env.example)):

```bash
claim-intake data/pdfs/claim_0005.pdf         # a digital CMS-1500: about $0.06, once you say yes
```

## What it is not

- **Not a certified billing, claims or payment product**, and not tested on real claims: every number here
  comes from synthetic ones.
- **Not a judge of coding or billing.** It gets the data out of a claim; whether the claim is coded and billed
  correctly is a separate job ([Future work](#future-work)).
- **Not HIPAA compliance by itself.** Whether a deployment may handle PHI depends on where it runs, and on
  agreements such as a BAA with the LLM API provider.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/pipeline-dark.svg">
  <img src="docs/images/pipeline-light.svg" alt="The pipeline. A paper claim (PDF, scan or fax) goes through six steps: 1 Sort, by code; 2 Read, an LLM call; 3 Check, by code; 4 Re-read, an LLM call for the boxes that look wrong, which are then checked again, for one round; 5 Verify, an LLM call for scans; 6 Decide, by code. With no doubt the claim is accepted; with any doubt a person reviews it. An electronic claim (X12 837 file) is read and checked by plain code, then goes to step 6.">
</picture>

In step 5, a digital PDF is verified by code, from its text layer; only scans and faxes need the LLM model. A file that
is not recognized, or a page that is neither form, also goes to a person.

| Step | What happens | Done by |
|---|---|---|
| 1. Sort | Compares page 1 with a reference picture of each form, and checks that every later page is the same form ([forms.py](intake/forms.py)) | Code |
| 2. Read | Copies every value exactly as printed, into a fixed structure; code then converts the formats ([extractor.py](intake/extractor.py), [extractor_ub04.py](intake/extractor_ub04.py)) | LLM model |
| 3. Check | 13 checks for a CMS-1500 and 21 for a UB-04: formats, required boxes, and boxes that must agree ([checks.py](intake/checks.py), [checks_ub04.py](intake/checks_ub04.py)) | Code |
| 4. Re-read | Reads each flagged box once more from a close-up, without being told the first reading or why it was flagged; code decides which reading stands ([reread.py](intake/reread.py), [reread_ub04.py](intake/reread_ub04.py)) | LLM model, then code |
| 5. Verify | Gives every value a second reading, made without seeing the first: from the PDF's text layer, or from close-ups of a scan ([verify.py](intake/verify.py), [verify_ub04.py](intake/verify_ub04.py)) | Code or LLM model |
| 6. Decide | Gives each value high, medium or low confidence, and accepts the claim or sends it to a person; 2% of accepted claims, picked by a hash of the claim id, also go to a person, to keep measuring the errors nobody sees ([review.py](intake/review.py)) | Code |

Three rules shape the design:

- **The model reads, code decides, people approve.** The LLM model never decides whether a claim is accepted.
- **Copy, don't fix.** If a claim is printed with a mistake, the agent records what is printed. It does not
  correct it: a mistake that a check can see sends the claim to a person.
- **The worst error is the one nobody sees**: a wrong value on an accepted claim. When in doubt, the agent
  sends the claim to a person, even if that costs some work.

**Scope.** This is a claim intake agent: its job is to get the data out of a medical claim correctly. It
flags what its checks can see, such as a total that does not add up or a missing member ID. Judging whether
a claim is coded and billed correctly is a separate job (see [Future work](#future-work)).

The design of each part, what it measured on the development claims, and what did not work are in
[docs/DESIGN.md](docs/DESIGN.md).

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

Requires **Python 3.12+**. The command alone, with [pipx](https://pipx.pypa.io):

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
claim-intake incoming                         # PDFs, scans and pictures: asks before it calls the LLM model
```

A PDF, a scan or a picture is read by the LLM model, for about $0.05 to $0.45 a claim. That needs an Anthropic
API key: `ANTHROPIC_API_KEY` in the environment, or in a `.env` file in the folder the command runs in (copy
[.env.example](.env.example)). `.env` is git-ignored, and a key must never be committed. The command says what
each file is and which way it goes, then each step as it happens, as in the picture at the top.

Each claim gets a folder in `--out` (default `outputs/claims` in the current folder): `claim.json` holds the
claim as data, with the confidence of each value and the decision, and a claim that goes to a person also gets
`review.md`, with what to check (and a close-up of each box, or for an 837 file its segments). `summary.csv` has
one row per claim of the run; a `summary.csv` the command did not write is never replaced. `--verbose` adds
which check flagged which box and each LLM call's tokens, time and cost; `--max-cost 2.00` sends no other file
once that much is spent; `--yes` does not ask. The screen never shows a value read from a claim.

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
```

The dataset and every measurement were made on Windows, so the tests that pin their page pictures run on
Windows only ([tests/pictures.py](tests/pictures.py)). On Linux and macOS, pytest skips them (`-rs` says why).

The `evals/step*.py` scripts build and measure each part on the dev claims, and `evals/final_eval.py` runs
the final evaluation. The commands that call the API say so in the script's description. The replies of the
LLM model are not in the repository, so steps 5 to 7 need the Step 4 runs first (about $48 for all of them),
and steps 6 and 7 make calls of their own (about $8 more). The final evaluation costs about $26 and does not
need them:

```bash
python -m evals.x12_run_dev              # the 837 route on the dev claims (free)
python -m evals.final_eval run           # the whole agent on the eval claims (COSTS MONEY)
python -m evals.final_eval report        # writes results/final_eval.md (free, after the run)
```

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
evals/                      <- the measurements: never imported by the agent
  evaluate.py, step*.py     <- the scorer, and one script per development step
  final_eval.py             <- the final evaluation
results/                    <- every measurement, as a report
examples/                   <- five claims, and what the agent made of them
docs/
  DESIGN.md                 <- how each part of the agent works, what it measured, and what did not work
  DATASET.md                <- how the claims are made, and what is in them
  SCHEMA.md                 <- the answer keys, field by field
  X12_837_MAPPING.md        <- where each box goes in an 837 file
  images/                   <- the pictures of this page, and the scripts that draw the diagram and the screen
data/                       <- the 300 claims (PDF and 837), their answer keys and the dev/eval split (CC BY 4.0)
generator/, config.toml     <- the code and settings that make the claims
tests/                      <- tests of the agent, the dataset and the evaluations (no API calls)
tools/render_previews.py    <- PDF pages to PNG, for a quick look
pyproject.toml              <- the installable command, claim-intake
.github/                    <- the tests on Linux and Windows, run at every push to main and every pull request
                               (CI), and the issue forms
```

Files with `_ub04` in the name are the UB-04 version of a step. The others are for the CMS-1500 or for both.

## Limitations

- **Measured on synthetic claims only.** The scans and faxes are simulated, with no handwriting, stamps or
  folds. Real claims would need their own evaluation, and an agreement with the API provider that covers PHI.
- **The box positions fit this dataset's drawing of the two forms.** The text-layer readings and the close-ups
  depend on them, so claims printed by other software would need checking first. A PDF whose text layer holds
  nothing typed in Courier, the typeface of this dataset's values (another program's PDF, or a scan made
  searchable), gets no second reading and goes to a person with every value to check. A secured (encrypted) PDF
  goes to a person unread.
- **Core boxes only**: who the patient, insured, payer and providers are, the diagnoses, procedures, service
  lines and amounts. The other boxes of the forms are not read.
- **A corrected or void CMS-1500 reads like a new claim.** Box 22 (the resubmission code and the original
  claim's number) is not read, and an 837P file's claim frequency code (CLM05-3) and original claim number
  (`REF*F8`) are not kept. On a UB-04 the type of bill (FL4) still says so, but FL64 (the original claim's
  number) is not read.
- **One claim per PDF.** A PDF that holds two claims of the same form, one after the other, is read as one
  claim of several pages.
- **A claim's own text reaches the LLM model.** Words printed on a claim that read like instructions (prompt
  injection) could change a reading. The checks still apply, and a digital PDF is verified by code from its text
  layer, but on a scan both readings come from the LLM model.
- **Two readings can share a misread.** If both are wrong in the same way and no check fails, a wrong value
  would be accepted. It did not happen in the final evaluation, but it can.
- **Letter-size pages only.** A picture file with another page shape goes to a person, but the page size of a
  PDF is not checked.
- **Measured on Windows.** The PDFs use the standard fonts Helvetica and Courier without embedding them, and
  PDFium, which draws the page pictures, draws them with the fonts the system has. So on Linux and macOS, the
  pictures of a digital claim (a UB-04 is read from them, and the close-ups are cut from them) differ slightly
  from the measured ones, and the results there were not measured.

## Future work

- **Claim Scrubber Agent**: finds problems before the claim is submitted, such as wrong codes, duplicate
  lines and services that do not match the diagnosis.
- **Claims Copilot**: answers any question about a claim.

## License, citation and contributing

The repository is under the MIT license ([LICENSE](LICENSE)), except the dataset in [data/](data), which is
under the Creative Commons Attribution 4.0 license ([data/LICENSE](data/LICENSE)). [CITATION.cff](CITATION.cff)
says how to cite this work, and [CONTRIBUTING.md](CONTRIBUTING.md) how to report a problem or propose a change.
Never put real claim data in an issue, and report a security problem privately ([SECURITY.md](SECURITY.md)).
