# Synthetic US Medical Claims Dataset (CMS-1500 & UB-04)

A reproducible generator and a ready-made dataset of **200 synthetic, realistic US medical
insurance claims** as text-based PDFs, each with a JSON answer key. It is built for developing
and evaluating **document-extraction / agentic AI systems** on the kind of documents that health
insurers and hospital revenue-cycle teams process every day.

> **All data is synthetic.** No real patients, no protected health information (PHI). Names,
> addresses, member IDs, NPIs and tax IDs are randomly generated. NPIs pass the official
> check-digit rule but are not meant to belong to any real provider. Phone numbers use the
> 555-01xx range reserved for fiction. Payer *names* are real organizations, used for realism only.
> Their claim addresses and most IDs are made up.

| CMS-1500 (professional claim) | UB-04 (institutional claim) |
|---|---|
| ![CMS-1500 sample](docs/images/sample_cms1500.png) | ![UB-04 sample](docs/images/sample_ub04.png) |

**Roadmap:** three agentic AI projects will be built on this dataset (claim intake, claim
scrubbing, claims Q&A). See **[docs/PROJECTS.md](docs/PROJECTS.md)**.

---

## Dataset at a glance

| | CMS-1500 | UB-04 | Total |
|---|---:|---:|---:|
| Documents | 120 | 80 | **200** |
| Dev / eval split | 36 / 84 | 24 / 56 | **60 / 140** |
| Settings | physician offices, urgent care, telehealth, labs, hospital-based physicians | 50 inpatient stays, 30 outpatient (ED, imaging, endoscopy, chemo, observation, PT, dialysis, lab) | all 58 scenario templates used |
| Payers: Medicare / Medicare Advantage / Medicaid / Commercial / TRICARE | 29 / 17 / 24 / 45 / 5 | 19 / 11 / 16 / 31 / 3 | 66 distinct payer names |
| Difficulty: easy / moderate / hard | 48 / 54 / 18 | 32 / 36 / 12 | |
| Multi-page claims | 18 | 8 | 26 |
| With secondary insurance | 13 | 10 | 23 |
| With planted billing problems | 12 docs (14 problems) | 8 docs (10 problems) | 20 docs (10%), all 19 problem types |

**What makes it realistic**
- **Real, current code sets:** ICD-10-CM diagnoses, ICD-10-PCS inpatient procedures, CPT/HCPCS with
  modifiers (25, 26, 33, 59, 95, GP, PT, QW, SL, JA, JW/JZ, RT/LT, ESRD G/V modifiers), NUBC revenue codes,
  type-of-bill codes, place-of-service codes, present-on-admission indicators, MS-DRGs,
  value/occurrence/condition codes and **NDCs verified against the FDA NDC Directory, DailyMed and
  the CMS NDC-HCPCS crosswalk** (December 2026).
- **Clinically coherent claims:** each claim comes from a scenario template (e.g. *type 2 diabetes
  follow-up*, *well-child visit with vaccines*, *elective total knee replacement*, *monthly dialysis*),
  so diagnoses, procedures, laterality, units, ages, sex and payer all fit together.
- **ICD-10-CM coding conventions:** combination codes (diabetes + CKD -> E11.22, hypertension +
  CKD -> I12.x, + heart failure -> I11.0 / I13.0), Excludes1 pairs, no symptom codes alongside the
  definitive diagnosis, severe sepsis only with organ dysfunction, POA-exempt codes left blank.
- **Realistic scheduling and coverage:** office visits, elective admissions and therapy on business
  days (no weekends or US federal holidays); dialysis three times a week for a calendar month;
  coordination of benefits (own plan before a spouse's, the birthday rule for children); the same
  hospital or practice always has the same NPI, tax ID and address.
- **Real-world form conventions:**
  - ICD-10 codes printed without decimal points; dollars and cents in separate columns.
  - Medicare-primary claims leave box 4 blank and print `NONE` in box 11; Medigap crossovers print
    `SAME` and the COBA ID in item 9; dual eligibles carry `MCD` + Medicaid ID in box 10d.
  - Multi-page claims carry totals on the last page only.
  - EPSDT indicator, Vaccines-for-Children (SL, $0.00) vaccine lines, CLIA numbers for lab tests.
  - UB-04 revenue codes in ascending order; corrected claims (TOB xx7) with a claim-change reason code.
  - Prior authorizations, NDC drug lines, and admission and discharge hours.
- **Realistic payer mix:** Original Medicare (with the right regional contractor, the MAC, for each
  state, and Part A vs Part B), Medicare Advantage, state Medicaid programs and Medicaid managed-care
  plans, commercial insurers (UnitedHealthcare, Aetna, Cigna, local BCBS plans, marketplace plans) and TRICARE.
- **Planted problems** like those a claims-review team catches: wrong totals, deleted or non-billable ICD-10
  codes, bad NPI check digits, missing member IDs, duplicate lines, laterality conflicts,
  room-days vs length-of-stay mismatches, missing DRGs and more.

---

## Quick start

Requires **Python 3.11+**.

```bash
git clone <this repo>
cd Insurance_billing_project
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt          # exact versions: requirements-lock.txt
```

The dataset is already committed in `data/`. To regenerate it:

```bash
python -m generator build                # builds data/ from config.toml (about 2 s)
python -m pytest -q                      # 2,000+ checks, incl. byte-for-byte reproducibility
```

Change the dev/eval split without touching any document:

```bash
python -m generator split --n-dev 80 --seed 3   # or edit [split] in config.toml and run `split`
```

Render pages to PNG for a quick look (written to the git-ignored `previews/`):

```bash
python tools/render_previews.py claim_0001 claim_0002
```

---

## Repository layout

```
config.toml                 <- every knob: counts, seeds, difficulty mix, payer mix, error rate, split
generator/
  __main__.py               <- CLI: `python -m generator build | split`
  dataset.py                <- plans quotas, builds every claim, writes PDFs/JSON/manifest
  builder.py                <- turns a scenario into a structured claim (the answer key)
  issues.py                 <- plants realistic billing problems and records them
  split.py                  <- stratified dev/eval split
  identity.py               <- synthetic people, addresses, providers, NPIs (Luhn), EINs
  reference/
    codes.py                <- ICD-10-CM/PCS, CPT/HCPCS, revenue, POS, modifiers, NDCs, charges
    scenarios.py            <- 58 clinical scenario templates (professional, inpatient, outpatient)
    payers.py               <- payer catalog, member-ID formats, secondary-coverage rules
    geography.py            <- cities/ZIPs, Medicare MAC per state, Medicaid programs & plans
  render/
    cms1500.py, ub04.py     <- draw the official form layouts (reportlab)
    common.py               <- drawing + print-formatting helpers
tests/test_dataset.py       <- PDF-vs-answer-key (two-way), coding-rule, consistency and reproducibility tests
tools/render_previews.py    <- PDF -> PNG previews
docs/SCHEMA.md              <- answer-key schema, box/FL mapping, X12 837 mapping, issue types
docs/PROJECTS.md            <- the three agent projects built on this dataset
data/
  pdfs/claim_0001.pdf ...   <- the documents (selectable text, no OCR needed)
  ground_truth/claim_0001.json ...
  manifest.csv              <- one row per document: split, form, scenario, payer, difficulty, issues ...
  splits/dev.txt, eval.txt
```

## Answer keys

Each `data/ground_truth/claim_XXXX.json` has:

- **`fields`**: every value printed on the form, normalized (ISO dates, dotted ICD-10 codes, numbers
  for money, structured names). This is what an extraction agent should output.
- **`metadata`**: what is *not* on the form: scenario, difficulty, payer category, descriptions of
  every printed code and **`planted_issues`** (location, `field_path` into `fields`, printed value,
  correct value, explanation).

Full field reference, form-box mapping and X12 837P/837I mapping: **[docs/SCHEMA.md](docs/SCHEMA.md)**.

Suggested evaluation: compare an agent's JSON output to `fields` field-by-field (exact match after
normalization for codes, IDs and dates; numeric tolerance for money). Report accuracy per field group
(patient, payer, diagnoses, service lines, totals) and per difficulty. Separately, measure how many
`planted_issues` the agent flags.

## Configuration and reproducibility

Everything is driven by `config.toml`: document counts, the service-date window, difficulty mix,
payer mix, planted-issue rate and the split. The same config always produces **byte-identical**
files, including the manifest and split files (tested). Changing counts or mixes re-plans the
dataset, so commit the version you evaluate on. `config.toml` is validated before a build.

## Limitations (by design or scope)

- Code tables are a curated subset (~120 ICD-10-CM, 14 ICD-10-PCS, ~115 CPT/HCPCS, 57 revenue codes), not
  full code sets. Descriptions are paraphrased, not official CPT descriptors.
- MS-DRGs come from a simplified CC/MCC rule (with per-scenario CC exclusions), not a certified
  grouper. Charges are plausible chargemaster prices, not any real provider's.
- Vaccine choices follow a simplified ACIP schedule by age; NCCI edits are modeled only for the
  code pairs that appear (e.g. 97140 + 97530 -> modifier 59).
- UB-04 FL51 (health plan ID) is filled for commercial and Medicare Advantage payers only, and
  FL57 (other provider ID) is left blank.
- PDFs are clean, digitally generated forms. There are no scans, faxes, skew or handwriting (an OCR layer
  could be added later by rasterizing and degrading the PDFs).
- Forms are faithful re-drawings of the CMS-1500 (02/12) and UB-04 layouts, not the official
  printed stock.

## Version history

- **1.1.0**: full data-quality review by independent reviewers (form layout, CMS-1500 and UB-04
  billing conventions, medical coding, data audit, code review) and NDC verification. Fixed:
  ICD-10-CM combination codes and Excludes1 pairs, DRG numbers and CC/MCC flags, POA flags,
  vaccine schedules, NDCs and NDC quantities, coordination of benefits, Medicare/Medigap/Medicaid
  box rules, ESRD and repetitive billing, revenue-code order, corrected-claim codes, weekend and
  holiday visits, provider identities, planted-issue bookkeeping and several layout collisions.
  Added two-way PDF-vs-answer-key tests and coding-rule tests. A second independent audit of the
  regenerated data then led to further fixes: severe-sepsis POA, uncomplicated-delivery length of
  stay, discharge status vs SNF/IRF rules, credential-specific provider taxonomies, Medicare JW/JZ
  drug-waste modifiers, CLIA state codes, no copays on preventive visits.
- **1.0.0**: first release.

## References

- NUCC 1500 Claim Form Reference Instruction Manual: https://www.nucc.org
- NUBC UB-04 / CMS-1450 data specifications: https://www.nubc.org
- CMS ICD-10, HCPCS and Medicare claims-processing manuals: https://www.cms.gov
