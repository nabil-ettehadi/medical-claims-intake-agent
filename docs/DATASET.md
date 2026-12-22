# The dataset: 300 synthetic US medical claims

The claims the [Claim Intake Agent](../README.md) is built and measured on: 167 CMS-1500 (professional)
and 133 UB-04 (institutional) claims, each with a JSON answer key. 200 are digital PDFs and 100 are
scanned or faxed copies that are images only, as paper claims arrive in practice. Every claim also comes
as an electronic **X12 837** file (837P or 837I), the HIPAA standard format, with its own answer key.

**Why synthetic.** Real claims hold protected health information (PHI). HIPAA restricts who may see it
and where it may go, so real claims cannot be published in a repository or sent to a model API without
the right agreements. Synthetic claims can be shared, and their answer keys are exact.

> **All data is synthetic.** No real claims, patient data or protected health information (PHI) were
> used to build, test or evaluate this system. Every claim was made by the generator in this repository.
> Names, addresses, member IDs, NPIs and tax IDs are randomly generated. NPIs pass the official
> check-digit rule but are not meant to belong to any real provider. Phone numbers use the
> 555-01xx range reserved for fiction. Payer *names* are real organizations, used for realism only.
> Their claim addresses and most IDs are made up.
>
> **Never send real patient data through the agent** unless the LLM API you use is covered by a Business
> Associate Agreement (BAA) and set up for HIPAA. This is a caution, not legal advice.

**License.** The dataset, every file in [data/](../data), is under the Creative Commons Attribution 4.0
license (CC BY 4.0): anyone may share and adapt it, also commercially, with credit to its author.
[data/LICENSE](../data/LICENSE) holds the license and says how to credit the dataset. The generator that
builds it is code, under the repository's MIT license ([LICENSE](../LICENSE)).

| CMS-1500 (professional claim) | UB-04 (institutional claim) |
|---|---|
| ![CMS-1500 sample](images/sample_cms1500.png) | ![UB-04 sample](images/sample_ub04.png) |

Scanned (left) and faxed (right) claims, top of the page:

![A scanned and a faxed CMS-1500](images/sample_scan_fax.png)

## How it is made

A generator ([generator/](../generator/)) makes every claim in the same order:

1. **Scenario.** One of 58 clinical scenario templates (an office visit, a knee replacement, a month of
   dialysis, ...) sets the diagnoses, procedures, ages, places and units that fit together.
2. **Claim.** The builder adds a synthetic patient, provider and payer, and turns it all into a
   structured claim. This is the answer key.
3. **Planted problems.** About 10% of the claims get one or two billing problems, recorded in the key.
4. **Form.** The CMS-1500 or UB-04 is drawn from the answer key, so the key is exact.
5. **Scan or fax.** A third of the claims go through a scanner or fax model and become image-only PDFs.
6. **837 file.** The same claim is written as an X12 837 file, with its own answer key.
7. **Split.** The claims are divided into a dev split (90) and a held-out eval split (210), balanced by
   form, payer type, difficulty and planted problems. Scans and faxes are also balanced by severity.

## At a glance

| | CMS-1500 | UB-04 | Total |
|---|---:|---:|---:|
| Documents | 167 | 133 | **300** |
| Digital PDFs (text layer) | 120 | 80 | 200 |
| Scanned or faxed (images only) | 47 | 53 | 100 |
| Dev / eval split | 50 / 117 | 40 / 93 | **90 / 210** |
| Scanned or faxed share, dev / eval | 28% / 28% | 40% / 40% | |
| Scans / faxes, mild-moderate-heavy | 8-9-6 / 8-10-6 | 9-11-7 / 9-10-7 | 17-20-13 / 17-20-13 |
| Settings | physician offices, urgent care, telehealth, labs, hospital-based physicians | 79 inpatient stays, 54 outpatient (ED, imaging, endoscopy, chemo, observation, PT, dialysis, lab) | all 58 scenario templates used |
| Payers: Medicare / Medicare Advantage / Medicaid / Commercial / TRICARE | 40 / 24 / 33 / 63 / 7 | 32 / 18 / 27 / 51 / 5 | 75 distinct payer names |
| Difficulty: easy / moderate / hard | 67 / 75 / 25 | 53 / 60 / 20 | |
| Multi-page claims | 26 | 17 | 43 |
| With secondary insurance | 19 | 15 | 34 |
| With planted billing problems | 17 docs (19 problems) | 13 docs (15 problems) | 30 docs (10%), all 13 problem types |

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
- **Scanned and faxed copies:** a third of the claims are image-only PDFs with no text layer.
  Scans are grayscale at 150-200 dpi with JPEG compression, lens blur, sensor noise, uneven
  lighting, faded toner, skew and shift. Faxes are black and white at 204 x 196 dpi ("fine") or
  204 x 98 dpi ("standard"), with speckle, broken strokes, noisy scan lines and the sending
  machine's header line. Each comes at three severities; even "heavy" is meant to keep
  every value legible.
- **Planted problems** like those a claims-review team catches: wrong totals, deleted or non-billable ICD-10
  codes, bad NPI check digits, missing member IDs, duplicate lines, laterality conflicts,
  room-days vs length-of-stay mismatches, missing DRGs and more.

## Build it again

The dataset is already committed in `data/`. After the setup of a copy of the repository in the
[README](../README.md#install):

```bash
python -m generator build                               # builds data/ from config.toml (about 40 s, mostly the scans)
python -m pytest -q tests/test_dataset.py tests/test_x12_837.py   # about 4,900 checks, incl. byte-for-byte reproducibility
```

Windows is the reference platform: the dataset was made there, and the rebuild is byte-for-byte on it. The
scans and faxes are drawn from the digital PDFs by PDFium, with the fonts the system has (the PDFs do not embed
theirs), so on Linux or macOS they come out slightly different. Every other file comes out the same on Linux
too: the CI checks it.

Change the dev/eval split without touching any document:

```bash
python -m generator split --n-dev 80 --seed 3   # or edit [split] in config.toml and run `split`
```

`--n-dev` sets the number of digital dev documents. Scanned and faxed documents are split by the
exact dev counts in `[scanned]`, so that dev and eval get the same scanned share.

Render pages to PNG for a quick look (written to the git-ignored `previews/`):

```bash
python tools/render_previews.py claim_0001 claim_0002
```

## Files

```
config.toml                 <- every knob: counts, seeds, difficulty mix, payer mix, error rate, split, scans
generator/
  __main__.py               <- CLI: `python -m generator build | split`
  dataset.py                <- plans quotas, builds every claim, writes PDFs/JSON/manifest
  builder.py                <- turns a scenario into a structured claim (the answer key)
  issues.py                 <- plants realistic billing problems and records them
  split.py                  <- stratified dev/eval split (digital and scanned documents separately)
  other_pages.py            <- pages that are not claim forms, to test the agent's form detector (not in data/)
  page_changes.py           <- ways a page can arrive (stamped, shifted, shrunk, ...), for the same test
  identity.py               <- synthetic people, addresses, providers, NPIs (Luhn), EINs
  reference/
    codes.py                <- ICD-10-CM/PCS, CPT/HCPCS, revenue, POS, modifiers, NDCs, charges
    scenarios.py            <- 58 clinical scenario templates (professional, inpatient, outpatient)
    payers.py               <- payer catalog, member-ID formats, secondary-coverage rules
    geography.py            <- cities/ZIPs, Medicare MAC per state, Medicaid programs & plans
  render/
    cms1500.py, ub04.py     <- draw the official form layouts (reportlab)
    common.py               <- drawing + print-formatting helpers
    scan.py                 <- scanner and fax models: clean PDF -> image-only PDF
    x12_837.py              <- the electronic version: an X12 837P / 837I file and its answer key
tests/test_dataset.py       <- PDF-vs-answer-key (two-way), coding-rule, consistency and reproducibility tests
tests/test_x12_837.py       <- 837 files: X12 validation (pyx12), answer-key differences, envelope
tools/render_previews.py    <- PDF -> PNG previews
docs/SCHEMA.md              <- answer-key schema, box/FL mapping, X12 837 mapping, issue types
docs/X12_837_MAPPING.md     <- where each box goes in the 837 files, and where the two formats differ
data/
  pdfs/claim_0001.pdf ...   <- the documents: 0001-0200 digital (selectable text), 0201-0300 scanned or faxed
  ground_truth/claim_0001.json ...
  x12/claim_0001.837, claim_0001.json ...  <- the same claims as X12 837 files, and their answer keys
  manifest.csv              <- one row per document: split, form, source (digital/scan/fax), degradation,
                               scenario, payer, difficulty, issues ...
  splits/dev.txt, eval.txt
  LICENSE                   <- CC BY 4.0, for every file in data/ (written by hand: the build does not make it)
```

## Answer keys

Each `data/ground_truth/claim_XXXX.json` has:

- **`fields`**: every value printed on the form, normalized (ISO dates, dotted ICD-10 codes, numbers
  for money, structured names). The intake agent reads the core ones, listed in
  [intake/schema.py](../intake/schema.py) and [intake/schema_ub04.py](../intake/schema_ub04.py).
- **`metadata`**: what is *not* on the form: scenario, difficulty, payer category, descriptions of
  every printed code and **`planted_issues`** (location, `field_path` into `fields`, printed value,
  correct value, explanation). Scanned and faxed claims also have **`capture`** (source, severity,
  resolution in dpi).

Full field reference, form-box mapping and X12 837P/837I mapping: **[SCHEMA.md](SCHEMA.md)**.

Each `data/x12/claim_XXXX.837` is the same claim as an X12 837 file (5010: an 837P for a CMS-1500,
an 837I for a UB-04). Its answer key `data/x12/claim_XXXX.json` holds the fields an intake agent
reads, as a correct reading of the 837 gives them. A few values differ from the paper form, because
the two formats follow different rules (for example, an 837 has no element for a room rate and
requires a 9-digit ZIP code for the billing provider). Each difference is listed in the key's
`metadata.differences_from_paper`, with its rule: see
**[X12_837_MAPPING.md](X12_837_MAPPING.md)**.

To score a reader, compare its output to `fields` value by value: an exact match after normalization for
codes, IDs and dates, and a numeric match for money. Report digital and scanned claims separately. Only
some of the `planted_issues` can be seen by an intake agent: a total that does not add up or an NPI with
a wrong check digit can, a deleted diagnosis code or a duplicate line needs coding and billing rules.

## Configuration and reproducibility

Everything is driven by `config.toml`: document counts, the service-date window, difficulty mix,
payer mix, planted-issue rate, the split and the scanned claims. The same config always produces
**byte-identical** files, including the manifest and split files (tested, with the library versions
pinned in `requirements-lock.txt`: image encoding and rendering can differ between versions). Changing counts or mixes
re-plans the dataset, so commit the version you evaluate on. The scanned claims are planned from
their own seed, so changing `[scanned]` never alters a digital claim or its split (tested).
`config.toml` is validated before a build.

## Limitations (by design or scope)

- Code tables are a curated subset (~120 ICD-10-CM, 14 ICD-10-PCS, ~115 CPT/HCPCS, 57 revenue codes), not
  full code sets. Descriptions are paraphrased, not official CPT descriptors.
- MS-DRGs come from a simplified CC/MCC rule (with per-scenario CC exclusions), not a certified
  grouper. Charges are plausible chargemaster prices, not any real provider's.
- Vaccine choices follow a simplified ACIP schedule by age; NCCI edits are modeled only for the
  code pairs that appear (e.g. 97140 + 97530 -> modifier 59).
- UB-04 FL51 (health plan ID) is filled for commercial and Medicare Advantage payers only, and
  FL57 (other provider ID) is left blank.
- Scans and faxes are simulated from the clean render (blur, noise, skew, compression, black-and-white
  conversion), not captured from paper. There is no handwriting, stamps, staples, folds or stains,
  and the form is not printed in drop-out red ink as real CMS-1500 stock is.
- Forms are faithful re-drawings of the CMS-1500 (02/12) and UB-04 layouts, not the official
  printed stock.
- The 837 files follow the published 5010 structure (checked with pyx12) and X12's public
  interpretations of its usage rules. The X12 implementation guides themselves are sold and were
  not used, so a few usage notes could not be checked (see [X12_837_MAPPING.md](X12_837_MAPPING.md)). Each file
  holds one claim, sent by the billing provider straight to the primary payer.

## Version history

- **1.3.0**: adds the electronic version of every claim: an X12 837P or 837I file (5010) with its
  own answer key, in `data/x12/`. All 300 files pass X12 validation (pyx12), except the 5 with a
  planted missing member ID, which fail on that ID only. The 837 writer draws no random numbers, so
  the PDFs, answer keys, manifest and split are byte-identical to 1.2.0. The generator also no longer
  fails when two planted issues would need the same service line (seen only with other seeds or
  settings; the committed claims are unchanged).
- **1.2.0**: adds 100 scanned and faxed claims (claim_0201 to claim_0300) to dev and eval, with the
  same scanned share in both, and the `source` and `degradation` manifest columns. The claim
  generator itself is unchanged, so every answer key still records `generator_version` 1.1.0 and
  the 200 digital documents and their split are byte-identical to 1.1.0.
- **1.1.0**: full data-quality review (form layout, CMS-1500 and UB-04
  billing conventions, medical coding, data audit, code review) and NDC verification. Fixed:
  ICD-10-CM combination codes and Excludes1 pairs, DRG numbers and CC/MCC flags, POA flags,
  vaccine schedules, NDCs and NDC quantities, coordination of benefits, Medicare/Medigap/Medicaid
  box rules, ESRD and repetitive billing, revenue-code order, corrected-claim codes, weekend and
  holiday visits, provider identities, planted-issue bookkeeping and several layout collisions.
  Added two-way PDF-vs-answer-key tests and coding-rule tests. A second review of the
  regenerated data led to further fixes: severe-sepsis POA, uncomplicated-delivery length of
  stay, discharge status vs SNF/IRF rules, credential-specific provider taxonomies, Medicare JW/JZ
  drug-waste modifiers, CLIA state codes, no copays on preventive visits.
- **1.0.0**: first release.

## References

- NUCC 1500 Claim Form Reference Instruction Manual: https://www.nucc.org
- NUBC UB-04 / CMS-1450 data specifications: https://www.nubc.org
- CMS ICD-10, HCPCS and Medicare claims-processing manuals: https://www.cms.gov
