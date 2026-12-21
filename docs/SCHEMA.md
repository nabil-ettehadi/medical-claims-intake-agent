# Answer-key schema (v1.1)

Every document `data/pdfs/claim_XXXX.pdf` has an answer key
`data/ground_truth/claim_XXXX.json` with two top-level objects:

```json
{
  "fields":   { ... },   // every value printed on the form
  "metadata": { ... }    // generation details NOT printed on the form
}
```

The intake agent reads the core `fields`: the ones in [intake/schema.py](../intake/schema.py) (CMS-1500)
and [intake/schema_ub04.py](../intake/schema_ub04.py) (UB-04). Both forms also have `claim_id`, `form_type`,
`form_version` and `page_count`.

## Normalization rules

The `fields` hold the values printed on the form, **normalized** to standard formats.
Converting the printed text into these formats is part of the extraction task, just as it is in real claims processing.

| On the PDF | In the answer key | Example |
|---|---|---|
| Dates `MM DD YY`, `MMDDYY`, `MM DD YYYY`, `MM/DD/YY` | ISO `YYYY-MM-DD` | `03 02 26` → `"2026-03-02"` |
| ICD-10 codes without the decimal point (per NUCC/NUBC instructions) | Standard dotted code | `E1165` → `"E11.65"` |
| Money in separate dollar / cents columns | Number | `1234 56` → `1234.56` |
| Names `LAST SUFFIX, FIRST, MI` | `{last, first, middle_initial, suffix}` | `SMITH JR, JOHN, A` |
| Phone numbers (CMS-1500 prints `(614) 5550123`) | `"(614) 555-0123"` | |
| Referring provider (box 17) and signature (box 31) | the printed string `FIRST MI LAST CREDENTIAL` | `"JUAN YOUNG MD"` |
| UB-04 FL44 `HCPCS+modifiers` run together (`73721RT`) | `hcpcs` + `modifiers` list | `"73721"`, `["RT"]` |
| Diagnosis pointers `ABC` | List of letters | `["A","B","C"]` |
| Check boxes | Booleans or the selected value | `"insurance_type": "MEDICARE"` |
| Blank boxes | `null` (or `[]` for repeating fields) | |

Planted errors (see [Planted issues](#planted-issues)) are stored **as printed**. The correct value is recorded in `metadata.planted_issues`.

---

## CMS-1500 (`form_type: "CMS-1500"`)

The X12 837P column gives the matching location in the electronic claim. The full mapping used for
the 837 files in `data/x12/`, and the few values that differ from the paper form, are in
[X12_837_MAPPING.md](X12_837_MAPPING.md).

| JSON path | Box | 837P |
|---|---|---|
| `payer.name`, `payer.address` | Carrier block (top right) | 2010BB NM1\*PR, N3/N4 |
| `insurance_type` | 1 | SBR09 (claim filing indicator) |
| `insured.id` | 1a | 2010BA NM109 |
| `patient.name` | 2 | 2010CA / 2010BA NM1 |
| `patient.date_of_birth`, `patient.sex` | 3 | DMG |
| `insured.name` | 4 (blank when Original Medicare is primary) | 2010BA NM1\*IL |
| `patient.address`, `patient.phone` | 5 | N3/N4 |
| `patient.relationship_to_insured` | 6 | SBR02 / PAT01 |
| `insured.address`, `insured.phone` | 7 | address: 2010BA N3/N4 when the patient is the subscriber; phone: not in 5010 |
| `other_insured.insured_name` | 9 (a name, or the string `"SAME"` for a Medigap policy held by the patient) | 2330A NM1 (Medigap: the patient) |
| `other_insured.policy_or_group_number` | 9a (`MEDIGAP` + policy number for Medigap) | 2320 SBR03; Medigap: the policy number is the member ID, 2330A NM109 |
| `other_insured.insurance_plan_name` | 9d (the 5-digit Medigap COBA ID for Medigap) | 2320 SBR04, only when 9a is blank; Medigap: the COBA ID is the payer ID, 2330B NM109 |
| `condition_related_to.*` | 10a–10c | CLM11 |
| `claim_codes` | 10d (`MCD` + Medicaid ID for Medicare + Medicaid dual eligibles) | Medicaid as the other payer: 2320, 2330A NM109 |
| `insured.policy_group_or_feca_number` | 11 (`NONE` for Original Medicare) | SBR03 (`NONE` is not sent) |
| `insured.date_of_birth`, `insured.sex` | 11a | 2010BA DMG |
| `insured.other_claim_id` | 11b | |
| `insured.insurance_plan_name` | 11c | SBR04, only when box 11 is blank (X12: never both) |
| `has_other_health_plan` | 11d | 2320 present |
| `patient_signature`, `insured_signature` | 12, 13 | CLM09, CLM08 |
| `date_of_current_illness` `{date, qualifier}` | 14 | DTP\*431 |
| `other_date`, `unable_to_work` | 15, 16 | DTP |
| `referring_provider` `{qualifier DN/DK, name, npi}` | 17, 17b | 2310A NM1\*DN; DK: 2420E NM1\*DK |
| `hospitalization_dates` `{from, to}` | 18 | DTP\*435 / 096 |
| `additional_claim_information` | 19 | NTE |
| `outside_lab` | 20 | PS1 |
| `icd_indicator` | 21 (ICD Ind., `0` = ICD-10) | HI qualifier |
| `diagnosis_codes` (A–L, in order) | 21 | HI\*ABK / ABF |
| `resubmission` `{code, original_ref_no}` | 22 | CLM05-3, REF\*F8 |
| `prior_authorization_number` | 23 | REF\*G1 |
| `clia_number` | 23 (CLIA certificate number when lab tests are billed; then no prior authorization) | REF\*X4 |
| `service_lines[]` | 24 | 2400 |
| └ `date_from`, `date_to` | 24A | DTP\*472 |
| └ `place_of_service` | 24B | CLM05-1 (SV105 when a line differs) |
| └ `emergency` | 24C | SV109 |
| └ `procedure_code`, `modifiers` | 24D | SV101 |
| └ `diagnosis_pointers` | 24E | SV107 |
| └ `charges` | 24F | SV102 |
| └ `units` | 24G | SV104 |
| └ `epsdt` | 24H shaded area (`Y` on Medicaid EPSDT well-child visits) | SV111 |
| └ `family_planning` | 24H unshaded area | SV112 |
| └ `rendering_provider_npi` | 24J | 2310B NM1\*82 (2420A when a line differs) |
| └ `supplemental_info` (e.g. NDC `N4…`) | 24 shaded area | 2410 LIN/CTP |
| `federal_tax_id` `{number, type}` | 25 | 2010AA REF\*EI |
| `patient.account_number` | 26 | CLM01 |
| `accept_assignment` | 27 | CLM07 |
| `total_charge` | 28 (printed on last page only; `CONTINUED` before that) | CLM02 |
| `amount_paid` | 29 | AMT\*F5 |
| `physician_signature` `{name, date}` | 31 | CLM06 |
| `service_facility` `{name, address, npi}` | 32, 32a | 2310C |
| `billing_provider` `{name, address, phone, npi, other_id}` | 33, 33a, 33b | 2010AA, PRV |
| `page_count` | number of pages | |

`service_lines[].line_number` counts across pages (lines 7–12 are rows 1–6 of page 2).
Original Medicare drug lines from single-dose vials carry `JZ` (nothing discarded) or are followed by a
`JW` line holding the discarded units (also on UB-04 claims). Payer conventions: when Original Medicare is primary, boxes 4, 6, 7, 11 (except `NONE`), 11a–d, 14
qualifier and 24C are blank (`null`); Medicaid claims print `Y` in 24H for EPSDT visits and VFC
vaccines at `$0.00` with modifier `SL`.

## UB-04 (`form_type: "UB-04"`)

The X12 837I column gives the matching location in the electronic claim (full mapping:
[X12_837_MAPPING.md](X12_837_MAPPING.md)).

| JSON path | Form locator | 837I |
|---|---|---|
| `billing_provider` `{name, address, phone, npi}` | FL1, FL56 (NPI in the FL50 header row) | 2010AA |
| `pay_to_provider` | FL2 | 2010AB |
| `patient_control_number` | FL3a | CLM01 |
| `medical_record_number` | FL3b | REF\*EA |
| `type_of_bill` | FL4 (e.g. `0111` inpatient, `0131` outpatient, `0141` non-patient lab, `0721` dialysis; last digit `7` = replacement) | CLM05 |
| `federal_tax_id` | FL5 | REF\*EI |
| `statement_period` `{from, through}` | FL6 | DTP\*434 |
| `patient` `{id, name, address, date_of_birth, sex}` | FL8–FL11 | 2010CA / 2010BA (FL8a `id` is not in 5010) |
| `admission` `{date, hour, type, point_of_origin}` | FL12–FL15 | DTP\*435, CL101, CL102 |
| `discharge_hour` | FL16 | DTP\*096 |
| `patient_discharge_status` | FL17 | CL103 |
| `condition_codes` | FL18–FL28 (e.g. `71` dialysis full care in unit; `D1`/`D2`/`D9` claim-change reason on corrected claims) | HI\*BG |
| `accident_state` | FL29 | |
| `occurrence_codes` `[{code, date}]` | FL31–FL34 (`05` accident, `11` onset, `35` PT start, `51` last Kt/V) | HI\*BH |
| `occurrence_spans` | FL35–FL36 | HI\*BI |
| `responsible_party` | FL38 | |
| `value_codes` `[{code, amount}]` (`80` covered days; dialysis: `48` hemoglobin, `A8` weight kg, `A9` height cm, `D5` Kt/V) | FL39–FL41 (filled row by row: a39, a40, a41, b39 …) | HI\*BE |
| `service_lines[]` | FL42–FL48 (22 lines per page) | 2400 SV2 |
| └ `revenue_code` | FL42 | SV201 |
| └ `description` | FL43 | |
| └ `supplemental_info` | FL43, before the description (Medicaid drug NDC `N4… ML2`) | LIN/CTP |
| └ `hcpcs`, `modifiers`, `rate` | FL44 (HCPCS or room rate) | SV202 (the rate is not in 5010: SV206 is not used) |
| └ `service_date` | FL45 (outpatient) | DTP\*472 |
| └ `units` | FL46 | SV205 |
| └ `total_charges` | FL47 | SV203 |
| └ `non_covered_charges` | FL48 | SV207 |
| `total_charges`, `total_non_covered_charges` | Line 23 (last page only) | CLM02 |
| `creation_date` | Line 23 | |
| `payers[]` `{name, health_plan_id, release_of_information, assignment_of_benefits, prior_payments, estimated_amount_due}` | FL50–FL55 (rows A/B/C) | row A: 2010BB, CLM08/CLM09; rows B, C: 2330B, 2320 OI, AMT\*D |
| `insureds[]` `{name, relationship_code, unique_id, group_name, group_number}` | FL58–FL62 (`18` self, `01` spouse, `19` child) | row A: 2010BA, 2000B SBR; rows B, C: 2330A, 2320 SBR (SBR04 group name only when FL62 is blank) |
| `treatment_authorization_codes` | FL63 | REF\*G1 |
| `document_control_number` | FL64 | REF\*F8 |
| `employer_names` | FL65 | |
| `dx_version_qualifier` | FL66 (`0` = ICD-10) | |
| `principal_diagnosis` `{code, poa}` | FL67 | HI\*ABK |
| `other_diagnoses[]` `{code, poa}` | FL67A–Q | HI\*ABF |
| `admitting_diagnosis` | FL69 | HI\*ABJ |
| `patient_reason_diagnoses` | FL70 | HI\*APR |
| `pps_code` (MS-DRG) | FL71 | HI\*DR |
| `external_cause_codes` | FL72 | HI\*ABN |
| `principal_procedure` `{code, date}` (ICD-10-PCS) | FL74 | HI\*BBR |
| `other_procedures` | FL74a–e | HI\*BBQ |
| `attending_provider` `{npi, last, first}` | FL76 | 2310A |
| `operating_provider` | FL77 | 2310B |
| `other_providers` `[{qualifier, npi, last, first}]` | FL78–FL79 | 2310C–F |
| `remarks` | FL80 | NTE |
| `code_code` `{qualifier, code}` (taxonomy) | FL81 | PRV |

POA (present-on-admission) indicators are reported for inpatient claims only.
Exempt codes have `"poa": null` (blank on the form).

---

## Metadata

| Key | Meaning |
|---|---|
| `scenario` | Clinical scenario template used (see `generator/reference/scenarios.py`) |
| `setting` | `professional`, `inpatient` or `outpatient` |
| `specialty` | CMS-1500 only: the medical specialty of the practice |
| `difficulty` | `easy`, `moderate` or `hard` |
| `payer_category`, `payer_subtype`, `payer_plan` | Primary payer category (`medicare`, `medicare_advantage`, `medicaid`, `commercial`, `tricare`) |
| `secondary_payer`, `secondary_payer_category` | Secondary coverage (`medigap`, `medicaid`, `commercial`) or `null` |
| `patient_age` | Age on the first date of service |
| `length_of_stay`, `drg_note` | Inpatient only |
| `rendering_provider` | CMS-1500: name/NPI/taxonomy of the clinician (name is not printed in box 24) |
| `code_descriptions` | Short descriptions of every code printed on the claim (ICD-10-CM, ICD-10-PCS, CPT/HCPCS, revenue codes); a planted invalid code is described as `INVALID CODE - …` |
| `planted_issues` | List of planted problems (below) |
| `capture` | Scanned and faxed claims only: `source` (`scan` or `fax`), `severity` (`mild`, `moderate`, `heavy`) and `dpi` (horizontal, vertical) of the image-only PDF |
| `has_planted_issues`, `generator_version`, `schema_version`, `synthetic`, `rng_key` | Bookkeeping |

## Planted issues

About 10% of documents (per form type) contain one or two planted billing problems, the kind a
claims-review team catches. Every type appears at least once. `field_path` points into `fields`
and always resolves to `printed_value`; list items are addressed by index (`service_lines[3].units`,
0-based) or, for value codes, by code (`value_codes[code=80].amount`). Two problems on one claim
never touch the same service line.

```json
{
  "type": "total_charge_mismatch",
  "location": "Box 28",
  "field_path": "total_charge",
  "printed_value": 472.0,
  "expected_value": 372.0,
  "description": "Total charge does not equal the sum of the line charges in 24F."
}
```

| Type | Forms | What is wrong |
|---|---|---|
| `total_charge_mismatch` | both | Total ≠ sum of line charges (dropped line, transposed digits, …) |
| `invalid_diagnosis_code` | both | Deleted or non-billable ICD-10-CM code (e.g. `M54.5`, `E11.6`, `R05`) |
| `invalid_npi_check_digit` | both | Billing NPI fails the Luhn check digit |
| `missing_insured_id` | both | Insured / member ID is blank |
| `duplicate_service_line` | both (UB-04 outpatient) | Same service billed twice (`expected_value` is `null`: the line should not exist) |
| `laterality_mismatch` | both (UB-04 outpatient) | `RT`/`LT` modifier contradicts the diagnosis laterality |
| `diagnosis_pointer_out_of_range` | CMS-1500 | 24E points at a letter with no diagnosis in box 21 |
| `signature_date_before_service` | CMS-1500 | Claim signed before the services were rendered |
| `preventive_code_age_mismatch` | CMS-1500 | Preventive E/M code for the wrong age band |
| `room_units_los_mismatch` | UB-04 inpatient | Room & board days ≠ length of stay |
| `covered_days_mismatch` | UB-04 inpatient | Value code 80 ≠ length of stay |
| `missing_drg` | UB-04 inpatient | FL71 MS-DRG missing |
| `line_date_outside_statement_period` | UB-04 outpatient | Line date outside FL6 period |
