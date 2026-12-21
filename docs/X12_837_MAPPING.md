# Electronic claims: the X12 837 version of each claim

Since dataset version 1.3.0, each of the 300 claims also has an electronic version in the HIPAA
standard format: an **837P** (ASC X12 005010X222A1) for a CMS-1500 claim and an **837I**
(005010X223A2) for a UB-04 claim. One claim per file, `data/x12/claim_XXXX.837`, written by
`generator/render/x12_837.py` from the same claim data as the PDF.

Its answer key is `data/x12/claim_XXXX.json`:
- **`fields`**: the fields the intake agent reads, as a correct reading of the 837 gives them,
  in the same shape as the paper answer key.
- **`metadata`**: the format and version, every value that differs from the paper answer key with
  the rule that explains it (`differences_from_paper`, section 5), and the planted issues as they
  exist in the 837 (section 8).

The writer draws no random numbers: values an 837 needs but the paper form does not show are made
up from a hash of what they belong to (section 6). So building the 837 files changes no PDF, answer
key or split, and rebuilding reproduces them byte for byte (tested).

Sources:
- **Structure** (loops, segments, required elements, allowed codes): the 5010 maps that ship with
  pyx12 4.1.0 (BSD license). pyx12 also validates every file (section 9).
- **Which CMS-1500 boxes exist in the 837P**, and its ZIP rules: NUCC 1500 Claim Form Reference
  Instruction Manual, version 13.0 (July 2025).
- **Usage rules** that the maps do not hold: X12's published Requests for Interpretation (x12.org).
  For example, RFI 1496 (subscriber address and demographics only when the patient is the
  subscriber), RFIs 1486 and 1849 (admission date and hour on inpatient claims only), and RFI 2188
  (a group number and a group name are never both sent). For the same rule in the other-payer loop:
  CMS's coordination-of-benefits issues log (2011; edit X223.354.2320.SBR04.010) and First Coast
  Service Options, a Medicare contractor.
- **How payers want the paper form filled**: Medicare Claims Processing Manual, chapters 25 (UB-04)
  and 26 (CMS-1500), as the generator already applies them.

The X12 implementation guides themselves are sold by X12 and are not used.

## 1. File layout (both forms)

Separators: `*` between elements, `:` inside a composite, `^` between repetitions, `~` at the end of
a segment, then a line break. The reader takes the separators from the ISA segment, so it also reads
files with other separators or without line breaks.

| Segment or loop | Content |
|---|---|
| ISA, GS, ST | Envelope. Sender: a made-up submitter ID of the billing provider. Receiver: the primary payer's ID. Date: the day the claim was sent (section 6), time 12:00. Control numbers: the claim number. ISA15 is `T` (test data), as the claims are synthetic. GS08 and ST03 name the version. |
| BHT | `BHT*0019*00*CLAIM0207*20260722*1200*CH`: an original claim, chargeable. |
| 1000A | Submitter: the billing provider. Its EDI contact is an e-mail (`EDI@EXAMPLE.COM`), so the billing provider's phone has its own place in 2010AA. |
| 1000B | Receiver: the primary payer. |
| 2000A (HL 20) | Billing provider level. PRV holds the taxonomy code when the form prints one (box 33b, FL81). |
| 2010AA | Billing provider: name, NPI, address, tax ID, phone. |
| 2000B (HL 22), SBR | Subscriber level: the primary payer's insured. |
| 2010BA, 2010BB | Subscriber (insured) and payer. The subscriber's address, birth date and sex are sent only when the patient is the subscriber. |
| 2000C (HL 23), PAT, 2010CA | The patient, only when the patient is not the subscriber. |
| 2300 | The claim. |
| 2310x | Providers named for the whole claim. |
| 2320, 2330A, 2330B | Other payers (secondary coverage): their insured and payer. |
| 2400, 2410, 2420x | Service lines, a drug's NDC, providers named for one line. |
| SE, GE, IEA | Trailers with the segment count and the control numbers again. |

## 2. CMS-1500 to 837P

"Read" marks the fields the intake agent reads (the 62 fields of `Cms1500Claim`); the 837's answer
key holds these. The other boxes are written to the file too, and are not scored.

| Answer-key field | Box | 837P | Read |
|---|---|---|---|
| `payer.name`, `payer.address` | carrier block | 2010BB `NM1*PR` NM103, N3/N4 | yes |
| (payer ID, not printed) | | 2010BB NM108 `PI`, NM109 | |
| `insurance_type` | 1 | 2000B SBR09: MEDICARE `MB`, MEDICAID `MC`, TRICARE `CH`, GROUP HEALTH PLAN `CI` (`BL` for Blue Cross Blue Shield plans, `16` for Medicare Advantage) | yes |
| `insured.id` | 1a | 2010BA NM108 `MI`, NM109 | yes |
| `patient.name` | 2 | 2010BA NM103-NM107 when the patient is the subscriber, else 2010CA | yes |
| `patient.date_of_birth`, `patient.sex` | 3 | DMG in the same loop | yes |
| `insured.name` | 4 | 2010BA `NM1*IL` NM103-NM107 | yes |
| `patient.address` | 5 | N3/N4 in 2010BA or 2010CA | yes |
| `patient.phone` | 5 | not in 5010 (NUCC) | |
| `patient.relationship_to_insured` | 6 | SBR02 `18` (self); otherwise PAT01 in 2000C: `01` spouse, `19` child, `G8` other | yes |
| `insured.address` | 7 | 2010BA N3/N4, only when the patient is the subscriber | |
| `insured.phone` | 7 | not in 5010 (NUCC) | |
| `other_insured`, `claim_codes`, `has_other_health_plan` | 9, 9a, 9d, 10d, 11d | the secondary payer: 2320 SBR (`S`, relationship, policy number, plan name, SBR09), OI, 2330A `NM1*IL` (its insured and member ID), 2330B `NM1*PR` (its name and payer ID). Medigap: box 9 `SAME` is the patient, 9a `MEDIGAP` + policy number gives the member ID, 9d is the payer ID (COBA ID). Medicaid for a dual eligible: 10d `MCD` + the Medicaid ID. A second commercial plan: 9a in SBR03, and 9d in SBR04 only when 9a is blank (section 5). OI03 and OI06 repeat boxes 13 and 12. | |
| `condition_related_to.*` | 10a-10c | 2300 CLM11: `EM`, `AA` (state in CLM11-4), `OA` | |
| `insured.policy_group_or_feca_number` | 11 | 2000B SBR03 (`NONE` is not sent) | yes |
| `insured.date_of_birth`, `insured.sex` | 11a | 2010BA DMG, only when the patient is the subscriber (then they are the patient's) | yes |
| `insured.other_claim_id` | 11b | never filled in the dataset | |
| `insured.insurance_plan_name` | 11c | 2000B SBR04, only when box 11 is blank (section 5) | yes |
| `patient_signature` | 12 | CLM09 `Y` (the date is not in 5010) | |
| `insured_signature` | 13 | CLM08 `Y` | |
| `date_of_current_illness` | 14 | 2300 `DTP*431` (onset; also when no qualifier is printed, as Medicare asks) or `DTP*484` (last menstrual period); on an accident claim also `DTP*439` with the same date | |
| `other_date`, `unable_to_work` | 15, 16 | never filled in the dataset | |
| `referring_provider` | 17, 17b | qualifier `DN`: 2310A `NM1*DN`; `DK`: 2420E `NM1*DK` on every line. NM103-NM105 hold the name, without the credential. | yes |
| `hospitalization_dates` | 18 | 2300 `DTP*435` (from), `DTP*096` (to) | |
| `additional_claim_information` | 19 | 2300 `NTE*ADD` | |
| `outside_lab` | 20 | always no in the dataset (PS1 not sent) | |
| `icd_indicator` | 21 | the HI qualifiers: `ABK`/`ABF` mean ICD-10 | |
| `diagnosis_codes` (A-L) | 21 | 2300 HI: HI01 `ABK` (A), HI02-HI12 `ABF` (B-L), codes without the dot | yes |
| `resubmission` | 22 | CLM05-3 (`7` replacement, else `1`), `REF*F8` | |
| `prior_authorization_number`, `clia_number` | 23 | 2300 `REF*G1`, `REF*X4` | |
| `service_lines[].line_number` | 24 | 2400 LX01 | yes |
| `└ date_from`, `date_to` | 24A | `DTP*472`, D8 (one day; every line in the dataset) or RD8 | yes |
| `└ place_of_service` | 24B | CLM05-1 for the claim; SV105 only on a line where it differs | yes |
| `└ emergency` | 24C | SV109 `Y` | |
| `└ procedure_code`, `modifiers` | 24D | SV101 `HC:code:mod1:mod2:mod3:mod4` | yes |
| `└ diagnosis_pointers` | 24E | SV107, letters A-L as 1-12 | yes |
| `└ charges` | 24F | SV102 | yes |
| `└ units` | 24G | SV103 `UN`, SV104 | yes |
| `└ epsdt`, `family_planning` | 24H | SV111 `Y`, SV112 `Y`; an EPSDT screening also adds 2300 `CRC*ZZ*N*NU` | |
| `└ rendering_provider_npi` | 24J | 2310B `NM1*82` (name from the answer key's metadata, without the credential) when one rendering provider covers every line | yes |
| `└ supplemental_info` (NDC) | 24, shaded | 2410 `LIN**N4*ndc`, CTP (quantity and unit) | |
| `federal_tax_id` | 25 | 2010AA `REF*EI` (EIN) or `REF*SY` (SSN) | yes |
| `patient.account_number` | 26 | CLM01 | yes |
| `accept_assignment` | 27 | CLM07: `A` yes, `C` no | |
| `total_charge` | 28 | CLM02 | yes |
| `amount_paid` | 29 | 2300 `AMT*F5` | yes |
| `physician_signature` | 31 | CLM06 `Y`; the name and date are not in 5010 (NUCC) | |
| `service_facility` | 32, 32a | 2310C `NM1*77` (name, NPI), N3/N4, only when it is not the billing provider's location | yes |
| `billing_provider` (name, address, NPI) | 33, 33a | 2010AA `NM1*85` and NM109, N3/N4. An organization: NM102 `2`, the name in NM103. A solo practitioner billing under their own NPI: NM102 `1`, last and first name, without the credential. | yes |
| `billing_provider.phone` | 33 | 2010AA `PER*IC**TE` | yes |
| `billing_provider.other_id` (`ZZ` + taxonomy) | 33b | 2000A `PRV*BI*PXC*taxonomy` | |
| `page_count` | | none (an 837 has no pages) | |

## 3. UB-04 to 837I

"Read" marks the 73 fields of `Ub04Claim`.

| Answer-key field | FL | 837I | Read |
|---|---|---|---|
| `billing_provider` (name, address, NPI) | 1, 56 | 2010AA `NM1*85` NM103 and NM109, N3/N4 | yes |
| `billing_provider.phone` | 1 | 2010AA `PER*IC**TE` | yes |
| `pay_to_provider` | 2 | never filled in the dataset | |
| `patient_control_number` | 3a | CLM01 | yes |
| `medical_record_number` | 3b | 2300 `REF*EA` | yes |
| `type_of_bill` | 4 | CLM05-1 facility type (2 digits), CLM05-2 `A`, CLM05-3 frequency: `0111` is `CLM05` = `11:A:1` | yes |
| `federal_tax_id` | 5 | 2010AA `REF*EI`, digits only | yes |
| `statement_period` | 6 | 2300 `DTP*434*RD8` | yes |
| `patient.id` | 8a | not in 5010 (only a property and casualty patient ID) | |
| `patient` (name, address, birth date, sex) | 8b-11 | 2010BA when the patient is the subscriber, else 2010CA: NM1, N3/N4, DMG | yes |
| `admission.date`, `admission.hour` | 12, 13 | 2300 `DTP*435`: DT (CCYYMMDDHHMM) with an hour, D8 without. Inpatient claims only: X12 says sending it on an outpatient claim is not compliant. | yes |
| `admission.type`, `admission.point_of_origin` | 14, 15 | CL101, CL102, as printed. The usage note on outpatient claims is in the sold guide and could not be checked; the form names them "of admission or visit". | yes |
| `discharge_hour` | 16 | 2300 `DTP*096*TM` (HHMM) | yes |
| `patient_discharge_status` | 17 | CL103 | yes |
| `condition_codes` | 18-28 | HI `BG` | |
| `accident_state` | 29 | 2300 `REF*LU` | |
| `occurrence_codes` | 31-34 | HI `BH` (code, D8, date) | |
| `occurrence_spans` | 35-36 | HI `BI`; never filled in the dataset | |
| `responsible_party` | 38 | not in 5010 | |
| `value_codes` | 39-41 | HI `BE`: `BE:code:::amount` | yes |
| `service_lines[].line_number` | 42-48 | 2400 LX01 | yes |
| `└ revenue_code` | 42 | SV201 | yes |
| `└ description` | 43 | not sent (an 837 sends codes) | |
| `└ supplemental_info` (NDC) | 43 | 2410 `LIN**N4*ndc`, CTP | |
| `└ hcpcs`, `modifiers` | 44 | SV202 `HC:code:mods`; `HP` for HIPPS rate codes (revenue codes 0022-0024) | yes |
| `└ rate` | 44 | not in 5010: SV206 (unit rate) is marked "not used" | yes |
| `└ service_date` | 45 | 2400 `DTP*472*D8` | yes |
| `└ units` | 46 | SV204 (`DA` days for accommodation revenue codes 0100-0219, else `UN`), SV205 | yes |
| `└ total_charges`, `non_covered_charges` | 47, 48 | SV203, SV207 | yes |
| `total_charges` | 47, line 23 | CLM02 | yes |
| `total_non_covered_charges` | 48, line 23 | no claim-level element (never filled in the dataset) | yes |
| `creation_date` | line 23 | the file date (BHT04) | |
| `payers[].name` | 50 | row A: 2010BB `NM1*PR` NM103; row B: 2330B (the dataset has no row C; the writer refuses one) | yes |
| `payers[].health_plan_id` | 51 | NM109 of the same loop (the payer ID, qualifier `PI`) | yes |
| `payers[].release_of_information`, `assignment_of_benefits` | 52, 53 | row A: CLM09, CLM08; rows B, C: 2320 OI06, OI03 | |
| `payers[].prior_payments` | 54 | rows B, C: 2320 `AMT*D` (always blank in the dataset) | yes |
| `payers[].estimated_amount_due` | 55 | 2300 `AMT*F3` (always blank in the dataset) | |
| `insureds[].name`, `unique_id` | 58, 60 | row A: 2010BA `NM1*IL` and NM109; rows B, C: 2330A | yes |
| `insureds[].relationship_code` | 59 | row A: SBR02 `18`, else PAT01 in 2000C; rows B, C: 2320 SBR02 | yes |
| `insureds[].group_name`, `group_number` | 61, 62 | SBR03 (2000B or 2320); SBR04 only when FL62 is blank (section 5) | yes |
| `treatment_authorization_codes` | 63 | row A: 2300 `REF*G1`; rows B, C: 2330B `REF*G1` | |
| `document_control_number` | 64 | 2300 `REF*F8` | |
| `employer_names` | 65 | not in 5010 | |
| `dx_version_qualifier` | 66 | the HI qualifiers: `ABK`/`ABF` mean ICD-10 | |
| `principal_diagnosis` | 67 | HI `ABK:code`, POA in component 9 | yes |
| `other_diagnoses` | 67A-Q | HI `ABF` (up to 24 in two HI segments), POA in component 9 | yes |
| `admitting_diagnosis` | 69 | HI `ABJ` | yes |
| `patient_reason_diagnoses` | 70 | HI `APR` | |
| `pps_code` (MS-DRG) | 71 | HI `DR` | yes |
| `external_cause_codes` | 72 | HI `ABN`, POA in component 9 | |
| `principal_procedure` | 74 | HI `BBR:code:D8:date` | yes |
| `other_procedures` | 74a-e | HI `BBQ` | yes |
| `attending_provider` | 76 | 2310A `NM1*71` | yes |
| `operating_provider` | 77 | 2310B `NM1*72` | yes |
| `other_providers` | 78, 79 | by qualifier: `ZZ` 2310C (other operating), `82` 2310D (rendering), `DN` 2310F (referring); one each | yes |
| `remarks` | 80 | 2300 `NTE*ADD` | |
| `code_code` (`B3` + taxonomy) | 81 | 2000A `PRV*BI*PXC*taxonomy` | |

## 4. Conversions the reader makes

The same as the PDF route, where the form prints a value differently from the answer key:

| 837 | Answer key |
|---|---|
| Dates `20260722` (D8), ranges `20260701-20260722` (RD8) | `"2026-07-22"`; a D8 line date gives `date_from` = `date_to` |
| Hours: DT `202607221500`, TM `1500` | `"15"` |
| Diagnosis codes without the dot (`E1165`) | `"E11.65"` |
| Money `1234.5` | `1234.5` |
| Names: NM103 last, NM104 first, NM105 middle, NM107 suffix | `{last, first, middle_initial, suffix}`; a provider name as `FIRST MI LAST` |
| Phone `4025550145` | `"(402) 555-0145"` |
| ZIP `681021234` | `"68102-1234"` |
| UB-04 tax ID `268780500` | `"26-8780500"` (FL5 prints the hyphen; box 25 does not) |
| CLM05 `11:A:1` (837I) | type of bill `"0111"` |
| SV107 pointers `1:2` | `["A", "B"]` |
| CLM05-1 and SV105 | each line's place of service |
| SBR09, SBR02, PAT01 codes | the form's check boxes and codes (sections 2 and 3) |

## 5. Where the paper form and the 837 differ

The two formats carry the same claim, but not always the same values. These are the only places
where the 837's answer key differs from the paper answer key. Each difference is recorded in the
answer key's metadata with its rule, and a test checks that nothing else differs. Dev-set counts in
brackets.

CMS-1500:
1. **`medicare_subscriber`**: Original Medicare is primary [13 of 50 claims]. The paper form leaves
   boxes 4 and 6 blank and prints `NONE` in box 11 (Medicare's instructions). An 837 always names the
   subscriber, here the patient. 837 answer key: the insured's name is the patient's, the relationship
   is `self`, and box 11 is blank.
2. **`subscriber_demographics`**: box 11a [26 claims]. The 837 sends the subscriber's birth date and
   sex only when the patient is the subscriber, and then they are the patient's. So they are filled
   in where the paper form leaves them blank (Original Medicare [13] and Medicaid [9]). They are blank
   for a patient covered as a spouse or child [4], where the paper form prints the insured's.
3. **`no_credential`**: an 837 name has no element for a credential. Box 17 `JUAN YOUNG MD` becomes
   `JUAN YOUNG` [14]. A solo practitioner's name in box 33, `RUTH BUTLER PSYD`, becomes `RUTH BUTLER` [2].
4. **`facility_is_billing_location`**: box 32 repeating the billing office [26]. An 837 sends a
   service facility only when it is a different location from the billing provider's, so the field is blank.
5. **`zip_plus_4`**: ZIP codes in boxes 32 and 33 [50 claims for box 33; 8 for box 32]. The 837
   requires a 9-digit ZIP there (NUCC); the form prints 5 digits. The 837 adds a made-up +4, so the
   ZIP is `68102-1234`.
6. **`group_number_or_name`**: box 11c [18 claims]. An 837 sends the plan name (SBR04) only when
   there is no group or policy number (SBR03); sending both is not compliant (X12 RFI 2188). So
   where box 11 has a number, box 11c is blank.

UB-04:
7. **`payer_id`**: FL51 [26 of 41 payer rows]. An 837 names a payer ID for every payer. Where the form
   leaves FL51 blank, the answer key has the ID used in the file.
8. **`no_room_rate`**: FL44 room rate [28 lines]. Not in 5010, so blank.
9. **`zip_plus_4`**: FL1 ZIP [all 40], as in point 5.
10. **`no_outpatient_admission`**: FL12 and FL13 on an outpatient claim [5 claims: emergency and
    observation visits]. The 837 sends an admission date and hour on inpatient claims only, so they
    are blank.
11. **`group_number_or_name`**: FL61 [13 claims], as in point 6: where FL62 has a group number, the
    group name is blank. The public sources confirm the rule for the 837P subscriber loop and for the
    other-payer loop of both forms; for the 837I subscriber loop it is applied the same way, but the
    wording there could not be checked.

## 6. What the 837 needs that the paper form does not show

The writer fills these from the claim data, the same way every time:
- The file date: the box 31 date (CMS-1500) or the creation date (UB-04). If a wrong signature date
  was planted, the correct one is used: the 837 has no signature date.
- Submitter and receiver IDs: the submitter ID is made up from the billing provider's name and
  address; the receiver is the primary payer.
- Payer IDs (2010BB, 2330B NM109): the ID printed in FL51 where there is one; else the published ID
  from the payer catalog, or the Medigap insurer's COBA ID; else a made-up 5-digit ID. A made-up ID is
  the same for every claim of that payer, and no two payers share one. Original Medicare on a UB-04
  (inpatient `MEDICARE PART A` or outpatient `MEDICARE`) goes to the region's Part A contractor, so it
  gets one ID per region; on a CMS-1500 the payer name already names the Part B contractor and region.
  A Medicaid managed-care plan's FL51 ID is printed per claim in the paper dataset, so one such plan
  can carry different IDs on different claims; the 837 copies the printed ID.
- The +4 of the billing provider's and service facility's ZIP: made up, the same for every claim at
  that address.
- The rendering provider's name (2310B: NM103 is required): from the answer key's metadata.
- The member ID of a second commercial plan's insured (2330A NM109): made up. The form prints that
  plan's group number in box 9a, not the member ID.

## 7. Boxes with no place in an 837

Not written to the file:
- CMS-1500: the patient's and insured's phone numbers (boxes 5 and 7), the box 12 date, box 30, the
  signer's name and date in box 31, and the page count. Also box 7 and box 11a when the patient is
  covered as a dependent (section 5, point 2).
- CMS-1500: box 11c (and 9d for a second commercial plan) when a group number is given (section 5).
- UB-04: FL8a patient ID, FL12 and FL13 on an outpatient claim, FL38 responsible party, FL43
  descriptions, FL44 room rate, FL55 for rows B and C, FL61 when FL62 has a group number, FL65
  employer, and line 23's page numbers.

Some boxes are never filled in the dataset and have no place in the 837 either: FL54 for row A and the
FL48 total on line 23. For these, and for other cases the dataset does not contain (a third payer row,
FL78-79 in another order than the 837's provider loops, a pay-to provider, occurrence spans, boxes 15,
16 and 20), the writer stops with an error instead of writing a file whose answer key could be wrong.

## 8. Planted issues in the 837

Written as printed, so the 837 has the same problems as the PDF, with two exceptions:
- **Missing member ID** [5 claims in all]: NM108 `MI` with no NM109. That breaks the X12 rules
  (NM109 is required, and NM108 and NM109 come in pairs), as a real clearinghouse would see it.
  The answer key's issue record says so (`breaks_x12_rules`). The reader reports a file problem and
  the claim goes to a person. These are the only files that fail validation.
- **Signature date before service** (CMS-1500): 5010 has no signature date, so this issue does not
  exist in the 837 and is not in its answer key.

The issue records are copied from the paper answer key, so their `location` still names the box
(for example `Box 33a`).

The others are valid X12. The claim checks find these: a total that does not add up, an NPI with a wrong
check digit, a diagnosis pointer with no diagnosis, room days or covered days that do not match the stay,
and a line date outside the statement period. A wrong total also breaks the 837's balancing rule (CLM02
equals the sum of the lines). pyx12 does not check it; the claim checks do.

No check of the intake agent looks for the rest, on the paper form or the 837: an invalid diagnosis code, a
duplicate line, a laterality mismatch, a preventive code for the wrong age and a missing DRG. They are
coding and billing problems, outside the scope of the intake.

## 9. Validation

pyx12 4.1.0, with its 005010X222A1 and 005010X223A2 maps, validates all 300 files
(`tests/test_x12_837.py`). 295 pass with no error or warning. The 5 with a planted missing member ID
fail, on NM109 only.

## 10. Reading the files

The intake agent reads these files with [intake/x12_reader.py](../intake/x12_reader.py), the reverse of
sections 2 to 4, and is measured against the answer keys of the dev split
([results/x12_dev_837.md](../results/x12_dev_837.md)) and of the held-out eval split
([results/final_eval.md](../results/final_eval.md)). It never guesses. Whatever it cannot map exactly
is a file problem that names the values and the segment it concerns, and the claim goes to a person:
- the envelope: a missing or misplaced header or trailer, a wrong count or control number;
- a loop or segment out of place, repeated where it may appear once, or unknown to the 837P or 837I;
- a required element left empty, or a qualifier sent without its value;
- a value that is not a date, a time or a number, or a number with more digits than can be held exactly;
- a code the form has no box for, or more codes than the form has boxes for (an 837I holds up to 24
  other diagnoses, FL67 holds 17);
- separators that the values themselves use (a `.` as the component separator would cut `11.1` short).

A diagnosis code that is not plain letters and digits is kept as sent, for the claim checks to judge.
The reader also reads what the dataset does not use: other separators and line breaks, and several
claims, transactions or groups in one file.
