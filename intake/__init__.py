"""The Claim Intake Agent.

Reads a medical claim (a CMS-1500 or UB-04 as a PDF, scan, fax or picture, or an X12 837 file) and
turns it into checked, structured data. See README.md for the results and docs/PROJECTS.md for how
each part works and what it measured.

Modules, in the order they were built (the first two to read: front_door.py and pipeline.py):
    config.py           - paths, model name, prices (one place to change settings)
    pdf_views.py        - building block 1, the loader: PDF -> text or page images
    llm.py              - creates the LLM model's client and turns token usage into dollars
    schema.py           - building block 2: the output schema for a CMS-1500 claim
    raw_schema.py       - building block 3a: what the LLM model returns (values as printed)
    normalize.py        - building block 3b: printed values -> final formats (plain Python)
    extractor.py        - building block 3c: one claim in, one structured claim out
    claim_paths.py      - a claim's values as "path -> value" pairs (flatten, align), for comparing readings
    checks.py           - building block 5: rule-based checks that flag suspicious values
    zip_prefixes.py     - which state a ZIP code belongs to (used by the ZIP code check)
    form_layout.py      - building block 6a: where each box sits on the CMS-1500 form
    crops.py            - building block 6b: close-ups of one box, with a margin for scans
    reread.py           - building block 6c: blind re-read of flagged boxes; code decides
    verify.py           - building block 7a: an independent reading of every value
                          (the text layer, or a second blind reading of a scan)
    review.py           - building block 7b: confidence per value; accept, or send to a person
    pipeline.py         - the whole agent for one claim: sort, read, check, re-read, verify, decide
    forms.py            - which form a claim is (CMS-1500 or UB-04), decided by code before any LLM call
    form_templates.json - the reference picture of each form, for scans and faxes (made by forms.py)
    schema_ub04.py      - the UB-04 output schema (answer-key formats), like schema.py for the CMS-1500
    raw_schema_ub04.py  - what the LLM model returns for a UB-04: header boxes and service lines, two calls
    normalize_ub04.py   - UB-04 printed values -> final formats (reuses normalize.py's converters)
    extractor_ub04.py   - one UB-04 claim in, one structured claim out (two calls, side by side)
    checks_ub04.py      - rule-based checks on a UB-04, from Medicare's instructions for the form
    form_layout_ub04.py - where each box sits on a UB-04 (CMS-1450) form
    reread_ub04.py      - the blind re-read of flagged UB-04 boxes, and the decision per flag
    verify_ub04.py      - an independent reading of every UB-04 value: text layer, or a second reading
    icd10_pcs.py        - is a procedure code in the ICD-10-PCS code set? (used by the UB-04 checks)
    icd10_pcs_codes.txt - the CMS list of ICD-10-PCS codes it looks them up in
    x12_reader.py       - reads the claims of an X12 837 file: plain code, no LLM model
    front_door.py       - any claim file in: PDF, picture or 837, each sent the right way
    cli.py              - the command (python -m intake): files through the front door, each step on screen
    __main__.py         - lets `python -m intake` run cli.py

The scripts that measured each part on the dev claims, and the final evaluation, are in evals/: the
agent never imports them.
"""
