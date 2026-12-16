"""Project 1: Claim Intake Agent.

Reads a claim PDF and turns it into checked, structured data (JSON).
See docs/PROJECTS.md for the goal and the step plan.

Modules so far:
    config.py           - paths, model name, prices (one place to change settings)
    pdf_views.py        - building block 1, the loader: PDF -> text or page images
    llm.py              - creates the Claude client and turns token usage into dollars
    step1_views.py      - Step 1a: save the three "views" of a claim to look at (no API)
    step1_first_call.py - Step 1b: ask Claude the same questions with each view
    schema.py           - building block 2: the output schema for a CMS-1500 claim
    step2_schema.py     - Step 2: check the schema against the answer keys (no API)
    raw_schema.py       - building block 3a: what the LLM model returns (values as printed)
    normalize.py        - building block 3b: printed values -> final formats (plain Python)
    extractor.py        - building block 3c: one claim in, one structured claim out
    step3_extract_one.py - Step 3: extract one claim and compare it with the answer key
    evaluate.py         - building block 4: the scorer (compare with the answer keys, break down)
    step4_run_eval.py   - Step 4: the evaluation harness (run / score / compare whole runs)
    checks.py           - building block 5: rule-based checks that flag suspicious values
    zip_prefixes.py     - which state a ZIP code belongs to (used by the ZIP code check)
    step5_run_checks.py - Step 5: measure the checks on the dev claims (no API calls)
    form_layout.py      - building block 6a: where each box sits on the CMS-1500 form
    crops.py            - building block 6b: close-ups of one box, with a margin for scans
    reread.py           - building block 6c: blind re-read of flagged boxes; code decides
    step6_run_reread.py - Step 6: does the re-read fix misreads without doing harm? (dev set)
    verify.py           - building block 7a: an independent reading of every value
                          (the text layer, or a second blind reading of a scan)
    review.py           - building block 7b: confidence per value; accept, or send to a person
    pipeline.py         - the whole agent for one claim: sort, read, check, re-read, verify, decide
    step7_run_review.py - Step 7: does confidence-based review stop silent errors? (dev set)
    forms.py            - which form a claim is (CMS-1500 or UB-04), decided by code before any LLM call
    form_templates.json - the reference picture of each form, for scans and faxes (made by forms.py)
    schema_ub04.py      - the UB-04 output schema (answer-key formats), like schema.py for the CMS-1500
    raw_schema_ub04.py  - what the LLM model returns for a UB-04: header boxes and service lines, two calls
    step2_schema_ub04.py - Step 2 for the UB-04: the schemas against the answer keys and the API
    normalize_ub04.py   - UB-04 printed values -> final formats (reuses normalize.py's converters)
    extractor_ub04.py   - one UB-04 claim in, one structured claim out (two calls, side by side)
    step3_extract_one_ub04.py - Step 3 for the UB-04: extract claims and compare them with the answer key
    step4_run_eval_ub04.py - Step 4 for the UB-04: the evaluation harness on the dev UB-04 claims
    checks_ub04.py      - rule-based checks on a UB-04, from Medicare's instructions for the form
    step5_run_checks_ub04.py - Step 5 for the UB-04: measure the checks on the dev UB-04 claims (no API calls)
    form_layout_ub04.py - where each box sits on a UB-04 (CMS-1450) form
    reread_ub04.py      - the blind re-read of flagged UB-04 boxes, and the decision per flag
    step6_run_reread_ub04.py - Step 6 for the UB-04: does the re-read fix misreads, and never do harm? (dev set)
    verify_ub04.py      - an independent reading of every UB-04 value: text layer, or a second reading
    step7_run_review_ub04.py - Step 7 for the UB-04: does confidence-based review stop silent errors? (dev set)
"""
