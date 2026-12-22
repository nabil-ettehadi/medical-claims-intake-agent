"""The Claim Intake Agent.

Reads a medical claim (a CMS-1500 or UB-04 as a PDF, scan, fax or image file, or an X12 837 file) and
turns it into checked, structured data. See README.md for the results and docs/DESIGN.md for how
each part works and what it measured.

Modules, by pipeline stage (start with front_door.py and pipeline.py; a _ub04 module does for the
UB-04 what its twin does for the CMS-1500):
  Entry points
    cli.py                - the command (python -m intake): files through the front door, each step on screen
    __main__.py           - lets `python -m intake` run cli.py
    front_door.py         - any claim file in: PDF, image or 837, each sent the right way
    pipeline.py           - the whole agent for one claim: sort, read, check, re-read, verify, decide
  1. Sort
    forms.py              - which form a claim is (CMS-1500 or UB-04), decided by code before any LLM call
    form_templates.json   - the reference image of each form, for scans and faxes (made by forms.py)
  2. Read
    pdf_views.py          - the loader: PDF -> text or page images
    schema(_ub04).py      - the output schema: the final, structured claim (answer-key formats)
    raw_schema(_ub04).py  - what the LLM returns, values as printed (a UB-04: header boxes and service
                            lines, two calls)
    normalize(_ub04).py   - printed values -> final formats (plain Python)
    extractor(_ub04).py   - one extraction: one claim in, one structured claim out
  3. Check
    checks(_ub04).py      - rule-based checks that flag suspicious values (UB-04: from Medicare's
                            instructions for the form)
    zip_prefixes.py       - which state a ZIP code belongs to (used by the ZIP code check)
    icd10_pcs.py          - is a procedure code in the ICD-10-PCS code set? (used by the UB-04 checks)
    icd10_pcs_codes.txt   - the CMS list of ICD-10-PCS codes it looks them up in
  4. Re-read
    form_layout(_ub04).py - where each box sits on the form (also used by the text-layer reading)
    crops.py              - close-ups (field crops) of one box, with a margin for scans
    reread(_ub04).py      - blind re-read of the flagged boxes; code decides, flag by flag
  5. Verify
    verify(_ub04).py      - an independent reading of every value: the text layer, or a second blind
                            reading of a scan
    claim_paths.py        - a claim's values as "path -> value" pairs (flatten, align), to compare readings
  6. Decide
    review.py             - confidence per value; accept the claim, or send it to a person
  Electronic claims
    x12_reader.py         - reads the claims of an X12 837 file: plain code, no LLM
  Shared
    config.py             - paths, model name, prices (one place to change settings)
    llm.py                - creates the API client and turns token usage into dollars

The scripts that measured each part on the dev claims, and the final evaluation, are in evals/: the
agent never imports them.
"""

__version__ = "1.0.0"  # also in pyproject.toml and CITATION.cff: tests/test_layout.py checks they agree
