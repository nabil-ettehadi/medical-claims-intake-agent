"""Development and evaluation scripts of the Claim Intake Agent (the agent itself is in intake/).

Each script measures one part of the agent on the dev claims, or the whole agent on the held-out eval
claims. The measurements write their reports to results/; input_views, compare_views, schema_check and
extract_one write to outputs/ only, and evaluate.py is the scorer the others use. The agent never imports
them. A command that calls the API says so in its script's description; the others are free.

Modules (a _ub04 script does for the UB-04 what its twin does for the CMS-1500):
    input_views.py              - save the three input views of a claim, to compare them (no API)
    compare_views.py            - ask the LLM the same questions about a claim with each view
    schema_check(_ub04).py      - check the output schema against the answer keys (no API except the UB-04 probe)
    extract_one(_ub04).py       - extract one claim and compare it with the answer key
    evaluate.py                 - the scorer: compare with the answer keys, break the errors down
    model_selection(_ub04).py   - choose the model, input view and effort: run, score, compare whole runs
    checks_eval(_ub04).py       - measure the rule checks on the dev claims (no API)
    reread_eval(_ub04).py       - does the blind re-read fix misreads without doing harm? (dev set)
    review_eval(_ub04).py       - does confidence-based review stop silent errors? (dev set)
    form_detection.py           - form classification (intake/forms.py), dev claims and other pages (no API)
    x12_run_dev.py              - the 837 route, on the dev claims' 837 files (no API)
    final_eval.py               - the final evaluation of the whole agent on the held-out eval claims
"""
