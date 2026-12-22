"""Development and evaluation scripts of the Claim Intake Agent (the agent itself is in intake/).

Each script measures one part of the agent on the dev claims, or the whole agent on the held-out eval
claims. From Step 4 on, each writes its report to results/; the scripts of Steps 1 to 3 write to outputs/
only, and evaluate.py is the scorer the others use. The agent never imports them. A command that calls
the API says so in its script's description; the others are free.

Modules, in the order they were built:
    step1_views.py      - Step 1a: save the three "views" of a claim to look at (no API)
    step1_first_call.py - Step 1b: ask the LLM model the same questions with each view
    step2_schema.py     - Step 2: check the schema against the answer keys (no API)
    step3_extract_one.py - Step 3: extract one claim and compare it with the answer key
    evaluate.py         - building block 4: the scorer (compare with the answer keys, break down)
    step4_run_eval.py   - Step 4: the evaluation harness (run / score / compare whole runs)
    step5_run_checks.py - Step 5: measure the checks on the dev claims (no API calls)
    step6_run_reread.py - Step 6: does the re-read fix misreads without doing harm? (dev set)
    step7_run_review.py - Step 7: does confidence-based review stop silent errors? (dev set)
    step2_schema_ub04.py - Step 2 for the UB-04: the schemas against the answer keys and the API
    step3_extract_one_ub04.py - Step 3 for the UB-04: extract claims and compare them with the answer key
    step4_run_eval_ub04.py - Step 4 for the UB-04: the evaluation harness on the dev UB-04 claims
    step5_run_checks_ub04.py - Step 5 for the UB-04: measure the checks on the dev UB-04 claims (no API calls)
    step6_run_reread_ub04.py - Step 6 for the UB-04: does the re-read fix misreads, and never do harm? (dev set)
    step7_run_review_ub04.py - Step 7 for the UB-04: does confidence-based review stop silent errors? (dev set)
    form_detection.py   - the sorting of the forms (intake/forms.py) on the dev claims and other pages (no API)
    x12_run_dev.py      - measures the 837 route on the dev claims' 837 files (no API calls)
    final_eval.py       - the final evaluation of the whole agent on the held-out eval claims
"""
