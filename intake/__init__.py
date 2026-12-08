"""Project 1: Claim Intake Agent.

Reads a claim PDF and turns it into checked, structured data (JSON).
See docs/PROJECTS.md for the goal and the step plan.

Modules so far (Step 1):
    config.py           - paths, model name, prices (one place to change settings)
    pdf_views.py        - building block 1, the loader: PDF -> text or page images
    llm.py              - creates the Claude client and turns token usage into dollars
    step1_views.py      - Step 1a: save the three "views" of a claim to look at (no API)
    step1_first_call.py - Step 1b: ask Claude the same questions with each view
"""
