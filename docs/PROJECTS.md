# Projects built on this dataset

Three agentic AI projects, built in order. Each one reuses the previous one's output:
**read the claim → check it → answer questions about it**, all measured, with a human in the loop.
All three live in this repo, share the data and the evaluation code, and get their own folder and
results table.

## 1. Claim Intake Agent (reads a claim PDF and turns it into structured data)

- **Builds:** reads a PDF into checked JSON; a check, re-read and retry loop; per-field confidence
  scores; low-confidence fields sent to a person.
- **Skills:** structured outputs, tool use, self-correction, and an evaluation harness measuring
  per-field accuracy, the share of claims that need no human touch, and cost and time per claim.
- **Real-world match:** paper claim intake at insurers, third-party administrators and workers'
  comp/auto insurers.
- **Scope (v1):** the core fields first: who the patient and insured are, who pays, why (diagnoses),
  what was done, where/when/by whom, how much, plus the service lines. Expand to every answer-key field
  once v1 is validated.
- **Rule:** the extractor records what is printed and does not fix it. Fixing errors is Project 2's job.

## 2. Claim Scrubber Agent (finds problems before the claim is submitted)

- **Builds:** finds problems on a claim, explains each one and suggests a fix. It labels each problem
  as a likely rejection or a likely denial, with the expected denial reason code (CARC). Code tools make
  the rule decisions (code lookups, NPI check digit, CMS's public NCCI edit tables), and the LLM
  handles judgment calls and writes the explanations. Later: a policy-based medical-necessity check
  (does the pointed diagnosis support the service, per Medicare's public coverage code lists).
- **Skills:** combining code-based checks with LLM judgment, and measuring issues caught against false
  alarms, both on the answer keys and end to end on Project 1's output.
- **Real-world match:** denial prevention at hospitals and billing companies, and payment integrity at
  insurers.
- **Data:** a separate set of deliberately broken claims, built when this project starts, so detection
  rates are measured on enough examples. The committed `data/` stays untouched.

## 3. Claims Copilot (answers any question about a claim)

- **Builds:** answers questions about a claim by routing them to Projects 1 and 2 and a code-lookup
  tool. It cites the box or form locator it used, and says "not on this form" instead of guessing.
- **Skills:** multi-agent coordination, refusing to make things up, LLM-as-judge evaluation, tracing,
  and a small demo UI.
- **Real-world match:** assistants for insurance claims examiners and provider service teams.

## Design rules for all three

- The model reads, code decides, people approve.
- Codes are looked up, never recalled from the model's memory.
- Every result is measured on the held-out `eval` split and reported in a results table.
