# Contributing

Bug reports and proposals are welcome as
[issues](https://github.com/nabil-ettehadi/medical-claims-intake-agent/issues), and changes as pull requests.

## Never share real patient data

This repository holds synthetic claims only. Never put real claims, patient data or protected health
information (PHI) in an issue, a pull request, a test or a commit, and never an API key. To show a problem, use
a claim of the dataset (`data/`), or describe it without the values. The command's screen never shows a value
read from a claim, but it shows file names: its lines can be copied once any file name that could identify a
patient is replaced.

## Set up

Requires Python 3.12+:

```bash
git clone https://github.com/nabil-ettehadi/medical-claims-intake-agent.git
cd medical-claims-intake-agent
python -m venv .venv
# Windows:  .venv\Scripts\activate      Git Bash:  source .venv/Scripts/activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements-lock.txt pytest-xdist==3.9.0 ruff==0.17.8
```

## Before a pull request

- Run the tests: `python -m pytest -q -n auto`. They are free and need no API key, and the CI runs them on Linux
  and Windows. Windows is the reference platform: the dataset and the measurements were made there, and the
  PDFs do not embed their standard fonts, which other systems render with other fonts. So the tests that pin
  page images run on Windows only ([tests/pictures.py](tests/pictures.py)).
- Run the lint check: `ruff check .`. Its rules are in `pyproject.toml`, and the CI runs it too.
- A change to what the agent sends to the LLM (a prompt, an answer format, the model or its settings)
  changes the measured results in `results/`. Say so in the pull request, and what you measured: the
  evaluations call the API and cost money (see
  [Run the tests and the evaluations](README.md#run-the-tests-and-the-evaluations)).
- `intake/` never imports `evals/` or `generator/` (a test checks it), so the installed command runs on its own.
- Files use LF line endings (`.gitattributes` sees to it), and new lines have at most 120 characters.

## Security

Report a security problem privately, not in an issue: see [SECURITY.md](SECURITY.md).

## Code of conduct

Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md) (the Contributor Covenant).
