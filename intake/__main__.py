"""python -m intake <file or folder>: run the Claim Intake Agent (cli.py)."""

import sys

from intake.cli import main

if __name__ == "__main__":
    sys.exit(main())
