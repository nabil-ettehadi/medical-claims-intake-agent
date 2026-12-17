"""The ICD-10-PCS code set: every valid inpatient procedure code (used by checks_ub04.py).

An ICD-10-PCS code has 7 characters, and only some combinations of them are
codes. Of the codes that start with 027034 (dilation of one coronary artery
with a drug-eluting device, percutaneous), only 0270346 and 027034Z exist. So a
code with the right shape that is not in the code set is either misread (a Z
read as a 2) or printed wrong.

icd10_pcs_codes.txt holds the codes of the CMS code files for fiscal years 2026
(in use from October 1, 2025) and 2027 (from October 1, 2026), one per line,
sorted: 79,296 codes. It has both years because a claim's dates can fall in
either. Which year's codes apply to which date is a billing question for the
Claim Scrubber (Project 2). The files are free from CMS (cms.gov, ICD-10):
    https://www.cms.gov/files/zip/2026-icd-10-pcs-codes-file.zip
    https://www.cms.gov/files/zip/2027-icd-10-pcs-codes-file.zip
To rebuild the list from them:
    python -m intake.icd10_pcs 2026-icd-10-pcs-codes-file.zip 2027-icd-10-pcs-codes-file.zip
"""

import re
import sys
import zipfile
from functools import cache
from pathlib import Path

CODES_FILE = Path(__file__).with_name("icd10_pcs_codes.txt")
SHAPE = re.compile(r"[0-9A-HJ-NP-Z]{7}")  # digits and letters, but no I or O (they look like 1 and 0)


@cache
def pcs_codes() -> frozenset[str]:
    return frozenset(CODES_FILE.read_text(encoding="ascii").split())


def is_pcs_code(code: str) -> bool:
    return code in pcs_codes()


def codes_in_cms_file(zip_path: str) -> set[str]:
    """The codes of one CMS code file: its icd10pcs_codes_YYYY.txt starts each line with a code and a space."""
    with zipfile.ZipFile(zip_path) as archive:
        [name] = [n for n in archive.namelist() if re.fullmatch(r"icd10pcs_codes_[0-9]{4}\.txt", n)]
        lines = archive.read(name).decode("ascii").splitlines()
    codes = {line[:7] for line in lines}
    bad = [line for line in lines if not SHAPE.fullmatch(line[:7]) or line[7:8] != " "]
    if bad or len(codes) != len(lines):
        raise SystemExit(f"{zip_path}: {name} is not a list of codes ({len(bad)} odd lines)")
    return codes


def main() -> None:
    codes = set().union(*(codes_in_cms_file(path) for path in sys.argv[1:]))
    CODES_FILE.write_bytes("".join(f"{code}\n" for code in sorted(codes)).encode("ascii"))
    print(f"{len(codes):,} codes written to {CODES_FILE}")


if __name__ == "__main__":
    main()
