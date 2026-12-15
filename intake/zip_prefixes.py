"""Which state a US ZIP code belongs to, from its first 3 digits (used by checks.py).

The US Postal Service gives each state its own 3-digit ZIP prefixes: 300-319
and 398-399 are Georgia, 900-961 California, and so on. So a ZIP and a state
that disagree mean one of them is misread, or printed wrong.

The table was cross-checked against two public lists of ZIP codes with their
states (GeoNames US postal codes, and the data of the `zipcodes` package): for
every prefix in use, it gives the state those lists give. The few ZIP codes
whose state differs from the rest of their prefix (a town across a state line
from its post office) are listed in EXCEPTIONS. Prefixes not in use are either
inside a state's range (harmless: no real ZIP starts with them) or left out; a
ZIP whose prefix is not in the table is never flagged.
"""

# state -> its 3-digit prefixes. Military mail: AA, AE, AP. A prefix may be shared
# (967: Hawaii and American Samoa; 969: Guam and the Pacific island territories).
RANGES = """
NY 005 100-149
PR 006-007 009
VI 008
MA 010-027 055
RI 028-029
NH 030-038
ME 039-049
VT 050-054 056-059
CT 060-069
NJ 070-089
AE 090-099
PA 150-196
DE 197-199
DC 200 202-205 569
VA 201 220-246
MD 206-219
WV 247-268
NC 270-289
SC 290-299
GA 300-319 398-399
FL 320-339 341-349
AA 340
AL 350-369
TN 370-385
MS 386-397
KY 400-427
OH 430-459
IN 460-479
MI 480-499
IA 500-528
WI 530-549
MN 550-567
SD 570-577
ND 580-588
MT 590-599
IL 600-629
MO 630-658
KS 660-679
NE 680-693
LA 700-714
AR 716-729
OK 730-732 734-749
TX 733 750-799 885
CO 800-816
WY 820-831
ID 832-838
UT 840-847
AZ 850-865
NM 870-884
NV 889-898
CA 900-961
AP 962-966
HI 967-968
AS 967
GU 969
MP 969
PW 969
FM 969
MH 969
OR 970-979
WA 980-994
AK 995-999
"""

# ZIP codes in a different state from the rest of their prefix (both lists agree).
EXCEPTIONS = {
    "06390": "NY",  # Fishers Island, served from Connecticut
    "20588": "MD",  # federal agency ZIP codes in the 205 (Washington DC) range
    "20598": "VA",
    "72643": "MO",  # Lead Hill, served from Arkansas
    "73960": "TX",  # Texhoma, on the Oklahoma line
    "83414": "WY",  # Alta, served from Idaho
}


def _prefix_states() -> dict[str, set[str]]:
    table: dict[str, set[str]] = {}
    for line in RANGES.strip().splitlines():
        state, *parts = line.split()
        for part in parts:
            low, _, high = part.partition("-")
            for prefix in range(int(low), int(high or low) + 1):
                table.setdefault(f"{prefix:03d}", set()).add(state)
    return table


PREFIX_STATES = _prefix_states()


def states_for_zip(zip_code: str) -> set[str]:
    """The states a ZIP code can belong to ("30309" -> {"GA"}); empty if its prefix is unknown."""
    zip5 = zip_code[:5]
    states = set(PREFIX_STATES.get(zip5[:3], set()))
    if zip5 in EXCEPTIONS:
        states.add(EXCEPTIONS[zip5])
    return states
