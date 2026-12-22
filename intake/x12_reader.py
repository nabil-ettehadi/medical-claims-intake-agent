"""Building block 8: read an electronic claim, an ASC X12 837 file. Plain code, no LLM model.

    read_837(data)  ->  X12File: every claim in the file, as a Cms1500Claim or a Ub04Claim

An 837P (version 005010X222A1) carries a CMS-1500 claim, and an 837I
(005010X223A2) a UB-04 claim. docs/X12_837_MAPPING.md says where each box goes
in the file; this module reads that mapping backwards. Values come out in the
same formats as from a paper form ('2026-07-22', 'E11.65', '(402) 555-0145';
section 4 of the mapping), so the same checks (checks.py, checks_ub04.py) run
on them and the agent's output has the same shape.

An 837 needs no reading the way a paper form does: every value is in a known
place. What can go wrong is the file itself. The reader never guesses; it
reports a file problem, with the reason, when:
  - the envelope breaks the X12 rules (ISA/IEA, GS/GE, ST/SE: control numbers,
    segment counts, versions), or the file ends early. Such a problem concerns
    every claim in the file;
  - a required value is missing, or a value cannot be converted (a member ID
    qualifier without the ID, a date that is not a date). The value is left blank;
  - the file holds something this reader does not map and that could change a
    value the agent reads (a provider named for one service line only, a code
    with no box on the form, ICD-9 codes);
  - a segment is not part of the 837 where it stands.
Text values (names, IDs, codes, ZIP codes) are kept as the file has them: the
checks judge them, as they judge what is printed on a paper form. What an 837
can carry but the agent does not read (a pay-to address, ambulance details,
payer-specific provider IDs) is skipped.

The separators come from the ISA segment, so files with other separators, with
or without line breaks, read the same. One file may hold many claims.
"""

import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation

from pydantic import ValidationError

from intake.forms import CMS1500, UB04
from intake.schema import Cms1500Claim
from intake.schema_ub04 import Ub04Claim

# =============================================================================
# 1. What the reader gives back
# =============================================================================

# GS08 / ST03: the implementation guide the file follows -> (its name, the paper form it carries)
VERSIONS = {"005010X222A1": ("837P", CMS1500), "005010X223A2": ("837I", UB04)}
OTHER_GUIDES = {"005010X224A2": "an 837D (dental claim)",
                "005010X222": "the 837P guide before its errata (HIPAA requires 005010X222A1)",
                "005010X223": "the 837I guide before its errata (HIPAA requires 005010X223A2)",
                "005010X223A1": "the 837I guide before its second errata (HIPAA requires 005010X223A2)"}


@dataclass
class Segment:
    position: int          # its place in the file: the ISA is 1
    elements: list[str]    # elements[0] is the segment ID: NM103 is elements[3]
    text: str              # as written, without the terminator
    component: str         # the component separator, to split composites

    @property
    def id(self) -> str:
        return self.elements[0]

    def __getitem__(self, n: int) -> str:
        """Element n (seg[3] is NM103); "" if the segment stops before it."""
        return self.elements[n] if n < len(self.elements) else ""

    def parts(self, n: int) -> list[str]:
        """The components of composite element n: 'HC:99213:25' -> ['HC', '99213', '25']."""
        return self[n].split(self.component) if self[n] else []


@dataclass
class FileProblem:
    """Something in the file a person must look at."""

    reason: str                                     # in words
    paths: list[str] = field(default_factory=list)  # the claim values concerned; empty: the whole claim
    segment: int | None = None                      # where: the segment's place in the file


@dataclass
class X12Claim:
    number: int                                # its place in the file: 1, 2, ...
    clm01: str                                 # the claim's ID in the file (CLM01: the patient's account number)
    format: str                                # "837P" or "837I"
    form: str                                  # CMS1500 or UB04: the paper form it stands for
    claim: Cms1500Claim | Ub04Claim | None     # None only if no claim could be built at all
    problems: list[FileProblem]                # its own, and those of the transaction it is in
    sources: dict[str, list[int]]              # value path -> the segments it was read from
    segments: list[Segment]                    # the claim's segments, with the loops above it


@dataclass
class X12File:
    claims: list[X12Claim]
    problems: list[FileProblem]    # the file's own (envelope): each concerns every claim in the file
    segments: list[Segment]


class Unreadable(Exception):
    """The file cannot be read as an X12 interchange at all."""


# =============================================================================
# 2. Separators and segments
# =============================================================================

# ISA01-ISA16 have fixed widths, so the ISA is always 106 characters, its
# terminator included. That is how a reader finds the separators before
# knowing them: the 4th character, ISA11, ISA16 and the 106th character.
ISA_WIDTHS = (2, 10, 2, 10, 2, 15, 2, 15, 6, 4, 1, 5, 9, 1, 1, 1)
ISA_LENGTH = 106


@dataclass(frozen=True)
class Separators:
    element: str
    component: str
    repetition: str
    terminator: str


DATA_CHARACTERS = set(" .-,'&()/#@_")   # characters in amounts, date ranges, names and addresses


def separators(text: str) -> tuple[Separators, list[str]]:
    """The separators the ISA declares, and its 16 elements."""
    if not text.startswith("ISA") or len(text) < ISA_LENGTH:
        raise Unreadable("the file does not start with a complete ISA segment (106 characters)")
    elements = text[: ISA_LENGTH - 1].split(text[3])[1:]
    if [len(e) for e in elements] != list(ISA_WIDTHS):
        raise Unreadable("the ISA segment does not have its 16 fixed-width elements")
    if elements[11] != "00501":
        raise Unreadable(f"ISA12 is {elements[11]!r}: this agent reads X12 version 5010 (00501) only")
    seps = Separators(text[3], elements[15], elements[10], text[ISA_LENGTH - 1])
    chars = [seps.element, seps.component, seps.repetition, seps.terminator]
    if len(set(chars)) != 4:
        raise Unreadable("the ISA does not declare four different separators")
    used = [ch for ch in chars if ch.isalnum() or ch in DATA_CHARACTERS]
    if used:   # a value holding it would be cut in two: '11.10' with '.' as a separator reads as 11
        raise Unreadable(f"the ISA declares {used[0]!r} as a separator, but claim values use that character "
                         "(amounts, dates, names, addresses): the file cannot be read safely")
    return seps, elements


def split_segments(text: str, seps: Separators, problems: list[FileProblem]) -> list[Segment]:
    """The file's segments. Line breaks between segments are allowed and dropped."""
    pieces = text.split(seps.terminator)
    tail = pieces.pop()  # what follows the last terminator: only line breaks or spaces, and the end-of-file mark
    segments = []        # (Ctrl+Z, 0x1A) older systems add
    for piece in pieces:
        raw = piece.strip("\r\n")
        if not raw:
            continue
        position = len(segments) + 1
        elements = raw.split(seps.element)
        if not re.fullmatch(r"[A-Z][A-Z0-9]{1,2}", elements[0]):
            problems.append(FileProblem(f"segment {position} does not start with a segment ID: {raw[:40]!r}",
                                        segment=position))
        odd = sorted({ch for ch in raw if not " " <= ch <= "~"} - {seps.element, seps.component, seps.repetition})
        if odd:
            problems.append(FileProblem(f"segment {position} holds a character outside the X12 character set "
                                        f"({', '.join(f'0x{ord(ch):02X}' for ch in odd)})", segment=position))
        segments.append(Segment(position, elements, raw, seps.component))
    if tail.strip().rstrip("\x1a").strip():
        problems.append(FileProblem("the file ends in the middle of a segment, without its terminator: it may "
                                    "be cut short", segment=len(segments) + 1))
    return segments


# =============================================================================
# 3. The envelope: ISA/IEA, GS/GE, ST/SE
# =============================================================================

ENVELOPE = {"ISA", "IEA", "GS", "GE", "ST", "SE"}


@dataclass
class _Transaction:
    guide: str                  # GS08: the implementation guide, e.g. 005010X222A1
    st: Segment
    body: list[Segment]         # between ST and SE


def _int(text: str) -> int | None:
    """A whole number of 1 to 10 ASCII digits ('0055' -> 55), or None. (str.isdigit also accepts '\u00b2'.)"""
    return int(text) if re.fullmatch(r"[0-9]{1,10}", text) else None


def _count_is(text: str, n: int) -> bool:
    return _int(text) == n


def envelope(segments: list[Segment], isa: list[str], problems: list[FileProblem]) -> list[_Transaction]:
    """The transactions (ST to SE), after checking the trailers' counts and control numbers."""
    def problem(reason, seg):
        problems.append(FileProblem(reason, segment=seg.position))

    transactions, i, groups = [], 1, 0          # segments[0] is the ISA
    while i < len(segments) and segments[i].id == "GS":
        gs, count, controls = segments[i], 0, set()
        i, groups = i + 1, groups + 1
        if gs[1] != "HC":
            problem(f"GS01 is {gs[1]!r}: a group of claims is HC", gs)
        while i < len(segments) and segments[i].id == "ST":
            st, start = segments[i], i
            i, count = i + 1, count + 1
            while i < len(segments) and segments[i].id not in ENVELOPE:
                i += 1
            transaction = _Transaction(gs[8], st, segments[start + 1: i])
            if st[1] != "837":
                problem(f"ST01 is {st[1]!r}: a claim transaction is 837", st)
            if st[3] != gs[8]:
                problem(f"ST03 {st[3]!r} does not match GS08 {gs[8]!r}", st)
            if st[2] in controls:
                problem(f"two transactions have the control number {st[2]!r} (ST02)", st)
            controls.add(st[2])
            if i < len(segments) and segments[i].id == "SE":
                se = segments[i]
                i += 1
                if not _count_is(se[1], i - start):
                    problem(f"SE01 counts {se[1]!r} segments, the transaction has {i - start}", se)
                if se[2] != st[2]:
                    problem(f"SE02 {se[2]!r} does not match ST02 {st[2]!r}", se)
            else:
                problem(f"the transaction that starts at segment {st.position} has no SE trailer: the file may "
                        "be cut short", st)
            transactions.append(transaction)
        if i < len(segments) and segments[i].id not in ENVELOPE:
            break                                    # a stray segment: reported below
        if i < len(segments) and segments[i].id == "GE":
            ge = segments[i]
            i += 1
            if not _count_is(ge[1], count):
                problem(f"GE01 counts {ge[1]!r} transactions, the group has {count}", ge)
            if _int(ge[2]) is None or _int(ge[2]) != _int(gs[6]):
                problem(f"GE02 {ge[2]!r} does not match GS06 {gs[6]!r}", ge)
        else:
            problem(f"the group that starts at segment {gs.position} has no GE trailer: the file may be cut short",
                    gs)
    if i < len(segments) and segments[i].id not in ENVELOPE:
        problem(f"segment {segments[i].position} ({segments[i].id}) is out of place in the envelope: the rest of "
                f"the file ({len(segments) - i} segments) was not read", segments[i])
        return transactions
    if i < len(segments) and segments[i].id == "IEA":
        iea = segments[i]
        i += 1
        if not _count_is(iea[1], groups):
            problem(f"IEA01 counts {iea[1]!r} groups, the file has {groups}", iea)
        if _int(iea[2]) is None or _int(iea[2]) != _int(isa[12]):
            problem(f"IEA02 {iea[2]!r} does not match ISA13 {isa[12]!r}", iea)
    else:
        problems.append(FileProblem("the file has no IEA trailer: it may be cut short",
                                    segment=segments[-1].position if segments else None))
    if i < len(segments):
        problem(f"segment {segments[i].position} ({segments[i].id}) is out of place in the envelope: the rest of "
                f"the file ({len(segments) - i} segments) was not read", segments[i])
    if groups == 0:
        problems.append(FileProblem("the file has no functional group (GS): no claim was read"))
    return transactions


# =============================================================================
# 4. Loops: what each one may hold
# =============================================================================
# From the 5010 maps (the loops' segments and qualifiers). A segment that is
# not listed for its loop is reported. The first segment of a loop starts it
# and is not listed.


def _spec(text: str) -> dict[str, set | None]:
    """'N3 REF:EI,SY' -> {'N3': None, 'REF': {'EI', 'SY'}}: a segment, and the qualifiers (element 1) allowed."""
    out = {}
    for item in text.split():
        seg_id, _, qualifiers = item.partition(":")
        out[seg_id] = set(qualifiers.split(",")) if qualifiers else None
    return out


_PROVIDER_REF = "REF:0B,1G,G2,LU"
ALLOWED = {
    "837P": {
        "2000A": "PRV CUR", "2010AA": "N3 N4 REF:EI,SY,0B,1G PER:IC", "2010AB": "N3 N4",
        "2010AC": "N3 N4 REF:2U,FY,NF,EI",
        "2000B": "SBR PAT", "2010BA": "N3 N4 DMG:D8 REF:SY,Y4 PER:IC", "2010BB": "N3 N4 REF:2U,EI,FY,NF,G2,LU",
        "2000C": "PAT", "2010CA": "N3 N4 DMG:D8 REF:Y4,1W,SY PER:IC",
        "2300": "DTP:431,454,304,453,439,484,455,471,314,360,361,297,296,435,096,090,091,444,050 PWK CN1 AMT:F5 "
                "REF:4N,F5,EW,9F,G1,F8,X4,9A,9C,LX,D9,EA,P4,1J K3 NTE:ADD,CER,DCP,DGN,TPO CR1 CR2 "
                "CRC:07,E1,E2,E3,75,ZZ HI HCP",
        "2310A": "REF:0B,1G,G2", "2310B": f"PRV {_PROVIDER_REF}", "2310C": "N3 N4 REF:0B,G2,LU PER:IC",
        "2310D": _PROVIDER_REF, "2310E": "N3 N4", "2310F": "N3 N4",
        "2320": "CAS AMT:D,A8,EAF OI MOA", "2330A": "N3 N4 REF:SY",
        "2330B": "N3 N4 DTP:573 REF:2U,EI,FY,NF,G1,9F,T4,F8", "2330C": "REF:0B,1G,G2", "2330D": _PROVIDER_REF,
        "2330E": "REF:0B,G2,LU", "2330F": _PROVIDER_REF, "2330G": "REF:G2,LU",
        "2400": "SV1 SV5 PWK CR1 CR3 CRC:07,70,09 DTP:472,471,607,463,461,304,738,739,011,455,454 QTY MEA CN1 "
                "REF:9B,9D,G1,6R,EW,X4,F4,BT,9F AMT:T,F4 K3 NTE:ADD,DCP,TPO PS1 HCP",
        "2410": "CTP REF:VY,XZ", "2420A": f"PRV {_PROVIDER_REF}", "2420B": "REF:0B,1G,G2",
        "2420C": "N3 N4 REF:G2,LU", "2420D": _PROVIDER_REF, "2420E": "N3 N4 REF:0B,1G,G2 PER:IC",
        "2420F": "REF:0B,1G,G2", "2420G": "N3 N4", "2420H": "N3 N4",
        "2430": "CAS DTP:573 AMT:EAF", "2440": "FRM",
    },
    "837I": {
        "2000A": "PRV CUR", "2010AA": "N3 N4 REF:EI PER:IC", "2010AB": "N3 N4", "2010AC": "N3 N4 REF:2U,FY,NF,EI",
        "2000B": "SBR", "2010BA": "N3 N4 DMG:D8 REF:SY,Y4", "2010BB": "N3 N4 REF:2U,EI,FY,NF,G2,LU",
        "2000C": "PAT", "2010CA": "N3 N4 DMG:D8 REF:Y4,1W,SY",
        "2300": "DTP:096,434,435,050 CL1 PWK CN1 AMT:F3 REF:4N,9F,G1,F8,9A,9C,LX,D9,LU,EA,P4,G4 K3 "
                "NTE:ALG,DCP,DGN,DME,MED,NTR,ODT,RHB,RLH,RNH,SET,SFM,SPT,UPI,ADD CRC:ZZ HI HCP",
        "2310A": f"PRV {_PROVIDER_REF}", "2310B": _PROVIDER_REF, "2310C": _PROVIDER_REF, "2310D": _PROVIDER_REF,
        "2310E": "N3 N4 REF:0B,G2,LU", "2310F": "REF:0B,1G,G2",
        "2320": "CAS AMT:D,EAF,A8 OI MIA MOA", "2330A": "N3 N4 REF:SY",
        "2330B": "N3 N4 DTP:573 REF:2U,EI,FY,NF,G1,9F,T4,F8", "2330C": _PROVIDER_REF, "2330D": _PROVIDER_REF,
        "2330E": _PROVIDER_REF, "2330F": "REF:0B,G2,LU", "2330G": _PROVIDER_REF, "2330H": "REF:0B,1G,G2",
        "2330I": "REF:G2,LU",
        "2400": "SV2 PWK DTP:472 REF:6R,9B,9D AMT:GT,N8 NTE:TPO HCP",
        "2410": "CTP REF:VY,XZ", "2420A": _PROVIDER_REF, "2420B": _PROVIDER_REF, "2420C": _PROVIDER_REF,
        "2420D": "REF:0B,1G,G2",
        "2430": "CAS DTP:573 AMT:EAF",
    },
}
ALLOWED = {fmt: {loop: _spec(text) for loop, text in loops.items()} for fmt, loops in ALLOWED.items()}

# The loops an NM1 starts, by its entity code (NM101), at each level of the file.
LEVELS = {"20": ("2000A", {"85": "2010AA", "87": "2010AB", "PE": "2010AC"}),
          "22": ("2000B", {"IL": "2010BA", "PR": "2010BB"}),
          "23": ("2000C", {"QC": "2010CA"})}
CLAIM_PROVIDERS = {"837P": {"DN": "2310A", "P3": "2310A", "82": "2310B", "77": "2310C", "DQ": "2310D", "PW": "2310E",
                            "45": "2310F"},
                   "837I": {"71": "2310A", "72": "2310B", "ZZ": "2310C", "82": "2310D", "77": "2310E", "DN": "2310F"}}
OTHER_PAYER = {"837P": {"IL": "2330A", "PR": "2330B", "DN": "2330C", "P3": "2330C", "82": "2330D", "77": "2330E",
                        "DQ": "2330F", "85": "2330G"},
               "837I": {"IL": "2330A", "PR": "2330B", "71": "2330C", "72": "2330D", "ZZ": "2330E", "77": "2330F",
                        "82": "2330G", "DN": "2330H", "85": "2330I"}}
LINE_PROVIDERS = {"837P": {"82": "2420A", "QB": "2420B", "77": "2420C", "DQ": "2420D", "DK": "2420E", "DN": "2420F",
                           "P3": "2420F", "PW": "2420G", "45": "2420H"},
                  "837I": {"72": "2420A", "ZZ": "2420B", "82": "2420C", "DN": "2420D"}}
LINE_LOOPS = {"837P": {"LIN": "2410", "SVD": "2430", "LQ": "2440"},     # line loops not started by an NM1
              "837I": {"LIN": "2410", "SVD": "2430"}}
# Loops that may follow themselves: an 837P's 2310A, 2330C and 2420F twice (DN and P3), and the lines'
# adjudications (2430) and forms (2440). Every other loop appears once.
REPEATING = {"837P": {"2310A", "2330C", "2420F", "2430", "2440"}, "837I": {"2430"}}

# Loops the file may hold that change a value the agent reads, in a way this reader does not map:
# a person decides. Loop -> (what it is, the values concerned).
NOT_MAPPED = {
    "837P": {"2420C": ("a service facility for one line only (box 32 is for the whole claim)", ["service_facility"]),
             "2420D": ("a supervising provider for one line only (box 17 is for the whole claim)",
                       ["referring_provider"]),
             "2420F": ("a referring provider for one line only (box 17 is for the whole claim)",
                       ["referring_provider"])},
    "837I": {"2420A": ("an operating physician for one line only (FL77 is for the whole claim)",
                       ["operating_provider"]),
             "2420B": ("an other operating physician for one line only (FL78-79 are for the whole claim)",
                       ["other_providers"]),
             "2420C": ("a rendering provider for one line only (FL78-79 are for the whole claim)", ["other_providers"]),
             "2420D": ("a referring provider for one line only (FL78-79 are for the whole claim)",
                       ["other_providers"])},
}


@dataclass
class _Loop:
    name: str                   # "2010AA"
    segments: list[Segment]     # segments[0] starts the loop

    @property
    def start(self) -> Segment:
        return self.segments[0]


@dataclass
class _Line:
    loop: _Loop                                       # 2400: LX, SV1 or SV2, DTP, ...
    loops: list[_Loop] = field(default_factory=list)  # 2410, 2420x, 2430, 2440


@dataclass
class _ClaimLoops:
    claim: _Loop                                      # 2300: CLM, DTP, HI, ...
    providers: list[_Loop] = field(default_factory=list)                   # 2310x
    other_payers: list[tuple[_Loop, list[_Loop]]] = field(default_factory=list)  # 2320, with its 2330x
    lines: list[_Line] = field(default_factory=list)  # 2400


@dataclass
class _Level:
    code: str                    # HL03: 20 billing provider, 22 subscriber, 23 patient
    hl: Segment
    segments: list[Segment]      # the HL and the segments after it, up to the next HL or CLM
    loops: dict[str, _Loop] = field(default_factory=dict)  # by name: "2000B", "2010BA", ...
    problems: list[FileProblem] = field(default_factory=list)  # in its structure: every claim under it has them


# =============================================================================
# 5. One claim being read: its values' sources, its problems, and conversions
# =============================================================================


class _Reading:
    def __init__(self, fmt: str):
        self.fmt = fmt
        self.problems: list[FileProblem] = []
        self.sources: dict[str, list[int]] = {}

    def problem(self, reason: str, paths=(), seg: Segment | None = None) -> None:
        self.problems.append(FileProblem(reason, list(paths), seg.position if seg else None))

    def source(self, path: str, *segments: Segment | None) -> None:
        self.sources.setdefault(path, []).extend(s.position for s in segments if s is not None)

    # --- structure ---------------------------------------------------------

    def check_loop(self, loop: _Loop) -> None:
        """Every segment of the loop is one its loop may hold, with an allowed qualifier."""
        allowed = ALLOWED[self.fmt].get(loop.name, {})
        for seg in loop.segments[1:]:
            if seg.id not in allowed:
                self.problem(f"segment {seg.position} ({seg.id}) is not part of loop {loop.name} of an {self.fmt}",
                             seg=seg)
            elif allowed[seg.id] is not None and seg[1] not in allowed[seg.id]:
                self.problem(f"segment {seg.position}: {seg.id}01 {seg[1]!r} is not a code loop {loop.name} uses",
                             seg=seg)

    def one(self, loop: _Loop | None, seg_id: str, qualifier: str | None = None) -> Segment | None:
        """The loop's segment with this ID (and qualifier in element 1); a second one is reported."""
        if loop is None:
            return None
        found = [s for s in loop.segments[1:] if s.id == seg_id and (qualifier is None or s[1] == qualifier)]
        if len(found) > 1:
            what = f"{seg_id}*{qualifier}" if qualifier else seg_id
            self.problem(f"loop {loop.name} has {len(found)} {what} segments; it has at most one", seg=found[1])
        return found[0] if found else None

    def required(self, seg: Segment | None, what: str, paths, where: Segment | None) -> Segment | None:
        if seg is None:
            self.problem(f"{what} is missing: it is required", paths, where)
        return seg

    # --- values ----------------------------------------------------------------

    def date(self, text: str, path: str, seg: Segment) -> str | None:
        """'20260722' (D8) -> '2026-07-22'. Every date this reader reads is required where it is sent."""
        if not text:
            self.problem(f"segment {seg.position} ({seg.id}) has no date where one is required", [path], seg)
            return None
        try:
            if not re.fullmatch(r"\d{8}", text):
                raise ValueError
            value = date(int(text[:4]), int(text[4:6]), int(text[6:])).isoformat()
        except ValueError:
            self.problem(f"{text!r} is not a date (CCYYMMDD)", [path], seg)
            return None
        self.source(path, seg)
        return value

    def amount(self, text: str, path: str, seg: Segment, *, required: bool = True) -> float | None:
        """An X12 decimal: '1234.5' -> 1234.5."""
        if not text:
            if required:
                self.problem(f"segment {seg.position} ({seg.id}) has no amount where one is required", [path], seg)
            return None
        try:
            if not re.fullmatch(r"-?(\d+\.?\d*|\.\d+)", text):
                raise InvalidOperation
            exact = Decimal(text)
            value = float(exact)
        except InvalidOperation:
            self.problem(f"{text!r} is not a number", [path], seg)
            return None
        if Decimal(repr(value)) != exact:   # more digits than a number holds (15), or past its range
            self.problem(f"{text!r} has more digits than this agent can hold exactly", [path], seg)
            return None
        self.source(path, seg)
        return value

    def text(self, value: str, path: str, seg: Segment | None) -> str | None:
        if seg is not None and value:
            self.source(path, seg)
        return value or None

    def hour(self, text: str, path: str, seg: Segment) -> str | None:
        """'1500' (HHMM) -> '15'."""
        if not re.fullmatch(r"([01]\d|2[0-3])[0-5]\d", text):
            self.problem(f"{text!r} is not a time (HHMM)", [path], seg)
            return None
        self.source(path, seg)
        return text[:2]

    def phone(self, loop: _Loop | None, path: str) -> str | None:
        """The first telephone number (TE) of the loop's contacts (PER*IC, up to two):
        '4025550145' -> '(402) 555-0145'."""
        pers = [s for s in loop.segments[1:] if s.id == "PER" and s[1] == "IC"] if loop else []
        if len(pers) > 2:
            self.problem(f"loop {loop.name} has {len(pers)} PER*IC segments; it has at most two", [path], pers[2])
        numbers = [(per, per[n + 1]) for per in pers[:2] for n in (3, 5, 7) if per[n] == "TE"]
        if not numbers:
            return None
        per, d = numbers[0]
        if not re.fullmatch(r"[0-9]{10}", d):
            self.problem(f"phone {d!r} is not 10 digits", [path], per)
            return None
        self.source(path, per)
        return f"({d[:3]}) {d[3:6]}-{d[6:]}"

    def person(self, nm1: Segment, path: str, boxes=("last", "first", "middle_initial", "suffix")) -> dict | None:
        """NM1 of a person -> {last, first, middle_initial, suffix}. NM105 is a middle name: its initial.
        `boxes`: the parts of the name the claim has at `path`."""
        if nm1[2] != "1":
            self.problem(f"NM102 is {nm1[2]!r}: a person (1) is expected here", [f"{path}.{box}" for box in boxes],
                         nm1)
            return None
        self.source(path, nm1)
        return {"last": nm1[3] or None, "first": nm1[4] or None, "middle_initial": nm1[5][:1] or None,
                "suffix": nm1[7] or None}

    def provider_name(self, nm1: Segment, path: str, *, organization: bool = False) -> str | None:
        """An organization's name (NM102 2), or a person's as the form prints it: 'FIRST MI LAST'.
        `organization`: the loop names an organization only (a payer, a facility)."""
        if organization and nm1[2] != "2":
            self.problem(f"NM102 is {nm1[2]!r}: an organization (2) is expected here", [path], nm1)
            return None
        self.source(path, nm1)
        if nm1[2] == "2":
            return nm1[3] or None
        if nm1[2] == "1":
            return " ".join(p for p in (nm1[4], nm1[5][:1], nm1[3], nm1[7]) if p) or None
        self.problem(f"NM102 is {nm1[2]!r}: a person (1) or an organization (2) is expected", [path], nm1)
        return None

    def identifier(self, nm1: Segment, path: str, qualifiers: set[str], what: str, *, required: bool) -> str | None:
        """NM109, after NM108: they come in pairs, and NM108 says what kind of ID it is."""
        qualifier, value = nm1[8], nm1[9]
        if qualifier and not value:
            self.problem(f"NM108 {qualifier!r} is sent without NM109 ({what}): NM108 and NM109 come in pairs"
                         + (", and the ID is required" if required else ""), [path], nm1)
            return None
        if value and not qualifier:
            self.problem(f"NM109 {value!r} ({what}) is sent without NM108: NM108 and NM109 come in pairs", [path], nm1)
            return None
        if not value:
            if required:
                self.problem(f"{what} (NM108, NM109) is missing: it is required", [path], nm1)
            return None
        if qualifier not in qualifiers:
            self.problem(f"NM108 is {qualifier!r}: {what} is expected with {' or '.join(sorted(qualifiers))}",
                         [path], nm1)
            return None
        self.source(path, nm1)
        return value

    def address(self, loop: _Loop | None, path: str, *, required: bool, has_line2: bool = True) -> dict:
        """N3 and N4 -> {line1, line2, city, state, zip}; a 9-digit ZIP as '68102-1234'."""
        n3, n4 = self.one(loop, "N3"), self.one(loop, "N4")
        blank = {"line1": None, "line2": None, "city": None, "state": None, "zip": None}
        if not has_line2:
            del blank["line2"]
        n3_boxes = [f"{path}.{key}" for key in ("line1", "line2") if key in blank]
        n4_boxes = [f"{path}.{key}" for key in ("city", "state", "zip")]
        if n3 is None and n4 is None:
            if required and loop is not None:
                self.problem(f"the address (N3, N4) of loop {loop.name} is missing: it is required",
                             n3_boxes + n4_boxes, loop.start)
            return blank
        if n3 is None or n4 is None:
            self.problem(f"loop {loop.name} has {'N4' if n3 is None else 'N3'} without "
                         f"{'N3' if n3 is None else 'N4'}: an address has both", n3_boxes if n3 is None else n4_boxes,
                         loop.start)
        out = dict(blank)
        for seg, n, box, what in ((n3, 1, "line1", "address line"), (n4, 1, "city", "city"),
                                  (n4, 2, "state", "state"), (n4, 3, "zip", "ZIP code")):
            if seg is not None and not seg[n]:   # N402, N403: required for a US address, the only kind read
                self.problem(f"segment {seg.position} ({seg.id}0{n}) has no {what} where one is required",
                             [f"{path}.{box}"], seg)
        if n3 is not None:
            out["line1"] = self.text(n3[1], f"{path}.line1", n3)
            if n3[2]:
                if has_line2:
                    out["line2"] = self.text(n3[2], f"{path}.line2", n3)
                else:
                    self.problem(f"N302 {n3[2]!r}: a second address line has no place in this box", [f"{path}.line1"],
                                 n3)
        if n4 is not None:
            out["city"] = self.text(n4[1], f"{path}.city", n4)
            out["state"] = self.text(n4[2], f"{path}.state", n4)
            zip_code = n4[3]
            out["zip"] = self.text(f"{zip_code[:5]}-{zip_code[5:]}" if re.fullmatch(r"\d{9}", zip_code) else zip_code,
                                   f"{path}.zip", n4)
            if n4[4] and n4[4] != "US":
                self.problem(f"N404 {n4[4]!r}: an address outside the US has no place on the form", [path], n4)
        return out

    def demographics(self, dmg: Segment | None, path: str, sexes: set[str]) -> tuple[str | None, str | None]:
        """DMG -> (birth date, sex)."""
        if dmg is None:
            return None, None
        born = self.date(dmg[2], f"{path}.date_of_birth", dmg)
        sex = dmg[3] or None
        if sex is not None and sex not in sexes:
            self.problem(f"DMG03 {sex!r}: the form has no box for this sex code", [f"{path}.sex"], dmg)
            sex = None
        elif sex is not None:
            self.source(f"{path}.sex", dmg)
        return born, sex

    def diagnosis(self, code: str, path: str, seg: Segment) -> str | None:
        """'E1165' -> 'E11.65'. X12 sends codes without the decimal point: it goes after the third
        character of a code of letters and digits. Anything else is kept as sent, for the checks to judge."""
        if not code:
            self.problem("a diagnosis code is missing", [path], seg)
            return None
        if "." in code:
            self.problem(f"diagnosis code {code!r} is sent with a decimal point: X12 sends codes without it",
                         [path], seg)
        self.source(path, seg)
        if "." in code or len(code) <= 3 or not (code.isascii() and code.isalnum()):
            return code
        return f"{code[:3]}.{code[3:]}"


# =============================================================================
# 6. The file's hierarchy: HL levels, claims and their loops
# =============================================================================


def _levels_and_claims(t: _Transaction, fmt: str, problems: list[FileProblem]) -> list[tuple]:
    """(billing level, subscriber level, patient level or None, the claim's segments) for each CLM."""
    def problem(reason, seg):
        problems.append(FileProblem(reason, segment=seg.position))

    header, levels, claims = [], {}, []
    current, at = None, {"20": None, "22": None}
    claim_segments, skipping = None, False
    for seg in t.body:
        if seg.id == "HL":
            claim_segments, skipping = None, False
            hl_id, parent, code = seg[1], seg[2], seg[3]
            if hl_id != str(len(levels) + 1):
                problem(f"HL01 is {hl_id!r}, expected {len(levels) + 1}: the levels are numbered from 1", seg)
            if code not in LEVELS:
                problem(f"HL03 is {code!r}: an {fmt} has levels 20, 22 and 23; what follows, up to the next HL, "
                        "was not read", seg)
                current, skipping = None, True
                levels[hl_id] = _Level(code, seg, [seg])
                continue
            expected_parent = {"20": "", "22": at["20"] and at["20"].hl[1], "23": at["22"] and at["22"].hl[1]}[code]
            if parent != (expected_parent or ""):
                problem(f"HL02 is {parent!r}: level {code} belongs under the "
                        f"{'billing provider' if code == '22' else 'subscriber' if code == '23' else 'file'} "
                        f"before it", seg)
            current = _Level(code, seg, [seg])
            levels[hl_id] = current
            if code == "20":
                at = {"20": current, "22": None}
            elif code == "22":
                at["22"] = current
        elif skipping:
            continue
        elif seg.id == "CLM":
            if current is None or current.code == "20" or at["20"] is None or at["22"] is None:
                problem(f"the claim at segment {seg.position} is not under a billing provider and a subscriber "
                        "(HL 20, then 22): it was not read", seg)
                claim_segments, skipping = None, True
                continue
            claim_segments = [seg]
            patient = current if current.code == "23" else None
            claims.append((at["20"], at["22"], patient, claim_segments))
        elif claim_segments is not None:
            claim_segments.append(seg)
        elif current is not None:
            current.segments.append(seg)
        else:
            header.append(seg)

    # HL04 says whether a level has levels under it
    for level in levels.values():
        has_children = any(other.hl[2] == level.hl[1] for other in levels.values())
        if level.code in LEVELS and level.hl[4] != ("1" if has_children else "0"):
            problem(f"HL04 is {level.hl[4]!r}, but level {level.hl[1]} {'has' if has_children else 'has no'} levels "
                    "under it", level.hl)
    for seg in header:
        if seg.id not in ("BHT", "NM1", "PER") or (seg.id == "NM1" and seg[1] not in ("41", "40")):
            problem(f"segment {seg.position} ({seg.id}) is not part of the 837's header (BHT, submitter, receiver)",
                    seg)
    if not any(s.id == "BHT" for s in header):
        problems.append(FileProblem("the transaction has no BHT segment: it is required", segment=t.st.position))
    if not claims:
        problems.append(FileProblem("the transaction holds no claim (CLM)", segment=t.st.position))
    return claims


def _split_level(level: _Level, fmt: str) -> None:
    """A level's own loop (2000A, 2000B, 2000C) and the NM1 loops in it (2010AA, ...), checked."""
    reading = _Reading(fmt)
    own, starts = LEVELS[level.code]
    loop = _Loop(own, [level.segments[0]])
    level.loops[own] = loop
    for seg in level.segments[1:]:
        if seg.id == "NM1":
            name = starts.get(seg[1])
            if name is None:
                reading.problem(f"segment {seg.position}: NM1*{seg[1]} is not part of loop {own}", seg=seg)
                name = f"NM1*{seg[1]}"
            elif name in level.loops or name < loop.name:
                reading.problem(f"segment {seg.position}: loop {name} is repeated or out of order", seg=seg)
            loop = _Loop(name, [seg])
            level.loops.setdefault(name, loop)
        else:
            loop.segments.append(seg)
    for loop in level.loops.values():
        if loop.name in ALLOWED[fmt]:
            reading.check_loop(loop)
    level.problems = reading.problems


def _split_claim(segments: list[Segment], reading: _Reading) -> _ClaimLoops:
    """The claim's loops: 2300, then 2310x, 2320 with 2330x, and 2400 lines with 2410-2440."""
    fmt = reading.fmt
    out = _ClaimLoops(_Loop("2300", [segments[0]]))
    loop, stage, last = out.claim, "claim", "2300"

    def new(name, seg):
        nonlocal last
        if name < last or (name == last and name not in REPEATING[fmt]):
            reading.problem(f"segment {seg.position}: loop {name} is repeated or out of order (after {last})", seg=seg)
        last = name
        return _Loop(name, [seg])

    for seg in segments[1:]:
        if seg.id == "LX":
            loop, stage, last = _Loop("2400", [seg]), "line", "2400"
            out.lines.append(_Line(loop))
        elif seg.id == "SBR" and stage != "line":
            loop, stage, last = _Loop("2320", [seg]), "other", "2320"
            out.other_payers.append((loop, []))
        elif seg.id == "NM1" or (stage == "line" and seg.id in LINE_LOOPS[fmt]):
            table = {"claim": CLAIM_PROVIDERS, "other": OTHER_PAYER, "line": LINE_PROVIDERS}[stage][fmt]
            name = LINE_LOOPS[fmt][seg.id] if seg.id in LINE_LOOPS[fmt] else table.get(seg[1])
            if name is None:
                reading.problem(f"segment {seg.position}: NM1*{seg[1]} is not part of an {fmt} "
                                f"{'claim' if stage == 'claim' else 'other payer' if stage == 'other' else 'line'}",
                                seg=seg)
                loop = _Loop(f"NM1*{seg[1]}", [seg])  # its segments are not checked: the NM1 is reported
                continue
            loop = new(name, seg)
            if stage == "claim":
                out.providers.append(loop)
            elif stage == "other":
                out.other_payers[-1][1].append(loop)
            else:
                out.lines[-1].loops.append(loop)
        else:
            loop.segments.append(seg)
    return out


def _check_claim_loops(reading: _Reading, loops: _ClaimLoops) -> None:
    """Every loop of the claim holds only what it may; loops that change a value in a way not mapped are reported."""
    every = [loops.claim, *loops.providers]
    for payer, below in loops.other_payers:
        every += [payer, *below]
    for line in loops.lines:
        every += [line.loop, *line.loops]
    for loop in every:
        if loop.name in ALLOWED[reading.fmt]:
            reading.check_loop(loop)
        elif not loop.name.startswith("NM1*"):   # (an NM1 no loop starts is reported already)
            reading.problem(f"segment {loop.start.position}: loop {loop.name} is not part of an {reading.fmt}",
                            seg=loop.start)
        if loop.name in NOT_MAPPED[reading.fmt]:
            what, paths = NOT_MAPPED[reading.fmt][loop.name]
            reading.problem(f"loop {loop.name} names {what}: this reader does not map it", paths, loop.start)
    rows = ["payers", "insureds"] if reading.fmt == "837I" else []   # an 837P's other payers are not read
    for payer, below in loops.other_payers:
        names = {l.name for l in below}
        for name, what in (("2330A", "the other payer's subscriber"), ("2330B", "the other payer")):
            if name not in names:
                reading.problem(f"{what} (loop {name}) is missing: it is required", rows, payer.start)
        if not any(s.id == "OI" for s in payer.segments[1:]):
            reading.problem("OI (the other payer's assignment and release) is missing: it is required", rows,
                            payer.start)
        for loop in below:   # an other payer's providers (2330C on) are named by NM101 and NM102 alone
            if loop.name not in ("2330A", "2330B") and any(loop.start.elements[3:]):
                reading.problem(f"segment {loop.start.position}: NM1*{loop.start[1]} in loop {loop.name} (an other "
                                "payer's provider) carries a name or an ID, which the 837 sends there only as NM101 "
                                "and NM102: is it a provider of the claim, out of place after the other payers?",
                                seg=loop.start)


# =============================================================================
# 7. The 837P as a CMS-1500 claim
# =============================================================================

INSURANCE_TYPES = {"MB": "MEDICARE", "MC": "MEDICAID", "CH": "TRICARE", "CI": "GROUP HEALTH PLAN",
                   "BL": "GROUP HEALTH PLAN", "16": "GROUP HEALTH PLAN"}   # SBR09 -> box 1 (mapping, section 2)
RELATIONSHIPS = {"01": "spouse", "19": "child", "G8": "other"}             # PAT01 -> box 6 ("self" is SBR02 18)
POINTER_LETTERS = "ABCDEFGHIJKL"
NO_NAME = {"last": None, "first": None, "middle_initial": None, "suffix": None}   # the patient's name is required


def _cms1500(r: _Reading, billing: _Level, subscriber: _Level, patient: _Level | None, loops: _ClaimLoops) -> dict:
    claim, clm = loops.claim, loops.claim.start
    b_loop, s_head = billing.loops.get("2010AA"), subscriber.loops["2000B"]
    s_loop, payer_loop = subscriber.loops.get("2010BA"), subscriber.loops.get("2010BB")
    p_loop = patient.loops.get("2010CA") if patient else None
    r.required(b_loop, "the billing provider (loop 2010AA)", ["billing_provider"], billing.hl)
    r.required(s_loop, "the subscriber (loop 2010BA)", ["insured"] if patient else ["insured", "patient"],
               subscriber.hl)
    r.required(payer_loop, "the payer (loop 2010BB)", ["payer"], subscriber.hl)
    if patient:
        r.required(p_loop, "the patient (loop 2010CA)", ["patient"], patient.hl)
    currency = r.one(billing.loops["2000A"], "CUR")
    if currency is not None and currency[2] != "USD":
        r.problem(f"amounts are in {currency[2]!r} (CUR02), not US dollars", [], currency)

    # payer and box 1
    payer = {"name": None, "address": r.address(payer_loop, "payer.address", required=False)}
    if payer_loop:
        payer["name"] = r.provider_name(payer_loop.start, "payer.name", organization=True)
        r.identifier(payer_loop.start, "payer", {"PI", "XV"}, "the payer ID", required=True)
    sbr = r.required(r.one(s_head, "SBR"), "SBR (the subscriber's insurance)",
                     ["insured", "insurance_type", "patient.relationship_to_insured"], subscriber.hl)
    insurance_type = None
    if sbr is not None:
        insurance_type = INSURANCE_TYPES.get(sbr[9])
        if insurance_type is None:
            r.problem(f"SBR09 (claim filing indicator) is {sbr[9]!r}: no box 1 check box is mapped to it",
                      ["insurance_type"], sbr)
        else:
            r.source("insurance_type", sbr)

    # insured (boxes 1a, 4, 7, 11) and patient (2, 3, 5, 6)
    insured = {"id": None, "name": None, "date_of_birth": None, "sex": None,
               "policy_group_or_feca_number": None, "insurance_plan_name": None}
    if s_loop:
        insured["id"] = r.identifier(s_loop.start, "insured.id", {"MI", "II"}, "the subscriber's member ID",
                                     required=True)
        insured["name"] = r.person(s_loop.start, "insured.name")
        insured["date_of_birth"], insured["sex"] = r.demographics(r.one(s_loop, "DMG"), "insured", {"M", "F"})
    if sbr is not None:
        insured["policy_group_or_feca_number"] = r.text(sbr[3], "insured.policy_group_or_feca_number", sbr)
        insured["insurance_plan_name"] = r.text(sbr[4], "insured.insurance_plan_name", sbr)
    is_subscriber = patient is None
    who = s_loop if is_subscriber else p_loop
    relationship = None
    if is_subscriber:
        if sbr is not None and sbr[2] != "18":
            r.problem(f"the claim is under the subscriber, so the patient is the subscriber, but SBR02 is "
                      f"{sbr[2]!r}, not 18 (self)", ["patient.relationship_to_insured"], sbr)
        elif sbr is not None:
            relationship = "self"
            r.source("patient.relationship_to_insured", sbr)
    else:
        if sbr is not None and sbr[2]:
            r.problem(f"SBR02 is {sbr[2]!r}, but the claim has its own patient level (2000C): SBR02 is sent only "
                      "when the patient is the subscriber", ["patient.relationship_to_insured"], sbr)
        pat = r.required(r.one(patient.loops["2000C"], "PAT"), "PAT (the patient's relationship to the subscriber)",
                         ["patient.relationship_to_insured"], patient.hl)
        if pat is not None:
            relationship = RELATIONSHIPS.get(pat[1])
            if relationship is None:
                r.problem(f"PAT01 is {pat[1]!r}: no box 6 check box is mapped to it",
                          ["patient.relationship_to_insured"], pat)
            else:
                r.source("patient.relationship_to_insured", pat)
    if not clm[1]:
        r.problem("CLM01 (the patient's account number) is missing: it is required", ["patient.account_number"], clm)
    patient_out = {"name": dict(NO_NAME), "date_of_birth": None, "sex": None,
                   "address": r.address(who, "patient.address", required=True),
                   "relationship_to_insured": relationship, "account_number": r.text(clm[1], "patient.account_number", clm)}
    if who:
        patient_out["name"] = r.person(who.start, "patient.name") or dict(NO_NAME)
        dmg = r.one(who, "DMG")
        if dmg is None:
            r.problem("the patient's birth date and sex (DMG) are missing: they are required", ["patient.date_of_birth",
                                                                                                 "patient.sex"], who.start)
        patient_out["date_of_birth"], patient_out["sex"] = r.demographics(dmg, "patient", {"M", "F"})

    # diagnoses (box 21): one HI segment, ABK then ABF; a pointer n (SV107) names its element n, so a code
    # missing or elsewhere would make the pointers name the wrong codes
    pointed = ["diagnosis_codes", *(f"service_lines[{i}].diagnosis_pointers" for i in range(len(loops.lines)))]
    his = [s for s in claim.segments[1:] if s.id == "HI"]
    in_box21 = [hi.position for hi in his if any(hi.parts(n)[:1] in (["ABK"], ["ABF"])
                                                 for n in range(1, len(hi.elements)))]
    if len(in_box21) > 1:
        r.problem(f"the diagnosis codes are in {len(in_box21)} HI segments (segments "
                  f"{', '.join(map(str, in_box21))}): an 837P sends them in one, whose elements the pointers (SV107) "
                  "name", pointed, next(hi for hi in his if hi.position == in_box21[1]))
    codes, icd9 = [], None
    for hi in his:
        for n in range(1, len(hi.elements)):
            parts = hi.parts(n)
            qualifier = parts[0] if parts else ""
            code = parts[1] if len(parts) > 1 else ""
            if (qualifier in ("ABK", "ABF") and not code) or (not qualifier and hi.position in in_box21):
                r.problem(f"segment {hi.position}: HI{n:02} has no diagnosis code: the codes after it would move up "
                          "a letter, and the pointers (SV107) would name the wrong codes", pointed, hi)
            elif qualifier in ("ABK", "ABF"):
                if (qualifier == "ABK") != (not codes):
                    r.problem(f"segment {hi.position}: {qualifier} out of place: the principal diagnosis (ABK) comes "
                              "first, then the others (ABF)", ["diagnosis_codes"], hi)
                codes.append(r.diagnosis(code, f"diagnosis_codes[{len(codes)}]", hi))
            elif qualifier in ("BK", "BF"):
                icd9 = icd9 or hi
            elif qualifier not in ("BP", "BO", "BG"):          # anesthesia procedures, condition codes: not read
                r.problem(f"segment {hi.position}: HI code list {qualifier!r} is not one an 837P uses", seg=hi)
    if icd9 is not None:
        r.problem("ICD-9 diagnosis codes (BK, BF): this agent reads ICD-10 claims", ["diagnosis_codes"], icd9)
    elif not codes:
        r.problem("the principal diagnosis (HI*ABK) is missing: it is required", ["diagnosis_codes"], clm)
    if len(codes) > 12:
        r.problem(f"{len(codes)} diagnosis codes: box 21 and the 837P hold 12", ["diagnosis_codes"], clm)

    # place of service (CLM05) and the providers for the whole claim
    clm05 = clm.parts(5)
    claim_pos = ""                    # a line without its own place of service (SV105) has the claim's
    if len(clm05) >= 3 and clm05[1] == "B" and clm05[0]:
        claim_pos = clm05[0]
    else:
        r.problem(f"CLM05 is {clm[5]!r}: an 837P sends the place of service, B and the claim frequency",
                  ["service_lines"], clm)
    box17, rendering = [], None
    for loop in loops.providers:
        nm1 = loop.start
        if nm1[1] in ("DN", "DQ"):
            box17.append((nm1[1], nm1, loop))
        elif nm1[1] == "P3":
            r.problem("a primary care provider (2310A NM1*P3): box 17 has no qualifier for it", ["referring_provider"],
                      nm1)
        elif nm1[1] == "82":
            rendering = loop
    facility_loop = next((l for l in loops.providers if l.name == "2310C"), None)

    # service lines (box 24)
    lines, ordering = [], []
    for i, line in enumerate(loops.lines):
        base = f"service_lines[{i}]"
        lx, sv1 = line.loop.start, r.one(line.loop, "SV1")
        number = lx[1]
        if number != str(i + 1):
            r.problem(f"LX01 is {number!r}, expected {i + 1}: lines are numbered from 1", [f"{base}.line_number"], lx)
        out = {"line_number": i + 1 if _int(number) is None else _int(number), "date_from": None, "date_to": None,
               "place_of_service": None, "procedure_code": None, "modifiers": [], "diagnosis_pointers": [],
               "charges": None, "units": None, "rendering_provider_npi": None}
        r.source(f"{base}.line_number", lx)
        if r.required(sv1, "SV1 (the service)", [base], lx) is not None:
            sv101 = sv1.parts(1)
            if not sv101 or sv101[0] != "HC":
                r.problem(f"SV101 is {sv1[1]!r}: an HCPCS or CPT code (HC) is expected", [f"{base}.procedure_code"],
                          sv1)
            else:
                out["procedure_code"] = r.text(sv101[1] if len(sv101) > 1 else "", f"{base}.procedure_code", sv1)
                if out["procedure_code"] is None:
                    r.problem("SV101 has the qualifier HC but no procedure code", [f"{base}.procedure_code"], sv1)
                out["modifiers"] = [m for m in sv101[2:6] if m]
                if out["modifiers"]:
                    r.source(f"{base}.modifiers", sv1)
            out["charges"] = r.amount(sv1[2], f"{base}.charges", sv1)
            if sv1[3] not in ("UN", "MJ"):
                r.problem(f"SV103 is {sv1[3]!r}: units (UN) or minutes (MJ) are expected", [f"{base}.units"], sv1)
            else:
                out["units"] = r.amount(sv1[4], f"{base}.units", sv1)
            out["place_of_service"] = r.text(sv1[5] or claim_pos, f"{base}.place_of_service",
                                             sv1 if sv1[5] else clm)
            if not sv1.parts(7):
                r.problem("SV107 (the diagnosis pointer) is missing: it is required", [f"{base}.diagnosis_pointers"],
                          sv1)
            for p in sv1.parts(7):
                if _int(p) is not None and 1 <= _int(p) <= 12:
                    out["diagnosis_pointers"].append(POINTER_LETTERS[_int(p) - 1])
                else:
                    r.problem(f"SV107 pointer {p!r} is not a number from 1 to 12", [f"{base}.diagnosis_pointers"], sv1)
            if out["diagnosis_pointers"]:
                r.source(f"{base}.diagnosis_pointers", sv1)
        dtp = r.required(r.one(line.loop, "DTP", "472"), "the service date (DTP*472)", [f"{base}.date_from"], lx)
        if dtp is not None:
            if dtp[2] == "D8":
                out["date_from"] = out["date_to"] = r.date(dtp[3], f"{base}.date_from", dtp)
                r.source(f"{base}.date_to", dtp)
            elif dtp[2] == "RD8" and re.fullmatch(r"\d{8}-\d{8}", dtp[3]):
                out["date_from"] = r.date(dtp[3][:8], f"{base}.date_from", dtp)
                out["date_to"] = r.date(dtp[3][9:], f"{base}.date_to", dtp)
            else:
                r.problem(f"DTP*472 is {dtp[2]}*{dtp[3]!r}: a date (D8) or a date range (RD8) is expected",
                          [f"{base}.date_from", f"{base}.date_to"], dtp)
        line_rendering = next((l for l in line.loops if l.name == "2420A"), None)
        source = line_rendering or rendering
        if source is not None:
            out["rendering_provider_npi"] = r.identifier(source.start, f"{base}.rendering_provider_npi", {"XX"},
                                                         "the rendering provider's NPI", required=False)
        ordering.append(next((l for l in line.loops if l.name == "2420E"), None))
        lines.append(out)
    if not lines:
        r.problem("the claim has no service line (LX, SV1): one is required", ["service_lines"], clm)

    # box 17: one provider for the claim: referring (2310A), supervising (2310D) or ordering (2420E, every line)
    if any(ordering):
        if not all(ordering) or len({tuple(o.start.elements[2:10]) for o in ordering}) != 1:
            r.problem("the ordering provider (2420E) is not the same on every line: box 17 holds one provider for "
                      "the claim", ["referring_provider"], next(o for o in ordering if o).start)
        else:
            box17.append(("DK", ordering[0].start, ordering[0]))
    referring = None
    if len(box17) > 1:
        r.problem(f"the claim names {len(box17)} providers for box 17 ({', '.join(q for q, _, _ in box17)}): box 17 "
                  "holds one", ["referring_provider"], box17[1][1])
    elif box17:
        qualifier, nm1, _ = box17[0]
        referring = {"qualifier": qualifier, "name": r.provider_name(nm1, "referring_provider.name"),
                     "npi": r.identifier(nm1, "referring_provider.npi", {"XX"}, "the provider's NPI", required=False)}
        r.source("referring_provider.qualifier", nm1)

    # service facility (box 32), billing provider (box 33) and tax ID (box 25)
    facility = None
    if facility_loop:
        nm1 = facility_loop.start
        facility = {"name": r.provider_name(nm1, "service_facility.name", organization=True),
                    "address": r.address(facility_loop, "service_facility.address", required=True),
                    "npi": r.identifier(nm1, "service_facility.npi", {"XX"}, "the facility's NPI", required=False)}
    billing_out = {"name": None, "address": r.address(b_loop, "billing_provider.address", required=True),
                   "phone": r.phone(b_loop, "billing_provider.phone"), "npi": None}
    tax = {"number": None, "type": None}
    if b_loop:
        billing_out["name"] = r.provider_name(b_loop.start, "billing_provider.name")
        billing_out["npi"] = r.identifier(b_loop.start, "billing_provider.npi", {"XX"}, "the billing provider's NPI",
                                          required=False)
        ein, ssn = r.one(b_loop, "REF", "EI"), r.one(b_loop, "REF", "SY")
        if ein is not None and ssn is not None:
            r.problem("the billing provider has both an EIN and an SSN: box 25 holds one", ["federal_tax_id"], ssn)
        elif ein is not None or ssn is not None:
            ref = ein or ssn
            tax = {"number": r.text(ref[2], "federal_tax_id.number", ref), "type": "EIN" if ein else "SSN"}
            r.source("federal_tax_id.type", ref)
        else:
            r.problem("the billing provider's tax ID (REF*EI or REF*SY) is missing: it is required",
                      ["federal_tax_id"], b_loop.start)

    amt = r.one(claim, "AMT", "F5")
    return {
        "payer": payer, "insurance_type": insurance_type, "insured": insured, "patient": patient_out,
        "diagnosis_codes": codes, "service_lines": lines, "referring_provider": referring,
        "federal_tax_id": tax, "service_facility": facility, "billing_provider": billing_out,
        "total_charge": r.amount(clm[2], "total_charge", clm),
        "amount_paid": r.amount(amt[2], "amount_paid", amt) if amt else None,
    }


# =============================================================================
# 8. The 837I as a UB-04 claim
# =============================================================================

UB_RELATIONSHIPS = {"01", "18", "19", "20", "21", "39", "40", "53", "G8"}  # FL59 codes = X12 relationship codes
RESPONSIBILITY = "PST"           # SBR01: primary, secondary, tertiary payer -> FL50 rows A, B, C
POA = {"Y", "N", "U", "W"}


@dataclass
class _PayerRow:
    """A UB-04 payer row (FL50-62) being read. Its place (row A, B or C) is known once every row is."""
    responsibility: str                  # SBR01: P, S or T
    sbr: Segment | None
    payer: _Loop | None                  # 2010BB, or an other payer's 2330B
    insured: _Loop | None                # 2010BA, or an other payer's 2330A
    relationship: str | None = None
    relationship_from: Segment | None = None
    paid: Segment | None = None          # 2320 AMT*D: prior payments
    issues: list[tuple] = field(default_factory=list)   # (reason, "payers" or "insureds", value or "", segment)

    def issue(self, reason: str, kind: str, name: str, seg: Segment | None) -> None:
        self.issues.append((reason, kind, name, seg))


def _ub04(r: _Reading, billing: _Level, subscriber: _Level, patient: _Level | None, loops: _ClaimLoops) -> dict:
    claim, clm = loops.claim, loops.claim.start
    b_loop, s_head = billing.loops.get("2010AA"), subscriber.loops["2000B"]
    s_loop, payer_loop = subscriber.loops.get("2010BA"), subscriber.loops.get("2010BB")
    p_loop = patient.loops.get("2010CA") if patient else None
    r.required(b_loop, "the billing provider (loop 2010AA)", ["billing_provider"], billing.hl)
    if patient:
        r.required(p_loop, "the patient (loop 2010CA)", ["patient"], patient.hl)
    currency = r.one(billing.loops["2000A"], "CUR")
    if currency is not None and currency[2] != "USD":
        r.problem(f"amounts are in {currency[2]!r} (CUR02), not US dollars", [], currency)

    # billing provider (FL1, FL5, FL56)
    billing_out = {"name": None, "address": r.address(b_loop, "billing_provider.address", required=True,
                                                      has_line2=False),
                   "phone": r.phone(b_loop, "billing_provider.phone"), "npi": None}
    tax_id = None
    if b_loop:
        billing_out["name"] = r.provider_name(b_loop.start, "billing_provider.name", organization=True)
        billing_out["npi"] = r.identifier(b_loop.start, "billing_provider.npi", {"XX"}, "the billing provider's NPI",
                                          required=False)
        ein = r.required(r.one(b_loop, "REF", "EI"), "the billing provider's tax ID (REF*EI)", ["federal_tax_id"],
                         b_loop.start)
        if ein is not None:   # FL5 prints the hyphen: '26-8780500'
            tax_id = r.text(f"{ein[2][:2]}-{ein[2][2:]}" if re.fullmatch(r"\d{9}", ein[2]) else ein[2],
                            "federal_tax_id", ein)

    # the claim (FL3a, FL4, FL6, FL12-17, FL3b)
    clm05 = clm.parts(5)
    type_of_bill = None
    if len(clm05) >= 3 and re.fullmatch(r"\d\d", clm05[0]) and clm05[1] == "A" and re.fullmatch(r"\w", clm05[2]):
        type_of_bill = r.text(f"0{clm05[0]}{clm05[2]}", "type_of_bill", clm)
    else:
        r.problem(f"CLM05 is {clm[5]!r}: an 837I sends the facility type (2 digits), A and the claim frequency",
                  ["type_of_bill"], clm)
    period = {"from": None, "through": None}
    dtp = r.required(r.one(claim, "DTP", "434"), "the statement period (DTP*434)", ["statement_period"], clm)
    if dtp is not None:
        if dtp[2] == "RD8" and re.fullmatch(r"\d{8}-\d{8}", dtp[3]):
            period = {"from": r.date(dtp[3][:8], "statement_period.from", dtp),
                      "through": r.date(dtp[3][9:], "statement_period.through", dtp)}
        else:
            r.problem(f"DTP*434 is {dtp[2]}*{dtp[3]!r}: a date range (RD8) is expected", ["statement_period"], dtp)
    admission = {"date": None, "hour": None, "type": None, "point_of_origin": None}
    dtp = r.one(claim, "DTP", "435")
    if dtp is not None:
        if dtp[2] == "DT" and re.fullmatch(r"\d{12}", dtp[3]):
            admission["date"] = r.date(dtp[3][:8], "admission.date", dtp)
            admission["hour"] = r.hour(dtp[3][8:], "admission.hour", dtp)
        elif dtp[2] == "D8":
            admission["date"] = r.date(dtp[3], "admission.date", dtp)
        else:
            r.problem(f"DTP*435 is {dtp[2]}*{dtp[3]!r}: a date and time (DT) or a date (D8) is expected",
                      ["admission.date", "admission.hour"], dtp)
    discharge_hour = None
    dtp = r.one(claim, "DTP", "096")
    if dtp is not None:
        if dtp[2] == "TM":
            discharge_hour = r.hour(dtp[3], "discharge_hour", dtp)
        else:
            r.problem(f"DTP*096 is {dtp[2]}*{dtp[3]!r}: a time (TM) is expected", ["discharge_hour"], dtp)
    cl1 = r.required(r.one(claim, "CL1"), "CL1 (admission type, point of origin, discharge status)",
                     ["admission.type", "admission.point_of_origin", "patient_discharge_status"], clm)
    status = None
    if cl1 is not None:
        admission["type"] = r.text(cl1[1], "admission.type", cl1)
        admission["point_of_origin"] = r.text(cl1[2], "admission.point_of_origin", cl1)
        status = r.text(cl1[3], "patient_discharge_status", cl1)
    mrn = r.one(claim, "REF", "EA")

    # payer and insured rows (FL50-51, FL54, FL58-62): the subscriber's insurance (2000B) and the other payers
    # (2320), as rows A, B and C in the order of their responsibility (SBR01: P, S, T). A row's problems get
    # their paths once the row's place is known.
    sbr = r.one(s_head, "SBR")
    is_subscriber = patient is None
    first = _PayerRow(sbr[1] if sbr else "", sbr, payer_loop, s_loop)
    if sbr is None:
        first.issue("SBR (the subscriber's insurance) is missing: it is required", "insureds", "", subscriber.hl)
    if s_loop is None:
        first.issue("the subscriber (loop 2010BA) is missing: it is required", "insureds", "", subscriber.hl)
    if payer_loop is None:
        first.issue("the payer (loop 2010BB) is missing: it is required", "payers", "", subscriber.hl)
    if is_subscriber:
        if sbr is not None and sbr[2] != "18":
            first.issue(f"the claim is under the subscriber, so the patient is the subscriber, but SBR02 is "
                        f"{sbr[2]!r}, not 18 (self)", "insureds", "relationship_code", sbr)
        elif sbr is not None:
            first.relationship, first.relationship_from = "18", sbr
    else:
        if sbr is not None and sbr[2]:
            first.issue(f"SBR02 is {sbr[2]!r}, but the claim has its own patient level (2000C): SBR02 is sent only "
                        "when the patient is the subscriber", "insureds", "relationship_code", sbr)
        pat = r.one(patient.loops["2000C"], "PAT")
        if pat is None:
            first.issue("PAT (the patient's relationship to the subscriber) is missing: it is required", "insureds",
                        "relationship_code", patient.hl)
        elif pat[1] in UB_RELATIONSHIPS:
            first.relationship, first.relationship_from = pat[1], pat
        else:
            first.issue(f"PAT01 is {pat[1]!r}: not a relationship code FL59 uses", "insureds", "relationship_code",
                        pat)
    rows = [first]
    for payer, below in loops.other_payers:
        sbr2 = payer.start
        named = {l.name: l for l in below}      # a missing 2330A, 2330B or OI is reported by _check_claim_loops
        row = _PayerRow(sbr2[1], sbr2, named.get("2330B"), named.get("2330A"), paid=r.one(payer, "AMT", "D"))
        if sbr2[2] in UB_RELATIONSHIPS:
            row.relationship, row.relationship_from = sbr2[2], sbr2
        else:
            row.issue(f"SBR02 of the other payer is {sbr2[2]!r}: a relationship code FL59 uses is required",
                      "insureds", "relationship_code", sbr2)
        rows.append(row)
    responsibilities = [row.responsibility for row in rows]
    if sorted(responsibilities) != sorted(RESPONSIBILITY[:len(rows)]):
        r.problem(f"the payers' responsibilities (SBR01) are {responsibilities}: rows A, B and C (FL50) are the "
                  "primary, secondary and tertiary payers (P, S, T), one each, from the primary on, so they cannot be "
                  "placed", ["payers", "insureds"], sbr or subscriber.hl)
    else:
        rows.sort(key=lambda row: RESPONSIBILITY.index(row.responsibility))
    payers, insureds = [], []
    for i, row in enumerate(rows):
        p, ins = f"payers[{i}]", f"insureds[{i}]"
        for reason, kind, name, seg in row.issues:
            base = p if kind == "payers" else ins
            r.problem(reason, [f"{base}.{name}" if name else base], seg)
        payer_row = {"name": None, "health_plan_id": None, "prior_payments": None}
        if row.payer is not None:
            payer_row["name"] = r.provider_name(row.payer.start, f"{p}.name", organization=True)
            payer_row["health_plan_id"] = r.identifier(row.payer.start, f"{p}.health_plan_id", {"PI", "XV"},
                                                       "the payer ID", required=True)
        if row.paid is not None:
            payer_row["prior_payments"] = r.amount(row.paid[2], f"{p}.prior_payments", row.paid)
        insured = {"name": None, "relationship_code": row.relationship, "unique_id": None,
                   "group_name": r.text(row.sbr[4], f"{ins}.group_name", row.sbr) if row.sbr else None,
                   "group_number": r.text(row.sbr[3], f"{ins}.group_number", row.sbr) if row.sbr else None}
        if row.relationship is not None:
            r.source(f"{ins}.relationship_code", row.relationship_from)
        if row.insured is not None:
            insured["name"] = r.person(row.insured.start, f"{ins}.name")
            insured["unique_id"] = r.identifier(row.insured.start, f"{ins}.unique_id", {"MI", "II"},
                                                "the subscriber's member ID", required=True)
        payers.append(payer_row)
        insureds.append(insured)

    # patient (FL8b-11)
    who = s_loop if is_subscriber else p_loop
    if who is None and is_subscriber:
        r.problem("the patient is the subscriber, and the subscriber (loop 2010BA) is missing", ["patient"],
                  subscriber.hl)
    patient_out = {"name": dict(NO_NAME), "address": r.address(who, "patient.address", required=True,
                                                               has_line2=False),
                   "date_of_birth": None, "sex": None}
    if who:
        patient_out["name"] = r.person(who.start, "patient.name") or dict(NO_NAME)
        dmg = r.one(who, "DMG")
        if dmg is None:
            r.problem("the patient's birth date and sex (DMG) are missing: they are required",
                      ["patient.date_of_birth", "patient.sex"], who.start)
        patient_out["date_of_birth"], patient_out["sex"] = r.demographics(dmg, "patient", {"M", "F", "U"})

    # codes (FL39-41, FL67, FL69, FL71, FL74)
    principal, others, admitting, pps, procedure, procedures, values = None, [], None, None, None, [], []
    icd9 = None
    for hi in [s for s in claim.segments[1:] if s.id == "HI"]:
        for n in range(1, len(hi.elements)):
            parts = hi.parts(n) + [""] * 9
            qualifier, code = parts[0], parts[1]
            if qualifier in ("ABK", "ABF"):
                path = "principal_diagnosis" if qualifier == "ABK" else f"other_diagnoses[{len(others)}]"
                poa = parts[8] or None
                if poa is not None and poa not in POA:
                    r.problem(f"present-on-admission flag {poa!r} is not Y, N, U or W", [f"{path}.poa"], hi)
                    poa = None
                dx = {"code": r.diagnosis(code, f"{path}.code", hi), "poa": poa}
                if poa is not None:
                    r.source(f"{path}.poa", hi)
                if qualifier == "ABF":
                    others.append(dx)
                elif principal is not None:
                    r.problem("two principal diagnoses (HI*ABK)", ["principal_diagnosis"], hi)
                else:
                    principal = dx
            elif qualifier == "ABJ":
                if admitting is not None:
                    r.problem("two admitting diagnoses (HI*ABJ)", ["admitting_diagnosis"], hi)
                admitting = r.diagnosis(code, "admitting_diagnosis", hi)
            elif qualifier == "DR":
                if pps is not None:
                    r.problem("two DRG codes (HI*DR)", ["pps_code"], hi)
                if not code:
                    r.problem(f"segment {hi.position}: a DRG (HI*DR) without its code", ["pps_code"], hi)
                pps = r.text(code, "pps_code", hi)
            elif qualifier in ("BBR", "BBQ"):
                path = "principal_procedure" if qualifier == "BBR" else f"other_procedures[{len(procedures)}]"
                if not code:
                    r.problem(f"segment {hi.position}: a procedure (HI*{qualifier}) without its code",
                              [f"{path}.code"], hi)
                if parts[2] != "D8":
                    r.problem(f"procedure {code!r} has no date (D8)", [f"{path}.date"], hi)
                item = {"code": r.text(code, f"{path}.code", hi),
                        "date": r.date(parts[3], f"{path}.date", hi) if parts[2] == "D8" else None}
                if qualifier == "BBQ":
                    procedures.append(item)
                elif procedure is not None:
                    r.problem("two principal procedures (HI*BBR)", ["principal_procedure"], hi)
                else:
                    procedure = item
            elif qualifier == "BE":
                path = f"value_codes[{len(values)}]"
                if not code:
                    r.problem(f"segment {hi.position}: a value code (HI*BE) without its code", [f"{path}.code"], hi)
                values.append({"code": r.text(code, f"{path}.code", hi),
                               "amount": r.amount(parts[4], f"{path}.amount", hi)})
            elif qualifier in ("BK", "BF", "BJ", "PR", "BN", "BR", "BQ"):
                icd9 = icd9 or hi
            elif qualifier == "CAH":
                r.problem("a principal procedure coded as an advanced billing concept (CAH): FL74 holds ICD-10-PCS "
                          "codes", ["principal_procedure"], hi)
            elif qualifier not in ("APR", "ABN", "BI", "BH", "BG", "TC"):   # FL70, 72, 35-36, 31-34, 18-28: not read
                r.problem(f"segment {hi.position}: HI code list {qualifier!r} is not one an 837I uses", seg=hi)
    if icd9 is not None:
        r.problem("ICD-9 codes (BK, BF, BJ, PR, BN, BR, BQ): this agent reads ICD-10 claims",
                  ["principal_diagnosis", "other_diagnoses", "admitting_diagnosis", "principal_procedure",
                   "other_procedures"], icd9)
    elif principal is None:
        r.problem("the principal diagnosis (HI*ABK) is missing: it is required", ["principal_diagnosis"], clm)
    if principal is None:
        principal = {"code": None, "poa": None}
    if procedures and procedure is None:
        r.problem("other procedures (HI*BBQ) without a principal procedure (HI*BBR)", ["principal_procedure"], clm)
    # more codes than the form has boxes for (an 837I holds up to 24 of each)
    for count, path, boxes in ((len(others), "other_diagnoses", "FL67 A-Q hold 17"),
                               (len(procedures), "other_procedures", "FL74 a-e hold 5"),
                               (len(values), "value_codes", "FL39-41 hold 12")):
        if count > int(boxes.split()[-1]):
            r.problem(f"{count} {path.replace('_', ' ')}: {boxes}", [path], clm)

    # physicians (FL76-79)
    def physician(loop, path, qualifier=None):
        nm1 = loop.start
        name = r.person(nm1, path, ("last", "first")) or {}
        out = {"npi": r.identifier(nm1, f"{path}.npi", {"XX"}, "the physician's NPI", required=False),
               "last": name.get("last"), "first": name.get("first")}
        return {"qualifier": qualifier, **out} if qualifier else out

    named = {l.name: l for l in loops.providers}
    attending = physician(named["2310A"], "attending_provider") if "2310A" in named else None
    operating = physician(named["2310B"], "operating_provider") if "2310B" in named else None
    other_providers = []
    for loop in loops.providers:
        if loop.name in ("2310C", "2310D", "2310F"):
            path = f"other_providers[{len(other_providers)}]"
            other_providers.append(physician(loop, path, loop.start[1]))
            r.source(f"{path}.qualifier", loop.start)
    if len(other_providers) > 2:
        r.problem(f"{len(other_providers)} other physicians (loops 2310C, 2310D, 2310F): FL78-79 hold 2",
                  ["other_providers"], clm)

    # service lines (FL42-48)
    lines = []
    for i, line in enumerate(loops.lines):
        base = f"service_lines[{i}]"
        lx, sv2 = line.loop.start, r.one(line.loop, "SV2")
        number = lx[1]
        if number != str(i + 1):
            r.problem(f"LX01 is {number!r}, expected {i + 1}: lines are numbered from 1", [f"{base}.line_number"], lx)
        out = {"line_number": i + 1 if _int(number) is None else _int(number), "revenue_code": None, "hcpcs": None,
               "modifiers": [], "rate": None, "service_date": None, "units": None, "total_charges": None,
               "non_covered_charges": None}
        r.source(f"{base}.line_number", lx)
        if r.required(sv2, "SV2 (the service)", [base], lx) is not None:
            out["revenue_code"] = r.text(sv2[1], f"{base}.revenue_code", sv2)
            sv202 = sv2.parts(2)
            if sv202:
                if sv202[0] not in ("HC", "HP"):
                    r.problem(f"SV202 is {sv2[2]!r}: an HCPCS code (HC) or a HIPPS rate code (HP) is expected",
                              [f"{base}.hcpcs"], sv2)
                else:
                    out["hcpcs"] = r.text(sv202[1] if len(sv202) > 1 else "", f"{base}.hcpcs", sv2)
                    if out["hcpcs"] is None:
                        r.problem(f"SV202 has the qualifier {sv202[0]} but no code", [f"{base}.hcpcs"], sv2)
                    out["modifiers"] = [m for m in sv202[2:6] if m]
                    if out["modifiers"]:
                        r.source(f"{base}.modifiers", sv2)
            out["total_charges"] = r.amount(sv2[3], f"{base}.total_charges", sv2)
            if sv2[4] not in ("DA", "UN"):
                r.problem(f"SV204 is {sv2[4]!r}: days (DA) or units (UN) are expected", [f"{base}.units"], sv2)
            else:
                out["units"] = r.amount(sv2[5], f"{base}.units", sv2)
            if sv2[6]:
                r.problem(f"SV206 {sv2[6]!r}: a unit rate is not used in a 5010 837I", [f"{base}.rate"], sv2)
            out["non_covered_charges"] = r.amount(sv2[7], f"{base}.non_covered_charges", sv2, required=False)
        dtp = r.one(line.loop, "DTP", "472")
        if dtp is not None:
            if dtp[2] == "D8":
                out["service_date"] = r.date(dtp[3], f"{base}.service_date", dtp)
            elif dtp[2] == "RD8" and re.fullmatch(r"(\d{8})-\1", dtp[3]):
                out["service_date"] = r.date(dtp[3][:8], f"{base}.service_date", dtp)
            else:
                r.problem(f"DTP*472 is {dtp[2]}*{dtp[3]!r}: FL45 holds one date", [f"{base}.service_date"], dtp)
        lines.append(out)
    if not lines:
        r.problem("the claim has no service line (LX, SV2): one is required", ["service_lines"], clm)
    if not clm[1]:
        r.problem("CLM01 (the patient control number) is missing: it is required", ["patient_control_number"], clm)

    return {
        "billing_provider": billing_out,
        "patient_control_number": r.text(clm[1], "patient_control_number", clm),
        "medical_record_number": r.text(mrn[2], "medical_record_number", mrn) if mrn else None,
        "type_of_bill": type_of_bill, "federal_tax_id": tax_id, "statement_period": period,
        "patient": patient_out, "admission": admission, "discharge_hour": discharge_hour,
        "patient_discharge_status": status, "value_codes": values, "service_lines": lines,
        "total_charges": r.amount(clm[2], "total_charges", clm),
        "total_non_covered_charges": None,     # no claim-level element (mapping, section 3)
        "payers": payers, "insureds": insureds,
        "principal_diagnosis": principal, "other_diagnoses": others, "admitting_diagnosis": admitting,
        "pps_code": pps, "principal_procedure": procedure, "other_procedures": procedures,
        "attending_provider": attending, "operating_provider": operating, "other_providers": other_providers,
    }


# =============================================================================
# 9. The whole file
# =============================================================================


def _read_claim(number: int, fmt: str, form: str, billing: _Level, subscriber: _Level, patient: _Level | None,
                segments: list[Segment], shared: list[FileProblem]) -> X12Claim:
    """One claim: `segments` start with its CLM; the levels above it are split already."""
    reading = _Reading(fmt)
    levels = [lvl for lvl in (billing, subscriber, patient) if lvl is not None]
    for level in levels:
        reading.problems += level.problems
    loops = _split_claim(segments, reading)
    _check_claim_loops(reading, loops)
    build, model = (_cms1500, Cms1500Claim) if fmt == "837P" else (_ub04, Ub04Claim)
    values = build(reading, billing, subscriber, patient, loops)
    try:
        claim = model.model_validate(values)
    except ValidationError as error:   # not expected: every value above has its schema's type
        reading.problem(f"the values read do not fit the claim schema: {error.errors()[0]['msg']}")
        claim = None
    above = [s for level in levels for s in level.segments]
    return X12Claim(number, segments[0][1], fmt, form, claim, shared + reading.problems, reading.sources,
                    above + segments)


def interchange_text(data: bytes) -> str:
    """The file as the reader reads it: every byte one character (one outside ASCII is reported), and
    a byte-order mark or blank lines before the ISA dropped."""
    return data.decode("latin-1").removeprefix("\u00ef\u00bb\u00bf").lstrip()


def is_x12(data: bytes) -> bool:
    """Whether a file is an X12 interchange: it starts with ISA."""
    return interchange_text(data).startswith("ISA")


def read_837(data: bytes) -> X12File:
    """Every claim in an 837 file. Never raises for a malformed file: what is wrong is in the problems.

    If the file cannot be read at all (not an X12 file, a version other than 5010), the result has
    no claims and one problem that says why.
    """
    text = interchange_text(data)
    problems: list[FileProblem] = []
    try:
        seps, isa = separators(text)
    except Unreadable as error:
        return X12File([], [FileProblem(str(error), segment=1)], [])
    segments = split_segments(text, seps, problems)
    transactions = envelope(segments, isa, problems)
    claims = []
    for t in transactions:
        if t.guide not in VERSIONS:
            kind = OTHER_GUIDES.get(t.guide, "not an 837P or 837I")
            problems.append(FileProblem(f"the transaction at segment {t.st.position} follows {t.guide!r} (GS08), "
                                        f"{kind}: this agent reads 837P (005010X222A1) and 837I (005010X223A2) "
                                        "claims", segment=t.st.position))
            continue
        fmt, form = VERSIONS[t.guide]
        shared: list[FileProblem] = []     # the transaction's own problems: every claim in it has them
        found = _levels_and_claims(t, fmt, shared)
        for level in {id(lvl): lvl for b, s, p, _ in found for lvl in (b, s, p) if lvl is not None}.values():
            _split_level(level, fmt)
        for billing, subscriber, patient, claim_segments in found:
            claims.append(_read_claim(len(claims) + 1, fmt, form, billing, subscriber, patient, claim_segments,
                                      shared))
        if not found:
            problems += shared
    return X12File(claims, problems, segments)
