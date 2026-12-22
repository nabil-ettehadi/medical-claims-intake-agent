"""Run the Claim Intake Agent from a terminal, on one claim file or on a folder of them.

    python -m intake data/x12/claim_0034.837        # an electronic claim: free, no API key
    python -m intake claims --out results           # every claim file in a folder
    python -m intake claims --dry-run               # each file's format, form, route and cost (free)

The same from Python:

    from intake.cli import run_intake
    run = run_intake("claims", "results")           # run.results: one IntakeResult for each claim

First code looks at every file (look_at): what it is, which form it holds and which way it will go. If the
LLM is needed, the run says how many files go to it and about what they cost, and asks before it sends
anything. Then each file goes through the front door (front_door.process_file), and a line is printed for
each step as it happens. Ctrl+C lets the file under way finish, then stops the run; a second Ctrl+C stops at
once. (On Windows a Ctrl+C is seen once the reply under way arrives, and two presses while it is awaited count
as one.)

What a run leaves in the output folder:
    <claim id>/claim.json    the claim as data, with the confidence of each value and the decision
    <claim id>/review.md     for a claim a person must look at: what to check, with close-ups
    summary.csv              one row for each claim of this run (the next run replaces it: a summary.csv
                             this command did not write is not replaced, and the run is refused)
    errors.log               the details of what failed, if anything did (each run adds to it)

A file's results are written in the work folder <out>/.work first, from a copy of the file as it was looked
at, and replace what an earlier run of the file left only once they are complete (the earlier results wait in
<out>/.old meanwhile): a run that fails or stops does not lose earlier results. A claim folder is replaced only
if it holds just the files the agent wrote there, unchanged: one with a person's notes in it, or a review sheet
someone typed in, is left as it is (that file is refused). While a run writes to an output folder, another run
to it is refused.

The screen never shows a value read from a claim (a name, an ID, an amount): only file names, the names of
boxes, and counts. The values are in the output folder.
"""

import argparse
import csv
import errno
import hashlib
import json
import math
import os
import shutil
import signal
import stat
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import anthropic

from intake import __version__, verify, verify_ub04
from intake.checks import CHECKS
from intake.checks_ub04 import CHECKS as UB04_CHECKS
from intake.crops import is_scanned
from intake.forms import CMS1500, UB04, detect_form
from intake.front_door import (MARK, PDF_FILE, PICTURE, X12_FILE, NotWritten, Refused, check_name, claim_folder,
                               is_secured, old_folders, picture_pdf, process_file, seal, sniff)
from intake.llm import cost_in_dollars, get_client
from intake.pipeline import CHECK, READ, REREAD, SORT, VERIFY, IntakeResult, to_json
from intake.reread import page_count
from intake.review import ACCEPT, AUDIT
from intake.schema_ub04 import Ub04Claim
from intake.verify import TEXT_LAYER
from intake.x12_reader import read_837

DEFAULT_OUT = Path("outputs", "claims")   # in the folder the command runs in (git-ignored in the repository)
SUMMARY, ERRORS = "summary.csv", "errors.log"
WORK = ".work"         # in the output folder: the work folder, where a file's results are written first
WORK_OLD = ".old"      # in the output folder: the earlier results they replace, while they are replaced (a name no
                       # longer than WORK's: the check before a file is sent, of how long a path can be, covers it)
COPY = ".work-copy"    # in the work folder: the copy of the file the front door reads
# the first line of <out>/.old's MARK: what the earlier results in it are
MOVED = "Earlier results the claim intake command moved here to replace them. If a run stopped, some may belong back."
REPLACED = "Earlier results the claim intake command has replaced: removed once they can be."
PROBE = "item999_p99_box24_rendering_provider_npi.png"   # as long as the longest name in a claim folder (a close-up)
COLUMNS = ["file", "claim_id", "source", "form", "decision", "items_to_check", "llm_calls", "cost_usd", "seconds",
           "problem"]
FAILED, NOT_STARTED = "failed", "not started"   # in the summary's "decision", beside accept and review

# What the LLM costs for one claim, in dollars: (the first page, each further page), by form and by whether
# the claim is a scan (which is read a second time). The averages of the final evaluation, rounded.
COSTS = {(CMS1500, False): (0.06, 0.03), (CMS1500, True): (0.16, 0.06),
         (UB04, False): (0.09, 0.05), (UB04, True): (0.26, 0.15)}
LOWEST_LIMIT = 0.01   # dollars: the lowest --max-cost

# A wrong key, no credit, no access: every claim would fail the same way, so the run stops at once.
STOP_AT_ONCE = (anthropic.AuthenticationError, anthropic.PaymentRequiredError, anthropic.PermissionDeniedError,
                anthropic.NotFoundError)
MAX_FAILED_IN_A_ROW = 3   # so many files for the LLM failing one after another (a network down) stop it too

FORM_NAMES = {CMS1500: "CMS-1500 (professional claim)", UB04: "UB-04 (institutional claim)"}
X12_NAMES = {"837P": "X12 837P (electronic professional claim)", "837I": "X12 837I (electronic institutional claim)"}
REREAD_WORDS = {"changed": "corrected", "confirmed": "read the same again", "unstable": "still in doubt",
                "not re-read": "not read again"}   # what became of each problem (reread.FlagOutcome.status)
BY_CODE = "plain code: no LLM call, no cost"
BY_LLM = "the LLM reads it, code checks it"
TO_A_PERSON = "to a person: no LLM call, no cost"
CTRL_C_NOTE = ("\nCtrl+C: the file under way is finished and saved, then the run stops. Press Ctrl+C again to stop "
               "at once (a request already sent may then still be billed).\n")


class CannotRun(Exception):
    """The run cannot start as asked. Nothing was sent, and no claim was processed."""


class Changed(Exception):
    """The file is not what it was when the run looked at it: it is not processed."""


class NotAgreed(Exception):
    """A request to the LLM for a file that was not to go to it: it is not sent."""


class NotSaved(Exception):
    """A file's results could not be put in the output folder (the cause is the error's __cause__)."""

    def __init__(self, results: list[IntakeResult], stranded: Path | None = None):
        super().__init__("the results could not be saved")
        self.results = results
        self.stranded = stranded   # where the earlier results are, if they could not be put back either
        self.in_log = False        # whether the results could be written in errors.log instead


class NotWritable(Exception):
    """A file's results cannot be written in the output folder: nothing is done with the file."""


class Stranded(Exception):
    """The earlier results of a file were moved away to be replaced, and could not be put back."""

    def __init__(self, where: Path):
        super().__init__(f"the earlier results are in {where}")
        self.where = where


# =============================================================================
# 1. What each file is, before anything is sent
# =============================================================================


@dataclass
class FileLook:
    """What a file is and which way it goes, as code sees it before the run."""

    path: Path
    kind: str | None = None          # front_door.sniff: X12, PDF, picture, or None (not recognized)
    format: str = ""                 # in words
    route: str = TO_A_PERSON         # in words
    form: str | None = None          # of a PDF or a picture: CMS1500 or UB04
    pages: int = 0
    scanned: bool = False            # no text layer: verification is a second reading by the LLM
    error: Exception | None = None   # the file could not be opened
    digest: bytes | None = None      # SHA-256 of the file as it was looked at

    @property
    def reads(self) -> bool:
        """Whether the LLM reads it."""
        return self.form is not None

    @property
    def estimate(self) -> float:
        """About what it costs, in dollars."""
        if not self.reads:
            return 0.0
        first, further = COSTS[self.form, self.scanned]
        return first + further * (self.pages - 1)


def look_at(path: Path) -> FileLook:
    """What one file is and which way it goes, found by the same code the agent sorts it with. Free."""
    try:
        data = path.read_bytes()
        look = _what_it_is(path, data)
    except Exception as error:   # whatever stops it being opened: the run reports it and goes on with the others
        return FileLook(path, format="could not be opened", route="none", error=error)
    look.digest = hashlib.sha256(data).digest()
    return look


def _what_it_is(path: Path, data: bytes) -> FileLook:
    kind = sniff(data)
    if kind is None:
        return FileLook(path, kind, "not recognized: not an X12 837 file, a PDF or a picture (TIFF, PNG, JPEG)")
    if kind == PDF_FILE and is_secured(path):
        return FileLook(path, kind, "secured (encrypted) PDF, which this agent does not read")
    if kind == X12_FILE:
        claims = read_837(data).claims
        if not claims:
            return FileLook(path, kind, "X12 file with no 837P or 837I claim this agent can read")
        words = " and ".join(X12_NAMES[name] for name in sorted({claim.format for claim in claims}))
        return FileLook(path, kind, words + (f", {len(claims)} claims" if len(claims) > 1 else ""), BY_CODE)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        pdf = path
        if kind == PICTURE:
            pdf = Path(temp) / "picture.pdf"
            reason = picture_pdf(data, pdf)
            if reason is not None:
                return FileLook(path, kind, f"picture that cannot be used: {reason}")
        form = detect_form(pdf).form
        if form is None:
            return FileLook(path, kind, f"{kind}, but not clearly a CMS-1500 or a UB-04 form")
        scanned, pages = is_scanned(pdf), page_count(str(pdf))
    name = "picture of a paper form" if kind == PICTURE else "scanned or faxed PDF" if scanned else "digital PDF"
    return FileLook(path, kind, f"{name}, {_count(pages, 'page')}", BY_LLM, form, pages, scanned)


def claim_files(source: Path) -> tuple[list[Path], list[str], int]:
    """(the claim files, the names of the other files, how many folders were not searched) in `source`: the file
    itself, or the files directly in the folder that start like an 837 file, a PDF or a picture."""
    try:
        if source.is_file():
            return [source], [], 0
        if not source.is_dir():
            raise CannotRun(f"{source}: there is no such file or folder" if not source.exists()
                            else f"{source}: not a file or a folder")
        entries = sorted(source.iterdir(), key=lambda p: p.name.casefold())
    except OSError as error:
        raise CannotRun(f"{source}: it cannot be read ({type(error).__name__})") from None
    files, others, folders = [], [], 0
    for path in entries:
        try:
            if path.is_dir():
                folders += 1
                continue
            if not path.is_file():   # a pipe or a device: reading it could wait forever
                others.append(_safe(path.name))
                continue
            with path.open("rb") as f:
                known = sniff(f.read(65536)) is not None
        except OSError:
            known = True   # it may be a claim: the run reports that it could not be opened
        if known:
            files.append(path)
        else:
            others.append(_safe(path.name))
    if not files:
        raise CannotRun(f"{source}: no claim file (837, PDF, TIFF, PNG or JPEG) directly in this folder")
    return files, others, folders


def check_names(files: list[Path], out: Path) -> None:
    """Refuse the run if a file's name cannot be used, or if two files would get the same claim id."""
    problems, by_name = [], {}
    for path in files:
        by_name.setdefault(path.stem.casefold(), []).append(_safe(path.name))
        try:
            check_name(path, out)
            if path.stem.casefold() in (SUMMARY, ERRORS, MARK, WORK_OLD) or path.stem.casefold().startswith(WORK):
                raise Refused(f"{path.name}: its results folder would take a name the agent keeps for its own "
                              f"({SUMMARY}, {ERRORS}, {MARK}, {WORK_OLD}, {WORK}...)")
        except Refused as error:
            problems.append(str(error))
        except OSError as error:
            problems.append(f"{_safe(path.name)}: where its results go cannot be read ({type(error).__name__})")
    problems += [f"{' and '.join(names)}: files with the same name would get the same results folder"
                 for names in by_name.values() if len(names) > 1]
    if problems:
        raise CannotRun("rename or move these files first:\n" + "\n".join(f"  - {problem}" for problem in problems))


# =============================================================================
# 2. The LLM's client, with a meter
# =============================================================================


@dataclass
class Call:
    input_tokens: int
    output_tokens: int
    cost: float
    seconds: float


class Meter:
    """The client the steps call (client.beta.messages.create). It passes each request on as it is, and counts
    what each reply cost: also the replies of a claim that fails later. A request for a file that was not to go
    to the LLM (`allowed`) is not sent."""

    def __init__(self, inner):
        self.inner = inner
        self.beta = self.messages = self
        self.calls: list[Call] = []
        self.allowed = True
        self.lock = threading.Lock()   # the two calls that read a UB-04 run side by side

    def create(self, **request):
        if not self.allowed:
            raise NotAgreed("this file was not to go to the LLM")
        start = time.perf_counter()
        response = self.inner.beta.messages.create(**request)
        usage = response.usage
        call = Call(usage.input_tokens, usage.output_tokens, cost_in_dollars(usage, request["model"]),
                    time.perf_counter() - start)
        with self.lock:
            self.calls.append(call)
        return response

    @property
    def cost(self) -> float:
        return sum(call.cost for call in self.calls)


# =============================================================================
# 3. The screen
# =============================================================================


class _Terminal:
    lost = False   # printing failed (a closed pipe or console): nothing more is printed, and the run stops


def _count(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _dollars(amount: float) -> str:
    """$2.00, $0.015: two decimals, or as many as it takes."""
    text = f"{amount:.2f}"
    return "$" + (text if float(text) == amount else f"{amount:.15g}")


def _safe(name: str) -> str:
    """A file's name, with what cannot be shown on one line (a line break, say) as ?."""
    return "".join(c if c.isprintable() else "?" for c in name)


def _plain(text: str) -> str:
    """The text with only what this terminal can show."""
    encoding = getattr(sys.stdout, "encoding", None) or "ascii"
    text = "".join(c if c.isprintable() or c == "\n" else "?" for c in text)
    return text.encode(encoding, "replace").decode(encoding)


def _say(text: str = "", end: str = "\n") -> None:
    if _Terminal.lost:
        return
    try:
        print(_plain(text), end=end, flush=True)
    except (OSError, ValueError):   # the screen went away: the run finishes the file under way, then stops
        _Terminal.lost = True


def _shown(path: Path) -> str:
    """A path as short as it can be: from the current folder, if it is inside it."""
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def _boxes(paths: list[str]) -> str:
    """The names of the first boxes, and how many more there are."""
    return ", ".join(paths[:3]) + (f" and {len(paths) - 3} more" if len(paths) > 3 else "")


def _title(look: FileLook, number: int, of: int) -> str:
    return (f"[{number}/{of}] " if of > 1 else "") + _safe(look.path.name)


class Screen:
    """Prints one file at a time: its format and route, a line for each step, the decision. `step` is the
    pipeline's Progress. Never a value of the claim: a check's title and the names of its boxes, not its message.
    A step is marked LLM if it called the LLM, code if it did not."""

    NUMBERS = {SORT: 1, READ: 2, CHECK: 3, REREAD: 4, VERIFY: 5}

    def __init__(self, meter: Meter, verbose: bool):
        self.meter, self.verbose = meter, verbose
        self.look: FileLook | None = None
        self.claim = None            # the claim so far: the first reading, then with what the re-read changed
        self.stepped = False         # this file has taken the numbered steps
        self.label = ""              # the step under way
        self.waiting = False         # its line waits for its result
        self.broken = False          # the Ctrl+C note was printed in the middle of that line
        self.started = 0.0           # when it started
        self.calls = 0               # how many LLM calls there were before it

    def file(self, look: FileLook, number: int, of: int) -> None:
        self.look, self.claim, self.stepped, self.waiting, self.broken = look, None, False, False, False
        _say()
        _say(_title(look, number, of))
        self._row("Format", look.format)
        self._row("Route", look.route)

    def _row(self, label: str, text: str, end: str = "\n") -> None:
        _say(f"  {label:<11}{text}", end)

    def _detail(self, text: str) -> None:
        _say(f"  {'':<17}- {text}")

    def _resume(self) -> None:
        """The step's line goes on: begun again if the Ctrl+C note cut it."""
        if self.broken:
            self._row(self.label, "", end="")
        self.waiting = self.broken = False

    def interrupted(self) -> None:
        """Ctrl+C was pressed. Called by the signal handler: the note goes to stderr, which a run does not use
        while it processes files (printing to stdout could happen in the middle of a print). On a terminal that
        shows both, the note cuts the step's line, which is then begun again."""
        try:
            self.broken = self.waiting and sys.stdout.isatty() and sys.stderr.isatty()
        except (OSError, ValueError):
            self.broken = False
        try:
            sys.stderr.write(CTRL_C_NOTE)
            sys.stderr.flush()
        except Exception:   # noqa: BLE001  the note is only a note
            pass

    def step(self, step: str, result=None) -> None:
        label = f"{self.NUMBERS[step]} {step}"
        if result is None:
            self.started, self.calls, self.label, self.stepped = time.perf_counter(), len(self.meter.calls), label, True
            self._row(label, "", end="")
            self.waiting = True
            return
        words = {SORT: self._sorted, READ: self._read, CHECK: self._checked, REREAD: self._reread,
                 VERIFY: self._verified}[step](result)
        self._resume()
        calls = self.meter.calls[self.calls:]
        _say(f"{'LLM':<6}{words} ({time.perf_counter() - self.started:.1f} s)" if calls else f"{'code':<6}{words}")
        if self.verbose and step == CHECK:
            titles = UB04_CHECKS if self.look.form == UB04 else CHECKS
            for flag in result:
                title = titles[flag.rule][0] if flag.rule in titles else "Every value can be read"
                self._detail(f"not passed: {title} [{_boxes(flag.paths)}]")
        if self.verbose:
            for call in calls:
                self._detail(f"LLM call: {call.input_tokens:,} tokens in, {call.output_tokens:,} out, "
                             f"{call.seconds:.1f} s, ${call.cost:.3f}")
        if step == CHECK and not result:
            self._row(f"{self.NUMBERS[REREAD]} {REREAD}", f"{'-':<6}not needed")

    def _sorted(self, form) -> str:
        return FORM_NAMES[form.form] if form.form else f"not recognized: {form.reason}"

    def _read(self, extraction) -> str:
        self.claim = extraction.claim
        if not extraction.ok:
            return "no usable reading"
        n = len(extraction.problems)
        return f"read, but {_count(n, 'value')} could not be used as read" if n else "every box read"

    def _checked(self, flags: list) -> str:
        return f"{_count(len(flags), 'problem')} found" if flags else "no problem found"

    def _reread(self, reread) -> str:
        self.claim = reread.claim
        if reread.error:
            return "no usable answer"
        if not reread.answers:
            return "not asked: these problems have no box to read again"
        statuses = [outcome.status for outcome in reread.outcomes]
        return "from close-ups: " + ", ".join(f"{statuses.count(status)} {words}"
                                              for status, words in REREAD_WORDS.items() if status in statuses)

    def _verified(self, evidence) -> str:
        source = "the PDF's text layer" if evidence.kind == TEXT_LAYER else "a second reading"
        if evidence.claim is None:
            return f"no usable answer from {source}"
        compare = verify_ub04 if isinstance(self.claim, Ub04Claim) else verify
        differ = compare.disagreements(self.claim, evidence)
        return (f"{_count(len(differ), 'value')} not confirmed by {source}" if differ
                else f"every value confirmed by {source}")

    def results(self, results: list[IntakeResult], out: Path, calls: list[Call], seconds: float) -> None:
        """The decision on each claim of the file, and where it is."""
        if self.look.kind == X12_FILE and len(results) == 1:
            n = len(results[0].review.items)
            self._row("Check", f"{'code':<6}" + (f"{_count(n, 'problem')} found" if n else "no problem found"))
        for result in results:
            name = f"{result.claim_id}: " if len(results) > 1 else ""
            self._row("6 Decide" if self.stepped else "Decide", f"{'code':<6}{name}{_decision(result)}")
            if self.verbose:
                for item in result.review.items:
                    self._detail(item.kind + (f" [{_boxes(item.paths)}]" if item.paths else ""))
        if self.look.reads:
            self._row("Cost", f"${sum(call.cost for call in calls):.3f}, {_count(len(calls), 'LLM call')}, "
                              f"{seconds:.0f} s")
        self._row("Saved", _shown(out / results[0].claim_id) if len(results) == 1
                  else f"{_shown(out)}, a folder for each claim")

    def problem(self, text: str) -> None:
        """What stopped the current file."""
        if self.waiting:
            self._resume()
            _say("stopped")
        self._row("Problem", text)


def _decision(result: IntakeResult) -> str:
    items = result.review.items
    if result.decision == ACCEPT:
        return "ACCEPTED: every value has high confidence"
    if all(item.kind == AUDIT for item in items):
        return "NEEDS A PERSON: picked for the random audit of accepted claims, no problem found"
    return f"NEEDS A PERSON: {_count(len(items), 'item')} to check"


# =============================================================================
# 4. The run
# =============================================================================


@dataclass
class Run:
    """What a run did."""

    results: list[IntakeResult] = field(default_factory=list)   # one for each claim
    failed: dict[str, str] = field(default_factory=dict)        # file name -> what went wrong
    not_started: list[str] = field(default_factory=list)        # file names
    cost: float = 0.0                                           # dollars, with what failed claims cost


class _CtrlC:
    """While files are processed: the first Ctrl+C lets the file under way finish (its replies are paid for), and
    the run stops after it; a second one stops at once (KeyboardInterrupt). Only where Ctrl+C has Python's own
    handling (in the main thread; not where it is ignored or handled by someone else)."""

    def __init__(self, screen: Screen):
        self.screen, self.pressed, self.previous = screen, False, None

    def __enter__(self):
        if (threading.current_thread() is threading.main_thread()
                and signal.getsignal(signal.SIGINT) is signal.default_int_handler):
            self.previous = signal.signal(signal.SIGINT, self._first)
        return self

    def _first(self, signum, frame) -> None:
        self.pressed = True
        signal.signal(signal.SIGINT, signal.default_int_handler)
        self.screen.interrupted()

    def ignore(self) -> None:
        """Ctrl+C does nothing from now on: the run writes its last rows and lines."""
        if self.previous is not None:
            signal.signal(signal.SIGINT, signal.SIG_IGN)

    def __exit__(self, *exc) -> None:
        if self.previous is not None:
            signal.signal(signal.SIGINT, self.previous)


def _no_access(error: BaseException) -> bool:
    """Whether every other claim would fail the same way: a wrong key, no access, no credit left."""
    return isinstance(error, STOP_AT_ONCE) or (isinstance(error, anthropic.BadRequestError)
                                               and "credit balance" in str(error).lower())


def _in_words(error: BaseException) -> str:
    """What went wrong, without the error's own text, which may quote the claim (errors.log has it)."""
    if isinstance(error, (Refused, Changed, NotWritable)):
        return str(error)        # names a file or a folder, never a value
    if isinstance(error, NotAgreed):
        return "it changed after it was looked at and now needs the LLM: not sent (run again)"
    if isinstance(error, NotSaved):
        return (f"the results could not be saved ({type(error.__cause__).__name__}): "
                + (f"they are in {ERRORS}" if error.in_log else "they are lost"))
    if isinstance(error, anthropic.APITimeoutError):
        return "the API did not answer in time"
    if isinstance(error, anthropic.APIConnectionError):
        return "the API could not be reached"
    if isinstance(error, anthropic.AuthenticationError):
        return "the API refused the key (error 401)"
    if isinstance(error, anthropic.PermissionDeniedError):
        return "the key may not make this request (error 403)"
    if isinstance(error, anthropic.NotFoundError):
        return "the API does not know this model or address (error 404)"
    if _no_access(error):
        return f"there is no credit left on the account (error {error.status_code})"
    if isinstance(error, anthropic.APIStatusError):
        return f"the API answered with error {error.status_code}"
    if isinstance(error, OSError):
        return f"a file could not be read or written ({type(error).__name__})"
    return f"unexpected error ({type(error).__name__})"


def _agreed(said: str) -> bool:
    """The answer to "Continue?", asked where it is seen: on stdout if it is a terminal, else on stderr, with what
    it is about (`said`, which went to stdout). No answer (no keyboard, Ctrl+C) is a no."""
    try:
        on_screen = sys.stdout.isatty()
    except (OSError, ValueError):
        on_screen = False
    ask = (lambda text: _say(text, end="")) if on_screen else _to_stderr
    try:
        ask("Continue? [y/N] " if on_screen else f"{said}\nContinue? [y/N] ")
        return input().strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        ask("\n")
        return False


def _to_stderr(text: str) -> None:
    try:
        sys.stderr.write(text)
        sys.stderr.flush()
    except (OSError, ValueError):
        pass


def run_intake(source: Path | str, output_dir: Path | str = DEFAULT_OUT, *, verbose: bool = False,
               dry_run: bool = False, max_cost: float | None = None, yes: bool = False, client=None) -> Run:
    """Take one claim file, or every claim file directly in a folder, through the agent, one at a time.

    verbose     also print which checks flagged which boxes, and each LLM call
    dry_run     only print what each file is, its route and about what it costs: nothing is sent or saved
    max_cost    once this many dollars are spent, no other file goes to the LLM (the one being read is
                finished, so the total can pass the limit by up to what one claim costs)
    yes         do not ask before the LLM is used
    client      the LLM's client (default: llm.get_client(), only if a file needs it)

    A file that fails is reported and the others go on. A wrong key, no credit, or MAX_FAILED_IN_A_ROW files
    failing one after another stop the run. Raises CannotRun if the run cannot start.
    """
    if isinstance(source, str) and not source.strip():
        raise CannotRun("no file or folder was given")
    source, out = Path(source), Path(output_dir)
    if max_cost is not None and not (math.isfinite(max_cost) and max_cost >= LOWEST_LIMIT):
        raise CannotRun(f"the cost limit must be at least {_dollars(LOWEST_LIMIT)}")
    _Terminal.lost = False
    try:
        files, others, folders = claim_files(source)
        check_names(files, out)
        if others:
            names = f": {', '.join(others)}" if verbose or len(others) <= 5 else " (--verbose lists them)"
            _say(f"Skipped {_count(len(others), 'file')} not recognized as a claim file{names}")
        if folders:
            _say(f"Not searched: {_count(folders, 'folder')} inside {_shown(source)}")
        if len(files) > 1:
            _say(f"Looking at {len(files)} files (by code, nothing is sent)")
        looks = [look_at(path) for path in files]
    except KeyboardInterrupt:
        raise CannotRun("stopped by Ctrl+C while the files were looked at: nothing was sent") from None
    for_llm = [look for look in looks if look.reads]
    estimate = f"about ${sum(look.estimate for look in for_llm):.2f}"
    if dry_run:
        return _dry_run(looks, len(for_llm), estimate)
    if not _summary_of_this_command(out / SUMMARY):
        raise CannotRun(f"{out / SUMMARY} was not written by this command, so it is not replaced: move it, or "
                        "choose another output folder (--out)")

    if for_llm:
        if client is None:
            try:
                client = get_client()
            except SystemExit as error:   # no key
                raise CannotRun(str(error)) from None
        what = "This file" if len(looks) == 1 else f"{len(for_llm)} of {len(looks)} files"
        said = (f"{what} will be sent to the LLM over the Claude API. Estimated cost: {estimate}."
                + (f" Limit: {_dollars(max_cost)}." if max_cost is not None else ""))
        _say(said)
        if not yes and not _agreed(said):
            _say("Nothing was sent or processed. (Answer y, or use --yes, to go on.)")
            return Run(not_started=[path.name for path in files])
    work, lock = _work_folder(out)
    try:
        try:
            summary = (out / SUMMARY).open("w", encoding="utf-8", errors="backslashreplace", newline="")
        except OSError as error:
            raise CannotRun(f"{out / SUMMARY} cannot be written ({type(error).__name__}): is it open in another "
                            "program?") from None
        with summary:
            return _process(looks, out, work, Meter(client), summary, verbose, max_cost)
    finally:
        _empty(work)
        _release(work, lock)


def _summary_of_this_command(path: Path) -> bool:
    """Whether a run may replace `path`: there is no such file, or it is empty, or its first line is the
    summary's header row (as this command writes it; a spreadsheet program may end the line with \\r\\n or put a
    byte order mark before it)."""
    try:
        with path.open("rb") as f:
            first = f.readline(1000)
    except OSError:   # no such file, or one that cannot be read: opening it to write says why (CannotRun)
        return True
    return first == b"" or first.removeprefix(b"\xef\xbb\xbf").rstrip(b"\r\n") == ",".join(COLUMNS).encode()


def _work_folder(out: Path) -> tuple[Path, BinaryIO]:
    """The run's work folder, <out>/.work, emptied of what a run that was stopped left there, and the run's lock:
    its MARK file, open and locked until it is closed (or the run ends in any way). CannotRun if another run
    holds the lock, if something else has the name of the work folder or of <out>/.old, or if <out>/.old holds
    earlier results that could not be put back (they are not removed: a person looks at them). Earlier results
    there that were all replaced are removed."""
    work, old = out / WORK, out / WORK_OLD
    try:
        out.mkdir(parents=True, exist_ok=True)
        if _not_a_folder(work) or (work.is_dir() and not (work / MARK).is_file() and any(work.iterdir())):
            raise CannotRun(f"{work} is in the way: the agent keeps this name for its work folder")
        work.mkdir(exist_ok=True)
        lock = _lock(work / MARK, out)
        try:
            if _not_a_folder(old) or (old.is_dir() and not (old / MARK).is_file()):
                raise CannotRun(f"{old} is in the way: the agent keeps this name for the earlier results it replaces")
            if old.is_dir() and not _replaced(old) and any(child.name != MARK for child in old.iterdir()):
                raise CannotRun(f"{old} holds claim folders an earlier run moved away to replace them: "
                                + _steps(old, out))
            if not _remove_old(old):      # earlier results already replaced, or nothing but its MARK
                raise CannotRun(f"{old} cannot be removed (is a file in it open in another program?): delete it, "
                                "then run again")
            _empty(work)
        except BaseException:
            _release(work, lock)   # the work folder too, if it holds nothing (what a stopped run left stays)
            raise
    except OSError as error:
        raise CannotRun(f"{out}: results cannot be written there ({type(error).__name__})") from None
    return work, lock


def _not_a_folder(path: Path) -> bool:
    """Something that is there, and is not a folder (a link to one is not)."""
    return path.is_symlink() or path.is_junction() or (path.exists() and not path.is_dir())


def _lock(mark: Path, out: Path) -> BinaryIO:
    """The work folder's MARK, open and locked: CannotRun if another run has it locked. The system unlocks it
    when it is closed, or when the run ends in any way (a run that was killed holds nothing). On a disk that
    has no locks, the run goes on without one, and says so."""
    handle = mark.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        if error.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):   # what a lock held elsewhere gives
            handle.close()
            raise CannotRun(f"another run is writing to {out}: run again once it has ended") from None
        _say(f"Note: {out} cannot be locked ({errno.errorcode.get(error.errno, type(error).__name__)}): start no other "
             "run to it until this one has ended")   # a disk that has no locks: the run goes on without one
    if handle.seek(0, os.SEEK_END) == 0:
        handle.write(b"The work folder of the claim intake command: removed at the end of a run.\n")
        handle.flush()
    return handle


def _release(work: Path, lock: BinaryIO) -> None:
    """Release the run's lock and remove the (empty) work folder. Its MARK goes while the lock is held where the
    system allows it (not on Windows, where it is open), so that a run that takes the lock meanwhile keeps
    all it has. A work folder that still holds something keeps its MARK: the next run empties it."""
    try:
        empty = all(child.name == MARK for child in work.iterdir())
    except OSError:
        empty = False
    if empty and os.name != "nt":
        try:
            (work / MARK).unlink()
        except OSError:
            pass
    _unlock(lock)
    if empty:
        try:
            if os.name == "nt":
                (work / MARK).unlink()   # fails if a run that started meanwhile has it open: the folder is its
            work.rmdir()
        except OSError:
            pass


def _unlock(handle: BinaryIO) -> None:
    """Release the run's lock (_lock), at once: Windows releases a lock left on a file it closes only when it has
    the time to, and the next run could find it still held."""
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    except OSError:
        pass
    finally:
        handle.close()


def _replaced(old: Path) -> bool:
    """Whether the earlier results in <out>/.old are all replaced (its MARK says so): they can go."""
    try:
        return (old / MARK).read_text(encoding="utf-8").splitlines()[:1] == [REPLACED]
    except (OSError, UnicodeDecodeError):
        return False


def _remove_old(old: Path) -> bool:
    """Remove <out>/.old: the folders in it first, its MARK last (while anything is left, it says what that is).
    Whether it is gone."""
    try:
        children = [child for child in old.iterdir() if child.name != MARK]
    except FileNotFoundError:
        return True
    except OSError:
        return False
    removed = [_remove(child) for child in children]
    return all(removed) and _remove(old)


def _steps(old: Path, out: Path) -> str:
    """What to do with earlier results the run moved away and could not put back (in <out>/.old)."""
    return (f"for each folder in it, move it back to {_shown(out)} if no folder there has its name (otherwise the "
            f"new results are in place), then delete {_shown(old)}")


def _dry_run(looks: list[FileLook], n_llm: int, estimate: str) -> Run:
    for number, look in enumerate(looks, start=1):
        _say()
        _say(_title(look, number, len(looks)))
        rows = [("Format", look.format), ("Form", FORM_NAMES.get(look.form)), ("Route", look.route),
                ("Cost", f"about ${look.estimate:.2f}" if look.reads else None)]
        for label, text in rows:
            if text is not None:
                _say(f"  {label:<11}{text}")
    _say()
    _say(f"Dry run: nothing was sent or saved. {n_llm} of {_count(len(looks), 'file')} would go to the LLM. "
         f"Estimated cost: {estimate}.")
    return Run(failed={look.path.name: _in_words(look.error) for look in looks if look.error is not None})


def _process(looks: list[FileLook], out: Path, work: Path, meter: Meter, summary, verbose: bool,
             max_cost: float | None) -> Run:
    """Each file through the front door; its results are put in place and its rows written before the next one
    starts."""
    run, screen = Run(), Screen(meter, verbose)
    table = csv.writer(summary, lineterminator="\n")
    summary_lost: list[str] = []   # why the summary could not be written, if it could not: the run stops
    logged = False                 # whether errors.log got something

    def write(*row) -> None:
        try:
            table.writerow(row)
            summary.flush()
        except OSError as error:   # say, a full disk
            summary_lost.append(f"{SUMMARY} could not be written ({type(error).__name__})")

    def not_done(look: FileLook, decision: str, why: str, calls: list[Call] = (), seconds: float = 0.0) -> None:
        write(look.path.name, look.path.stem, "", look.form or "", decision, "", len(calls),
              f"{sum(call.cost for call in calls):.4f}", f"{seconds:.1f}", why)
        if decision == FAILED:
            run.failed[look.path.name] = why
        else:
            run.not_started.append(look.path.name)

    write(*COLUMNS)
    waiting = list(looks)
    current: FileLook | None = None    # the file being processed: its rows are not written yet
    before, start = 0, 0.0             # how many LLM calls there were before it, and when it started
    failed_in_a_row, stopped = 0, None
    with _CtrlC(screen) as ctrl_c:
        try:
            while waiting and stopped is None:
                if ctrl_c.pressed:
                    stopped = "Ctrl+C was pressed"
                elif _Terminal.lost:
                    stopped = "the screen could not be written to"
                elif summary_lost:
                    stopped = summary_lost[0]
                if stopped is not None:
                    break
                number = len(looks) - len(waiting) + 1
                before, start = len(meter.calls), time.perf_counter()
                current = look = waiting.pop(0)
                screen.file(look, number, len(looks))
                if look.reads and max_cost is not None and meter.cost >= max_cost:
                    why = f"not started: the cost limit of {_dollars(max_cost)} is reached"
                    screen.problem(why)
                    not_done(look, NOT_STARTED, why)
                    current = None
                    continue
                meter.allowed = look.reads
                aside, stranded = out / WORK_OLD, None
                try:
                    results = _one_file(look, out, work, aside, meter, screen)
                except Exception as error:
                    expected = isinstance(error, (Refused, Changed, NotAgreed, NotWritable))   # nothing to log
                    if isinstance(error, NotSaved):
                        error.in_log = _log(out, look, error.__cause__, error.results)
                        logged, stranded = logged or error.in_log, error.stranded
                    elif not expected:
                        logged = _log(out, look, error, []) or logged
                    why = _in_words(error)
                    screen.problem(why)
                    failed_in_a_row += look.reads and not expected
                    not_done(look, FAILED, why, meter.calls[before:], time.perf_counter() - start)
                    current = None
                    if stranded is not None:
                        stopped = (f"the earlier results of {_safe(look.path.name)} could not be put back: they are "
                                   f"in {_shown(stranded)}")
                    elif _no_access(error):
                        stopped = "the LLM cannot be used: every other file would fail the same way"
                    elif failed_in_a_row >= MAX_FAILED_IN_A_ROW:
                        stopped = f"{failed_in_a_row} files for the LLM failed one after another"
                else:
                    seconds, calls = time.perf_counter() - start, meter.calls[before:]
                    if look.reads:
                        failed_in_a_row = 0
                    for result in results:
                        write(look.path.name, result.claim_id, result.source or "",
                              (result.form.form if result.form else None) or "", result.decision,
                              len(result.review.items), len(calls), f"{sum(call.cost for call in calls):.4f}",
                              f"{seconds:.1f}", "")
                    run.results += results
                    current = None
                    screen.results(results, out, calls, seconds)
                finally:
                    _empty(work)
                    if stranded is None and not _remove_old(aside) and stopped is None:
                        stopped = f"earlier results in {_shown(aside)} could not be removed"
        except KeyboardInterrupt:
            ctrl_c.ignore()
            stopped = "stopped at once by Ctrl+C"
            if current is not None:
                stopped += (": the file under way was not finished, and a request already sent for it may still be "
                            "billed")
                screen.problem("Ctrl+C was pressed")
                not_done(current, FAILED, "Ctrl+C was pressed", meter.calls[before:], time.perf_counter() - start)
        ctrl_c.ignore()
        for look in waiting:
            not_done(look, NOT_STARTED, f"not started: {stopped}")
        run.cost = meter.cost
        _end(run, out, stopped, logged)
    return run


def _one_file(look: FileLook, out: Path, work: Path, aside: Path, meter: Meter, screen: Screen) -> list[IntakeResult]:
    """One file through the front door: a copy of it as it was looked at, in `work`. Its results are written in
    `work`, then put in place in `out`, where they replace what an earlier run of the file left (moved to
    `aside`, then removed)."""
    if look.error is not None:
        raise look.error
    name, data = look.path.stem, look.path.read_bytes()
    if hashlib.sha256(data).digest() != look.digest:
        raise Changed("it changed after it was looked at: run again to process it")
    old_folders(out, name)               # nothing in the way of its results: refused here, before anything is sent
    copy = work / COPY / look.path.name
    try:                                 # and they can be written: a path too long fails here, not after the calls
        claim_folder(work, name)
        for probe in (PROBE, f"{name}.pdf"):
            (work / name / probe).write_bytes(b"")
            (work / name / probe).unlink()
        copy.parent.mkdir(exist_ok=True)
        copy.write_bytes(data)
    except OSError as error:
        raise NotWritable(f"its results cannot be written in the output folder ({type(error).__name__}), so nothing "
                          "was done with it: if the folder's path is long, a shorter one may help") from error
    try:
        results = process_file(copy, meter, folder=work, progress=screen.step)
    except NotWritten as error:
        raise NotSaved(error.results) from error.__cause__
    try:
        for result in results:
            _save(result, work)
        _put_in_place(results, name, work, out, aside)
    except Stranded as error:
        raise NotSaved(results, stranded=error.where) from error.__cause__
    except Exception as error:
        raise NotSaved(results) from error
    return results


def _save(result: IntakeResult, folder: Path) -> None:
    """The claim as data, in the claim's folder, which is then complete: its MARK lists its files (seal)."""
    text = json.dumps(to_json(result), indent=2, ensure_ascii=False, allow_nan=False)
    claim_folder(folder, result.claim_id)
    (folder / result.claim_id / "claim.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    seal(folder / result.claim_id)


def _put_in_place(results: list[IntakeResult], name: str, work: Path, out: Path, aside: Path) -> None:
    """Move the claim folders of a file from `work` to `out`, in place of what an earlier run of the file left
    there (front_door.old_folders), which is moved to `aside` first. If a move fails, all is undone: the new
    folders go back to `work`, the earlier ones back to `out`. If they cannot, Stranded (they stay in `aside`)."""
    old, moved, placed = old_folders(out, name), [], []
    try:
        if old:
            aside.mkdir()
            (aside / MARK).write_text(MOVED + "\n", encoding="utf-8", newline="\n")
        for folder in old:
            folder.rename(aside / folder.name)
            moved.append(folder)
        for result in results:
            (work / result.claim_id).rename(out / result.claim_id)
            placed.append(result.claim_id)
        if old:   # all replaced: what is in `aside` can go, whatever its names (a batch file can become one claim)
            (aside / MARK).write_text(REPLACED + "\n", encoding="utf-8", newline="\n")
    except BaseException as error:
        try:
            if old:   # not all replaced, after all (a second Ctrl+C can come just after REPLACED is written)
                (aside / MARK).write_text(MOVED + "\n", encoding="utf-8", newline="\n")
        except BaseException:   # noqa: BLE001
            pass
        try:
            for claim_id in reversed(placed):
                (out / claim_id).rename(work / claim_id)
        except BaseException:   # noqa: BLE001  then the earlier folder of that name cannot go back: Stranded
            pass
        try:
            for folder in moved:
                (aside / folder.name).rename(folder)
        except BaseException:
            raise Stranded(aside) from error
        raise


def _empty(work: Path) -> None:
    """The work folder, made empty for the next file (but for its MARK)."""
    try:
        for child in work.iterdir():
            if child.name != MARK:
                _remove(child)
    except OSError:
        pass


def _remove(folder: Path) -> bool:
    """Remove a folder of the run's own, with read-only files too. What cannot be removed (a file open in another
    program) is left. Whether the folder is gone (or was not there)."""
    def writable_then_again(function, path, error):
        os.chmod(path, stat.S_IWRITE)
        function(path)

    try:
        shutil.rmtree(folder, onexc=writable_then_again)
    except OSError:
        pass
    return not os.path.lexists(folder)


def _log(out: Path, look: FileLook, error: BaseException, results: list[IntakeResult]) -> bool:
    """The whole error, and the results that could not be saved, in the output folder's errors.log (they may
    quote the claim, as the results do). Whether it could be written."""
    try:
        with (out / ERRORS).open("a", encoding="utf-8", errors="backslashreplace", newline="\n") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')}  {look.path.name}\n"
                    + "".join(traceback.format_exception(error)) + "\n")
            for result in results:
                f.write(f"The results of {result.claim_id}, which could not be saved in their folder:\n"
                        + json.dumps(to_json(result), indent=2, ensure_ascii=False, allow_nan=False) + "\n\n")
        return True
    except Exception:   # noqa: BLE001  the run goes on: the screen and the summary say what failed
        return False


def _end(run: Run, out: Path, stopped: str | None, logged: bool) -> None:
    accepted = sum(result.decision == ACCEPT for result in run.results)
    _say()
    if stopped is not None:
        _say(f"Stopped: {stopped}.")
    _say(f"Done: {_count(len(run.results), 'claim')}, {accepted} accepted, {len(run.results) - accepted} for a "
         f"person. LLM cost: ${run.cost:.3f}.")
    if run.failed:
        _say(f"Failed: {', '.join(_safe(name) for name in run.failed)}")
    if run.not_started:
        _say(f"Not started: {_count(len(run.not_started), 'file')} (listed in the summary)")
    if os.path.lexists(out / WORK_OLD):
        _say(f"Earlier results, all replaced, are left in {_shown(out / WORK_OLD)}: delete it (or the next run will)."
             if _replaced(out / WORK_OLD) else
             f"Earlier results are left in {_shown(out / WORK_OLD)}: {_steps(out / WORK_OLD, out)}.")
    if logged:
        _say(f"Details of what failed: {_shown(out / ERRORS)}")
    _say(f"Summary: {_shown(out / SUMMARY)}")


# =============================================================================
# 5. The command
# =============================================================================


def _quiet_stdout() -> None:
    """Point stdout at nothing, so that Python's last flush, as it exits, does not fail on the closed screen."""
    try:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except (OSError, ValueError):
        pass


def main(argv: list[str] | None = None, prog: str = "python -m intake") -> int:
    """The command line. Returns the exit code: 0 every file was processed, 1 some were not, 2 the run could not
    start."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Read medical claims (X12 837 files, PDFs, scans, faxes, pictures) into checked data. Every claim "
                    "is accepted, or sent to a person with a list of what to check.")
    parser.add_argument("source", metavar="FILE_OR_FOLDER", help="a claim file, or a folder with claim files")
    parser.add_argument("--out", default=DEFAULT_OUT, metavar="FOLDER",
                        help="where the results go (default: outputs/claims in the current folder)")
    parser.add_argument("--verbose", action="store_true",
                        help="also show which checks flagged which boxes, and each LLM call's tokens, time and cost")
    parser.add_argument("--dry-run", action="store_true",
                        help="only show what each file is, its route and its estimated cost: nothing is sent or saved")
    parser.add_argument("--max-cost", type=float, metavar="DOLLARS",
                        help="send no other file to the LLM once this much is spent")
    parser.add_argument("--yes", action="store_true", help="do not ask before using the LLM, which costs money")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}",
                        help="show the agent's version and exit")
    args = parser.parse_args(argv)
    try:
        run = run_intake(args.source, args.out, verbose=args.verbose, dry_run=args.dry_run, max_cost=args.max_cost,
                         yes=args.yes)
    except CannotRun as error:
        print(_plain(f"Cannot run: {error}"), file=sys.stderr)
        return 2
    except KeyboardInterrupt:   # in the moment before or after the files are processed
        _say()
        _say("Stopped by Ctrl+C.")
        return 1
    finally:
        if _Terminal.lost:
            _quiet_stdout()
    return 1 if run.failed or run.not_started else 0


def installed() -> int:
    """The installed command, claim-intake (pyproject.toml): main() under that name."""
    return main(prog="claim-intake")
