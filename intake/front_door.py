"""The front door of the Claim Intake Agent: any claim file in, one checked result for each claim in it.

    process_file(path, client)  ->  [IntakeResult, ...]

A file's content says what it is, not its name:

    a picture          TIFF, PNG or JPEG       a scanned or faxed form, as a scanner or a fax server
                                               sends it: made a PDF, one letter page for each picture,
                                               then the PDF route
    an X12 837 file    it starts with ISA      x12_reader.py reads every claim in it, and each is
                                               checked and decided (pipeline.process_x12_claim).
                                               Code only: no LLM model, no cost.
    a PDF              %PDF                    the PDF route (pipeline.process_claim): sort, read,
                                               check, re-read, verify, decide. A secured
                                               (encrypted) PDF: a person looks at it
    anything else                              not recognized: a person looks at it

A claim's id is the file's name without its extension (claim_0034 for claim_0034.txt). An 837 file
with more than one claim (a batch) gives name#1, name#2, ... in the file's order, so no file's own name
may end in #<number>. The names of the files of one run must differ, ignoring case: two files with the
same name would get the same claim id (one with the same name as a file in process is refused).

The PDF route finds its file with config.pdf_path(claim_id), and config.claim_file points the claim
id at this file while the claim is processed: the route itself is unchanged. It calls the LLM
model, which costs money; an 837 file costs nothing.

cli.py runs the front door from a terminal, on one file or a folder.
"""

import hashlib
import io
import math
import os
import re
import shutil
import tempfile
import unicodedata
from contextlib import ExitStack
from pathlib import Path

import pypdf
from PIL import Image, ImageSequence
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfutils import readJPEGInfo
from reportlab.pdfgen.canvas import Canvas

from intake.config import claim_file
from intake.forms import CMS1500, UB04
from intake.pipeline import (IMAGE, PDF, X12, IntakeResult, Progress, file_problems_review, no_progress,
                             process_claim, process_x12_claim, write_review_sheet, write_x12_review_sheet)
from intake.review import FILE_PROBLEM, LOW, REVIEW, ClaimReview, ReviewItem
from intake.x12_reader import is_x12, read_837

X12_FILE, PDF_FILE, PICTURE = "X12", "PDF", "picture"   # what a file is (sniff)
PICTURE_STARTS = (b"II*\x00", b"MM\x00*", b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")   # TIFF, PNG, JPEG
LETTER = (612.0, 792.0)    # points: the 8.5 x 11 inch page both forms are printed on
LETTER_SHAPE = 0.01        # a picture within 1% of a letter page's shape goes on one (crops.py allows 1%)
LOWEST_DPI = 50            # a lower resolution says nothing about the page (a standard fax is 204 x 98 dpi)
BATCH_NUMBER = r"#\d+"     # name#1, name#2, ...: the claims of a batch file
MARK = ".claim-intake"     # in each claim folder the front door makes: only a folder with it is ever removed
MARK_NOTE = ("Made by the claim intake agent. When a file with this name is processed again, this folder is "
             "replaced if it holds only the files below, unchanged (SHA-256):")   # the MARK's first line (seal)
LISTED = re.compile(r"([0-9a-f]{64})  (.+)")   # a line of the MARK: a file's SHA-256 and its name
SYSTEM_FILES = (".DS_Store", "Thumbs.db", "desktop.ini")   # what macOS and Windows add to a folder someone opened


class Refused(ValueError):
    """A file the front door does not process because of its name or of where its results would go. Nothing was
    sent, written or removed."""


class NotWritten(Exception):
    """A file's claims were read, but a claim's folder could not be written (its review sheet, say): `results`
    has them, so that what the LLM model's replies cost is not lost with the folder. The cause is the error's
    __cause__."""

    def __init__(self, results: list[IntakeResult]):
        super().__init__("the folder of the claim could not be written")
        self.results = results


def sniff(data: bytes) -> str | None:
    """PICTURE, X12_FILE, PDF_FILE, or None (not recognized), from the content of a file."""
    if data.startswith(PICTURE_STARTS):   # first: a picture's own text may hold anything
        return PICTURE
    if is_x12(data):
        return X12_FILE
    if b"%PDF-" in data[:1024]:  # the PDF standard allows the header anywhere in the first 1024 bytes
        return PDF_FILE
    return None


SECURED = "the PDF is secured (encrypted): this agent reads only PDFs without security, so run a copy saved without it"


def is_secured(pdf: Path) -> bool:
    """Whether a PDF is secured (encrypted), even with no password to open it: this agent does not decrypt a
    PDF, so a person looks at it."""
    try:
        return pypdf.PdfReader(pdf).is_encrypted
    except Exception:   # a damaged file: detect_form says so
        return False


def process_file(path: Path | str, client=None, *, folder: Path | None = None,
                 progress: Progress = no_progress) -> list[IntakeResult]:
    """Every claim in one file, checked and decided: one result for each claim (several for an 837
    batch file), or one result that sends the file to a person if no claim can be read from it.

    `client` is the LLM model's client (llm.get_client()): needed for a PDF or a picture, not for an
    837 file. `folder`, if given, gets a folder for each claim, folder/<claim id>: the review sheet of a
    claim a person must look at, and the PDF a picture file was made into. What an earlier run of a file
    with this name left there is removed first: only folders the front door made, holding only the files it
    wrote there, unchanged (their MARK file lists them: seal; old_folders).
    `progress` is told each step of a PDF or a picture as it starts and ends (see pipeline.Progress).

    Refused (ValueError), with nothing written: a name that cannot be a claim id, a file inside a folder
    its results would replace, something in the way of its results, a file with the same name as one in
    process. NotWritten, with the results: a claim's folder could not be written once the file was read.
    """
    path = Path(path)
    folder = None if folder is None else Path(folder)
    name = path.stem
    check_name(path, folder)
    data = path.read_bytes()
    kind = sniff(data)
    if kind in (PDF_FILE, PICTURE) and client is None:
        raise ValueError(f"{path.name} is a {kind}: the LLM model reads it, so pass its client")
    with ExitStack() as stack:
        pdf = path
        if kind == PICTURE:
            where = folder / name if folder is not None else Path(stack.enter_context(tempfile.TemporaryDirectory()))
            pdf = where / f"{name}.pdf"
        stack.enter_context(claim_file(name, pdf))   # the name first, for the whole file: nothing is written for
        if folder is not None:                       # a file whose name is in use
            _clear(folder, name)
        results = _routed(name, data, kind, pdf, client, folder, progress)
        if folder is not None:
            try:
                for result in results:
                    if (folder / result.claim_id / MARK).is_file():
                        seal(folder / result.claim_id)
            except Exception as error:   # say, a full disk: the results are not lost with their folders
                raise NotWritten(results) from error
    return results


def _routed(name: str, data: bytes, kind: str | None, pdf: Path, client, folder: Path | None,
            progress: Progress) -> list[IntakeResult]:
    """The file down its route (process_file): code for an 837 file, the LLM model for a PDF or a picture (made
    the PDF `pdf`)."""
    if kind == X12_FILE:
        return _x12_file(name, data, folder)
    if kind is None:
        return [_not_read(name, None, "the file was not recognized: it is not an X12 837 file, a PDF or a "
                          "picture (TIFF, PNG, JPEG)", folder)]
    if kind == PDF_FILE and is_secured(pdf):
        return [_not_read(name, PDF, SECURED, folder)]
    if kind == PICTURE:
        if folder is not None:
            claim_folder(folder, name)
        reason = picture_pdf(data, pdf)
        if reason is not None:
            return [_not_read(name, IMAGE, f"the picture could not be made a PDF: {reason}", folder)]
    result = process_claim(client, name, progress=progress)
    if kind == PICTURE:
        result.source = IMAGE
    if folder is not None and result.decision == REVIEW:
        try:
            claim_folder(folder, name)
            if result.form is not None and result.form.form in (CMS1500, UB04):
                write_review_sheet(name, result.review, folder / name, form=result.form.form)
            else:   # the form was not recognized (or the PDF could not be read): no box to show
                write_x12_review_sheet(name, result.review, folder / name, x12=None, segments=[])
        except Exception as error:   # say, a full disk: the result is not lost with its sheet
            raise NotWritten([result]) from error
    return [result]


def _own_folders(name: str) -> re.Pattern:
    """The names of the folders a file's claims get: name, or name#1, name#2, ... (case as the system
    compares names)."""
    return re.compile(re.escape(os.path.normcase(name)) + f"({BATCH_NUMBER})?")


def check_name(path: Path, folder: Path | None) -> None:
    """Refuse a file whose name cannot be a claim id, or that is inside a folder its results would replace."""
    name = path.stem
    if any(unicodedata.category(c) in ("Cc", "Cs") for c in path.name):   # a line break, a byte that is not text
        raise Refused(f"{path.name!r}: its name holds a control character or one that is not valid text, so it "
                      "cannot be a claim id")
    reserved = getattr(os.path, "isreserved", lambda _: False)   # Windows: CON, NUL, ..., a name ending in . or space
    if not name.strip(". ") or name != name.rstrip(". ") or re.search(f"{BATCH_NUMBER}$", name) or reserved(name):
        raise Refused(f"{path.name}: its name cannot be a claim id (a name of dots only, one that ends in a dot "
                      "or a space, one the system keeps, or one that ends in #<number>, kept for the claims of "
                      "a batch file)")
    if folder is None:
        return
    folder = folder.resolve()
    own = (folder / name).resolve()   # also a Windows short name (LONGCL~1) is another folder's
    if own.parent != folder or os.path.normcase(own.name) != os.path.normcase(name):
        raise Refused(f"{path.name}: folder/{name} would not be a folder of its own in {folder} (it is {own})")
    try:
        inside = path.resolve().relative_to(folder).parts
    except ValueError:
        return
    if len(inside) > 1 and _own_folders(name).fullmatch(os.path.normcase(inside[0])):
        raise Refused(f"{path} is in {folder / inside[0]}, a folder its results replace")


def old_folders(folder: Path, name: str) -> list[Path]:
    """The folders an earlier run of a file with this name left in `folder`, which its results replace:
    folder/name, or folder/name#1, name#2, ... (no other file's name ends in #<number>).

    Refused if anything there is not only the agent's: a file, or a folder without the front door's MARK
    file; a claim folder holding a file the agent did not write there, or one changed since (a reviewer's
    notes, a review sheet someone typed in: _not_the_agents); a folder whose MARK lists no files (made by
    an earlier version of the agent); a name that differs from one of them only in case (a disk that
    ignores case would take one for the other)."""
    if not folder.is_dir():
        return []
    own = _own_folders(name)
    alike = re.compile(own.pattern, re.IGNORECASE)
    old = []
    for child in folder.iterdir():
        if own.fullmatch(os.path.normcase(child.name)):
            old.append(child)
        elif alike.fullmatch(child.name):
            raise Refused(f"{child} has the name of this file's results folder but for case: rename or move it")
    for child in old:
        if child.is_symlink() or child.is_junction() or not child.is_dir() or not (child / MARK).is_file():
            raise Refused(f"{child} is in the way of this file's results and is not a folder this agent made "
                          f"(it has no {MARK} file): it is left as it is")
        others = _not_the_agents(child)
        if others is None:
            raise Refused(f"{child}: its {MARK} file does not list the files this agent wrote there (an earlier "
                          "version of the agent made it): delete or move the folder, then run again")
        if others:
            names = sorted(file if file.isprintable() else repr(file) for file in others)
            listed = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
            raise Refused(f"{child} holds {listed}, which this agent did not write (or which changed since it "
                          "wrote them): move them out of it, then run again (the folder is replaced)")
    return old


def _not_the_agents(folder: Path) -> list[str] | None:
    """The files in a claim folder that are not the agent's: not listed in its MARK (seal), or changed since
    (their SHA-256 differs), or not a file. Not counted: the MARK, and what the system adds when someone
    opens the folder (removed with it): SYSTEM_FILES, and the ._ files macOS writes on some disks. None if
    the MARK is not one this version of the agent writes: an earlier version made the folder, or a person
    changed the MARK."""
    try:
        lines = (folder / MARK).read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        return None
    if not lines or lines[0] != MARK_NOTE:
        return None
    listed = {match[2]: match[1] for match in map(LISTED.fullmatch, lines[1:]) if match}
    others = []
    for child in folder.iterdir():
        if child.is_symlink() or not child.is_file():
            others.append(child.name)
        elif not (child.name == MARK or child.name in SYSTEM_FILES or child.name.startswith("._")
                  or child.name in listed and _sha256(child) == listed[child.name]):
            others.append(child.name)
    return others


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seal(where: Path) -> None:
    """List in the MARK of a claim folder every file the agent wrote there, with its SHA-256: a later run of the
    file replaces the folder only if it holds these files, unchanged (old_folders). Called once the folder is
    complete."""
    files = sorted(p for p in where.iterdir() if p.name != MARK and p.is_file() and not p.is_symlink())
    (where / MARK).write_text(MARK_NOTE + "\n" + "".join(f"{_sha256(p)}  {p.name}\n" for p in files),
                              encoding="utf-8", newline="\n")


def _clear(folder: Path, name: str) -> None:
    """Remove what an earlier run of a file with this name left in `folder` (old_folders): all of it, or,
    if anything there is refused, nothing."""
    for child in old_folders(folder, name):
        shutil.rmtree(child)


def claim_folder(folder: Path, claim_id: str) -> None:
    """Make folder/<claim id>, with the front door's MARK (listing no file yet: seal)."""
    where = folder / claim_id
    where.mkdir(parents=True, exist_ok=True)
    (where / MARK).write_text(MARK_NOTE + "\n", encoding="utf-8", newline="\n")


def _x12_file(name: str, data: bytes, folder: Path | None) -> list[IntakeResult]:
    """Every claim of an 837 file; the file's own problems (its envelope) go with each of them."""
    read = read_837(data)
    if not read.claims:
        results = [IntakeResult(name, None, [], None, None, file_problems_review(read.problems), None, X12)]
    else:
        ids = [name] if len(read.claims) == 1 else [f"{name}#{claim.number}" for claim in read.claims]
        results = [process_x12_claim(claim_id, claim, read.problems) for claim_id, claim in zip(ids, read.claims)]
    if folder is not None:
        for result in results:
            if result.decision == REVIEW:
                claim_folder(folder, result.claim_id)
            write_x12_review_sheet(result.claim_id, result.review, folder / result.claim_id, x12=result.x12,
                                   segments=read.segments)
    return results


def _not_read(name: str, source: str | None, reason: str, folder: Path | None) -> IntakeResult:
    """A file no route can read: a person looks at it."""
    review = ClaimReview(REVIEW, [ReviewItem(FILE_PROBLEM, LOW, reason, [], {})], {})
    if folder is not None:
        claim_folder(folder, name)
        write_x12_review_sheet(name, review, folder / name, x12=None, segments=[])
    return IntakeResult(name, None, [], None, None, review, None, source)


# =============================================================================
# A picture made a PDF
# =============================================================================


def picture_pdf(data: bytes, pdf: Path) -> str | None:
    """Make a picture file (TIFF, PNG or JPEG) a PDF at `pdf`: one letter page for each picture in it (a
    TIFF can hold several pages), every pixel unchanged. A JPEG goes into the PDF as it is; any other
    picture without loss. Both claim forms are printed on letter paper, so a picture that does not have
    a letter page's shape (at its resolution, if it has one) is refused.

    Returns None, or why the file cannot be made a PDF (then no PDF is left at `pdf`).
    """
    try:
        pages = _pages(data)
        if isinstance(pages, str):
            return pages
        canvas = Canvas(str(pdf))
        for source, _ in pages:
            canvas.setPageSize(LETTER)
            canvas.drawImage(source, 0, 0, *LETTER)
            canvas.showPage()
        canvas.save()
    except Exception as error:  # a damaged picture: whatever stops it being read, a person looks at it
        pdf.unlink(missing_ok=True)
        text = re.sub(r" ?<[^<>]* at 0x[0-9A-Fa-f]+>", "", str(error))   # Pillow names a file <... object at 0x...>
        return f"it could not be read ({type(error).__name__}: {text})"
    # each page holds its picture, at its size in pixels (a picture the PDF library could not take
    # would be a small stand-in)
    if _picture_sizes(pdf) != [[pixels] for _, pixels in pages]:
        pdf.unlink()
        return "the PDF made from it does not hold its pictures as they are"
    return None


def _picture_sizes(pdf: Path) -> list[list[tuple[int, int]]]:
    """The size in pixels of each picture on each page of a PDF."""
    sizes = []
    for page in pypdf.PdfReader(pdf).pages:
        objects = [o.get_object() for o in page["/Resources"].get("/XObject", {}).values()]
        sizes.append([(int(o["/Width"]), int(o["/Height"])) for o in objects if o.get("/Subtype") == "/Image"])
    return sizes


def _pages(data: bytes) -> list[tuple] | str:
    """(what to draw, its size in pixels) for each page of the file, or why it cannot be made a PDF."""
    picture = Image.open(io.BytesIO(data))
    # only a TIFF holds pages: the other pictures of a PNG (an animation) or a JPEG (a camera's preview) are not
    several = picture.format == "TIFF" and getattr(picture, "n_frames", 1) > 1
    pages = []
    for number, frame in enumerate(ImageSequence.Iterator(picture) if several else [picture], start=1):
        if several and frame.tag_v2.get(254, 0) & 0b101:   # NewSubfileType: a preview or a mask of a page
            continue
        where = f"picture {number} of the file" if several else "the picture"
        frame.load()                                       # all of it decodes (a file cut short stops here)
        why = _not_letter(frame, picture.format) or _not_8_bits(frame, picture.format, data)
        if why:
            return f"{where} {why}"
        if picture.format == "JPEG" and _jpeg_as_is(data, frame):
            source = ImageReader(io.BytesIO(data))         # its bytes go into the PDF unchanged
        else:
            pixels = _lossless(frame)
            if isinstance(pixels, str):
                return f"{where} {pixels}"
            source = ImageReader(pixels)
        pages.append((source, frame.size))
    return pages or "the file holds no page (only previews or masks)"


def _dpi(frame: Image.Image, fmt: str) -> tuple[float, float] | None:
    """The picture's resolution in dots per inch, if it has a usable one. A TIFF's is read from its own
    page (Pillow keeps the previous page's when a page has none)."""
    try:
        if fmt == "TIFF":
            tags = frame.tag_v2
            x, y, unit = tags.get(282), tags.get(283), tags.get(296, 2)   # X, YResolution; unit 2 inch, 3 cm
            if x is None or y is None or unit not in (2, 3):
                return None
            dpi = (float(x) * (2.54 if unit == 3 else 1), float(y) * (2.54 if unit == 3 else 1))
        else:
            info = frame.info.get("dpi")
            if not info or len(info) != 2:
                return None
            dpi = (float(info[0]), float(info[1]))
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return dpi if all(math.isfinite(d) and d >= LOWEST_DPI for d in dpi) else None


def _not_letter(frame: Image.Image, fmt: str) -> str | None:
    """Why the picture is not a letter page, or None. Its shape in inches at its resolution (a fax's dots
    are not square), or in pixels if it has none."""
    width, height = frame.size
    dpi = _dpi(frame, fmt)
    shape = (width / dpi[0]) / (height / dpi[1]) if dpi else width / height
    if abs(shape / (LETTER[0] / LETTER[1]) - 1) <= LETTER_SHAPE:
        return None
    at = f" at {dpi[0]:g} x {dpi[1]:g} dpi" if dpi else " (no resolution)"
    return (f"is {width} x {height} pixels{at}: not the shape of a letter page (8.5 x 11 inches), the paper both "
            "claim forms are printed on")


def _not_8_bits(frame: Image.Image, fmt: str, data: bytes) -> str | None:
    """Why the picture has more than 8 bits per sample, or None. (Pillow opens a 16-bit color PNG as 8-bit.)"""
    if fmt == "PNG":
        bits = data[24]                                     # the bit depth, in IHDR: always the first chunk
    elif fmt == "TIFF":
        value = frame.tag_v2.get(258, 1)                    # BitsPerSample
        bits = max(value) if isinstance(value, tuple) else int(value)
    else:
        return None
    return f"has {bits} bits per sample: this agent reads pictures of up to 8" if bits > 8 else None


def _jpeg_as_is(data: bytes, frame: Image.Image) -> bool:
    """Whether the JPEG can go into the PDF as it is: an 8-bit gray or color JPEG whose header the PDF
    library reads as Pillow does (else it would put a stand-in picture in its place)."""
    try:
        width, height, components, _ = readJPEGInfo(io.BytesIO(data))
    except Exception:
        return False
    return (width, height) == frame.size and (components, frame.mode) in ((1, "L"), (3, "RGB"))


def _lossless(frame: Image.Image) -> Image.Image | str:
    """The picture in a mode the PDF holds without loss (8-bit gray, RGB or CMYK), or why not. Black and
    white (a fax) becomes gray, a palette RGB, and a transparent background white."""
    mode = frame.mode
    if mode in ("L", "RGB", "CMYK"):
        return frame.copy()
    if mode == "1":
        return frame.convert("L")
    if mode in ("P", "PA", "LA", "RGBA"):
        rgba = frame.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        flat = Image.alpha_composite(white, rgba).convert("RGB")
        return flat.convert("L") if mode == "LA" else flat
    return f"is a {mode} picture (more than 8 bits, or a kind of color this agent does not read)"
