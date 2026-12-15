"""What can happen to a claim's page on its way in, to check the form detector (intake/forms.py).

A page can be printed off-centre or shrunk to fit, scanned a little crooked,
with the scanner lid's dark band at an edge; it can be stamped RECEIVED, carry
a barcode label, or notes written in the margin. Each change below is applied
to the picture of page 1 (grey, one pixel per point: 612 x 792), and the
detector must still know the form.

    changed = CHANGES["stamp"](picture)
"""

import random

from PIL import Image, ImageDraw

PAGE_W, PAGE_H = 612, 792  # points; the picture's pixels are points, y counts down from the top


def _affine(picture, coefficients):
    return picture.transform((PAGE_W, PAGE_H), Image.Transform.AFFINE, coefficients,
                             resample=Image.Resampling.BICUBIC, fillcolor=255)


def moved(right: float, down: float):
    """The page content moved right and down, in points (negative: left, up)."""
    return lambda picture: _affine(picture, (1, 0, -right, 0, 1, -down))


def shrunk(scale: float, about: str = "centre"):
    """Printed at a scale (0.90: shrunk to 90%), about the centre of the page or its top-left corner."""
    x, y = (PAGE_W / 2, PAGE_H / 2) if about == "centre" else (0, 0)
    return lambda picture: _affine(picture, (1 / scale, 0, x - x / scale, 0, 1 / scale, y - y / scale))


def turned(degrees: float):
    """Scanned a little crooked (counter-clockwise, in degrees)."""
    return lambda picture: picture.rotate(degrees, resample=Image.Resampling.BICUBIC, fillcolor=255)


def dark_bands(depth: float, sides: str = "tblr", grey: int = 30):
    """Dark bands at the edges (t, b, l, r), depth points deep: a scanner lid, a fax border."""
    def change(picture):
        picture = picture.copy()
        draw = ImageDraw.Draw(picture)
        k = int(round(depth))
        boxes = {"t": [0, 0, PAGE_W, k], "b": [0, PAGE_H - k, PAGE_W, PAGE_H],
                 "l": [0, 0, k, PAGE_H], "r": [PAGE_W - k, 0, PAGE_W, PAGE_H]}
        for side in sides:
            draw.rectangle(boxes[side], fill=grey)
        return picture
    return change


def barcode(picture):
    """A black barcode label in the top-right margin."""
    picture, r = picture.copy(), random.Random("barcode")
    draw = ImageDraw.Draw(picture)
    x = 430
    while x < 590:
        width = r.choice([1, 1, 2, 3])
        draw.rectangle([x, 8, x + width - 1, 34], fill=0)
        x += width + r.choice([1, 2, 3])
    return picture


def stamp(picture):
    """A black RECEIVED stamp across the top of the form."""
    picture = picture.copy()
    draw = ImageDraw.Draw(picture)
    draw.rectangle([380, 20, 560, 70], outline=0, width=3)
    draw.text((400, 38), "RECEIVED DEC 14 2026", fill=0)
    return picture


def handwriting(picture):
    """Pen strokes in the margin and over the form."""
    picture, r = picture.copy(), random.Random("handwriting")
    draw = ImageDraw.Draw(picture)
    for _ in range(6):
        x, y = r.randint(5, 300), r.randint(100, 700)
        draw.line([(x + r.randint(-40, 40), y + r.randint(-8, 8)) for _ in range(8)], fill=0, width=2)
    return picture


def together(*changes):
    """Several changes, one after the other."""
    def change(picture):
        for one in changes:
            picture = one(picture)
        return picture
    return change


CHANGES = {
    "none": lambda picture: picture,
    "moved 0.25in right, 0.75in down": moved(18, 54),
    "moved 0.5in left": moved(-36, 0),
    "shrunk to 90%": shrunk(0.90),
    "shrunk to 90%, to the top left": shrunk(0.90, "top-left"),
    "turned 3 degrees": turned(3),
    "dark bands 0.1in all round": dark_bands(7.2),
    "dark bands 0.25in, left and top": dark_bands(18, "lt"),
    "dark band 0.5in, left": dark_bands(36, "l"),
    "grey band 0.25in, left": dark_bands(18, "l", grey=150),
    "barcode": barcode,
    "stamp": stamp,
    "handwriting": handwriting,
    "barcode, stamp and dark bands": together(barcode, stamp, dark_bands(10, "lt")),
    "shrunk, turned and moved": together(shrunk(0.95), turned(-1.5), moved(14, 22)),
}
