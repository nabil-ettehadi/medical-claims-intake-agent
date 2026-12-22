"""Where the page pictures of the measured runs can be checked pixel by pixel.

The claim PDFs use the standard fonts Helvetica and Courier without embedding them, and PDFium, which draws the
page pictures, draws those fonts with the fonts the system has: Windows has other fonts than Linux or macOS. The
dataset's scans and faxes, the reference pictures of the forms and every measured run were made on Windows, so
the tests that pin those pictures run on Windows only. Elsewhere they are skipped; the CI runs them on Windows.
"""

import sys

import pytest

MEASURED_SYSTEM = sys.platform == "win32"

measured_pictures = pytest.mark.skipif(
    not MEASURED_SYSTEM,
    reason="pins page pictures as Windows draws them, and this system draws the forms' fonts differently")
