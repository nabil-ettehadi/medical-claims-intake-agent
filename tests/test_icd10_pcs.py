"""Tests for intake/icd10_pcs.py: the ICD-10-PCS code set the UB-04 checks use."""

import io
import zipfile

import pytest

from generator.reference.codes import ICD10_PCS
from intake import icd10_pcs
from intake.icd10_pcs import CODES_FILE, SHAPE, codes_in_cms_file, is_pcs_code, pcs_codes


def test_the_code_list_is_one_code_per_line_sorted_and_unique():
    lines = CODES_FILE.read_bytes().decode("ascii").split("\n")
    assert lines[-1] == ""  # ends with a newline
    codes = lines[:-1]
    assert len(codes) == len(pcs_codes()) == 79_296  # CMS fiscal years 2026 and 2027 together
    assert codes == sorted(set(codes)) and all(SHAPE.fullmatch(code) for code in codes)


def test_every_code_the_dataset_can_print_is_in_the_code_set():
    assert [code for code in ICD10_PCS if not is_pcs_code(code)] == []


def test_a_code_with_the_right_shape_may_still_not_exist():
    assert is_pcs_code("027034Z") and is_pcs_code("0270346")
    assert not is_pcs_code("0270342") and SHAPE.fullmatch("0270342")


def _cms_zip(tmp_path, name: str, lines: list[str]) -> str:
    """A CMS code file: a zip with icd10pcs_codes_YYYY.txt (a code, a space, its description) and other files."""
    path = tmp_path / f"{name}.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(name, "".join(f"{line}\r\n" for line in lines))
        archive.writestr("codes_addenda_2027.txt", "Add:         0270342 not a code list\r\n")
    return str(path)


def test_the_list_is_rebuilt_from_the_cms_files(tmp_path, monkeypatch, capsys):
    a = _cms_zip(tmp_path, "icd10pcs_codes_2026.txt", ["027034Z Dilation ...", "0DB68ZX Excision ..."])
    b = _cms_zip(tmp_path, "icd10pcs_codes_2027.txt", ["0016070 Bypass ...", "027034Z Dilation ..."])
    monkeypatch.setattr(icd10_pcs, "CODES_FILE", tmp_path / "codes.txt")
    monkeypatch.setattr("sys.argv", ["icd10_pcs", a, b])
    icd10_pcs.main()
    assert (tmp_path / "codes.txt").read_bytes() == b"0016070\n027034Z\n0DB68ZX\n"
    assert "3 codes written" in capsys.readouterr().out


@pytest.mark.parametrize("line", ["027034 Dilation", "0270O4Z Dilation", "027034Z"])
def test_a_file_that_is_not_a_code_list_is_refused(tmp_path, line):
    with pytest.raises(SystemExit):
        codes_in_cms_file(_cms_zip(tmp_path, "icd10pcs_codes_2026.txt", ["027034Z Dilation ...", line]))
