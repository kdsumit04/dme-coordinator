from pathlib import Path

import pytest

from dme.adapters.files.csv_rows import CsvFormatError
from dme.adapters.files.directory_csv import CsvDirectory, supplier_slug

HEADER = "supplier_name,phone,address\n"
GOOD_ROW = 'Acme Supply,(312) 555-0100,"1 Main St, Chicago, IL 60601"\n'
EXPECTED_IDS = [
    "lakeshore-home-medical-equipment",
    "windy-city-mobility-dme",
    "prairie-state-medical-supply",
    "northside-careplus-equipment",
    "chicagoland-durable-medical",
    "roosevelt-medical-supply-co",
    "halsted-home-health-supply",
    "midwest-mobility-solutions",
    "belmont-medical-equipment",
    "lincoln-park-dme-services",
    "south-loop-medical-supply",
    "evanston-home-medical",
]


def _write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "directory.csv"
    path.write_text(HEADER + body, encoding="utf-8")
    return path


async def test_t4_1_directory_has_twelve_suppliers_with_stable_ids(repo_root: Path) -> None:
    listings = await CsvDirectory(repo_root / "data/supplier_directory.csv").list_suppliers()
    assert [listing.supplier_id for listing in listings] == EXPECTED_IDS
    northside = listings[3]
    assert northside.name == "Northside CarePlus Equipment"
    assert northside.phone == "(773) 555-0288"
    assert northside.address == "5215 N Clark St, Chicago, IL 60640"


def test_t4_1_slug_collapses_symbols() -> None:
    assert supplier_slug("Windy City Mobility & DME") == "windy-city-mobility-dme"
    assert supplier_slug("  --Odd   Name!!  ") == "odd-name"


def test_t4_2_blank_phone_names_its_row_number(tmp_path: Path) -> None:
    path = _write(tmp_path, GOOD_ROW + GOOD_ROW.replace("Acme", "Beta") + 'Gamma,,"3 Elm St"\n')
    with pytest.raises(CsvFormatError) as raised:
        CsvDirectory(path)
    assert str(raised.value) == "directory.csv data row 3: invalid phone"


def test_t4_2_wrong_column_count_names_its_row_number(tmp_path: Path) -> None:
    path = _write(tmp_path, GOOD_ROW + "Beta,(312) 555-0101\n")
    with pytest.raises(CsvFormatError) as raised:
        CsvDirectory(path)
    assert str(raised.value) == "directory.csv data row 2: expected 3 columns, got 2"


def test_t4_2_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path, GOOD_ROW + GOOD_ROW.replace("Acme Supply", "ACME  supply!"))
    with pytest.raises(CsvFormatError) as raised:
        CsvDirectory(path)
    assert str(raised.value) == "directory.csv data row 2: duplicate supplier id 'acme-supply'"


def test_junk_around_a_valid_phone_is_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path, 'Acme,junk (312) 555-0100 trailing,"1 Main St"\n')
    with pytest.raises(CsvFormatError) as raised:
        CsvDirectory(path)
    assert str(raised.value) == "directory.csv data row 1: invalid phone"


def test_header_mismatch_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "directory.csv"
    path.write_text("name,phone,address\n" + GOOD_ROW, encoding="utf-8")
    with pytest.raises(CsvFormatError, match="header"):
        CsvDirectory(path)


async def test_fully_blank_lines_are_skipped_and_do_not_shift_row_numbers(tmp_path: Path) -> None:
    path = _write(tmp_path, GOOD_ROW + "\n\n" + 'Beta,,"2 Elm St"\n')
    with pytest.raises(CsvFormatError) as raised:
        CsvDirectory(path)
    assert str(raised.value) == "directory.csv data row 2: invalid phone"
    clean = _write(tmp_path, GOOD_ROW + "\n" + GOOD_ROW.replace("Acme", "Beta"))
    assert [s.supplier_id for s in await CsvDirectory(clean).list_suppliers()] == [
        "acme-supply",
        "beta-supply",
    ]
