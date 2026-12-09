import csv
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Annotated

from pydantic import StringConstraints, ValidationError

NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class CsvFormatError(ValueError):
    pass


def read_csv_rows(path: Path, columns: Sequence[str]) -> Iterator[tuple[int, dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        if tuple(header) != tuple(columns):
            raise CsvFormatError(f"{path.name}: header {header!r} != expected {list(columns)!r}")
        data_rows = (cells for cells in reader if cells)
        for row_number, cells in enumerate(data_rows, start=1):
            if len(cells) != len(columns):
                got = len(cells)
                raise CsvFormatError(
                    f"{path.name} data row {row_number}: expected {len(columns)} columns, got {got}"
                )
            yield row_number, dict(zip(columns, cells, strict=True))


def row_error(path: Path, row_number: int, invalid: ValidationError) -> CsvFormatError:
    fields = ", ".join(str(issue["loc"][0]) for issue in invalid.errors())
    return CsvFormatError(f"{path.name} data row {row_number}: invalid {fields}")
