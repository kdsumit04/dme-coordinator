import re
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

from dme.adapters.files.csv_rows import CsvFormatError, NonBlank, read_csv_rows, row_error
from dme.domain.ids import SupplierId
from dme.ports.directory import SupplierListing

DIRECTORY_COLUMNS = ("supplier_name", "phone", "address")
PHONE_PATTERN = r"^\(\d{3}\) \d{3}-\d{4}$"
NON_ALNUM_RUN = re.compile(r"[^a-z0-9]+")


class DirectoryRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supplier_name: NonBlank
    phone: Annotated[str, StringConstraints(pattern=PHONE_PATTERN)]
    address: NonBlank


def supplier_slug(name: str) -> SupplierId:
    return SupplierId(NON_ALNUM_RUN.sub("-", name.lower()).strip("-"))


def _listing(path: Path, row_number: int, cells: dict[str, str]) -> SupplierListing:
    try:
        row = DirectoryRow.model_validate(cells)
    except ValidationError as invalid:
        raise row_error(path, row_number, invalid) from invalid
    return SupplierListing(
        supplier_id=supplier_slug(row.supplier_name),
        name=row.supplier_name,
        phone=row.phone,
        address=row.address,
    )


def load_directory(path: Path) -> tuple[SupplierListing, ...]:
    listings: dict[SupplierId, SupplierListing] = {}
    for row_number, cells in read_csv_rows(path, DIRECTORY_COLUMNS):
        listing = _listing(path, row_number, cells)
        if listing.supplier_id in listings:
            raise CsvFormatError(
                f"{path.name} data row {row_number}: duplicate supplier id {listing.supplier_id!r}"
            )
        listings[listing.supplier_id] = listing
    return tuple(listings.values())


class CsvDirectory:
    def __init__(self, path: Path) -> None:
        self._listings = load_directory(path)

    async def list_suppliers(self) -> tuple[SupplierListing, ...]:
        return self._listings
