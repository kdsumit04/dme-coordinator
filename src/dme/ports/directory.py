from typing import Protocol

from dme.domain.ids import SupplierId
from dme.domain.models import DomainModel


class SupplierListing(DomainModel):
    supplier_id: SupplierId
    name: str
    phone: str
    address: str


class DirectoryPort(Protocol):
    async def list_suppliers(self) -> tuple[SupplierListing, ...]: ...
