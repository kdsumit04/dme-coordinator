from collections.abc import Sequence
from math import asin, cos, radians, sin, sqrt

from pydantic import Field, NonNegativeFloat

from dme.domain.ids import SupplierId
from dme.domain.models import DomainModel
from dme.ports.directory import SupplierListing

EARTH_RADIUS_MILES = 3958.8
MAX_LATITUDE = 90.0
MAX_LONGITUDE = 180.0


class GeoPoint(DomainModel):
    lat: float = Field(ge=-MAX_LATITUDE, le=MAX_LATITUDE)
    lon: float = Field(ge=-MAX_LONGITUDE, le=MAX_LONGITUDE)


def haversine_miles(a: GeoPoint, b: GeoPoint) -> float:
    d_lat = radians(b.lat - a.lat)
    d_lon = radians(b.lon - a.lon)
    half_chord = (
        sin(d_lat / 2) ** 2 + cos(radians(a.lat)) * cos(radians(b.lat)) * sin(d_lon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_MILES * asin(sqrt(half_chord))


class SupplierCandidate(DomainModel):
    supplier_id: SupplierId
    name: str
    phone: str
    distance_miles: NonNegativeFloat


def rank_in_radius(
    located: Sequence[tuple[SupplierListing, GeoPoint]], home: GeoPoint, max_radius_miles: float
) -> tuple[SupplierCandidate, ...]:
    candidates = (
        SupplierCandidate(
            supplier_id=listing.supplier_id,
            name=listing.name,
            phone=listing.phone,
            distance_miles=haversine_miles(home, point),
        )
        for listing, point in located
    )
    in_radius = (c for c in candidates if c.distance_miles <= max_radius_miles)
    return tuple(sorted(in_radius, key=lambda c: (c.distance_miles, c.supplier_id)))
