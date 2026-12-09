from dme.domain.ids import SupplierId
from dme.policy.geo import GeoPoint, SupplierCandidate, haversine_miles, rank_in_radius
from dme.ports.directory import SupplierListing

HOME = GeoPoint(lat=41.9693, lon=-87.6785)


def _listing(slug: str) -> SupplierListing:
    return SupplierListing(
        supplier_id=SupplierId(slug), name=slug.title(), phone="(312) 555-0100", address="x"
    )


def _point(miles_north: float) -> GeoPoint:
    return GeoPoint(lat=HOME.lat + miles_north / 69.09, lon=HOME.lon)


def test_candidates_are_ordered_by_distance_with_the_computed_miles() -> None:
    located = [
        (_listing("far"), _point(9.0)),
        (_listing("near"), _point(1.0)),
        (_listing("mid"), _point(4.0)),
    ]

    ranked = rank_in_radius(located, HOME, 15.0)

    assert [c.supplier_id for c in ranked] == ["near", "mid", "far"]
    assert ranked[0] == SupplierCandidate(
        supplier_id=SupplierId("near"),
        name="Near",
        phone="(312) 555-0100",
        distance_miles=haversine_miles(HOME, _point(1.0)),
    )


def test_suppliers_outside_the_radius_are_dropped_and_the_boundary_is_inclusive() -> None:
    inside, outside = _point(5.0), _point(5.5)
    located = [(_listing("in"), inside), (_listing("out"), outside)]
    boundary = haversine_miles(HOME, inside)

    assert [c.supplier_id for c in rank_in_radius(located, HOME, boundary)] == ["in"]


def test_equal_distances_are_ordered_by_supplier_id() -> None:
    located = [(_listing("beta"), _point(2.0)), (_listing("alpha"), _point(2.0))]

    assert [c.supplier_id for c in rank_in_radius(located, HOME, 15.0)] == ["alpha", "beta"]


def test_nothing_in_range_gives_no_candidates() -> None:
    assert rank_in_radius([(_listing("far"), _point(40.0))], HOME, 15.0) == ()
