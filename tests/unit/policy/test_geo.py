from math import pi

import pytest
from pydantic import ValidationError

from dme.policy.geo import EARTH_RADIUS_MILES, GeoPoint, haversine_miles

ORIGIN = GeoPoint(lat=0.0, lon=0.0)
MILES_PER_DEGREE_AT_EQUATOR = 69.09
QUARTER_MERIDIAN_MILES = 6218.47


def test_haversine_one_degree_of_longitude_on_the_equator() -> None:
    distance = haversine_miles(ORIGIN, GeoPoint(lat=0.0, lon=1.0))
    assert distance == pytest.approx(EARTH_RADIUS_MILES * pi / 180)
    assert distance == pytest.approx(MILES_PER_DEGREE_AT_EQUATOR, abs=0.01)


def test_haversine_pole_to_equator_is_a_quarter_meridian() -> None:
    distance = haversine_miles(ORIGIN, GeoPoint(lat=90.0, lon=0.0))
    assert distance == pytest.approx(QUARTER_MERIDIAN_MILES, abs=0.01)


def test_haversine_is_symmetric_and_zero_for_identical_points() -> None:
    a = GeoPoint(lat=41.9693, lon=-87.6785)
    b = GeoPoint(lat=41.9764, lon=-87.6700)
    assert haversine_miles(a, a) == 0.0
    assert haversine_miles(a, b) == haversine_miles(b, a)


def test_haversine_chicago_to_new_york_needs_the_latitude_term() -> None:
    chicago = GeoPoint(lat=41.8781, lon=-87.6298)
    new_york = GeoPoint(lat=40.7128, lon=-74.0060)
    assert haversine_miles(chicago, new_york) == pytest.approx(711.04, abs=0.01)


@pytest.mark.parametrize(("lat", "lon"), [(90.1, 0.0), (-90.1, 0.0), (0.0, 180.1), (0.0, -180.1)])
def test_geo_point_rejects_out_of_range_coordinates(lat: float, lon: float) -> None:
    with pytest.raises(ValidationError):
        GeoPoint(lat=lat, lon=lon)
