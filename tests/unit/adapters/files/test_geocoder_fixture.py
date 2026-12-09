import json
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from dme.adapters.files.directory_csv import CsvDirectory
from dme.adapters.files.geocoder_fixture import GeocoderFixture, GeocoderFixtureError
from dme.errors import ProviderError, ProviderErrorKind
from dme.policy.geo import GeoPoint, haversine_miles

WAVE_ONE = [
    "Northside CarePlus Equipment",
    "Prairie State Medical Supply",
    "Belmont Medical Equipment",
]
WAVE_TWO = [
    "Halsted Home Health Supply",
    "Lincoln Park DME Services",
    "Lakeshore Home Medical Equipment",
]


async def _distances_from_eleanor(repo_root: Path) -> list[tuple[str, float]]:
    geocoder = GeocoderFixture(repo_root / "data/geocodes.json")
    intake = json.loads((repo_root / "data/intake/eleanor.json").read_text(encoding="utf-8"))
    home = await geocoder.locate(intake["patient"]["address"])
    listings = await CsvDirectory(repo_root / "data/supplier_directory.csv").list_suppliers()
    ranked = [
        (listing.name, haversine_miles(home, await geocoder.locate(listing.address)))
        for listing in listings
    ]
    return sorted(ranked, key=lambda pair: pair[1])


async def test_t4_3_nearest_six_follow_the_waves(repo_root: Path) -> None:
    ranked = await _distances_from_eleanor(repo_root)
    for name, miles in ranked[:6]:
        print(f"{miles:6.2f} mi  {name}")
    assert [name for name, _ in ranked[:3]] == WAVE_ONE
    assert [name for name, _ in ranked[3:6]] == WAVE_TWO
    assert ranked[0][1] < 1.0


async def test_geocodes_cover_every_directory_address_and_eleanor(repo_root: Path) -> None:
    ranked = await _distances_from_eleanor(repo_root)
    assert len(ranked) == 12


async def test_locate_returns_the_fixture_point(repo_root: Path) -> None:
    geocoder = GeocoderFixture(repo_root / "data/geocodes.json")
    point = await geocoder.locate("5215 N Clark St, Chicago, IL 60640")
    assert point == GeoPoint(lat=41.9764, lon=-87.67)


async def test_t4_7_unknown_address_raises_bad_request_and_logs_once(repo_root: Path) -> None:
    geocoder = GeocoderFixture(repo_root / "data/geocodes.json")
    with capture_logs() as logs, pytest.raises(ProviderError) as raised:
        await geocoder.locate("1 Nowhere Ln")
    assert raised.value.kind is ProviderErrorKind.BAD_REQUEST
    assert [(log["event"], log["provider"], log["operation"], log["kind"]) for log in logs] == [
        ("external_provider_failure", "geocoder_fixture", "locate", "BAD_REQUEST")
    ]


def test_fixture_without_mock_label_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "geocodes.json"
    path.write_text(json.dumps({"a": {"lat": 1.0, "lon": 2.0}}), encoding="utf-8")
    with pytest.raises(GeocoderFixtureError, match="missing '_label'"):
        GeocoderFixture(path)
