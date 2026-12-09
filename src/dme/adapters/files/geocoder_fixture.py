import json
from pathlib import Path

from pydantic import TypeAdapter

from dme.errors import ProviderErrorKind, ProviderFailure, report_provider_failure
from dme.policy.geo import GeoPoint

PROVIDER = "geocoder_fixture"
LABEL_KEY = "_label"
_POINTS = TypeAdapter(dict[str, GeoPoint])


class GeocoderFixtureError(ValueError):
    pass


def load_geocodes(path: Path) -> dict[str, GeoPoint]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if LABEL_KEY not in raw:
        raise GeocoderFixtureError(f"{path.name}: missing {LABEL_KEY!r} mock label")
    raw.pop(LABEL_KEY)
    return _POINTS.validate_python(raw)


class GeocoderFixture:
    def __init__(self, path: Path) -> None:
        self._points = load_geocodes(path)

    async def locate(self, address: str) -> GeoPoint:
        point = self._points.get(address)
        if point is None:
            failure = ProviderFailure(PROVIDER, "locate", ProviderErrorKind.BAD_REQUEST)
            raise report_provider_failure(failure)
        return point
