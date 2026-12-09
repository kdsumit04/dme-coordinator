from typing import Protocol

from dme.policy.geo import GeoPoint


class GeocoderPort(Protocol):
    async def locate(self, address: str) -> GeoPoint: ...
