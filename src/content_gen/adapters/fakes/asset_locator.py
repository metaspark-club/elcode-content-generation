"""Offline lookup keyed by brand and asset."""

from collections.abc import Mapping


class FakeAssetLocator:
    def __init__(self, mapping: Mapping[tuple[str, str], str]) -> None:
        self._keys = dict(mapping)

    async def source_key(self, brand_id: str, asset_id: str) -> str | None:
        return self._keys.get((brand_id, asset_id))
