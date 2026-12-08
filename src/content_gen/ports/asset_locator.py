"""Brand-scoped lookup for approved visual assets."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol


class AssetLocatorPort(Protocol):
    async def source_key(self, brand_id: str, asset_id: str) -> str | None: ...


class NoAssetLocator:
    """Default for operations without a photo storage lookup."""

    async def source_key(self, brand_id: str, asset_id: str) -> str | None:
        return None


@dataclass(frozen=True)
class PhotoSourceLocator:
    """Resolve the source keys supplied for one brand and operation."""

    brand_id: str
    keys: Mapping[str, str]

    async def source_key(self, brand_id: str, asset_id: str) -> str | None:
        return self.keys.get(asset_id) if brand_id == self.brand_id else None
