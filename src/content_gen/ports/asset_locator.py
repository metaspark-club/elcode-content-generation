"""Brand-scoped lookup for approved visual assets."""

from typing import Protocol


class AssetLocatorPort(Protocol):
    async def source_key(self, brand_id: str, asset_id: str) -> str | None: ...


class NoAssetLocator:
    """Used until the app supplies a photo storage lookup."""

    async def source_key(self, brand_id: str, asset_id: str) -> str | None:
        return None
