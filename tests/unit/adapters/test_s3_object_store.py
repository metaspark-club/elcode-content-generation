"""MI-080: S3 receipts address the exact stored objects and require startup configuration."""

import asyncio
from io import BytesIO
from typing import TYPE_CHECKING, cast

import pytest
from botocore.response import StreamingBody
from fastapi.testclient import TestClient

from content_gen.adapters.real.s3_object_store import S3ObjectStore
from content_gen.config import Settings
from content_gen.main import create_app

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client


def test_s3_uses_exact_object_key() -> None:
    """MI-080: pass the receipt key unchanged to both S3 calls."""
    bucket = "content-assets"
    key = "generated/brand/operation:final/space + literal%20.png"
    data = b"image"

    class StubClient:
        stored: bytes | None = None

        def put_object(self, **request: object) -> None:
            assert request == {
                "Bucket": bucket,
                "Key": key,
                "Body": data,
                "ContentType": "image/png",
            }
            self.stored = data

        def get_object(self, **request: object) -> dict[str, StreamingBody]:
            assert request == {"Bucket": bucket, "Key": key}
            assert self.stored is not None
            return {"Body": StreamingBody(BytesIO(self.stored), len(self.stored))}

    async def run() -> None:
        # The stub covers the two SDK operations the adapter calls.
        store = S3ObjectStore(cast("S3Client", StubClient()), bucket)
        await store.put(key, data, "image/png")
        assert await store.get(key) == data

    asyncio.run(run())


def test_startup_rejects_missing_s3_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """MI-080: selecting S3 without its required settings fails at app startup."""
    monkeypatch.setenv("CONTENT_GEN_OBJECTS_BACKEND", "s3")
    monkeypatch.setenv("CONTENT_GEN_OBJECTS_BUCKET", "")
    monkeypatch.setenv("CONTENT_GEN_OBJECTS_REGION", "")
    with (
        pytest.raises(RuntimeError, match="CONTENT_GEN_OBJECTS_BUCKET"),
        TestClient(create_app(Settings(auth_disabled=True, environment="local"))),
    ):
        pytest.fail("Startup accepted missing S3 configuration")
