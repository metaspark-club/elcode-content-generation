"""S3 storage for image objects, addressed by their unmodified receipt keys."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from content_gen.ports.object_store import ObjectStorePort, ObjectWriterPort

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client


class S3ObjectStore:
    def __init__(self, client: S3Client, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    @classmethod
    def from_env(
        cls, bucket: str, region: str, endpoint: str | None, env: Mapping[str, str]
    ) -> S3ObjectStore:
        access_key = env.get("AWS_ACCESS_KEY_ID", "")
        secret_key = env.get("AWS_SECRET_ACCESS_KEY", "")
        for name, value in (
            ("CONTENT_GEN_OBJECTS_BUCKET", bucket),
            ("CONTENT_GEN_OBJECTS_REGION", region),
            ("AWS_ACCESS_KEY_ID", access_key),
            ("AWS_SECRET_ACCESS_KEY", secret_key),
        ):
            if not value.strip():
                raise RuntimeError(f"Set {name} when CONTENT_GEN_OBJECTS_BACKEND=s3")
        endpoint = endpoint or None
        if endpoint is not None:
            try:
                url = urlsplit(endpoint)
                _ = url.port
                if (
                    url.scheme not in {"http", "https"}
                    or url.hostname is None
                    or url.username is not None
                    or url.query
                    or url.fragment
                ):
                    raise ValueError
            except ValueError:
                raise RuntimeError("Invalid CONTENT_GEN_OBJECTS_ENDPOINT") from None
        try:
            client = boto3.Session().client(
                "s3",
                region_name=region,
                endpoint_url=endpoint,
                config=Config(s3={"addressing_style": "path"}) if endpoint else None,
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                aws_session_token=env.get("AWS_SESSION_TOKEN") or None,
            )
        except (BotoCoreError, ValueError):
            raise RuntimeError("Invalid S3 object store configuration") from None
        return cls(client, bucket)

    def _read(self, key: str) -> bytes:
        try:
            body = self._client.get_object(Bucket=self._bucket, Key=key)["Body"]
            try:
                return body.read()
            finally:
                body.close()
        except ClientError as exc:
            if exc.response["Error"]["Code"] in {"NoSuchKey", "NotFound", "404"}:
                raise KeyError(key) from None
            raise OSError("S3 object could not be read") from None
        except BotoCoreError:
            raise OSError("S3 object could not be read") from None

    async def get(self, key: str) -> bytes:
        return await asyncio.to_thread(self._read, key)

    async def put(self, key: str, data: bytes, content_type: str) -> None:
        try:
            await asyncio.to_thread(
                self._client.put_object,
                Bucket=self._bucket,
                Key=key,
                Body=data,
                ContentType=content_type,
            )
        except (BotoCoreError, ClientError):
            raise OSError("S3 object could not be written") from None

    async def aclose(self) -> None:
        await asyncio.to_thread(self._client.close)


_reader: type[ObjectStorePort] = S3ObjectStore
_writer: type[ObjectWriterPort] = S3ObjectStore
