"""Structured logging for the content generation service."""

import json
import logging
from datetime import UTC, datetime
from math import isfinite
from typing import override
from uuid import UUID

# LogRecord's standard attributes, including those added by Formatter.format().
_STANDARD_FIELDS = frozenset(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


def _json_key(key: object) -> str:
    value = _json_value(key)
    if isinstance(value, str):
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return json.dumps(value)
    raise TypeError("Unsupported log object key")


def _json_value(value: object) -> object:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float) and isfinite(value):
        return value
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {_json_key(key): _json_value(item) for key, item in value.items()}
    raise TypeError("Unsupported log value")


class JsonFormatter(logging.Formatter):
    @override
    def format(self, record: logging.LogRecord) -> str:
        fields: dict[str, object] = {}
        dropped: list[str] = []
        for key, value in vars(record).items():
            if key not in _STANDARD_FIELDS:
                try:
                    fields[key] = _json_value(value)
                except (TypeError, RecursionError):
                    dropped.append(key)
        msg = ""
        if isinstance(record.msg, str):
            msg = record.msg
            if record.args:
                try:
                    args = (
                        tuple(_json_value(arg) for arg in record.args)
                        if isinstance(record.args, tuple)
                        else _json_value(record.args)
                    )
                    msg = msg % args
                except (TypeError, ValueError, KeyError, RecursionError):
                    dropped.append("args")
        else:
            dropped.append("msg")
        if dropped:
            fields["_dropped"] = dropped
        # Do not serialize tracebacks or exception text from pipeline/provider failures.
        if record.exc_info and record.exc_info[0] is not None:
            fields["exception_type"] = record.exc_info[0].__name__
        return json.dumps(
            {
                **fields,
                "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
                "level": record.levelname,
                "logger": record.name,
                "msg": msg,
            },
            ensure_ascii=False,
            allow_nan=False,
        )


def configure_logging() -> None:
    logger = logging.getLogger("content_gen")
    if not any(isinstance(handler.formatter, JsonFormatter) for handler in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
