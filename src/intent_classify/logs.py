"""Structured logging with the standard library: no extra dependencies, no vendor lock-in.

The library logs to the ``intent_classify`` logger and installs no handler of its own (only a
``NullHandler``), so nothing is printed unless your application configures logging. Every
classification emits one INFO record, ``"classified"``, whose structured fields are in
``record.ic`` (a dict). LLM failures emit a WARNING, ``"llm_error"``.

Message text is NOT logged by default because it may contain personal data. Opt in with
``ClassifierConfig(log_messages=True)``.

Quick start::

    import intent_classify as ic
    ic.enable_json_logging()          # one JSON object per line on stderr

Or attach ``JsonFormatter`` to any handler you already have (file, syslog, a log shipper...).
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import IO, Any

logger = logging.getLogger("intent_classify")
logger.addHandler(logging.NullHandler())

# Attributes every LogRecord has; anything else on a record came from `extra=`.
_STANDARD = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """One JSON object per line: timestamp, level, logger, event, plus the record's ``extra`` fields."""

    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key not in _STANDARD and not key.startswith("_"):
                out[key] = value
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, ensure_ascii=False, default=str)


def enable_json_logging(level: int | str = logging.INFO, stream: IO[str] | None = None) -> logging.Handler:
    """Send this library's records to ``stream`` (default stderr) as JSON lines. Returns the handler."""
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(level)
    return handler
