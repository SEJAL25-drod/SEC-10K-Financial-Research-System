"""Deterministic JSON-compatible serialization for evaluation artifacts."""
from __future__ import annotations

import base64
import json
import math
from dataclasses import asdict, is_dataclass
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import UUID


class SerializationError(TypeError):
    """Raised when strict serialization would lose information."""


def to_serializable(value: Any, *, strict: bool = False) -> Any:
    return _convert(value, strict=strict, active=set())


def _convert(value: Any, *, strict: bool, active: set[int]) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Enum):
        return _convert(value.value, strict=strict, active=active)
    if isinstance(value, (Path, UUID)):
        return str(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, bytes):
        return {"__type__": "bytes", "base64": base64.b64encode(value).decode("ascii")}
    track = isinstance(value, (dict, list, tuple, set, frozenset)) or is_dataclass(value) or hasattr(value, "model_dump")
    object_id = id(value)
    if track:
        if object_id in active:
            raise SerializationError("Cyclic object graph cannot be serialized.")
        active.add(object_id)
    try:
        if hasattr(value, "model_dump"):
            try:
                dumped = value.model_dump(mode="json")
            except (TypeError, ValueError):
                dumped = value.model_dump(mode="python")
            return _convert(dumped, strict=strict, active=active)
        if is_dataclass(value) and not isinstance(value, type):
            return _convert(asdict(value), strict=strict, active=active)
        if isinstance(value, dict):
            output: dict[str, Any] = {}
            for key, item in value.items():
                if strict and not isinstance(key, str):
                    raise SerializationError("Strict serialization requires string dictionary keys.")
                serialized_key = str(key)
                if serialized_key in output:
                    raise SerializationError(f"Dictionary key collision after conversion: {serialized_key!r}")
                output[serialized_key] = _convert(item, strict=strict, active=active)
            return output
        if isinstance(value, (list, tuple)):
            return [_convert(item, strict=strict, active=active) for item in value]
        if isinstance(value, (set, frozenset)):
            items = [_convert(item, strict=strict, active=active) for item in value]
            return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False))
        if isinstance(value, BaseException):
            return {"type": type(value).__name__, "message": str(value)}
        if strict:
            raise SerializationError(f"Unsupported value type: {type(value).__name__}")
        return {"__type__": type(value).__name__, "__repr__": repr(value)}
    finally:
        if track:
            active.remove(object_id)
