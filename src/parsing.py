"""Helpers for parsing structured LLM responses."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def strip_code_fences(text: str) -> str:
    """Return the first fenced block when present, otherwise the stripped text."""
    stripped = text.strip()
    match = _FENCED_BLOCK_RE.search(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _fix_trailing_commas(text: str) -> str:
    """Remove trailing commas before ] or } — common LLM JSON error."""
    return _TRAILING_COMMA_RE.sub(r"\1", text)


def parse_json_value(response: str) -> Any:
    """Parse a JSON value from raw model text, fenced output, or surrounding prose."""
    cleaned = strip_code_fences(response)
    fixed = _fix_trailing_commas(cleaned)

    candidates: list[str] = []
    for source in (cleaned, fixed):
        if source not in candidates:
            candidates.append(source)
        for pattern in (_JSON_ARRAY_RE, _JSON_OBJECT_RE):
            match = pattern.search(source)
            if match:
                candidate = match.group(0)
                if candidate not in candidates:
                    candidates.append(candidate)
                fixed_candidate = _fix_trailing_commas(candidate)
                if fixed_candidate not in candidates:
                    candidates.append(fixed_candidate)

    last_error: json.JSONDecodeError | None = None
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc

    if last_error is not None:
        raise last_error
    raise json.JSONDecodeError("No JSON content found", cleaned, 0)


def parse_json_array(response: str, wrapper_keys: tuple[str, ...] = ()) -> list[Any]:
    """Parse a JSON array, optionally from a dict wrapper."""
    parsed = parse_json_value(response)
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        for key in wrapper_keys:
            value = parsed.get(key)
            if isinstance(value, list):
                return value
    return []


def parse_json_object(response: str) -> dict[str, Any]:
    """Parse a JSON object from a model response."""
    parsed = parse_json_value(response)
    if not isinstance(parsed, dict):
        raise json.JSONDecodeError("Expected JSON object", str(parsed), 0)
    return parsed


def extract_json_objects(text: str) -> list[dict[str, Any]]:
    """
    Extract every valid top-level JSON object from arbitrary text.

    Uses balanced-brace scanning (O(n)) so it handles deeply nested values
    and string literals that contain braces correctly.
    """
    objects: list[dict[str, Any]] = []
    depth = 0
    start = -1
    in_string = False
    escape_next = False

    for i, ch in enumerate(text):
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start != -1:
                candidate = text[start : i + 1]
                for attempt in (candidate, _fix_trailing_commas(candidate)):
                    try:
                        obj = json.loads(attempt)
                        if isinstance(obj, dict):
                            objects.append(obj)
                        break
                    except json.JSONDecodeError:
                        pass
                start = -1

    return objects
