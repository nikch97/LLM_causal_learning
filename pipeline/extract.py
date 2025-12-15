from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional, Tuple


@dataclass(frozen=True)
class Extraction:
    paragraph: str
    extracted_json: Optional[Any]


def extract_paragraph_and_json(text: str) -> Extraction:
    t = (text or "").strip()
    if not t:
        return Extraction(paragraph="", extracted_json=None)

    obj_span = _find_first_json_object_span(t)
    if obj_span is None:
        return Extraction(paragraph=t, extracted_json=None)

    start, end = obj_span
    json_str = t[start:end]
    try:
        obj = json.loads(json_str)
    except Exception:
        return Extraction(paragraph=t, extracted_json=None)

    paragraph = t[:start].strip()
    if not paragraph:
        paragraph = t.strip()
    return Extraction(paragraph=paragraph, extracted_json=obj)


def _find_first_json_object_span(text: str) -> Optional[Tuple[int, int]]:
    """Return (start, end) indices of the first balanced {...} JSON object.

    This is a small, robust scanner that tries to ignore braces inside strings.
    """
    in_str = False
    esc = False
    depth = 0
    start: Optional[int] = None

    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
            continue

        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth == 0:
                continue
            depth -= 1
            if depth == 0 and start is not None:
                return (start, i + 1)

    return None
