from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator


@dataclass(frozen=True)
class Note:
    id: str
    note: str


def read_notes_jsonl(path: str | Path) -> Iterator[Note]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_no} of {p}: {e}") from e
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_no} must be a JSON object: got {type(obj)}")
            if "id" not in obj or "note" not in obj:
                raise ValueError(f"Line {line_no} must contain keys 'id' and 'note'.")
            note_id = obj["id"]
            note_txt = obj["note"]
            if not isinstance(note_id, str) or not note_id.strip():
                raise ValueError(f"Line {line_no}: 'id' must be a non-empty string")
            if not isinstance(note_txt, str):
                raise ValueError(f"Line {line_no}: 'note' must be a string")
            yield Note(id=note_id, note=note_txt)
