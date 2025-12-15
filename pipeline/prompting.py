from __future__ import annotations

from pathlib import Path


def load_prompt_template(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def render_prompt(*, template: str, note: str, causal_context: str) -> str:
    out = template

    has_ctx = "{{CAUSAL_CONTEXT}}" in out
    has_note = "{{NOTE}}" in out

    if has_ctx:
        out = out.replace("{{CAUSAL_CONTEXT}}", causal_context)
    if has_note:
        out = out.replace("{{NOTE}}", note)

    if not has_ctx and not has_note:
        out = (
            out.rstrip()
            + "\n\n## Causal graph context\n"
            + causal_context
            + "\n\n## Clinical note\n"
            + note
            + "\n"
        )
    elif has_ctx and not has_note:
        out = out.rstrip() + "\n\n" + note + "\n"
    elif has_note and not has_ctx:
        out = out.rstrip() + "\n\nCausal graph context:\n" + causal_context + "\n"

    return out
