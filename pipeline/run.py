from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from llm.client import OpenAIClient
from pipeline.causal_graph import load_causal_graph
from pipeline.extract import extract_paragraph_and_json
from pipeline.notes import read_notes_jsonl
from pipeline.prompting import load_prompt_template, render_prompt


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Glaucoma clinical-notes enrichment with a causal DAG context."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to notes.jsonl (one JSON object per line with {id, note}).",
    )
    parser.add_argument(
        "--graph",
        required=True,
        help="Path to causal_graph.json (with nodes + directed edges).",
    )
    parser.add_argument(
        "--prompt",
        default="prompts/enrich.txt",
        help="Prompt template file. Supports {{CAUSAL_CONTEXT}} and {{NOTE}}.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output JSONL path (writes {id, paragraph, extracted_json}).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional OpenAI model override (otherwise OPENAI_MODEL or default).",
    )
    args = parser.parse_args(argv)

    graph = load_causal_graph(args.graph)
    causal_context = graph.compact_context()

    template = load_prompt_template(args.prompt)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    client = OpenAIClient(model=args.model)

    with out_path.open("w", encoding="utf-8") as out_f:
        for note in read_notes_jsonl(args.input):
            prompt = render_prompt(
                template=template, note=note.note, causal_context=causal_context
            )
            resp = client.complete(prompt)
            extraction = extract_paragraph_and_json(resp.text)

            record = {
                "id": note.id,
                "paragraph": extraction.paragraph,
                "extracted_json": extraction.extracted_json,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
