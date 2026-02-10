# Glaucoma Clinical-Notes Enrichment Pipeline (Causal DAG)

Minimal Python pipeline that injects a predefined glaucoma causal DAG context into an LLM prompt (inspired by the “DAG constraint” idea used in DAG-GNN / CausalGAN, adapted here as strict DAG validation + topological ordering + parent/child context strings).

## Setup

```bash
python3 -m venv .venv
#mac
source .venv/bin/activate
#windows
.venv\Scripts\activate 
pip install -r requirements.txt
#mac
export OPENAI_API_KEY="..." 
# optional
export OPENAI_MODEL="gpt-4o-mini"
#windows
set OPEN_API_KEY="..."
```

## Input formats

### Notes (`data/notes.jsonl`)
One JSON object per line:

```json
{"id": "...", "note": "..."}
```

### Causal graph (`graph/causal_graph.json`)

```json
{
  "nodes": ["nodeA", "nodeB"],
  "edges": [["nodeA", "nodeB"]]
}
```

Edges may also be objects: `{"source": "nodeA", "target": "nodeB"}`.

The pipeline **fails fast** with a clear error if the graph is **not a DAG**.

## Prompt

The pipeline reads `prompts/enrich.txt` and supports placeholders:
- `{{CAUSAL_CONTEXT}}`
- `{{NOTE}}`

If placeholders are missing, the pipeline appends the causal context + note to the end of the prompt.

## Run

Required entrypoint:

```bash
python -m pipeline.run \
  --input data/notes.jsonl \
  --graph graph/causal_graph.json \
  --out outputs/enriched.jsonl
```

If your system doesn’t have `python`, use `python3`:

```bash
python3 -m pipeline.run --input data/notes.jsonl --graph graph/causal_graph.json --out outputs/enriched.jsonl
```

Output JSONL lines are:

```json
{"id":"...","paragraph":"...","extracted_json":{...}}
```
