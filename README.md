# Hands-OnGenAI

Hands-on generative AI engineering. Each unit is one folder with one notebook that runs top to bottom and ends with asserts proving the unit's claim. `./check_all.sh` runs them all.

Everything runs **offline by default** with a scripted stand-in model (`common/llm.py`), so the asserts test real plumbing (templates, parsing, retries) deterministically, with no API key. Set `GENAI_LIVE=1` to run the same notebook against LM Studio at `localhost:1234` (override with `GENAI_BASE_URL` / `GENAI_MODEL`). Asserts about model *quality* are only reported when live, never enforced.

## Units

| Unit | You'll learn | Key result |
|---|---|---|
| `01_prompting` | Chat messages, system prompts, templates, zero-shot vs few-shot | Few-shot labels a 6-item set that zero-shot misses (scripted offline, reported live) |
| `02_structured_output` | JSON, Pydantic schemas, parse-and-retry | A malformed reply is caught and repaired by one retry |
| `03_docling` | Docling: document to structured object, tables, heading-based chunking | HTML policy converts to 3 chunks and 1 table (PDF cell optional: `DOCLING_PDF=1`) |
| `04_langchain` | Prompt, chat model, parser, joined with `\|` | A chain runs offline on LangChain's fake model; `GENAI_LIVE=1` uses LM Studio |

Planned next: RAG, agents and tool use, MCP servers, guardrails, evaluation, DSPy, LangChain. The existing `03-Agents/`, `04-Guardrails/`, `Docling/` notebooks, `nl2sql.*` and `uq.py` will move into those units.

## Setup

```bash
uv sync                 # Python 3.12
./check_all.sh          # PASS/FAIL per unit; ./check_all.sh 02 runs one
```
