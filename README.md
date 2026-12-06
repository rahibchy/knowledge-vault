# KnowledgeVault

[![Tests](https://github.com/rahibchy/knowledge-vault/actions/workflows/tests.yml/badge.svg)](https://github.com/rahibchy/knowledge-vault/actions/workflows/tests.yml)

Ask questions about your own documents and get answers that cite the exact passage, page or slide they came from. It runs on your own machine with a local model, or with any hosted model you choose.

| | |
|---|---|
| **Problem** | Company knowledge is spread across PDFs, slide decks, Word files, spreadsheets and web pages. Finding one answer means opening ten files, and chat tools that answer from memory can't show where an answer came from. |
| **What it does** | Indexes documents in seven formats and answers questions from them, with a numbered citation for every fact. It says "I couldn't find that" instead of guessing when your documents don't contain the answer. |
| **Built by** | Rahib Mabsur Chowdhury: design and build. |

## Features

- **Seven file formats:** PDF, Word (.docx), PowerPoint (.pptx), HTML, Markdown, CSV and plain text.
- **Answers you can check:** every fact is tagged `[1]`, `[2]`, and each number opens the exact passage with its location: `service-level-agreement.pdf, page 2`, `q3-business-review.pptx, slide 2`, `sales-playbook.docx, Discount approval`, `integrations-catalog.csv, row 8`.
- **No made-up answers:** when no passage is relevant, it says so without calling the model. Only passages the answer actually cites are listed as sources.
- **Any model:** Ollama or LM Studio on your machine, or Claude, OpenAI, Gemini, Groq, OpenRouter, or any OpenAI-compatible endpoint. Switch under Model settings, which lists each provider's live models, or with `--provider` / `--model` on the command line.
- **Works without a model:** with no model connected you can still add documents and search them; you get the best-matching passages instead of a written answer.
- **Local-first:** documents, vectors and settings stay in `./data` on your machine. Chroma and Streamlit telemetry are turned off.
- **Web app and command line** over the same core.

## Quick start

Requirements: Python 3.11 to 3.13. On Windows, the [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) (already installed on most PCs).

Windows (PowerShell or Command Prompt):

```powershell
git clone https://github.com/rahibchy/knowledge-vault.git
cd knowledge-vault
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

macOS / Linux:

```bash
git clone https://github.com/rahibchy/knowledge-vault.git
cd knowledge-vault
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

The app opens in your browser. Click **Try the sample documents**, then pick one of the example questions. The first run downloads the embedding model (about 80 MB).

**Pick a language model** under **Model settings** in the sidebar. Until one is connected, the app runs in search-only mode and shows the best-matching passages:

| Option | Setup |
|---|---|
| Ollama (default, fully local) | Install [Ollama](https://ollama.com), then `ollama pull gemma3:4b` (about 3 GB; runs on a laptop CPU). Any model you pull shows up in the list. |
| LM Studio (local) | Start its local server; loaded models show up in the list. |
| Claude, OpenAI, Gemini, Groq, OpenRouter | Paste an API key in Model settings (kept for that browser session only), or put it in `.env`. |
| Anything else OpenAI-compatible | Choose *Other OpenAI-compatible API* and enter its base URL. |

To set a default, copy `.env.example` to `.env` and edit it.

### Command line

Run these with the virtual environment's Python (`.venv\Scripts\python` on Windows, `.venv/bin/python` elsewhere), or activate the environment first.

```bash
python -m knowledge_vault samples                       # add the sample documents
python -m knowledge_vault add report.pdf notes.docx     # add your own
python -m knowledge_vault ask "Who can approve a 25% discount?"
python -m knowledge_vault --provider anthropic --model claude-opus-5-5 ask "What is the SLA for P1 incidents?"
python -m knowledge_vault --provider ollama models      # list the models a provider offers
python -m knowledge_vault chat                          # ask until you type exit
python -m knowledge_vault list | remove <id> | status
```

Example output (illustrative: the wording depends on the model):

```text
> Who can approve a 25% discount?

The VP of Sales can approve discounts between 20% and 30%, for deals of at least
50 agents with a written business case [1].

Sources:
  [1] sales-playbook.docx, Discount approval
```

## Sample documents

`samples/` holds eight documents from **Lumen Desk, a fictional helpdesk software company**, in seven formats: pricing, a refund policy, an SLA (PDF), a sales playbook with a discount approval table (Word), a security page (HTML), an integrations catalog (CSV), an onboarding guide and a quarterly business review (PowerPoint). Several documents deliberately contain similar facts, such as three different "30 days", so retrieval has to find the right one.

The binary samples are generated by `scripts/build_samples.py`.

## How it works

```text
file (pdf, docx, pptx, html, md, csv, txt)
  -> loader: text plus where it came from (page, slide, heading, row); scripts, navigation and footers dropped from HTML
  -> SHA-256 of the file: the same content under another name or path is a duplicate
  -> split into ~700-character passages (100 overlap), each prefixed with "file > heading" before embedding
  -> embeddings: all-MiniLM-L6-v2 on ONNX Runtime (no PyTorch)
  -> Chroma (cosine), then a SQLite catalog row; if either step fails, nothing is half-saved and the import can be retried

question
  -> top 5 passages by cosine similarity; passages below 0.30 are dropped
  -> nothing left: "I couldn't find that in your documents" (the model is not called)
  -> prompt with numbered passages: use only these, cite [n] after each fact, or say you couldn't find it
  -> the chosen model streams the answer
  -> only passages the answer cites are shown as sources
```

**Retrieval check.** On ten test questions over the sample documents, the right document was the top result for 8 and in the top five (what the model sees) for all 10. Off-topic questions ("Who won the 2022 World Cup?") scored at most 0.154 similarity, against at least 0.501 for the best passage on real ones, which is why the cutoff sits at 0.30. This is a small hand-made check, not a benchmark. The two misses were exact-term questions ("P1", "Salesforce"), which keyword search would catch (see next steps). Reproduce it with `python scripts/retrieval_check.py`; no language model is needed.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

45 tests cover every file format, duplicate detection, failed-import recovery, deletes, citation parsing, refusals, the provider settings, API key handling, setup errors, the Claude adapter, and the command line. They use a fake embedding model and a fake language model, so they run offline in seconds. CI runs them on Linux (Python 3.11, 3.12, 3.13) and Windows.

## Project structure

```text
app.py                   Streamlit web app
knowledge_vault/
  vault.py               add, list, remove, ask: the core used by the app and the CLI
  loaders.py             one loader per file format, keeping page/slide/heading/row
  store.py               chunking, ONNX embeddings, Chroma vector store
  catalog.py             SQLite record of documents
  rag.py                 relevance cutoff, prompt, citation parsing
  llm.py                 provider presets, model listing, streaming (Anthropic SDK for Claude, OpenAI-compatible API for the rest)
  config.py              settings from environment variables or .env
  __main__.py            command line
samples/                 fictional company documents in seven formats
scripts/build_samples.py builds the PDF, Word and PowerPoint samples
scripts/retrieval_check.py measures whether search finds the right sample document
tests/                   pytest suite
```

## Limitations and next steps

- Retrieval is vector-only. Next: add keyword search (BM25) with rank fusion and a reranker, and measure the gain on a larger fixed question set.
- Scanned PDFs (images without a text layer) are not read; there is no OCR.
- One shared vault per installation; no user accounts.
- Small local models sometimes skip the `[n]` markers. The app then lists the passages it gave the model as context rather than claiming them as sources.

Built by Rahib Mabsur Chowdhury.
