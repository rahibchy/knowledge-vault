# KnowledgeVault

[![Tests](https://github.com/rahibchy/knowledge-vault/actions/workflows/tests.yml/badge.svg)](https://github.com/rahibchy/knowledge-vault/actions/workflows/tests.yml)

A local-first personal knowledge base. You add your own documents and ask questions about them. Answers come from a local language model that sees only the most relevant passages from your files (retrieval-augmented generation, RAG), and every answer names the documents it used. Everything runs on your machine: no cloud API and no data leaves the computer.

| | |
|---|---|
| **Problem** | Traditional file storage keeps information but cannot answer questions or connect what is in different documents. |
| **What it does** | Indexes your documents locally and answers questions from them with a local model, citing the source files. |
| **Built by** | Rahib Mabsur Chowdhury: design and build. |

## What it does

A command-line menu with four options:

1. **Add document:** imports a `.txt` or `.pdf` file. The text is stored in SQLite and indexed in a local vector database. Importing the same file twice is detected and skipped.
2. **Ask AI:** a chat loop. Each question retrieves the three most relevant passages, a local Llama 3.2 model answers using only that context, and the answer lists its source documents.
3. **List documents:** shows every stored document with its path and the date it was added.
4. **Exit.**

Example session with the included sample:

```text
Choose an option: 1
Enter the path to your document: documents/sample_handbook.txt
Document imported successfully!

Choose an option: 2
Ask a question (type 'exit' to return): How many leave days can I carry over?
AI:
<the model's answer, drawn from the handbook's Leave section>

Sources: sample_handbook.txt
```

## How it works

```text
document (.txt / .pdf)
  -> text extraction (pypdf for PDFs)
  -> SQLite: filename, path, full text, timestamp (duplicate paths are skipped)
  -> split into 500-character chunks (50 overlap), each tagged with its source file
  -> embeddings with all-MiniLM-L6-v2 (sentence-transformers)
  -> ChromaDB vector store, saved to ./vector_db

question
  -> top 3 similar chunks from ChromaDB
  -> prompt: "answer using only the provided context"
  -> Llama 3.2 via Ollama (local)
  -> answer + source filenames
```

The embedding model and vector store are loaded once per session and refreshed after each import.

## Tech stack

Python, LangChain (orchestration and text splitting), ChromaDB (vector store), sentence-transformers `all-MiniLM-L6-v2` (embeddings), Ollama with Llama 3.2 (local LLM), SQLite (document records), pypdf, pytest.

## Run it locally

Requirements: Python 3.13 and [Ollama](https://ollama.com).

```bash
git clone https://github.com/rahibchy/knowledge-vault.git
cd knowledge-vault
pip install -r requirements.txt
ollama pull llama3.2
python app/main.py
```

Run it from the repository root. The first import downloads the embedding model. `knowledge_vault.db` and `vector_db/` are created in the root folder and are git-ignored.

To try it, add `documents/sample_handbook.txt` (a fictional company handbook) and ask, for example, "How many leave days can I carry over?" or "What is the learning budget?"

## Tests

```bash
pytest
```

The tests cover the SQLite layer (including duplicate detection) and chunking with source tags. They use temporary files and need no model downloads.

## Project structure

```text
app/
  main.py              menu loop
  cli.py               menu display
  document_service.py  import flow: duplicate check, load, save to SQLite, index in ChromaDB
  document_loader.py   .txt and .pdf text extraction
  database.py          SQLite schema and queries
  models.py            Document dataclass
  vector_store.py      embeddings, ChromaDB, chunking with source tags, retriever
  ai_assistant.py      retrieval, prompt to the local LLM, source list
  chat.py              question-and-answer loop
  document_display.py  list stored documents
  search.py            keyword search over SQLite (not yet in the menu)
documents/             sample document for trying the app
tests/                 pytest tests
```

## Limitations and next steps

- Supports `.txt` and `.pdf` only.
- Sources are cited per document, not per page or paragraph.
- The keyword search in `search.py` is not yet exposed in the menu.
- No automated evaluation of answer quality yet.

Built by Rahib Mabsur Chowdhury.
