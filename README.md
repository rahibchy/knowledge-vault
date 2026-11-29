# KnowledgeVault

A local-first personal knowledge base. You add your own documents and ask questions about them. Answers come from a local language model that sees only the most relevant passages from your files (retrieval-augmented generation, RAG). Everything runs on your machine: no cloud API and no data leaves the computer.

## What it does

A command-line menu with four options:

1. **Add document:** imports a `.txt` or `.pdf` file. The text is stored in SQLite and indexed in a local vector database.
2. **Ask AI:** a chat loop. Each question retrieves the three most relevant passages and a local Llama 3.2 model answers using only that context.
3. **List documents:** shows every stored document with its path and the date it was added.
4. **Exit.**

## How it works

```text
document (.txt / .pdf)
  -> text extraction (pypdf for PDFs)
  -> SQLite: filename, path, full text, timestamp
  -> split into 500-character chunks (50 overlap)
  -> embeddings with all-MiniLM-L6-v2 (sentence-transformers)
  -> ChromaDB vector store, saved to ./vector_db

question
  -> top 3 similar chunks from ChromaDB
  -> prompt: "answer using only the provided context"
  -> Llama 3.2 via Ollama (local)
  -> answer
```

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

To try it, add `documents/test.txt` and ask, for example, "What is the special testing number?"

## Tests

```bash
pytest
```

## Project structure

```text
app/
  main.py              menu loop
  cli.py               menu display
  document_service.py  import flow: load, save to SQLite, index in ChromaDB
  document_loader.py   .txt and .pdf text extraction
  database.py          SQLite schema and queries
  models.py            Document dataclass
  vector_store.py      embeddings, ChromaDB, text splitting, retriever
  ai_assistant.py      retrieval and prompt to the local LLM
  chat.py              question-and-answer loop
  document_display.py  list stored documents
  search.py            keyword search over SQLite (not yet in the menu)
documents/test.txt     sample document for trying the app
tests/                 pytest tests
```

## Limitations and next steps

- Supports `.txt` and `.pdf` only.
- Answers do not yet cite which document a passage came from.
- Importing the same file twice indexes it twice.
- The keyword search in `search.py` is not yet exposed in the menu.

Built by Rahib Mabsur Chowdhury.
