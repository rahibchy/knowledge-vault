# How it works

[Back to the README](../README.md)

## Reading a folder

1. **Scan.** Program folders, hidden folders, `.git`, `node_modules`, links and files that may hold passwords or keys (`.env`, `*.pem`, `id_rsa` and similar) are skipped. Files whose names look personal (passport, bank statement, medical, payslip) are listed and left out unless you tick them. Files over 50 MB are skipped.
2. **Check for changes.** A file with the same size and modification time is not read again. Deleted files leave the index.
3. **Load.** One loader per format keeps the text and where it came from: page, slide, heading or row.
4. **Deduplicate.** The same content twice in a project is stored once (SHA-256).
5. **Split.** Text becomes passages of up to 700 characters. Each is embedded with its file name and heading, so "It costs $49" still matches "Growth plan price".
6. **Embed.** all-MiniLM-L6-v2 runs on ONNX Runtime, so PyTorch isn't needed. Vectors are cached by text, so nothing is embedded twice.
7. **Store.** Each project gets its own Chroma collection. SQLite holds the document list, keyword index (FTS5), dates and chats.

Dates are found with patterns while files are indexed, without a language model.

## Answering a question

1. Meaning search (vectors) and keyword search (BM25) run in the current project only, and are combined by rank.
2. A passage needs a similar meaning, or an exact match on a name, code or number in the question. If nothing passes, the answer is "I couldn't find that in your documents" and the model is not called.
3. A follow-up such as "what about on Growth?" is searched together with the question before it. This is done in code, so it needs no extra model call.
4. A number in the question ("uptime fell to 98%") is placed in the table row it falls in, by code. That row is quoted first, and the table's other rows are left out of what the model reads.
5. The best-matching line is shown at once, quoted from the document, when it matches well.
6. The top three passages, trimmed to the lines that matter, go to the model with numbered citations.
7. The answer's citations are checked against the figures in the passages. One that points to a passage without the figures moves to the document that has them, and one that points to nothing is dropped. Figures found in no source are flagged (single digits are too common to check).

## Summaries and question papers

- "Summarize my tax letter" reads that one document in order. A long one is sampled evenly from start to end.
- "Answer all the questions", "Answer questions 3 to 5" or "Solve question 12" splits the paper into numbered questions in code. Each goes to the model alone, with its section's directions. It runs in the background with progress and a Stop button. Picture questions are listed as unanswered.

## Web lookup

Off for every project unless you turn it on. You see and can edit the search before it is sent, and only the query leaves your computer. Results are ranked like your own documents and marked as web sources. You can save a page into the project to read offline. Wikipedia is the default; Brave Search or your own SearXNG server can be set instead.

## Code map

```text
app.py                       Streamlit web app
knowledge_vault/
  vault.py                   projects: folders, sync, search, answers, chats, web lookup
  crawler.py                 folder scan: what to read, skip or ask about
  loaders.py                 one loader per file format
  store.py                   passages, embeddings with a cache, one Chroma collection per project
  storage.py                 SQLite: projects, files, documents, keyword index, dates, chats
  rag.py                     ranking, table rows, follow-ups, summaries, question papers, citation checks
  facts.py                   date extraction
  web.py                     optional web search and page fetching
  hardware.py                model recommendation, download and warm-up
  llm.py                     model providers and streaming
  config.py                  settings from the environment or .env
  __main__.py                command line
scripts/evaluate.py          grades answers from a real model
scripts/retrieval_check.py   measures search without a model
```
