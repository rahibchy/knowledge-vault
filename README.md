# KnowledgeVault

[![Tests](https://github.com/rahibchy/knowledge-vault/actions/workflows/tests.yml/badge.svg)](https://github.com/rahibchy/knowledge-vault/actions/workflows/tests.yml)

A private AI for your own documents: point it at a folder, ask questions, and get answers that show which file and page they came from.

![A question about a phone contract, answered with the exact line from the document and a link to the source](docs/ask.png)

| | |
|---|---|
| **Problem** | Contracts, policies, notes and reports are spread over hundreds of files. Most chat tools need you to upload them, and don't always show where an answer came from. |
| **What it does** | Reads the folders you approve and answers questions about them with a source for each answer. With the default setup it runs entirely on your computer and works offline once the models are downloaded. |
| **My role** | Rahib Mabsur Chowdhury: design and build. |

## Key features

- **Answers you can check.** The matching line from your document is quoted first, and numbered citations open the passage used. Code checks the citations and flags figures of two or more digits that aren't in the sources.
- **Says when it doesn't know.** If nothing relevant is found, it says "I couldn't find that in your documents" without asking the model.
- **Separate projects.** Each project has its own folders, search index and chats. A question in one never searches another.
- **Careful with folders.** You see a preview before anything is read. Files that may hold passwords are skipped, and files that look personal are left out unless you tick them.
- **Dates that matter.** Renewals, deadlines and expiry dates in the next 90 days are listed with their source.
- **More than single questions.** It handles follow-ups, summaries, and test papers one question at a time.
- **Your choice of model.** Ollama or LM Studio on your computer, or a hosted model such as Claude, OpenAI or Gemini.

It reads PDF, Word, PowerPoint, HTML, Markdown, CSV and plain text, from a web app or the [command line](docs/guide.md#command-line).

**What leaves your computer:** nothing, with a local model and web lookup off, which is the default. A hosted model receives your question and the passages used to answer it. Web lookup sends only the search query, after you approve it.

## How it works

1. Files are split into short passages that remember their page, slide, heading or row.
2. A question is matched by meaning (vector search) and by exact words (keyword search), and the two results are combined.
3. If the question contains a number, such as "10 days late", code works out which row of a table applies. Small models often get this wrong.
4. The best three passages go to the model, and its answer is checked against them.

**Built with** Python, Streamlit, Chroma, SQLite full-text search, MiniLM embeddings on ONNX Runtime, and Ollama. [How it works in detail](docs/how-it-works.md)

## Measured results

Run on a 2021 laptop (Intel i5-1145G7, 16 GB RAM, no graphics card) with the 4-billion-parameter `gemma3:4b` model. The questions are about the two fictional sample projects.

| Check | Result |
|---|---|
| Questions used while building (44) | 43 correct |
| **Held-out questions, not tuned on (14)** | **13 correct on 8 December 2026, 12 on a re-run on 22 December** |
| Off-topic questions refused (7 of the 44) | 7 of 7 |
| Time to a full answer (median, 44 questions) | 10 seconds; 15 on the re-run, with other programs running |
| Real 60-question aptitude test | 37 of 52 text questions correct; 8 picture questions not attempted |

These are small, hand-made checks, not benchmarks. The held-out misses: asked "What about on Growth?", it found the right passage but gave the Enterprise plan's figure. In the re-run it also gave a vague answer about rent paid 40 days late. [Full results, misses and timings](docs/evaluation.md)

## Run it locally

You need Python 3.11 to 3.14 and [Ollama](https://ollama.com). The downloads are about 3.3 GB for the model and 80 MB for search.

```bash
git clone https://github.com/rahibchy/knowledge-vault.git
cd knowledge-vault
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS and Linux, then:

```bash
pip install -r requirements.txt
ollama pull gemma3:4b
streamlit run app.py
```

Open http://localhost:8501 and click **Add the sample projects**. Without a language model, the app still searches and shows the best passages. [Other models, settings and Windows notes](docs/guide.md)

To run the tests, which need no language model: `pip install -r requirements-dev.txt`, then `pytest`.

## Project structure

```text
app.py              Streamlit web app
knowledge_vault/    folder scan, file loaders, search, answers, storage, command line
samples/            two fictional projects: household paperwork and a helpdesk company
eval/               questions with known answers
scripts/            evaluation, search check, sample builders
tests/              pytest suite
docs/               guide, method, evaluation
```

## Limitations

- A small model on a laptop is slower and less reliable than a large hosted one. Check the source before relying on an answer.
- It can stretch a similar document to fit a question. The citation makes this easy to spot.
- Built and tested for English only. The search model is an English one, so questions or documents in other languages (Bangla, for example) get unrelated matches.
- Scanned PDFs and pictures are not read (no OCR).
- Folders are checked when you open a project or click **Check for changes now**, not watched live.
- The data folder is not encrypted. Use your operating system's disk encryption.

## Licence

[MIT](LICENSE).
