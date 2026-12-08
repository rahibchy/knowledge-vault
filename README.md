# KnowledgeVault

[![Tests](https://github.com/rahibchy/knowledge-vault/actions/workflows/tests.yml/badge.svg)](https://github.com/rahibchy/knowledge-vault/actions/workflows/tests.yml)

A private AI for your documents. Point it at your folders and ask questions about them. Every answer quotes the passage it came from, and it all runs on your own computer, with no internet needed.

| | |
|---|---|
| **Problem** | Your knowledge is spread over hundreds of files: contracts, policies, notes, reports, slide decks. Cloud chat tools need you to upload them, and they answer from memory without showing where an answer came from. |
| **What it does** | Reads the folders you approve, keeps each project separate, and answers questions with a citation for every fact. It finds upcoming dates and deadlines in your documents, and says "I couldn't find that" instead of guessing. If you allow it, it can also search the web, but it never needs to. |
| **Built by** | Rahib Mabsur Chowdhury: design and build. |

## What it does

- **Runs on your computer.** The default model runs locally through [Ollama](https://ollama.com). Your documents, their index and your chats stay in `./data`, and telemetry is off. The app suggests a model that fits your computer's memory and can download it for you.
- **Projects keep things apart.** Each project has its own folders, its own search index, its own chats and its own model and web settings. A question in "Client A" can never see a document from "Thesis". Deleting a project removes its index and chats; your files are never touched.
- **Reads folders, with your approval.** Choose a folder and you first see a preview: how many documents, which types, and how long indexing will take. Program folders, hidden folders, `.git`, `node_modules` and files that may hold passwords or keys (`.env`, `*.pem`, `id_rsa`, ...) are skipped. Files whose names look personal (passport, bank statement, medical, payslip, ...) are listed and left out unless you tick them. Links to other folders are not followed.
- **Keeps up with changes.** After the first pass, only new and changed files are read again. Deleted files leave the index. Files are indexed in the background, so the app stays usable.
- **Answers you can check.** Each answer starts with the exact line from your document (when one matches well, and only if the answer uses it), then cites `[1]`, `[2]`. Each number opens the passage and shows where it is: `apartment-lease.pdf, page 1`, `mobile-phone-contract.docx, Ending the contract early`, `household-bills.csv, row 3`. Citations are checked in code: one that points to a passage without the answer's figures is moved to the document that has them, and one that points to no passage is dropped. If the answer contains a number that appears in none of its sources, the app flags it.
- **A conversation, not single questions.** Follow-ups like "And the deposit?" or "What about on Growth?" are understood: a question that leans on the one before is searched together with it. This is done in code, so it costs no extra model call.
- **Summaries.** "Summarize my tax letter" reads that one document from start to end (a long one is sampled evenly) and answers in a few cited bullet points.
- **Tests and worksheets.** "Answer all the questions", "Answer the first 10 questions", "Answer questions 3 to 5" or "Solve question 12" works through a question paper: code splits it into its numbered questions, and the model answers each one on its own, with its section's directions, showing its working. It runs in the background with live progress and a Stop button. Questions that are only pictures are listed as unanswered.
- **Dates that matter.** Dates are extracted while files are indexed, without a language model. The **Dates** view lists what's coming up in the next 90 days, for example a policy renewal, a payment deadline or a warranty ending, each with its source.
- **The web only when you choose.** Web lookup is off for every project unless you turn it on. Even then, you see the search before it's sent and can edit it. Only the search query leaves your computer, never your documents. Web sources are marked differently from your own, and you can save a useful page into the project to read offline later.
- **Any model.** Ollama or LM Studio on your machine, or Claude, OpenAI, Gemini, Groq, OpenRouter or any OpenAI-compatible endpoint. API keys typed in the app are kept for that browser session only.
- **Seven file formats:** PDF, Word (.docx), PowerPoint (.pptx), HTML, Markdown, CSV and plain text.
- **Web app and command line** over the same core.

## Quick start

Requirements: Python 3.11 to 3.13 and [Ollama](https://ollama.com) for the local model. On Windows you also need the [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist), which most PCs already have.

Windows (PowerShell or Command Prompt):

```powershell
git clone https://github.com/rahibchy/knowledge-vault.git
cd knowledge-vault
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
ollama pull gemma3:4b
.venv\Scripts\python -m streamlit run app.py
```

macOS / Linux:

```bash
git clone https://github.com/rahibchy/knowledge-vault.git
cd knowledge-vault
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
ollama pull gemma3:4b
.venv/bin/python -m streamlit run app.py
```

The app opens in your browser. Click **Add the sample projects** to try it on two sets of sample documents, or create a project and choose a folder. The first run downloads the embedding model (about 80 MB). Without a language model the app still works: it searches your documents and shows the best-matching passages.

| Model option | Setup |
|---|---|
| Ollama (default, fully local) | Install [Ollama](https://ollama.com). **Settings** recommends a model for your computer's memory and can download it: `gemma3:4b` (3.3 GB) for 6 to 24 GB of memory, `gemma3:1b` below that, `gemma3:12b` above. |
| LM Studio (local) | Start its local server; loaded models show up in the list. |
| Claude, OpenAI, Gemini, Groq, OpenRouter | Paste an API key in **Settings** (kept for that browser session only), or put it in `.env`. |
| Anything else OpenAI-compatible | Choose *Other OpenAI-compatible API* and enter its base URL. |

To set defaults, copy `.env.example` to `.env` and edit it.

### Command line

Run these with the virtual environment's Python (`.venv\Scripts\python` on Windows, `.venv/bin/python` elsewhere), or activate the environment first.

```bash
python -m knowledge_vault samples                          # create the two sample projects
python -m knowledge_vault project new "Thesis"
python -m knowledge_vault -p thesis folder add ~/Documents/Thesis   # preview, confirm, index
python -m knowledge_vault -p thesis sync                   # pick up new and changed files
python -m knowledge_vault -p home dates                    # deadlines in the next 90 days
python -m knowledge_vault -p home ask "How much is the late fee if I pay rent 10 days late?"
python -m knowledge_vault -p home chat                     # ask until you type exit
python -m knowledge_vault --provider anthropic --model claude-opus-5-5 -p lumen ask "What is the SLA for P1 incidents?"
python -m knowledge_vault project list | folder list | list | remove <id> | status | models
```

## Sample projects

`samples/` holds two sample projects. Everything in them is fictional.

- **Home** (`samples/home/`): one person's paperwork. It has an apartment lease and a car insurance schedule (PDF), a phone contract (Word), a laptop receipt and warranty (HTML), a tax letter (text), household bills (CSV) and home notes (Markdown). Several deadlines fall in the coming weeks, so the Dates view has something to show.
- **Lumen Desk** (`samples/work/`): a fictional helpdesk company. It has pricing, a refund policy, an SLA (PDF), a sales playbook with a discount approval table (Word), a security page (HTML), an integrations catalog (CSV), an onboarding guide and a quarterly business review (PowerPoint). Several documents deliberately contain similar facts, such as three different "30 days", so search has to find the right one.

Ask the same question in both projects and you'll see they stay separate. The binary samples are generated by `scripts/build_samples.py` and `scripts/build_home_samples.py`.

## How it works

```text
folder you approved
  -> scan: skip program/hidden folders, secrets and links; hold back personal-looking files for approval
  -> each new or changed file (same size and time = unchanged, not read again):
       loader: text plus where it came from (page, slide, heading, row)
       SHA-256 of the content: the same document twice in a project is stored once
       ~700-character passages, each prefixed with "file > heading"
       embeddings: all-MiniLM-L6-v2 on ONNX Runtime (no PyTorch); cached by text, so nothing is embedded twice
       dates found in the text -> the Dates view
       Chroma collection for this project + SQLite: catalog, keyword index (FTS5), dates, chats

question (in one project)
  -> meaning search (vectors) and keyword search (BM25) in this project only, fused by rank
  -> a passage needs similar meaning, or an exact match on a name, code or number in the question
  -> nothing left: "I couldn't find that in your documents" (the model is not called)
  -> a follow-up ("what about on Growth?") is searched together with the question it follows
  -> "summarize <document>": that document's text, in order, goes to the model instead
  -> "answer all the questions": the paper's text, in order, is split into its numbered questions in code
     (numbered instructions and contract clauses are told apart from questions); each question goes to the
     model alone with its "Directions for questions 21 to 24", and the letter it picks is read in code
  -> a number in the question ("uptime fell to 98%", "10 days late") is placed in the row of a band table it
     falls in, worked out by code, not the model; that row is quoted first, and the table's other rows are
     left out of what the model reads
  -> the best-matching line is shown at once, quoted from the document
  -> top 3 passages, trimmed to the lines that matter, go to the model with numbered citations
  -> the answer streams; its citations are checked against the passages' figures and corrected;
     only passages it cites are listed as sources; figures not in any source are flagged
  -> optional, if allowed and you approve the query: the web, ranked the same way, cited as web sources
     (each Wikipedia article's opening summary is one candidate passage, since that is where its main facts are)
```

## Measured

All numbers come from this repository's scripts, run on a 2021 laptop (Intel i5-1145G7, 16 GB RAM, no graphics card) with `gemma3:4b` on the CPU.

**Answers** (`python scripts/evaluate.py`): 44 questions with known answers, in `eval/`. Each answer is graded automatically on whether it contains the right facts, cites the right document, and refuses the 7 questions the documents can't answer.

| | v2 | v3 | This version |
|---|---|---|---|
| Work questions (26 answerable, 4 off-topic) | 29/30 | 28/30 | 29/30 |
| Home questions (14) | not run | 14/14 | 14/14 |
| Off-topic questions refused (all) | 4/4 (work only) | 7/7 | 7/7 |
| Answers that cite the right document (37) | not run | 34/37 | 37/37 |
| Median seconds to first word (all 44) | | 6.5 | 7.1 |
| Median seconds to full answer (all 44) | | 9.2 | 10.1 |

So this version answers one more question right and cites correctly every time, at about the same speed (slightly slower in these runs; speed varies between runs by a second or two). On the 23 work questions that both v2 and v3 ran without a competing test run, v2 took 11.4 and 15.4 seconds against v3's 6.8 and 9.5. On this CPU, reading the prompt takes longer than writing the answer, which is why every version tries to make the model read less. One speed gain the eval doesn't show: Ollama used to unload the model 5 minutes after each answer, and reloading it adds about 7 seconds to the next question. The model now stays loaded for 30 minutes.

The one miss left: **"What credit do we get if monthly uptime is 99.5% on the Growth plan?"** The right row is "below the commitment but at least 99.0%". Code can't read "the commitment" as a number, so it doesn't point the model at that row (the same rule would wrongly send 99.95% there too), and the model picks the 25% row. The 90-day refund question that v2 and v3 both missed is now right: the model no longer sees the "within the first 60 days" row once code has worked out that 90 days falls in "After 60 days".

**Held-out questions** (`python scripts/evaluate.py --questions eval/heldout.json`). The 44 questions above were used while building, so they flatter the result. `eval/heldout.json` has 14 questions written before this version's code and not tuned on: band rows the eval doesn't use (3, 20 and 40 days late, contract month 15, refunds at 30 and 61 days, 96% and 99.2% uptime), follow-ups asked after a first question, and two summaries.

| | v3 | This version |
|---|---|---|
| Correct (14) | 9/14 | 13/14 |
| Cite the right document | 13/14 | 14/14 |

v3 got the band rows at 3 and 40 days late and at 61 days wrong even with the right row pointed out to it, answered "What about on Growth?" with the Growth plan's share of revenue, and "summarized" the refund policy in two sentences. This version's miss: for "What about on Growth?" it finds the right passage but answers with Enterprise's figure. The 40-days-late question is not reliable either: an earlier run of this version, with the same prompt, answered "a late fee applies" instead of "Notice of default".

Timings varied a lot between the two runs of this version: a median of 11 to 14 seconds to the full answer, and 24 to 57 seconds for a summary, most of it the model writing. Bullet points start to appear after about 14 seconds.

**Question papers.** Asked to "answer all the questions" of a real 60-question multiple-choice aptitude test (a 12-page PDF, not included in this repository), using an answer key worked out by hand:

| Section | Correct |
|---|---|
| Numeric and problem solving (20) | 17/20 |
| English language and comprehension (20) | 14/20 |
| Reasoning: arguments (6) | 4/6 |
| Reasoning: logic puzzles (6) | 2/6 |
| Figure questions (8) | not answered: they are pictures |
| **All text questions (52)** | **37/52** |

Each question took 29 to 135 seconds (median 70), so the whole paper took 67 minutes on the test laptop. Four questions, three of them logic puzzles, ran out of room (700 words of working) before giving an answer and are shown as "not sure" rather than as a guess. Before this version, the same request quoted a line from the instructions and answered with a fact from one question, citing a weak match. A larger model would do much better on the logic puzzles and much faster; for this kind of work, choose a hosted model under **Settings** if you're happy to send the paper to it.

**Search** (`python scripts/retrieval_check.py`, no language model needed): on ten questions, the right document is among the 3 passages the model sees for 10 of 10 with hybrid search, against 9 of 10 with meaning-only search. The miss was an exact product name ("Salesforce"), which keyword search catches. Off-topic questions ("Who won the 2022 World Cup?") score at most 0.154 similarity, against at least 0.501 for real questions, so the relevance cutoff sits at 0.30 and all four off-topic questions correctly find nothing.

These are small, hand-made checks, not benchmarks.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

201 tests, about a minute, no language model needed. They cover the loaders, projects and isolation between them, folder scans and sync, hybrid search, band-table rows, citation checks, follow-ups, summaries, question papers, the CLI, and every view of the Streamlit app (with `AppTest`, including demo mode).

## Project structure

```text
app.py                       Streamlit web app
knowledge_vault/
  vault.py                   Vault (projects) and Project: folders, sync, search, answers, chats, web lookup
  crawler.py                 folder scan: what to read, what to skip, what needs approval
  storage.py                 SQLite: projects, folders, files, documents, keyword index, dates, chats
  store.py                   passages, ONNX embeddings with a cache, one Chroma collection per project
  rag.py                     hybrid ranking, band-table rows, follow-ups, summaries, question papers, prompts,
                             citation checks, figure check, quoted lines
  facts.py                   date extraction
  web.py                     optional web search (Wikipedia by default; Brave Search or your own SearXNG) and page fetching
  hardware.py                model recommendation for this computer, model download, warm-up
  loaders.py                 one loader per file format, keeping page/slide/heading/row
  llm.py                     provider presets, model listing, streaming
  config.py                  settings from environment variables or .env
  __main__.py                command line
samples/home, samples/work   the two sample projects
eval/                        questions with known answers; heldout.json was never tuned on
scripts/evaluate.py          grades answers from a real model
scripts/retrieval_check.py   measures search without a model
tests/                       pytest suite
```

## Limitations and next steps

- A 4-billion-parameter model on a laptop CPU is slower and less reliable than a large hosted model. The app makes it do less (a short prompt, a quoted line first, band rows worked out in code, checked citations, a figure check), but answers still deserve a glance at the source.
- When a question is close in meaning to something in the project, the small model can stretch a document to fit. Asked "How much is my monthly rent?" in the software-company sample, it answered with the plan price per agent per month. The citation shows where the answer came from, which makes this easy to spot.
- Follow-ups are recognised by their wording: "and..." or "what about...", a question too short to stand alone, or one with "it" or "they" that finds nothing by itself. A follow-up worded like a new question ("When does it end?" when it finds something alone) is searched alone, which avoids mixing unrelated questions together.
- Answering a question paper is slow on a laptop CPU (about a minute a question) and the small model got 15 of the 52 text questions wrong, most often logic puzzles and grammar questions. Underlining in a PDF is lost when its text is read, which hurts "choose the underlined part" questions.
- A summary took 24 to 57 seconds on the test laptop, most of it the model writing. Bullet points stream in from about 14 seconds.
- A web lookup took about 30 to 45 seconds on the test laptop: 10 to 13 seconds to search and fetch pages, the rest for the model to read the longer web passages.
- Folders are checked for changes when you open a project or click **Check for changes now**, not watched live.
- Scanned PDFs (images without a text layer) are not read; there is no OCR. Pictures in a document, such as figure questions in a test, are not read either.
- The data folder is not encrypted. Use your operating system's disk encryption.
- Next: watch folders live, OCR, and a packaged installer that bundles the model, so nothing needs installing separately.

Built by Rahib Mabsur Chowdhury.
