# Evaluation

[Back to the README](../README.md)

All numbers come from this repository's scripts, run on a 2021 laptop (Intel i5-1145G7, 16 GB RAM, no graphics card) with `gemma3:4b` on the CPU. The answer results and timings were recorded on 8 December 2026. They are small, hand-made checks, not benchmarks. Both question sets were run again on 22 December 2026, on the current code, with other programs using the CPU. The 44-question set gave the same score and the same miss, with medians of 11.2 seconds to the first word and 15.3 to the full answer. The held-out set scored one lower (below).

## Answers

`python scripts/evaluate.py` asks 44 questions with known answers, stored in `eval/`. Each answer is graded automatically on whether it contains the right facts, cites the right document, and refuses the 7 questions the documents can't answer.

| | v2 | v3 | Current |
|---|---|---|---|
| Work questions (26 answerable, 4 off-topic) | 29/30 | 28/30 | 29/30 |
| Home questions (14) | not run | 14/14 | 14/14 |
| Off-topic questions refused | 4/4 (work only) | 7/7 | 7/7 |
| Answers that cite the right document (37) | not run | 34/37 | 37/37 |
| Median seconds to first word (44) | see below | 6.5 | 7.1 |
| Median seconds to full answer (44) | see below | 9.2 | 10.1 |

On the work questions the current version scores the same as v2 and one better than v3. The gains are in citations and speed. On the 23 work questions that both v2 and v3 ran without another job competing for the CPU, v2 took 11.4 seconds to the first word and 15.4 to the full answer, against 6.8 and 9.5 for v3. The current version is about as fast as v3; times vary between runs by a second or two.

Reading the prompt takes longer than writing the answer on this CPU, so each version tries to make the model read less. The model also stays loaded for 30 minutes after each answer. Ollama's default is 5, and reloading adds about 7 seconds.

**The miss:** "What credit do we get if monthly uptime is 99.5% on the Growth plan?" The right row is "below the commitment but at least 99.0%". Code can't read "the commitment" as a number, so it doesn't point the model at that row, and the model picks the 25% row.

## Held-out questions

The 44 questions above were used while building, so they flatter the result. `eval/heldout.json` has 14 questions written before this version's code and not tuned on: table rows the main set doesn't use, follow-ups asked after a first question, and two summaries.

`python scripts/evaluate.py --questions eval/heldout.json`

| | v3 | Current, 8 December | Current, re-run 22 December |
|---|---|---|---|
| Correct (14) | 9/14 | 13/14 | 12/14 |
| Cite the right document | 13/14 | 14/14 | 14/14 |

**Missed both times:** for "What about on Growth?" it finds the right passage but answers with the Enterprise plan's figure.

**Missed in the re-run:** "What happens if my rent is 40 days late?" The right answer is a notice of default. The model said "a late fee applies", as it had in an earlier run with the same prompt. The figure check flagged neither miss.

**What v3 got wrong:** the table rows at 3, 40 and 61 days, even with the right row pointed out; "What about on Growth?", answered with that plan's share of revenue; and a two-sentence "summary" of the refund policy.

Timings varied between two runs of this set in early December: a median of 11 to 14 seconds to the full answer, and 24 to 57 seconds for a summary. Bullet points start to appear after about 14 seconds. A web lookup took about 30 to 45 seconds, 10 to 13 of them to search and fetch pages.

## A real question paper

Asked to "answer all the questions" of a 60-question multiple-choice aptitude test (a 12-page PDF, not included here), marked against an answer key worked out by hand:

| Section | Correct |
|---|---|
| Numeric and problem solving (20) | 17/20 |
| English language and comprehension (20) | 14/20 |
| Reasoning: arguments (6) | 4/6 |
| Reasoning: logic puzzles (6) | 2/6 |
| **All text questions (52)** | **37/52** |
| Figure questions (8) | not attempted: they are pictures |

Of the 15 misses, 4 ran out of room (700 tokens of working) before giving an answer, 3 of them logic puzzles. They are shown as "not sure", not as a guess. Each question took 29 to 135 seconds (median 70), and the whole paper took 67 minutes.

Underlining is lost when a PDF's text is read, which hurts "choose the underlined part" questions. A larger model should do better on logic puzzles and run faster. You can choose a hosted one under **Settings** if you're happy to send the paper to it.

## Search

`python scripts/retrieval_check.py` needs no language model. It asks ten questions with a known source document. Re-run on 22 December 2026:

| | Meaning only | Meaning and keywords (used by the app) |
|---|---|---|
| Right document is the top result | 8/10 | 8/10 |
| Right document is in the 3 passages the model sees | 9/10 | 10/10 |

The difference is an exact product name ("Salesforce"), which keyword search catches. Four off-topic questions scored at most 0.154 similarity, against at least 0.484 for the real ones. The cutoff is 0.30, and all four correctly found nothing.

## Known weak spots

- When a question is close in meaning to something in the project, the small model can stretch a document to fit. Asked "How much is my monthly rent?" in the software-company sample, it answered with the plan price per agent per month.
- Follow-ups are recognised by their wording. One worded like a new question ("When does it end?") is searched alone if that finds something.
