"""Answer-quality check: ask the questions in eval/*.json about the two sample projects and grade the answers.

Each answer is graded on three things:
  correct  - it contains the expected facts (or refuses, for questions the documents can't answer)
  cited    - it cites a passage from the right document
  speed    - seconds to the first word and to the full answer

Usage:
  python scripts/evaluate.py                      # default model from .env / environment
  python scripts/evaluate.py --model qwen3:4b     # another Ollama model
  python scripts/evaluate.py --out results.json   # also save every answer
  python scripts/evaluate.py --questions eval/heldout.json   # the held-out set (never tuned on)

This calls a real language model, so it takes a few minutes on a laptop CPU.
"""

import argparse
import json
import re
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from knowledge_vault import rag  # noqa: E402
from knowledge_vault.config import api_key_from_env, load_settings  # noqa: E402
from knowledge_vault.llm import LLM, PROVIDERS  # noqa: E402
from knowledge_vault.vault import Vault  # noqa: E402

PROJECTS = {"work": "Lumen Desk (sample)", "home": "Home (sample)"}


def mentions(text: str, phrase: str) -> bool:
    """Whole words only: "no" must not match inside "notice"."""
    return re.search(rf"(?<!\w){re.escape(phrase.lower())}(?!\w)", text.lower()) is not None


def grade(item: dict, text: str, cited_sources: set[str]) -> tuple[bool, bool]:
    if item.get("refuse"):
        refused = rag.is_refusal(text)
        return refused, refused
    correct = (not rag.is_refusal(text)
               and all(any(mentions(text, option) for option in group) for group in item["expect"])
               and not any(mentions(text, phrase) for phrase in item.get("reject", [])))
    return correct, bool(cited_sources & set(item["sources"]))


def report(results: list[dict]) -> None:
    answerable = [r for r in results if not r.get("refuse")]
    refusals = [r for r in results if r.get("refuse")]
    n = len(results)
    print(f"\nCorrect:            {sum(r['correct'] for r in results)}/{n}")
    print(f"  answerable:       {sum(r['correct'] for r in answerable)}/{len(answerable)}")
    print(f"  refused when it should: {sum(r['correct'] for r in refusals)}/{len(refusals)}")
    print(f"Cites the right document: {sum(r['cites_right'] for r in answerable)}/{len(answerable)}")
    wrong = [r for r in answerable if not r["correct"]]
    print(f"Wrong answers flagged by the figure check: {sum(bool(r.get('flagged')) for r in wrong)}/{len(wrong)}"
          f"   (right answers wrongly flagged: {sum(bool(r.get('flagged')) for r in answerable if r['correct'])})")
    times = sorted(r["first_word_s"] for r in results)
    totals = sorted(r["total_s"] for r in results)
    print(f"Median seconds to first word: {times[n // 2]:.1f}   to full answer: {totals[n // 2]:.1f}")


def regrade(path: Path) -> None:
    """Grade saved answers again (after changing the grader or the questions), without a model."""
    questions = {q["q"]: q for f in sorted((ROOT / "eval").glob("*.json"))
                 for q in json.loads(f.read_text(encoding="utf-8"))}
    results = json.loads(path.read_text(encoding="utf-8"))
    for r in results:
        item = questions.get(r["q"], r)
        r["correct"], r["cites_right"] = grade(item, r["answer"], set(r["cited"]))
    report(results)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider")
    parser.add_argument("--model")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--regrade", type=Path, help="grade a saved --out file again, without a model")
    parser.add_argument("--questions", type=Path, help="a question file (default: eval/questions*.json)")
    args = parser.parse_args()
    if args.regrade:
        regrade(args.regrade)
        return 0

    settings = load_settings()
    model = settings.model
    if args.provider and args.provider != model.provider:
        # A different provider: start from its defaults, and never send it another provider's key.
        model = replace(model, provider=args.provider, model=PROVIDERS[args.provider].default_model,
                        base_url="", api_key=api_key_from_env(args.provider))
    model = replace(model, model=args.model or model.model)
    llm = LLM(model)
    status = llm.status()
    if not status.ready:
        print(status.message)
        return 1

    files = [args.questions] if args.questions else sorted((ROOT / "eval").glob("questions*.json"))
    questions = [q for f in files for q in json.loads(f.read_text(encoding="utf-8"))][: args.limit]
    results = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        vault = Vault(replace(settings, data_dir=Path(tmp), model=model))
        vault.add_sample_projects()
        llm.complete("Say OK.")  # load the model first, so timings measure answering, not loading

        print(f"Model: {llm.label}\n")
        for item in questions:
            project = vault.project(PROJECTS[item["project"]])
            history = []  # a follow-up: the earlier questions are asked first, as in a chat
            for earlier in item.get("history", []):
                history.append((earlier, project.ask(earlier, llm=llm, history=history).text))
            start = time.perf_counter()
            first = None
            passages, tokens = project.ask_stream(item["q"], llm=llm, history=history)
            parts = []
            for token in tokens or []:
                first = first or time.perf_counter()
                parts.append(token)
            end = time.perf_counter()
            text = rag.finish("".join(parts), item["q"], passages) or rag.NOT_FOUND
            cited = {p.source for p in rag.cited(text, passages)}
            correct, cites_right = grade(item, text, cited)
            results.append({
                **item, "answer": text, "flagged": rag.unsupported_figures(text, item["q"], passages), "cited": sorted(cited), "correct": correct, "cites_right": cites_right,
                "first_word_s": round((first or end) - start, 1), "total_s": round(end - start, 1),
            })
            mark = "PASS" if correct else "FAIL"
            print(f"{mark}  {results[-1]['total_s']:5.1f}s  {item['q']}")
            if not correct:
                print("        " + text.replace("\n", " ")[:220])

    report(results)
    if args.out:
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
