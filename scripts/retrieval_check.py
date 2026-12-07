"""Retrieval check: does search find the right sample document? No language model needed.

Builds a throwaway project from samples/work/ with the real embedding model, asks questions with a known
source document, and reports how often that document is the top result (hit@1) or among the passages the
model is shown (hit@k), for meaning-only search and for the hybrid search the app uses (meaning plus exact
keywords). Also reports similarity scores for off-topic questions, which is how the relevance cutoff
(KV_MIN_RELEVANCE) was chosen, and whether hybrid search correctly finds nothing for them.

    python scripts/retrieval_check.py

A small, hand-made check, not a benchmark.
"""

import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from knowledge_vault.config import load_settings  # noqa: E402
from knowledge_vault.vault import SAMPLES_DIR, Vault  # noqa: E402

QUESTIONS = [
    ("How much does the Growth plan cost per agent?", "pricing-and-plans.md"),
    ("What service credit do we get if uptime drops to 98%?", "service-level-agreement.pdf"),
    ("Who can approve a 25% discount?", "sales-playbook.docx"),
    ("Can I get a refund on an annual plan after two months?", "refund-and-cancellation-policy.txt"),
    ("Where is EU customer data hosted?", "security-and-compliance.html"),
    ("Which plan do I need for the Salesforce integration?", "integrations-catalog.csv"),
    ("What was net revenue retention in Q3?", "q3-business-review.pptx"),
    ("When is a customer success manager assigned?", "onboarding-guide.md"),
    ("How fast do you respond to a P1 incident for Enterprise?", "service-level-agreement.pdf"),
    ("How long are backups kept?", "security-and-compliance.html"),
]

OFF_TOPIC = [
    "Who won the football World Cup in 2022?",
    "What is the recipe for chocolate cake?",
    "What is the capital of Australia?",
    "How do I reset my iPhone?",
]


def rank_of(sources: list[str], expected: str) -> int | None:
    return sources.index(expected) + 1 if expected in sources else None


def main() -> None:
    # Chroma keeps its files open until the process exits, so Windows can't always delete them here.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        vault = Vault(replace(load_settings(), data_dir=Path(tmp)))
        project = vault.create_project("check")
        project.add_folder(SAMPLES_DIR / "work", approve_all=True)
        project.sync()
        k = vault.settings.top_k

        stats = {"meaning only": [0, 0], "hybrid": [0, 0]}
        top_scores = []
        print(f"{'meaning':>7} {'hybrid':>6}  {'score':>5}  question")
        for question, expected in QUESTIONS:
            hits = project.index.search(vault.embedder.query(question), k)
            vector_rank = rank_of([h.metadata["source"] for h in hits], expected)
            hybrid_rank = rank_of([p.source for p in project.retrieve(question)], expected)
            for name, rank in (("meaning only", vector_rank), ("hybrid", hybrid_rank)):
                stats[name][0] += rank == 1
                stats[name][1] += rank is not None
            top_scores.append(hits[0].score)
            print(f"{vector_rank or '-':>7} {hybrid_rank or '-':>6}  {hits[0].score:5.3f}  {question}")

        off_scores, refused = [], 0
        for question in OFF_TOPIC:
            off_scores.append(project.index.search(vault.embedder.query(question), 1)[0].score)
            refused += not project.retrieve(question)
            print(f"{'':>7} {'':>6}  {off_scores[-1]:5.3f}  (off-topic) {question}")

        print()
        for name, (hit1, hit_k) in stats.items():
            print(f"{name:<13} hit@1: {hit1}/{len(QUESTIONS)}   hit@{k}: {hit_k}/{len(QUESTIONS)}")
        print(f"off-topic questions with nothing found (correct): {refused}/{len(OFF_TOPIC)}")
        print(f"lowest top score, real questions: {min(top_scores):.3f}")
        print(f"highest score, off-topic questions: {max(off_scores):.3f}")
        print(f"relevance cutoff in use: {vault.settings.min_relevance:.2f}")


if __name__ == "__main__":
    main()
