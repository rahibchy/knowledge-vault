"""Retrieval check: does search find the right sample document? No language model needed.

Builds a throwaway vault from samples/ with the real embedding model, asks questions with a known
source document, and reports how often that document is the top result (hit@1) or in the top 5
passages the model would see (hit@5). Also reports similarity scores for off-topic questions,
which is how the relevance cutoff (KV_MIN_RELEVANCE) was chosen.

    python scripts/retrieval_check.py

A small, hand-made check, not a benchmark.
"""

import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from knowledge_vault.config import load_settings  # noqa: E402
from knowledge_vault.store import location  # noqa: E402
from knowledge_vault.vault import Vault  # noqa: E402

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


def main() -> None:
    # Chroma keeps its files open until the process exits, so Windows can't always delete them here.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        vault = Vault(replace(load_settings(), data_dir=Path(tmp)))
        vault.add_samples()
        k = vault.settings.top_k

        hit1 = hit_k = 0
        top_scores = []
        print(f"{'rank':>4}  {'score':>5}  top result{'':28} question")
        for question, expected in QUESTIONS:
            hits = vault.store.search(question, k)
            sources = [h.metadata["source"] for h in hits]
            rank = sources.index(expected) + 1 if expected in sources else None
            hit1 += rank == 1
            hit_k += rank is not None
            top_scores.append(hits[0].score)
            where = location(hits[0].metadata)
            top = hits[0].metadata["source"] + (f" ({where})" if where else "")
            print(f"{rank or '-':>4}  {hits[0].score:5.3f}  {top[:38]:<38} {question}")

        off_scores = [vault.store.search(q, 1)[0].score for q in OFF_TOPIC]
        for question, score in zip(OFF_TOPIC, off_scores):
            print(f"{'':>4}  {score:5.3f}  {'(off-topic)':<38} {question}")

        print()
        print(f"hit@1: {hit1}/{len(QUESTIONS)}   hit@{k}: {hit_k}/{len(QUESTIONS)}")
        print(f"lowest top score, real questions: {min(top_scores):.3f}")
        print(f"highest score, off-topic questions: {max(off_scores):.3f}")
        print(f"relevance cutoff in use: {vault.settings.min_relevance:.2f}")


if __name__ == "__main__":
    main()
