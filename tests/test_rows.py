"""Finding the row of a band table that a number in the question falls in."""

from knowledge_vault import rag
from knowledge_vault.rag import Passage


def passage(text: str, number: int = 1) -> Passage:
    return Passage(number, text, "doc.txt", "", 0.9)


SLA = """Service credits:
- Uptime below the commitment but at least 99.0%: 10% credit.
- Uptime below 99.0% but at least 95.0%: 25% credit.
- Uptime below 95.0%: 50% credit.
Customers must claim a credit within 30 days."""

LEASE = """The landlord returns the deposit within 21 days after the tenant leaves.
Late payment.
Days late Late fee 1 to 5 days No fee 6 to 15 days 5% of monthly rent 16 to 30 days 10% of monthly rent More than 30 days Notice of default"""

REFUND = """Annual subscriptions can be cancelled for a prorated refund within the first 60 days of the contract term.
After 60 days, annual plans are not refundable.
To avoid renewal, cancel at least 30 days before the renewal date."""


def rows(question: str, *texts: str) -> list[str]:
    return [line for line, _, _ in rag.matching_rows(question, [passage(t, i + 1) for i, t in enumerate(texts)])]


def test_percent_falls_in_one_band():
    assert rows("What credit applies if uptime drops to 98%?", SLA) == ["- Uptime below 99.0% but at least 95.0%: 25% credit."]
    assert rows("What credit applies at 94%?", SLA) == ["- Uptime below 95.0%: 50% credit."]
    # "below the commitment" can't be checked in code (99.95% may meet the commitment): no note at all.
    assert rows("What credit at 99.95%?", SLA) == []


def test_table_flattened_onto_one_line_is_split_into_rows():
    assert rows("How much is the late fee if I pay 10 days late?", LEASE) == ["6 to 15 days 5% of monthly rent"]
    assert rows("How much is the late fee if I pay 20 days late?", LEASE) == ["16 to 30 days 10% of monthly rent"]
    assert rows("What happens if I pay 35 days late?", LEASE) == ["More than 30 days Notice of default"]


def test_stray_rule_in_the_same_passage_is_not_a_band():
    # "within 21 days" (deposit) and "at least 30 days before renewal" don't share limits with the table.
    assert rows("Can I get a refund 90 days after signing?", REFUND) == ["After 60 days, annual plans are not refundable."]
    assert rows("Can I get a refund after 45 days?", REFUND)[0].startswith("Annual subscriptions can be cancelled")


def test_units_must_agree():
    # Without the unit check, each of these would land in the "More than" row.
    assert rows("What do I pay if I cancel in month 20?", "Up to 12 GB included.\nMore than 12 GB costs extra.") == []
    assert rows("What is the fee at 98%?", "Up to 50 days: free.\nMore than 50 days: 5%.") == []
    assert rows("What is the fee after 98 days?", "Up to 50 days: free.\nMore than 50 days: 5%.") == ["More than 50 days: 5%."]


def test_no_number_or_no_table_means_no_note():
    assert rows("Where is EU data stored?", SLA) == []
    assert rows("What happens at 98%?", "Uptime was 98% last month.") == []


def test_prompt_and_quotes_lead_with_the_matching_row():
    question = "What credit applies if uptime drops to 98%?"
    prompt = rag.build_prompt(question, [passage(SLA)])
    assert ("Note: 98% falls in this row of [1], so it is the rule that applies (the table's other rows are left "
            'out): "- Uptime below 99.0% but at least 95.0%: 25% credit."') in prompt
    assert "50% credit" not in prompt and "10% credit" not in prompt
    days = rag.build_prompt("Can I get a refund 90 days after signing?", [passage(REFUND)])
    assert "Note: 90 days falls in this row" in days
    assert rag.best_lines(question, [passage(SLA)])[0][0] == "- Uptime below 99.0% but at least 95.0%: 25% credit."
