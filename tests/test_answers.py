"""Checked citations, follow-up questions and document summaries."""

import pytest

from knowledge_vault import rag
from knowledge_vault.rag import Passage

SLA = "9. First response targets. Growth: P1 within 1 hour, 24/7. Enterprise: P1 within 15 minutes, 24/7."
SECURITY = "Data is encrypted at rest with AES-256. Subprocessors: OpenAI, AI Reply Assist add-on only."
PRICING = "- AI Reply Assist: $15 per agent per month on Growth and Enterprise."


def passages(*texts_and_sources: tuple[str, str]) -> list[Passage]:
    return [Passage(i + 1, text, source, "", 0.9) for i, (text, source) in enumerate(texts_and_sources)]


# --- citations ---------------------------------------------------------------------------------------

def test_citation_to_a_passage_that_does_not_exist_moves_to_the_one_with_the_figures():
    shown = passages((SECURITY, "security.html"), (SLA, "sla.pdf"), (PRICING, "pricing.md"))
    answer = "The first response target for a P1 incident on Enterprise is within 15 minutes, 24/7 [10]."
    assert rag.repair_citations(answer, "What is the P1 target on Enterprise?", shown).endswith("24/7 [2].")


def test_citation_to_the_wrong_document_moves_to_the_right_one():
    shown = passages((PRICING, "pricing.md"), (SECURITY, "security.html"))
    answer = "AI Reply Assist costs $15 per agent per month on Growth and Enterprise plans [2]."
    fixed = rag.repair_citations(answer, "How much does AI Reply Assist cost?", shown)
    assert fixed.endswith("plans [1].")
    assert [p.source for p in rag.cited(fixed, shown)] == ["pricing.md"]


def test_a_correct_citation_is_kept():
    shown = passages((PRICING, "pricing.md"), (SECURITY, "security.html"))
    answer = "It costs $15 per agent per month [1]. Data is encrypted with AES-256 [2]."
    assert rag.repair_citations(answer, "cost?", shown) == answer


def test_a_claim_with_figures_but_no_citation_gets_one():
    shown = passages((SECURITY, "security.html"), (PRICING, "pricing.md"))
    assert rag.repair_citations("It costs $15 per agent.", "cost?", shown) == "It costs $15 per agent [2]."


def test_an_unconfirmable_citation_to_nothing_is_dropped():
    # $15 is in two different documents: no way to tell which one was meant, so the bad "[9]" just goes.
    shown = passages((PRICING, "pricing.md"), ("Support costs $15 a seat.", "support.md"))
    assert rag.repair_citations("It costs $15 [9].", "cost?", shown) == "It costs $15."


def test_figures_from_the_question_are_not_held_against_a_citation():
    refund = "After 60 days, annual plans are not refundable."
    shown = passages((refund, "refund.txt"), ("Refunds of $90 are rare.", "other.txt"))
    answer = "No, at 90 days the plan is not refundable [1]."
    assert rag.repair_citations(answer, "Refund 90 days after signing?", shown) == answer


def test_refusals_are_left_alone():
    assert rag.finish(f" {rag.NOT_FOUND} ", "q", passages((PRICING, "p.md"))) == rag.NOT_FOUND


# --- band rows: the other rows are left out of what the model reads --------------------------------

REFUND = """Annual subscriptions can be cancelled for a prorated refund within the first 60 days of the contract term.
After 60 days, annual plans are not refundable.
To avoid renewal, cancel at least 30 days before the renewal date."""


def test_rows_that_do_not_apply_are_left_out_of_the_prompt():
    prompt = rag.build_prompt("Can I get a refund 90 days after signing?", passages((REFUND, "refund.txt")))
    assert "After 60 days, annual plans are not refundable." in prompt
    assert "within the first 60 days" not in prompt
    assert "cancel at least 30 days before the renewal date" in prompt  # not part of the table: kept


def test_without_a_number_every_row_is_shown():
    prompt = rag.build_prompt("How long do I have to get a refund?", passages((REFUND, "refund.txt")))
    assert "within the first 60 days" in prompt and "After 60 days" in prompt


# --- follow-up questions ---------------------------------------------------------------------------

@pytest.mark.parametrize("question", ["What about on Growth?", "And how much is the deposit?", "Enterprise?"])
def test_follow_ups_are_recognised(question):
    assert rag.is_follow_up(question)


@pytest.mark.parametrize("question", [
    "How long are backups kept?", "Where is EU customer data stored?", "Is there a late fee for rent?",
    # "it" and "they" don't make a follow-up by themselves: standalone questions use them all the time
    "How much does it cost to add an agent?", "When do customers get their service credits?",
    "How do I claim it under warranty?", "Can these discounts be combined?", "Which integrations need the IT department?",
])
def test_questions_that_stand_alone_are_not_follow_ups(question):
    assert not rag.is_follow_up(question)


def test_it_and_they_may_point_back():
    assert rag.may_refer_back("Is it fixed for the whole term?") and rag.may_refer_back("They apply to Starter?")
    assert not rag.may_refer_back("Which integrations need the IT department?")


def test_a_chain_of_follow_ups_goes_back_to_the_question_that_stood_alone():
    history = [("Where is EU data stored?", "In Ireland [1]."), ("How much is my monthly rent?", "$1,150 [1]."),
               ("And the deposit?", "$1,725 [1].")]
    assert rag.follow_up_context("When is it returned?", history) == "How much is my monthly rent? And the deposit?"
    assert rag.follow_up_context("How long are backups kept?", history) == ""
    assert rag.follow_up_context("What about Growth?", []) == ""


def test_the_prompt_names_the_earlier_question():
    prompt = rag.build_prompt("What about on Growth?", passages((SLA, "sla.pdf")), "What is the P1 target on Enterprise?")
    assert "Earlier question in this chat: What is the P1 target on Enterprise?\nQuestion: What about on Growth?" in prompt
    assert "Earlier question" not in rag.build_prompt("What about on Growth?", passages((SLA, "sla.pdf")))


LEAVE = b"Annual leave policy: staff receive twenty days of annual leave per year."
EXPENSES = b"Expense claims for client travel must be submitted within thirty days."


def test_a_follow_up_is_searched_with_the_question_before_it(project, llm):
    project.add_bytes("leave.txt", LEAVE)
    project.add_bytes("expenses.txt", EXPENSES)
    assert project.ask_stream("And per year?")[1] is None  # alone it matches nothing
    passages_found, tokens = project.ask_stream("And per year?", history=[("How much annual leave do staff get?", "")])
    assert passages_found[0].source == "leave.txt"
    list(tokens)
    assert "Earlier question in this chat: How much annual leave do staff get?" in llm.prompts[-1]


def test_an_unrelated_question_is_not_mixed_with_the_one_before(project, llm):
    project.add_bytes("leave.txt", LEAVE)
    project.add_bytes("expenses.txt", EXPENSES)
    found, tokens = project.ask_stream("When must expense claims for client travel be submitted?",
                                       history=[("How much annual leave do staff get?", "")])
    list(tokens)
    assert found[0].source == "expenses.txt" and "Earlier question" not in llm.prompts[-1]


# --- summaries -------------------------------------------------------------------------------------

DOCUMENTS = [("a", "tax-letter.txt"), ("b", "apartment-lease.pdf"), ("c", "refund-and-cancellation-policy.txt"),
             ("d", "car-insurance-schedule.pdf")]


@pytest.mark.parametrize("question, expected", [
    ("Summarize my tax letter.", "a"),
    ("Give me a summary of the lease", "b"),
    ("Summarise the refund and cancellation policy", "c"),
    ("What are the key points of my car insurance?", "d"),
    ("What does the tax letter say about interest?", None),  # a question, not a summary
    ("Summarize everything", None),                           # names no document
])
def test_summary_requests_name_one_document(question, expected):
    assert rag.summary_target(question, DOCUMENTS) == expected


def test_a_summary_reads_the_whole_document_in_order(project, llm):
    text = "\n\n".join(f"Section {i}. " + f"Clause {i} sets out rule number {i} in detail. " * 12 for i in range(1, 4))
    project.add_bytes("tenancy-handbook.txt", text.encode())
    project.add_bytes("leave.txt", LEAVE)
    found, tokens = project.ask_stream("Summarize the tenancy handbook")
    list(tokens)
    assert {p.source for p in found} == {"tenancy-handbook.txt"} and len(found) >= 2
    assert llm.prompts[-1].startswith(rag.SUMMARY_INSTRUCTIONS)
    shown = " ".join(p.text for p in found)
    assert shown.index("Section 1.") < shown.index("Section 2.") < shown.index("Section 3.")


def test_a_long_document_is_sampled_from_start_to_end(project):
    text = "\n\n".join(f"Part {i}. " + "Words that fill the page. " * 10 for i in range(1, 21))
    project.add_bytes("long-report.txt", text.encode())
    document = project.documents()[0]
    found = project.document_passages(document, budget=2100)
    assert len(found) == 3
    assert "Part 1." in found[0].text and "Part 20." in found[-1].text


def test_a_citation_after_the_full_stop_stays_with_its_sentence():
    shown = passages(("Annual plans are refundable within 60 days.", "refund.txt"), ("Renewal is automatic.", "renewal.txt"))
    answer = "This is the refund policy. [1]\n*   Annual plans are refundable within 60 days. [1]\n*   Renewal is automatic. [2]"
    assert rag.repair_citations(answer, "Summarize the refund policy", shown) == answer


def test_a_question_with_it_stands_alone_when_it_finds_passages_by_itself(project, llm):
    project.add_bytes("leave.txt", LEAVE)
    project.add_bytes("expenses.txt", EXPENSES)
    history = [("How much annual leave do staff get?", "")]
    found, tokens = project.ask_stream("When must it be submitted, an expense claim for client travel?", history=history)
    list(tokens)
    assert found[0].source == "expenses.txt" and "Earlier question" not in llm.prompts[-1]


def test_a_question_with_it_that_finds_nothing_alone_uses_the_question_before(project, llm):
    project.add_bytes("leave.txt", LEAVE)
    project.add_bytes("expenses.txt", EXPENSES)
    assert project.ask_stream("Is it paid?")[1] is None
    found, tokens = project.ask_stream("Is it paid?", history=[("How much annual leave do staff get?", "")])
    list(tokens)
    assert found[0].source == "leave.txt" and "Earlier question in this chat" in llm.prompts[-1]


def test_the_quoted_line_has_the_figure_a_how_much_question_wants():
    lease = "3. Security deposit.\nThe tenant pays a deposit of $1,725.00 (1.5 months' rent) before moving in."
    line = rag.best_lines("And how much is the deposit?", passages((lease, "lease.pdf")), 1)[0][0]
    assert line.startswith("The tenant pays")
