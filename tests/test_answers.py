import ai_assistant
import document_service
from conftest import FakeLLM


def add(vault, name, text):
    path = vault / name
    path.write_text(text, encoding="utf-8")
    assert document_service.import_document(str(path))


def setup_docs(vault):
    add(vault, "leave.txt", "Annual leave policy: staff receive twenty days of annual leave per year.")
    add(vault, "expenses.txt", "Expense claims for client travel must be submitted within thirty days.")


def test_off_topic_question_is_refused_without_calling_the_model(vault):
    setup_docs(vault)
    llm = FakeLLM("should not be called")

    answer = ai_assistant.ask_knowledge_vault("Who won the football match yesterday?", llm=llm)

    assert answer.text == ai_assistant.NOT_FOUND
    assert answer.cited == [] and answer.retrieved == []
    assert llm.prompts == []


def test_only_cited_passages_are_listed_as_sources(vault):
    setup_docs(vault)

    answer = ai_assistant.ask_knowledge_vault("How many days of annual leave do staff receive?", llm=FakeLLM("Twenty days [1]."))

    assert [p.source for p in answer.cited] == ["leave.txt"]
    assert answer.retrieved[0].source == "leave.txt"


def test_model_refusal_lists_no_sources(vault):
    setup_docs(vault)

    answer = ai_assistant.ask_knowledge_vault("How many days of annual leave per year?", llm=FakeLLM(ai_assistant.NOT_FOUND))

    assert answer.cited == []


def test_uncited_answer_keeps_context_but_claims_no_sources(vault):
    setup_docs(vault)

    answer = ai_assistant.ask_knowledge_vault("How many days of annual leave per year?", llm=FakeLLM("Twenty days."))

    assert answer.cited == []
    assert answer.retrieved


def test_prompt_numbers_passages_and_names_pages(vault):
    setup_docs(vault)
    llm = FakeLLM("Twenty days [1].")

    ai_assistant.ask_knowledge_vault("annual leave days per year", llm=llm)

    assert "[1] (leave.txt)" in llm.prompts[0]
    assert ai_assistant.NOT_FOUND in llm.prompts[0]
