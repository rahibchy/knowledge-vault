from datetime import date

import pytest

from knowledge_vault import facts, hardware, rag, web
from knowledge_vault.store import CachedEmbedder, Hit
from conftest import FakeEmbedder


def hit(text, score, id, source="a.txt"):
    return Hit(text, {"source": source}, score, id)


def passage(text, number=1, score=0.5, source="a.txt"):
    return rag.Passage(number, text, source, "", score)


# --- hybrid retrieval -----------------------------------------------------------------------------

def test_exact_code_in_the_question_admits_a_passage_whose_meaning_score_is_low():
    related = hit("Plan prices are listed per month.", 0.8, "a:0")
    p1 = hit("Severity P1 means a full outage; we respond within 15 minutes.", 0.25, "b:0", "sla.txt")
    other = hit("Severity P3 means a cosmetic issue.", 0.25, "c:0")

    found = rag.fuse([related, p1, other], [p1], "What is the response time for P1?", k=3, min_relevance=0.3)

    assert [p.source for p in found] == ["sla.txt", "a.txt"]   # P1 is in both lists, so it ranks first; P3 is left out
    assert [p.number for p in found] == [1, 2]


def test_a_low_score_without_an_exact_term_is_not_admitted():
    weak = hit("Severity P1 means a full outage.", 0.25, "b:0")
    assert rag.fuse([weak], [weak], "What is the response time for outages?", k=3, min_relevance=0.3) == []


def test_exact_term_does_not_rescue_an_unrelated_passage():
    unrelated = hit("Severity P1 means a full outage.", 0.05, "b:0")
    assert rag.fuse([unrelated], [unrelated], "What is P1?", k=3, min_relevance=0.3) == []


def test_fuse_returns_at_most_k_passages_best_first():
    hits = [hit(f"text {i}", 0.9 - i / 10, f"d:{i}") for i in range(5)]
    found = rag.fuse(hits, [], "anything about text", k=2, min_relevance=0.3)
    assert [p.text for p in found] == ["text 0", "text 1"]


def test_off_topic_question_finds_nothing_in_a_stocked_project(project):
    project.add_bytes("leave.txt", b"Annual leave policy: staff receive twenty days of annual leave per year.")
    assert project.retrieve("Who won the football match yesterday?") == []


def test_keyword_query_ignores_filler_words():
    assert rag.keyword_query("What is the P1 response time?") == '"p1" OR "response" OR "time"'


# --- focus, figures, best lines -------------------------------------------------------------------

def test_focus_keeps_short_text_whole():
    text = "Refunds take 14 days. Contact support."
    assert rag.focus(text, "refund days") == text


def test_focus_trims_long_text_to_the_matching_lines():
    filler = " ".join(f"Unrelated sentence number {i} about hosting." for i in range(30))
    text = f"{filler} Refunds are issued within 14 days of cancellation. {filler}"

    focused = rag.focus(text, "How many days until a refund is issued?", limit=200)

    assert "Refunds are issued within 14 days of cancellation." in focused
    assert len(focused) < len(text) / 4


def test_unsupported_figures_flags_a_number_missing_from_the_passages():
    passages = [passage("The Pro plan costs $49 per month with 20 seats.")]
    assert rag.unsupported_figures("The Pro plan costs $59 per month [1].", "price?", passages) == ["59"]


def test_unsupported_figures_ignores_numbers_the_passages_or_question_contain():
    passages = [passage("The Pro plan costs $49 per month with 20 seats. Uptime is 99.9%.")]
    assert rag.unsupported_figures("It costs $49 for 20 seats [1], with 99.9% uptime.", "q", passages) == []
    assert rag.unsupported_figures("Yes, 30 days is fine [1].", "Is 30 days fine?", passages) == []


def test_unsupported_figures_ignores_citation_markers_and_refusals():
    passages = [passage("Pro costs $49.")]
    assert rag.unsupported_figures("Pro costs $49 [1, 12].", "q", passages) == []
    assert rag.unsupported_figures(rag.NOT_FOUND, "q", passages) == []


def test_best_lines_returns_exact_lines_from_the_documents():
    text = "Refunds are issued within 14 days of cancellation.\nShort.\nHosting is provided in the EU region."
    lines = rag.best_lines("How many days for a refund?", [passage(text)])
    assert [line for line, _ in lines] == ["Refunds are issued within 14 days of cancellation."]
    assert lines[0][1].source == "a.txt"


def test_best_lines_is_empty_when_nothing_overlaps():
    assert rag.best_lines("football scores", [passage("Refunds are issued within 14 days.")]) == []


def test_clean_drops_a_refusal_line_that_follows_a_real_answer():
    answer = f"Staff receive twenty days [1]. {rag.NOT_FOUND}"
    assert rag.clean(answer) == "Staff receive twenty days [1]."
    assert not rag.is_refusal(answer)


def test_clean_keeps_a_plain_refusal_and_plain_answers():
    assert rag.clean(f"  {rag.NOT_FOUND} ") == rag.NOT_FOUND
    assert rag.is_refusal(rag.NOT_FOUND)
    assert rag.clean("Twenty days [1].") == "Twenty days [1]."


def test_a_refusal_followed_by_text_is_still_a_refusal():
    assert rag.is_refusal(f"{rag.NOT_FOUND} Sorry.")
    assert rag.cited(f"{rag.NOT_FOUND} [1]", [passage("t")]) == []


# --- dates ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "The policy renews on 14 January 2027.",
    "The policy renews on January 14, 2027.",
    "The policy renews on 2027-01-14.",
    "The policy renews on 14th of Jan. 2027.",
])
def test_find_dates_reads_common_formats(text):
    found = facts.find_dates(text)
    assert [d for d, _ in found] == [date(2027, 1, 14)]
    assert found[0][1].startswith("The policy renews on")


@pytest.mark.parametrize("text", ["31 February 2027", "2027-13-01", "14 January 1850", "Call 555 2027 now"])
def test_find_dates_ignores_invalid_dates(text):
    assert facts.find_dates(text) == []


def test_upcoming_lists_dates_in_the_window_soonest_first(project):
    project.add_bytes("policy.txt", (b"The policy renews on 14 January 2027. The contract ends on 2027-02-01. "
                                     b"An old claim was filed on 3 March 2020. Review in 2030-05-05."))

    soon = project.upcoming(today=date(2027, 1, 1))
    assert [d for d, _ in soon] == [date(2027, 1, 14), date(2027, 2, 1)]
    assert "renews" in soon[0][1].sentence and soon[0][1].source == "policy.txt"
    assert [d for d, _ in project.upcoming(today=date(2027, 1, 1), days=20)] == [date(2027, 1, 14)]
    assert project.upcoming(today=date(2027, 3, 1)) == []


def test_dates_of_another_project_are_not_listed(vault):
    a, b = vault.create_project("A"), vault.create_project("B")
    a.add_bytes("policy.txt", b"The policy renews on 14 January 2027.")
    assert b.upcoming(today=date(2027, 1, 1)) == []


# --- embedding cache ------------------------------------------------------------------------------

def test_cached_embedder_embeds_the_same_text_once(vault):
    calls = []

    def counting(texts):
        calls.append(list(texts))
        return FakeEmbedder()(texts)

    cached = CachedEmbedder(counting, vault.db)
    first = cached(["annual leave", "expense claims"])
    second = cached(["annual leave", "travel"])

    assert calls == [["annual leave", "expense claims"], ["travel"]]
    assert second[0] == first[0]


def test_cached_embedder_does_not_cache_questions(vault):
    calls = []
    cached = CachedEmbedder(lambda texts: calls.append(texts) or FakeEmbedder()(texts), vault.db)
    cached.query("annual leave")
    cached.query("annual leave")
    assert len(calls) == 2


# --- the web --------------------------------------------------------------------------------------

PAGE = (b"<html><head><title>Leave rules</title></head><body><main><h1>Leave</h1>"
        b"<p>Staff receive twenty five days of annual leave per year in the Netherlands.</p></main></body></html>")


class FakeSearch:
    name = "Fake"

    def __init__(self):
        self.queries = []

    def search(self, query, limit):
        self.queries.append(query)
        return [web.SearchResult("Leave rules", "https://www.example.test/leave", "snippet"),
                web.SearchResult("Broken", "https://broken.test/x", "")]


@pytest.fixture
def online(project, monkeypatch):
    pages = {"https://www.example.test/leave": web.WebPage("Leave rules", "https://www.example.test/leave", PAGE)}
    monkeypatch.setattr(web, "fetch", lambda result: pages.get(result.url))
    project.update_settings(allow_web=True)
    return project


def test_web_passages_carry_their_origin_and_address(online):
    provider = FakeSearch()
    found = online.web_passages("annual leave days", "How many days of annual leave per year?", provider)

    assert provider.queries == ["annual leave days"]
    assert len(found) == 1
    assert found[0].origin == "web" and found[0].url == "https://www.example.test/leave"
    assert found[0].source == "example.test" and "twenty five days" in found[0].text
    assert online.documents() == []   # web text is not kept


def test_web_passages_need_the_project_to_allow_the_web(project):
    assert project.allow_web is False
    with pytest.raises(PermissionError, match="Web lookup is off"):
        project.web_passages("q", "q", FakeSearch())


def test_web_passages_unrelated_to_the_question_are_dropped(online):
    assert online.web_passages("leave", "completely different cheese topic", FakeSearch()) == []


def test_web_passages_are_numbered_after_the_documents_own(online, llm):
    online.add_bytes("leave.txt", b"Annual leave policy: staff receive twenty days of annual leave per year.")
    question = "How many days of annual leave per year?"
    extra = online.web_passages("annual leave days", question, FakeSearch())

    passages, tokens = online.ask_stream(question, extra=extra)
    "".join(tokens)

    assert [p.origin for p in passages] == ["document", "web"]
    assert [p.number for p in passages] == [1, 2]
    assert "[2] (example.test, Leave rules, from the web)" in llm.prompts[0]


def test_web_passages_alone_are_enough_to_ask_the_model(online, llm):
    extra = online.web_passages("annual leave days", "How many days of annual leave per year?", FakeSearch())
    answer = online.ask("How many days of annual leave per year?", extra=extra)
    assert [p.url for p in answer.retrieved] == ["https://www.example.test/leave"]
    assert llm.prompts


class SummarySearch(FakeSearch):
    """Like Wikipedia: the result carries the article's opening summary, which the page repeats."""

    def search(self, query, limit):
        self.queries.append(query)
        return [web.SearchResult("Leave rules", "https://www.example.test/leave",
                                 "Staff receive twenty five days of annual leave per year in the Netherlands. [ 12 ]\n"
                                 "Leave is booked through the staff portal at least two weeks ahead. [citation needed]")]


def test_web_summary_is_one_passage_and_the_page_does_not_repeat_it(online):
    found = online.web_passages("annual leave days", "How many days of annual leave per year?", SummarySearch())

    assert len(found) == 1                       # the page's own passage repeated the summary
    assert "two weeks ahead" in found[0].text    # the whole summary, not one paragraph
    assert "[ 12 ]" not in found[0].text and "citation needed" not in found[0].text


def test_web_summary_is_cut_at_a_sentence_and_reference_marks_go():
    assert web.clean_text("France won in 2018 [ 79 ] and [a] again [note 3].") == "France won in 2018 and again."
    text = web.summary("First sentence here. " * 100, limit=100)
    assert len(text) <= 100 and text.endswith(".")


def test_web_passages_are_read_whole_but_documents_are_trimmed():
    long = "Opening line about the topic. " + "Filler sentence with nothing useful. " * 30 + "Argentina won the final."
    assert 450 < len(long) < rag.WEB_FOCUS
    web_prompt = rag.build_prompt("Who won?", [rag.Passage(1, long, "a", "", 0.9, "web", "https://x.test")])
    assert web_prompt.count("Filler sentence") == 30
    document_prompt = rag.build_prompt("Who won?", [rag.Passage(1, long, "a", "", 0.9)])
    assert document_prompt.count("Filler sentence") < 30


def test_suggest_query_strips_personal_pronouns():
    assert web.suggest_query("How many days of my annual leave do I get?") == "How many days of annual leave do get"
    assert web.suggest_query("What is our refund policy?") == "What is refund policy"


# --- hardware -------------------------------------------------------------------------------------

@pytest.mark.parametrize("memory_gb, model", [(4, "gemma3:1b"), (8, "gemma3:4b"), (16, "gemma3:4b"), (32, "gemma3:12b")])
def test_recommend_picks_a_model_that_fits(memory_gb, model):
    assert hardware.recommend(memory_gb).model == model


def test_default_provider_follows_the_environment(monkeypatch):
    monkeypatch.delenv("KV_SEARXNG_URL", raising=False)
    monkeypatch.delenv("KV_BRAVE_API_KEY", raising=False)
    assert isinstance(web.default_provider(), web.Wikipedia)

    monkeypatch.setenv("KV_BRAVE_API_KEY", "test-key")
    assert isinstance(web.default_provider(), web.Brave)

    monkeypatch.setenv("KV_SEARXNG_URL", "http://searx.test")
    assert isinstance(web.default_provider(), web.SearXNG)
