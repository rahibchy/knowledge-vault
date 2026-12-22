"""Question papers: "answer all the questions" works through a test's numbered questions one at a time."""

import pytest

from knowledge_vault import loaders, rag

PAPER = """APTITUDE TEST
1. This test has two sections. Read every question carefully.
2. Every question has five options, (A) to (E). Choose the one best answer.
3. Calculators are not allowed.
NUMERIC ABILITY QUESTIONS 1–3 Directions for questions 1 to 3: Solve each problem and choose the best answer.
1. What is 12 multiplied by 3?
(A) 15 (B) 24 (C) 36 (D) 48 (E) 312
2. A shirt costs Tk 300 after a 25% discount. What was the price before the discount?
(A) Tk 225 (B) Tk 325 (C) Tk 375 (D) Tk 400 (E) Tk 1,200
3. How many minutes are there in 2.5 hours?
(A) 25 (B) 125 (C) 150 (D) 250 (E) 300
ENGLISH QUESTIONS 4–5 Directions for questions 4 to 5: Choose the word that best completes the sentence.
4. The report was so ______ that nobody could follow it.
(A) clear (B) confusing (C) short (D) useful (E) neat
5. Which figure comes next in the series?
END OF TEST"""

CONTRACT = """1. Rent. The monthly rent is $1,150.00, due on the 1st.
2. Deposit. The tenant pays a deposit of $1,725.00.
3. Late fees. Rent paid after the 5th incurs a fee.
4. Pets. No pets without written consent."""


# --- which requests are about a paper ---------------------------------------------------------------

@pytest.mark.parametrize("question, numbers", [
    ("Answer all the questions", []),
    ("All the questions", []),
    ("Answer all the questions in the document", []),
    ("Solve question 12", [12]),
    ("answer questions 3 to 5 and 9", [3, 4, 5, 9]),
    ("What is the answer to q7?", [7]),
    ("Answer the first 10 questions", list(range(1, 11))),
    ("Answer the last 5 questions", []),  # which ones depends on the paper
    ("Answer all the quesions", []),     # typos still count
    ("anwser all qestions", []),
    ("solve qustion 4", [4]),
    ("Answer the test", []),
    ("Solve all the MCQs", []),
])
def test_requests_to_answer_a_papers_questions(question, numbers):
    assert rag.paper_task(question) == numbers


@pytest.mark.parametrize("question", [
    "How do I answer the security questions on the form?", "What is the answer to my tax question?",
    "Who answers questions about my bill?", "How much is the late fee if I pay rent 10 days late?",
    "Summarize the refund policy", "Do I need to complete the questionnaire?",
    "Who answered the questions about my bill?", "Is that answer questionable?", "Do these questions apply to me?",
])
def test_other_questions_are_not_about_a_paper(question):
    assert rag.paper_task(question) is None


# --- splitting a paper into its questions ------------------------------------------------------------

def test_a_paper_is_split_into_its_questions_after_its_numbered_instructions():
    questions = rag.paper_questions(PAPER)
    assert [q.number for q in questions] == [1, 2, 3, 4, 5]
    assert questions[0].text.startswith("What is 12 multiplied by 3?")
    assert questions[1].options["C"] == "Tk 375"
    assert "ENGLISH QUESTIONS" not in questions[2].text and "Directions" not in questions[2].text


def test_each_question_carries_the_directions_for_its_group():
    questions = rag.paper_questions(PAPER)
    assert questions[0].directions.startswith("Directions for questions 1 to 3: Solve each problem")
    assert questions[3].directions.startswith("Directions for questions 4 to 5: Choose the word")
    assert "Directions for questions 1 to 3" in rag.solve_prompt(questions[2])


def test_a_question_made_of_pictures_is_recognised():
    questions = rag.paper_questions(PAPER)
    assert questions[4].is_picture and "END OF TEST" not in questions[4].text
    assert not questions[0].is_picture


def test_numbered_clauses_of_a_contract_are_not_a_paper():
    assert rag.paper_questions(CONTRACT) == []


@pytest.mark.parametrize("working, letter", [
    ("12 x 3 = 36.\nAnswer: (C)", "C"),
    ("So the price was 400.\n\n**Answer: D**", "D"),
    ("To answer a question like this, divide. The answer is (C).", "C"),
    ("It could be B or C.", None),
    ("Answer: (F)", None),
])
def test_the_chosen_letter_is_read_from_the_working(working, letter):
    item = rag.paper_questions(PAPER)[0]
    assert rag.read_choice(working, item) == letter


# --- PDF text ------------------------------------------------------------------------------------------

def test_letter_spaced_headings_and_running_headers_are_cleaned_up():
    pages = ["R E C R U I T M E N T  T E S T Associate Test\n1. First question?",
             "S E T  A Associate Test Page 2 of 3\n2. Second question?",
             "S E T  A Associate Test Page 3 of 3\n3. Third question?"]
    cleaned = loaders._without_running_header([loaders._unspace(p) for p in pages])
    assert cleaned[0].startswith("RECRUITMENT TEST Associate Test")
    assert cleaned[1] == "2. Second question?" and cleaned[2] == "3. Third question?"


# --- in a project --------------------------------------------------------------------------------------

def test_the_project_finds_the_paper_and_the_questions_asked_for(project):
    project.add_bytes("lease.txt", CONTRACT.encode())
    project.add_bytes("aptitude-test.txt", PAPER.encode())
    paper = project.question_paper("Answer all the questions")
    assert paper.document.filename == "aptitude-test.txt" and len(paper.questions) == 5
    assert [q.number for q in project.question_paper("Answer the last 2 questions").questions] == [4, 5]
    assert [q.number for q in project.question_paper("Answer the first 2 questions").questions] == [1, 2]
    some = project.question_paper("Answer questions 2 and 7")
    assert [q.number for q in some.questions] == [2] and some.missing == [7]
    assert project.question_paper("How much is the deposit?") is None


def test_no_paper_means_the_question_is_answered_as_usual(project):
    project.add_bytes("lease.txt", CONTRACT.encode())
    assert project.question_paper("Answer all the questions") is None


def test_a_question_is_solved_on_its_own_with_its_own_instructions(project, llm):
    project.add_bytes("aptitude-test.txt", PAPER.encode())
    item = project.question_paper("Solve question 1").questions[0]
    list(project.solve_stream(item, llm))
    assert "Question 1:\nWhat is 12 multiplied by 3?" in llm.prompts[-1]
    assert "Question 2" not in llm.prompts[-1]
    assert llm.systems[-1] == rag.SOLVE_SYSTEM
