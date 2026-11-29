from functools import lru_cache

from langchain_ollama import OllamaLLM
from vector_store import create_retriever


@lru_cache(maxsize=1)
def create_ai_model() -> OllamaLLM:
    model = OllamaLLM(
        model="llama3.2"
    )

    return model

@lru_cache(maxsize=1)
def get_retriever():
    """Load the embedding model and vector store once per session, not once per question."""
    return create_retriever()


def ask_knowledge_vault(question: str) -> tuple[str, list[str]]:
    """Answer a question from the stored documents. Returns the answer and the source filenames."""
    model = create_ai_model()

    retriever = get_retriever()

    documents = retriever.invoke(question)

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    prompt = f"""
You are a helpful AI assistant.

Answer the question using only the provided context.

Context:
{context}

Question:
{question}

Answer:
"""

    response = model.invoke(prompt)

    sources = sorted({document.metadata.get("source", "unknown") for document in documents})

    return response, sources