from langchain_ollama import OllamaLLM
from vector_store import create_retriever

def create_ai_model() -> OllamaLLM:
    model = OllamaLLM(
        model="llama3.2"
    )

    return model

def ask_knowledge_vault(question: str) -> str:
    model = create_ai_model()

    retriever = create_retriever()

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

    return response