from langchain_ollama import OllamaLLM


def create_ai_model() -> OllamaLLM:
    model = OllamaLLM(
        model="llama3.2"
    )

    return model