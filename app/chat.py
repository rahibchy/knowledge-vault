from ai_assistant import ask_knowledge_vault


def start_chat() -> None:
    print("\n" + "=" * 40)
    print("        Knowledge Vault Chat")
    print("=" * 40)

    while True:
        question = input("\nAsk a question (type 'exit' to return): ")

        if question.lower() == "exit":
            print("Leaving chat...")
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        answer, sources = ask_knowledge_vault(question)

        print("\nAI:")
        print(answer)
        if sources:
            print("\nSources: " + ", ".join(sources))