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

        answer = ask_knowledge_vault(question)

        print("\nAI:")
        print(answer.text)

        if answer.cited:
            print("\nSources:")
            for passage in answer.cited:
                print(f"  [{passage.number}] {passage.label}")
        elif answer.retrieved:
            # The model answered without citing; show what it was given, without calling it a source.
            print("\nRetrieved context (not cited): " + ", ".join(sorted({p.label for p in answer.retrieved})))