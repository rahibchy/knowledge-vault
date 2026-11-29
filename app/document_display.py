from database import get_all_documents


def show_documents() -> None:
    documents = get_all_documents()

    if not documents:
        print("\nNo documents found.")
        return

    print("\nStored Documents:")
    print("-" * 40)

    for index, document in enumerate(documents, start=1):
        filename, filepath, created_at = document

        print(f"\n{index}. {filename}")
        print(f"Location: {filepath}")
        print(f"Added: {created_at}")