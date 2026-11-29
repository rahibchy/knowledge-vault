from cli import show_menu
from database import create_database
from document_service import import_document
from ai_assistant import ask_knowledge_vault
from document_display import show_documents
from chat import start_chat


def main() -> None:
    create_database()
    while True:
        choice = show_menu()

        if choice == "1":
            file_path = input("\nEnter the path to your document: ")
            import_document(file_path)

        elif choice == "2":
            start_chat()

        elif choice == "3":
            show_documents()

        elif choice == "4":
            print("\nGoodbye!")
            break

        else:
            print("\nInvalid option. Please try again.")


if __name__ == "__main__":
    main()