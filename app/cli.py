def show_menu() -> str:
    print("\n" + "=" * 40)
    print("        Knowledge Vault AI")
    print("=" * 40)
    print("1. Add document")
    print("2. Ask AI")
    print("3. List documents")
    print("4. Exit")

    return input("\nChoose an option: ")
