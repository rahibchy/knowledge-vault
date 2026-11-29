from datetime import datetime
from pathlib import Path

from database import document_exists, save_document
from document_loader import load_document
from models import Document
from vector_store import add_documents_to_vector_store

def import_document(file_path: str) -> None:
    path = Path(file_path)

    if not path.exists():
        print("\nFile not found.")
        return

    if document_exists(str(path)):
        print("\nThis document is already in the vault.")
        return

    try:
        content = load_document(path)

        document = Document(
            id=None,
            filename=path.name,
            filepath=str(path),
            content=content,
            created_at=datetime.now(),
        )

        save_document(document)

        add_documents_to_vector_store([content], [path.name])

        from ai_assistant import get_retriever   # refresh the cached retriever so new chunks are searchable
        get_retriever.cache_clear()

        print("\nDocument imported successfully!")

    except Exception as error:
        print("\nFailed to import document.")
        print(f"Error: {error}")