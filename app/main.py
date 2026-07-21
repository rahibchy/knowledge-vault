from datetime import datetime
from pathlib import Path

from database import create_database, save_document
from document_loader import load_document
from models import Document


def main() -> None:
    create_database()

    file_path = Path("documents/test.txt")

    content = load_document(file_path)

    document = Document(
        id=None,
        filename=file_path.name,
        filepath=str(file_path),
        content=content,
        created_at=datetime.now(),
    )

    save_document(document)

    print("Document saved successfully!")


if __name__ == "__main__":
    main()