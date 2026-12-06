import hashlib
from datetime import datetime
from pathlib import Path

from database import document_exists, save_document
from document_loader import full_text, load_document
from models import Document
from vector_store import add_document_to_vector_store, delete_document_from_vector_store


def hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def import_document(file_path: str) -> bool:
    """Import a file. Returns True if it was added, False if it was skipped or failed."""
    path = Path(file_path.strip().strip('"')).expanduser().resolve()

    if not path.is_file():
        print("\nFile not found.")
        return False

    content_hash = hash_file(path)

    if document_exists(content_hash):
        print("\nThis document is already in the vault.")
        return False

    document_id = content_hash[:16]

    try:
        sections = load_document(path)

        # Index first, record second: if indexing fails nothing is recorded, so the import can simply be retried.
        add_document_to_vector_store(sections, document_id, source=path.name)

        try:
            save_document(
                Document(
                    id=None,
                    filename=path.name,
                    filepath=str(path),
                    content=full_text(sections),
                    created_at=datetime.now(),
                    content_hash=content_hash,
                )
            )
        except Exception:
            delete_document_from_vector_store(document_id)  # don't leave chunks the database doesn't know about
            raise

        print("\nDocument imported successfully!")
        return True

    except Exception as error:
        print("\nFailed to import document.")
        print(f"Error: {error}")
        return False
