from dataclasses import dataclass
from datetime import datetime


@dataclass
class Document:
    id: int | None
    filename: str
    filepath: str
    content: str
    created_at: datetime
    content_hash: str | None = None
