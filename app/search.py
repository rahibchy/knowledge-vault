import sqlite3

from database import DATABASE_NAME


def search_documents(query: str) -> list[tuple]:
    connection = sqlite3.connect(DATABASE_NAME)

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT filename, content
        FROM documents
        WHERE content LIKE ?
        """,
        (f"%{query}%",),
    )

    results = cursor.fetchall()

    connection.close()

    return results