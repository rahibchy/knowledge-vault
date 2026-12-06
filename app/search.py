
from database import connect


def search_documents(query: str) -> list[tuple]:
    connection = connect()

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