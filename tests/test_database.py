import sqlite3

from app.database import create_database


def test_database_creation():
    create_database()

    connection = sqlite3.connect("knowledge_vault.db")
    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT name FROM sqlite_master 
        WHERE type='table' AND name='documents'
        """
    )

    result = cursor.fetchone()

    assert result is not None

    connection.close()