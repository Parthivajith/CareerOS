
import sqlite3


# 1. Connect to our existing database
connection = sqlite3.connect("data/careeros_vectors.db")

cursor = connection.cursor()


# 2. Create a full-text search table
cursor.execute("""
    CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts
    USING fts5(
        id,
        content,
        section
    )
""")


# 3. Populate the search index
cursor.execute("SELECT id, content, section FROM documents")

documents = cursor.fetchall()

cursor.execute("DELETE FROM documents_fts")

cursor.executemany("""
    INSERT INTO documents_fts (id, content, section)
    VALUES (?, ?, ?)
""", documents)

connection.commit()


# 4. Search using keywords
query = "AWS"

cursor.execute("""
    SELECT id, content, section
    FROM documents_fts
    WHERE documents_fts MATCH ?
    ORDER BY rank
""", (query,))

results = cursor.fetchall()


# 5. Display results
print("\nKeyword search results:\n")

for result in results:

    print("ID:", result[0])
    print("Content:", result[1])
    print("Section:", result[2])
    print("-" * 50)


connection.close()
