import sqlite3
import json

connection = sqlite3.connect("data/careeros_vectors.db")
cursor = connection.cursor()

cursor.execute("SELECT id, section, page, embedding FROM documents")

for row in cursor.fetchall():
    print("ID:", row[0])
    print("Section:", row[1])
    print("Page:", row[2])

    embedding = json.loads(row[3])
    print("Embedding dimensions:", len(embedding))
    print()

connection.close()