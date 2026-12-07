import sqlite3
import json
import requests

# 1. Connect to the SQLite database
connection = sqlite3.connect("data/careeros_vectors.db")
cursor = connection.cursor()

# 2. Sample resume chunks
documents = [
    {
        "id": "project_1",
        "content": "Developed a Hospital Management System using React, Django and MySQL.",
        "section": "Projects",
        "page": 2
    },
    {
        "id": "project_2",
        "content": "Built a Blood Donation Management System using Java Spring Boot and MySQL.",
        "section": "Projects",
        "page": 3
    },
    {
        "id": "experience_1",
        "content": "Completed an internship involving Flutter application development.",
        "section": "Experience",
        "page": 4
    },
    {
        "id": "education_1",
        "content": "Completed B.Tech in Computer Science and Engineering.",
        "section": "Education",
        "page": 1
    }
]

# 3. Ollama embedding configuration
embedding_url = "http://localhost:11434/api/embeddings"
embedding_model = "nomic-embed-text"

# 4. Generate and store embeddings
for document in documents:

    response = requests.post(
        embedding_url,
        json={
            "model": embedding_model,
            "prompt": "search_document: " + document["content"]
        },
        timeout=120
    )

    response.raise_for_status()

    embedding = response.json()["embedding"]

    # Convert the Python list into JSON text for SQLite storage
    embedding_json = json.dumps(embedding)

    # Insert the document, or replace it if its ID already exists
    cursor.execute("""
        INSERT OR REPLACE INTO documents
        (id, content, section, page, embedding)
        VALUES (?, ?, ?, ?, ?)
    """, (
        document["id"],
        document["content"],
        document["section"],
        document["page"],
        embedding_json
    ))

    print(
        f"Stored: {document['id']} "
        f"| Embedding dimensions: {len(embedding)}"
    )

# 5. Save all database changes
connection.commit()

# 6. Close the connection
connection.close()

print("\nAll documents stored successfully!")