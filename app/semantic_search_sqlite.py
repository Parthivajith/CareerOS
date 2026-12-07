import sqlite3
import json
import requests
import math

# 1. Generate an embedding for the user's question
query = "Which projects demonstrate backend engineering skills using server-side frameworks, databases, Django, Spring Boot or MySQL?"
response = requests.post(
    "http://localhost:11434/api/embeddings",
    json={
        "model": "nomic-embed-text",
        "prompt": "search_query: " + query
    },
    timeout=120
)

response.raise_for_status()

query_embedding = response.json()["embedding"]


# 2. Define cosine similarity
def cosine_similarity(vector_a, vector_b):

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


# 3. Retrieve stored documents from SQLite
connection = sqlite3.connect("data/careeros_vectors.db")
cursor = connection.cursor()

cursor.execute("""
    SELECT id, content, section, page, embedding
    FROM documents
""")

documents = cursor.fetchall()

connection.close()


# 4. Compare the query against every document
results = []

for row in documents:

    document_id = row[0]
    content = row[1]
    section = row[2]
    page = row[3]

    document_embedding = json.loads(row[4])

    score = cosine_similarity(
        query_embedding,
        document_embedding
    )

    results.append({
        "id": document_id,
        "content": content,
        "section": section,
        "page": page,
        "score": score
    })


# 5. Sort documents by similarity
results.sort(
    key=lambda item: item["score"],
    reverse=True
)


# 6. Display the top 3 results
print("\nMost relevant resume information:\n")

for result in results:

    print("ID:", result["id"])
    print("Section:", result["section"])
    print("Page:", result["page"])
    print("Similarity:", round(result["score"], 4))
    print("Content:", result["content"])
    print("-" * 60)