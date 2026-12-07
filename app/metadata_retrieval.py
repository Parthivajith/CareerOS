
import sqlite3
import json
import requests
import math


def cosine_similarity(a, b):

    dot = sum(x * y for x, y in zip(a, b))

    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))

    if mag_a == 0 or mag_b == 0:
        return 0.0

    return dot / (mag_a * mag_b)


def retrieve_documents(query, section=None, k=3):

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

    connection = sqlite3.connect("data/careeros_vectors.db")
    cursor = connection.cursor()

    if section:
        cursor.execute(
            """
            SELECT id, content, section, page, embedding
            FROM documents
            WHERE section = ?
            """,
            (section,)
        )
    else:
        cursor.execute(
            """
            SELECT id, content, section, page, embedding
            FROM documents
            """
        )

    documents = cursor.fetchall()
    connection.close()

    results = []

    for row in documents:

        embedding = json.loads(row[4])

        score = cosine_similarity(
            query_embedding,
            embedding
        )

        results.append({
            "id": row[0],
            "content": row[1],
            "section": row[2],
            "page": row[3],
            "score": score
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:k]


# Test 1: Search only Projects
results = retrieve_documents(
    "Which backend projects have I developed?",
    section="Projects",
    k=3
)

print("\nProject retrieval results:")

for result in results:
    print(result)


# Test 2: Search only Education
results = retrieve_documents(
    "What is my educational qualification?",
    section="Education",
    k=3
)

print("\nEducation retrieval results:")

for result in results:
    print(result)
