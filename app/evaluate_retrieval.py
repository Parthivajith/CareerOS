
import sqlite3
import json
import requests
import math


# 1. Our evaluation dataset
test_cases = [
    {
        "query": "Which backend projects have I developed?",
        "relevant_ids": ["project_1", "project_2"]
    },
    {
        "query": "What is my educational qualification?",
        "relevant_ids": ["education_1"]
    },
    {
        "query": "Have I worked with AWS?",
        "relevant_ids": []
    }
]


# 2. Cosine similarity function
def cosine_similarity(a, b):

    dot_product = sum(x * y for x, y in zip(a, b))

    magnitude_a = math.sqrt(sum(x * x for x in a))
    magnitude_b = math.sqrt(sum(x * x for x in b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


# 3. Load stored documents
connection = sqlite3.connect("data/careeros_vectors.db")
cursor = connection.cursor()

cursor.execute("SELECT id, content, embedding FROM documents")
documents = cursor.fetchall()

connection.close()


# 4. Evaluate each query
K = 3

for test in test_cases:

    query = test["query"]
    relevant_ids = set(test["relevant_ids"])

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

    ranked_results = []

    for document in documents:

        document_id = document[0]
        content = document[1]
        embedding = json.loads(document[2])

        score = cosine_similarity(query_embedding, embedding)

        ranked_results.append({
            "id": document_id,
            "content": content,
            "score": score
        })

    ranked_results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    top_results = ranked_results[:K]

    retrieved_ids = {
        result["id"] for result in top_results
    }

    relevant_retrieved = retrieved_ids.intersection(relevant_ids)

    # Precision@K
    precision = len(relevant_retrieved) / K

    # Recall@K
    if len(relevant_ids) > 0:
        recall = len(relevant_retrieved) / len(relevant_ids)
    else:
        recall = None

    print("\nQuestion:", query)
    print("Retrieved:", [r["id"] for r in top_results])
    print("Relevant:", list(relevant_ids))
    print("Precision@3:", round(precision, 3))

    if recall is not None:
        print("Recall@3:", round(recall, 3))
    else:
        print("Recall@3: N/A (no relevant documents in dataset)")

    print("-" * 60)
