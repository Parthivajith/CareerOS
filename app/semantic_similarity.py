
import requests
import math

url = "http://localhost:11434/api/embeddings"
model = "nomic-embed-text"


# Function to generate an embedding
def get_embedding(text):

    response = requests.post(
        url,
        json={
            "model": model,
            "prompt": text
        },
        timeout=120
    )

    response.raise_for_status()

    return response.json()["embedding"]


# Function to calculate cosine similarity
def cosine_similarity(a, b):

    dot_product = sum(x * y for x, y in zip(a, b))

    magnitude_a = math.sqrt(sum(x * x for x in a))
    magnitude_b = math.sqrt(sum(y * y for y in b))

    return dot_product / (magnitude_a * magnitude_b)


# Resume chunks
resume_chunks = [
    "Developed a Hospital Management System using React, Django and MySQL.",
    "Built a Blood Donation Management System using Java Spring Boot.",
    "Completed a Flutter development internship.",
    "Played football regularly during college."
]


# User query
query = "Which web applications have I developed?"


# Generate vectors
chunk_embeddings = [
    get_embedding(chunk)
    for chunk in resume_chunks
]

query_embedding = get_embedding(query)


# Compare query against every chunk
results = []

for chunk, embedding in zip(resume_chunks, chunk_embeddings):

    score = cosine_similarity(query_embedding, embedding)

    results.append((score, chunk))


# Sort by similarity, highest first
results.sort(reverse=True)


# Display results
for score, chunk in results:

    print(f"\nSimilarity: {score:.4f}")
    print("Chunk:", chunk)
