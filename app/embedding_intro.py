
import requests

# 1. Ollama embedding API
url = "http://localhost:11434/api/embeddings"


# 2. Load the embedding model through Ollama
model = "nomic-embed-text"


# 3. Define sample sentences
sentences = [
    "I developed a Hospital Management System using React and Django.",
    "I built a web application for managing hospital operations.",
    "I enjoy playing football.",
    "I developed a Blood Donation Management System using Java."
]


# 4. Generate embeddings
embeddings = []

for sentence in sentences:

    response = requests.post(
        url,
        json={
            "model": model,
            "prompt": sentence
        },
        timeout=120
    )

    response.raise_for_status()

    embedding = response.json()["embedding"]

    embeddings.append(embedding)


# 5. Inspect embeddings
print("Number of embeddings:", len(embeddings))

print("Dimensions:", len(embeddings[0]))

for index, embedding in enumerate(embeddings):

    print(f"\nSentence {index + 1}:")
    print(sentences[index])

    print("First 10 vector values:")
    print(embedding[:10])
