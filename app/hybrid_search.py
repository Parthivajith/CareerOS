
import json
import math
import re
import sqlite3
from pathlib import Path

import requests


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "data" / "careeros_vectors.db"

OLLAMA_URL = "http://localhost:11434/api/embeddings"

EMBEDDING_MODEL = "nomic-embed-text"

RRF_CONSTANT = 60


# --------------------------------------------------
# 2. GENERATE QUERY EMBEDDING
# --------------------------------------------------

def generate_query_embedding(query):

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": EMBEDDING_MODEL,
            "prompt": f"search_query: {query}"
        },
        timeout=120
    )

    response.raise_for_status()

    return response.json()["embedding"]


# --------------------------------------------------
# 3. COSINE SIMILARITY
# --------------------------------------------------

def cosine_similarity(vector_a, vector_b):

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = math.sqrt(sum(a * a for a in vector_a))

    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


# --------------------------------------------------
# 4. SEMANTIC SEARCH
# --------------------------------------------------

def semantic_search(query, documents, k=10):

    if not documents:
        return []

    query_embedding = generate_query_embedding(query)

    results = []

    for document in documents:

        document_embedding = json.loads(
            document["embedding"]
        )

        similarity = cosine_similarity(
            query_embedding,
            document_embedding
        )

        results.append({
            "id": document["id"],
            "similarity": similarity
        })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:k]


# --------------------------------------------------
# 5. KEYWORD SEARCH USING SQLITE FTS5
# --------------------------------------------------

def keyword_search(query, connection, k=10, section=None):

    # Extract useful words from the query.
    words = re.findall(r"[A-Za-z0-9_+#.-]+", query)

    stopwords = {
        "which", "what", "where", "when",
        "have", "has", "had", "the", "a",
        "an", "i", "my", "is", "are",
        "do", "does", "did", "and", "or",
        "in", "on", "of", "to", "for",
        "with", "me"
    }

    keywords = [
        word for word in words
        if word.lower() not in stopwords
    ]

    if not keywords:
        return []

    # Quote individual terms to avoid FTS5 syntax issues.
    fts_query = " OR ".join(
        '"' + word.replace('"', '""') + '"'
        for word in keywords
    )

    sql = """
        SELECT id
        FROM documents_fts
        WHERE documents_fts MATCH ?
    """

    parameters = [fts_query]

    if section is not None:

        sql += " AND section = ?"

        parameters.append(section)

    sql += """
        ORDER BY rank
        LIMIT ?
    """

    parameters.append(k)

    cursor = connection.cursor()

    cursor.execute(sql, parameters)

    rows = cursor.fetchall()

    return [
        {"id": row["id"]}
        for row in rows
    ]


# --------------------------------------------------
# 6. HYBRID SEARCH USING RRF
# --------------------------------------------------

def hybrid_search(query, k=3, section=None):

    connection = sqlite3.connect(DB_PATH)

    connection.row_factory = sqlite3.Row

    try:

        cursor = connection.cursor()

        # Fetch all documents, including their metadata.
        cursor.execute("""
            SELECT id, content, section, page, embedding
            FROM documents
        """)

        all_documents = [
            dict(row)
            for row in cursor.fetchall()
        ]

        # Rebuild FTS5 index using all stored documents.
        cursor.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts
            USING fts5(id, content, section)
        """)

        cursor.execute("DELETE FROM documents_fts")

        cursor.executemany("""
            INSERT INTO documents_fts (id, content, section)
            VALUES (?, ?, ?)
        """, [
            (
                document["id"],
                document["content"],
                document["section"]
            )
            for document in all_documents
        ])

        connection.commit()

        # Apply metadata filtering for semantic search.
        documents = all_documents

        if section is not None:

            documents = [
                document
                for document in all_documents
                if document["section"] == section
            ]

        # Run semantic search.
        semantic_results = semantic_search(
            query,
            documents,
            k=10
        )

        # Run keyword search.
        keyword_results = keyword_search(
            query,
            connection,
            k=10,
            section=section
        )

        # --------------------------------------------------
        # Reciprocal Rank Fusion
        # --------------------------------------------------

        scores = {}

        # Add semantic ranking scores.
        for rank, result in enumerate(semantic_results, start=1):

            document_id = result["id"]

            scores[document_id] = (
                scores.get(document_id, 0)
                + 1 / (RRF_CONSTANT + rank)
            )

        # Add keyword ranking scores.
        for rank, result in enumerate(keyword_results, start=1):

            document_id = result["id"]

            scores[document_id] = (
                scores.get(document_id, 0)
                + 1 / (RRF_CONSTANT + rank)
            )

        # Create a lookup dictionary to recover full documents.
        documents_by_id = {
            document["id"]: document
            for document in documents
        }

        # Construct final results, preserving all metadata.
        final_results = []

        for document_id, score in scores.items():

            document = documents_by_id[document_id]

            final_results.append({
                "id": document["id"],
                "content": document["content"],
                "section": document["section"],
                "page": document["page"],
                "rrf_score": score
            })

        final_results.sort(
            key=lambda item: item["rrf_score"],
            reverse=True
        )

        return final_results[:k]

    finally:

        connection.close()


# --------------------------------------------------
# 7. INTERACTIVE TESTING
# --------------------------------------------------

def main():

    print("\nCareerOS Hybrid Search")
    print("----------------------")

    while True:

        query = input("\nEnter your search query (or 'exit'): ").strip()

        if query.lower() == "exit":
            print("Exiting Hybrid Search.")
            break

        if not query:
            print("Please enter a valid query.")
            continue

        section = input(
            "Filter by section (Projects / Experience / Education / all): "
        ).strip()

        if section.lower() == "all" or not section:
            section = None

        results = hybrid_search(
            query,
            k=3,
            section=section
        )

        print("\nHybrid Search Results:")
        print("----------------------")

        if not results:
            print("No matching documents found.")
            continue

        for result in results:

            print("\nID:", result["id"])

            print("Section:", result["section"])

            print("Page:", result["page"])

            print("RRF Score:", round(result["rrf_score"], 5))

            print("Content:", result["content"])

            print("-" * 50)


if __name__ == "__main__":
    main()
