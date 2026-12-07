
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document


# 1. Initialise the embedding model

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# 2. Prepare documents

documents = [
    Document(
        page_content="Developed a Hospital Management System using React, Django and MySQL.",
        metadata={
            "source": "resume.pdf",
            "section": "Projects",
            "page": 2
        }
    ),

    Document(
        page_content="Built a Blood Donation Management System using Java Spring Boot and MySQL.",
        metadata={
            "source": "resume.pdf",
            "section": "Projects",
            "page": 3
        }
    ),

    Document(
        page_content="Completed an internship involving Flutter application development.",
        metadata={
            "source": "resume.pdf",
            "section": "Experience",
            "page": 4
        }
    ),

    Document(
        page_content="Completed B.Tech in Computer Science and Engineering.",
        metadata={
            "source": "resume.pdf",
            "section": "Education",
            "page": 1
        }
    )
]


# 3. Create the vector database

vector_store = Chroma(
    collection_name="careeros_resumes",
    embedding_function=embeddings,
    persist_directory="./data/chroma_db"
)


# 4. Add documents to the database

vector_store.add_documents(
    documents=documents,
    ids=["project_1", "project_2", "experience_1", "education_1"]
)


# 5. Search the database

query = "Which software projects have I developed?"

results = vector_store.similarity_search(
    query,
    k=2
)


# 6. Display retrieved documents

print("\nRetrieved documents:\n")

for document in results:

    print("Content:", document.page_content)
    print("Metadata:", document.metadata)
    print("--------------------------")
