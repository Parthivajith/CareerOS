
from hybrid_search import hybrid_search

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# --------------------------------------------------
# 1. INITIALIZE THE LANGUAGE MODEL
# --------------------------------------------------

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)


# --------------------------------------------------
# 2. CREATE THE PROMPT TEMPLATE
# --------------------------------------------------

prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are CareerOS, an accurate AI career assistant.

        Your task is to answer questions using the supplied resume documents.

        IMPORTANT RULES:

        1. Use only information present in the supplied context.
        2. Never invent projects, technologies, skills or experience.
        3. Carefully examine every retrieved document before answering.
        4. Distinguish frontend technologies from backend technologies.

        Technology classification examples:

        Frontend:
        React, ReactJS, Angular, Vue, HTML, CSS, Flutter.

        Backend:
        Django, Flask, FastAPI, Spring Boot, Node.js,
        Express, ASP.NET.

        Databases:
        MySQL, PostgreSQL, MongoDB, SQLite.

        5. A project can demonstrate both frontend and backend experience.
        Do not classify an entire project as frontend-only just because
        it uses a frontend technology.

        6. For example:
           - React + Django + MySQL demonstrates frontend,
             backend and database experience.
           - Java Spring Boot + MySQL demonstrates backend
             and database experience.

        7. When asked about backend development, identify projects
           containing backend frameworks or server-side technologies.

        8. Support every important claim with evidence from the context.

        9. If the context does not contain sufficient evidence,
           explicitly say that the information is unavailable.

        10. Do not contradict the supplied documents.

        RESPONSE FORMAT:

        Answer:
        Give a direct answer.

        Evidence:
        Explain which technologies and projects support the answer.

        Sources:
        Mention the section and page number of the supporting documents.
        """
    ),

    (
        "human",
        """
        Retrieved Resume Context:

        {context}

        User Question:

        {question}

        Analyze all the supplied documents and answer accurately.
        """
    )

])


# --------------------------------------------------
# 3. BUILD THE LANGCHAIN PIPELINE
# --------------------------------------------------

rag_chain = prompt | llm | StrOutputParser()


# --------------------------------------------------
# 4. BUILD CONTEXT FROM RETRIEVED DOCUMENTS
# --------------------------------------------------

def build_context(documents):

    context_parts = []

    for index, document in enumerate(documents, start=1):

        context_part = f"""
        DOCUMENT {index}

        Document ID: {document['id']}
        Section: {document['section']}
        Page: {document['page']}

        Content:
        {document['content']}
        """

        context_parts.append(context_part)

    return "\n".join(context_parts)


# --------------------------------------------------
# 5. ASK CAREEROS A QUESTION
# --------------------------------------------------

def ask_careeros(question, section=None):

    # STEP 1: Retrieve relevant documents.

    documents = hybrid_search(
        query=question,
        k=4,
        section=section
    )

    # STEP 2: Check whether documents were retrieved.

    if not documents:

        return "I could not find relevant information in your resume."

    # STEP 3: Display retrieved evidence for debugging.

    print("\n" + "=" * 55)
    print("RETRIEVED DOCUMENTS")
    print("=" * 55)

    for document in documents:

        print("\nID:", document["id"])
        print("Section:", document["section"])
        print("Page:", document["page"])
        print("RRF Score:", round(document["rrf_score"], 5))
        print("Content:", document["content"])

    print("\n" + "=" * 55)

    # STEP 4: Convert documents into context.

    context = build_context(documents)

    # STEP 5: Generate the answer.

    answer = rag_chain.invoke({
        "context": context,
        "question": question
    })

    return answer


# --------------------------------------------------
# 6. INTERACTIVE CAREEROS INTERFACE
# --------------------------------------------------

def main():

    print("\nCareerOS - Hybrid RAG Assistant")
    print("=" * 40)

    while True:

        question = input(
            "\nAsk a question (or type exit): "
        ).strip()

        if question.lower() == "exit":

            print("\nCareerOS: Goodbye!")

            break

        if not question:

            print("Please enter a valid question.")

            continue

        try:

            answer = ask_careeros(question)

            print("\n" + "=" * 55)
            print("CAREEROS ANSWER")
            print("=" * 55)

            print(answer)

            print("=" * 55)

        except requests.exceptions.RequestException as error:

            print("\nOllama connection error:", error)

        except Exception as error:

            print("\nAn unexpected error occurred:", error)


# --------------------------------------------------
# 7. PROGRAM ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    import requests
    main()
