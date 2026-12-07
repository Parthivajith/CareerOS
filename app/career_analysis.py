
from hybrid_search import hybrid_search
from technology_classifier import extract_technologies

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# --------------------------------------------------
# 1. INITIALIZE LLM
# --------------------------------------------------

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)


# --------------------------------------------------
# 2. CREATE EXPLANATION PROMPT
# --------------------------------------------------

prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are CareerOS, an AI career assistant.

        You will receive:
        1. Resume evidence retrieved from the database.
        2. Technologies extracted and classified using Python.

        Explain the candidate's technical experience.

        Rules:
        - Use only the supplied evidence.
        - Do not invent technologies or experience.
        - Distinguish between frontend, backend and database skills.
        - A project can demonstrate multiple categories.
        - Do not claim professional proficiency merely because
          a technology appears in a resume.
        - Cite project names and source pages where available.
        """
    ),

    (
        "human",
        """
        User Question:
        {question}

        Retrieved Resume Evidence:
        {context}

        Python Technology Analysis:
        {technology_analysis}

        Generate an accurate, evidence-based answer.
        """
    )

])


# --------------------------------------------------
# 3. CREATE LANGCHAIN CHAIN
# --------------------------------------------------

analysis_chain = prompt | llm | StrOutputParser()


# --------------------------------------------------
# 4. BUILD DOCUMENT CONTEXT
# --------------------------------------------------

def build_context(documents):

    context_parts = []

    for index, document in enumerate(documents, start=1):

        context_parts.append(
            f"""
            Document {index}
            Section: {document['section']}
            Page: {document['page']}
            Content: {document['content']}
            """
        )

    return "\n".join(context_parts)


# --------------------------------------------------
# 5. FORMAT TECHNOLOGY ANALYSIS
# --------------------------------------------------

def format_technology_analysis(technologies):

    formatted = []

    for category, items in technologies.items():

        formatted.append(
            f"{category}: {', '.join(items) if items else 'None detected'}"
        )

    return "\n".join(formatted)


# --------------------------------------------------
# 6. COMPLETE CAREER ANALYSIS
# --------------------------------------------------

def analyse_career(question):

    # Retrieve relevant documents.

    documents = hybrid_search(
        query=question,
        k=4
    )

    if not documents:

        return "No relevant resume information was found."

    # Construct resume context.

    context = build_context(documents)

    # Combine retrieved document contents for analysis.

    resume_text = "\n".join(
        document["content"]
        for document in documents
    )

    # Run deterministic technology extraction.

    technologies = extract_technologies(resume_text)

    technology_analysis = format_technology_analysis(
        technologies
    )

    # Generate the final explanation.

    answer = analysis_chain.invoke({

        "question": question,

        "context": context,

        "technology_analysis": technology_analysis

    })

    return answer


# --------------------------------------------------
# 7. INTERACTIVE INTERFACE
# --------------------------------------------------

def main():

    print("\nCareerOS - Intelligent Career Analysis")
    print("---------------------------------------")

    while True:

        question = input(
            "\nAsk a career question (or exit): "
        ).strip()

        if question.lower() == "exit":

            print("Goodbye!")

            break

        if not question:

            continue

        answer = analyse_career(question)

        print("\nCareerOS:", answer)


if __name__ == "__main__":
    main()
