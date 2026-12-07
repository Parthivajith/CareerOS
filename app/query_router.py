
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# 1. Initialize Qwen
llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)


# 2. Define the routing prompt
router_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a query classification system for CareerOS.

        Classify the user's question into exactly ONE category:

        Projects:
        Questions about projects, applications, software developed,
        technologies used in projects.

        Experience:
        Questions about internships, employment and work experience.

        Education:
        Questions about degrees, universities and academic qualifications.

        General:
        Questions that require information from multiple sections
        or do not clearly belong to the above categories.

        Return ONLY the category name.
        Do not explain your decision.
        """
    ),
    ("human", "{question}")
])


# 3. Build the classification chain
router_chain = router_prompt | llm | StrOutputParser()


# 4. Test the router
while True:

    question = input("\nEnter your question (or exit): ").strip()

    if question.lower() == "exit":
        break

    if not question:
        continue

    category = router_chain.invoke({
        "question": question
    }).strip()

    # 5. Validate the model's output
    allowed_categories = {
        "Projects",
        "Experience",
        "Education",
        "General"
    }

    if category not in allowed_categories:
        category = "General"

    print("Question:", question)
    print("Selected category:", category)
