
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# Model
llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

# Prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are CareerOS, an AI career advisor."),
    (
        "human",
        """
        Candidate skills: {candidate_skills}

        Required skills: {required_skills}

        Identify the skill gaps and suggest
        a learning priority.
        """
    )
])

# Create a chain
chain = prompt | llm

# Execute the chain
response = chain.invoke({
    "candidate_skills": "Python, SQL, React",
    "required_skills": "Python, SQL, Docker, AWS"
})

print(response.content)
