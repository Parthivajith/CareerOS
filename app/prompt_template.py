
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# 1. Initialise the model
llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

# 2. Create a reusable prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are CareerOS, an expert technical career advisor."
    ),
    (
        "human",
        """
        Analyse this candidate for the given job.

        Candidate skills: {candidate_skills}

        Required skills: {required_skills}

        Identify the missing skills and recommend
        what the candidate should learn.
        """
    )
])

# 3. Insert dynamic values
messages = prompt.invoke({
    "candidate_skills": "Python, SQL, React",
    "required_skills": "Python, SQL, Docker, AWS"
})

# 4. Send messages to the LLM
response = llm.invoke(messages)

# 5. Display the result
print(response.content)
