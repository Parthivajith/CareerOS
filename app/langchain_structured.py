
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field


# 1. Define the output schema
class SkillAnalysis(BaseModel):

    matched_skills: list[str] = Field(
        description="Skills present in both candidate profile and job requirements"
    )

    missing_skills: list[str] = Field(
        description="Required skills not demonstrated by the candidate"
    )

    recommendation: str = Field(
        description="Practical learning recommendation"
    )


# 2. Initialise the LLM
llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)


# 3. Configure structured output
structured_llm = llm.with_structured_output(SkillAnalysis)


# 4. Create the prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are CareerOS, an expert technical career advisor.

        Analyse candidate skills against job requirements.
        Do not invent candidate skills.
        Return an accurate skill analysis.
        """
    ),
    (
        "human",
        """
        Candidate skills: {candidate_skills}

        Required skills: {required_skills}

        Analyse the skill gaps.
        """
    )
])


# 5. Create the chain
chain = prompt | structured_llm


# 6. Execute
result = chain.invoke({
    "candidate_skills": "Python, SQL, React",
    "required_skills": "Python, SQL, Docker, AWS"
})


# 7. Display the result
print("\nCAREEROS SKILL ANALYSIS\n")

print("Matched skills:", result.matched_skills)
print("Missing skills:", result.missing_skills)
print("Recommendation:", result.recommendation)

print("\nReturned object type:", type(result))
